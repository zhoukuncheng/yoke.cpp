#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <random>
#include "gguf.hpp"

namespace yoke {

struct EngineOptions {
    int max_ctx = 8192;
    float igpu_split = 0.0f;       // FFN horizontal split fraction to AMD 680M (e.g. 0.10 or 0.15)
    int igpu_stride = 1;           // Split every N-th layer (e.g. 2 = half of layers)
    float lm_igpu_split = 0.0f;    // Horizontal split of LM-head rows to AMD 680M (e.g. 0.10)
    bool kv_q4 = false;            // Q4_0-style 4-bit KV cache (halves KV VRAM & bandwidth)
    bool use_graph = true;         // CUDA Graph for decode
    size_t nvme_cache_mb = 256;    // NVMe LRU row cache cap
    bool quiet = false;
};

struct SamplingParams {
    float temperature = 0.0f;      // <= 0 -> fast greedy argmax path
    int top_k = 40;
    float top_p = 0.95f;
    float min_p = 0.05f;
    float repeat_penalty = 1.0f;
    int repeat_last_n = 64;
    uint32_t seed = 42;
};

class Sampler {
public:
    std::mt19937 rng;

    explicit Sampler(uint32_t seed = 42) : rng(seed) {}

    void reseed(uint32_t seed) { rng.seed(seed); }

    int sample(std::vector<float>& logits, const SamplingParams& sp, const std::vector<int>& history) {
        const int n = (int)logits.size();
        if (n == 0) return 0;

        // Apply repetition penalty if configured
        if (sp.repeat_penalty != 1.0f && sp.repeat_penalty > 0.0f && !history.empty()) {
            int start = std::max(0, (int)history.size() - sp.repeat_last_n);
            for (int i = start; i < (int)history.size(); ++i) {
                int id = history[i];
                if (id >= 0 && id < n) {
                    if (logits[id] > 0.0f) logits[id] /= sp.repeat_penalty;
                    else                   logits[id] *= sp.repeat_penalty;
                }
            }
        }

        // Greedy fast path
        if (sp.temperature <= 0.0f) {
            int best = 0;
            float bv = logits[0];
            for (int i = 1; i < n; ++i) {
                if (logits[i] > bv) { bv = logits[i]; best = i; }
            }
            return best;
        }

        // Top-K pre-selection via partial sort (keeps O(N) instead of O(N log N) over 256K vocab!)
        int k = (sp.top_k > 0 && sp.top_k < n) ? sp.top_k : std::min(n, 256);
        std::vector<std::pair<float, int>> cand;
        cand.reserve(k + 1);

        // Find max logit first for numerical stability and quick min_p pruning
        float max_l = logits[0];
        for (int i = 1; i < n; ++i) if (logits[i] > max_l) max_l = logits[i];

        float inv_t = 1.0f / sp.temperature;
        float min_l_thresh = -1e30f;
        if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
            min_l_thresh = max_l + std::log(sp.min_p) * sp.temperature;
        }

        for (int i = 0; i < n; ++i) {
            float v = logits[i];
            if (v < min_l_thresh) continue;
            if ((int)cand.size() < k) {
                cand.push_back({v, i});
                if ((int)cand.size() == k) {
                    std::make_heap(cand.begin(), cand.end(),
                                   [](const auto& a, const auto& b) { return a.first > b.first; });
                }
            } else if (v > cand.front().first) {
                std::pop_heap(cand.begin(), cand.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
                cand.back() = {v, i};
                std::push_heap(cand.begin(), cand.end(),
                               [](const auto& a, const auto& b) { return a.first > b.first; });
            }
        }
        if (cand.empty()) {
            int best = 0;
            for (int i = 1; i < n; ++i) if (logits[i] > logits[best]) best = i;
            return best;
        }

        std::sort(cand.begin(), cand.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });

        // Softmax over top candidates
        float max_c = cand[0].first;
        double sum_p = 0.0;
        std::vector<double> probs(cand.size());
        for (size_t i = 0; i < cand.size(); ++i) {
            probs[i] = std::exp((double)(cand[i].first - max_c) * (double)inv_t);
            sum_p += probs[i];
        }
        double inv_sum = (sum_p > 0.0) ? (1.0 / sum_p) : 1.0;
        for (double& p : probs) p *= inv_sum;

        // Top-P nucleus truncation
        size_t keep = probs.size();
        if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            double cum = 0.0;
            for (size_t i = 0; i < probs.size(); ++i) {
                cum += probs[i];
                if (cum >= (double)sp.top_p) {
                    keep = i + 1;
                    break;
                }
            }
        }

        double keep_sum = 0.0;
        for (size_t i = 0; i < keep; ++i) keep_sum += probs[i];
        std::uniform_real_distribution<double> dist(0.0, keep_sum);
        double r = dist(rng);
        double acc = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            acc += probs[i];
            if (r <= acc) return cand[i].second;
        }
        return cand[keep - 1].second;
    }
};

struct EngineStats {
    size_t vram_weights_bytes = 0;
    size_t vram_kv_bytes = 0;
    size_t vram_scratch_bytes = 0;
    size_t igpu_weights_bytes = 0;
    size_t nvme_saved_bytes = 0;
    size_t nvme_hits = 0;
    size_t nvme_misses = 0;
    size_t nvme_mem_bytes = 0;
    size_t vram_free_bytes = 0;
    size_t vram_total_bytes = 0;
    bool has_cublas = false;
    std::string gpu_name;
    std::string igpu_name;
    std::string nvme_label;
};

// Extract longest valid UTF-8 prefix from `pending`, keeping any trailing incomplete multi-byte
// sequence (e.g. CJK or Emoji split across two BPE tokens!) buffered for the next token.
inline std::string utf8_take_complete(std::string& pending) {
    if (pending.empty()) return "";
    size_t n = pending.size();
    size_t max_back = std::min<size_t>(4, n);
    for (size_t k = 1; k <= max_back; ++k) {
        uint8_t b = (uint8_t)pending[n - k];
        if ((b & 0x80) == 0) {
            // ASCII byte: if k == 1, string ends on complete ASCII; otherwise trailing bytes are malformed, flush all
            std::string out = std::move(pending);
            pending.clear();
            return out;
        }
        if ((b & 0xC0) == 0xC0) {
            // UTF-8 lead byte
            size_t need = ((b & 0xE0) == 0xC0) ? 2 :
                          ((b & 0xF0) == 0xE0) ? 3 :
                          ((b & 0xF8) == 0xF0) ? 4 : 1;
            if (k < need) {
                std::string out = pending.substr(0, n - k);
                pending.erase(0, n - k);
                return out;
            }
            std::string out = std::move(pending);
            pending.clear();
            return out;
        }
    }
    std::string out = std::move(pending);
    pending.clear();
    return out;
}

class EngineBase {
public:
    virtual ~EngineBase() = default;
    virtual void init(const std::string& gguf_path, const EngineOptions& opt) = 0;
    virtual void reset_state() = 0;
    virtual int prefill(const std::vector<int>& tokens, int pos_start = 0) = 0;
    virtual int decode_step(int token_id, int pos) = 0;
    virtual void prefill_logits(const std::vector<int>& tokens, int pos_start, std::vector<float>& out_logits) = 0;
    virtual void decode_step_logits(int token_id, int pos, std::vector<float>& out_logits) = 0;
    virtual void profile_decode(int pos_val) { (void)pos_val; }
    virtual const ModelConfig& config() const = 0;
    virtual const Tokenizer& tokenizer() const = 0;
    virtual int max_ctx() const = 0;
    virtual EngineStats stats() const = 0;
};

} // namespace yoke
