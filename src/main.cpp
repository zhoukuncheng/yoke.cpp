#include "http_server.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <memory>
#include <chrono>
#include <sstream>
#include <iostream>
#include <psapi.h>
#include "gemma4_engine.hpp"
#include "qwen35_engine.hpp"
#include "moe_cache.hpp"

static constexpr const char* YOKE_VERSION = "0.1.0";

static void print_usage() {
    std::printf(
        "yoke (yoke.cpp v%s) — Heterogeneous Dual-GPU (dGPU + iGPU UMA + NVMe) LLM Inference Engine\n\n"
        "Usage:\n"
        "  yoke -m <model.gguf> [-p <prompt>] [-n 64] [-c 8192]\n"
        "       [--kv-q4] [--igpu-split 0.15] [--igpu-stride 1] [--lm-igpu-split 0.15]\n"
        "       [--temp 0.0] [--top-k 40] [--top-p 0.95] [--min-p 0.05] [--repeat-penalty 1.0]\n"
        "       [--bench] [--bench-prompt 266]\n"
        "  yoke -m <model.gguf> --serve [--host 127.0.0.1] [--port 8080]\n"
        "  yoke --bench-moe [-m <model.gguf>]\n\n"
        "Options:\n"
        "  -m, --model <path>         Path to GGUF model file (Gemma 4 / Qwen3.5 / Qwen3.6)\n"
        "  -p, --prompt <text>        Input prompt text (default: \"The capital of France is\")\n"
        "  -n, --n-predict <int>      Number of tokens to generate (default: 64)\n"
        "  -c, --ctx <int>            Maximum context window length (default: 8192)\n"
        "      --kv-q4                Enable 4-bit KV cache quantization (halves KV VRAM & bandwidth)\n"
        "      --igpu-split <0..0.8>  Horizontal FFN fraction yoked to integrated GPU via zero-copy UMA\n"
        "      --igpu-stride <int>    Split every N-th layer across dGPU + iGPU (default: 1)\n"
        "      --lm-igpu-split <f>    Horizontal LM-head vocab fraction yoked to integrated GPU\n"
        "      --nvme-cache-mb <int>  RAM budget in MiB for NVMe SSD LRU row cache (default: 256)\n"
        "      --no-graph             Disable unified CUDA Graph decode capture\n"
        "      --temp <float>         Sampling temperature (<= 0 for greedy argmax, default: 0.0)\n"
        "      --top-k <int>          Top-K sampling filter (default: 40)\n"
        "      --top-p <float>        Top-P nucleus sampling threshold (default: 0.95)\n"
        "      --min-p <float>        Min-P relative probability threshold (default: 0.05)\n"
        "      --repeat-penalty <f>   Repetition penalty (default: 1.0)\n"
        "      --seed <uint>          RNG seed for sampling (default: 42)\n"
        "      --serve                Start OpenAI-compatible HTTP server (/v1/chat/completions)\n"
        "      --host <addr>          HTTP server bind address (default: 127.0.0.1)\n"
        "      --port <int>           HTTP server port (default: 8080)\n"
        "      --bench                Run standardized prefill + decode throughput benchmark\n"
        "      --bench-prompt <int>   Prompt token count for --bench (default: 266)\n"
        "      --bench-moe            Run 3-Tier (VRAM + iGPU UMA + NVMe) Sparse MoE cache benchmark\n"
        "      --profile              Print per-stage microsecond kernel breakdown\n"
        "  -q, --quiet                Suppress model loading banner\n"
        "  -v, --version              Show version information\n"
        "  -h, --help                 Show this help message\n",
        YOKE_VERSION
    );
}

static size_t get_process_rss_bytes() {
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&pmc, sizeof(pmc))) {
        return pmc.WorkingSetSize;
    }
    return 0;
}

int main(int argc, char** argv) {
    try {
        std::string model_path;
        std::string prompt = "The capital of France is";
        std::string raw_tokens_str;
        int n_predict = 64;
        bool bench_mode = false;
        bool profile_mode = false;
        bool serve_mode = false;
        bool bench_moe = false;
        std::string host = "127.0.0.1";
        int port = 8080;
        int bench_prompt_len = 266;
        bool print_tokens = false;
        yoke::EngineOptions opt;
        yoke::SamplingParams sp;

        auto need_arg = [&](int& idx, const std::string& flag) -> const char* {
            if (idx + 1 >= argc) {
                throw std::runtime_error("Missing value for argument: " + flag);
            }
            return argv[++idx];
        };

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "-h" || a == "--help") { print_usage(); return 0; }
            else if (a == "-v" || a == "--version") {
                std::printf("yoke version %s (yoke.cpp)\n", YOKE_VERSION);
                return 0;
            }
            else if (a == "-m" || a == "--model") model_path = need_arg(i, a);
            else if (a == "-p" || a == "--prompt") prompt = need_arg(i, a);
            else if (a == "--tokens-in") raw_tokens_str = need_arg(i, a);
            else if (a == "-n" || a == "--n-predict") n_predict = std::atoi(need_arg(i, a));
            else if (a == "-c" || a == "--ctx") opt.max_ctx = std::atoi(need_arg(i, a));
            else if (a == "--igpu-split") opt.igpu_split = (float)std::atof(need_arg(i, a));
            else if (a == "--igpu-stride") opt.igpu_stride = std::atoi(need_arg(i, a));
            else if (a == "--lm-igpu-split") opt.lm_igpu_split = (float)std::atof(need_arg(i, a));
            else if (a == "--kv-q4") opt.kv_q4 = true;
            else if (a == "--no-graph") opt.use_graph = false;
            else if (a == "--nvme-cache-mb") opt.nvme_cache_mb = (size_t)std::max(8, std::atoi(need_arg(i, a)));
            else if (a == "--temp" || a == "--temperature") sp.temperature = (float)std::atof(need_arg(i, a));
            else if (a == "--top-k") sp.top_k = std::atoi(need_arg(i, a));
            else if (a == "--top-p") sp.top_p = (float)std::atof(need_arg(i, a));
            else if (a == "--min-p") sp.min_p = (float)std::atof(need_arg(i, a));
            else if (a == "--repeat-penalty") sp.repeat_penalty = (float)std::atof(need_arg(i, a));
            else if (a == "--seed") sp.seed = (uint32_t)std::strtoul(need_arg(i, a), nullptr, 10);
            else if (a == "--serve") serve_mode = true;
            else if (a == "--host") host = need_arg(i, a);
            else if (a == "--port") port = std::atoi(need_arg(i, a));
            else if (a == "--bench") bench_mode = true;
            else if (a == "--bench-moe") bench_moe = true;
            else if (a == "--profile") profile_mode = true;
            else if (a == "--bench-prompt") bench_prompt_len = std::max(1, std::atoi(need_arg(i, a)));
            else if (a == "--print-tokens") print_tokens = true;
            else if (a == "-q" || a == "--quiet") opt.quiet = true;
            else {
                std::fprintf(stderr, "Unknown argument: %s (use --help for usage)\n", a.c_str());
                return 1;
            }
        }

        if (opt.max_ctx < 64) throw std::runtime_error("--ctx must be >= 64");
        if (opt.igpu_split < 0.0f || opt.igpu_split > 0.8f) throw std::runtime_error("--igpu-split must be in [0.0, 0.8]");
        if (opt.lm_igpu_split < 0.0f || opt.lm_igpu_split > 0.8f) throw std::runtime_error("--lm-igpu-split must be in [0.0, 0.8]");
        if (opt.igpu_stride < 1) throw std::runtime_error("--igpu-stride must be >= 1");
        if (port < 1 || port > 65535) throw std::runtime_error("--port must be in [1, 65535]");
        if (n_predict < 1) n_predict = 1;

        if (bench_moe) {
            yoke::run_moe_3tier_benchmark(model_path);
            return 0;
        }

        if (model_path.empty()) {
            print_usage();
            return 1;
        }

        // Peek GGUF architecture (takes ~2 ms) to auto-dispatch Gemma 4 vs Qwen3.6 (qwen35)!
        yoke::GGUFFile peek;
        peek.load(model_path, false);
        std::unique_ptr<yoke::EngineBase> eng;
        if (peek.cfg.arch == "qwen35") {
            eng = std::make_unique<yoke::Qwen35Engine>();
        } else if (peek.cfg.arch == "gemma4") {
            eng = std::make_unique<yoke::Gemma4Engine>();
        } else {
            throw std::runtime_error("Unsupported GGUF architecture: " + peek.cfg.arch);
        }
        eng->init(model_path, opt);

        if (serve_mode) {
            yoke::OpenAIServer server(eng.get());
            server.serve(host, port);
            return 0;
        }

        const auto& cfg = eng->config();
        const auto& tok = eng->tokenizer();

        std::vector<int> prompt_toks;
        if (!raw_tokens_str.empty()) {
            std::stringstream ss(raw_tokens_str);
            std::string item;
            while (std::getline(ss, item, ',')) {
                if (!item.empty()) prompt_toks.push_back(std::stoi(item));
            }
        } else if (bench_mode) {
            std::string bp = "Explain GPU memory hierarchy, GDDR6 bandwidth, PCIe bottlenecks, and quantized GEMV for LLM decoding. ";
            std::string full;
            while ((int)full.size() < bench_prompt_len * 6) full += bp;
            prompt_toks = tok.encode(full, true);
            if ((int)prompt_toks.size() > bench_prompt_len) prompt_toks.resize(bench_prompt_len);
        } else {
            prompt_toks = tok.encode(prompt, true);
        }

        if (prompt_toks.empty()) {
            prompt_toks.push_back(cfg.bos_id >= 0 ? cfg.bos_id : 0);
        }
        if ((int)prompt_toks.size() >= opt.max_ctx) {
            throw std::runtime_error("Prompt length (" + std::to_string(prompt_toks.size()) +
                                     ") exceeds context size --ctx " + std::to_string(opt.max_ctx));
        }
        n_predict = std::min(n_predict, opt.max_ctx - (int)prompt_toks.size());

        if (print_tokens) {
            std::printf("prompt_tokens (%zu): [", prompt_toks.size());
            for (size_t i = 0; i < prompt_toks.size(); ++i) {
                std::printf("%d%s", prompt_toks[i], (i + 1 < prompt_toks.size()) ? ", " : "");
            }
            std::printf("]\n");
        }

        if (profile_mode) {
            eng->profile_decode(10);
            eng->profile_decode(300);
            return 0;
        }

        // Warmup 1 token in bench_mode (captures CUDA graph & warms GPU clocks, then cleanly resets state!)
        if (bench_mode) {
            eng->decode_step(prompt_toks[0], 0);
            eng->reset_state();
        }

        bool use_sampler = (sp.temperature > 0.0f || sp.repeat_penalty != 1.0f);
        yoke::Sampler sampler(sp.seed);
        std::vector<float> logits;
        std::vector<int> history = prompt_toks;

        // Prefill
        auto tp0 = std::chrono::steady_clock::now();
        int next_tok = 0;
        if (!use_sampler) {
            next_tok = eng->prefill(prompt_toks, 0);
        } else {
            eng->prefill_logits(prompt_toks, 0, logits);
            next_tok = sampler.sample(logits, sp, history);
        }
        auto tp1 = std::chrono::steady_clock::now();
        double prompt_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        // Decode loop
        std::vector<int> gen_toks;
        gen_toks.reserve(n_predict);
        gen_toks.push_back(next_tok);
        history.push_back(next_tok);

        int pos = (int)prompt_toks.size();
        auto td0 = std::chrono::steady_clock::now();
        for (int i = 1; i < n_predict; ++i) {
            if (!use_sampler) {
                next_tok = eng->decode_step(next_tok, pos++);
            } else {
                eng->decode_step_logits(next_tok, pos++, logits);
                next_tok = sampler.sample(logits, sp, history);
            }
            gen_toks.push_back(next_tok);
            history.push_back(next_tok);
            if (!bench_mode) {
                bool is_eog = false;
                for (int e : cfg.eog_ids) if (next_tok == e) is_eog = true;
                if (is_eog) break;
            }
        }
        auto td1 = std::chrono::steady_clock::now();
        double decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        int decode_n = std::max(1, (int)gen_toks.size() - 1);

        if (prompt_toks.empty()) {
            prompt_toks.push_back(cfg.bos_id >= 0 ? cfg.bos_id : 0);
        }
        if ((int)prompt_toks.size() >= opt.max_ctx) {
            throw std::runtime_error("Prompt length (" + std::to_string(prompt_toks.size()) +
                                     ") exceeds context size --ctx " + std::to_string(opt.max_ctx));
        }
        n_predict = std::min(n_predict, opt.max_ctx - (int)prompt_toks.size());

        if (print_tokens) {
            std::printf("gen_tokens (%zu): [", gen_toks.size());
            for (size_t i = 0; i < gen_toks.size(); ++i) {
                std::printf("%d%s", gen_toks[i], (i + 1 < gen_toks.size()) ? ", " : "");
            }
            std::printf("]\n");
        }

        if (!bench_mode) {
            std::string out_text;
            for (int t : gen_toks) out_text += tok.decode_token(t);
            std::printf("\n--- Output ---\n%s%s\n--------------\n", prompt.c_str(), out_text.c_str());
        }

        yoke::EngineStats st = eng->stats();
        size_t rss = get_process_rss_bytes();
        std::printf("[Stats] prompt: %zu tok @ %.2f tok/s (%.1f ms)\n",
                    prompt_toks.size(), prompt_toks.size() / (prompt_ms / 1000.0), prompt_ms);
        std::printf("[Stats] decode: %d tok @ %.2f tok/s (%.2f ms/tok, %.1f ms total)\n",
                    decode_n, decode_n / (decode_ms / 1000.0), decode_ms / decode_n, decode_ms);
        std::printf("[Stats] Process RAM (RSS): %.1f MiB | dGPU VRAM used: %.1f MiB (free: %.1f MiB)\n",
                    rss / 1048576.0, (st.vram_total_bytes - st.vram_free_bytes) / 1048576.0,
                    st.vram_free_bytes / 1048576.0);
        if (!st.nvme_label.empty()) {
            std::printf("[Stats] %s: hits=%zu, misses=%zu, cache_mem=%.2f MiB (saved %.1f MiB)\n",
                        st.nvme_label.c_str(), st.nvme_hits, st.nvme_misses,
                        st.nvme_mem_bytes / 1048576.0, st.nvme_saved_bytes / 1048576.0);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
