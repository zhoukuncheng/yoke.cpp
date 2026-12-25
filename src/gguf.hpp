#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <list>
#include <queue>
#include <stdexcept>
#include <algorithm>
#include <memory>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
inline int yoke_fseek64(FILE* fp, int64_t off, int origin) { return _fseeki64(fp, off, origin); }
inline int64_t yoke_ftell64(FILE* fp) { return _ftelli64(fp); }
#else
inline int yoke_fseek64(FILE* fp, int64_t off, int origin) { return fseeko(fp, (off_t)off, origin); }
inline int64_t yoke_ftell64(FILE* fp) { return (int64_t)ftello(fp); }
#endif

namespace yoke {

enum GGMLType : uint32_t {
    GGML_TYPE_F32     = 0,
    GGML_TYPE_F16     = 1,
    GGML_TYPE_Q4_0    = 2,
    GGML_TYPE_Q8_0    = 8,
    GGML_TYPE_Q4_K    = 12,
    GGML_TYPE_Q5_K    = 13,
    GGML_TYPE_Q6_K    = 14,
    GGML_TYPE_IQ4_NL  = 20,
    GGML_TYPE_IQ4_XS  = 23,
    GGML_TYPE_BF16    = 30,
};

inline void ggml_type_block_info(uint32_t t, size_t& block_elems, size_t& block_bytes) {
    switch (t) {
        case GGML_TYPE_F32:    block_elems = 1;   block_bytes = 4;   return;
        case GGML_TYPE_F16:    block_elems = 1;   block_bytes = 2;   return;
        case GGML_TYPE_BF16:   block_elems = 1;   block_bytes = 2;   return;
        case GGML_TYPE_Q4_0:   block_elems = 32;  block_bytes = 18;  return;
        case GGML_TYPE_Q8_0:   block_elems = 32;  block_bytes = 34;  return;
        case GGML_TYPE_Q4_K:   block_elems = 256; block_bytes = 144; return;
        case GGML_TYPE_Q5_K:   block_elems = 256; block_bytes = 176; return;
        case GGML_TYPE_Q6_K:   block_elems = 256; block_bytes = 210; return;
        case GGML_TYPE_IQ4_NL: block_elems = 32;  block_bytes = 18;  return;
        case GGML_TYPE_IQ4_XS: block_elems = 256; block_bytes = 136; return;
        default: throw std::runtime_error("Unsupported GGML type: " + std::to_string(t));
    }
}

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> dims; // GGUF dims: dims[0] = inner (K / columns), dims[1] = outer (M / rows)
    uint32_t type = 0;
    uint64_t offset = 0;        // relative to data_offset
    uint64_t nbytes = 0;
    uint64_t nelems = 0;
};

struct ModelConfig {
    std::string arch;
    std::string name;
    int n_layer = 0;
    int n_embd = 0;
    int n_ff = 0;
    int n_head = 0;
    std::vector<int> n_head_kv; // per-layer
    int head_dim = 0;           // global key/val dim (512 for gemma4, 256 for qwen35)
    int head_dim_swa = 0;       // swa key/val dim (256)
    int rope_dim = 0;
    int rope_dim_swa = 0;
    float rope_freq_base = 1000000.0f;
    float rope_freq_base_swa = 10000.0f;
    float rms_eps = 1e-6f;
    float final_logit_softcap = 30.0f;
    int sliding_window = 1024;
    int shared_kv_layers = 0;
    int n_embd_ple = 0;
    int n_vocab = 0;
    int bos_id = -1;
    int eos_id = -1;
    std::vector<int> eog_ids;
    std::vector<bool> is_swa;

    // Qwen3.5 / Qwen3.6 (qwen35) Hybrid Gated DeltaNet fields
    int full_attention_interval = 4;
    int ssm_conv_kernel = 4;
    int ssm_state_size = 128;
    int ssm_group_count = 16;
    int ssm_time_step_rank = 48;
    int ssm_inner_size = 6144;

    // MoE fields (for Yoke 3-tier MoE engine)
    int n_expert = 0;
    int n_expert_used = 0;
    int n_ff_exp = 0;
    std::string chat_template;

    int kv_source_layer(int l) const {
        int kv_layers = n_layer - shared_kv_layers;
        if (shared_kv_layers == 0 || l < kv_layers) return l;
        return kv_layers - (is_swa[l] ? 2 : 1);
    }
};
using Gemma4Config = ModelConfig;

// Zero-mmap on-demand file reader (Win32 ReadFile with OVERLAPPED offset / POSIX pread; avoids multi-GB mmap page-table pinning)
class DirectFile {
public:
    DirectFile() = default;
    ~DirectFile() { close(); }
    DirectFile(const DirectFile&) = delete;
    DirectFile& operator=(const DirectFile&) = delete;

    void open(const std::string& path) {
        close();
#ifdef _WIN32
        hFile_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                             OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (hFile_ == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("Failed to open GGUF file: " + path);
        }
        LARGE_INTEGER sz;
        GetFileSizeEx(hFile_, &sz);
        size_ = (uint64_t)sz.QuadPart;
#else
        fp_ = std::fopen(path.c_str(), "rb");
        if (!fp_) throw std::runtime_error("Failed to open GGUF file: " + path);
        std::fseek(fp_, 0, SEEK_END);
        size_ = (uint64_t)std::ftell(fp_);
        std::fseek(fp_, 0, SEEK_SET);
#endif
    }

    void close() {
#ifdef _WIN32
        if (hFile_ != INVALID_HANDLE_VALUE) { CloseHandle(hFile_); hFile_ = INVALID_HANDLE_VALUE; }
#else
        if (fp_) { std::fclose(fp_); fp_ = nullptr; }
#endif
    }

    void pread(uint64_t offset, void* dst, size_t nbytes) const {
        uint8_t* p = (uint8_t*)dst;
        size_t rem = nbytes;
        uint64_t off = offset;
        while (rem > 0) {
            size_t chunk = std::min<size_t>(rem, 64ULL * 1024 * 1024);
#ifdef _WIN32
            OVERLAPPED ov{};
            ov.Offset = (DWORD)(off & 0xFFFFFFFFULL);
            ov.OffsetHigh = (DWORD)(off >> 32);
            DWORD got = 0;
            if (!ReadFile(hFile_, p, (DWORD)chunk, &got, &ov) || got != chunk) {
                throw std::runtime_error("ReadFile failed at offset " + std::to_string(off));
            }
#else
            yoke_fseek64(fp_, (int64_t)off, SEEK_SET);
            if (std::fread(p, 1, chunk, fp_) != chunk) throw std::runtime_error("fread failed");
#endif
            p += chunk;
            off += chunk;
            rem -= chunk;
        }
    }

    uint64_t size() const { return size_; }

private:
#ifdef _WIN32
    HANDLE hFile_ = INVALID_HANDLE_VALUE;
#else
    FILE* fp_ = nullptr;
#endif
    uint64_t size_ = 0;
};

// Strata-inspired NVMe Streaming LRU Row Cache for massive embedding/PLE tables (0 VRAM, tiny RAM!)
class NvmeRowCache {
public:
    void init(const DirectFile* file, uint64_t base_offset, size_t row_bytes, size_t max_cache_bytes, size_t n_rows = SIZE_MAX) {
        file_ = file;
        base_offset_ = base_offset;
        row_bytes_ = row_bytes;
        n_rows_ = n_rows;
        capacity_ = std::max<size_t>(64, max_cache_bytes / std::max<size_t>(1, row_bytes));
        map_.clear();
        lru_.clear();
        hits_ = 0;
        misses_ = 0;
    }

    const uint8_t* get_row(int row_id) {
        if (row_id < 0 || (size_t)row_id >= n_rows_) {
            throw std::runtime_error("Token ID out of range in NvmeRowCache: " + std::to_string(row_id));
        }
        auto it = map_.find(row_id);
        if (it != map_.end()) {
            hits_++;
            lru_.splice(lru_.begin(), lru_, it->second);
            return it->second->second.data();
        }
        misses_++;
        std::vector<uint8_t> buf;
        if (lru_.size() >= capacity_) {
            auto last = std::prev(lru_.end());
            buf = std::move(last->second);
            map_.erase(last->first);
            lru_.erase(last);
        }
        buf.resize(row_bytes_);
        file_->pread(base_offset_ + (uint64_t)row_id * row_bytes_, buf.data(), row_bytes_);
        lru_.emplace_front(row_id, std::move(buf));
        map_[row_id] = lru_.begin();
        return lru_.begin()->second.data();
    }

    size_t hits() const { return hits_; }
    size_t misses() const { return misses_; }
    size_t mem_bytes() const { return lru_.size() * row_bytes_; }

private:
    const DirectFile* file_ = nullptr;
    uint64_t base_offset_ = 0;
    size_t row_bytes_ = 0;
    size_t n_rows_ = SIZE_MAX;
    size_t capacity_ = 1024;
    std::list<std::pair<int, std::vector<uint8_t>>> lru_;
    std::unordered_map<int, decltype(lru_)::iterator> map_;
    size_t hits_ = 0;
    size_t misses_ = 0;
};

// BPE Tokenizer supporting BOTH Gemma 4 (SentencePiece U+2581) AND Qwen3.6 (GPT-2 byte-level BPE)!
class Tokenizer {
public:
    std::string model_type = "gemma4"; // "gemma4" or "gpt2"
    std::vector<std::string> tokens;
    std::vector<int32_t> token_types;
    std::unordered_map<std::string, int> token_to_id;
    std::unordered_map<std::string, int> merge_rank; // "a b" -> rank
    int bos_id = -1;
    int eos_id = -1;
    bool add_bos = true;

    // GPT-2 byte <-> UTF-8 char tables
    std::string byte_to_utf8[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte;

    static std::string cp_to_utf8(uint32_t cp) {
        std::string s;
        if (cp < 0x80) { s.push_back((char)cp); }
        else if (cp < 0x800) {
            s.push_back((char)(0xC0 | (cp >> 6)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            s.push_back((char)(0xE0 | (cp >> 12)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp <= 0x10FFFF) {
            s.push_back((char)(0xF0 | (cp >> 18)));
            s.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        }
        return s;
    }

    void build_indices() {
        token_to_id.reserve(tokens.size() * 2);
        for (int i = 0; i < (int)tokens.size(); ++i) {
            token_to_id[tokens[i]] = i;
        }
        // Build GPT-2 byte <-> unicode table
        bool is_direct[256] = {};
        for (int b = 33; b <= 126; ++b) is_direct[b] = true;
        for (int b = 161; b <= 172; ++b) is_direct[b] = true;
        for (int b = 174; b <= 255; ++b) is_direct[b] = true;
        uint32_t extra = 256;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = is_direct[b] ? (uint32_t)b : extra++;
            byte_to_utf8[b] = cp_to_utf8(cp);
            cp_to_byte[cp] = (uint8_t)b;
        }
    }

    std::string decode_token(int id) const {
        if (id < 0 || id >= (int)tokens.size()) return "";
        const std::string& s = tokens[id];
        if (model_type == "gpt2") {
            std::string out;
            out.reserve(s.size());
            for (size_t i = 0; i < s.size();) {
                uint8_t c = (uint8_t)s[i];
                uint32_t cp = 0;
                size_t len = 1;
                if ((c & 0x80) == 0) { cp = c; len = 1; }
                else if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
                    cp = ((uint32_t)(c & 0x1F) << 6) | ((uint8_t)s[i+1] & 0x3F); len = 2;
                } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
                    cp = ((uint32_t)(c & 0x0F) << 12) | (((uint8_t)s[i+1] & 0x3F) << 6) | ((uint8_t)s[i+2] & 0x3F); len = 3;
                } else { out.push_back((char)c); i++; continue; }
                auto it = cp_to_byte.find(cp);
                if (it != cp_to_byte.end()) out.push_back((char)it->second);
                else out.append(s, i, len);
                i += len;
            }
            return out;
        }

        if (s.size() == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>') {
            unsigned int v = 0;
            if (std::sscanf(s.c_str(), "<0x%02X>", &v) == 1) {
                return std::string(1, (char)v);
            }
        }
        std::string out;
        out.reserve(s.size());
        for (size_t i = 0; i < s.size();) {
            if (i + 2 < s.size() && (uint8_t)s[i] == 0xE2 && (uint8_t)s[i+1] == 0x96 && (uint8_t)s[i+2] == 0x81) {
                out.push_back(' ');
                i += 3;
            } else {
                out.push_back(s[i]);
                i++;
            }
        }
        return out;
    }

    // Decode one UTF-8 codepoint at `pos`; advances `len` to byte count (1..4)
    static uint32_t decode_utf8_cp(const std::string& s, size_t pos, size_t& len) {
        uint8_t c = (uint8_t)s[pos];
        if ((c & 0x80) == 0) { len = 1; return c; }
        if ((c & 0xE0) == 0xC0 && pos + 1 < s.size()) {
            len = 2;
            return ((uint32_t)(c & 0x1F) << 6) | ((uint8_t)s[pos + 1] & 0x3F);
        }
        if ((c & 0xF0) == 0xE0 && pos + 2 < s.size()) {
            len = 3;
            return ((uint32_t)(c & 0x0F) << 12) | (((uint8_t)s[pos + 1] & 0x3F) << 6) | ((uint8_t)s[pos + 2] & 0x3F);
        }
        if ((c & 0xF8) == 0xF0 && pos + 3 < s.size()) {
            len = 4;
            return ((uint32_t)(c & 0x07) << 18) | (((uint8_t)s[pos + 1] & 0x3F) << 12) |
                   (((uint8_t)s[pos + 2] & 0x3F) << 6) | ((uint8_t)s[pos + 3] & 0x3F);
        }
        len = 1;
        return c;
    }

    static bool is_unicode_letter(uint32_t cp) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
        if (cp < 0x80) return false;
        if ((cp >= 0x00C0 && cp <= 0x00FF) && cp != 0x00D7 && cp != 0x00F7) return true;
        if (cp >= 0x0100 && cp <= 0x024F) return true; // Latin Extended
        if (cp >= 0x0370 && cp <= 0x052F) return true; // Greek & Cyrillic
        if (cp >= 0x0531 && cp <= 0x06FF) return true; // Armenian, Hebrew, Arabic
        if (cp >= 0x0900 && cp <= 0x109F) return true; // Indic & SE Asian
        if (cp >= 0x1100 && cp <= 0x11FF) return true; // Hangul Jamo
        if (cp >= 0x1E00 && cp <= 0x1FFF) return true; // Latin Extended Additional
        if (cp >= 0x3041 && cp <= 0x3096) return true; // Hiragana
        if ((cp >= 0x30A1 && cp <= 0x30FA) || (cp >= 0x30FC && cp <= 0x30FF)) return true; // Katakana
        if (cp >= 0x3105 && cp <= 0x312F) return true; // Bopomofo
        if (cp >= 0x3400 && cp <= 0x4DBF) return true; // CJK Ext A
        if (cp >= 0x4E00 && cp <= 0x9FFF) return true; // CJK Unified Ideographs
        if (cp >= 0xAC00 && cp <= 0xD7A3) return true; // Hangul Syllables
        if (cp >= 0xF900 && cp <= 0xFAFF) return true; // CJK Compatibility Ideographs
        if ((cp >= 0xFF21 && cp <= 0xFF3A) || (cp >= 0xFF41 && cp <= 0xFF5A) ||
            (cp >= 0xFF66 && cp <= 0xFFDC)) return true; // Fullwidth/Halfwidth letters
        if (cp >= 0x20000 && cp <= 0x323AF) return true; // CJK Ext B-I
        return false;
    }

    static bool is_unicode_number(uint32_t cp) {
        return (cp >= '0' && cp <= '9') || (cp >= 0xFF10 && cp <= 0xFF19);
    }

    static bool is_unicode_space(uint32_t cp) {
        return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v' ||
               cp == 0x00A0 || cp == 0x3000 || (cp >= 0x2000 && cp <= 0x200B);
    }

    // O(n log n) Min-Heap + Doubly-Linked List BPE merge (deterministic left-to-right tie-breaking)
    void run_bpe_heap(std::vector<std::string>& syms) const {
        const int n = (int)syms.size();
        if (n < 2 || merge_rank.empty()) return;

        struct BpeNode {
            std::string text;
            int prev = -1;
            int next = -1;
            int ver = 0;
            bool alive = true;
        };
        struct BpeCand {
            int rank;
            int left;
            int right;
            int ver_l;
            int ver_r;
            bool operator>(const BpeCand& o) const {
                return (rank != o.rank) ? (rank > o.rank) : (left > o.left);
            }
        };

        std::vector<BpeNode> nodes(n);
        for (int i = 0; i < n; ++i) {
            nodes[i].text = std::move(syms[i]);
            nodes[i].prev = i - 1;
            nodes[i].next = (i + 1 < n) ? (i + 1) : -1;
        }

        std::priority_queue<BpeCand, std::vector<BpeCand>, std::greater<BpeCand>> pq;
        std::string key;
        auto try_push = [&](int l, int r) {
            if (l < 0 || r < 0) return;
            key.clear();
            key.reserve(nodes[l].text.size() + 1 + nodes[r].text.size());
            key.append(nodes[l].text);
            key.push_back(' ');
            key.append(nodes[r].text);
            auto it = merge_rank.find(key);
            if (it != merge_rank.end()) {
                pq.push({it->second, l, r, nodes[l].ver, nodes[r].ver});
            }
        };

        for (int i = 0; i + 1 < n; ++i) try_push(i, i + 1);

        while (!pq.empty()) {
            BpeCand c = pq.top();
            pq.pop();
            BpeNode& nl = nodes[c.left];
            BpeNode& nr = nodes[c.right];
            if (!nl.alive || !nr.alive || nl.next != c.right || nl.ver != c.ver_l || nr.ver != c.ver_r) {
                continue;
            }
            nl.text.append(nr.text);
            nl.ver++;
            int nxt = nr.next;
            nl.next = nxt;
            if (nxt >= 0) nodes[nxt].prev = c.left;
            nr.alive = false;
            try_push(nl.prev, c.left);
            try_push(c.left, nl.next);
        }

        syms.clear();
        for (int cur = 0; cur >= 0; cur = nodes[cur].next) {
            if (nodes[cur].alive) syms.push_back(std::move(nodes[cur].text));
        }
    }

    // Qwen2 / Qwen3 / Qwen3.5 / Qwen3.6 regex pre-tokenizer:
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    static void pretokenize_qwen(const std::string& text, std::vector<std::string>& pieces) {
        const size_t n = text.size();
        size_t i = 0;
        auto tolower_ascii = [](char c) -> char { return (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c; };

        while (i < n) {
            // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (text[i] == '\'' && i + 1 < n) {
                char c1 = tolower_ascii(text[i + 1]);
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    pieces.push_back(text.substr(i, 2));
                    i += 2;
                    continue;
                }
                if (i + 2 < n) {
                    char c2 = tolower_ascii(text[i + 2]);
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                        pieces.push_back(text.substr(i, 3));
                        i += 3;
                        continue;
                    }
                }
            }

            size_t len0 = 0;
            uint32_t cp0 = decode_utf8_cp(text, i, len0);

            // Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+
            if (is_unicode_letter(cp0)) {
                size_t j = i + len0;
                while (j < n) {
                    size_t l = 0;
                    uint32_t cp = decode_utf8_cp(text, j, l);
                    if (!is_unicode_letter(cp)) break;
                    j += l;
                }
                pieces.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
            if (cp0 != '\r' && cp0 != '\n' && !is_unicode_number(cp0) && i + len0 < n) {
                size_t len1 = 0;
                uint32_t cp1 = decode_utf8_cp(text, i + len0, len1);
                if (is_unicode_letter(cp1)) {
                    size_t j = i + len0 + len1;
                    while (j < n) {
                        size_t l = 0;
                        uint32_t cp = decode_utf8_cp(text, j, l);
                        if (!is_unicode_letter(cp)) break;
                        j += l;
                    }
                    pieces.push_back(text.substr(i, j - i));
                    i = j;
                    continue;
                }
            }

            // Branch 3: \p{N} (single digit)
            if (is_unicode_number(cp0)) {
                pieces.push_back(text.substr(i, len0));
                i += len0;
                continue;
            }

            // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n]*
            {
                size_t p = i;
                bool matched_b4 = false;
                if (cp0 == ' ' && i + 1 < n) {
                    size_t l1 = 0;
                    uint32_t c1 = decode_utf8_cp(text, i + 1, l1);
                    if (!is_unicode_space(c1) && !is_unicode_letter(c1) && !is_unicode_number(c1)) {
                        p = i + 1 + l1;
                        matched_b4 = true;
                    }
                } else if (!is_unicode_space(cp0) && !is_unicode_letter(cp0) && !is_unicode_number(cp0)) {
                    p = i + len0;
                    matched_b4 = true;
                }
                if (matched_b4) {
                    while (p < n) {
                        size_t l = 0;
                        uint32_t cp = decode_utf8_cp(text, p, l);
                        if (is_unicode_space(cp) || is_unicode_letter(cp) || is_unicode_number(cp)) break;
                        p += l;
                    }
                    while (p < n && (text[p] == '\r' || text[p] == '\n')) ++p;
                    pieces.push_back(text.substr(i, p - i));
                    i = p;
                    continue;
                }
            }

            // Branch 5 / 6 / 7: whitespace (\s*[\r\n]+ | \s+(?!\S) | \s+)
            if (is_unicode_space(cp0)) {
                size_t j = i;
                size_t last_nl_end = std::string::npos;
                while (j < n) {
                    size_t l = 0;
                    uint32_t cp = decode_utf8_cp(text, j, l);
                    if (!is_unicode_space(cp)) break;
                    j += l;
                    if (cp == '\r' || cp == '\n') last_nl_end = j;
                }
                // Branch 5: \s*[\r\n]+
                if (last_nl_end != std::string::npos) {
                    pieces.push_back(text.substr(i, last_nl_end - i));
                    i = last_nl_end;
                    continue;
                }
                // Branch 6: \s+(?!\S) -> if followed by non-space and > 1 space char, leave final space char for next token!
                if (j < n) {
                    // Find start of the last whitespace codepoint before j
                    size_t prev_ws = i;
                    size_t scan = i;
                    while (scan < j) {
                        size_t l = 0;
                        decode_utf8_cp(text, scan, l);
                        if (scan + l < j) prev_ws = scan + l;
                        scan += l;
                    }
                    if (prev_ws > i) {
                        pieces.push_back(text.substr(i, prev_ws - i));
                        i = prev_ws;
                        continue;
                    }
                }
                // Branch 7: \s+
                pieces.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }

            // Fallback: single codepoint
            pieces.push_back(text.substr(i, len0));
            i += len0;
        }
    }

    // Encode text segment (no special token splitting) using O(n log n) BPE merges
    void encode_plain(const std::string& text, std::vector<int>& out) const {
        if (text.empty()) return;
        if (model_type == "gpt2") {
            std::vector<std::string> pieces;
            pretokenize_qwen(text, pieces);
            for (const auto& piece : pieces) {
                std::vector<std::string> syms;
                syms.reserve(piece.size());
                for (unsigned char b : piece) syms.push_back(byte_to_utf8[b]);
                run_bpe_heap(syms);
                for (const auto& s : syms) {
                    auto it = token_to_id.find(s);
                    if (it != token_to_id.end()) out.push_back(it->second);
                }
            }
            return;
        }

        // Gemma 4 SentencePiece-style BPE (O(n log n) min-heap!)
        std::string norm;
        norm.reserve(text.size() * 2);
        for (unsigned char c : text) {
            if (c == ' ') {
                norm.push_back((char)0xE2); norm.push_back((char)0x96); norm.push_back((char)0x81);
            } else norm.push_back((char)c);
        }
        std::vector<std::string> syms;
        syms.reserve(norm.size());
        for (size_t i = 0; i < norm.size();) {
            size_t len = 0;
            decode_utf8_cp(norm, i, len);
            syms.push_back(norm.substr(i, len));
            i += len;
        }
        run_bpe_heap(syms);
        for (const auto& s : syms) {
            auto it = token_to_id.find(s);
            if (it != token_to_id.end()) out.push_back(it->second);
            else {
                for (unsigned char b : s) {
                    char buf[8]; std::snprintf(buf, sizeof(buf), "<0x%02X>", (unsigned int)b);
                    auto bit = token_to_id.find(buf);
                    if (bit != token_to_id.end()) out.push_back(bit->second);
                }
            }
        }
    }

    // Encode text while recognizing special chat-template control tokens (<|im_start|>, <|turn>, <turn|>, etc.)
    std::vector<int> encode(const std::string& text, bool with_bos = true) const {
        std::vector<int> out;
        if (with_bos && add_bos && bos_id >= 0) out.push_back(bos_id);
        if (text.empty()) return out;

        static const char* SPECIALS[] = {
            "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<think>", "</think>",
            "<|turn>", "<turn|>", "<start_of_turn>", "<end_of_turn>",
            "<|think|>", "<|channel>", "<channel|>", "<bos>", "<eos>"
        };
        size_t pos = 0;
        while (pos < text.size()) {
            size_t best_pos = std::string::npos;
            const char* best_sp = nullptr;
            int best_id = -1;
            for (const char* sp : SPECIALS) {
                size_t p = text.find(sp, pos);
                if (p != std::string::npos && p < best_pos) {
                    auto it = token_to_id.find(sp);
                    if (it != token_to_id.end()) {
                        best_pos = p; best_sp = sp; best_id = it->second;
                    }
                }
            }
            if (best_pos == std::string::npos) {
                encode_plain(text.substr(pos), out);
                break;
            }
            if (best_pos > pos) encode_plain(text.substr(pos, best_pos - pos), out);
            out.push_back(best_id);
            pos = best_pos + std::strlen(best_sp);
        }
        return out;
    }
};

class GGUFFile {
public:
    DirectFile file;
    Gemma4Config cfg;
    Tokenizer tok;
    uint64_t data_offset = 0;
    uint32_t alignment = 32;
    std::unordered_map<std::string, TensorInfo> tensors;
    std::vector<std::string> tensor_order;

    void load(const std::string& path, bool load_tokenizer = true) {
        file.open(path);
        // Read header via buffered FILE* with RAII guard against exception leaks
        FILE* raw_fp = std::fopen(path.c_str(), "rb");
        if (!raw_fp) throw std::runtime_error("Cannot open " + path);
        std::unique_ptr<FILE, int(*)(FILE*)> fp_guard(raw_fp, &std::fclose);
        FILE* fp = raw_fp;

        auto read_u32 = [&]() { uint32_t v; if (std::fread(&v, 4, 1, fp) != 1) throw std::runtime_error("EOF"); return v; };
        auto read_i32 = [&]() { int32_t v;  if (std::fread(&v, 4, 1, fp) != 1) throw std::runtime_error("EOF"); return v; };
        auto read_u64 = [&]() { uint64_t v; if (std::fread(&v, 8, 1, fp) != 1) throw std::runtime_error("EOF"); return v; };
        auto read_f32 = [&]() { float v;    if (std::fread(&v, 4, 1, fp) != 1) throw std::runtime_error("EOF"); return v; };
        auto read_u8  = [&]() { uint8_t v;  if (std::fread(&v, 1, 1, fp) != 1) throw std::runtime_error("EOF"); return v; };
        auto read_str = [&]() {
            uint64_t len = read_u64();
            std::string s(len, '\0');
            if (len > 0 && std::fread(&s[0], 1, len, fp) != len) throw std::runtime_error("EOF str");
            return s;
        };

        char magic[4];
        if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "GGUF", 4) != 0) {
            throw std::runtime_error("Not a GGUF file: " + path);
        }
        uint32_t ver = read_u32();
        if (ver < 2 || ver > 3) {
            throw std::runtime_error("Unsupported GGUF version: " + std::to_string(ver));
        }
        uint64_t n_tensors = read_u64();
        uint64_t n_kv = read_u64();

        auto skip_scalar = [&](uint32_t t) {
            static const size_t sz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
            if (t == 8) { uint64_t l = read_u64(); std::fseek(fp, (long)l, SEEK_CUR); }
            else if (t < 13 && sz[t] > 0) { std::fseek(fp, (long)sz[t], SEEK_CUR); }
            else throw std::runtime_error("Bad scalar type");
        };

        auto skip_val = [&](auto& self, uint32_t t) -> void {
            if (t == 9) {
                uint32_t at = read_u32();
                uint64_t al = read_u64();
                static const size_t sz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
                if (at < 13 && sz[at] > 0) {
                    yoke_fseek64(fp, (int64_t)(sz[at] * al), SEEK_CUR);
                } else {
                    for (uint64_t i = 0; i < al; ++i) self(self, at);
                }
            } else {
                skip_scalar(t);
            }
        };

        int uniform_head_kv = -1;
        bool has_add_bos_kv = false;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = read_str();
            uint32_t vtype = read_u32();

            if (key == "general.alignment") { alignment = read_u32(); }
            else if (key == "general.architecture") { cfg.arch = read_str(); }
            else if (key == "general.name") { cfg.name = read_str(); }
            else if (key == "gemma4.block_count" || key == "qwen35.block_count" || key == "qwen35moe.block_count") { cfg.n_layer = (int)read_u32(); }
            else if (key == "gemma4.embedding_length" || key == "qwen35.embedding_length" || key == "qwen35moe.embedding_length") { cfg.n_embd = (int)read_u32(); }
            else if (key == "gemma4.feed_forward_length" || key == "qwen35.feed_forward_length" || key == "qwen35moe.feed_forward_length") { cfg.n_ff = (int)read_u32(); }
            else if (key == "gemma4.attention.head_count" || key == "qwen35.attention.head_count" || key == "qwen35moe.attention.head_count") { cfg.n_head = (int)read_u32(); }
            else if (key == "gemma4.attention.head_count_kv" || key == "qwen35.attention.head_count_kv" || key == "qwen35moe.attention.head_count_kv") {
                if (vtype == 4) { uniform_head_kv = (int)read_u32(); }
                else if (vtype == 5) { uniform_head_kv = read_i32(); }
                else if (vtype == 9) {
                    uint32_t at = read_u32(); uint64_t al = read_u64();
                    cfg.n_head_kv.resize(al);
                    for (uint64_t j = 0; j < al; ++j) cfg.n_head_kv[j] = (at == 4) ? (int)read_u32() : read_i32();
                } else skip_val(skip_val, vtype);
            }
            else if (key == "gemma4.attention.key_length" || key == "qwen35.attention.key_length" || key == "qwen35moe.attention.key_length") { cfg.head_dim = (int)read_u32(); }
            else if (key == "gemma4.attention.key_length_swa") { cfg.head_dim_swa = (int)read_u32(); }
            else if (key == "gemma4.rope.dimension_count" || key == "qwen35.rope.dimension_count" || key == "qwen35moe.rope.dimension_count") { cfg.rope_dim = (int)read_u32(); }
            else if (key == "gemma4.rope.dimension_count_swa") { cfg.rope_dim_swa = (int)read_u32(); }
            else if (key == "gemma4.rope.freq_base" || key == "qwen35.rope.freq_base" || key == "qwen35moe.rope.freq_base") { cfg.rope_freq_base = read_f32(); }
            else if (key == "gemma4.rope.freq_base_swa") { cfg.rope_freq_base_swa = read_f32(); }
            else if (key == "gemma4.attention.layer_norm_rms_epsilon" || key == "qwen35.attention.layer_norm_rms_epsilon" || key == "qwen35moe.attention.layer_norm_rms_epsilon") { cfg.rms_eps = read_f32(); }
            else if (key == "gemma4.final_logit_softcapping") { cfg.final_logit_softcap = read_f32(); }
            else if (key == "gemma4.attention.sliding_window") { cfg.sliding_window = (int)read_u32(); }
            else if (key == "gemma4.attention.shared_kv_layers") { cfg.shared_kv_layers = (int)read_u32(); }
            else if (key == "gemma4.embedding_length_per_layer_input") { cfg.n_embd_ple = (int)read_u32(); }
            else if (key == "qwen35.full_attention_interval" || key == "qwen35moe.full_attention_interval") { cfg.full_attention_interval = (int)read_u32(); }
            else if (key == "qwen35.ssm.conv_kernel" || key == "qwen35moe.ssm.conv_kernel") { cfg.ssm_conv_kernel = (int)read_u32(); }
            else if (key == "qwen35.ssm.state_size" || key == "qwen35moe.ssm.state_size") { cfg.ssm_state_size = (int)read_u32(); }
            else if (key == "qwen35.ssm.group_count" || key == "qwen35moe.ssm.group_count") { cfg.ssm_group_count = (int)read_u32(); }
            else if (key == "qwen35.ssm.time_step_rank" || key == "qwen35moe.ssm.time_step_rank") { cfg.ssm_time_step_rank = (int)read_u32(); }
            else if (key == "qwen35.ssm.inner_size" || key == "qwen35moe.ssm.inner_size") { cfg.ssm_inner_size = (int)read_u32(); }
            else if (key.find(".expert_count") != std::string::npos) { cfg.n_expert = (int)read_u32(); }
            else if (key.find(".expert_used_count") != std::string::npos) { cfg.n_expert_used = (int)read_u32(); }
            else if (key.find(".expert_feed_forward_length") != std::string::npos) { cfg.n_ff_exp = (int)read_u32(); }
            else if (key == "gemma4.attention.sliding_window_pattern" && vtype == 9) {
                uint32_t at = read_u32(); uint64_t al = read_u64(); (void)at;
                cfg.is_swa.resize(al);
                for (uint64_t j = 0; j < al; ++j) cfg.is_swa[j] = (read_u8() != 0);
            }
            else if (key == "tokenizer.ggml.model") { tok.model_type = read_str(); }
            else if (key == "tokenizer.chat_template") { cfg.chat_template = read_str(); }
            else if (key == "tokenizer.ggml.bos_token_id") { cfg.bos_id = (int)read_u32(); tok.bos_id = cfg.bos_id; }
            else if (key == "tokenizer.ggml.eos_token_id") { cfg.eos_id = (int)read_u32(); tok.eos_id = cfg.eos_id; }
            else if (key == "tokenizer.ggml.add_bos_token") { tok.add_bos = (read_u8() != 0); has_add_bos_kv = true; }
            else if (key == "tokenizer.ggml.tokens" && vtype == 9 && load_tokenizer) {
                uint32_t at = read_u32(); uint64_t al = read_u64(); (void)at;
                cfg.n_vocab = (int)al;
                tok.tokens.resize(al);
                for (uint64_t j = 0; j < al; ++j) tok.tokens[j] = read_str();
            }
            else if (key == "tokenizer.ggml.token_type" && vtype == 9 && load_tokenizer) {
                uint32_t at = read_u32(); uint64_t al = read_u64(); (void)at;
                tok.token_types.resize(al);
                for (uint64_t j = 0; j < al; ++j) tok.token_types[j] = read_i32();
            }
            else if (key == "tokenizer.ggml.merges" && vtype == 9 && load_tokenizer) {
                uint32_t at = read_u32(); uint64_t al = read_u64(); (void)at;
                tok.merge_rank.reserve(al * 2);
                for (uint64_t j = 0; j < al; ++j) {
                    std::string m = read_str();
                    tok.merge_rank.emplace(std::move(m), (int)j);
                }
            }
            else {
                skip_val(skip_val, vtype);
            }
        }

        if (cfg.n_head_kv.empty() && uniform_head_kv > 0) {
            cfg.n_head_kv.assign(cfg.n_layer, uniform_head_kv);
        }
        if (cfg.arch == "qwen35" || cfg.arch == "qwen35moe") {
            cfg.final_logit_softcap = 0.0f;
            if (!has_add_bos_kv) tok.add_bos = false;
        } else {
            if (cfg.bos_id < 0) { cfg.bos_id = 2; tok.bos_id = 2; }
            if (cfg.eos_id < 0) { cfg.eos_id = 106; tok.eos_id = 106; }
        }

        tensor_order.reserve(n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorInfo ti;
            ti.name = read_str();
            uint32_t ndim = read_u32();
            ti.dims.resize(ndim);
            ti.nelems = 1;
            for (uint32_t d = 0; d < ndim; ++d) {
                ti.dims[d] = read_u64();
                ti.nelems *= ti.dims[d];
            }
            ti.type = read_u32();
            ti.offset = read_u64();
            size_t be, bb;
            ggml_type_block_info(ti.type, be, bb);
            ti.nbytes = (ti.nelems / be) * bb;
            tensor_order.push_back(ti.name);
            tensors[ti.name] = std::move(ti);
        }

        int64_t pos = yoke_ftell64(fp);
        data_offset = ((uint64_t)pos + alignment - 1) / alignment * alignment;
        fp_guard.reset();

        if (load_tokenizer) tok.build_indices();
        if (cfg.n_vocab == 0 && tensors.count("token_embd.weight")) {
            cfg.n_vocab = (int)tensors["token_embd.weight"].dims[1];
        }

        // Build EOG (end-of-generation) token list dynamically from vocabulary + metadata (never include bos_id!)
        cfg.eog_ids.clear();
        auto add_eog = [&](int id) {
            if (id >= 0 && std::find(cfg.eog_ids.begin(), cfg.eog_ids.end(), id) == cfg.eog_ids.end()) {
                cfg.eog_ids.push_back(id);
            }
        };
        if (cfg.eos_id >= 0) add_eog(cfg.eos_id);
        if (load_tokenizer) {
            static const char* EOG_NAMES[] = {
                "<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<turn|>", "<end_of_turn>", "<eos>"
            };
            for (const char* en : EOG_NAMES) {
                auto it = tok.token_to_id.find(en);
                if (it != tok.token_to_id.end()) add_eog(it->second);
            }
        } else if (cfg.arch == "gemma4") {
            add_eog(1);
            add_eog(106);
        }
    }

    const TensorInfo* find(const std::string& name) const {
        auto it = tensors.find(name);
        return (it == tensors.end()) ? nullptr : &it->second;
    }

    void read_tensor(const TensorInfo& ti, void* dst) const {
        file.pread(data_offset + ti.offset, dst, ti.nbytes);
    }

    void read_tensor_rows(const TensorInfo& ti, int row_start, int row_count, void* dst) const {
        uint64_t cols = ti.dims[0];
        size_t be, bb;
        ggml_type_block_info(ti.type, be, bb);
        uint64_t row_bytes = (cols / be) * bb;
        file.pread(data_offset + ti.offset + (uint64_t)row_start * row_bytes, dst, (size_t)row_count * row_bytes);
    }
};

} // namespace yoke
