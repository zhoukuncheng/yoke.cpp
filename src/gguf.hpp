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
#include <stdexcept>
#include <algorithm>
#include <memory>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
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

// Fast direct file reader (zero OS page-cache bloat for huge tables, uses Win32 ReadFile with OVERLAPPED offset)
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
            std::fseek(fp_, (long)off, SEEK_SET);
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

    // Encode text segment (no special token splitting) using BPE merges
    void encode_plain(const std::string& text, std::vector<int>& out) const {
        if (text.empty()) return;
        if (model_type == "gpt2") {
            // Pre-split into words (spaces attached to following word) for fast, accurate Qwen/GPT-2 BPE!
            std::vector<std::string> pieces;
            size_t i = 0;
            while (i < text.size()) {
                size_t j = i;
                if (text[j] == '\n' || text[j] == '\r') {
                    while (j < text.size() && (text[j] == '\n' || text[j] == '\r')) j++;
                } else {
                    if (text[j] == ' ') j++;
                    if (j < text.size()) {
                        unsigned char c = (unsigned char)text[j];
                        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) {
                            while (j < text.size() && (((unsigned char)text[j] >= 'A' && (unsigned char)text[j] <= 'Z') ||
                                                       ((unsigned char)text[j] >= 'a' && (unsigned char)text[j] <= 'z'))) j++;
                        } else if (c >= '0' && c <= '9') {
                            j++; // Qwen splits digits 1-by-1
                        } else if (c >= 0x80) {
                            // UTF-8 multi-byte char (e.g. CJK)
                            size_t cl = ((c & 0xE0) == 0xC0) ? 2 : ((c & 0xF0) == 0xE0) ? 3 : 4;
                            j = std::min(text.size(), j + cl);
                        } else {
                            j++;
                        }
                    }
                }
                pieces.push_back(text.substr(i, j - i));
                i = j;
            }
            for (const auto& piece : pieces) {
                std::vector<std::string> syms;
                syms.reserve(piece.size());
                for (unsigned char b : piece) syms.push_back(byte_to_utf8[b]);
                while (syms.size() >= 2) {
                    int best_rank = INT32_MAX, best_idx = -1;
                    for (int k = 0; k + 1 < (int)syms.size(); ++k) {
                        auto it = merge_rank.find(syms[k] + " " + syms[k + 1]);
                        if (it != merge_rank.end() && it->second < best_rank) {
                            best_rank = it->second; best_idx = k;
                        }
                    }
                    if (best_idx < 0) break;
                    syms[best_idx] += syms[best_idx + 1];
                    syms.erase(syms.begin() + best_idx + 1);
                }
                for (const auto& s : syms) {
                    auto it = token_to_id.find(s);
                    if (it != token_to_id.end()) out.push_back(it->second);
                }
            }
            return;
        }

        // Gemma 4 SentencePiece-style BPE
        std::string norm;
        norm.reserve(text.size() * 2);
        for (unsigned char c : text) {
            if (c == ' ') {
                norm.push_back((char)0xE2); norm.push_back((char)0x96); norm.push_back((char)0x81);
            } else norm.push_back((char)c);
        }
        std::vector<std::string> syms;
        for (size_t i = 0; i < norm.size();) {
            unsigned char c = (unsigned char)norm[i];
            size_t len = ((c & 0xE0) == 0xC0) ? 2 : ((c & 0xF0) == 0xE0) ? 3 : ((c & 0xF8) == 0xF0) ? 4 : 1;
            if (i + len > norm.size()) len = norm.size() - i;
            syms.push_back(norm.substr(i, len));
            i += len;
        }
        while (syms.size() >= 2) {
            int best_rank = INT32_MAX, best_idx = -1;
            for (int i = 0; i + 1 < (int)syms.size(); ++i) {
                auto it = merge_rank.find(syms[i] + " " + syms[i + 1]);
                if (it != merge_rank.end() && it->second < best_rank) {
                    best_rank = it->second; best_idx = i;
                }
            }
            if (best_idx < 0) break;
            syms[best_idx] += syms[best_idx + 1];
            syms.erase(syms.begin() + best_idx + 1);
        }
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
                    _fseeki64(fp, (int64_t)(sz[at] * al), SEEK_CUR);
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

        int64_t pos = _ftelli64(fp);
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
