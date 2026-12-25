#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <chrono>
#include <thread>
#include <atomic>
#include <algorithm>
#include <stdexcept>
#include <immintrin.h>
#include "gguf.hpp"
#include "engine_base.hpp"
#include "quant.hpp"
#include "cuda_runtime.hpp"
#include "cuda_kernels.hpp"
#include "cuda_kernels_extra.hpp"
#include "igpu_opencl.hpp"

namespace yoke {

struct SoAWeight {
    uint32_t type = 0; // IQ4_XS, Q4_K, Q5_K, F16, BF16, F32
    int M = 0;
    int K = 0;
    CUdeviceptr d_qs = 0;
    CUdeviceptr d_qh = 0;
    CUdeviceptr d_hdr = 0;
};

struct HostSoAWeight {
    uint32_t type = 0;
    int M = 0;
    int K = 0;
    std::vector<uint8_t> qs;
    std::vector<uint8_t> qh;
    std::vector<uint8_t> hdr;
};

struct LayerWeights {
    bool is_swa = true;
    int head_dim = 256;
    int n_kv = 8;
    bool owns_kv = true;
    int kv_src = 0;
    bool has_v = true;
    float layer_scale = 1.0f;

    CUdeviceptr attn_norm = 0;
    CUdeviceptr attn_q_norm = 0;
    CUdeviceptr attn_k_norm = 0;
    CUdeviceptr post_attn_norm = 0;
    CUdeviceptr ffn_norm = 0;
    CUdeviceptr post_ffw_norm = 0;
    CUdeviceptr post_norm = 0;

    SoAWeight wq, wk, wv, wo;

    int ffn_dgpu = 0;
    int ffn_igpu = 0;
    SoAWeight w_gate, w_up, w_down;

    cl_mem igpu_w_gate = nullptr;
    cl_mem igpu_w_up = nullptr;
    cl_mem igpu_w_down = nullptr;
    HostSoAWeight ig_soa_gate, ig_soa_up, ig_soa_down;

    SoAWeight w_inp_gate; // [n_ple, n_embd] F16
    SoAWeight w_proj;     // [n_embd, n_ple] F16
};

struct KVCacheLayer {
    int ring_size = 0;
    int n_kv = 0;
    int head_dim = 0;
    CUdeviceptr k_q = 0;
    CUdeviceptr k_d = 0;
    CUdeviceptr v_q = 0;
    CUdeviceptr v_d = 0;
};

class Gemma4Engine : public EngineBase {
public:
    GGUFFile gguf;
    Gemma4Config cfg;
    CudaRuntime cu;
    IgpuOpenCL igpu;
    EngineOptions opt;

    std::vector<LayerWeights> layers;
    std::vector<KVCacheLayer> kv_cache;
    std::vector<int> igpu_split_layers; // ordered list of layers split with AMD 680M

    CUdeviceptr d_output_norm = 0;
    CUdeviceptr d_rope_freqs = 0;
    SoAWeight w_token_embd_dgpu;
    int vocab_dgpu = 0;
    int vocab_igpu = 0;
    cl_mem igpu_w_lm_head = nullptr;

    SoAWeight w_ple_model_proj;
    CUdeviceptr d_ple_proj_norm = 0;
    NvmeRowCache ple_nvme_cache;
    NvmeRowCache embd_nvme_cache;

    int prefill_batch = 64;
    CUdeviceptr d_x_fp16 = 0;
    CUdeviceptr d_ff_up = 0;
    CUdeviceptr d_h = 0;
    CUdeviceptr d_xq = 0;
    CUdeviceptr d_q = 0;
    CUdeviceptr d_k = 0;
    CUdeviceptr d_v = 0;
    CUdeviceptr d_attn_out = 0;
    CUdeviceptr d_attn_part_out = 0; // [n_head, 8, max_head_dim] (256 KB, stays in L2!)
    CUdeviceptr d_attn_part_ml = 0;  // [n_head, 8, 2]
    CUdeviceptr d_sub = 0;
    CUdeviceptr d_ff_mid = 0;
    CUdeviceptr d_ple_all = 0;
    CUdeviceptr d_ple_model_out = 0;
    CUdeviceptr d_ple_gate = 0;
    CUdeviceptr d_ple_proj = 0;
    CUdeviceptr d_lm_bval = 0;
    CUdeviceptr d_lm_bidx = 0;
    CUdeviceptr d_logits = 0;
    CUdeviceptr d_ig_qs = 0;
    CUdeviceptr d_ig_hdr = 0;
    int lm_blocks = 0;

    // Zero-copy pinned mapped host <-> CUDA <-> AMD 680M OpenCL control & data!
    volatile int* h_ctrl = nullptr;    // [0]=token_id, [1]=pos, [2]=out_tok, [3]=step_seq
    CUdeviceptr d_ctrl = 0;
    volatile int* h_flags = nullptr;   // [0]=x_ready (GPU->CPU), [1]=igpu_done (CPU->GPU)
    CUdeviceptr d_flags = 0;
    float* h_out_val = nullptr;
    CUdeviceptr d_out_val = 0;

    float* h_shared_x = nullptr;
    CUdeviceptr d_shared_x = 0;
    cl_mem cl_shared_x = nullptr;

    float* h_shared_partial = nullptr;
    CUdeviceptr d_shared_partial = 0;
    cl_mem cl_shared_partial = nullptr;

    cl_mem cl_ffn_mid = nullptr;
    cl_mem cl_lm_val = nullptr;
    cl_mem cl_lm_idx = nullptr;
    cl_mem cl_lm_logits = nullptr;
    int igpu_lm_groups = 0;
    std::vector<float> h_igpu_lm_val;
    std::vector<int> h_igpu_lm_idx;

    float* h_tok_ple = nullptr;
    CUdeviceptr d_tok_ple = 0;
    float* h_embd_in = nullptr;
    CUdeviceptr d_embd_in = 0;
    int* h_prefill_toks = nullptr;
    CUdeviceptr d_prefill_toks = 0;

    // Unified CUDA Graph (works for BOTH Single-GPU AND Dual-GPU!)
    CUgraph decode_graph = nullptr;
    CUgraphExec decode_graph_exec = nullptr;
    bool graph_captured = false;
    int step_seq_counter = 0;

    // Dedicated iGPU background worker thread (avoids thread spawn overhead!)
    std::thread igpu_thread;
    std::atomic<int> igpu_cmd_seq{0};
    std::atomic<int> igpu_done_seq{0};
    std::atomic<bool> igpu_stop{false};
    std::atomic<bool> igpu_failed{false};
    std::string igpu_error;
    bool igpu_thread_started = false;

    size_t vram_weights_bytes = 0;
    size_t vram_kv_bytes = 0;
    size_t vram_scratch_bytes = 0;
    size_t igpu_weights_bytes = 0;
    size_t nvme_saved_bytes = 0;

    ~Gemma4Engine() {
        if (igpu_thread_started) {
            igpu_stop.store(true, std::memory_order_release);
            if (igpu_thread.joinable()) igpu_thread.join();
        }
        if (decode_graph_exec && cu.ctx && cu.cuGraphExecDestroy) {
            if (cu.cuCtxSetCurrent) cu.cuCtxSetCurrent(cu.ctx);
            cu.cuGraphExecDestroy(decode_graph_exec);
            decode_graph_exec = nullptr;
        }
        if (decode_graph && cu.ctx && cu.cuGraphDestroy) {
            cu.cuGraphDestroy(decode_graph);
            decode_graph = nullptr;
        }
    }

    void init(const std::string& model_path, const EngineOptions& options) override {
        opt = options;
        auto t0 = std::chrono::steady_clock::now();

        gguf.load(model_path, true);
        cfg = gguf.cfg;
        if (cfg.arch != "gemma4") {
            throw std::runtime_error("Expected gemma4 GGUF, got: " + cfg.arch);
        }

        cu.init(0);
        cu.compile_kernels(YOKE_CUDA_KERNELS, {
            "embed_q4_k_soa", "rmsnorm_to_q8_1", "quantize_fp32_to_q8_1",
            "gemv_iq4_xs_soa_1r", "gemv_iq4_xs_soa_2r", "gemv_iq4_xs_soa_fused_geglu",
            "gemm_iq4_xs_soa_batched", "gemm_iq4_xs_soa_fused_geglu_batched",
            "gemv_q4_k_soa", "final_argmax_reduce", "gemv_q5_k_soa",
            "gemv_fp16", "gemv_fp16_ple_gate", "gemv_bf16_ple_proj",
            "qk_norm_rope_kv_write", "flash_decode_attn",
            "flash_decode_splitk_p1", "flash_decode_splitk_p2",
            "post_norm_residual", "post_norm_residual_and_next_q8",
            "copy_f32", "ple_geglu_mul",
            "embed_q4_k_soa_batched", "rmsnorm_to_q8_1_batched",
            "post_norm_residual_batched", "qk_norm_rope_kv_write_batched",
            "flash_prefill_attn"
        });
        cu.compile_kernels(YOKE_EXTRA_CUDA_KERNELS, {
            "gemm_iq4_xs_tc_int8", "gemm_q5_k_tc_int8", "gemm_f16_bf16_tc",
            "geglu_to_q8_1_batched", "fp32_to_fp16_batched", "add_residual_batched",
            "ple_combine_batched", "ple_gate_mul_to_fp16_batched"
        });

        bool want_igpu = (opt.igpu_split > 0.0f || opt.lm_igpu_split > 0.0f);
        if (want_igpu) {
            if (!igpu.init()) {
                std::fprintf(stderr, "[Warn] AMD/Intel OpenCL iGPU unavailable; falling back to single-GPU CUDA\n");
                opt.igpu_split = 0.0f;
                opt.lm_igpu_split = 0.0f;
                want_igpu = false;
            }
        }

        if (!opt.quiet) {
            std::printf("[Yoke] Model : %s (%d layers, embd=%d, ff=%d, vocab=%d, PLE=%d, sharedKV=%d)\n",
                        cfg.name.c_str(), cfg.n_layer, cfg.n_embd, cfg.n_ff, cfg.n_vocab, cfg.n_embd_ple, cfg.shared_kv_layers);
            std::printf("[Yoke] GPU 0 : %s (SM %d.%d, %d SMs, %.2f GiB VRAM)\n",
                        cu.device_name.c_str(), cu.cc_major, cu.cc_minor, cu.sm_count, cu.total_vram / (1024.0*1024.0*1024.0));
            if (want_igpu) {
                std::printf("[Yoke] GPU 1 : %s (Zero-Copy UMA OpenCL, ffn_split=%.0f%% stride=%d, lm_split=%.0f%%)\n",
                            igpu.device_name.c_str(), opt.igpu_split * 100.0f, opt.igpu_stride, opt.lm_igpu_split * 100.0f);
            }
        }

        load_weights();
        alloc_kv_and_scratch();

        if (!igpu_split_layers.empty() || vocab_igpu > 0) {
            start_igpu_worker();
        }

        auto t1 = std::chrono::steady_clock::now();
        double load_s = std::chrono::duration<double>(t1 - t0).count();
        auto [free_v, tot_v] = cu.vram_info();

        if (!opt.quiet) {
            std::printf("[Yoke] Loaded in %.2fs | dGPU VRAM: weights=%.1f MiB, KV(%s)=%.1f MiB, scratch=%.1f MiB (free=%.0f MiB)\n",
                        load_s,
                        vram_weights_bytes / 1048576.0,
                        opt.kv_q4 ? "Q4_0" : "Q8_0",
                        vram_kv_bytes / 1048576.0,
                        vram_scratch_bytes / 1048576.0,
                        free_v / 1048576.0);
            if (igpu_weights_bytes > 0) {
                std::printf("[Yoke] iGPU UMA weights: %.1f MiB (%zu split layers + lm=%d rows)\n",
                            igpu_weights_bytes / 1048576.0, igpu_split_layers.size(), vocab_igpu);
            }
            if (nvme_saved_bytes > 0) {
                std::printf("[Yoke] NVMe Streaming Cache: %.1f MiB table kept on SSD (LRU budget=%zu MiB)\n",
                            nvme_saved_bytes / 1048576.0, opt.nvme_cache_mb);
            }
        }
    }

    void start_igpu_worker() {
        igpu_thread_started = true;
        igpu_thread = std::thread([this]() {
            int last_seq = 0;
            while (!igpu_stop.load(std::memory_order_acquire)) {
                int seq = igpu_cmd_seq.load(std::memory_order_acquire);
                if (seq == last_seq) {
                    _mm_pause();
                    continue;
                }
                last_seq = seq;

                try {
                    // Execute each split FFN layer concurrently with NVIDIA dGPU CUDA Graph!
                    for (size_t idx = 0; idx < igpu_split_layers.size(); ++idx) {
                        int l = igpu_split_layers[idx];
                        int target = seq + (int)idx + 1;
                        while (h_flags[0] < target) {
                            if (igpu_stop.load(std::memory_order_relaxed)) return;
                            _mm_pause();
                        }
                        _mm_lfence();
                        const LayerWeights& lw = layers[l];
                        igpu.run_ffn_slice(lw.igpu_w_gate, lw.igpu_w_up, lw.igpu_w_down,
                                           cl_shared_x, cl_ffn_mid, cl_shared_partial,
                                           lw.ffn_igpu, cfg.n_embd);
                        igpu.finish();
                        _mm_sfence();
                        h_flags[1] = target; // Zero-latency wake dGPU CUDA Graph!
                    }

                    // Execute LM-head horizontal slice concurrently with dGPU!
                    if (vocab_igpu > 0) {
                        int target = seq + 400;
                        while (h_flags[0] < target) {
                            if (igpu_stop.load(std::memory_order_relaxed)) return;
                            _mm_pause();
                        }
                        _mm_lfence();
                        // Single-pass softcapped logits + group argmax (matches dGPU softcapped logits & eliminates 2nd LM-head pass!)
                        igpu.launch_lm_head_slice(igpu_w_lm_head, cl_shared_x, cl_lm_val, cl_lm_idx,
                                                  vocab_igpu, cfg.n_embd, vocab_dgpu, cfg.final_logit_softcap, cl_lm_logits);
                        igpu.read_buf(cl_lm_val, h_igpu_lm_val.data(), (size_t)igpu_lm_groups * 4, false);
                        igpu.read_buf(cl_lm_idx, h_igpu_lm_idx.data(), (size_t)igpu_lm_groups * 4, false);
                        igpu.finish();
                    }
                } catch (const std::exception& e) {
                    igpu_error = e.what();
                    igpu_failed.store(true, std::memory_order_release);
                    h_flags[1] = -1; // Abort sentinel wakes dGPU wait loop immediately!
                    _mm_sfence();
                    igpu_done_seq.store(seq, std::memory_order_release);
                    return;
                }

                igpu_done_seq.store(seq, std::memory_order_release);
            }
        });
    }

    SoAWeight upload_soa_weight(const TensorInfo& ti, std::vector<uint8_t>& tmp_raw,
                                std::vector<uint8_t>& tmp_qs, std::vector<uint8_t>& tmp_qh,
                                std::vector<uint8_t>& tmp_hdr, bool f32_to_f16 = false) {
        SoAWeight w;
        w.K = (int)ti.dims[0];
        w.M = (int)ti.dims[1];
        w.type = ti.type;
        tmp_raw.resize(ti.nbytes);
        gguf.read_tensor(ti, tmp_raw.data());

        if (ti.type == GGML_TYPE_IQ4_XS) {
            size_t nb = ti.nelems / 256;
            tmp_qs.resize(nb * 128);
            tmp_hdr.resize(nb * 8);
            repack_iq4_xs_to_soa(tmp_raw.data(), tmp_qs.data(), tmp_hdr.data(), nb);
            w.d_qs = cu.alloc(tmp_qs.size());
            w.d_hdr = cu.alloc(tmp_hdr.size());
            cu.h2d(w.d_qs, tmp_qs.data(), tmp_qs.size());
            cu.h2d(w.d_hdr, tmp_hdr.data(), tmp_hdr.size());
            vram_weights_bytes += tmp_qs.size() + tmp_hdr.size();
        } else if (ti.type == GGML_TYPE_Q4_K) {
            size_t nb = ti.nelems / 256;
            tmp_qs.resize(nb * 128);
            tmp_hdr.resize(nb * 16);
            repack_q4_k_to_soa(tmp_raw.data(), tmp_qs.data(), tmp_hdr.data(), nb);
            w.d_qs = cu.alloc(tmp_qs.size());
            w.d_hdr = cu.alloc(tmp_hdr.size());
            cu.h2d(w.d_qs, tmp_qs.data(), tmp_qs.size());
            cu.h2d(w.d_hdr, tmp_hdr.data(), tmp_hdr.size());
            vram_weights_bytes += tmp_qs.size() + tmp_hdr.size();
        } else if (ti.type == GGML_TYPE_Q5_K) {
            size_t nb = ti.nelems / 256;
            tmp_qs.resize(nb * 128);
            tmp_qh.resize(nb * 32);
            tmp_hdr.resize(nb * 16);
            repack_q5_k_to_soa(tmp_raw.data(), tmp_qs.data(), tmp_qh.data(), tmp_hdr.data(), nb);
            w.d_qs = cu.alloc(tmp_qs.size());
            w.d_qh = cu.alloc(tmp_qh.size());
            w.d_hdr = cu.alloc(tmp_hdr.size());
            cu.h2d(w.d_qs, tmp_qs.data(), tmp_qs.size());
            cu.h2d(w.d_qh, tmp_qh.data(), tmp_qh.size());
            cu.h2d(w.d_hdr, tmp_hdr.data(), tmp_hdr.size());
            vram_weights_bytes += tmp_qs.size() + tmp_qh.size() + tmp_hdr.size();
        } else if (ti.type == GGML_TYPE_F32 && f32_to_f16) {
            w.type = GGML_TYPE_F16;
            const float* fp = reinterpret_cast<const float*>(tmp_raw.data());
            std::vector<uint16_t> h16(ti.nelems);
            for (size_t i = 0; i < ti.nelems; ++i) h16[i] = fp32_to_fp16(fp[i]);
            w.d_qs = cu.alloc(h16.size() * 2);
            cu.h2d(w.d_qs, h16.data(), h16.size() * 2);
            vram_weights_bytes += h16.size() * 2;
        } else {
            w.d_qs = cu.alloc(ti.nbytes);
            cu.h2d(w.d_qs, tmp_raw.data(), ti.nbytes);
            vram_weights_bytes += ti.nbytes;
        }
        return w;
    }

    CUdeviceptr upload_f32_1d(const std::string& name) {
        const TensorInfo* ti = gguf.find(name);
        if (!ti) return 0;
        std::vector<uint8_t> buf(ti->nbytes);
        gguf.read_tensor(*ti, buf.data());
        CUdeviceptr p = cu.alloc(ti->nbytes);
        cu.h2d(p, buf.data(), ti->nbytes);
        vram_weights_bytes += ti->nbytes;
        return p;
    }

    void load_weights() {
        std::vector<uint8_t> tmp_raw, tmp_qs, tmp_qh, tmp_hdr;

        d_output_norm = upload_f32_1d("output_norm.weight");
        d_rope_freqs  = upload_f32_1d("rope_freqs.weight");

        const TensorInfo* te = gguf.find("token_embd.weight");
        if (!te) throw std::runtime_error("Missing token_embd.weight");
        if (te->type != GGML_TYPE_Q4_K) {
            throw std::runtime_error("Gemma4Engine currently requires Q4_K token_embd.weight (as in IQ4_XS GGUFs), got GGML type " +
                                     std::to_string(te->type));
        }
        int n_vocab = (int)te->dims[1];
        int n_embd = (int)te->dims[0];
        size_t te_row_bytes = (size_t)(n_embd / 256) * 144;

        embd_nvme_cache.init(&gguf.file, gguf.data_offset + te->offset, te_row_bytes, 4ULL * 1024 * 1024, (size_t)n_vocab);

        vocab_igpu = (opt.lm_igpu_split > 0.0f && igpu.available)
                         ? ((int)(n_vocab * opt.lm_igpu_split) / 256) * 256
                         : 0;
        vocab_dgpu = n_vocab - vocab_igpu;

        {
            int nb_row = n_embd / 256;
            size_t d_qs_tot = (size_t)vocab_dgpu * nb_row * 128;
            size_t d_hdr_tot = (size_t)vocab_dgpu * nb_row * 16;
            w_token_embd_dgpu.type = GGML_TYPE_Q4_K;
            w_token_embd_dgpu.M = vocab_dgpu;
            w_token_embd_dgpu.K = n_embd;
            w_token_embd_dgpu.d_qs = cu.alloc(d_qs_tot);
            w_token_embd_dgpu.d_hdr = cu.alloc(d_hdr_tot);
            vram_weights_bytes += d_qs_tot + d_hdr_tot;

            const int chunk_rows = 16384;
            for (int r0 = 0; r0 < vocab_dgpu; r0 += chunk_rows) {
                int rc = std::min(chunk_rows, vocab_dgpu - r0);
                size_t nb = (size_t)rc * nb_row;
                tmp_raw.resize(nb * 144);
                tmp_qs.resize(nb * 128);
                tmp_hdr.resize(nb * 16);
                gguf.read_tensor_rows(*te, r0, rc, tmp_raw.data());
                repack_q4_k_to_soa(tmp_raw.data(), tmp_qs.data(), tmp_hdr.data(), nb);
                cu.h2d(w_token_embd_dgpu.d_qs + (size_t)r0 * nb_row * 128, tmp_qs.data(), tmp_qs.size());
                cu.h2d(w_token_embd_dgpu.d_hdr + (size_t)r0 * nb_row * 16, tmp_hdr.data(), tmp_hdr.size());
            }
        }
        if (vocab_igpu > 0) {
            size_t bytes = (size_t)vocab_igpu * te_row_bytes;
            tmp_raw.resize(bytes);
            gguf.read_tensor_rows(*te, vocab_dgpu, vocab_igpu, tmp_raw.data());
            igpu_w_lm_head = igpu.alloc_uma_ro(tmp_raw.data(), bytes);
            igpu_weights_bytes += bytes;
        }

        if (cfg.n_embd_ple > 0) {
            const TensorInfo* ple_te = gguf.find("per_layer_token_embd.weight");
            if (!ple_te) throw std::runtime_error("Missing per_layer_token_embd.weight");
            if (ple_te->type != GGML_TYPE_Q5_K) {
                throw std::runtime_error("Gemma4Engine requires Q5_K per_layer_token_embd.weight, got GGML type " +
                                         std::to_string(ple_te->type));
            }
            size_t ple_row_bytes = (size_t)(ple_te->dims[0] / 256) * 176;
            ple_nvme_cache.init(&gguf.file, gguf.data_offset + ple_te->offset, ple_row_bytes,
                                opt.nvme_cache_mb * 1024ULL * 1024ULL, (size_t)ple_te->dims[1]);
            nvme_saved_bytes += ple_te->nbytes;

            const TensorInfo* ple_mp = gguf.find("per_layer_model_proj.weight");
            w_ple_model_proj = upload_soa_weight(*ple_mp, tmp_raw, tmp_qs, tmp_qh, tmp_hdr);
            d_ple_proj_norm = upload_f32_1d("per_layer_proj_norm.weight");
        }

        layers.resize(cfg.n_layer);
        igpu_split_layers.clear();
        int kv_layers = cfg.n_layer - cfg.shared_kv_layers;

        for (int l = 0; l < cfg.n_layer; ++l) {
            LayerWeights& lw = layers[l];
            std::string pfx = "blk." + std::to_string(l) + ".";
            lw.is_swa = cfg.is_swa[l];
            lw.head_dim = lw.is_swa ? cfg.head_dim_swa : cfg.head_dim;
            lw.n_kv = cfg.n_head_kv[l];
            lw.owns_kv = (l < kv_layers);
            lw.kv_src = cfg.kv_source_layer(l);

            lw.attn_norm      = upload_f32_1d(pfx + "attn_norm.weight");
            lw.attn_q_norm    = upload_f32_1d(pfx + "attn_q_norm.weight");
            lw.post_attn_norm = upload_f32_1d(pfx + "post_attention_norm.weight");
            lw.ffn_norm       = upload_f32_1d(pfx + "ffn_norm.weight");
            lw.post_ffw_norm  = upload_f32_1d(pfx + "post_ffw_norm.weight");

            if (const TensorInfo* ls = gguf.find(pfx + "layer_output_scale.weight")) {
                gguf.read_tensor(*ls, &lw.layer_scale);
            }

            auto require_proj_quant = [](const TensorInfo& ti) {
                if (ti.type != GGML_TYPE_IQ4_XS && ti.type != GGML_TYPE_Q5_K) {
                    throw std::runtime_error("Unsupported quantization type " + std::to_string(ti.type) +
                                             " for tensor '" + ti.name + "' (Gemma4Engine requires IQ4_XS or Q5_K)");
                }
            };
            const TensorInfo* twq = gguf.find(pfx + "attn_q.weight");
            const TensorInfo* two = gguf.find(pfx + "attn_output.weight");
            if (!twq || !two) throw std::runtime_error("Missing attention Q/O weights in layer " + std::to_string(l));
            require_proj_quant(*twq); require_proj_quant(*two);
            lw.wq = upload_soa_weight(*twq, tmp_raw, tmp_qs, tmp_qh, tmp_hdr);
            lw.wo = upload_soa_weight(*two, tmp_raw, tmp_qs, tmp_qh, tmp_hdr);

            if (lw.owns_kv) {
                lw.attn_k_norm = upload_f32_1d(pfx + "attn_k_norm.weight");
                const TensorInfo* twk = gguf.find(pfx + "attn_k.weight");
                if (!twk) throw std::runtime_error("Missing attn_k.weight in layer " + std::to_string(l));
                require_proj_quant(*twk);
                lw.wk = upload_soa_weight(*twk, tmp_raw, tmp_qs, tmp_qh, tmp_hdr);
                if (const TensorInfo* tv = gguf.find(pfx + "attn_v.weight")) {
                    require_proj_quant(*tv);
                    lw.has_v = true;
                    lw.wv = upload_soa_weight(*tv, tmp_raw, tmp_qs, tmp_qh, tmp_hdr);
                } else {
                    lw.has_v = false;
                }
            }

            const TensorInfo* tg = gguf.find(pfx + "ffn_gate.weight");
            const TensorInfo* tu = gguf.find(pfx + "ffn_up.weight");
            const TensorInfo* td = gguf.find(pfx + "ffn_down.weight");
            if (!tg || !tu || !td) throw std::runtime_error("Missing FFN weights in layer " + std::to_string(l));
            if (tg->type != GGML_TYPE_IQ4_XS || tu->type != GGML_TYPE_IQ4_XS) {
                throw std::runtime_error("Gemma4Engine fused GeGLU requires IQ4_XS for ffn_gate/ffn_up (got types " +
                                         std::to_string(tg->type) + "/" + std::to_string(tu->type) + " in layer " +
                                         std::to_string(l) + ")");
            }
            require_proj_quant(*td);
            if (opt.igpu_split > 0.0f && td->type != GGML_TYPE_IQ4_XS) {
                throw std::runtime_error("Gemma4Engine Dual-GPU --igpu-split requires IQ4_XS ffn_down in layer " + std::to_string(l));
            }

            bool split_this = (opt.igpu_split > 0.0f && igpu.available && (l % std::max(1, opt.igpu_stride) == 0));
            lw.ffn_igpu = split_this ? ((int)(cfg.n_ff * opt.igpu_split) / 256) * 256 : 0;
            lw.ffn_dgpu = cfg.n_ff - lw.ffn_igpu;

            if (lw.ffn_igpu == 0) {
                lw.w_gate = upload_soa_weight(*tg, tmp_raw, tmp_qs, tmp_qh, tmp_hdr);
                lw.w_up   = upload_soa_weight(*tu, tmp_raw, tmp_qs, tmp_qh, tmp_hdr);
                lw.w_down = upload_soa_weight(*td, tmp_raw, tmp_qs, tmp_qh, tmp_hdr);
            } else {
                igpu_split_layers.push_back(l);
                int nb_e = cfg.n_embd / 256;
                auto split_row_iq4 = [&](const TensorInfo& ti, SoAWeight& dgpu_w, cl_mem& igpu_buf, HostSoAWeight& ig_soa) {
                    size_t nb_d = (size_t)lw.ffn_dgpu * nb_e;
                    tmp_raw.resize(nb_d * 136);
                    tmp_qs.resize(nb_d * 128);
                    tmp_hdr.resize(nb_d * 8);
                    gguf.read_tensor_rows(ti, 0, lw.ffn_dgpu, tmp_raw.data());
                    repack_iq4_xs_to_soa(tmp_raw.data(), tmp_qs.data(), tmp_hdr.data(), nb_d);
                    dgpu_w.type = GGML_TYPE_IQ4_XS;
                    dgpu_w.M = lw.ffn_dgpu; dgpu_w.K = cfg.n_embd;
                    dgpu_w.d_qs = cu.alloc(tmp_qs.size());
                    dgpu_w.d_hdr = cu.alloc(tmp_hdr.size());
                    cu.h2d(dgpu_w.d_qs, tmp_qs.data(), tmp_qs.size());
                    cu.h2d(dgpu_w.d_hdr, tmp_hdr.data(), tmp_hdr.size());
                    vram_weights_bytes += tmp_qs.size() + tmp_hdr.size();

                    size_t nb_i = (size_t)lw.ffn_igpu * nb_e;
                    tmp_raw.resize(nb_i * 136);
                    gguf.read_tensor_rows(ti, lw.ffn_dgpu, lw.ffn_igpu, tmp_raw.data());
                    igpu_buf = igpu.alloc_uma_ro(tmp_raw.data(), tmp_raw.size());
                    igpu_weights_bytes += tmp_raw.size();

                    ig_soa.type = GGML_TYPE_IQ4_XS;
                    ig_soa.M = lw.ffn_igpu; ig_soa.K = cfg.n_embd;
                    ig_soa.qs.resize(nb_i * 128);
                    ig_soa.hdr.resize(nb_i * 8);
                    repack_iq4_xs_to_soa(tmp_raw.data(), ig_soa.qs.data(), ig_soa.hdr.data(), nb_i);
                };
                split_row_iq4(*tg, lw.w_gate, lw.igpu_w_gate, lw.ig_soa_gate);
                split_row_iq4(*tu, lw.w_up,   lw.igpu_w_up,   lw.ig_soa_up);

                tmp_raw.resize(td->nbytes);
                gguf.read_tensor(*td, tmp_raw.data());
                int nb_dgpu = lw.ffn_dgpu / 256;
                int nb_igpu = lw.ffn_igpu / 256;

                tmp_qs.resize((size_t)cfg.n_embd * nb_dgpu * 128);
                tmp_hdr.resize((size_t)cfg.n_embd * nb_dgpu * 8);
                extract_iq4_xs_col_slice_soa(tmp_raw.data(), cfg.n_embd, cfg.n_ff, 0, nb_dgpu,
                                             tmp_qs.data(), tmp_hdr.data());
                lw.w_down.type = GGML_TYPE_IQ4_XS;
                lw.w_down.M = cfg.n_embd; lw.w_down.K = lw.ffn_dgpu;
                lw.w_down.d_qs = cu.alloc(tmp_qs.size());
                lw.w_down.d_hdr = cu.alloc(tmp_hdr.size());
                cu.h2d(lw.w_down.d_qs, tmp_qs.data(), tmp_qs.size());
                cu.h2d(lw.w_down.d_hdr, tmp_hdr.data(), tmp_hdr.size());
                vram_weights_bytes += tmp_qs.size() + tmp_hdr.size();

                std::vector<uint8_t> igpu_down((size_t)cfg.n_embd * nb_igpu * 136);
                extract_iq4_xs_col_slice_aos(tmp_raw.data(), cfg.n_embd, cfg.n_ff, nb_dgpu, nb_igpu,
                                             igpu_down.data());
                lw.igpu_w_down = igpu.alloc_uma_ro(igpu_down.data(), igpu_down.size());
                igpu_weights_bytes += igpu_down.size();

                size_t nb_dn_i = (size_t)cfg.n_embd * nb_igpu;
                lw.ig_soa_down.type = GGML_TYPE_IQ4_XS;
                lw.ig_soa_down.M = cfg.n_embd; lw.ig_soa_down.K = lw.ffn_igpu;
                lw.ig_soa_down.qs.resize(nb_dn_i * 128);
                lw.ig_soa_down.hdr.resize(nb_dn_i * 8);
                repack_iq4_xs_to_soa(igpu_down.data(), lw.ig_soa_down.qs.data(), lw.ig_soa_down.hdr.data(), nb_dn_i);
            }

            if (cfg.n_embd_ple > 0) {
                lw.w_inp_gate = upload_soa_weight(*gguf.find(pfx + "inp_gate.weight"), tmp_raw, tmp_qs, tmp_qh, tmp_hdr, true);
                lw.w_proj     = upload_soa_weight(*gguf.find(pfx + "proj.weight"), tmp_raw, tmp_qs, tmp_qh, tmp_hdr, true);
                lw.post_norm  = upload_f32_1d(pfx + "post_norm.weight");
            }
        }
    }

    void alloc_kv_and_scratch() {
        auto [free_before_kv, tot_v0] = cu.vram_info();
        (void)tot_v0;
        int kv_layers = cfg.n_layer - cfg.shared_kv_layers;
        prefill_batch = (free_before_kv > 700ULL * 1024 * 1024) ? 512 : 256;

        int swa_extra = (free_before_kv > 700ULL * 1024 * 1024 || opt.kv_q4) ? 320 : 128;
        kv_cache.resize(kv_layers);
        for (int l = 0; l < kv_layers; ++l) {
            KVCacheLayer& kv = kv_cache[l];
            kv.n_kv = cfg.n_head_kv[l];
            kv.head_dim = cfg.is_swa[l] ? cfg.head_dim_swa : cfg.head_dim;
            kv.ring_size = cfg.is_swa[l] ? std::min(opt.max_ctx, cfg.sliding_window + swa_extra)
                                         : opt.max_ctx;
            size_t elems = (size_t)kv.ring_size * kv.n_kv * kv.head_dim;
            size_t q_bytes = opt.kv_q4 ? (elems / 2) : elems;
            size_t d_bytes = (elems / 32) * 2;
            kv.k_q = cu.alloc_zero(q_bytes);
            kv.k_d = cu.alloc_zero(d_bytes);
            kv.v_q = cu.alloc_zero(q_bytes);
            kv.v_d = cu.alloc_zero(d_bytes);
            vram_kv_bytes += 2 * (q_bytes + d_bytes);
        }

        auto [free_after_kv, tot_v1] = cu.vram_info();
        (void)tot_v1;
        // Native SM86 INT8 Tensor Cores need NO cuBLAS & NO FP16 weight tile -> tiny scratch, huge batch!
        if (free_after_kv > 220ULL * 1024 * 1024)      prefill_batch = std::min(320, swa_extra);
        else if (free_after_kv > 90ULL * 1024 * 1024)  prefill_batch = std::min(192, swa_extra);
        else                                           prefill_batch = 64;

        int max_q_dim = cfg.n_head * std::max(cfg.head_dim, cfg.head_dim_swa);
        int max_kv_dim = 0;
        for (int l = 0; l < cfg.n_layer; ++l) {
            int hd = cfg.is_swa[l] ? cfg.head_dim_swa : cfg.head_dim;
            max_kv_dim = std::max(max_kv_dim, cfg.n_head_kv[l] * hd);
        }
        int max_k = std::max({cfg.n_embd, cfg.n_ff, max_q_dim});

        size_t before = cu.allocated_vram;
        d_h        = cu.alloc((size_t)prefill_batch * cfg.n_embd * 4);
        d_xq       = cu.alloc((size_t)prefill_batch * (max_k / 32) * 40);
        size_t ff_bytes = (size_t)prefill_batch * std::max(cfg.n_ff, max_q_dim) * 4;
        d_ff_mid   = cu.alloc(ff_bytes);
        d_ff_up    = cu.alloc(ff_bytes);
        d_q        = d_ff_mid;
        d_attn_out = d_ff_up;
        d_k        = cu.alloc((size_t)prefill_batch * max_kv_dim * 4);
        d_v        = cu.alloc((size_t)prefill_batch * max_kv_dim * 4);
        d_attn_part_out = cu.alloc((size_t)cfg.n_head * 8 * std::max(cfg.head_dim, cfg.head_dim_swa) * 4);
        d_attn_part_ml  = cu.alloc((size_t)cfg.n_head * 8 * 2 * 4);
        d_sub      = cu.alloc((size_t)prefill_batch * cfg.n_embd * 4);
        if (cfg.n_embd_ple > 0) {
            d_x_fp16 = cu.alloc((size_t)prefill_batch * std::max(cfg.n_embd, cfg.n_embd_ple) * 2);
        }

        if (cfg.n_embd_ple > 0) {
            d_ple_all       = cu.alloc((size_t)prefill_batch * cfg.n_layer * cfg.n_embd_ple * 4);
            d_ple_model_out = cu.alloc((size_t)prefill_batch * cfg.n_layer * cfg.n_embd_ple * 4);
            d_ple_gate      = cu.alloc((size_t)prefill_batch * cfg.n_embd_ple * 4);
            d_ple_proj      = cu.alloc((size_t)prefill_batch * cfg.n_embd * 4);
        }

        lm_blocks = (vocab_dgpu + 7) / 8;
        d_lm_bval = cu.alloc((size_t)lm_blocks * 4);
        d_lm_bidx = cu.alloc((size_t)lm_blocks * 4);
        d_logits  = cu.alloc((size_t)cfg.n_vocab * 4);
        if (!igpu_split_layers.empty()) {
            size_t max_qs = 0, max_hdr = 0;
            for (int l : igpu_split_layers) {
                max_qs  = std::max({max_qs,  layers[l].ig_soa_gate.qs.size(),  layers[l].ig_soa_down.qs.size()});
                max_hdr = std::max({max_hdr, layers[l].ig_soa_gate.hdr.size(), layers[l].ig_soa_down.hdr.size()});
            }
            if (max_qs > 0)  d_ig_qs  = cu.alloc(max_qs);
            if (max_hdr > 0) d_ig_hdr = cu.alloc(max_hdr);
        }
        vram_scratch_bytes = cu.allocated_vram - before;

        h_ctrl     = (volatile int*)cu.alloc_mapped_host(64, d_ctrl);
        h_flags    = (volatile int*)cu.alloc_mapped_host(64, d_flags);
        h_out_val  = (float*)cu.alloc_mapped_host(64, d_out_val);
        h_shared_x = (float*)cu.alloc_mapped_host((size_t)cfg.n_embd * 4, d_shared_x);
        h_shared_partial = (float*)cu.alloc_mapped_host((size_t)cfg.n_embd * 4, d_shared_partial);
        h_embd_in  = (float*)cu.alloc_mapped_host((size_t)cfg.n_embd * 4, d_embd_in);
        h_prefill_toks = (int*)cu.alloc_mapped_host((size_t)prefill_batch * 4, d_prefill_toks);

        if (cfg.n_embd_ple > 0) {
            h_tok_ple = (float*)cu.alloc_mapped_host((size_t)prefill_batch * cfg.n_layer * cfg.n_embd_ple * 4, d_tok_ple);
        }

        if (igpu.available && (!igpu_split_layers.empty() || vocab_igpu > 0)) {
            cl_shared_x       = igpu.wrap_host_ptr(h_shared_x, (size_t)cfg.n_embd * 4, CL_MEM_READ_ONLY);
            cl_shared_partial = igpu.wrap_host_ptr(h_shared_partial, (size_t)cfg.n_embd * 4, CL_MEM_WRITE_ONLY);
            int max_igpu_ff = 0;
            for (const auto& lw : layers) max_igpu_ff = std::max(max_igpu_ff, lw.ffn_igpu);
            if (max_igpu_ff > 0) cl_ffn_mid = igpu.alloc_uma_rw((size_t)max_igpu_ff * 4);
            if (vocab_igpu > 0) {
                igpu_lm_groups = (vocab_igpu + 1) / 2;
                cl_lm_val = igpu.alloc_uma_rw((size_t)igpu_lm_groups * 4);
                cl_lm_idx = igpu.alloc_uma_rw((size_t)igpu_lm_groups * 4);
                cl_lm_logits = igpu.alloc_uma_rw((size_t)vocab_igpu * 4);
                h_igpu_lm_val.resize(igpu_lm_groups);
                h_igpu_lm_idx.resize(igpu_lm_groups);
            }
        }
    }

    void launch_gemv(const SoAWeight& w, CUdeviceptr xq_or_fp32, CUdeviceptr y, CUstream s = nullptr) {
        int M = w.M, K = w.K;
        if (w.type == GGML_TYPE_IQ4_XS) {
            if (M >= 1024 && (M & 1) == 0) {
                unsigned int g2 = (unsigned int)((M + 7) / 8);
                void* args[] = { (void*)&w.d_qs, (void*)&w.d_hdr, &xq_or_fp32, &y, &M, &K };
                cu.launch("gemv_iq4_xs_soa_2r", g2, 1, 1, 128, 1, 1, 0, args, s);
            } else {
                unsigned int g1 = (unsigned int)((M + 3) / 4);
                void* args[] = { (void*)&w.d_qs, (void*)&w.d_hdr, &xq_or_fp32, &y, &M, &K };
                cu.launch("gemv_iq4_xs_soa_1r", g1, 1, 1, 128, 1, 1, 0, args, s);
            }
        } else if (w.type == GGML_TYPE_Q4_K) {
            CUdeviceptr nul = 0; float sc = 0.0f;
            unsigned int g2 = (unsigned int)((M + 7) / 8);
            void* args[] = { (void*)&w.d_qs, (void*)&w.d_hdr, &xq_or_fp32, &y, &nul, &nul, &M, &K, &sc };
            cu.launch("gemv_q4_k_soa", g2, 1, 1, 128, 1, 1, 0, args, s);
        } else if (w.type == GGML_TYPE_Q5_K) {
            unsigned int g1 = (unsigned int)((M + 3) / 4);
            void* args[] = { (void*)&w.d_qs, (void*)&w.d_qh, (void*)&w.d_hdr, &xq_or_fp32, &y, &M, &K };
            cu.launch("gemv_q5_k_soa", g1, 1, 1, 128, 1, 1, 0, args, s);
        } else if (w.type == GGML_TYPE_F16) {
            unsigned int g2 = (unsigned int)((M + 7) / 8);
            void* args[] = { (void*)&w.d_qs, &xq_or_fp32, &y, &M, &K };
            cu.launch("gemv_fp16", g2, 1, 1, 128, 1, 1, 0, args, s);
        }
    }

    // Unified single-CUDA-Graph decode pass (works for BOTH Single-GPU AND Dual-GPU with zero-latency atomic flags!)
    void enqueue_decode_graph(CUstream s) {
        CUdeviceptr d_tok_ptr = d_ctrl;
        CUdeviceptr d_pos_ptr = d_ctrl + 4;
        CUdeviceptr d_out_tok_ptr = d_ctrl + 8;
        CUdeviceptr d_seq_ptr = d_ctrl + 12;
        CUdeviceptr d_flag_sig = d_flags;
        CUdeviceptr d_flag_wait = d_flags + 4;
        CUdeviceptr nul = 0;

        int ne = cfg.n_embd;
        float eps = cfg.rms_eps;
        int kv_q4_i = opt.kv_q4 ? 1 : 0;

        // 1. Embedding
        if (vocab_igpu == 0) {
            float emb_scale = std::sqrt((float)ne);
            void* args[] = { &w_token_embd_dgpu.d_qs, &w_token_embd_dgpu.d_hdr, &d_tok_ptr, &d_h, &ne, &emb_scale };
            cu.launch("embed_q4_k_soa", (ne + 255) / 256, 1, 1, 256, 1, 1, 0, args, s);
        } else {
            void* args[] = { &d_h, &d_embd_in, &ne };
            cu.launch("copy_f32", (ne + 255) / 256, 1, 1, 256, 1, 1, 0, args, s);
        }

        if (cfg.n_embd_ple > 0) {
            int nl = cfg.n_layer, np = cfg.n_embd_ple;
            void* args[] = { &w_ple_model_proj.d_qs, &d_h, &d_tok_ple, &d_ple_proj_norm, &d_ple_all, &nl, &ne, &np, &eps };
            cu.launch("gemv_bf16_ple_proj", nl, 1, 1, 256, 1, 1, 0, args, s);
        }

        // Initial layer 0 Pre-Attention RMSNorm -> Q8_1
        {
            void* args[] = { &d_h, (void*)&layers[0].attn_norm, &d_xq, &nul, &ne, &eps };
            cu.launch("rmsnorm_to_q8_1", 1, 1, 1, 256, 1, 1, 0, args, s);
        }

        int split_slot = 0;

        // 2. All Decoder Layers (SUPER-FUSED: PostNorm + Residual + Next-RMSNorm->Q8_1!)
        for (int l = 0; l < cfg.n_layer; ++l) {
            const LayerWeights& lw = layers[l];
            const KVCacheLayer& kv = kv_cache[lw.kv_src];

            // Q, K, V (d_xq already holds attn_norm(h) from previous fused epilogue!)
            launch_gemv(lw.wq, d_xq, d_q, s);
            if (lw.owns_kv) {
                launch_gemv(lw.wk, d_xq, d_k, s);
                if (lw.has_v) launch_gemv(lw.wv, d_xq, d_v, s);
            }

            // Fused QK-Norm + NeoX RoPE + V-Norm + Q8/Q4 KV Write
            {
                CUdeviceptr k_in = lw.owns_kv ? d_k : 0;
                CUdeviceptr v_in = (lw.owns_kv && lw.has_v) ? d_v : 0;
                CUdeviceptr rf = lw.is_swa ? 0 : d_rope_freqs;
                float fbase = lw.is_swa ? cfg.rope_freq_base_swa : cfg.rope_freq_base;
                int nh = cfg.n_head, nkv = lw.n_kv, hd = lw.head_dim, rsz = kv.ring_size;
                int wkv = lw.owns_kv ? 1 : 0;
                int nblk = nh + (wkv ? 2 * nkv : 0);
                void* args[] = {
                    &d_q, &k_in, &v_in, (void*)&lw.attn_q_norm, (void*)&lw.attn_k_norm, &rf,
                    (void*)&kv.k_q, (void*)&kv.k_d, (void*)&kv.v_q, (void*)&kv.v_d,
                    &d_pos_ptr, &nh, &nkv, &hd, &rsz, &fbase, &eps, &wkv, &kv_q4_i
                };
                cu.launch("qk_norm_rope_kv_write", nblk, 1, 1, 256, 1, 1, 0, args, s);
            }

            // ULTRA-FAST Split-K Vectorized dp4a FlashDecode Attention + Fused Q8_1 output -> W_o!
            {
                int nh = cfg.n_head, nkv = lw.n_kv, hd = lw.head_dim, rsz = kv.ring_size;
                int swa_w = lw.is_swa ? cfg.sliding_window : 0;
                void* p1_args[] = {
                    &d_q, (void*)&kv.k_q, (void*)&kv.k_d, (void*)&kv.v_q, (void*)&kv.v_d,
                    &d_attn_part_out, &d_attn_part_ml, &d_pos_ptr,
                    &nh, &nkv, &hd, &rsz, &swa_w, &kv_q4_i
                };
                cu.launch("flash_decode_splitk_p1", nh, 8, 1, 128, 1, 1, 0, p1_args, s);
                void* p2_args[] = { &d_attn_part_out, &d_attn_part_ml, &d_xq, &nh, &hd };
                cu.launch("flash_decode_splitk_p2", nh, 1, 1, 256, 1, 1, 0, p2_args, s);
                launch_gemv(lw.wo, d_xq, d_sub, s);
            }

            // SUPER-FUSED: Post-Attn RMSNorm + Residual + Pre-FFN RMSNorm->Q8_1 (+ wake AMD 680M if split!)
            int cur_slot = 0;
            if (lw.ffn_igpu > 0) cur_slot = ++split_slot;
            {
                float ls1 = 1.0f;
                CUdeviceptr fp32_opt = (lw.ffn_igpu > 0) ? d_shared_x : 0;
                CUdeviceptr sig_f = (lw.ffn_igpu > 0) ? d_flag_sig : 0;
                int woff = 0, soff = cur_slot;
                void* args[] = {
                    &d_h, &d_sub, &nul, (void*)&lw.post_attn_norm, &ls1,
                    (void*)&lw.ffn_norm, &d_xq, &fp32_opt,
                    &nul, &sig_f, &d_seq_ptr, &woff, &soff, &ne, &eps
                };
                cu.launch("post_norm_residual_and_next_q8", 1, 1, 1, 256, 1, 1, 0, args, s);
            }

            // Fused Gate + Up + GeGLU (RTX 3070 Ti runs CONCURRENTLY with AMD 680M!)
            {
                int M = lw.w_gate.M, K = lw.w_gate.K;
                void* args[] = {
                    (void*)&lw.w_gate.d_qs, (void*)&lw.w_gate.d_hdr,
                    (void*)&lw.w_up.d_qs,   (void*)&lw.w_up.d_hdr,
                    &d_xq, &d_ff_mid, &M, &K
                };
                cu.launch("gemv_iq4_xs_soa_fused_geglu", (M + 3) / 4, 1, 1, 128, 1, 1, 0, args, s);
                void* qargs[] = { &d_ff_mid, &d_xq, &M };
                cu.launch("quantize_fp32_to_q8_1", ((M >> 5) + 3) / 4, 1, 1, 128, 1, 1, 0, qargs, s);
                launch_gemv(lw.w_down, d_xq, d_sub, s);
            }

            bool is_last = (l == cfg.n_layer - 1);
            if (cfg.n_embd_ple == 0) {
                // SUPER-FUSED: Wait AMD 680M + Post-FFW RMSNorm + Residual * layer_scale + NEXT AttnNorm (or OutputNorm!)
                CUdeviceptr ig_add = (lw.ffn_igpu > 0) ? d_shared_partial : 0;
                CUdeviceptr wait_f = (lw.ffn_igpu > 0) ? d_flag_wait : 0;
                CUdeviceptr next_nw = is_last ? d_output_norm : layers[l + 1].attn_norm;
                bool sig_lm = (is_last && vocab_igpu > 0);
                CUdeviceptr fp32_opt = sig_lm ? d_shared_x : 0;
                CUdeviceptr sig_f = sig_lm ? d_flag_sig : 0;
                int woff = cur_slot, soff = sig_lm ? 400 : 0;
                float ls = lw.layer_scale;
                void* args[] = {
                    &d_h, &d_sub, &ig_add, (void*)&lw.post_ffw_norm, &ls,
                    &next_nw, &d_xq, &fp32_opt,
                    &wait_f, &sig_f, &d_seq_ptr, &woff, &soff, &ne, &eps
                };
                cu.launch("post_norm_residual_and_next_q8", 1, 1, 1, 256, 1, 1, 0, args, s);
            } else {
                // E4B: Post-FFW -> Fused FP16 inp_gate+GeLU*ple -> FP16 proj -> Super-Fused PostNorm + NextNorm!
                {
                    CUdeviceptr ig_add = (lw.ffn_igpu > 0) ? d_shared_partial : 0;
                    CUdeviceptr wait_f = (lw.ffn_igpu > 0) ? d_flag_wait : 0;
                    float ls1 = 1.0f;
                    int woff = cur_slot, soff = 0;
                    void* args[] = {
                        &d_h, &d_sub, &ig_add, (void*)&lw.post_ffw_norm, &ls1,
                        &nul, &nul, &nul,
                        &wait_f, &nul, &d_seq_ptr, &woff, &soff, &ne, &eps
                    };
                    cu.launch("post_norm_residual_and_next_q8", 1, 1, 1, 256, 1, 1, 0, args, s);
                }
                // Fused inp_gate + GeLU * ple[l] (1 warp/block = 256 blocks = 100% SM occupancy!)
                {
                    CUdeviceptr ple_l = d_ple_all + (size_t)l * cfg.n_embd_ple * 4;
                    int M = lw.w_inp_gate.M, K = lw.w_inp_gate.K;
                    void* gargs[] = { (void*)&lw.w_inp_gate.d_qs, &d_h, &ple_l, &d_ple_gate, &M, &K };
                    cu.launch("gemv_fp16_ple_gate", M, 1, 1, 32, 1, 1, 0, gargs, s);
                }
                launch_gemv(lw.w_proj, d_ple_gate, d_ple_proj, s);

                CUdeviceptr next_nw = is_last ? d_output_norm : layers[l + 1].attn_norm;
                bool sig_lm = (is_last && vocab_igpu > 0);
                CUdeviceptr fp32_opt = sig_lm ? d_shared_x : 0;
                CUdeviceptr sig_f = sig_lm ? d_flag_sig : 0;
                int woff = 0, soff = sig_lm ? 400 : 0;
                float ls = lw.layer_scale;
                void* pargs[] = {
                    &d_h, &d_ple_proj, &nul, (void*)&lw.post_norm, &ls,
                    &next_nw, &d_xq, &fp32_opt,
                    &nul, &sig_f, &d_seq_ptr, &woff, &soff, &ne, &eps
                };
                cu.launch("post_norm_residual_and_next_q8", 1, 1, 1, 256, 1, 1, 0, pargs, s);
            }
        }

        // 3. Tied LM Head (Q4_K) -> Single-Pass Softcapped d_logits + Block Argmax -> Final Argmax!
        {
            int M = vocab_dgpu, K = ne;
            float sc = cfg.final_logit_softcap;
            void* args[] = {
                &w_token_embd_dgpu.d_qs, &w_token_embd_dgpu.d_hdr, &d_xq,
                &d_logits, &d_lm_bval, &d_lm_bidx, &M, &K, &sc
            };
            cu.launch("gemv_q4_k_soa", lm_blocks, 1, 1, 128, 1, 1, 0, args, s);
            int N = lm_blocks;
            void* rargs[] = { &d_lm_bval, &d_lm_bidx, &d_out_tok_ptr, &d_out_val, &N };
            cu.launch("final_argmax_reduce", 1, 1, 1, 256, 1, 1, 0, rargs, s);
        }
    }

    void prepare_ple_for_token(int token_id) {
        if (cfg.n_embd_ple <= 0) return;
        const uint8_t* raw = ple_nvme_cache.get_row(token_id);
        int total_ple = cfg.n_layer * cfg.n_embd_ple;
        dequant_row_q5_k(raw, h_tok_ple, total_ple);
        float s = std::sqrt((float)cfg.n_embd_ple);
        for (int i = 0; i < total_ple; ++i) h_tok_ple[i] *= s;
    }

    int decode_step(int token_id, int pos) override {
        bool is_dual = (!igpu_split_layers.empty() || vocab_igpu > 0);
        step_seq_counter += 512;
        int cur_seq = step_seq_counter;

        h_ctrl[0] = token_id;
        h_ctrl[1] = pos;
        h_ctrl[3] = cur_seq;

        if (vocab_igpu > 0) {
            const uint8_t* raw = embd_nvme_cache.get_row(token_id);
            dequant_row_q4_k(raw, h_embd_in, cfg.n_embd);
            float sc = std::sqrt((float)cfg.n_embd);
            for (int i = 0; i < cfg.n_embd; ++i) h_embd_in[i] *= sc;
        }
        prepare_ple_for_token(token_id);
        _mm_sfence();

        if (opt.use_graph && !graph_captured) {
            cu.check(cu.cuStreamBeginCapture_v2(cu.stream_main, CU_STREAM_CAPTURE_MODE_GLOBAL), "BeginCapture");
            enqueue_decode_graph(cu.stream_main);
            cu.check(cu.cuStreamEndCapture(cu.stream_main, &decode_graph), "EndCapture");
            cu.check(cu.cuGraphInstantiateWithFlags(&decode_graph_exec, decode_graph, 0), "GraphInstantiate");
            cu.cuGraphDestroy(decode_graph);
            decode_graph = nullptr;
            graph_captured = true;
        }

        // Kick off iGPU worker BEFORE launching dGPU CUDA Graph!
        if (is_dual) {
            if (igpu_failed.load(std::memory_order_acquire)) {
                throw std::runtime_error("iGPU worker previously failed: " + igpu_error);
            }
            igpu_cmd_seq.store(cur_seq, std::memory_order_release);
        }

        if (opt.use_graph) {
            cu.check(cu.cuGraphLaunch(decode_graph_exec, cu.stream_main), "GraphLaunch");
        } else {
            enqueue_decode_graph(cu.stream_main);
        }
        cu.sync(cu.stream_main);

        if (is_dual) {
            while (igpu_done_seq.load(std::memory_order_acquire) < cur_seq) _mm_pause();
            if (igpu_failed.load(std::memory_order_acquire)) {
                throw std::runtime_error("iGPU worker failed during decode: " + igpu_error);
            }
        }

        int best_tok = h_ctrl[2];
        if (vocab_igpu > 0) {
            float best_val = h_out_val[0];
            for (int i = 0; i < igpu_lm_groups; ++i) {
                if (h_igpu_lm_val[i] > best_val) {
                    best_val = h_igpu_lm_val[i];
                    best_tok = h_igpu_lm_idx[i];
                }
            }
        }
        return best_tok;
    }

    // Microsecond profiler breakdown of every stage in 1 decode step!
    void profile_decode(int pos_val) {
        h_ctrl[0] = 563;
        h_ctrl[1] = pos_val;
        h_ctrl[3] = 128;
        prepare_ple_for_token(563);
        CUstream s = cu.stream_main;
        CUdeviceptr d_tok_ptr = d_ctrl, d_pos_ptr = d_ctrl + 4, d_out_tok_ptr = d_ctrl + 8, d_seq_ptr = d_ctrl + 12, nul = 0;
        int ne = cfg.n_embd, kv_q4_i = opt.kv_q4 ? 1 : 0;
        float eps = cfg.rms_eps;

        auto tick = [&](auto fn) {
            cu.sync(s);
            auto t0 = std::chrono::steady_clock::now();
            fn();
            cu.sync(s);
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        };

        double t_emb=0, t_qkv=0, t_rope=0, t_attn=0, t_wo=0, t_norm=0, t_geglu=0, t_down=0, t_ple=0, t_lm=0;

        t_emb += tick([&]() {
            float emb_scale = std::sqrt((float)ne);
            void* args[] = { &w_token_embd_dgpu.d_qs, &w_token_embd_dgpu.d_hdr, &d_tok_ptr, &d_h, &ne, &emb_scale };
            cu.launch("embed_q4_k_soa", (ne + 255) / 256, 1, 1, 256, 1, 1, 0, args, s);
            if (cfg.n_embd_ple > 0) {
                int nl = cfg.n_layer, np = cfg.n_embd_ple;
                void* pa[] = { &w_ple_model_proj.d_qs, &d_h, &d_tok_ple, &d_ple_proj_norm, &d_ple_all, &nl, &ne, &np, &eps };
                cu.launch("gemv_bf16_ple_proj", nl, 1, 1, 256, 1, 1, 0, pa, s);
            }
            void* na[] = { &d_h, (void*)&layers[0].attn_norm, &d_xq, &nul, &ne, &eps };
            cu.launch("rmsnorm_to_q8_1", 1, 1, 1, 256, 1, 1, 0, na, s);
        });

        for (int l = 0; l < cfg.n_layer; ++l) {
            const LayerWeights& lw = layers[l];
            const KVCacheLayer& kv = kv_cache[lw.kv_src];
            t_qkv += tick([&]() {
                launch_gemv(lw.wq, d_xq, d_q, s);
                if (lw.owns_kv) {
                    launch_gemv(lw.wk, d_xq, d_k, s);
                    if (lw.has_v) launch_gemv(lw.wv, d_xq, d_v, s);
                }
            });
            t_rope += tick([&]() {
                CUdeviceptr k_in = lw.owns_kv ? d_k : 0, v_in = (lw.owns_kv && lw.has_v) ? d_v : 0, rf = lw.is_swa ? 0 : d_rope_freqs;
                float fbase = lw.is_swa ? cfg.rope_freq_base_swa : cfg.rope_freq_base;
                int nh = cfg.n_head, nkv = lw.n_kv, hd = lw.head_dim, rsz = kv.ring_size, wkv = lw.owns_kv ? 1 : 0;
                void* args[] = { &d_q, &k_in, &v_in, (void*)&lw.attn_q_norm, (void*)&lw.attn_k_norm, &rf,
                    (void*)&kv.k_q, (void*)&kv.k_d, (void*)&kv.v_q, (void*)&kv.v_d,
                    &d_pos_ptr, &nh, &nkv, &hd, &rsz, &fbase, &eps, &wkv, &kv_q4_i };
                cu.launch("qk_norm_rope_kv_write", nh + (wkv ? 2*nkv : 0), 1, 1, 256, 1, 1, 0, args, s);
            });
            t_attn += tick([&]() {
                int nh = cfg.n_head, nkv = lw.n_kv, hd = lw.head_dim, rsz = kv.ring_size, swa_w = lw.is_swa ? cfg.sliding_window : 0;
                void* p1_args[] = {
                    &d_q, (void*)&kv.k_q, (void*)&kv.k_d, (void*)&kv.v_q, (void*)&kv.v_d,
                    &d_attn_part_out, &d_attn_part_ml, &d_pos_ptr,
                    &nh, &nkv, &hd, &rsz, &swa_w, &kv_q4_i
                };
                cu.launch("flash_decode_splitk_p1", nh, 8, 1, 128, 1, 1, 0, p1_args, s);
                void* p2_args[] = { &d_attn_part_out, &d_attn_part_ml, &d_xq, &nh, &hd };
                cu.launch("flash_decode_splitk_p2", nh, 1, 1, 256, 1, 1, 0, p2_args, s);
            });
            t_wo += tick([&]() {
                launch_gemv(lw.wo, d_xq, d_sub, s);
            });
            t_norm += tick([&]() {
                float ls1 = 1.0f; int z = 0;
                void* args[] = { &d_h, &d_sub, &nul, (void*)&lw.post_attn_norm, &ls1, (void*)&lw.ffn_norm, &d_xq, &nul, &nul, &nul, &d_seq_ptr, &z, &z, &ne, &eps };
                cu.launch("post_norm_residual_and_next_q8", 1, 1, 1, 256, 1, 1, 0, args, s);
            });
            t_geglu += tick([&]() {
                int M = lw.w_gate.M, K = lw.w_gate.K;
                void* args[] = { (void*)&lw.w_gate.d_qs, (void*)&lw.w_gate.d_hdr, (void*)&lw.w_up.d_qs, (void*)&lw.w_up.d_hdr, &d_xq, &d_ff_mid, &M, &K };
                cu.launch("gemv_iq4_xs_soa_fused_geglu", (M + 3) / 4, 1, 1, 128, 1, 1, 0, args, s);
                void* qargs[] = { &d_ff_mid, &d_xq, &M };
                cu.launch("quantize_fp32_to_q8_1", ((M >> 5) + 3) / 4, 1, 1, 128, 1, 1, 0, qargs, s);
            });
            t_down += tick([&]() { launch_gemv(lw.w_down, d_xq, d_sub, s); });
            bool is_last = (l == cfg.n_layer - 1);
            if (cfg.n_embd_ple == 0) {
                t_norm += tick([&]() {
                    CUdeviceptr next_nw = is_last ? d_output_norm : layers[l + 1].attn_norm;
                    float ls = lw.layer_scale; int z = 0;
                    void* args[] = { &d_h, &d_sub, &nul, (void*)&lw.post_ffw_norm, &ls, &next_nw, &d_xq, &nul, &nul, &nul, &d_seq_ptr, &z, &z, &ne, &eps };
                    cu.launch("post_norm_residual_and_next_q8", 1, 1, 1, 256, 1, 1, 0, args, s);
                });
            } else {
                t_ple += tick([&]() {
                    float ls1 = 1.0f; int z = 0;
                    void* a1[] = { &d_h, &d_sub, &nul, (void*)&lw.post_ffw_norm, &ls1, &nul, &nul, &nul, &nul, &nul, &d_seq_ptr, &z, &z, &ne, &eps };
                    cu.launch("post_norm_residual_and_next_q8", 1, 1, 1, 256, 1, 1, 0, a1, s);
                    CUdeviceptr ple_l = d_ple_all + (size_t)l * cfg.n_embd_ple * 4;
                    int M = lw.w_inp_gate.M, K = lw.w_inp_gate.K;
                    void* ga[] = { (void*)&lw.w_inp_gate.d_qs, &d_h, &ple_l, &d_ple_gate, &M, &K };
                    cu.launch("gemv_fp16_ple_gate", M, 1, 1, 32, 1, 1, 0, ga, s);
                    launch_gemv(lw.w_proj, d_ple_gate, d_ple_proj, s);
                    CUdeviceptr next_nw = is_last ? d_output_norm : layers[l + 1].attn_norm;
                    float ls = lw.layer_scale;
                    void* pa[] = { &d_h, &d_ple_proj, &nul, (void*)&lw.post_norm, &ls, &next_nw, &d_xq, &nul, &nul, &nul, &d_seq_ptr, &z, &z, &ne, &eps };
                    cu.launch("post_norm_residual_and_next_q8", 1, 1, 1, 256, 1, 1, 0, pa, s);
                });
            }
        }
        t_lm += tick([&]() {
            int M = vocab_dgpu, K = ne; float sc = 0.0f;
            void* args[] = { &w_token_embd_dgpu.d_qs, &w_token_embd_dgpu.d_hdr, &d_xq, &nul, &d_lm_bval, &d_lm_bidx, &M, &K, &sc };
            cu.launch("gemv_q4_k_soa", lm_blocks, 1, 1, 128, 1, 1, 0, args, s);
            int N = lm_blocks;
            void* rargs[] = { &d_lm_bval, &d_lm_bidx, &d_out_tok_ptr, &d_out_val, &N };
            cu.launch("final_argmax_reduce", 1, 1, 1, 256, 1, 1, 0, rargs, s);
        });
        double sum = t_emb+t_qkv+t_rope+t_attn+t_wo+t_norm+t_geglu+t_down+t_ple+t_lm;
        std::printf("[Profile pos=%d] total=%.2f ms (%.1f tok/s):\n"
                    "  emb=%.2f | qkv=%.2f | rope+kv=%.2f | ATTN=%.2f | wo=%.2f | norms=%.2f | geglu=%.2f | down=%.2f | ple=%.2f | LM_HEAD=%.2f\n",
                    pos_val, sum, 1000.0/sum, t_emb, t_qkv, t_rope, t_attn, t_wo, t_norm, t_geglu, t_down, t_ple, t_lm);
    }

    // Native Ampere SM86 INT8/FP16 Tensor Core GEMM (mma.sync.m16n8k32 / m16n8k16, ZERO cuBLAS!)
    void launch_gemm_tc_q8(const SoAWeight& w, CUdeviceptr x_q8, CUdeviceptr y_fp32, int B, CUstream s) {
        int M = w.M, K = w.K;
        unsigned int gx = (unsigned int)((B + 63) / 64);
        unsigned int gy = (unsigned int)((M + 63) / 64);
        if (w.type == GGML_TYPE_IQ4_XS) {
            void* args[] = { (void*)&w.d_qs, (void*)&w.d_hdr, &x_q8, &y_fp32, &M, &B, &K };
            cu.launch("gemm_iq4_xs_tc_int8", gx, gy, 1, 128, 1, 1, 0, args, s);
        } else if (w.type == GGML_TYPE_Q5_K) {
            void* args[] = { (void*)&w.d_qs, (void*)&w.d_qh, (void*)&w.d_hdr, &x_q8, &y_fp32, &M, &B, &K };
            cu.launch("gemm_q5_k_tc_int8", gx, gy, 1, 128, 1, 1, 0, args, s);
        } else {
            throw std::runtime_error("Unsupported TC Q8 weight type: " + std::to_string(w.type));
        }
    }

    void launch_gemm_tc_f16(const SoAWeight& w, CUdeviceptr x_fp16, CUdeviceptr y_fp32, int B, CUstream s) {
        int M = w.M, K = w.K;
        int is_bf16 = (w.type == GGML_TYPE_BF16) ? 1 : 0;
        unsigned int gx = (unsigned int)((B + 63) / 64);
        unsigned int gy = (unsigned int)((M + 63) / 64);
        void* args[] = { (void*)&w.d_qs, &x_fp16, &y_fp32, &M, &B, &K, &is_bf16 };
        cu.launch("gemm_f16_bf16_tc", gx, gy, 1, 128, 1, 1, 0, args, s);
    }

    void reset_state() override {
        for (auto& kv : kv_cache) {
            size_t elems = (size_t)kv.ring_size * kv.n_kv * kv.head_dim;
            size_t q_bytes = opt.kv_q4 ? (elems / 2) : elems;
            size_t d_bytes = (elems / 32) * 2;
            cu.check(cu.cuMemsetD8_v2(kv.k_q, 0, q_bytes), "reset k_q");
            cu.check(cu.cuMemsetD8_v2(kv.k_d, 0, d_bytes), "reset k_d");
            cu.check(cu.cuMemsetD8_v2(kv.v_q, 0, q_bytes), "reset v_q");
            cu.check(cu.cuMemsetD8_v2(kv.v_d, 0, d_bytes), "reset v_d");
        }
    }

    int prefill(const std::vector<int>& tokens, int pos_start = 0) override {
        if (tokens.empty()) return cfg.bos_id;
        if (tokens.size() < 4) {
            int next_tok = 0;
            for (size_t i = 0; i < tokens.size(); ++i) {
                next_tok = decode_step(tokens[i], pos_start + (int)i);
            }
            return next_tok;
        }
        return run_prefill_tc(tokens, pos_start, nullptr);
    }

    void prefill_logits(const std::vector<int>& tokens, int pos_start, std::vector<float>& out_logits) override {
        out_logits.resize(cfg.n_vocab);
        if (tokens.empty()) return;
        if (tokens.size() >= 4) {
            run_prefill_tc(tokens, pos_start, &out_logits);
        } else {
            for (size_t i = 0; i + 1 < tokens.size(); ++i) {
                decode_step(tokens[i], pos_start + (int)i);
            }
            decode_step_logits(tokens.back(), pos_start + (int)tokens.size() - 1, out_logits);
        }
    }

    void decode_step_logits(int token_id, int pos, std::vector<float>& out_logits) override {
        // decode_step already computed full softcapped logits in d_logits (and cl_lm_logits on iGPU) in a single pass!
        decode_step(token_id, pos);
        out_logits.resize(cfg.n_vocab);
        cu.d2h(out_logits.data(), d_logits, (size_t)vocab_dgpu * 4);
        if (vocab_igpu > 0) {
            igpu.read_buf(cl_lm_logits, out_logits.data() + vocab_dgpu, (size_t)vocab_igpu * 4, true);
        }
    }

    int run_prefill_tc(const std::vector<int>& tokens, int pos_start, std::vector<float>* out_logits) {
        CUstream s = cu.stream_main;
        int n_total = (int)tokens.size();
        int ne = cfg.n_embd;
        float eps = cfg.rms_eps;
        int kv_q4_i = opt.kv_q4 ? 1 : 0;
        CUdeviceptr nul = 0;

        for (int off = 0; off < n_total; off += prefill_batch) {
            int B = std::min(prefill_batch, n_total - off);
            int p0 = pos_start + off;
            std::memcpy(h_prefill_toks, tokens.data() + off, (size_t)B * 4);

            // 1. Batched Embedding Lookup
            if (vocab_igpu == 0) {
                float emb_scale = std::sqrt((float)ne);
                void* args[] = { &w_token_embd_dgpu.d_qs, &w_token_embd_dgpu.d_hdr, &d_prefill_toks, &d_h, &ne, &B, &emb_scale };
                cu.launch("embed_q4_k_soa_batched", (ne + 255) / 256, B, 1, 256, 1, 1, 0, args, s);
            } else {
                std::vector<float> h_batch_emb((size_t)B * ne);
                float emb_scale = std::sqrt((float)ne);
                for (int t = 0; t < B; ++t) {
                    const uint8_t* raw = embd_nvme_cache.get_row(tokens[off + t]);
                    float* dst = h_batch_emb.data() + (size_t)t * ne;
                    dequant_row_q4_k(raw, dst, ne);
                    for (int i = 0; i < ne; ++i) dst[i] *= emb_scale;
                }
                cu.h2d_async(d_h, h_batch_emb.data(), h_batch_emb.size() * 4, s);
                cu.sync(s);
            }

            // 1b. E4B Batched PLE (NVMe LRU cache -> Native SM86 FP16 Tensor Core per_layer_model_proj!)
            if (cfg.n_embd_ple > 0) {
                int total_ple_tok = cfg.n_layer * cfg.n_embd_ple;
                float ple_s = std::sqrt((float)cfg.n_embd_ple);
                for (int t = 0; t < B; ++t) {
                    const uint8_t* raw = ple_nvme_cache.get_row(tokens[off + t]);
                    float* dst = h_tok_ple + (size_t)t * total_ple_tok;
                    dequant_row_q5_k(raw, dst, total_ple_tok);
                    for (int i = 0; i < total_ple_tok; ++i) dst[i] *= ple_s;
                }
                int tot_h = B * ne;
                void* cargs[] = { &d_h, &d_x_fp16, &tot_h };
                cu.launch("fp32_to_fp16_batched", (tot_h + 255) / 256, 1, 1, 256, 1, 1, 0, cargs, s);
                launch_gemm_tc_f16(w_ple_model_proj, d_x_fp16, d_ple_model_out, B, s);
                int nl = cfg.n_layer, np = cfg.n_embd_ple;
                void* pargs[] = { &d_ple_model_out, &d_tok_ple, &d_ple_proj_norm, &d_ple_all, &nl, &ne, &np, &B, &eps };
                cu.launch("ple_combine_batched", nl, B, 1, np, 1, 1, 0, pargs, s);
            }

            // 2. All Decoder Layers via Native Ampere SM86 INT8 Tensor Cores (mma.sync.m16n8k32)!
            for (int l = 0; l < cfg.n_layer; ++l) {
                const LayerWeights& lw = layers[l];
                const KVCacheLayer& kv = kv_cache[lw.kv_src];

                {
                    void* args[] = { &d_h, (void*)&lw.attn_norm, &d_xq, &nul, &ne, &B, &eps };
                    cu.launch("rmsnorm_to_q8_1_batched", B, 1, 1, 256, 1, 1, 0, args, s);
                }
                launch_gemm_tc_q8(lw.wq, d_xq, d_q, B, s);
                if (lw.owns_kv) {
                    launch_gemm_tc_q8(lw.wk, d_xq, d_k, B, s);
                    if (lw.has_v) launch_gemm_tc_q8(lw.wv, d_xq, d_v, B, s);
                }

                {
                    CUdeviceptr k_in = lw.owns_kv ? d_k : 0;
                    CUdeviceptr v_in = (lw.owns_kv && lw.has_v) ? d_v : 0;
                    CUdeviceptr rf = lw.is_swa ? 0 : d_rope_freqs;
                    float fbase = lw.is_swa ? cfg.rope_freq_base_swa : cfg.rope_freq_base;
                    int nh = cfg.n_head, nkv = lw.n_kv, hd = lw.head_dim, rsz = kv.ring_size;
                    int wkv = lw.owns_kv ? 1 : 0;
                    int nblk = nh + (wkv ? 2 * nkv : 0);
                    void* args[] = {
                        &d_q, &k_in, &v_in, (void*)&lw.attn_q_norm, (void*)&lw.attn_k_norm, &rf,
                        (void*)&kv.k_q, (void*)&kv.k_d, (void*)&kv.v_q, (void*)&kv.v_d,
                        &p0, &B, &nh, &nkv, &hd, &rsz, &fbase, &eps, &wkv, &kv_q4_i
                    };
                    cu.launch("qk_norm_rope_kv_write_batched", nblk, B, 1, 256, 1, 1, 0, args, s);
                }
                {
                    int nh = cfg.n_head, nkv = lw.n_kv, hd = lw.head_dim, rsz = kv.ring_size;
                    int swa_w = lw.is_swa ? cfg.sliding_window : 0;
                    void* args[] = {
                        &d_q, (void*)&kv.k_q, (void*)&kv.k_d, (void*)&kv.v_q, (void*)&kv.v_d,
                        &d_attn_out, &p0, &B, &nh, &nkv, &hd, &rsz, &swa_w, &kv_q4_i
                    };
                    cu.launch("flash_prefill_attn", nh, B, 1, 256, 1, 1, 0, args, s);
                }
                {
                    int tot_q = B * cfg.n_head * lw.head_dim;
                    void* qargs[] = { &d_attn_out, &d_xq, &tot_q };
                    cu.launch("quantize_fp32_to_q8_1", ((tot_q >> 5) + 3) / 4, 1, 1, 128, 1, 1, 0, qargs, s);
                    launch_gemm_tc_q8(lw.wo, d_xq, d_sub, B, s);
                }
                {
                    float ls1 = 1.0f;
                    void* args[] = { &d_h, &d_sub, &nul, (void*)&lw.post_attn_norm, &ls1, &ne, &B, &eps };
                    cu.launch("post_norm_residual_batched", B, 1, 1, 256, 1, 1, 0, args, s);
                }

                // FFN via Native Ampere SM86 INT8 Tensor Cores!
                {
                    void* args[] = { &d_h, (void*)&lw.ffn_norm, &d_xq, &nul, &ne, &B, &eps };
                    cu.launch("rmsnorm_to_q8_1_batched", B, 1, 1, 256, 1, 1, 0, args, s);
                }
                launch_gemm_tc_q8(lw.w_gate, d_xq, d_ff_mid, B, s);
                launch_gemm_tc_q8(lw.w_up,   d_xq, d_ff_up,  B, s);
                {
                    int tot_f = B * lw.w_gate.M;
                    void* gargs[] = { &d_ff_mid, &d_ff_up, &d_xq, &tot_f };
                    cu.launch("geglu_to_q8_1_batched", ((tot_f >> 5) + 3) / 4, 1, 1, 128, 1, 1, 0, gargs, s);
                }
                launch_gemm_tc_q8(lw.w_down, d_xq, d_sub, B, s);

                // Dual-GPU Batched Prefill: stream the small iGPU FFN slice through SM86 INT8 Tensor Cores (~4.5 MiB staging)!
                if (lw.ffn_igpu > 0) {
                    {
                        void* args[] = { &d_h, (void*)&lw.ffn_norm, &d_xq, &nul, &ne, &B, &eps };
                        cu.launch("rmsnorm_to_q8_1_batched", B, 1, 1, 256, 1, 1, 0, args, s);
                    }
                    auto stream_tc = [&](const HostSoAWeight& hw, CUdeviceptr x_in, CUdeviceptr y_out) {
                        cu.h2d_async(d_ig_qs,  hw.qs.data(),  hw.qs.size(),  s);
                        cu.h2d_async(d_ig_hdr, hw.hdr.data(), hw.hdr.size(), s);
                        SoAWeight sw{hw.type, hw.M, hw.K, d_ig_qs, 0, d_ig_hdr};
                        launch_gemm_tc_q8(sw, x_in, y_out, B, s);
                    };
                    stream_tc(lw.ig_soa_gate, d_xq, d_ff_mid);
                    stream_tc(lw.ig_soa_up,   d_xq, d_ff_up);
                    {
                        int tot_ig = B * lw.ffn_igpu;
                        void* gargs[] = { &d_ff_mid, &d_ff_up, &d_xq, &tot_ig };
                        cu.launch("geglu_to_q8_1_batched", ((tot_ig >> 5) + 3) / 4, 1, 1, 128, 1, 1, 0, gargs, s);
                    }
                    stream_tc(lw.ig_soa_down, d_xq, d_ff_mid);
                    {
                        int tot_e = B * ne;
                        void* rargs[] = { &d_sub, &d_ff_mid, &tot_e };
                        cu.launch("add_residual_batched", (tot_e + 255) / 256, 1, 1, 256, 1, 1, 0, rargs, s);
                    }
                }
                {
                    float ls = (cfg.n_embd_ple > 0) ? 1.0f : lw.layer_scale;
                    void* args[] = { &d_h, &d_sub, &nul, (void*)&lw.post_ffw_norm, &ls, &ne, &B, &eps };
                    cu.launch("post_norm_residual_batched", B, 1, 1, 256, 1, 1, 0, args, s);
                }

                // E4B Batched PLE Block via Native SM86 FP16 Tensor Cores!
                if (cfg.n_embd_ple > 0) {
                    int tot_h = B * ne;
                    void* cargs[] = { &d_h, &d_x_fp16, &tot_h };
                    cu.launch("fp32_to_fp16_batched", (tot_h + 255) / 256, 1, 1, 256, 1, 1, 0, cargs, s);
                    launch_gemm_tc_f16(lw.w_inp_gate, d_x_fp16, d_ple_gate, B, s);
                    int nl = cfg.n_layer, np = cfg.n_embd_ple, li = l;
                    void* margs[] = { &d_ple_gate, &d_ple_all, &d_x_fp16, &li, &nl, &np, &B };
                    cu.launch("ple_gate_mul_to_fp16_batched", (np + 127) / 128, B, 1, 128, 1, 1, 0, margs, s);
                    launch_gemm_tc_f16(lw.w_proj, d_x_fp16, d_ple_proj, B, s);
                    float ls = lw.layer_scale;
                    void* pargs[] = { &d_h, &d_ple_proj, &nul, (void*)&lw.post_norm, &ls, &ne, &B, &eps };
                    cu.launch("post_norm_residual_batched", B, 1, 1, 256, 1, 1, 0, pargs, s);
                }
            }

            if (off + B >= n_total) {
                CUdeviceptr d_h_last = d_h + (size_t)(B - 1) * ne * 4;
                CUdeviceptr d_out_tok_ptr = d_ctrl + 8;
                CUdeviceptr fp32_opt = (vocab_igpu > 0) ? d_shared_x : 0;
                void* nargs[] = { &d_h_last, &d_output_norm, &d_xq, &fp32_opt, &ne, &eps };
                cu.launch("rmsnorm_to_q8_1", 1, 1, 1, 256, 1, 1, 0, nargs, s);
                int M = vocab_dgpu, K = ne;
                if (out_logits) {
                    float sc = cfg.final_logit_softcap;
                    if (vocab_igpu > 0) {
                        cu.sync(s);
                        igpu.launch_lm_head_slice(igpu_w_lm_head, cl_shared_x, cl_lm_val, cl_lm_idx,
                                                  vocab_igpu, ne, vocab_dgpu, sc, cl_lm_logits);
                    }
                    void* args[] = {
                        &w_token_embd_dgpu.d_qs, &w_token_embd_dgpu.d_hdr, &d_xq,
                        &d_logits, &nul, &nul, &M, &K, &sc
                    };
                    cu.launch("gemv_q4_k_soa", lm_blocks, 1, 1, 128, 1, 1, 0, args, s);
                    cu.sync(s);
                    out_logits->resize(cfg.n_vocab);
                    cu.d2h(out_logits->data(), d_logits, (size_t)vocab_dgpu * 4);
                    if (vocab_igpu > 0) {
                        igpu.read_buf(cl_lm_logits, out_logits->data() + vocab_dgpu, (size_t)vocab_igpu * 4, true);
                    }
                    return 0;
                }
                if (vocab_igpu > 0) {
                    cu.sync(s);
                    igpu.launch_lm_head_slice(igpu_w_lm_head, cl_shared_x, cl_lm_val, cl_lm_idx,
                                              vocab_igpu, ne, vocab_dgpu, cfg.final_logit_softcap);
                }
                float sc = cfg.final_logit_softcap;
                void* args[] = {
                    &w_token_embd_dgpu.d_qs, &w_token_embd_dgpu.d_hdr, &d_xq,
                    &d_logits, &d_lm_bval, &d_lm_bidx, &M, &K, &sc
                };
                cu.launch("gemv_q4_k_soa", lm_blocks, 1, 1, 128, 1, 1, 0, args, s);
                int N = lm_blocks;
                void* rargs[] = { &d_lm_bval, &d_lm_bidx, &d_out_tok_ptr, &d_out_val, &N };
                cu.launch("final_argmax_reduce", 1, 1, 1, 256, 1, 1, 0, rargs, s);
                cu.sync(s);
                int best_tok = h_ctrl[2];
                if (vocab_igpu > 0) {
                    igpu.finish();
                    igpu.read_buf(cl_lm_val, h_igpu_lm_val.data(), (size_t)igpu_lm_groups * 4, true);
                    igpu.read_buf(cl_lm_idx, h_igpu_lm_idx.data(), (size_t)igpu_lm_groups * 4, true);
                    float best_val = h_out_val[0];
                    for (int i = 0; i < igpu_lm_groups; ++i) {
                        if (h_igpu_lm_val[i] > best_val) { best_val = h_igpu_lm_val[i]; best_tok = h_igpu_lm_idx[i]; }
                    }
                }
                return best_tok;
            }
        }
        cu.sync(s);
        return h_ctrl[2];
    }

    const Gemma4Config& config() const override { return cfg; }
    const Tokenizer& tokenizer() const override { return gguf.tok; }
    int max_ctx() const override { return opt.max_ctx; }
    EngineStats stats() const override {
        EngineStats st;
        st.vram_weights_bytes = vram_weights_bytes;
        st.vram_kv_bytes = vram_kv_bytes;
        st.vram_scratch_bytes = vram_scratch_bytes;
        st.igpu_weights_bytes = igpu_weights_bytes;
        st.nvme_saved_bytes = nvme_saved_bytes;
        st.nvme_hits = ple_nvme_cache.hits();
        st.nvme_misses = ple_nvme_cache.misses();
        st.nvme_mem_bytes = ple_nvme_cache.mem_bytes();
        auto [fv, tv] = cu.vram_info();
        st.vram_free_bytes = fv;
        st.vram_total_bytes = tv;
        st.gpu_name = cu.device_name;
        st.igpu_name = igpu.device_name;
        st.nvme_label = (cfg.n_embd_ple > 0) ? "NVMe PLE LRU Cache" : "";
        return st;
    }
};

} // namespace yoke
