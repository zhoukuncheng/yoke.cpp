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
#include "gemma4_engine.hpp" // for SoAWeight & KVCacheLayer structs

namespace yoke {

struct Q6KWeight {
    int M = 0;
    int K = 0;
    CUdeviceptr d_ql = 0;
    CUdeviceptr d_qh = 0;
    CUdeviceptr d_sc = 0;
    CUdeviceptr d_d  = 0;
};

struct Qwen35Layer {
    bool is_full_attn = false;
    int kv_idx = -1;
    int ssm_idx = -1;

    CUdeviceptr attn_norm = 0;      // Pre-Attention / Pre-SSM RMSNorm
    CUdeviceptr post_attn_norm = 0; // Pre-FFN RMSNorm

    // Gated DeltaNet SSM weights (when !is_full_attn)
    SoAWeight w_qkv;    // [10240, 5120] Q5_K
    SoAWeight w_gate_z; // [6144, 5120]  IQ4_XS
    SoAWeight w_alpha;  // [48, 5120]    IQ4_XS
    SoAWeight w_beta;   // [48, 5120]    IQ4_XS
    SoAWeight w_ssm_out;// [5120, 6144]  IQ4_XS
    CUdeviceptr d_conv1d = 0;   // [10240, 4] F32
    CUdeviceptr d_ssm_a = 0;    // [48] F32
    CUdeviceptr d_dt_bias = 0;  // [48] F32
    CUdeviceptr d_ssm_norm = 0; // [128] F32

    // Full Gated-Q Attention weights (when is_full_attn)
    SoAWeight wq; // [12288, 5120] (interleaved 24 x [256 Q, 256 Gate])
    SoAWeight wk; // [1024, 5120]
    SoAWeight wv; // [1024, 5120]
    SoAWeight wo; // [5120, 6144]
    CUdeviceptr d_q_norm = 0; // [256] F32
    CUdeviceptr d_k_norm = 0; // [256] F32

    // SwiGLU FFN (all 24 layers, mixed IQ4_XS / Q5_K on ffn_down + optional AMD 680M horizontal split!)
    int ffn_dgpu = 0;
    int ffn_igpu = 0;
    bool down_is_q5k = false;
    SoAWeight w_ff_gate, w_ff_up, w_ff_down;
    cl_mem igpu_w_gate = nullptr;
    cl_mem igpu_w_up = nullptr;
    cl_mem igpu_w_down = nullptr;
    HostSoAWeight ig_soa_gate, ig_soa_up, ig_soa_down;
};

struct SSMStateLayer {
    CUdeviceptr conv_state = 0; // [3, C_conv] F32
    CUdeviceptr state_S = 0;    // [n_v_heads, d_state, d_state] F32
    size_t conv_bytes = 0;
    size_t state_bytes = 0;
};

class Qwen35Engine : public EngineBase {
public:
    GGUFFile gguf;
    Gemma4Config cfg;
    CudaRuntime cu;
    IgpuOpenCL igpu;
    EngineOptions opt;

    std::vector<Qwen35Layer> layers;
    std::vector<KVCacheLayer> kv_cache;
    std::vector<SSMStateLayer> ssm_states;
    std::vector<int> igpu_split_layers;

    int c_conv = 10240;
    int n_qk_heads = 16;
    int n_v_heads = 48;
    int d_state = 128;
    int ssm_inner = 6144;
    int n_kv_attn = 4;

    // NVMe Streaming LRU Row Cache for 644 MiB token_embd.weight -> 0 VRAM, < 4 MiB RAM!
    NvmeRowCache embd_nvme_cache;
    uint32_t embd_type = GGML_TYPE_IQ4_XS;

    // LM Head (994.6 MiB Q6_K output.weight, SoA on dGPU + optional horizontal split to AMD 680M!)
    CUdeviceptr d_output_norm = 0;
    Q6KWeight w_output_dgpu;
    int vocab_dgpu = 0;
    int vocab_igpu = 0;
    cl_mem igpu_lm_ql = nullptr;
    cl_mem igpu_lm_qh = nullptr;
    cl_mem igpu_lm_sc = nullptr;
    cl_mem igpu_lm_d  = nullptr;

    // Scratchpads
    int prefill_batch = 320;
    CUdeviceptr d_x_fp16 = 0;
    CUdeviceptr d_h = 0;
    CUdeviceptr d_sub = 0;
    CUdeviceptr d_xq = 0;
    CUdeviceptr d_ff_mid = 0;  // aliased with d_qkv (SSM) & d_qg_raw (Full Attn)
    CUdeviceptr d_ff_up = 0;   // aliased with d_conv_out (SSM) & d_q (Full Attn)
    CUdeviceptr d_qkv = 0;
    CUdeviceptr d_conv_out = 0;
    CUdeviceptr d_qg_raw = 0;
    CUdeviceptr d_q = 0;
    CUdeviceptr d_gate_buf = 0; // [B, 6144] z_gate (SSM) / G_out (Full Attn)
    CUdeviceptr d_alpha = 0;
    CUdeviceptr d_beta = 0;
    CUdeviceptr d_k = 0;
    CUdeviceptr d_v = 0;
    CUdeviceptr d_attn_part_out = 0;
    CUdeviceptr d_attn_part_ml = 0;
    CUdeviceptr d_lm_bval = 0;
    CUdeviceptr d_lm_bidx = 0;
    CUdeviceptr d_logits = 0;
    CUdeviceptr d_ig_qs = 0;
    CUdeviceptr d_ig_qh = 0;
    CUdeviceptr d_ig_hdr = 0;
    int lm_blocks = 0;

    // Mapped zero-copy control & dual-GPU sync
    volatile int* h_ctrl = nullptr;
    CUdeviceptr d_ctrl = 0;
    volatile int* h_flags = nullptr;
    CUdeviceptr d_flags = 0;
    float* h_out_val = nullptr;
    CUdeviceptr d_out_val = 0;
    float* h_embd_in = nullptr;
    CUdeviceptr d_embd_in = 0;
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

    CUgraph decode_graph = nullptr;
    CUgraphExec decode_graph_exec = nullptr;
    bool graph_captured = false;
    int step_seq_counter = 0;

    std::thread igpu_thread;
    std::atomic<int> igpu_cmd_seq{0};
    std::atomic<int> igpu_done_seq{0};
    std::atomic<bool> igpu_stop{false};
    std::atomic<bool> igpu_failed{false};
    std::string igpu_error;
    bool igpu_thread_started = false;

    size_t vram_weights_bytes = 0;
    size_t vram_kv_bytes = 0;
    size_t vram_ssm_bytes = 0;
    size_t vram_scratch_bytes = 0;
    size_t igpu_weights_bytes = 0;
    size_t nvme_saved_bytes = 0;

    ~Qwen35Engine() {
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
        if (cfg.arch != "qwen35") {
            throw std::runtime_error("Expected qwen35 GGUF, got: " + cfg.arch);
        }
        n_qk_heads = cfg.ssm_group_count;
        n_v_heads  = cfg.ssm_time_step_rank;
        d_state    = cfg.ssm_state_size;
        ssm_inner  = cfg.ssm_inner_size;
        c_conv     = 2 * n_qk_heads * d_state + ssm_inner;
        n_kv_attn  = cfg.n_head_kv.empty() ? 4 : cfg.n_head_kv[0];

        cu.init(0);
        cu.compile_kernels(YOKE_CUDA_KERNELS, {
            "rmsnorm_to_q8_1", "rmsnorm_to_q8_1_batched", "quantize_fp32_to_q8_1",
            "gemv_iq4_xs_soa_1r", "gemv_iq4_xs_soa_2r",
            "gemv_q5_k_soa", "final_argmax_reduce", "copy_f32"
        });
        cu.compile_kernels(YOKE_EXTRA_CUDA_KERNELS, {
            "gemm_iq4_xs_tc_int8", "gemm_q5_k_tc_int8",
            "swiglu_to_q8_1_batched", "fp16_to_q8_1_batched",
            "gemv_iq4_xs_soa_fused_swiglu", "gemv_q5_k_soa_2r", "gemv_q6_k_soa",
            "qwen35_res_and_next_q8", "add_residual_batched",
            "qwen35_ssm_conv1d_silu", "qwen35_ssm_conv1d_silu_batched",
            "qwen35_ssm_delta_step", "qwen35_ssm_delta_batched",
            "qwen35_gated_q_rope_kv_write",
            "qwen35_flash_decode_p1", "qwen35_flash_decode_p2_gated",
            "qwen35_flash_prefill_attn_gated"
        });

        bool want_igpu = (opt.igpu_split > 0.0f || opt.lm_igpu_split > 0.0f);
        if (want_igpu && !igpu.init()) {
            std::fprintf(stderr, "[Warn] AMD/Intel OpenCL iGPU unavailable; falling back to single-GPU CUDA\n");
            opt.igpu_split = 0.0f;
            opt.lm_igpu_split = 0.0f;
            want_igpu = false;
        }

        if (!opt.quiet) {
            std::printf("[Yoke] Model : %s (%d layers: %d Gated-DeltaNet + %d Full-Attn, embd=%d, ff=%d, vocab=%d)\n",
                        cfg.name.c_str(), cfg.n_layer,
                        cfg.n_layer - cfg.n_layer / cfg.full_attention_interval,
                        cfg.n_layer / cfg.full_attention_interval,
                        cfg.n_embd, cfg.n_ff, cfg.n_vocab);
            std::printf("[Yoke] GPU 0 : %s (SM %d.%d, %d SMs, %.2f GiB VRAM)\n",
                        cu.device_name.c_str(), cu.cc_major, cu.cc_minor, cu.sm_count,
                        cu.total_vram / (1024.0 * 1024.0 * 1024.0));
            if (want_igpu) {
                std::printf("[Yoke] GPU 1 : %s (Zero-Copy UMA OpenCL, ffn_split=%.0f%% stride=%d, lm_split=%.0f%%)\n",
                            igpu.device_name.c_str(), opt.igpu_split * 100.0f, opt.igpu_stride, opt.lm_igpu_split * 100.0f);
            }
        }

        load_weights();
        alloc_state_and_scratch();
        start_igpu_worker_if_needed();

        auto t1 = std::chrono::steady_clock::now();
        double load_s = std::chrono::duration<double>(t1 - t0).count();
        auto [free_v, tot_v] = cu.vram_info();
        (void)tot_v;
        if (!opt.quiet) {
            std::printf("[Yoke] Loaded in %.2fs | dGPU VRAM: weights=%.1f MiB, KV(%s)=%.1f MiB, SSM=%.1f MiB, scratch=%.1f MiB (free=%.0f MiB)\n",
                        load_s, vram_weights_bytes / 1048576.0, opt.kv_q4 ? "Q4_0" : "Q8_0",
                        vram_kv_bytes / 1048576.0, vram_ssm_bytes / 1048576.0,
                        vram_scratch_bytes / 1048576.0, free_v / 1048576.0);
            std::printf("[Yoke] NVMe Streaming Cache: %.1f MiB token_embd kept on SSD (0 VRAM, LRU cap=%zu MiB)\n",
                        nvme_saved_bytes / 1048576.0, opt.nvme_cache_mb);
            if (igpu_weights_bytes > 0) {
                std::printf("[Yoke] AMD iGPU UMA: %.1f MiB weights zero-copy (%zu split FFN layers, %d LM-head rows)\n",
                            igpu_weights_bytes / 1048576.0, igpu_split_layers.size(), vocab_igpu);
            }
        }
    }

    void start_igpu_worker_if_needed() {
        if (!igpu.available || (igpu_split_layers.empty() && vocab_igpu == 0)) return;
        igpu_thread_started = true;
        igpu_thread = std::thread([this]() {
            int last_seq = 0;
            while (!igpu_stop.load(std::memory_order_acquire)) {
                int seq = igpu_cmd_seq.load(std::memory_order_acquire);
                if (seq == last_seq) { _mm_pause(); continue; }
                last_seq = seq;

                try {
                    int slot = 0;
                    for (int l : igpu_split_layers) {
                        slot++;
                        int target = seq + slot;
                        while (h_flags[0] < target) {
                            if (igpu_stop.load(std::memory_order_relaxed)) return;
                            _mm_pause();
                        }
                        _mm_lfence();
                        const Qwen35Layer& lw = layers[l];
                        igpu.run_ffn_slice_swiglu(lw.igpu_w_gate, lw.igpu_w_up, lw.igpu_w_down, lw.down_is_q5k,
                                                  cl_shared_x, cl_ffn_mid, cl_shared_partial,
                                                  lw.ffn_igpu, cfg.n_embd);
                        igpu.finish();
                        _mm_sfence();
                        h_flags[1] = target;
                        _mm_sfence();
                    }

                    if (vocab_igpu > 0) {
                        int lm_target = seq + 400;
                        while (h_flags[0] < lm_target) {
                            if (igpu_stop.load(std::memory_order_relaxed)) return;
                            _mm_pause();
                        }
                        _mm_lfence();
                        igpu.launch_lm_head_slice_q6k(igpu_lm_ql, igpu_lm_qh, igpu_lm_sc, igpu_lm_d,
                                                      cl_shared_x, cl_lm_val, cl_lm_idx,
                                                      vocab_igpu, cfg.n_embd, vocab_dgpu, cl_lm_logits);
                        igpu.finish();
                        igpu.read_buf(cl_lm_val, h_igpu_lm_val.data(), (size_t)igpu_lm_groups * 4, true);
                        igpu.read_buf(cl_lm_idx, h_igpu_lm_idx.data(), (size_t)igpu_lm_groups * 4, true);
                    }
                } catch (const std::exception& e) {
                    igpu_error = e.what();
                    igpu_failed.store(true, std::memory_order_release);
                    h_flags[1] = -1;
                    _mm_sfence();
                    igpu_done_seq.store(seq, std::memory_order_release);
                    return;
                }
                igpu_done_seq.store(seq, std::memory_order_release);
            }
        });
    }

    CUdeviceptr upload_f32_tensor(const std::string& name, const std::string& alt_name = "") {
        const TensorInfo* ti = gguf.find(name);
        if (!ti && !alt_name.empty()) ti = gguf.find(alt_name);
        if (!ti) throw std::runtime_error("Missing tensor: " + name);
        std::vector<uint8_t> buf(ti->nbytes);
        gguf.read_tensor(*ti, buf.data());
        CUdeviceptr d = cu.alloc(ti->nbytes);
        cu.h2d(d, buf.data(), ti->nbytes);
        vram_weights_bytes += ti->nbytes;
        return d;
    }

    SoAWeight upload_soa_weight(const TensorInfo& ti, std::vector<uint8_t>& tmp_raw,
                                std::vector<uint8_t>& tmp_qs, std::vector<uint8_t>& tmp_qh,
                                std::vector<uint8_t>& tmp_hdr) {
        SoAWeight w;
        w.type = ti.type;
        w.K = (int)ti.dims[0];
        w.M = (int)ti.dims[1];
        size_t n_blocks = ti.nelems / 256;
        tmp_raw.resize(ti.nbytes);
        gguf.read_tensor(ti, tmp_raw.data());

        if (ti.type == GGML_TYPE_IQ4_XS) {
            tmp_qs.resize(n_blocks * 128);
            tmp_hdr.resize(n_blocks * 8);
            repack_iq4_xs_to_soa(tmp_raw.data(), tmp_qs.data(), tmp_hdr.data(), n_blocks);
            w.d_qs = cu.alloc(tmp_qs.size());
            w.d_hdr = cu.alloc(tmp_hdr.size());
            cu.h2d(w.d_qs, tmp_qs.data(), tmp_qs.size());
            cu.h2d(w.d_hdr, tmp_hdr.data(), tmp_hdr.size());
            vram_weights_bytes += tmp_qs.size() + tmp_hdr.size();
        } else if (ti.type == GGML_TYPE_Q4_K) {
            tmp_qs.resize(n_blocks * 128);
            tmp_hdr.resize(n_blocks * 16);
            repack_q4_k_to_soa(tmp_raw.data(), tmp_qs.data(), tmp_hdr.data(), n_blocks);
            w.d_qs = cu.alloc(tmp_qs.size());
            w.d_hdr = cu.alloc(tmp_hdr.size());
            cu.h2d(w.d_qs, tmp_qs.data(), tmp_qs.size());
            cu.h2d(w.d_hdr, tmp_hdr.data(), tmp_hdr.size());
            vram_weights_bytes += tmp_qs.size() + tmp_hdr.size();
        } else if (ti.type == GGML_TYPE_Q5_K) {
            tmp_qs.resize(n_blocks * 128);
            tmp_qh.resize(n_blocks * 32);
            tmp_hdr.resize(n_blocks * 16);
            repack_q5_k_to_soa(tmp_raw.data(), tmp_qs.data(), tmp_qh.data(), tmp_hdr.data(), n_blocks);
            w.d_qs = cu.alloc(tmp_qs.size());
            w.d_qh = cu.alloc(tmp_qh.size());
            w.d_hdr = cu.alloc(tmp_hdr.size());
            cu.h2d(w.d_qs, tmp_qs.data(), tmp_qs.size());
            cu.h2d(w.d_qh, tmp_qh.data(), tmp_qh.size());
            cu.h2d(w.d_hdr, tmp_hdr.data(), tmp_hdr.size());
            vram_weights_bytes += tmp_qs.size() + tmp_qh.size() + tmp_hdr.size();
        } else {
            throw std::runtime_error("Unsupported Qwen35 weight type " + std::to_string(ti.type) + " for " + ti.name);
        }
        return w;
    }

    void load_weights() {
        std::vector<uint8_t> tmp_raw, tmp_qs, tmp_qh, tmp_hdr;
        d_output_norm = upload_f32_tensor("output_norm.weight");

        // 1. NVMe Streaming LRU Row Cache for token_embd.weight (644.1 MiB IQ4_XS -> 0 VRAM!)
        const TensorInfo* te = gguf.find("token_embd.weight");
        if (!te) throw std::runtime_error("Missing token_embd.weight");
        embd_type = te->type;
        size_t be, bb;
        ggml_type_block_info(te->type, be, bb);
        size_t te_row_bytes = (size_t)(cfg.n_embd / be) * bb;
        embd_nvme_cache.init(&gguf.file, gguf.data_offset + te->offset, te_row_bytes,
                             opt.nvme_cache_mb * 1024ULL * 1024ULL, (size_t)cfg.n_vocab);
        nvme_saved_bytes += te->nbytes;

        // 2. Output LM-Head (994.6 MiB Q6_K, SoA on dGPU + optional horizontal split to AMD 680M!)
        const TensorInfo* to = gguf.find("output.weight");
        if (!to) throw std::runtime_error("Missing output.weight");
        if (to->type != GGML_TYPE_Q6_K) throw std::runtime_error("Expected Q6_K output.weight");
        vocab_igpu = (opt.lm_igpu_split > 0.0f && igpu.available)
            ? ((int)(cfg.n_vocab * opt.lm_igpu_split) / 256) * 256 : 0;
        vocab_dgpu = cfg.n_vocab - vocab_igpu;

        int nb_row = cfg.n_embd / 256;
        w_output_dgpu.M = vocab_dgpu;
        w_output_dgpu.K = cfg.n_embd;
        w_output_dgpu.d_ql = cu.alloc((size_t)vocab_dgpu * nb_row * 128);
        w_output_dgpu.d_qh = cu.alloc((size_t)vocab_dgpu * nb_row * 64);
        w_output_dgpu.d_sc = cu.alloc((size_t)vocab_dgpu * nb_row * 16);
        w_output_dgpu.d_d  = cu.alloc((size_t)vocab_dgpu * nb_row * 2);
        vram_weights_bytes += (size_t)vocab_dgpu * nb_row * 210;

        std::vector<uint8_t> t_ql, t_qh, t_sc, t_d;
        const int chunk_rows = 16384;
        for (int r0 = 0; r0 < vocab_dgpu; r0 += chunk_rows) {
            int rc = std::min(chunk_rows, vocab_dgpu - r0);
            size_t nb = (size_t)rc * nb_row;
            tmp_raw.resize(nb * 210);
            t_ql.resize(nb * 128); t_qh.resize(nb * 64); t_sc.resize(nb * 16); t_d.resize(nb * 2);
            gguf.read_tensor_rows(*to, r0, rc, tmp_raw.data());
            repack_q6_k_to_soa(tmp_raw.data(), t_ql.data(), t_qh.data(), t_sc.data(), t_d.data(), nb);
            cu.h2d(w_output_dgpu.d_ql + (size_t)r0 * nb_row * 128, t_ql.data(), t_ql.size());
            cu.h2d(w_output_dgpu.d_qh + (size_t)r0 * nb_row * 64,  t_qh.data(), t_qh.size());
            cu.h2d(w_output_dgpu.d_sc + (size_t)r0 * nb_row * 16,  t_sc.data(), t_sc.size());
            cu.h2d(w_output_dgpu.d_d  + (size_t)r0 * nb_row * 2,   t_d.data(),  t_d.size());
        }
        if (vocab_igpu > 0) {
            size_t nb = (size_t)vocab_igpu * nb_row;
            tmp_raw.resize(nb * 210);
            t_ql.resize(nb * 128); t_qh.resize(nb * 64); t_sc.resize(nb * 16); t_d.resize(nb * 2);
            gguf.read_tensor_rows(*to, vocab_dgpu, vocab_igpu, tmp_raw.data());
            repack_q6_k_to_soa(tmp_raw.data(), t_ql.data(), t_qh.data(), t_sc.data(), t_d.data(), nb);
            igpu_lm_ql = igpu.alloc_uma_ro(t_ql.data(), t_ql.size());
            igpu_lm_qh = igpu.alloc_uma_ro(t_qh.data(), t_qh.size());
            igpu_lm_sc = igpu.alloc_uma_ro(t_sc.data(), t_sc.size());
            igpu_lm_d  = igpu.alloc_uma_ro(t_d.data(),  t_d.size());
            igpu_weights_bytes += nb * 210;
        }

        // 3. Load all 24 layers (18 Gated DeltaNet SSM + 6 Full Gated-Q Attention)
        layers.resize(cfg.n_layer);
        igpu_split_layers.clear();
        int kv_cnt = 0, ssm_cnt = 0;

        for (int l = 0; l < cfg.n_layer; ++l) {
            Qwen35Layer& lw = layers[l];
            std::string pfx = "blk." + std::to_string(l) + ".";
            lw.is_full_attn = (((l + 1) % cfg.full_attention_interval) == 0);
            lw.attn_norm      = upload_f32_tensor(pfx + "attn_norm.weight");
            lw.post_attn_norm = upload_f32_tensor(pfx + "post_attention_norm.weight");

            if (!lw.is_full_attn) {
                lw.ssm_idx   = ssm_cnt++;
                lw.w_qkv     = upload_soa_weight(*gguf.find(pfx + "attn_qkv.weight"),  tmp_raw, tmp_qs, tmp_qh, tmp_hdr);
                lw.w_gate_z  = upload_soa_weight(*gguf.find(pfx + "attn_gate.weight"), tmp_raw, tmp_qs, tmp_qh, tmp_hdr);
                lw.w_alpha   = upload_soa_weight(*gguf.find(pfx + "ssm_alpha.weight"), tmp_raw, tmp_qs, tmp_qh, tmp_hdr);
                lw.w_beta    = upload_soa_weight(*gguf.find(pfx + "ssm_beta.weight"),  tmp_raw, tmp_qs, tmp_qh, tmp_hdr);
                lw.w_ssm_out = upload_soa_weight(*gguf.find(pfx + "ssm_out.weight"),   tmp_raw, tmp_qs, tmp_qh, tmp_hdr);
                lw.d_conv1d  = upload_f32_tensor(pfx + "ssm_conv1d.weight");
                lw.d_ssm_a   = upload_f32_tensor(pfx + "ssm_a", pfx + "ssm_a.weight");
                lw.d_dt_bias = upload_f32_tensor(pfx + "ssm_dt.bias");
                lw.d_ssm_norm= upload_f32_tensor(pfx + "ssm_norm.weight");
            } else {
                lw.kv_idx   = kv_cnt++;
                lw.wq       = upload_soa_weight(*gguf.find(pfx + "attn_q.weight"),      tmp_raw, tmp_qs, tmp_qh, tmp_hdr);
                lw.wk       = upload_soa_weight(*gguf.find(pfx + "attn_k.weight"),      tmp_raw, tmp_qs, tmp_qh, tmp_hdr);
                lw.wv       = upload_soa_weight(*gguf.find(pfx + "attn_v.weight"),      tmp_raw, tmp_qs, tmp_qh, tmp_hdr);
                lw.wo       = upload_soa_weight(*gguf.find(pfx + "attn_output.weight"), tmp_raw, tmp_qs, tmp_qh, tmp_hdr);
                lw.d_q_norm = upload_f32_tensor(pfx + "attn_q_norm.weight");
                lw.d_k_norm = upload_f32_tensor(pfx + "attn_k_norm.weight");
            }

            const TensorInfo* tg = gguf.find(pfx + "ffn_gate.weight");
            const TensorInfo* tu = gguf.find(pfx + "ffn_up.weight");
            const TensorInfo* td = gguf.find(pfx + "ffn_down.weight");
            if (!tg || !tu || !td) throw std::runtime_error("Missing FFN weights in Qwen35 layer " + std::to_string(l));
            if (tg->type != GGML_TYPE_IQ4_XS || tu->type != GGML_TYPE_IQ4_XS) {
                throw std::runtime_error("Qwen35Engine fused SwiGLU requires IQ4_XS ffn_gate/ffn_up (got types " +
                                         std::to_string(tg->type) + "/" + std::to_string(tu->type) + " in layer " +
                                         std::to_string(l) + ")");
            }
            if (td->type != GGML_TYPE_IQ4_XS && td->type != GGML_TYPE_Q5_K) {
                throw std::runtime_error("Qwen35Engine requires IQ4_XS or Q5_K ffn_down (got type " +
                                         std::to_string(td->type) + " in layer " + std::to_string(l) + ")");
            }
            lw.down_is_q5k = (td->type == GGML_TYPE_Q5_K);

            bool split_this = (opt.igpu_split > 0.0f && igpu.available &&
                               tg->type == GGML_TYPE_IQ4_XS && tu->type == GGML_TYPE_IQ4_XS &&
                               (td->type == GGML_TYPE_IQ4_XS || td->type == GGML_TYPE_Q5_K) &&
                               (l % std::max(1, opt.igpu_stride) == 0));
            lw.ffn_igpu = split_this ? ((int)(cfg.n_ff * opt.igpu_split) / 256) * 256 : 0;
            lw.ffn_dgpu = cfg.n_ff - lw.ffn_igpu;

            if (lw.ffn_igpu == 0) {
                lw.w_ff_gate = upload_soa_weight(*tg, tmp_raw, tmp_qs, tmp_qh, tmp_hdr);
                lw.w_ff_up   = upload_soa_weight(*tu, tmp_raw, tmp_qs, tmp_qh, tmp_hdr);
                lw.w_ff_down = upload_soa_weight(*td, tmp_raw, tmp_qs, tmp_qh, tmp_hdr);
            } else {
                igpu_split_layers.push_back(l);
                int nb_e = cfg.n_embd / 256;
                auto split_row_iq4 = [&](const TensorInfo& ti, SoAWeight& dgpu_w, cl_mem& igpu_buf, HostSoAWeight& ig_soa) {
                    size_t nb_d = (size_t)lw.ffn_dgpu * nb_e;
                    tmp_raw.resize(nb_d * 136); tmp_qs.resize(nb_d * 128); tmp_hdr.resize(nb_d * 8);
                    gguf.read_tensor_rows(ti, 0, lw.ffn_dgpu, tmp_raw.data());
                    repack_iq4_xs_to_soa(tmp_raw.data(), tmp_qs.data(), tmp_hdr.data(), nb_d);
                    dgpu_w.type = GGML_TYPE_IQ4_XS; dgpu_w.M = lw.ffn_dgpu; dgpu_w.K = cfg.n_embd;
                    dgpu_w.d_qs = cu.alloc(tmp_qs.size()); dgpu_w.d_hdr = cu.alloc(tmp_hdr.size());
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
                split_row_iq4(*tg, lw.w_ff_gate, lw.igpu_w_gate, lw.ig_soa_gate);
                split_row_iq4(*tu, lw.w_ff_up,   lw.igpu_w_up,   lw.ig_soa_up);

                tmp_raw.resize(td->nbytes);
                gguf.read_tensor(*td, tmp_raw.data());
                int nb_dgpu = lw.ffn_dgpu / 256;
                int nb_igpu = lw.ffn_igpu / 256;
                size_t nb_dn_i = (size_t)cfg.n_embd * nb_igpu;
                if (!lw.down_is_q5k) {
                    tmp_qs.resize((size_t)cfg.n_embd * nb_dgpu * 128);
                    tmp_hdr.resize((size_t)cfg.n_embd * nb_dgpu * 8);
                    extract_iq4_xs_col_slice_soa(tmp_raw.data(), cfg.n_embd, cfg.n_ff, 0, nb_dgpu, tmp_qs.data(), tmp_hdr.data());
                    lw.w_ff_down.type = GGML_TYPE_IQ4_XS; lw.w_ff_down.M = cfg.n_embd; lw.w_ff_down.K = lw.ffn_dgpu;
                    lw.w_ff_down.d_qs = cu.alloc(tmp_qs.size()); lw.w_ff_down.d_hdr = cu.alloc(tmp_hdr.size());
                    cu.h2d(lw.w_ff_down.d_qs, tmp_qs.data(), tmp_qs.size());
                    cu.h2d(lw.w_ff_down.d_hdr, tmp_hdr.data(), tmp_hdr.size());
                    vram_weights_bytes += tmp_qs.size() + tmp_hdr.size();

                    std::vector<uint8_t> ig_dn(nb_dn_i * 136);
                    extract_iq4_xs_col_slice_aos(tmp_raw.data(), cfg.n_embd, cfg.n_ff, nb_dgpu, nb_igpu, ig_dn.data());
                    lw.igpu_w_down = igpu.alloc_uma_ro(ig_dn.data(), ig_dn.size());
                    igpu_weights_bytes += ig_dn.size();

                    lw.ig_soa_down.type = GGML_TYPE_IQ4_XS;
                    lw.ig_soa_down.M = cfg.n_embd; lw.ig_soa_down.K = lw.ffn_igpu;
                    lw.ig_soa_down.qs.resize(nb_dn_i * 128);
                    lw.ig_soa_down.hdr.resize(nb_dn_i * 8);
                    repack_iq4_xs_to_soa(ig_dn.data(), lw.ig_soa_down.qs.data(), lw.ig_soa_down.hdr.data(), nb_dn_i);
                } else {
                    tmp_qs.resize((size_t)cfg.n_embd * nb_dgpu * 128);
                    tmp_qh.resize((size_t)cfg.n_embd * nb_dgpu * 32);
                    tmp_hdr.resize((size_t)cfg.n_embd * nb_dgpu * 16);
                    extract_q5_k_col_slice_soa(tmp_raw.data(), cfg.n_embd, cfg.n_ff, 0, nb_dgpu,
                                               tmp_qs.data(), tmp_qh.data(), tmp_hdr.data());
                    lw.w_ff_down.type = GGML_TYPE_Q5_K; lw.w_ff_down.M = cfg.n_embd; lw.w_ff_down.K = lw.ffn_dgpu;
                    lw.w_ff_down.d_qs = cu.alloc(tmp_qs.size());
                    lw.w_ff_down.d_qh = cu.alloc(tmp_qh.size());
                    lw.w_ff_down.d_hdr = cu.alloc(tmp_hdr.size());
                    cu.h2d(lw.w_ff_down.d_qs, tmp_qs.data(), tmp_qs.size());
                    cu.h2d(lw.w_ff_down.d_qh, tmp_qh.data(), tmp_qh.size());
                    cu.h2d(lw.w_ff_down.d_hdr, tmp_hdr.data(), tmp_hdr.size());
                    vram_weights_bytes += tmp_qs.size() + tmp_qh.size() + tmp_hdr.size();

                    std::vector<uint8_t> ig_dn(nb_dn_i * 176);
                    extract_q5_k_col_slice_aos(tmp_raw.data(), cfg.n_embd, cfg.n_ff, nb_dgpu, nb_igpu, ig_dn.data());
                    lw.igpu_w_down = igpu.alloc_uma_ro(ig_dn.data(), ig_dn.size());
                    igpu_weights_bytes += ig_dn.size();

                    lw.ig_soa_down.type = GGML_TYPE_Q5_K;
                    lw.ig_soa_down.M = cfg.n_embd; lw.ig_soa_down.K = lw.ffn_igpu;
                    lw.ig_soa_down.qs.resize(nb_dn_i * 128);
                    lw.ig_soa_down.qh.resize(nb_dn_i * 32);
                    lw.ig_soa_down.hdr.resize(nb_dn_i * 16);
                    repack_q5_k_to_soa(ig_dn.data(), lw.ig_soa_down.qs.data(), lw.ig_soa_down.qh.data(), lw.ig_soa_down.hdr.data(), nb_dn_i);
                }
            }
        }
        kv_cache.resize(kv_cnt);
        ssm_states.resize(ssm_cnt);
    }

    void alloc_state_and_scratch() {
        // 1. KV cache (only 6 Full-Attn layers!)
        for (auto& kv : kv_cache) {
            kv.n_kv = n_kv_attn;
            kv.head_dim = cfg.head_dim;
            kv.ring_size = opt.max_ctx;
            size_t elems = (size_t)kv.ring_size * kv.n_kv * kv.head_dim;
            size_t q_bytes = opt.kv_q4 ? (elems / 2) : elems;
            size_t d_bytes = (elems / 32) * 2;
            kv.k_q = cu.alloc_zero(q_bytes);
            kv.k_d = cu.alloc_zero(d_bytes);
            kv.v_q = cu.alloc_zero(q_bytes);
            kv.v_d = cu.alloc_zero(d_bytes);
            vram_kv_bytes += 2 * (q_bytes + d_bytes);
        }

        // 2. SSM Recurrent States (18 layers x 3.12 MiB = 56.2 MiB total!)
        for (auto& st : ssm_states) {
            st.conv_bytes  = (size_t)(cfg.ssm_conv_kernel - 1) * c_conv * 4;
            st.state_bytes = (size_t)n_v_heads * d_state * d_state * 4;
            st.conv_state  = cu.alloc_zero(st.conv_bytes);
            st.state_S     = cu.alloc_zero(st.state_bytes);
            vram_ssm_bytes += st.conv_bytes + st.state_bytes;
        }

        auto [free_after, tot_v] = cu.vram_info();
        (void)tot_v;
        if (free_after > 380ULL * 1024 * 1024)      prefill_batch = 320;
        else if (free_after > 200ULL * 1024 * 1024) prefill_batch = 192;
        else                                        prefill_batch = 128;

        int max_q_dim = cfg.n_head * cfg.head_dim; // 6144
        int max_k = std::max({cfg.n_embd, cfg.n_ff, max_q_dim, ssm_inner});
        int max_x_in = std::max({cfg.n_embd, max_q_dim, ssm_inner});

        size_t before = cu.allocated_vram;
        d_h    = cu.alloc((size_t)prefill_batch * cfg.n_embd * 4);
        d_sub  = cu.alloc((size_t)prefill_batch * cfg.n_embd * 4);
        d_xq   = cu.alloc((size_t)prefill_batch * (max_k / 32) * 40);

        size_t ff_mid_b = std::max({(size_t)prefill_batch * cfg.n_ff * 4,
                                    (size_t)prefill_batch * (size_t)(2 * max_q_dim) * 4,
                                    (size_t)prefill_batch * (size_t)c_conv * 4});
        size_t ff_up_b  = std::max({(size_t)prefill_batch * cfg.n_ff * 4,
                                    (size_t)prefill_batch * (size_t)c_conv * 4});
        d_ff_mid   = cu.alloc(ff_mid_b);
        d_ff_up    = cu.alloc(ff_up_b);
        d_qkv      = d_ff_mid;
        d_qg_raw   = d_ff_mid;
        d_conv_out = d_ff_up;
        d_q        = d_ff_up;

        d_gate_buf = cu.alloc((size_t)prefill_batch * std::max(ssm_inner, max_q_dim) * 4);
        d_alpha    = cu.alloc((size_t)prefill_batch * n_v_heads * 4);
        d_beta     = cu.alloc((size_t)prefill_batch * n_v_heads * 4);
        d_k        = cu.alloc((size_t)prefill_batch * n_kv_attn * cfg.head_dim * 4);
        d_v        = cu.alloc((size_t)prefill_batch * n_kv_attn * cfg.head_dim * 4);
        d_attn_part_out = cu.alloc((size_t)cfg.n_head * 8 * cfg.head_dim * 4);
        d_attn_part_ml  = cu.alloc((size_t)cfg.n_head * 8 * 2 * 4);
        d_x_fp16   = cu.alloc((size_t)prefill_batch * max_x_in * 2);

        lm_blocks = (vocab_dgpu + 7) / 8;
        d_lm_bval = cu.alloc((size_t)lm_blocks * 4);
        d_lm_bidx = cu.alloc((size_t)lm_blocks * 4);
        d_logits  = cu.alloc((size_t)cfg.n_vocab * 4);
        if (!igpu_split_layers.empty()) {
            size_t max_qs = 0, max_qh = 0, max_hdr = 0;
            for (int l : igpu_split_layers) {
                max_qs  = std::max({max_qs,  layers[l].ig_soa_gate.qs.size(),  layers[l].ig_soa_down.qs.size()});
                max_qh  = std::max(max_qh,   layers[l].ig_soa_down.qh.size());
                max_hdr = std::max({max_hdr, layers[l].ig_soa_gate.hdr.size(), layers[l].ig_soa_down.hdr.size()});
            }
            if (max_qs > 0)  d_ig_qs  = cu.alloc(max_qs);
            if (max_qh > 0)  d_ig_qh  = cu.alloc(max_qh);
            if (max_hdr > 0) d_ig_hdr = cu.alloc(max_hdr);
        }
        vram_scratch_bytes = cu.allocated_vram - before;

        h_ctrl     = (volatile int*)cu.alloc_mapped_host(64, d_ctrl);
        h_flags    = (volatile int*)cu.alloc_mapped_host(64, d_flags);
        h_out_val  = (float*)cu.alloc_mapped_host(64, d_out_val);
        h_embd_in  = (float*)cu.alloc_mapped_host((size_t)cfg.n_embd * 4, d_embd_in);
        h_shared_x = (float*)cu.alloc_mapped_host((size_t)cfg.n_embd * 4, d_shared_x);
        h_shared_partial = (float*)cu.alloc_mapped_host((size_t)cfg.n_embd * 4, d_shared_partial);

        if (igpu.available && (!igpu_split_layers.empty() || vocab_igpu > 0)) {
            cl_shared_x       = igpu.wrap_host_ptr(h_shared_x, (size_t)cfg.n_embd * 4, CL_MEM_READ_ONLY);
            cl_shared_partial = igpu.wrap_host_ptr(h_shared_partial, (size_t)cfg.n_embd * 4, CL_MEM_WRITE_ONLY);
            int max_ig_ff = 0;
            for (const auto& lw : layers) max_ig_ff = std::max(max_ig_ff, lw.ffn_igpu);
            if (max_ig_ff > 0) cl_ffn_mid = igpu.alloc_uma_rw((size_t)max_ig_ff * 4);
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

    void reset_state() override {
        for (auto& kv : kv_cache) {
            size_t elems = (size_t)kv.ring_size * kv.n_kv * kv.head_dim;
            size_t q_bytes = opt.kv_q4 ? (elems / 2) : elems;
            size_t d_bytes = (elems / 32) * 2;
            cu.check(cu.cuMemsetD8_v2(kv.k_q, 0, q_bytes), "reset qwen k_q");
            cu.check(cu.cuMemsetD8_v2(kv.k_d, 0, d_bytes), "reset qwen k_d");
            cu.check(cu.cuMemsetD8_v2(kv.v_q, 0, q_bytes), "reset qwen v_q");
            cu.check(cu.cuMemsetD8_v2(kv.v_d, 0, d_bytes), "reset qwen v_d");
        }
        for (auto& st : ssm_states) {
            cu.check(cu.cuMemsetD8_v2(st.conv_state, 0, st.conv_bytes), "reset conv_state");
            cu.check(cu.cuMemsetD8_v2(st.state_S, 0, st.state_bytes), "reset state_S");
        }
    }

    void launch_gemv(const SoAWeight& w, CUdeviceptr xq, CUdeviceptr y, CUstream s) {
        int M = w.M, K = w.K;
        if (w.type == GGML_TYPE_IQ4_XS) {
            if (M >= 1024 && (M & 1) == 0) {
                void* args[] = { (void*)&w.d_qs, (void*)&w.d_hdr, &xq, &y, &M, &K };
                cu.launch("gemv_iq4_xs_soa_2r", (unsigned int)((M + 7) / 8), 1, 1, 128, 1, 1, 0, args, s);
            } else {
                void* args[] = { (void*)&w.d_qs, (void*)&w.d_hdr, &xq, &y, &M, &K };
                cu.launch("gemv_iq4_xs_soa_1r", (unsigned int)((M + 3) / 4), 1, 1, 128, 1, 1, 0, args, s);
            }
        } else if (w.type == GGML_TYPE_Q5_K) {
            if (M >= 512 && (M & 1) == 0) {
                void* args[] = { (void*)&w.d_qs, (void*)&w.d_qh, (void*)&w.d_hdr, &xq, &y, &M, &K };
                cu.launch("gemv_q5_k_soa_2r", (unsigned int)((M + 7) / 8), 1, 1, 128, 1, 1, 0, args, s);
            } else {
                void* args[] = { (void*)&w.d_qs, (void*)&w.d_qh, (void*)&w.d_hdr, &xq, &y, &M, &K };
                cu.launch("gemv_q5_k_soa", (unsigned int)((M + 3) / 4), 1, 1, 128, 1, 1, 0, args, s);
            }
        } else {
            throw std::runtime_error("Unsupported GEMV type in Qwen35: " + std::to_string(w.type));
        }
    }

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
            throw std::runtime_error("Unsupported Qwen35 TC weight type: " + std::to_string(w.type));
        }
    }

    void dequant_embd_row(int token_id, float* dst) {
        const uint8_t* raw = embd_nvme_cache.get_row(token_id);
        if (embd_type == GGML_TYPE_IQ4_XS) dequant_row_iq4_xs(raw, dst, cfg.n_embd);
        else if (embd_type == GGML_TYPE_Q4_K) dequant_row_q4_k(raw, dst, cfg.n_embd);
        else if (embd_type == GGML_TYPE_Q5_K) dequant_row_q5_k(raw, dst, cfg.n_embd);
        else throw std::runtime_error("Unsupported token_embd type: " + std::to_string(embd_type));
    }

    void enqueue_decode_graph(CUstream s) {
        CUdeviceptr d_pos_ptr     = d_ctrl + 4;
        CUdeviceptr d_out_tok_ptr = d_ctrl + 8;
        CUdeviceptr d_seq_ptr     = d_ctrl + 12;
        CUdeviceptr d_flag_sig    = d_flags;
        CUdeviceptr d_flag_wait   = d_flags + 4;
        CUdeviceptr nul = 0;

        int ne = cfg.n_embd;
        float eps = cfg.rms_eps;
        int kv_q4_i = opt.kv_q4 ? 1 : 0;
        float attn_scale = 1.0f / std::sqrt((float)cfg.head_dim);

        // 1. Copy NVMe-streamed embedding from mapped host -> d_h, then Layer 0 attn_norm -> Q8_1
        {
            void* cargs[] = { &d_h, &d_embd_in, &ne };
            cu.launch("copy_f32", (ne + 255) / 256, 1, 1, 256, 1, 1, 0, cargs, s);
            void* nargs[] = { &d_h, (void*)&layers[0].attn_norm, &d_xq, &nul, &ne, &eps };
            cu.launch("rmsnorm_to_q8_1", 1, 1, 1, 256, 1, 1, 0, nargs, s);
        }

        int split_slot = 0;
        for (int l = 0; l < cfg.n_layer; ++l) {
            const Qwen35Layer& lw = layers[l];

            if (!lw.is_full_attn) {
                // --- Gated DeltaNet SSM Layer ---
                const SSMStateLayer& st = ssm_states[lw.ssm_idx];
                launch_gemv(lw.w_qkv,    d_xq, d_qkv,      s);
                launch_gemv(lw.w_gate_z, d_xq, d_gate_buf, s);
                launch_gemv(lw.w_alpha,  d_xq, d_alpha,    s);
                launch_gemv(lw.w_beta,   d_xq, d_beta,     s);

                {
                    void* ca[] = { &d_qkv, (void*)&st.conv_state, (void*)&lw.d_conv1d, &d_conv_out, &c_conv };
                    cu.launch("qwen35_ssm_conv1d_silu", (c_conv + 255) / 256, 1, 1, 256, 1, 1, 0, ca, s);
                }
                {
                    void* da[] = {
                        &d_conv_out, &d_gate_buf, &d_alpha, &d_beta,
                        (void*)&lw.d_ssm_a, (void*)&lw.d_dt_bias, (void*)&lw.d_ssm_norm,
                        (void*)&st.state_S, &d_xq,
                        &n_qk_heads, &n_v_heads, &d_state, &eps
                    };
                    cu.launch("qwen35_ssm_delta_step", n_v_heads, 1, 1, d_state, 1, 1, 0, da, s);
                }
                launch_gemv(lw.w_ssm_out, d_xq, d_sub, s);
            } else {
                // --- Full Gated-Q Attention Layer ---
                const KVCacheLayer& kv = kv_cache[lw.kv_idx];
                launch_gemv(lw.wq, d_xq, d_qg_raw, s);
                launch_gemv(lw.wk, d_xq, d_k,      s);
                launch_gemv(lw.wv, d_xq, d_v,      s);

                {
                    int B1 = 1, p0 = 0;
                    int nh = cfg.n_head, nkv = n_kv_attn, hd = cfg.head_dim, rd = cfg.rope_dim, rsz = kv.ring_size;
                    float fbase = cfg.rope_freq_base;
                    void* args[] = {
                        &d_qg_raw, &d_k, &d_v, (void*)&lw.d_q_norm, (void*)&lw.d_k_norm,
                        &d_q, &d_gate_buf,
                        (void*)&kv.k_q, (void*)&kv.k_d, (void*)&kv.v_q, (void*)&kv.v_d,
                        &d_pos_ptr, &p0, &B1, &nh, &nkv, &hd, &rd, &rsz, &fbase, &eps, &kv_q4_i
                    };
                    cu.launch("qwen35_gated_q_rope_kv_write", nh + 2 * nkv, 1, 1, hd, 1, 1, 0, args, s);
                }
                {
                    int nh = cfg.n_head, nkv = n_kv_attn, hd = cfg.head_dim, rsz = kv.ring_size;
                    void* p1[] = {
                        &d_q, (void*)&kv.k_q, (void*)&kv.k_d, (void*)&kv.v_q, (void*)&kv.v_d,
                        &d_attn_part_out, &d_attn_part_ml, &d_pos_ptr,
                        &nh, &nkv, &hd, &rsz, &attn_scale, &kv_q4_i
                    };
                    cu.launch("qwen35_flash_decode_p1", nh, 8, 1, 128, 1, 1, 0, p1, s);
                    void* p2[] = { &d_attn_part_out, &d_attn_part_ml, &d_gate_buf, &d_xq, &nh, &hd };
                    cu.launch("qwen35_flash_decode_p2_gated", nh, 1, 1, hd, 1, 1, 0, p2, s);
                }
                launch_gemv(lw.wo, d_xq, d_sub, s);
            }

            // Super-Fused: h += sub -> RMSNorm(post_attn_norm) -> Q8_1 (+ wake AMD 680M if split!)
            int cur_slot = 0;
            if (lw.ffn_igpu > 0) cur_slot = ++split_slot;
            {
                CUdeviceptr fp32_opt = (lw.ffn_igpu > 0) ? d_shared_x : 0;
                CUdeviceptr sig_f    = (lw.ffn_igpu > 0) ? d_flag_sig : 0;
                int woff = 0, soff = cur_slot;
                void* args[] = {
                    &d_h, &d_sub, &nul, (void*)&lw.post_attn_norm,
                    &d_xq, &fp32_opt, &nul, &sig_f, &d_seq_ptr, &woff, &soff, &ne, &eps
                };
                cu.launch("qwen35_res_and_next_q8", 1, 1, 1, 256, 1, 1, 0, args, s);
            }

            // Fused SwiGLU FFN (RTX 3070 Ti runs CONCURRENTLY with AMD 680M!)
            {
                int M = lw.w_ff_gate.M, K = lw.w_ff_gate.K;
                void* args[] = {
                    (void*)&lw.w_ff_gate.d_qs, (void*)&lw.w_ff_gate.d_hdr,
                    (void*)&lw.w_ff_up.d_qs,   (void*)&lw.w_ff_up.d_hdr,
                    &d_xq, &d_ff_mid, &M, &K
                };
                cu.launch("gemv_iq4_xs_soa_fused_swiglu", (M + 3) / 4, 1, 1, 128, 1, 1, 0, args, s);
                void* qargs[] = { &d_ff_mid, &d_xq, &M };
                cu.launch("quantize_fp32_to_q8_1", ((M >> 5) + 3) / 4, 1, 1, 128, 1, 1, 0, qargs, s);
                launch_gemv(lw.w_ff_down, d_xq, d_sub, s);
            }

            // Super-Fused: Wait AMD 680M + h += sub + igpu_partial -> Next attn_norm (or output_norm!)
            {
                bool is_last = (l == cfg.n_layer - 1);
                CUdeviceptr ig_add  = (lw.ffn_igpu > 0) ? d_shared_partial : 0;
                CUdeviceptr wait_f  = (lw.ffn_igpu > 0) ? d_flag_wait : 0;
                CUdeviceptr next_nw = is_last ? d_output_norm : layers[l + 1].attn_norm;
                bool sig_lm = (is_last && vocab_igpu > 0);
                CUdeviceptr fp32_opt = sig_lm ? d_shared_x : 0;
                CUdeviceptr sig_f    = sig_lm ? d_flag_sig : 0;
                int woff = cur_slot, soff = sig_lm ? 400 : 0;
                void* args[] = {
                    &d_h, &d_sub, &ig_add, &next_nw,
                    &d_xq, &fp32_opt, &wait_f, &sig_f, &d_seq_ptr, &woff, &soff, &ne, &eps
                };
                cu.launch("qwen35_res_and_next_q8", 1, 1, 1, 256, 1, 1, 0, args, s);
            }
        }

        // Q6_K LM Head -> Single-Pass d_logits + Argmax
        {
            int M = vocab_dgpu, K = ne;
            void* args[] = {
                &w_output_dgpu.d_ql, &w_output_dgpu.d_qh, &w_output_dgpu.d_sc, &w_output_dgpu.d_d,
                &d_xq, &d_logits, &d_lm_bval, &d_lm_bidx, &M, &K
            };
            cu.launch("gemv_q6_k_soa", lm_blocks, 1, 1, 128, 1, 1, 0, args, s);
            int N = lm_blocks;
            void* rargs[] = { &d_lm_bval, &d_lm_bidx, &d_out_tok_ptr, &d_out_val, &N };
            cu.launch("final_argmax_reduce", 1, 1, 1, 256, 1, 1, 0, rargs, s);
        }
    }

    int decode_step(int token_id, int pos) override {
        bool is_dual = (!igpu_split_layers.empty() || vocab_igpu > 0);
        step_seq_counter += 512;
        int cur_seq = step_seq_counter;

        h_ctrl[0] = token_id;
        h_ctrl[1] = pos;
        h_ctrl[3] = cur_seq;
        dequant_embd_row(token_id, h_embd_in);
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

        if (is_dual) {
            if (igpu_failed.load(std::memory_order_acquire)) {
                throw std::runtime_error("iGPU worker previously failed: " + igpu_error);
            }
            igpu_cmd_seq.store(cur_seq, std::memory_order_release);
        }

        if (opt.use_graph) cu.check(cu.cuGraphLaunch(decode_graph_exec, cu.stream_main), "GraphLaunch");
        else               enqueue_decode_graph(cu.stream_main);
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
                if (h_igpu_lm_val[i] > best_val) { best_val = h_igpu_lm_val[i]; best_tok = h_igpu_lm_idx[i]; }
            }
        }
        return best_tok;
    }

    void decode_step_logits(int token_id, int pos, std::vector<float>& out_logits) override {
        // decode_step already computed d_logits (and cl_lm_logits on iGPU) in a single pass!
        decode_step(token_id, pos);
        out_logits.resize(cfg.n_vocab);
        cu.d2h(out_logits.data(), d_logits, (size_t)vocab_dgpu * 4);
        if (vocab_igpu > 0) {
            igpu.read_buf(cl_lm_logits, out_logits.data() + vocab_dgpu, (size_t)vocab_igpu * 4, true);
        }
    }

    int prefill(const std::vector<int>& tokens, int pos_start = 0) override {
        if (tokens.empty()) return cfg.bos_id;
        if (tokens.size() < 4) {
            int next_tok = 0;
            for (size_t i = 0; i < tokens.size(); ++i) next_tok = decode_step(tokens[i], pos_start + (int)i);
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
            for (size_t i = 0; i + 1 < tokens.size(); ++i) decode_step(tokens[i], pos_start + (int)i);
            decode_step_logits(tokens.back(), pos_start + (int)tokens.size() - 1, out_logits);
        }
    }

    int run_prefill_tc(const std::vector<int>& tokens, int pos_start, std::vector<float>* out_logits) {
        CUstream s = cu.stream_main;
        int n_total = (int)tokens.size();
        int ne = cfg.n_embd;
        float eps = cfg.rms_eps;
        int kv_q4_i = opt.kv_q4 ? 1 : 0;
        float attn_scale = 1.0f / std::sqrt((float)cfg.head_dim);
        CUdeviceptr nul = 0;

        std::vector<float> h_batch_emb((size_t)prefill_batch * ne);

        for (int off = 0; off < n_total; off += prefill_batch) {
            int B = std::min(prefill_batch, n_total - off);
            int p0 = pos_start + off;

            // 1. Batched NVMe LRU Embedding Lookup -> single H2D into d_h!
            for (int t = 0; t < B; ++t) {
                dequant_embd_row(tokens[off + t], h_batch_emb.data() + (size_t)t * ne);
            }
            cu.h2d(d_h, h_batch_emb.data(), (size_t)B * ne * 4);

            // 2. All 24 Decoder Layers via Native Ampere SM86 INT8 Tensor Cores (mma.sync.m16n8k32)!
            for (int l = 0; l < cfg.n_layer; ++l) {
                const Qwen35Layer& lw = layers[l];

                {
                    void* args[] = { &d_h, (void*)&lw.attn_norm, &d_xq, &nul, &ne, &B, &eps };
                    cu.launch("rmsnorm_to_q8_1_batched", B, 1, 1, 256, 1, 1, 0, args, s);
                }

                if (!lw.is_full_attn) {
                    const SSMStateLayer& st = ssm_states[lw.ssm_idx];
                    launch_gemm_tc_q8(lw.w_qkv,    d_xq, d_qkv,      B, s);
                    launch_gemm_tc_q8(lw.w_gate_z, d_xq, d_gate_buf, B, s);
                    launch_gemm_tc_q8(lw.w_alpha,  d_xq, d_alpha,    B, s);
                    launch_gemm_tc_q8(lw.w_beta,   d_xq, d_beta,     B, s);

                    {
                        void* ca[] = { &d_qkv, (void*)&st.conv_state, (void*)&lw.d_conv1d, &d_conv_out, &c_conv, &B };
                        cu.launch("qwen35_ssm_conv1d_silu_batched", (c_conv + 255) / 256, 1, 1, 256, 1, 1, 0, ca, s);
                    }
                    {
                        void* da[] = {
                            &d_conv_out, &d_gate_buf, &d_alpha, &d_beta,
                            (void*)&lw.d_ssm_a, (void*)&lw.d_dt_bias, (void*)&lw.d_ssm_norm,
                            (void*)&st.state_S, &d_x_fp16,
                            &n_qk_heads, &n_v_heads, &d_state, &c_conv, &B, &eps
                        };
                        cu.launch("qwen35_ssm_delta_batched", n_v_heads, 1, 1, d_state, 1, 1, 0, da, s);
                    }
                    {
                        int tot_s = B * ssm_inner;
                        void* qa[] = { &d_x_fp16, &d_xq, &tot_s };
                        cu.launch("fp16_to_q8_1_batched", ((tot_s >> 5) + 3) / 4, 1, 1, 128, 1, 1, 0, qa, s);
                    }
                    launch_gemm_tc_q8(lw.w_ssm_out, d_xq, d_sub, B, s);
                } else {
                    const KVCacheLayer& kv = kv_cache[lw.kv_idx];
                    launch_gemm_tc_q8(lw.wq, d_xq, d_qg_raw, B, s);
                    launch_gemm_tc_q8(lw.wk, d_xq, d_k,      B, s);
                    launch_gemm_tc_q8(lw.wv, d_xq, d_v,      B, s);

                    {
                        int nh = cfg.n_head, nkv = n_kv_attn, hd = cfg.head_dim, rd = cfg.rope_dim, rsz = kv.ring_size;
                        float fbase = cfg.rope_freq_base;
                        void* args[] = {
                            &d_qg_raw, &d_k, &d_v, (void*)&lw.d_q_norm, (void*)&lw.d_k_norm,
                            &d_q, &d_gate_buf,
                            (void*)&kv.k_q, (void*)&kv.k_d, (void*)&kv.v_q, (void*)&kv.v_d,
                            &nul, &p0, &B, &nh, &nkv, &hd, &rd, &rsz, &fbase, &eps, &kv_q4_i
                        };
                        cu.launch("qwen35_gated_q_rope_kv_write", nh + 2 * nkv, B, 1, hd, 1, 1, 0, args, s);
                    }
                    {
                        int nh = cfg.n_head, nkv = n_kv_attn, hd = cfg.head_dim, rsz = kv.ring_size;
                        void* args[] = {
                            &d_q, &d_gate_buf,
                            (void*)&kv.k_q, (void*)&kv.k_d, (void*)&kv.v_q, (void*)&kv.v_d,
                            &d_x_fp16, &p0, &B, &nh, &nkv, &hd, &rsz, &attn_scale, &kv_q4_i
                        };
                        cu.launch("qwen35_flash_prefill_attn_gated", nh, B, 1, hd, 1, 1, 0, args, s);
                    }
                    {
                        int tot_q = B * cfg.n_head * cfg.head_dim;
                        void* qa[] = { &d_x_fp16, &d_xq, &tot_q };
                        cu.launch("fp16_to_q8_1_batched", ((tot_q >> 5) + 3) / 4, 1, 1, 128, 1, 1, 0, qa, s);
                    }
                    launch_gemm_tc_q8(lw.wo, d_xq, d_sub, B, s);
                }

                // Residual add: h += sub
                {
                    int tot = B * ne;
                    void* ra[] = { &d_h, &d_sub, &tot };
                    cu.launch("add_residual_batched", (tot + 255) / 256, 1, 1, 256, 1, 1, 0, ra, s);
                }

                // SwiGLU FFN via Native Ampere SM86 INT8 Tensor Cores!
                {
                    void* args[] = { &d_h, (void*)&lw.post_attn_norm, &d_xq, &nul, &ne, &B, &eps };
                    cu.launch("rmsnorm_to_q8_1_batched", B, 1, 1, 256, 1, 1, 0, args, s);
                }
                launch_gemm_tc_q8(lw.w_ff_gate, d_xq, d_ff_mid, B, s);
                launch_gemm_tc_q8(lw.w_ff_up,   d_xq, d_ff_up,  B, s);
                {
                    int tot_f = B * lw.w_ff_gate.M;
                    void* ga[] = { &d_ff_mid, &d_ff_up, &d_xq, &tot_f };
                    cu.launch("swiglu_to_q8_1_batched", ((tot_f >> 5) + 3) / 4, 1, 1, 128, 1, 1, 0, ga, s);
                }
                launch_gemm_tc_q8(lw.w_ff_down, d_xq, d_sub, B, s);

                // Dual-GPU Batched Prefill: stream the small iGPU FFN slice through SM86 INT8 Tensor Cores!
                if (lw.ffn_igpu > 0) {
                    {
                        void* args[] = { &d_h, (void*)&lw.post_attn_norm, &d_xq, &nul, &ne, &B, &eps };
                        cu.launch("rmsnorm_to_q8_1_batched", B, 1, 1, 256, 1, 1, 0, args, s);
                    }
                    auto stream_tc = [&](const HostSoAWeight& hw, CUdeviceptr x_in, CUdeviceptr y_out) {
                        cu.h2d_async(d_ig_qs,  hw.qs.data(),  hw.qs.size(),  s);
                        if (!hw.qh.empty()) cu.h2d_async(d_ig_qh, hw.qh.data(), hw.qh.size(), s);
                        cu.h2d_async(d_ig_hdr, hw.hdr.data(), hw.hdr.size(), s);
                        SoAWeight sw{hw.type, hw.M, hw.K, d_ig_qs, hw.qh.empty() ? 0 : d_ig_qh, d_ig_hdr};
                        launch_gemm_tc_q8(sw, x_in, y_out, B, s);
                    };
                    stream_tc(lw.ig_soa_gate, d_xq, d_ff_mid);
                    stream_tc(lw.ig_soa_up,   d_xq, d_ff_up);
                    {
                        int tot_ig = B * lw.ffn_igpu;
                        void* ga[] = { &d_ff_mid, &d_ff_up, &d_xq, &tot_ig };
                        cu.launch("swiglu_to_q8_1_batched", ((tot_ig >> 5) + 3) / 4, 1, 1, 128, 1, 1, 0, ga, s);
                    }
                    stream_tc(lw.ig_soa_down, d_xq, d_ff_mid);
                    {
                        int tot_e = B * ne;
                        void* ra[] = { &d_sub, &d_ff_mid, &tot_e };
                        cu.launch("add_residual_batched", (tot_e + 255) / 256, 1, 1, 256, 1, 1, 0, ra, s);
                    }
                }
                {
                    int tot = B * ne;
                    void* ra[] = { &d_h, &d_sub, &tot };
                    cu.launch("add_residual_batched", (tot + 255) / 256, 1, 1, 256, 1, 1, 0, ra, s);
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
                    if (vocab_igpu > 0) {
                        cu.sync(s);
                        igpu.launch_lm_head_slice_q6k(igpu_lm_ql, igpu_lm_qh, igpu_lm_sc, igpu_lm_d,
                                                      cl_shared_x, cl_lm_val, cl_lm_idx,
                                                      vocab_igpu, ne, vocab_dgpu, cl_lm_logits);
                    }
                    void* args[] = {
                        &w_output_dgpu.d_ql, &w_output_dgpu.d_qh, &w_output_dgpu.d_sc, &w_output_dgpu.d_d,
                        &d_xq, &d_logits, &nul, &nul, &M, &K
                    };
                    cu.launch("gemv_q6_k_soa", lm_blocks, 1, 1, 128, 1, 1, 0, args, s);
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
                    igpu.launch_lm_head_slice_q6k(igpu_lm_ql, igpu_lm_qh, igpu_lm_sc, igpu_lm_d,
                                                  cl_shared_x, cl_lm_val, cl_lm_idx,
                                                  vocab_igpu, ne, vocab_dgpu);
                }
                void* args[] = {
                    &w_output_dgpu.d_ql, &w_output_dgpu.d_qh, &w_output_dgpu.d_sc, &w_output_dgpu.d_d,
                    &d_xq, &nul, &d_lm_bval, &d_lm_bidx, &M, &K
                };
                cu.launch("gemv_q6_k_soa", lm_blocks, 1, 1, 128, 1, 1, 0, args, s);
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
        st.vram_kv_bytes = vram_kv_bytes + vram_ssm_bytes;
        st.vram_scratch_bytes = vram_scratch_bytes;
        st.igpu_weights_bytes = igpu_weights_bytes;
        st.nvme_saved_bytes = nvme_saved_bytes;
        st.nvme_hits = embd_nvme_cache.hits();
        st.nvme_misses = embd_nvme_cache.misses();
        st.nvme_mem_bytes = embd_nvme_cache.mem_bytes();
        auto [fv, tv] = cu.vram_info();
        st.vram_free_bytes = fv;
        st.vram_total_bytes = tv;
        st.gpu_name = cu.device_name;
        st.igpu_name = igpu.device_name;
        st.nvme_label = "NVMe Token-Embd LRU Cache";
        return st;
    }
};

} // namespace yoke
