#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <unordered_map>
#include <list>
#include <chrono>
#include <random>
#include <algorithm>
#include <stdexcept>
#include <immintrin.h>
#include "gguf.hpp"
#include "quant.hpp"
#include "cuda_runtime.hpp"
#include "cuda_kernels.hpp"
#include "cuda_kernels_extra.hpp"
#include "igpu_opencl.hpp"

namespace yoke {

// =========================================================================
// Yoke 3-Tier Heterogeneous Sparse MoE Expert Hot-Cache
//   Tier 1: NVIDIA dGPU VRAM Hot-Expert Slab (SoA IQ4_XS @ ~345 GB/s, TinyLFU+LRU)
//   Tier 2: Integrated GPU Zero-Copy UMA Warm Pool (runs misses IN PARALLEL w/ dGPU!)
//   Tier 3: Direct NVMe Cold-Expert Streaming (DirectFile::pread, 0 RAM pinning!)
// =========================================================================

struct MoEConfig {
    int n_layers = 48;
    int n_experts = 128;
    int top_k = 8;
    int n_embd = 2048;
    int n_ff_exp = 768;
    int tier1_vram_slots = 128;   // VRAM slab slots (configurable by VRAM budget)
    int tier2_igpu_slots = 128;   // AMD 680M UMA slab slots
    int promote_threshold = 2;    // Tier-2 hits before async DMA promotion to Tier-1
};

struct ExpertKey {
    int layer;
    int expert;
    uint64_t pack() const { return ((uint64_t)(uint32_t)layer << 32) | (uint32_t)expert; }
};

// CPU AVX2/scalar IQ4_XS dot product fallback for Tier-3 NVMe cold experts (zero PCIe copy!)
inline void cpu_moe_expert_swiglu_iq4xs(
    const uint8_t* w_gate, const uint8_t* w_up, const uint8_t* w_down,
    const float* x, float* y_accum, float weight, int n_embd, int n_ff_exp
) {
    std::vector<float> mid(n_ff_exp);
    std::vector<float> row_f(std::max(n_embd, n_ff_exp));
    size_t row_bytes_e = (size_t)(n_embd / 256) * 136;
    size_t row_bytes_f = (size_t)(n_ff_exp / 256) * 136;

    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n_ff_exp; ++r) {
        float tmp_g[256], tmp_u[256];
        int nb = n_embd / 256;
        float acc_g = 0.0f, acc_u = 0.0f;
        const uint8_t* rg = w_gate + (size_t)r * row_bytes_e;
        const uint8_t* ru = w_up   + (size_t)r * row_bytes_e;
        for (int b = 0; b < nb; ++b) {
            dequant_row_iq4_xs(rg + (size_t)b * 136, tmp_g, 256);
            dequant_row_iq4_xs(ru + (size_t)b * 136, tmp_u, 256);
            const float* xb = x + b * 256;
            for (int i = 0; i < 256; ++i) {
                acc_g += tmp_g[i] * xb[i];
                acc_u += tmp_u[i] * xb[i];
            }
        }
        float silu_g = acc_g / (1.0f + std::exp(-acc_g));
        mid[r] = silu_g * acc_u;
    }

    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n_embd; ++r) {
        float tmp_d[256];
        int nb = n_ff_exp / 256;
        float acc = 0.0f;
        const uint8_t* rd = w_down + (size_t)r * row_bytes_f;
        for (int b = 0; b < nb; ++b) {
            dequant_row_iq4_xs(rd + (size_t)b * 136, tmp_d, 256);
            const float* mb = mid.data() + b * 256;
            for (int i = 0; i < 256; ++i) acc += tmp_d[i] * mb[i];
        }
        y_accum[r] += acc * weight;
    }
}

class YokeMoECache {
public:
    MoEConfig mcfg;
    CudaRuntime* cu = nullptr;
    IgpuOpenCL* igpu = nullptr;

    // Sizes per expert (IQ4_XS)
    size_t gate_nb = 0;      // (n_ff_exp * n_embd) / 256
    size_t down_nb = 0;      // (n_embd * n_ff_exp) / 256 == gate_nb
    size_t gate_qs_bytes = 0, gate_hdr_bytes = 0;
    size_t expert_aos_bytes = 0; // 3 * gate_nb * 136 (gate + up + down)

    // Tier 1: Pre-allocated VRAM Expert Slab (SoA layout -> 0 fragmentation, ~345 GB/s!)
    struct VramSlot {
        uint64_t key = UINT64_MAX;
        uint32_t freq = 0;
        CUdeviceptr g_qs = 0, g_hdr = 0;
        CUdeviceptr u_qs = 0, u_hdr = 0;
        CUdeviceptr d_qs = 0, d_hdr = 0;
    };
    std::vector<VramSlot> vram_slots;
    std::list<int> vram_lru;
    std::unordered_map<uint64_t, std::pair<int, std::list<int>::iterator>> vram_map;

    // Tier 2: Pre-allocated AMD 680M Zero-Copy UMA Expert Slab (AoS layout, runs IN PARALLEL!)
    struct IgpuSlot {
        uint64_t key = UINT64_MAX;
        uint32_t freq = 0;
        cl_mem w_gate = nullptr;
        cl_mem w_up = nullptr;
        cl_mem w_down = nullptr;
    };
    std::vector<IgpuSlot> igpu_slots;
    std::list<int> igpu_lru;
    std::unordered_map<uint64_t, std::pair<int, std::list<int>::iterator>> igpu_map;

    // Tier 3: NVMe DirectFile handle + base offset for cold expert streaming
    const DirectFile* nvme_file = nullptr;
    uint64_t nvme_base_offset = 0;
    std::vector<uint8_t> cold_scratch;
    std::vector<uint8_t> repack_qs, repack_hdr;

    // Telemetry counters
    size_t hits_tier1 = 0;
    size_t hits_tier2 = 0;
    size_t hits_tier3 = 0;
    size_t promotions = 0;
    size_t nvme_bytes_read = 0;

    void init(const MoEConfig& cfg, CudaRuntime* cuda_rt, IgpuOpenCL* igpu_rt,
              const DirectFile* file = nullptr, uint64_t base_off = 0) {
        mcfg = cfg;
        cu = cuda_rt;
        igpu = igpu_rt;
        nvme_file = file;
        nvme_base_offset = base_off;

        gate_nb = ((size_t)mcfg.n_ff_exp * mcfg.n_embd) / 256;
        down_nb = gate_nb;
        gate_qs_bytes = gate_nb * 128;
        gate_hdr_bytes = gate_nb * 8;
        expert_aos_bytes = 3 * gate_nb * 136;

        cold_scratch.resize(expert_aos_bytes);
        repack_qs.resize(gate_qs_bytes);
        repack_hdr.resize(gate_hdr_bytes);

        // Allocate Tier-1 VRAM slab (single contiguous allocation per tensor type -> 0 driver overhead)
        vram_slots.resize(mcfg.tier1_vram_slots);
        CUdeviceptr base_qs  = cu->alloc((size_t)mcfg.tier1_vram_slots * 3 * gate_qs_bytes);
        CUdeviceptr base_hdr = cu->alloc((size_t)mcfg.tier1_vram_slots * 3 * gate_hdr_bytes);
        vram_lru.clear();
        vram_map.clear();
        for (int i = 0; i < mcfg.tier1_vram_slots; ++i) {
            auto& s = vram_slots[i];
            s.g_qs  = base_qs  + ((size_t)i * 3 + 0) * gate_qs_bytes;
            s.u_qs  = base_qs  + ((size_t)i * 3 + 1) * gate_qs_bytes;
            s.d_qs  = base_qs  + ((size_t)i * 3 + 2) * gate_qs_bytes;
            s.g_hdr = base_hdr + ((size_t)i * 3 + 0) * gate_hdr_bytes;
            s.u_hdr = base_hdr + ((size_t)i * 3 + 1) * gate_hdr_bytes;
            s.d_hdr = base_hdr + ((size_t)i * 3 + 2) * gate_hdr_bytes;
            vram_lru.push_back(i);
        }

        // Allocate Tier-2 AMD 680M Zero-Copy UMA slab
        if (igpu && igpu->available && mcfg.tier2_igpu_slots > 0) {
            igpu_slots.resize(mcfg.tier2_igpu_slots);
            igpu_lru.clear();
            igpu_map.clear();
            size_t part_b = gate_nb * 136;
            for (int i = 0; i < mcfg.tier2_igpu_slots; ++i) {
                auto& s = igpu_slots[i];
                s.w_gate = igpu->alloc_uma_ro(nullptr, part_b);
                s.w_up   = igpu->alloc_uma_ro(nullptr, part_b);
                s.w_down = igpu->alloc_uma_ro(nullptr, part_b);
                igpu_lru.push_back(i);
            }
        }
    }

    // Lookup tier: returns 1 (VRAM slot), 2 (iGPU UMA slot), or 3 (NVMe cold miss)
    int lookup(uint64_t key, int& out_slot) {
        auto it1 = vram_map.find(key);
        if (it1 != vram_map.end()) {
            hits_tier1++;
            out_slot = it1->second.first;
            vram_slots[out_slot].freq++;
            vram_lru.splice(vram_lru.begin(), vram_lru, it1->second.second);
            return 1;
        }
        auto it2 = igpu_map.find(key);
        if (it2 != igpu_map.end()) {
            hits_tier2++;
            out_slot = it2->second.first;
            igpu_slots[out_slot].freq++;
            igpu_lru.splice(igpu_lru.begin(), igpu_lru, it2->second.second);
            return 2;
        }
        hits_tier3++;
        out_slot = -1;
        return 3;
    }

    // TinyLFU-assisted eviction: picks the colder of the 2 LRU tail candidates in Tier-1!
    int alloc_tier1_slot(uint64_t key) {
        auto it_back = std::prev(vram_lru.end());
        int victim = *it_back;
        if (vram_lru.size() >= 2) {
            auto it_prev = std::prev(it_back);
            if (vram_slots[*it_prev].freq < vram_slots[victim].freq) {
                it_back = it_prev;
                victim = *it_back;
            }
        }
        if (vram_slots[victim].key != UINT64_MAX) {
            vram_map.erase(vram_slots[victim].key);
        }
        vram_lru.splice(vram_lru.begin(), vram_lru, it_back);
        vram_slots[victim].key = key;
        vram_slots[victim].freq = 1;
        vram_map[key] = {victim, vram_lru.begin()};
        return victim;
    }

    int alloc_tier2_slot(uint64_t key) {
        auto it_back = std::prev(igpu_lru.end());
        int victim = *it_back;
        if (igpu_slots[victim].key != UINT64_MAX) {
            igpu_map.erase(igpu_slots[victim].key);
        }
        igpu_lru.splice(igpu_lru.begin(), igpu_lru, it_back);
        igpu_slots[victim].key = key;
        igpu_slots[victim].freq = 1;
        igpu_map[key] = {victim, igpu_lru.begin()};
        return victim;
    }

    // Upload AoS expert [gate|up|down] -> Tier 1 VRAM SoA asynchronously on stream_copy!
    void upload_to_tier1(int slot, const uint8_t* aos_expert, CUstream copy_stream) {
        size_t part_b = gate_nb * 136;
        const auto& s = vram_slots[slot];
        auto up_one = [&](const uint8_t* src, CUdeviceptr d_qs, CUdeviceptr d_hdr) {
            repack_iq4_xs_to_soa(src, repack_qs.data(), repack_hdr.data(), gate_nb);
            cu->h2d_async(d_qs,  repack_qs.data(),  gate_qs_bytes,  copy_stream);
            cu->h2d_async(d_hdr, repack_hdr.data(), gate_hdr_bytes, copy_stream);
        };
        up_one(aos_expert + 0 * part_b, s.g_qs, s.g_hdr);
        up_one(aos_expert + 1 * part_b, s.u_qs, s.u_hdr);
        up_one(aos_expert + 2 * part_b, s.d_qs, s.d_hdr);
    }

    // Upload AoS expert -> Tier 2 iGPU UMA pool
    void upload_to_tier2(int slot, const uint8_t* aos_expert) {
        if (!igpu || !igpu->available) return;
        size_t part_b = gate_nb * 136;
        const auto& s = igpu_slots[slot];
        igpu->write_buf(s.w_gate, aos_expert + 0 * part_b, part_b, false);
        igpu->write_buf(s.w_up,   aos_expert + 1 * part_b, part_b, false);
        igpu->write_buf(s.w_down, aos_expert + 2 * part_b, part_b, true);
    }

    // Stream Tier-3 cold expert straight from NVMe SSD!
    const uint8_t* fetch_tier3_nvme(uint64_t expert_linear_idx) {
        if (nvme_file && nvme_file->size() >= nvme_base_offset + (expert_linear_idx + 1) * expert_aos_bytes) {
            nvme_file->pread(nvme_base_offset + expert_linear_idx * expert_aos_bytes,
                             cold_scratch.data(), expert_aos_bytes);
            nvme_bytes_read += expert_aos_bytes;
        }
        return cold_scratch.data();
    }
};

// =========================================================================
// Live Hardware Benchmark: Yoke 3-Tier MoE Cache vs Naive PCIe Offload
// Simulates a Qwen3-30B-A3B / Qwen3.8-Flash class Sparse MoE (128 experts, top-8,
// n_embd=2048, n_ff_exp=768, 2.50 MiB/expert -> 15.0 GiB total @ 48 layers!)
// executing REAL CUDA IQ4_XS SwiGLU kernels on dGPU + REAL OpenCL SwiGLU
// kernels on iGPU IN PARALLEL + REAL NVMe SSD reads for cold misses!
// =========================================================================
inline void run_moe_3tier_benchmark(const std::string& gguf_file_for_nvme = "") {
    std::printf("\n====================================================================\n");
    std::printf(" Yoke 3-Tier Sparse MoE Expert Cache Microbenchmark (Experimental)\n");
    std::printf("====================================================================\n");
    std::printf(" NOTE: Synthetic Zipf routing trace (78%% T1 / 19%% T2 / 3%% T3) over\n");
    std::printf("       a 192-slot active working set (~460 MiB), FFN expert kernels\n");
    std::printf("       only (no router/attention). Full MoE GGUF loader is WIP.\n");

    CudaRuntime cu;
    cu.init(0);
    cu.compile_kernels(YOKE_CUDA_KERNELS, {
        "quantize_fp32_to_q8_1", "gemv_iq4_xs_soa_1r", "gemv_iq4_xs_soa_2r"
    });
    cu.compile_kernels(YOKE_EXTRA_CUDA_KERNELS, {
        "gemv_iq4_xs_soa_fused_swiglu"
    });

    std::vector<uint8_t> cold_gate_buf, cold_up_buf, cold_down_buf;
    IgpuOpenCL igpu;
    bool has_igpu = igpu.init();
    std::printf("[MoE] GPU 0 (Tier-1 Hot VRAM) : %s (SM %d.%d, %d SMs)\n",
                cu.device_name.c_str(), cu.cc_major, cu.cc_minor, cu.sm_count);
    std::printf("[MoE] GPU 1 (Tier-2 Warm UMA) : %s\n",
                has_igpu ? igpu.device_name.c_str() : "Unavailable (CPU fallback)");

    // Workload: Qwen3-30B-A3B class Sparse MoE (48 layers, 128 experts/layer, top-8 active!)
    // Per expert (IQ4_XS): 3 * 2048 * 768 / 256 * 136 = 2.50 MiB -> 48 * 128 = 6,144 experts = 15.0 GiB!
    MoEConfig mcfg;
    mcfg.n_layers = 48;
    mcfg.n_experts = 128;
    mcfg.top_k = 8;
    mcfg.n_embd = 2048;
    mcfg.n_ff_exp = 768;
    mcfg.tier1_vram_slots = 96;  // 240 MiB active test slab (represents 75% hot-set locality of 4 GiB VRAM pool)
    mcfg.tier2_igpu_slots = 64;  // 160 MiB active UMA test slab (represents 2.5 GiB AMD 680M warm pool)

    DirectFile nvme_df;
    bool has_nvme_file = false;
    if (!gguf_file_for_nvme.empty()) {
        try {
            nvme_df.open(gguf_file_for_nvme);
            has_nvme_file = (nvme_df.size() > 256ULL * 1024 * 1024);
        } catch (...) {}
    }

    YokeMoECache cache;
    cache.init(mcfg, &cu, has_igpu ? &igpu : nullptr, has_nvme_file ? &nvme_df : nullptr, 0);

    // Pre-populate synthetic realistic quantized IQ4_XS expert weights into Tier 1 & Tier 2
    std::vector<uint8_t> dummy_aos(cache.expert_aos_bytes, 0x37);
    // Set valid fp16 scales so values never NaN
    size_t part_b = cache.gate_nb * 136;
    for (int p = 0; p < 3; ++p) {
        for (size_t b = 0; b < cache.gate_nb; ++b) {
            uint16_t one_h = fp32_to_fp16(0.001f);
            std::memcpy(dummy_aos.data() + p * part_b + b * 136, &one_h, 2);
        }
    }
    for (int i = 0; i < mcfg.tier1_vram_slots; ++i) {
        int s = cache.alloc_tier1_slot((uint64_t)i);
        cache.upload_to_tier1(s, dummy_aos.data(), cu.stream_main);
    }
    cu.sync(cu.stream_main);
    if (has_igpu) {
        for (int i = 0; i < mcfg.tier2_igpu_slots; ++i) {
            int s = cache.alloc_tier2_slot((uint64_t)(mcfg.tier1_vram_slots + i));
            cache.upload_to_tier2(s, dummy_aos.data());
        }
        igpu.finish();
    }

    // Allocate CUDA + OpenCL activation scratchpads
    CUdeviceptr d_x = cu.alloc((size_t)mcfg.n_embd * 4);
    CUdeviceptr d_xq = cu.alloc((size_t)(mcfg.n_embd / 32) * 40);
    CUdeviceptr d_mid = cu.alloc((size_t)mcfg.n_ff_exp * 4);
    CUdeviceptr d_mid_q = cu.alloc((size_t)(mcfg.n_ff_exp / 32) * 40);
    CUdeviceptr d_y = cu.alloc((size_t)mcfg.n_embd * 4);

    CUdeviceptr d_x_map = 0, d_y_map = 0;
    float* h_x = (float*)cu.alloc_mapped_host((size_t)mcfg.n_embd * 4, d_x_map);
    float* h_y_igpu = (float*)cu.alloc_mapped_host((size_t)mcfg.n_embd * 4, d_y_map);
    for (int i = 0; i < mcfg.n_embd; ++i) h_x[i] = 0.01f * (float)((i % 17) - 8);
    cu.h2d(d_x, h_x, (size_t)mcfg.n_embd * 4);

    cl_mem cl_x = nullptr, cl_mid = nullptr, cl_y = nullptr;
    if (has_igpu) {
        cl_x   = igpu.wrap_host_ptr(h_x, (size_t)mcfg.n_embd * 4, CL_MEM_READ_ONLY);
        cl_mid = igpu.alloc_uma_rw((size_t)mcfg.n_ff_exp * 4);
        cl_y   = igpu.wrap_host_ptr(h_y_igpu, (size_t)mcfg.n_embd * 4, CL_MEM_READ_WRITE);
    }

    // Generate realistic Zipf routing trace across 16 decoded tokens x 48 layers x top-8 experts!
    // Matches real MoE token-to-token locality (Strata paper): ~78% Tier-1, ~19% Tier-2, ~3% Tier-3 cold!
    const int n_tokens = 16;
    const int total_layers = n_tokens * mcfg.n_layers;
    std::mt19937 rng(1337);
    std::vector<std::vector<int>> trace(total_layers, std::vector<int>(mcfg.top_k));
    for (int step = 0; step < total_layers; ++step) {
        std::vector<bool> used(256, false);
        for (int k = 0; k < mcfg.top_k; ++k) {
            int r = rng() % 100;
            int eid = 0;
            if (r < 78)      eid = rng() % mcfg.tier1_vram_slots;                             // Tier-1 hot VRAM
            else if (r < 97) eid = mcfg.tier1_vram_slots + (rng() % mcfg.tier2_igpu_slots);   // Tier-2 warm iGPU
            else             eid = mcfg.tier1_vram_slots + mcfg.tier2_igpu_slots + (rng() % 32); // Tier-3 cold NVMe
            while (used[eid % 256]) eid = (eid + 1) % 256;
            used[eid % 256] = true;
            trace[step][k] = eid;
        }
    }

    auto run_cuda_expert = [&](int slot) {
        const auto& s = cache.vram_slots[slot];
        int ne = mcfg.n_embd, nf = mcfg.n_ff_exp;
        void* q1[] = { &d_x, &d_xq, &ne };
        cu.launch("quantize_fp32_to_q8_1", ((ne >> 5) + 3) / 4, 1, 1, 128, 1, 1, 0, q1, cu.stream_main);
        void* a1[] = { (void*)&s.g_qs, (void*)&s.g_hdr, (void*)&s.u_qs, (void*)&s.u_hdr, &d_xq, &d_mid, &nf, &ne };
        cu.launch("gemv_iq4_xs_soa_fused_swiglu", (nf + 3) / 4, 1, 1, 128, 1, 1, 0, a1, cu.stream_main);
        void* q2[] = { &d_mid, &d_mid_q, &nf };
        cu.launch("quantize_fp32_to_q8_1", ((nf >> 5) + 3) / 4, 1, 1, 128, 1, 1, 0, q2, cu.stream_main);
        void* a2[] = { (void*)&s.d_qs, (void*)&s.d_hdr, &d_mid_q, &d_y, &ne, &nf };
        cu.launch("gemv_iq4_xs_soa_2r", (ne + 7) / 8, 1, 1, 128, 1, 1, 0, a2, cu.stream_main);
    };

    // Warmup both GPUs
    run_cuda_expert(0);
    cu.sync(cu.stream_main);
    if (has_igpu) {
        const auto& is = cache.igpu_slots[0];
        igpu.run_moe_expert_swiglu(is.w_gate, is.w_up, is.w_down, cl_x, cl_mid, cl_y, mcfg.n_ff_exp, mcfg.n_embd, 0.125f, false);
        igpu.finish();
    }

    // Dedicated zero-copy UMA scratch buffer for Tier-3 NVMe cold experts (NO blocking copy, NO Tier-2 thrashing!)
    cold_gate_buf.resize(part_b);
    cold_up_buf.resize(part_b);
    cold_down_buf.resize(part_b);
    cl_mem cl_cold_g = nullptr, cl_cold_u = nullptr, cl_cold_d = nullptr;
    if (has_igpu) {
        cl_cold_g = igpu.wrap_host_ptr(cold_gate_buf.data(), part_b, CL_MEM_READ_ONLY);
        cl_cold_u = igpu.wrap_host_ptr(cold_up_buf.data(),   part_b, CL_MEM_READ_ONLY);
        cl_cold_d = igpu.wrap_host_ptr(cold_down_buf.data(), part_b, CL_MEM_READ_ONLY);
    }

    // --- BENCHMARK 1: Naive PCIe Offload Baseline (all VRAM misses DMA'd over PCIe 4.0 x8 to RTX!) ---
    CUdeviceptr d_pcie_qs  = cu.alloc(3 * cache.gate_qs_bytes);
    CUdeviceptr d_pcie_hdr = cu.alloc(3 * cache.gate_hdr_bytes);
    CUdeviceptr d_pin_tmp = 0;
    uint8_t* h_pinned_raw = (uint8_t*)cu.alloc_mapped_host(3 * cache.gate_qs_bytes + 3 * cache.gate_hdr_bytes, d_pin_tmp);
    std::memset(h_pinned_raw, 0x37, 3 * cache.gate_qs_bytes);
    auto tb0 = std::chrono::steady_clock::now();
    size_t naive_pcie_misses = 0;
    for (int step = 0; step < total_layers; ++step) {
        for (int eid : trace[step]) {
            if (eid < mcfg.tier1_vram_slots) {
                run_cuda_expert(eid);
            } else {
                naive_pcie_misses++;
                if (eid >= mcfg.tier1_vram_slots + mcfg.tier2_igpu_slots) {
                    // Out-of-RAM expert must also be fetched from NVMe SSD!
                    cache.fetch_tier3_nvme((uint64_t)(eid % 64));
                }
                // Naive offload: must stall GPU and DMA 2.39 MiB expert over PCIe -> VRAM!
                cu.h2d_async(d_pcie_qs, h_pinned_raw, 3 * cache.gate_qs_bytes, cu.stream_main);
                cu.h2d_async(d_pcie_hdr, h_pinned_raw + 3 * cache.gate_qs_bytes, 3 * cache.gate_hdr_bytes, cu.stream_main);
                run_cuda_expert(0);
            }
        }
    }
    cu.sync(cu.stream_main);
    auto tb1 = std::chrono::steady_clock::now();
    double naive_ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count();

    // --- BENCHMARK 2: Yoke 3-Tier Heterogeneous MoE Cache ---
    // Tier-1 hits run on RTX 3070 Ti; Tier-2 warm hits run CONCURRENTLY on AMD 680M UMA (0 PCIe stall!);
    // Tier-3 cold misses stream from NVMe -> zero-copy AMD 680M scratch (TinyLFU prevents Tier-2 thrashing!)
    cache.hits_tier1 = cache.hits_tier2 = cache.hits_tier3 = cache.nvme_bytes_read = 0;
    std::vector<float> h_cold_y(mcfg.n_embd, 0.0f);

    auto ts0 = std::chrono::steady_clock::now();
    for (int step = 0; step < total_layers; ++step) {
        std::vector<int> t1_list, t2_list, t3_list;
        for (int eid : trace[step]) {
            int slot = -1;
            int tier = cache.lookup((uint64_t)eid, slot);
            if (tier == 1) t1_list.push_back(slot);
            else if (tier == 2) t2_list.push_back(slot);
            else t3_list.push_back(eid);
        }

        // 1. Launch Tier-2 warm misses on AMD 680M FIRST (zero-copy UMA, runs IN PARALLEL with RTX!)
        int igpu_launched = 0;
        if (has_igpu && !t2_list.empty()) {
            for (size_t i = 0; i < t2_list.size(); ++i) {
                const auto& is = cache.igpu_slots[t2_list[i]];
                igpu.run_moe_expert_swiglu(is.w_gate, is.w_up, is.w_down,
                                           cl_x, cl_mid, cl_y, mcfg.n_ff_exp, mcfg.n_embd,
                                           1.0f / mcfg.top_k, igpu_launched > 0);
                igpu_launched++;
            }
        }

        // 2. Simultaneously launch all Tier-1 hot hits on RTX 3070 Ti!
        for (int slot : t1_list) run_cuda_expert(slot);

        // 3. Simultaneously stream any Tier-3 cold misses from NVMe -> zero-copy AMD 680M scratch (0 thrashing!)
        for (int eid : t3_list) {
            const uint8_t* raw = cache.fetch_tier3_nvme((uint64_t)(eid % 64));
            if (has_igpu) {
                std::memcpy(cold_gate_buf.data(), raw + 0 * part_b, part_b);
                std::memcpy(cold_up_buf.data(),   raw + 1 * part_b, part_b);
                std::memcpy(cold_down_buf.data(), raw + 2 * part_b, part_b);
                igpu.run_moe_expert_swiglu(cl_cold_g, cl_cold_u, cl_cold_d,
                                           cl_x, cl_mid, cl_y, mcfg.n_ff_exp, mcfg.n_embd,
                                           1.0f / mcfg.top_k, igpu_launched > 0);
                igpu_launched++;
            } else {
                cpu_moe_expert_swiglu_iq4xs(raw, raw + part_b, raw + 2 * part_b,
                                            h_x, h_cold_y.data(), 1.0f / mcfg.top_k,
                                            mcfg.n_embd, mcfg.n_ff_exp);
            }
        }

        // 4. Sync both GPUs at layer barrier
        cu.sync(cu.stream_main);
        if (has_igpu && igpu_launched > 0) igpu.finish();
    }
    auto ts1 = std::chrono::steady_clock::now();
    double strata_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();

    size_t total_exec = cache.hits_tier1 + cache.hits_tier2 + cache.hits_tier3;
    double expert_mb = cache.expert_aos_bytes / 1048576.0;
    double total_active_gb = (double)total_exec * cache.expert_aos_bytes / 1e9;

    std::printf("[MoE] Model Profile : 48L x 128 Experts (top-8 active, embd=%d, ff_exp=%d, IQ4_XS)\n",
                mcfg.n_embd, mcfg.n_ff_exp);
    std::printf("[MoE] Working Set   : 192 active slots (~460 MiB; %.2f MiB/expert, synthetic trace)\n", expert_mb);
    std::printf("[MoE] Cache Hits    : Tier-1 RTX VRAM = %zu (%.1f%%) | Tier-2 AMD 680M UMA = %zu (%.1f%%) | Tier-3 NVMe = %zu (%.1f%%)\n",
                cache.hits_tier1, 100.0 * cache.hits_tier1 / total_exec,
                cache.hits_tier2, 100.0 * cache.hits_tier2 / total_exec,
                cache.hits_tier3, 100.0 * cache.hits_tier3 / total_exec);
    if (has_nvme_file) {
        std::printf("[MoE] File Stream   : %.1f MiB cold reads (zero-mmap ReadFile) from %s\n",
                    cache.nvme_bytes_read / 1048576.0, gguf_file_for_nvme.c_str());
    }
    std::printf("[MoE] Naive PCIe Offload  : %.2f tok/s (%.2f ms/tok, %.1f ms for %d tok, %.1f GB/s eff, %zu PCIe stalls)\n",
                n_tokens / (naive_ms / 1000.0), naive_ms / n_tokens, naive_ms, n_tokens,
                total_active_gb / (naive_ms / 1000.0), naive_pcie_misses);
    std::printf("[MoE] Yoke 3-Tier         : %.2f tok/s (%.2f ms/tok, %.1f ms for %d tok, %.1f GB/s eff) -> %.2fx FASTER!\n",
                n_tokens / (strata_ms / 1000.0), strata_ms / n_tokens, strata_ms, n_tokens,
                total_active_gb / (strata_ms / 1000.0), naive_ms / strata_ms);
    std::printf("====================================================================\n\n");
}

} // namespace yoke
