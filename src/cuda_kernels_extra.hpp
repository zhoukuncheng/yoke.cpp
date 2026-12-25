#pragma once

namespace yoke {

// Extra CUDA kernels:
//  - Part A: Dequant-to-FP16 & Native Ampere SM86 INT8/FP16 Tensor Core GEMM (mma.sync) kernels!
//  - Part B: Q6_K SoA GEMV, Q5_K 2-row GEMV, SwiGLU Fused GEMV, and Qwen3.6 Gated DeltaNet + Gated-Q Attention!
static const char* YOKE_EXTRA_CUDA_KERNELS = R"CUDA(
#include <cuda_fp16.h>

typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef signed char int8_t;

#define LUT_LO_A 0xbfad9881u
#define LUT_LO_B 0xf6eaddcfu
#define LUT_HI_A 0x26190d01u
#define LUT_HI_B 0x71594535u

__constant__ int8_t c_iq4nl_ex[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__device__ __forceinline__ int dequant4_iq4nl_ex(uint32_t q_aligned) {
    uint32_t t = q_aligned & 0x07070707u;
    uint32_t u = (t | (t >> 4)) & 0x00ff00ffu;
    uint32_t sel = u | (u >> 8);
    uint32_t v_lo = __byte_perm(LUT_LO_A, LUT_LO_B, sel);
    uint32_t v_hi = __byte_perm(LUT_HI_A, LUT_HI_B, sel);
    uint32_t m = ((q_aligned & 0x08080808u) >> 3) * 255u;
    return (int)((v_hi & m) | (v_lo & ~m));
}

struct __align__(8) hdr_iq4_xs_ex {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[4];
};

struct __align__(16) hdr_q4_k_ex {
    half d;
    half dmin;
    uint8_t scales[12];
};

struct __align__(4) block_q8_1_ex {
    float d;
    float s;
    int8_t qs[32];
};

__device__ __forceinline__ hdr_q4_k_ex load_hdr_q4_k_ex(const hdr_q4_k_ex* p) {
    uint4 v = __ldg(reinterpret_cast<const uint4*>(p));
    hdr_q4_k_ex h;
    *reinterpret_cast<uint4*>(&h) = v;
    return h;
}

__device__ __forceinline__ void unpack_k4_sm_ex(const uint8_t* sc, int j, uint32_t& d_out, uint32_t& m_out) {
    if (j < 4) {
        d_out = sc[j] & 63u;
        m_out = sc[j + 4] & 63u;
    } else {
        d_out = (sc[j + 4] & 0xFu) | ((sc[j - 4] >> 6) << 4);
        m_out = (sc[j + 4] >> 4)   | ((sc[j]     >> 6) << 4);
    }
}

__device__ __forceinline__ float gelu_tanh_ex(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * x * (1.0f + 0.044715f * x * x)));
}

__device__ __forceinline__ float silu_ex(float x) {
    return x / (1.0f + __expf(-x));
}

// =========================================================================
// PART A: Ultra-Fast SoA Dequant-to-FP16 Kernels for cuBLAS Tensor Core Prefill!
// =========================================================================

// ULTRA-FAST 2D-Grid Warp-Vectorized SoA IQ4_XS -> [M_tile, K] FP16!
// Grid: ((nb_row + 3) / 4, M_tile), Block: 128 (4 warps, 1 warp = 256 elems!)
// ZERO integer division, ZERO LUT bank conflicts (prmt+lop3), 1 hdr load/256 elems, uint2 coalesced stores!
extern "C" __global__ void dequant_iq4_xs_soa_to_fp16(
    const uint4* __restrict__ W_qs,
    const hdr_iq4_xs_ex* __restrict__ W_hdr,
    half* __restrict__ out_f16,
    int row_off, int M_tile, int K
) {
    int r_loc = blockIdx.y;
    int warp  = threadIdx.x >> 5;
    int lane  = threadIdx.x & 31;
    int nb_row = K >> 8;
    int b = blockIdx.x * 4 + warp;
    if (r_loc >= M_tile || b >= nb_row) return;

    size_t r_glob = (size_t)row_off + r_loc;
    size_t bi = r_glob * (size_t)nb_row + (size_t)b;

    const uint32_t* qs_u32 = reinterpret_cast<const uint32_t*>(W_qs) + bi * 32;
    uint32_t q4 = __ldg(qs_u32 + lane);

    uint32_t hx = 0, hy = 0;
    if (lane == 0) {
        uint2 h = __ldg(reinterpret_cast<const uint2*>(W_hdr + bi));
        hx = h.x; hy = h.y;
    }
    hx = __shfl_sync(0xffffffff, hx, 0);
    hy = __shfl_sync(0xffffffff, hy, 0);

    int ib = lane >> 2;
    int q_off = lane & 3;
    float d = __half2float(__ushort_as_half((uint16_t)(hx & 0xffffu)));
    int ls = (((hy >> ((ib >> 1) * 8)) >> (4 * (ib & 1))) & 0xf) | ((((hx >> 16) >> (2 * ib)) & 3) << 4);
    float dl = d * (float)(ls - 32);

    int v_lo = dequant4_iq4nl_ex(q4);
    int v_hi = dequant4_iq4nl_ex(q4 >> 4);

    half2 lo0 = __floats2half2_rn(dl * (float)(int8_t)(v_lo      ), dl * (float)(int8_t)(v_lo >>  8));
    half2 lo1 = __floats2half2_rn(dl * (float)(int8_t)(v_lo >> 16), dl * (float)(int8_t)(v_lo >> 24));
    half2 hi0 = __floats2half2_rn(dl * (float)(int8_t)(v_hi      ), dl * (float)(int8_t)(v_hi >>  8));
    half2 hi1 = __floats2half2_rn(dl * (float)(int8_t)(v_hi >> 16), dl * (float)(int8_t)(v_hi >> 24));

    uint2* out_u2 = reinterpret_cast<uint2*>(out_f16 + ((size_t)r_loc * (size_t)K + (size_t)b * 256 + ib * 32));
    uint2 u_lo, u_hi;
    u_lo.x = *reinterpret_cast<uint32_t*>(&lo0);
    u_lo.y = *reinterpret_cast<uint32_t*>(&lo1);
    u_hi.x = *reinterpret_cast<uint32_t*>(&hi0);
    u_hi.y = *reinterpret_cast<uint32_t*>(&hi1);
    out_u2[q_off]     = u_lo;
    out_u2[4 + q_off] = u_hi;
}

// ULTRA-FAST 2D-Grid Warp-Vectorized SoA Q4_K -> [M_tile, K] FP16!
extern "C" __global__ void dequant_q4_k_soa_to_fp16(
    const uint4* __restrict__ W_qs,
    const hdr_q4_k_ex* __restrict__ W_hdr,
    half* __restrict__ out_f16,
    int row_off, int M_tile, int K
) {
    int r_loc = blockIdx.y;
    int warp  = threadIdx.x >> 5;
    int lane  = threadIdx.x & 31;
    int nb_row = K >> 8;
    int b = blockIdx.x * 4 + warp;
    if (r_loc >= M_tile || b >= nb_row) return;

    size_t r_glob = (size_t)row_off + r_loc;
    size_t bi = r_glob * (size_t)nb_row + (size_t)b;

    const uint32_t* qs_u32 = reinterpret_cast<const uint32_t*>(W_qs) + bi * 32;
    uint32_t q4 = __ldg(qs_u32 + lane);

    uint4 hv = make_uint4(0, 0, 0, 0);
    if (lane == 0) hv = __ldg(reinterpret_cast<const uint4*>(W_hdr + bi));
    hv.x = __shfl_sync(0xffffffff, hv.x, 0);
    hv.y = __shfl_sync(0xffffffff, hv.y, 0);
    hv.z = __shfl_sync(0xffffffff, hv.z, 0);
    hv.w = __shfl_sync(0xffffffff, hv.w, 0);
    hdr_q4_k_ex hdr;
    *reinterpret_cast<uint4*>(&hdr) = hv;

    int c = lane >> 3;
    int l_u32 = lane & 7;
    float d = __half2float(hdr.d), dmin = __half2float(hdr.dmin);
    uint32_t s0, m0, s1, m1;
    unpack_k4_sm_ex(hdr.scales, 2 * c,     s0, m0);
    unpack_k4_sm_ex(hdr.scales, 2 * c + 1, s1, m1);
    float d0 = d * (float)s0, mn0 = dmin * (float)m0;
    float d1 = d * (float)s1, mn1 = dmin * (float)m1;

    half2 lo0 = __floats2half2_rn(fmaf(d0, (float)((q4      ) & 0xfu), -mn0), fmaf(d0, (float)((q4 >>  8) & 0xfu), -mn0));
    half2 lo1 = __floats2half2_rn(fmaf(d0, (float)((q4 >> 16) & 0xfu), -mn0), fmaf(d0, (float)((q4 >> 24) & 0xfu), -mn0));
    half2 hi0 = __floats2half2_rn(fmaf(d1, (float)((q4 >>  4) & 0xfu), -mn1), fmaf(d1, (float)((q4 >> 12) & 0xfu), -mn1));
    half2 hi1 = __floats2half2_rn(fmaf(d1, (float)((q4 >> 20) & 0xfu), -mn1), fmaf(d1, (float)((q4 >> 28) & 0xfu), -mn1));

    uint2* out_u2 = reinterpret_cast<uint2*>(out_f16 + ((size_t)r_loc * (size_t)K + (size_t)b * 256 + c * 64));
    uint2 u_lo, u_hi;
    u_lo.x = *reinterpret_cast<uint32_t*>(&lo0);
    u_lo.y = *reinterpret_cast<uint32_t*>(&lo1);
    u_hi.x = *reinterpret_cast<uint32_t*>(&hi0);
    u_hi.y = *reinterpret_cast<uint32_t*>(&hi1);
    out_u2[l_u32]     = u_lo;
    out_u2[8 + l_u32] = u_hi;
}

// ULTRA-FAST 2D-Grid Warp-Vectorized SoA Q5_K -> [M_tile, K] FP16!
extern "C" __global__ void dequant_q5_k_soa_to_fp16(
    const uint4* __restrict__ W_qs,
    const uint4* __restrict__ W_qh,
    const hdr_q4_k_ex* __restrict__ W_hdr,
    half* __restrict__ out_f16,
    int row_off, int M_tile, int K
) {
    int r_loc = blockIdx.y;
    int warp  = threadIdx.x >> 5;
    int lane  = threadIdx.x & 31;
    int nb_row = K >> 8;
    int b = blockIdx.x * 4 + warp;
    if (r_loc >= M_tile || b >= nb_row) return;

    size_t r_glob = (size_t)row_off + r_loc;
    size_t bi = r_glob * (size_t)nb_row + (size_t)b;

    int c = lane >> 3;
    int l_u32 = lane & 7;
    const uint32_t* qs_u32 = reinterpret_cast<const uint32_t*>(W_qs) + bi * 32;
    const uint32_t* qh_u32 = reinterpret_cast<const uint32_t*>(W_qh) + bi * 8;
    uint32_t q4  = __ldg(qs_u32 + lane);
    uint32_t qh4 = __ldg(qh_u32 + l_u32);

    uint4 hv = make_uint4(0, 0, 0, 0);
    if (lane == 0) hv = __ldg(reinterpret_cast<const uint4*>(W_hdr + bi));
    hv.x = __shfl_sync(0xffffffff, hv.x, 0);
    hv.y = __shfl_sync(0xffffffff, hv.y, 0);
    hv.z = __shfl_sync(0xffffffff, hv.z, 0);
    hv.w = __shfl_sync(0xffffffff, hv.w, 0);
    hdr_q4_k_ex hdr;
    *reinterpret_cast<uint4*>(&hdr) = hv;

    float d = __half2float(hdr.d), dmin = __half2float(hdr.dmin);
    uint32_t s0, m0, s1, m1;
    unpack_k4_sm_ex(hdr.scales, 2 * c,     s0, m0);
    unpack_k4_sm_ex(hdr.scales, 2 * c + 1, s1, m1);
    float d0 = d * (float)s0, mn0 = dmin * (float)m0;
    float d1 = d * (float)s1, mn1 = dmin * (float)m1;
    int sh0 = 2 * c, sh1 = 2 * c + 1;

    uint32_t v0 = ((q4      ) & 0xfu) | ((((qh4      ) >> sh0) & 1u) << 4);
    uint32_t v1 = ((q4 >>  8) & 0xfu) | ((((qh4 >>  8) >> sh0) & 1u) << 4);
    uint32_t v2 = ((q4 >> 16) & 0xfu) | ((((qh4 >> 16) >> sh0) & 1u) << 4);
    uint32_t v3 = ((q4 >> 24) & 0xfu) | ((((qh4 >> 24) >> sh0) & 1u) << 4);
    uint32_t w0 = ((q4 >>  4) & 0xfu) | ((((qh4      ) >> sh1) & 1u) << 4);
    uint32_t w1 = ((q4 >> 12) & 0xfu) | ((((qh4 >>  8) >> sh1) & 1u) << 4);
    uint32_t w2 = ((q4 >> 20) & 0xfu) | ((((qh4 >> 16) >> sh1) & 1u) << 4);
    uint32_t w3 = ((q4 >> 28) & 0xfu) | ((((qh4 >> 24) >> sh1) & 1u) << 4);

    half2 lo0 = __floats2half2_rn(fmaf(d0, (float)v0, -mn0), fmaf(d0, (float)v1, -mn0));
    half2 lo1 = __floats2half2_rn(fmaf(d0, (float)v2, -mn0), fmaf(d0, (float)v3, -mn0));
    half2 hi0 = __floats2half2_rn(fmaf(d1, (float)w0, -mn1), fmaf(d1, (float)w1, -mn1));
    half2 hi1 = __floats2half2_rn(fmaf(d1, (float)w2, -mn1), fmaf(d1, (float)w3, -mn1));

    uint2* out_u2 = reinterpret_cast<uint2*>(out_f16 + ((size_t)r_loc * (size_t)K + (size_t)b * 256 + c * 64));
    uint2 u_lo, u_hi;
    u_lo.x = *reinterpret_cast<uint32_t*>(&lo0);
    u_lo.y = *reinterpret_cast<uint32_t*>(&lo1);
    u_hi.x = *reinterpret_cast<uint32_t*>(&hi0);
    u_hi.y = *reinterpret_cast<uint32_t*>(&hi1);
    out_u2[l_u32]     = u_lo;
    out_u2[8 + l_u32] = u_hi;
}

extern "C" __global__ void dequant_bf16_to_fp16(
    const uint16_t* __restrict__ src,
    half* __restrict__ dst,
    int row_off, int M_tile, int K
) {
    size_t total = (size_t)M_tile * K;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint16_t b = __ldg(src + (size_t)row_off * K + idx);
    float f = __uint_as_float((uint32_t)b << 16);
    dst[idx] = __float2half(f);
}

extern "C" __global__ void rmsnorm_to_fp16_batched(
    const float* __restrict__ x,
    const float* __restrict__ w,
    half* __restrict__ out_f16,
    int n, int B, float eps
) {
    int t = blockIdx.x;
    if (t >= B) return;
    const float* xt = x + (size_t)t * n;
    half* ot = out_f16 + (size_t)t * n;
    __shared__ float s_sum[8];
    __shared__ float s_inv;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float ss = 0.0f;
    for (int i = tid; i < n; i += 256) { float v = xt[i]; ss = fmaf(v, v, ss); }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_sum[i];
        s_inv = rsqrtf(tot / (float)n + eps);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < n; i += 256) ot[i] = __float2half(xt[i] * inv * w[i]);
}

extern "C" __global__ void fp32_to_fp16_batched(const float* __restrict__ x, half* __restrict__ out, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out[i] = __float2half(x[i]);
}

extern "C" __global__ void geglu_to_fp16_batched(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    half* __restrict__ out_f16,
    int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out_f16[i] = __float2half(gelu_tanh_ex(gate[i]) * up[i]);
}

extern "C" __global__ void geglu_fp16_inplace(
    half* __restrict__ gate_io,
    const half* __restrict__ up,
    int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        float g = __half2float(gate_io[i]);
        float u = __half2float(up[i]);
        gate_io[i] = __float2half(gelu_tanh_ex(g) * u);
    }
}

extern "C" __global__ void swiglu_to_fp16_batched(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    half* __restrict__ out_f16,
    int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out_f16[i] = __float2half(silu_ex(gate[i]) * up[i]);
}

extern "C" __global__ void swiglu_fp16_inplace(
    half* __restrict__ gate_io,
    const half* __restrict__ up,
    int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        float g = __half2float(gate_io[i]);
        float u = __half2float(up[i]);
        gate_io[i] = __float2half(silu_ex(g) * u);
    }
}

// =========================================================================
// PART A2: NATIVE AMPERE SM86 INT8/FP16 TENSOR CORE GEMM (mma.sync PTX!)
// ZERO cuBLAS DLL, ZERO 300 MiB VRAM bloat, ZERO 520 MiB RAM bloat, ZERO cold JIT!
// =========================================================================

__device__ __forceinline__ void mma_m16n8k32_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    int z = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(z), "r"(z), "r"(z), "r"(z)
    );
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1)
    );
}

// Native SM86 INT8 Tensor Core IQ4_XS x Q8_1 GEMM: Y[B, M] = X_q8[B, K] @ W_iq4[M, K]^T
// Grid: ((B + 63) / 64, (M + 63) / 64), Block: 128 (4 warps -> 64 rows x 64 tokens/CTA, high SM occupancy!)
// Zero-bank-conflict s_wq[64][33] (100% coalesced 128B warp loads) + 2-subblock batched s_xq (2x fewer barriers!)
extern "C" __global__ void gemm_iq4_xs_tc_int8(
    const uint4* __restrict__ W_qs,
    const hdr_iq4_xs_ex* __restrict__ W_hdr,
    const block_q8_1_ex* __restrict__ xq,
    float* __restrict__ Y,
    int M, int B, int K
) {
    int bt = blockIdx.x * 64;
    int r_blk = blockIdx.y * 64;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2; // 0..7
    int t = lane & 3;  // 0..3

    int r0 = r_blk + warp * 16 + g;
    int r1 = r0 + 8;
    int n_sb = K >> 5;
    int nb = K >> 8;

    __shared__ uint32_t s_wq[64][33];    // 8.4 KB: padded stride=33 -> ZERO bank conflicts!
    __shared__ uint32_t s_xq[2][64][9];  // 4.6 KB: 2 sub-blocks loaded per barrier -> 2x fewer __syncthreads()!
    __shared__ float    s_xd[2][64];

    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    int load_tok = tid >> 1;   // 0..63
    int load_half = tid & 1;   // 0..1
    int glob_tok = bt + load_tok;
    const uint32_t* W_qs_u32 = reinterpret_cast<const uint32_t*>(W_qs);

    for (int b = 0; b < nb; ++b) {
        // 1. 100% COALESCED 128B warp loads into conflict-free s_wq[64][33]
        #pragma unroll
        for (int r = warp; r < 64; r += 4) {
            int rg = r_blk + r;
            s_wq[r][lane] = (rg < M) ? __ldg(W_qs_u32 + ((size_t)rg * nb + b) * 32 + lane) : 0u;
        }
        uint2 h0 = make_uint2(0, 0), h1 = make_uint2(0, 0);
        float d_row0 = 0.0f, d_row1 = 0.0f;
        if (r0 < M) {
            h0 = __ldg(reinterpret_cast<const uint2*>(W_hdr + (size_t)r0 * nb + b));
            d_row0 = __half2float(__ushort_as_half((uint16_t)(h0.x & 0xffffu)));
        }
        if (r1 < M) {
            h1 = __ldg(reinterpret_cast<const uint2*>(W_hdr + (size_t)r1 * nb + b));
            d_row1 = __half2float(__ushort_as_half((uint16_t)(h1.x & 0xffffu)));
        }

        // 2. Process 8 sub-blocks in 4 pairs (2 sub-blocks per barrier!)
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int sb = b * 8 + pair * 2 + p;
                if (glob_tok < B) {
                    const block_q8_1_ex* xb = xq + (size_t)glob_tok * n_sb + sb;
                    const uint2* qp = reinterpret_cast<const uint2*>(xb->qs + load_half * 16);
                    uint2 qv0 = qp[0], qv1 = qp[1];
                    s_xq[p][load_tok][load_half * 4 + 0] = qv0.x;
                    s_xq[p][load_tok][load_half * 4 + 1] = qv0.y;
                    s_xq[p][load_tok][load_half * 4 + 2] = qv1.x;
                    s_xq[p][load_tok][load_half * 4 + 3] = qv1.y;
                    if (load_half == 0) s_xd[p][load_tok] = xb->d;
                } else {
                    s_xq[p][load_tok][load_half * 4 + 0] = 0u;
                    s_xq[p][load_tok][load_half * 4 + 1] = 0u;
                    s_xq[p][load_tok][load_half * 4 + 2] = 0u;
                    s_xq[p][load_tok][load_half * 4 + 3] = 0u;
                    if (load_half == 0) s_xd[p][load_tok] = 0.0f;
                }
            }
            __syncthreads();

            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int ib = pair * 2 + p;
                int ls0 = (((h0.y >> ((ib >> 1) * 8)) >> (4 * (ib & 1))) & 0xf) | ((((h0.x >> 16) >> (2 * ib)) & 3) << 4);
                int ls1 = (((h1.y >> ((ib >> 1) * 8)) >> (4 * (ib & 1))) & 0xf) | ((((h1.x >> 16) >> (2 * ib)) & 3) << 4);
                float dl0 = d_row0 * (float)(ls0 - 32);
                float dl1 = d_row1 * (float)(ls1 - 32);

                uint32_t q0 = s_wq[warp * 16 + g][ib * 4 + t];
                uint32_t q1 = s_wq[warp * 16 + g + 8][ib * 4 + t];
                uint32_t a0 = (uint32_t)dequant4_iq4nl_ex(q0);
                uint32_t a1 = (uint32_t)dequant4_iq4nl_ex(q1);
                uint32_t a2 = (uint32_t)dequant4_iq4nl_ex(q0 >> 4);
                uint32_t a3 = (uint32_t)dequant4_iq4nl_ex(q1 >> 4);

                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    int tk = nt * 8 + g;
                    uint32_t b0 = s_xq[p][tk][t];
                    uint32_t b1 = s_xq[p][tk][t + 4];
                    int c0, c1, c2, c3;
                    mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
                    float xd0 = s_xd[p][nt * 8 + t * 2];
                    float xd1 = s_xd[p][nt * 8 + t * 2 + 1];
                    acc[nt][0] = fmaf(dl0 * xd0, (float)c0, acc[nt][0]);
                    acc[nt][1] = fmaf(dl0 * xd1, (float)c1, acc[nt][1]);
                    acc[nt][2] = fmaf(dl1 * xd0, (float)c2, acc[nt][2]);
                    acc[nt][3] = fmaf(dl1 * xd1, (float)c3, acc[nt][3]);
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int col0 = bt + nt * 8 + t * 2;
        int col1 = col0 + 1;
        if (r0 < M) {
            if (col0 < B) Y[(size_t)col0 * M + r0] = acc[nt][0];
            if (col1 < B) Y[(size_t)col1 * M + r0] = acc[nt][1];
        }
        if (r1 < M) {
            if (col0 < B) Y[(size_t)col0 * M + r1] = acc[nt][2];
            if (col1 < B) Y[(size_t)col1 * M + r1] = acc[nt][3];
        }
    }
}

// Native SM86 INT8 Tensor Core Q5_K x Q8_1 GEMM: Y[B, M] = X_q8[B, K] @ W_q5k[M, K]^T
// Grid: ((B + 63) / 64, (M + 63) / 64), Block: 128 (4 warps, conflict-free s_wq[64][33] + s_wqh[64][9]!)
extern "C" __global__ void gemm_q5_k_tc_int8(
    const uint4* __restrict__ W_qs,
    const uint4* __restrict__ W_qh,
    const hdr_q4_k_ex* __restrict__ W_hdr,
    const block_q8_1_ex* __restrict__ xq,
    float* __restrict__ Y,
    int M, int B, int K
) {
    int bt = blockIdx.x * 64;
    int r_blk = blockIdx.y * 64;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int r0 = r_blk + warp * 16 + g;
    int r1 = r0 + 8;
    int n_sb = K >> 5;
    int nb = K >> 8;

    __shared__ uint32_t s_wq[64][33];   // 8.4 KB conflict-free qs
    __shared__ uint32_t s_wqh[64][9];   // 2.3 KB conflict-free qh
    __shared__ uint32_t s_xq[2][64][9]; // 4.6 KB (2 sub-blocks/barrier!)
    __shared__ float    s_xd[2][64];
    __shared__ float    s_xs[2][64];

    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    int load_tok = tid >> 1;
    int load_half = tid & 1;
    int glob_tok = bt + load_tok;
    const uint32_t* W_qs_u32 = reinterpret_cast<const uint32_t*>(W_qs);
    const uint32_t* W_qh_u32 = reinterpret_cast<const uint32_t*>(W_qh);

    for (int b = 0; b < nb; ++b) {
        #pragma unroll
        for (int r = warp; r < 64; r += 4) {
            int rg = r_blk + r;
            s_wq[r][lane] = (rg < M) ? __ldg(W_qs_u32 + ((size_t)rg * nb + b) * 32 + lane) : 0u;
        }
        {
            int hr = tid >> 3, hl = tid & 7; // 16 rows per step x 4 steps = 64 rows!
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                int r_loc = step * 16 + hr;
                int rg = r_blk + r_loc;
                s_wqh[r_loc][hl] = (rg < M) ? __ldg(W_qh_u32 + ((size_t)rg * nb + b) * 8 + hl) : 0u;
            }
        }
        hdr_q4_k_ex hdr0{}, hdr1{};
        float d0_b = 0.0f, dm0_b = 0.0f, d1_b = 0.0f, dm1_b = 0.0f;
        if (r0 < M) {
            hdr0 = load_hdr_q4_k_ex(W_hdr + (size_t)r0 * nb + b);
            d0_b = __half2float(hdr0.d); dm0_b = __half2float(hdr0.dmin);
        }
        if (r1 < M) {
            hdr1 = load_hdr_q4_k_ex(W_hdr + (size_t)r1 * nb + b);
            d1_b = __half2float(hdr1.d); dm1_b = __half2float(hdr1.dmin);
        }

        for (int c = 0; c < 4; ++c) {
            #pragma unroll
            for (int half_c = 0; half_c < 2; ++half_c) {
                int sb = b * 8 + c * 2 + half_c;
                if (glob_tok < B) {
                    const block_q8_1_ex* xb = xq + (size_t)glob_tok * n_sb + sb;
                    const uint2* qp = reinterpret_cast<const uint2*>(xb->qs + load_half * 16);
                    uint2 qv0 = qp[0], qv1 = qp[1];
                    s_xq[half_c][load_tok][load_half * 4 + 0] = qv0.x;
                    s_xq[half_c][load_tok][load_half * 4 + 1] = qv0.y;
                    s_xq[half_c][load_tok][load_half * 4 + 2] = qv1.x;
                    s_xq[half_c][load_tok][load_half * 4 + 3] = qv1.y;
                    if (load_half == 0) { s_xd[half_c][load_tok] = xb->d; s_xs[half_c][load_tok] = xb->s; }
                } else {
                    s_xq[half_c][load_tok][load_half * 4 + 0] = 0u;
                    s_xq[half_c][load_tok][load_half * 4 + 1] = 0u;
                    s_xq[half_c][load_tok][load_half * 4 + 2] = 0u;
                    s_xq[half_c][load_tok][load_half * 4 + 3] = 0u;
                    if (load_half == 0) { s_xd[half_c][load_tok] = 0.0f; s_xs[half_c][load_tok] = 0.0f; }
                }
            }
            __syncthreads();

            int rm0 = warp * 16 + g, rm1 = rm0 + 8;
            uint32_t qs0_lo = s_wq[rm0][c * 8 + t], qs0_hi = s_wq[rm0][c * 8 + 4 + t];
            uint32_t qs1_lo = s_wq[rm1][c * 8 + t], qs1_hi = s_wq[rm1][c * 8 + 4 + t];
            uint32_t qh0_lo = s_wqh[rm0][t],        qh0_hi = s_wqh[rm0][4 + t];
            uint32_t qh1_lo = s_wqh[rm1][t],        qh1_hi = s_wqh[rm1][4 + t];

            #pragma unroll
            for (int half_c = 0; half_c < 2; ++half_c) {
                int sh = c * 2 + half_c;
                int qsh = half_c * 4;
                uint32_t a0 = (((qs0_lo >> qsh) & 0x0f0f0f0fu) | (((qh0_lo >> sh) & 0x01010101u) << 4));
                uint32_t a1 = (((qs1_lo >> qsh) & 0x0f0f0f0fu) | (((qh1_lo >> sh) & 0x01010101u) << 4));
                uint32_t a2 = (((qs0_hi >> qsh) & 0x0f0f0f0fu) | (((qh0_hi >> sh) & 0x01010101u) << 4));
                uint32_t a3 = (((qs1_hi >> qsh) & 0x0f0f0f0fu) | (((qh1_hi >> sh) & 0x01010101u) << 4));

                uint32_t sc0 = 0, mn0_i = 0, sc1 = 0, mn1_i = 0;
                if (r0 < M) unpack_k4_sm_ex(hdr0.scales, sh, sc0, mn0_i);
                if (r1 < M) unpack_k4_sm_ex(hdr1.scales, sh, sc1, mn1_i);
                float dl0 = d0_b * (float)sc0, mn0 = dm0_b * (float)mn0_i;
                float dl1 = d1_b * (float)sc1, mn1 = dm1_b * (float)mn1_i;

                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    int tk = nt * 8 + g;
                    uint32_t b0 = s_xq[half_c][tk][t];
                    uint32_t b1 = s_xq[half_c][tk][t + 4];
                    int c0, c1, c2, c3;
                    mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
                    int t0 = nt * 8 + t * 2, t1 = t0 + 1;
                    acc[nt][0] = fmaf(dl0 * s_xd[half_c][t0], (float)c0, fmaf(-mn0, s_xs[half_c][t0], acc[nt][0]));
                    acc[nt][1] = fmaf(dl0 * s_xd[half_c][t1], (float)c1, fmaf(-mn0, s_xs[half_c][t1], acc[nt][1]));
                    acc[nt][2] = fmaf(dl1 * s_xd[half_c][t0], (float)c2, fmaf(-mn1, s_xs[half_c][t0], acc[nt][2]));
                    acc[nt][3] = fmaf(dl1 * s_xd[half_c][t1], (float)c3, fmaf(-mn1, s_xs[half_c][t1], acc[nt][3]));
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int col0 = bt + nt * 8 + t * 2;
        int col1 = col0 + 1;
        if (r0 < M) {
            if (col0 < B) Y[(size_t)col0 * M + r0] = acc[nt][0];
            if (col1 < B) Y[(size_t)col1 * M + r0] = acc[nt][1];
        }
        if (r1 < M) {
            if (col0 < B) Y[(size_t)col0 * M + r1] = acc[nt][2];
            if (col1 < B) Y[(size_t)col1 * M + r1] = acc[nt][3];
        }
    }
}

// Native SM86 FP16 Tensor Core GEMM (supports FP16 or BF16 weights, for Gemma-4-E4B PLE layers!)
// Grid: ((B + 63) / 64, (M + 63) / 64), Block: 128
extern "C" __global__ void gemm_f16_bf16_tc(
    const uint16_t* __restrict__ W,   // [M, K] FP16 (is_bf16=0) or BF16 (is_bf16=1)
    const half* __restrict__ X_f16,   // [B, K] FP16
    float* __restrict__ Y,            // [B, M] FP32
    int M, int B, int K, int is_bf16
) {
    int bt = blockIdx.x * 64;
    int r_blk = blockIdx.y * 64;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int r0 = r_blk + warp * 16 + g;
    int r1 = r0 + 8;

    __shared__ uint32_t s_x[64][9]; // 64 tokens x 16 halfs = 8 uint32s/tok

    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    int load_tok = tid >> 1;
    int load_half = tid & 1;
    int glob_tok = bt + load_tok;

    auto load_w2 = [&](int row, int k_off) -> uint32_t {
        if (row >= M) return 0u;
        uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(W + (size_t)row * K + k_off));
        if (!is_bf16) return raw;
        float f0 = __uint_as_float((raw & 0xffffu) << 16);
        float f1 = __uint_as_float(raw & 0xffff0000u);
        half2 h2 = __floats2half2_rn(f0, f1);
        return *reinterpret_cast<uint32_t*>(&h2);
    };

    for (int k = 0; k < K; k += 16) {
        if (glob_tok < B) {
            uint4 xv = *reinterpret_cast<const uint4*>(X_f16 + (size_t)glob_tok * K + k + load_half * 8);
            s_x[load_tok][load_half * 4 + 0] = xv.x;
            s_x[load_tok][load_half * 4 + 1] = xv.y;
            s_x[load_tok][load_half * 4 + 2] = xv.z;
            s_x[load_tok][load_half * 4 + 3] = xv.w;
        } else {
            s_x[load_tok][load_half * 4 + 0] = 0u;
            s_x[load_tok][load_half * 4 + 1] = 0u;
            s_x[load_tok][load_half * 4 + 2] = 0u;
            s_x[load_tok][load_half * 4 + 3] = 0u;
        }
        __syncthreads();

        uint32_t a0 = load_w2(r0, k + t * 2);
        uint32_t a1 = load_w2(r1, k + t * 2);
        uint32_t a2 = load_w2(r0, k + 8 + t * 2);
        uint32_t a3 = load_w2(r1, k + 8 + t * 2);

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int tk = nt * 8 + g;
            uint32_t b0 = s_x[tk][t];
            uint32_t b1 = s_x[tk][t + 4];
            mma_m16n8k16_f16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int col0 = bt + nt * 8 + t * 2;
        int col1 = col0 + 1;
        if (r0 < M) {
            if (col0 < B) Y[(size_t)col0 * M + r0] = acc[nt][0];
            if (col1 < B) Y[(size_t)col1 * M + r0] = acc[nt][1];
        }
        if (r1 < M) {
            if (col0 < B) Y[(size_t)col0 * M + r1] = acc[nt][2];
            if (col1 < B) Y[(size_t)col1 * M + r1] = acc[nt][3];
        }
    }
}

// Fused GeGLU / SwiGLU -> Q8_1 quantization directly (1 warp = 32 elems -> 1 block_q8_1!)
extern "C" __global__ void geglu_to_q8_1_batched(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    block_q8_1_ex* __restrict__ out_q8,
    int total_elems
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int n_sb = total_elems >> 5;
    if (warp_global >= n_sb) return;
    int idx = warp_global * 32 + lane;
    float val = gelu_tanh_ex(gate[idx]) * up[idx];
    float amax = fabsf(val), sum = val;
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        sum  += __shfl_xor_sync(0xffffffff, sum, off);
    }
    float d = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    out_q8[warp_global].qs[lane] = (int8_t)__float2int_rn(val * id);
    if (lane == 0) { out_q8[warp_global].d = d; out_q8[warp_global].s = sum; }
}

extern "C" __global__ void swiglu_to_q8_1_batched(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    block_q8_1_ex* __restrict__ out_q8,
    int total_elems
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int n_sb = total_elems >> 5;
    if (warp_global >= n_sb) return;
    int idx = warp_global * 32 + lane;
    float val = silu_ex(gate[idx]) * up[idx];
    float amax = fabsf(val), sum = val;
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        sum  += __shfl_xor_sync(0xffffffff, sum, off);
    }
    float d = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    out_q8[warp_global].qs[lane] = (int8_t)__float2int_rn(val * id);
    if (lane == 0) { out_q8[warp_global].d = d; out_q8[warp_global].s = sum; }
}

extern "C" __global__ void fp16_to_q8_1_batched(
    const half* __restrict__ x_f16,
    block_q8_1_ex* __restrict__ out_q8,
    int total_elems
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int n_sb = total_elems >> 5;
    if (warp_global >= n_sb) return;
    float val = __half2float(x_f16[warp_global * 32 + lane]);
    float amax = fabsf(val), sum = val;
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        sum  += __shfl_xor_sync(0xffffffff, sum, off);
    }
    float d = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    out_q8[warp_global].qs[lane] = (int8_t)__float2int_rn(val * id);
    if (lane == 0) { out_q8[warp_global].d = d; out_q8[warp_global].s = sum; }
}

// Gemma-4-E4B Batched PLE combine: model_ple[B, n_layer, n_ple] (scaled by rsqrt(n_embd)) -> RMSNorm + tok_ple -> * rsqrt(2)
extern "C" __global__ void ple_combine_batched(
    const float* __restrict__ model_ple, // [B, n_layer * n_ple]
    const float* __restrict__ tok_ple,   // [B, n_layer * n_ple] (already * sqrt(n_ple))
    const float* __restrict__ proj_norm, // [n_ple]
    float* __restrict__ out_ple,         // [B, n_layer * n_ple]
    int n_layer, int n_embd, int n_ple, int B, float eps
) {
    int l = blockIdx.x;
    int t = blockIdx.y;
    if (l >= n_layer || t >= B) return;
    int tid = threadIdx.x; // 256 threads == n_ple
    int warp = tid >> 5, lane = tid & 31;
    __shared__ float s_red[8];
    size_t idx = ((size_t)t * n_layer + l) * n_ple + tid;
    float v = model_ple[idx] * rsqrtf((float)n_embd);
    float ss = v * v;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
    if (lane == 0) s_red[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0; for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_red[0] = rsqrtf(tot / (float)n_ple + eps);
    }
    __syncthreads();
    float normed = v * s_red[0] * proj_norm[tid];
    out_ple[idx] = (normed + tok_ple[idx]) * 0.7071067811865475f;
}

extern "C" __global__ void ple_gate_mul_to_fp16_batched(
    const float* __restrict__ gate,   // [B, n_ple]
    const float* __restrict__ ple_all,// [B, n_layer * n_ple]
    half* __restrict__ out_f16,       // [B, n_ple]
    int layer_idx, int n_layer, int n_ple, int B
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (i >= n_ple || t >= B) return;
    float g = gate[(size_t)t * n_ple + i];
    float p = ple_all[((size_t)t * n_layer + layer_idx) * n_ple + i];
    out_f16[(size_t)t * n_ple + i] = __float2half(gelu_tanh_ex(g) * p);
}

// =========================================================================
// PART B: Qwen3.6 (qwen35) Kernels — Q6_K, Q5_K 2r, SwiGLU, Gated DeltaNet, Gated-Q Attn!
// =========================================================================

// Fused Gate + Up + SwiGLU (silu(g) * u) in SoA IQ4_XS (~348 GB/s!)
extern "C" __global__ void gemv_iq4_xs_soa_fused_swiglu(
    const uint4* __restrict__ Wg_qs,
    const hdr_iq4_xs_ex* __restrict__ Wg_hdr,
    const uint4* __restrict__ Wu_qs,
    const hdr_iq4_xs_ex* __restrict__ Wu_hdr,
    const block_q8_1_ex* __restrict__ xq,
    float* __restrict__ y,
    int M, int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    const int nb = K >> 8;
    const int n_sb = K >> 5;
    const uint4* wqg = Wg_qs + (size_t)row * n_sb;
    const uint4* wqu = Wu_qs + (size_t)row * n_sb;
    const hdr_iq4_xs_ex* whg = Wg_hdr + (size_t)row * nb;
    const hdr_iq4_xs_ex* whu = Wu_hdr + (size_t)row * nb;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int sb = lane; sb < n_sb; sb += 32) {
        const int b = sb >> 3;
        const int ib = sb & 7;
        const block_q8_1_ex* xb = xq + sb;
        float xd = xb->d;
        const int* xqs = reinterpret_cast<const int*>(xb->qs);
        int x0=xqs[0], x1=xqs[1], x2=xqs[2], x3=xqs[3], x4=xqs[4], x5=xqs[5], x6=xqs[6], x7=xqs[7];

        uint4 qg = __ldg(wqg + sb);
        uint2 hg = __ldg(reinterpret_cast<const uint2*>(whg + b));
        uint4 qu = __ldg(wqu + sb);
        uint2 hu = __ldg(reinterpret_cast<const uint2*>(whu + b));
        {
            float d = __half2float(__ushort_as_half((uint16_t)(hg.x & 0xffffu)));
            int ls = (((hg.y >> ((ib >> 1) * 8)) >> (4 * (ib & 1))) & 0xf) | ((((hg.x >> 16) >> (2 * ib)) & 3) << 4);
            int dp = 0;
            dp = __dp4a(dequant4_iq4nl_ex(qg.x), x0, dp); dp = __dp4a(dequant4_iq4nl_ex(qg.y), x1, dp);
            dp = __dp4a(dequant4_iq4nl_ex(qg.z), x2, dp); dp = __dp4a(dequant4_iq4nl_ex(qg.w), x3, dp);
            dp = __dp4a(dequant4_iq4nl_ex(qg.x >> 4), x4, dp); dp = __dp4a(dequant4_iq4nl_ex(qg.y >> 4), x5, dp);
            dp = __dp4a(dequant4_iq4nl_ex(qg.z >> 4), x6, dp); dp = __dp4a(dequant4_iq4nl_ex(qg.w >> 4), x7, dp);
            acc_g = fmaf(d * (float)(ls - 32) * xd, (float)dp, acc_g);
        }
        {
            float d = __half2float(__ushort_as_half((uint16_t)(hu.x & 0xffffu)));
            int ls = (((hu.y >> ((ib >> 1) * 8)) >> (4 * (ib & 1))) & 0xf) | ((((hu.x >> 16) >> (2 * ib)) & 3) << 4);
            int dp = 0;
            dp = __dp4a(dequant4_iq4nl_ex(qu.x), x0, dp); dp = __dp4a(dequant4_iq4nl_ex(qu.y), x1, dp);
            dp = __dp4a(dequant4_iq4nl_ex(qu.z), x2, dp); dp = __dp4a(dequant4_iq4nl_ex(qu.w), x3, dp);
            dp = __dp4a(dequant4_iq4nl_ex(qu.x >> 4), x4, dp); dp = __dp4a(dequant4_iq4nl_ex(qu.y >> 4), x5, dp);
            dp = __dp4a(dequant4_iq4nl_ex(qu.z >> 4), x6, dp); dp = __dp4a(dequant4_iq4nl_ex(qu.w >> 4), x7, dp);
            acc_u = fmaf(d * (float)(ls - 32) * xd, (float)dp, acc_u);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc_g += __shfl_down_sync(0xffffffff, acc_g, off);
        acc_u += __shfl_down_sync(0xffffffff, acc_u, off);
    }
    if (lane == 0) y[row] = silu_ex(acc_g) * acc_u;
}

// 2-rows-per-warp SoA Q5_K GEMV (for Qwen3.6 attn_qkv 618 MiB + Q5_K ffn_down!)
extern "C" __global__ void gemv_q5_k_soa_2r(
    const uint4* __restrict__ W_qs,
    const uint4* __restrict__ W_qh,
    const hdr_q4_k_ex* __restrict__ W_hdr,
    const block_q8_1_ex* __restrict__ xq,
    float* __restrict__ y,
    int M, int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp_id) * 2;
    if (row0 >= M) return;
    const int row1 = row0 + 1;
    const bool has1 = (row1 < M);

    const int nb = K >> 8;
    const int n_ch = nb * 4;
    const uint4* wq0 = W_qs + (size_t)row0 * nb * 8;
    const uint4* wqh0 = W_qh + (size_t)row0 * nb * 2;
    const hdr_q4_k_ex* wh0 = W_hdr + (size_t)row0 * nb;
    const uint4* wq1 = has1 ? (W_qs + (size_t)row1 * nb * 8) : wq0;
    const uint4* wqh1 = has1 ? (W_qh + (size_t)row1 * nb * 2) : wqh0;
    const hdr_q4_k_ex* wh1 = has1 ? (W_hdr + (size_t)row1 * nb) : wh0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int ch = lane; ch < n_ch; ch += 32) {
        int b = ch >> 2, c = ch & 3;
        const block_q8_1_ex* xlo = xq + b * 8 + 2 * c;
        const block_q8_1_ex* xhi = xq + b * 8 + 2 * c + 1;
        const int* ql = reinterpret_cast<const int*>(xlo->qs);
        const int* qh_x = reinterpret_cast<const int*>(xhi->qs);
        int l0=ql[0],l1=ql[1],l2=ql[2],l3=ql[3],l4=ql[4],l5=ql[5],l6=ql[6],l7=ql[7];
        int h0=qh_x[0],h1=qh_x[1],h2=qh_x[2],h3=qh_x[3],h4=qh_x[4],h5=qh_x[5],h6=qh_x[6],h7=qh_x[7];
        int sh0 = 2 * c, sh1 = 2 * c + 1;

        #pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            if (rr == 1 && !has1) break;
            const uint4* wq = (rr == 0) ? wq0 : wq1;
            const uint4* wqh = (rr == 0) ? wqh0 : wqh1;
            const hdr_q4_k_ex* wh = (rr == 0) ? wh0 : wh1;

            uint4 qA = __ldg(wq + ch * 2);
            uint4 qB = __ldg(wq + ch * 2 + 1);
            uint4 hA = __ldg(wqh + b * 2);
            uint4 hB = __ldg(wqh + b * 2 + 1);
            hdr_q4_k_ex hdr = load_hdr_q4_k_ex(wh + b);
            float d = __half2float(hdr.d), dmin = __half2float(hdr.dmin);
            uint32_t s0, m0, s1, m1;
            unpack_k4_sm_ex(hdr.scales, 2 * c, s0, m0);
            unpack_k4_sm_ex(hdr.scales, 2 * c + 1, s1, m1);

            int dp0 = 0, dp1 = 0;
            dp0 = __dp4a((int)((qA.x & 0x0f0f0f0fu) | (((hA.x >> sh0) & 0x01010101u) << 4)), l0, dp0);
            dp0 = __dp4a((int)((qA.y & 0x0f0f0f0fu) | (((hA.y >> sh0) & 0x01010101u) << 4)), l1, dp0);
            dp0 = __dp4a((int)((qA.z & 0x0f0f0f0fu) | (((hA.z >> sh0) & 0x01010101u) << 4)), l2, dp0);
            dp0 = __dp4a((int)((qA.w & 0x0f0f0f0fu) | (((hA.w >> sh0) & 0x01010101u) << 4)), l3, dp0);
            dp0 = __dp4a((int)((qB.x & 0x0f0f0f0fu) | (((hB.x >> sh0) & 0x01010101u) << 4)), l4, dp0);
            dp0 = __dp4a((int)((qB.y & 0x0f0f0f0fu) | (((hB.y >> sh0) & 0x01010101u) << 4)), l5, dp0);
            dp0 = __dp4a((int)((qB.z & 0x0f0f0f0fu) | (((hB.z >> sh0) & 0x01010101u) << 4)), l6, dp0);
            dp0 = __dp4a((int)((qB.w & 0x0f0f0f0fu) | (((hB.w >> sh0) & 0x01010101u) << 4)), l7, dp0);

            dp1 = __dp4a((int)(((qA.x >> 4) & 0x0f0f0f0fu) | (((hA.x >> sh1) & 0x01010101u) << 4)), h0, dp1);
            dp1 = __dp4a((int)(((qA.y >> 4) & 0x0f0f0f0fu) | (((hA.y >> sh1) & 0x01010101u) << 4)), h1, dp1);
            dp1 = __dp4a((int)(((qA.z >> 4) & 0x0f0f0f0fu) | (((hA.z >> sh1) & 0x01010101u) << 4)), h2, dp1);
            dp1 = __dp4a((int)(((qA.w >> 4) & 0x0f0f0f0fu) | (((hA.w >> sh1) & 0x01010101u) << 4)), h3, dp1);
            dp1 = __dp4a((int)(((qB.x >> 4) & 0x0f0f0f0fu) | (((hB.x >> sh1) & 0x01010101u) << 4)), h4, dp1);
            dp1 = __dp4a((int)(((qB.y >> 4) & 0x0f0f0f0fu) | (((hB.y >> sh1) & 0x01010101u) << 4)), h5, dp1);
            dp1 = __dp4a((int)(((qB.z >> 4) & 0x0f0f0f0fu) | (((hB.z >> sh1) & 0x01010101u) << 4)), h6, dp1);
            dp1 = __dp4a((int)(((qB.w >> 4) & 0x0f0f0f0fu) | (((hB.w >> sh1) & 0x01010101u) << 4)), h7, dp1);

            float v = (d * (float)s0 * xlo->d) * (float)dp0 - (dmin * (float)m0) * xlo->s
                    + (d * (float)s1 * xhi->d) * (float)dp1 - (dmin * (float)m1) * xhi->s;
            if (rr == 0) acc0 += v; else acc1 += v;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xffffffff, acc0, off);
        acc1 += __shfl_down_sync(0xffffffff, acc1, off);
    }
    if (lane == 0) {
        y[row0] = acc0;
        if (has1) y[row1] = acc1;
    }
}

// SoA Q6_K GEMV + Block Argmax (for Qwen3.6 995 MiB output.weight!)
// 16 lanes cover 1 full 256-elem block: half_idx = (lane >> 3) & 1, l4 = (lane & 7) * 4 (4 elements x 4 quarters = 16 elems/lane!)
// 32 lanes cover 2 full blocks (512 elems) per iteration! 2 rows per warp!
__device__ __forceinline__ int pack_q6_sub32(uint32_t q4_lo, uint32_t q2_hi) {
    // q4_lo has 4 nibbles in [3:0],[11:8],[19:16],[27:24]; q2_hi has 4 2-bit values in [1:0],[9:8],[17:16],[25:24]
    uint32_t u = (q4_lo & 0x0f0f0f0fu) | ((q2_hi & 0x03030303u) << 4);
    // Subtract 32 from each byte (0..63 -> -32..+31) without cross-byte borrow:
    // Each byte b in [0..63]: (b - 32) & 0xff == (b ^ 0x20) sign-extended from bit 5!
    // Check: b=0 -> -32 (0xe0), b=31 -> -1 (0xff), b=32 -> 0 (0x00), b=63 -> 31 (0x1f)!
    // Formula: ((u ^ 0x20202020u) | (((~u) & 0x20202020u) * 0x07u))!
    // Check: if bit5=0 (b<32): ~u&0x20 = 0x20 -> *7 = 0xe0! (b|0x20)|0xe0 = b|0xe0 = b-32!
    //        if bit5=1 (b>=32): ~u&0x20 = 0 -> (b^0x20)|0 = b-32!
    // ZERO BORROW! 4 SINGLE-CYCLE INTEGER INSTRUCTIONS FOR 4 WEIGHTS!!
    return (int)((u ^ 0x20202020u) | (((~u) & 0x20202020u) * 7u));
}

extern "C" __global__ void gemv_q6_k_soa(
    const uint32_t* __restrict__ W_ql,   // [M, nb * 32] uint32s (128B/block)
    const uint32_t* __restrict__ W_qh,   // [M, nb * 16] uint32s (64B/block)
    const int8_t*   __restrict__ W_sc,   // [M, nb * 16] int8s
    const half*     __restrict__ W_d,    // [M, nb] half
    const block_q8_1_ex* __restrict__ xq,
    float* __restrict__ y,
    float* __restrict__ block_max_val,
    int*   __restrict__ block_max_idx,
    int M, int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp_id) * 2;
    const int row1 = row0 + 1;
    const int nb = K >> 8;

    float acc0 = -1e30f, acc1 = -1e30f;
    if (row0 < M) {
        acc0 = 0.0f;
        const bool has1 = (row1 < M);
        if (has1) acc1 = 0.0f;

        const int b_off = lane >> 4;      // 0 or 1 (2 blocks per iter!)
        const int half_i = (lane >> 3) & 1; // 0 (elems 0..127) or 1 (elems 128..255)
        const int l_u32 = lane & 7;       // 0..7 (4 bytes = l=0,4,8,...,28)
        const int is = l_u32 >> 2;        // 0 (l<16) or 1 (l>=16)

        for (int b0 = 0; b0 < nb; b0 += 2) {
            int b = b0 + b_off;
            if (b >= nb) break;

            // 4 corresponding Q8_1 x blocks (quarters 0,1,2,3 in this half)
            int sb0 = b * 8 + half_i * 4;
            const block_q8_1_ex* x0 = xq + sb0 + 0;
            const block_q8_1_ex* x1 = xq + sb0 + 1;
            const block_q8_1_ex* x2 = xq + sb0 + 2;
            const block_q8_1_ex* x3 = xq + sb0 + 3;
            int xv0 = reinterpret_cast<const int*>(x0->qs)[l_u32];
            int xv1 = reinterpret_cast<const int*>(x1->qs)[l_u32];
            int xv2 = reinterpret_cast<const int*>(x2->qs)[l_u32];
            int xv3 = reinterpret_cast<const int*>(x3->qs)[l_u32];
            float xd0 = x0->d, xd1 = x1->d, xd2 = x2->d, xd3 = x3->d;

            #pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                if (rr == 1 && !has1) break;
                size_t bi = (size_t)(rr == 0 ? row0 : row1) * nb + b;
                const uint32_t* ql = W_ql + bi * 32 + half_i * 16;
                const uint32_t* qh = W_qh + bi * 16 + half_i * 8;
                const int8_t* sc = W_sc + bi * 16 + half_i * 8;
                float d = __half2float(__ldg(W_d + bi));

                uint32_t ql_a = __ldg(ql + l_u32);
                uint32_t ql_b = __ldg(ql + l_u32 + 8);
                uint32_t qh_v = __ldg(qh + l_u32);

                int q1 = pack_q6_sub32(ql_a,      qh_v);
                int q2 = pack_q6_sub32(ql_b,      qh_v >> 2);
                int q3 = pack_q6_sub32(ql_a >> 4, qh_v >> 4);
                int q4 = pack_q6_sub32(ql_b >> 4, qh_v >> 6);

                float s = 0.0f;
                s = fmaf((float)__ldg(sc + is + 0) * xd0, (float)__dp4a(q1, xv0, 0), s);
                s = fmaf((float)__ldg(sc + is + 2) * xd1, (float)__dp4a(q2, xv1, 0), s);
                s = fmaf((float)__ldg(sc + is + 4) * xd2, (float)__dp4a(q3, xv2, 0), s);
                s = fmaf((float)__ldg(sc + is + 6) * xd3, (float)__dp4a(q4, xv3, 0), s);
                if (rr == 0) acc0 = fmaf(d, s, acc0);
                else         acc1 = fmaf(d, s, acc1);
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            acc0 += __shfl_down_sync(0xffffffff, acc0, off);
            acc1 += __shfl_down_sync(0xffffffff, acc1, off);
        }
        if (lane == 0 && y) {
            y[row0] = acc0;
            if (has1) y[row1] = acc1;
        }
    }
    if (block_max_val) {
        __shared__ float smv[4];
        __shared__ int smi[4];
        if (lane == 0) {
            if (acc1 > acc0 && row1 < M) { smv[warp_id] = acc1; smi[warp_id] = row1; }
            else                         { smv[warp_id] = acc0; smi[warp_id] = row0; }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float bv = smv[0]; int bi = smi[0];
            for (int i = 1; i < 4; ++i) if (smv[i] > bv) { bv = smv[i]; bi = smi[i]; }
            block_max_val[blockIdx.x] = bv;
            block_max_idx[blockIdx.x] = bi;
        }
    }
}

// Qwen3.6 Super-Fused Pre-Norm Residual Add (+ optional iGPU wait/add) + Next RMSNorm->Q8_1 (+ optional iGPU wake!)
extern "C" __global__ void qwen35_res_and_next_q8(
    float* __restrict__ h,                 // [n] (up to 5120!)
    const float* __restrict__ sub,         // [n]
    const float* __restrict__ igpu_add,    // nullable mapped host partial
    const float* __restrict__ next_norm_w, // nullable
    block_q8_1_ex* __restrict__ out_q8,
    float* __restrict__ out_fp32_mapped,
    volatile int* d_wait_flag,
    volatile int* d_signal_flag,
    const int* __restrict__ d_seq,
    int wait_off, int sig_off,
    int n, float eps
) {
    __shared__ float s_h[5120]; // 20 KB smem for n_embd=5120!
    __shared__ float s_sum[8];
    __shared__ float s_inv;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    if (d_wait_flag && tid == 0) {
        int target = *d_seq + wait_off;
        unsigned long long t0 = clock64();
        while (true) {
            int fv = *d_wait_flag;
            if (fv >= target || fv < 0) break;
            if (clock64() - t0 > 15000000000ULL) break; // ~10s watchdog prevents GPU TDR deadlock
        }
        __threadfence_system();
    }
    __syncthreads();

    float ss = 0.0f;
    for (int i = tid; i < n; i += 256) {
        float hv = h[i] + sub[i] + (igpu_add ? igpu_add[i] : 0.0f);
        h[i] = hv;
        s_h[i] = hv;
        ss = fmaf(hv, hv, ss);
    }
    if (!next_norm_w) return;

    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_sum[i];
        s_inv = rsqrtf(tot / (float)n + eps);
    }
    __syncthreads();
    float inv = s_inv;

    int n_sb = n >> 5;
    for (int sb = warp; sb < n_sb; sb += 8) {
        int idx = sb * 32 + lane;
        float val = s_h[idx] * inv * next_norm_w[idx];
        if (out_fp32_mapped) out_fp32_mapped[idx] = val;
        float amax = fabsf(val), sum = val;
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
            sum  += __shfl_xor_sync(0xffffffff, sum, off);
        }
        float d = amax / 127.0f;
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        out_q8[sb].qs[lane] = (int8_t)__float2int_rn(val * id);
        if (lane == 0) { out_q8[sb].d = d; out_q8[sb].s = sum; }
    }
    if (d_signal_flag) {
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            *d_signal_flag = *d_seq + sig_off;
        }
    }
}

extern "C" __global__ void add_residual_batched(float* __restrict__ h, const float* __restrict__ sub, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) h[i] += sub[i];
}

// =========================================================================
// Qwen3.6 Gated DeltaNet SSM Kernels (Single-Token + Batched Prefill!)
// =========================================================================

// Single-token Conv1d (kernel=4) + SiLU: updates conv_state[3, 10240] ring-shifted and writes conv_out[10240]
extern "C" __global__ void qwen35_ssm_conv1d_silu(
    const float* __restrict__ qkv_in,   // [C] (C=10240)
    float* __restrict__ conv_state,     // [3, C] (oldest at [0], newest-prev at [2])
    const float* __restrict__ conv_w,   // [C, 4] (inner dim 4: tap 0..3!)
    float* __restrict__ conv_out,       // [C]
    int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s0 = conv_state[0 * C + c];
    float s1 = conv_state[1 * C + c];
    float s2 = conv_state[2 * C + c];
    float x  = qkv_in[c];
    const float* w = conv_w + (size_t)c * 4;
    float y = s0 * w[0] + s1 * w[1] + s2 * w[2] + x * w[3];
    conv_state[0 * C + c] = s1;
    conv_state[1 * C + c] = s2;
    conv_state[2 * C + c] = x;
    conv_out[c] = silu_ex(y);
}

// Batched Conv1d (kernel=4) + SiLU across B tokens -> updates conv_state[3, C] and writes conv_out[B, C]
extern "C" __global__ void qwen35_ssm_conv1d_silu_batched(
    const float* __restrict__ qkv_in,   // [B, C]
    float* __restrict__ conv_state,     // [3, C]
    const float* __restrict__ conv_w,   // [C, 4]
    float* __restrict__ conv_out,       // [B, C]
    int C, int B
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s0 = conv_state[0 * C + c];
    float s1 = conv_state[1 * C + c];
    float s2 = conv_state[2 * C + c];
    const float* w = conv_w + (size_t)c * 4;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    for (int t = 0; t < B; ++t) {
        float x = qkv_in[(size_t)t * C + c];
        float y = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        conv_out[(size_t)t * C + c] = silu_ex(y);
        s0 = s1; s1 = s2; s2 = x;
    }
    conv_state[0 * C + c] = s0;
    conv_state[1 * C + c] = s1;
    conv_state[2 * C + c] = s2;
}

// Single-token FUSED Gated DeltaNet State Update + Gated RMSNorm + Q8_1 Output!
// Grid = 48 blocks (1 per V-head -> saturates all 46 SMs!), Block = 128 threads (1 per d_v=128 column!)
extern "C" __global__ void qwen35_ssm_delta_step(
    const float* __restrict__ conv_out,  // [2048 Q + 2048 K + 6144 V]
    const float* __restrict__ z_gate,    // [48, 128]
    const float* __restrict__ alpha_in,  // [48]
    const float* __restrict__ beta_in,   // [48]
    const float* __restrict__ ssm_a,     // [48] (already -exp(A_log))
    const float* __restrict__ dt_bias,   // [48]
    const float* __restrict__ ssm_norm,  // [128]
    float* __restrict__ state_S,         // [48, 128, 128] layout [h, i_key, j_val]
    block_q8_1_ex* __restrict__ out_q8,  // [48 * 4] block_q8_1 for ssm_out!
    int n_qk_heads, int n_v_heads, int d_state, float eps
) {
    int vh = blockIdx.x;
    int j = threadIdx.x; // 0..127
    if (vh >= n_v_heads || j >= d_state) return;

    int qk_h = vh % n_qk_heads; // GGUF reorders V-heads to tiled [0..15, 0..15, 0..15] for ggml_repeat! // repeat_interleave(3)!
    const int q_off = qk_h * d_state;
    const int k_off = n_qk_heads * d_state + qk_h * d_state;
    const int v_off = 2 * n_qk_heads * d_state + vh * d_state;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_o[128];
    __shared__ float s_red[4];

    int warp = j >> 5;
    int lane = j & 31;

    // 1. L2-normalize Q and K (+ scale Q by 1/sqrt(d_state))
    float qv = conv_out[q_off + j];
    float kv = conv_out[k_off + j];
    float q2 = qv * qv, k2 = kv * kv;
    for (int off = 16; off > 0; off >>= 1) {
        q2 += __shfl_down_sync(0xffffffff, q2, off);
        k2 += __shfl_down_sync(0xffffffff, k2, off);
    }
    if (lane == 0) s_red[warp] = q2;
    __syncthreads();
    if (j == 0) s_red[0] = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + eps) * rsqrtf((float)d_state);
    __syncthreads();
    s_q[j] = qv * s_red[0];
    __syncthreads();

    if (lane == 0) s_red[warp] = k2;
    __syncthreads();
    if (j == 0) s_red[0] = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + eps);
    __syncthreads();
    s_k[j] = kv * s_red[0];
    __syncthreads();

    // Compute k_dot_q = dot(s_k, s_q)
    float kq = s_k[j] * s_q[j];
    for (int off = 16; off > 0; off >>= 1) kq += __shfl_down_sync(0xffffffff, kq, off);
    if (lane == 0) s_red[warp] = kq;
    __syncthreads();
    float k_dot_q = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    __syncthreads();

    // 2. Decay & beta scalars
    float x_sp = alpha_in[vh] + dt_bias[vh];
    float sp = (x_sp > 20.0f) ? x_sp : __logf(1.0f + __expf(x_sp));
    float decay = __expf(ssm_a[vh] * sp);
    float beta = 1.0f / (1.0f + __expf(-beta_in[vh]));
    float vj = conv_out[v_off + j];

    // 3. State matrix S[vh, 128, 128]: Pass 1 read (computes BOTH S^T@k AND S^T@q!)
    float* S = state_S + (size_t)vh * d_state * d_state;
    float sk = 0.0f, sq = 0.0f;
    for (int i = 0; i < d_state; ++i) {
        float sij = S[i * d_state + j];
        sk = fmaf(sij, s_k[i], sk);
        sq = fmaf(sij, s_q[i], sq);
    }
    float delta_j = (vj - decay * sk) * beta;
    float oj = decay * sq + k_dot_q * delta_j;

    // Pass 2 write-update S[i, j] = decay * S[i, j] + k[i] * delta_j (stays hot in 4 MiB L2!)
    for (int i = 0; i < d_state; ++i) {
        S[i * d_state + j] = fmaf(decay, S[i * d_state + j], s_k[i] * delta_j);
    }

    // 4. Gated RMSNorm(o, ssm_norm) * SiLU(z)
    float o2 = oj * oj;
    for (int off = 16; off > 0; off >>= 1) o2 += __shfl_down_sync(0xffffffff, o2, off);
    if (lane == 0) s_red[warp] = o2;
    __syncthreads();
    if (j == 0) s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / (float)d_state + eps);
    __syncthreads();
    float yj = (oj * s_red[0] * ssm_norm[j]) * silu_ex(z_gate[vh * d_state + j]);

    // 5. Quantize directly to Q8_1 (4 warps = 4 Q8_1 blocks of 32!)
    float amax = fabsf(yj), sum = yj;
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        sum  += __shfl_xor_sync(0xffffffff, sum, off);
    }
    float d = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    block_q8_1_ex* ob = out_q8 + vh * 4 + warp;
    ob->qs[lane] = (int8_t)__float2int_rn(yj * id);
    if (lane == 0) { ob->d = d; ob->s = sum; }
}

// Batched Gated DeltaNet across B tokens (keeps S[128,128] in registers/L2 across all B tokens -> 128x less VRAM state I/O!)
extern "C" __global__ void qwen35_ssm_delta_batched(
    const float* __restrict__ conv_out,  // [B, 10240]
    const float* __restrict__ z_gate,    // [B, 6144]
    const float* __restrict__ alpha_in,  // [B, 48]
    const float* __restrict__ beta_in,   // [B, 48]
    const float* __restrict__ ssm_a,     // [48]
    const float* __restrict__ dt_bias,   // [48]
    const float* __restrict__ ssm_norm,  // [128]
    float* __restrict__ state_S,         // [48, 128, 128]
    half*  __restrict__ out_f16,         // [B, 6144] FP16 directly for ssm_out cuBLAS!
    int n_qk_heads, int n_v_heads, int d_state, int C_conv, int B, float eps
) {
    int vh = blockIdx.x;
    int j = threadIdx.x;
    if (vh >= n_v_heads || j >= d_state) return;

    int qk_h = vh % n_qk_heads; // GGUF reorders V-heads to tiled [0..15, 0..15, 0..15] for ggml_repeat!
    const int q_off = qk_h * d_state;
    const int k_off = n_qk_heads * d_state + qk_h * d_state;
    const int v_off = 2 * n_qk_heads * d_state + vh * d_state;
    int inner_dim = n_v_heads * d_state;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[4];
    int warp = j >> 5, lane = j & 31;

    float* S = state_S + (size_t)vh * d_state * d_state;
    float a_val = ssm_a[vh];
    float dt_b  = dt_bias[vh];
    float nw    = ssm_norm[j];
    float inv_sqrt_d = rsqrtf((float)d_state);

    // Register-resident column of S[0..127, j] across all B tokens -> eliminates 99.5% of SSM VRAM traffic!
    float s_col[128];
    for (int i = 0; i < d_state; ++i) s_col[i] = S[i * d_state + j];

    for (int t = 0; t < B; ++t) {
        const float* co = conv_out + (size_t)t * C_conv;
        float qv = co[q_off + j];
        float kv = co[k_off + j];
        float q2 = qv * qv, k2 = kv * kv;
        for (int off = 16; off > 0; off >>= 1) {
            q2 += __shfl_down_sync(0xffffffff, q2, off);
            k2 += __shfl_down_sync(0xffffffff, k2, off);
        }
        if (lane == 0) s_red[warp] = q2;
        __syncthreads();
        if (j == 0) s_red[0] = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + eps) * inv_sqrt_d;
        __syncthreads();
        s_q[j] = qv * s_red[0];
        __syncthreads();

        if (lane == 0) s_red[warp] = k2;
        __syncthreads();
        if (j == 0) s_red[0] = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + eps);
        __syncthreads();
        s_k[j] = kv * s_red[0];
        __syncthreads();

        float kq = s_k[j] * s_q[j];
        for (int off = 16; off > 0; off >>= 1) kq += __shfl_down_sync(0xffffffff, kq, off);
        if (lane == 0) s_red[warp] = kq;
        __syncthreads();
        float k_dot_q = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        __syncthreads();

        float x_sp = alpha_in[(size_t)t * n_v_heads + vh] + dt_b;
        float sp = (x_sp > 20.0f) ? x_sp : __logf(1.0f + __expf(x_sp));
        float decay = __expf(a_val * sp);
        float beta = 1.0f / (1.0f + __expf(-beta_in[(size_t)t * n_v_heads + vh]));
        float vj = co[v_off + j];

        float sk = 0.0f, sq = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < 128; ++i) {
            float sij = s_col[i];
            sk = fmaf(sij, s_k[i], sk);
            sq = fmaf(sij, s_q[i], sq);
        }
        float delta_j = (vj - decay * sk) * beta;
        float oj = decay * sq + k_dot_q * delta_j;
        #pragma unroll 8
        for (int i = 0; i < 128; ++i) {
            s_col[i] = fmaf(decay, s_col[i], s_k[i] * delta_j);
        }

        float o2 = oj * oj;
        for (int off = 16; off > 0; off >>= 1) o2 += __shfl_down_sync(0xffffffff, o2, off);
        if (lane == 0) s_red[warp] = o2;
        __syncthreads();
        if (j == 0) s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / (float)d_state + eps);
        __syncthreads();
        float zv = z_gate[(size_t)t * inner_dim + vh * d_state + j];
        out_f16[(size_t)t * inner_dim + vh * d_state + j] = __float2half((oj * s_red[0] * nw) * silu_ex(zv));
        __syncthreads();
    }
    for (int i = 0; i < d_state; ++i) S[i * d_state + j] = s_col[i];
}

// =========================================================================
// Qwen3.6 Full Attention: Interleaved Q+Gate unpack, QK-Norm, Partial NeoX RoPE (rope_dim=64), KV Write!
// =========================================================================
extern "C" __global__ void qwen35_gated_q_rope_kv_write(
    const float* __restrict__ QG_raw,   // [B, n_head, 2 * head_dim]
    const float* __restrict__ K_raw,    // [B, n_kv, head_dim]
    const float* __restrict__ V_raw,    // [B, n_kv, head_dim]
    const float* __restrict__ q_norm_w, // [head_dim]
    const float* __restrict__ k_norm_w, // [head_dim]
    float* __restrict__ Q_out,          // [B, n_head, head_dim]
    float* __restrict__ G_out,          // [B, n_head, head_dim]
    int8_t* __restrict__ K_cache_q,
    half*   __restrict__ K_cache_d,
    int8_t* __restrict__ V_cache_q,
    half*   __restrict__ V_cache_d,
    const int* __restrict__ d_pos_or_null, // non-null for decode graph (B=1)
    int pos_start, int B,
    int n_head, int n_kv, int head_dim, int rope_dim,
    int ring_size, float freq_base, float eps, int kv_is_q4
) {
    int blk = blockIdx.x;
    int t = blockIdx.y;
    if (t >= B) return;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int pos = d_pos_or_null ? (*d_pos_or_null) : (pos_start + t);
    int slot = pos % ring_size;
    int half_r = rope_dim >> 1; // 32 for rope_dim=64!

    __shared__ float s_vec[256];
    __shared__ float s_ss[8];

    if (blk < n_head) {
        const float* src_q = QG_raw + ((size_t)t * n_head + blk) * (2 * head_dim);
        const float* src_g = src_q + head_dim;
        float* dst_q = Q_out + ((size_t)t * n_head + blk) * head_dim;
        float* dst_g = G_out + ((size_t)t * n_head + blk) * head_dim;

        float v = src_q[tid];
        dst_g[tid] = src_g[tid];
        s_vec[tid] = v;
        float ss = v * v;
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
        if (lane == 0) s_ss[warp] = ss;
        __syncthreads();
        if (tid == 0) {
            float tot = 0; for (int i = 0; i < 8; ++i) tot += s_ss[i];
            s_ss[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_vec[tid] = s_vec[tid] * s_ss[0] * q_norm_w[tid];
        __syncthreads();

        // Partial NeoX RoPE on first rope_dim=64 elements: pair (i, i + 32)!
        if (tid < half_r) {
            float theta = (float)pos * powf(freq_base, -2.0f * (float)tid / (float)rope_dim);
            float cs, sn; __sincosf(theta, &sn, &cs);
            float x0 = s_vec[tid], x1 = s_vec[tid + half_r];
            dst_q[tid]          = x0 * cs - x1 * sn;
            dst_q[tid + half_r] = x0 * sn + x1 * cs;
        } else if (tid >= rope_dim) {
            dst_q[tid] = s_vec[tid];
        }
        return;
    }

    if (blk < n_head + n_kv) {
        int kh = blk - n_head;
        const float* src_k = K_raw + ((size_t)t * n_kv + kh) * head_dim;
        float v = src_k[tid];
        s_vec[tid] = v;
        float ss = v * v;
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
        if (lane == 0) s_ss[warp] = ss;
        __syncthreads();
        if (tid == 0) {
            float tot = 0; for (int i = 0; i < 8; ++i) tot += s_ss[i];
            s_ss[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_vec[tid] = s_vec[tid] * s_ss[0] * k_norm_w[tid];
        __syncthreads();

        if (tid < half_r) {
            float theta = (float)pos * powf(freq_base, -2.0f * (float)tid / (float)rope_dim);
            float cs, sn; __sincosf(theta, &sn, &cs);
            float x0 = s_vec[tid], x1 = s_vec[tid + half_r];
            s_vec[tid]          = x0 * cs - x1 * sn;
            s_vec[tid + half_r] = x0 * sn + x1 * cs;
        }
        __syncthreads();

        int n_grp = head_dim >> 5;
        size_t base_grp = ((size_t)slot * n_kv + kh) * n_grp;
        float val = s_vec[tid];
        float amax = fabsf(val);
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        if (!kv_is_q4) {
            float d = amax / 127.0f;
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            K_cache_q[(base_grp + warp) * 32 + lane] = (int8_t)__float2int_rn(val * id);
            if (lane == 0) K_cache_d[base_grp + warp] = __float2half(d);
        } else {
            float d = amax / 7.0f;
            float id = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
            int q = max(-7, min(7, __float2int_rn(val * id))) + 8;
            int q_hi = __shfl_down_sync(0xffffffff, q, 16);
            if (lane < 16) reinterpret_cast<uint8_t*>(K_cache_q)[(base_grp + warp) * 16 + lane] = (uint8_t)((q & 0xF) | ((q_hi & 0xF) << 4));
            if (lane == 0) K_cache_d[base_grp + warp] = __float2half(d);
        }
        return;
    }

    // V (NO v_norm in Qwen3.6!)
    {
        int vh = blk - n_head - n_kv;
        const float* src_v = V_raw + ((size_t)t * n_kv + vh) * head_dim;
        int n_grp = head_dim >> 5;
        size_t base_grp = ((size_t)slot * n_kv + vh) * n_grp;
        float val = src_v[tid];
        float amax = fabsf(val);
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        if (!kv_is_q4) {
            float d = amax / 127.0f;
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            V_cache_q[(base_grp + warp) * 32 + lane] = (int8_t)__float2int_rn(val * id);
            if (lane == 0) V_cache_d[base_grp + warp] = __float2half(d);
        } else {
            float d = amax / 7.0f;
            float id = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
            int q = max(-7, min(7, __float2int_rn(val * id))) + 8;
            int q_hi = __shfl_down_sync(0xffffffff, q, 16);
            if (lane < 16) reinterpret_cast<uint8_t*>(V_cache_q)[(base_grp + warp) * 16 + lane] = (uint8_t)((q & 0xF) | ((q_hi & 0xF) << 4));
            if (lane == 0) V_cache_d[base_grp + warp] = __float2half(d);
        }
    }
}

// Qwen3.6 Split-K FlashDecode Attention Pass 1 (attn_scale = 1/sqrt(head_dim)!)
#define QWEN_N_SPLITS 8
extern "C" __global__ void qwen35_flash_decode_p1(
    const float* __restrict__ Q,
    const int8_t* __restrict__ K_q, const half* __restrict__ K_d,
    const int8_t* __restrict__ V_q, const half* __restrict__ V_d,
    float* __restrict__ partial_out, float* __restrict__ partial_ml,
    const int* __restrict__ d_pos,
    int n_head, int n_kv, int head_dim, int ring_size, float attn_scale, int kv_is_q4
) {
    int qh = blockIdx.x, sp = blockIdx.y;
    if (qh >= n_head) return;
    int kv_h = qh / (n_head / n_kv);
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int pos = *d_pos;
    int min_ring = max(0, pos - ring_size + 1);
    int total_len = pos - min_ring + 1;
    int chunk = (total_len + QWEN_N_SPLITS - 1) / QWEN_N_SPLITS;
    int t_beg = min_ring + sp * chunk;
    int t_end = min(pos + 1, t_beg + chunk);

    float* p_ml = partial_ml + ((size_t)qh * QWEN_N_SPLITS + sp) * 2;
    if (t_beg >= t_end) { if (tid == 0) { p_ml[0] = -1e30f; p_ml[1] = 0.0f; } return; }

    int n_grp = head_dim >> 5; // 8 for head_dim=256
    __shared__ float s_q[256];
    __shared__ int8_t s_qq[256];
    __shared__ float s_qd[8];
    for (int i = tid; i < head_dim; i += 128) s_q[i] = Q[(size_t)qh * head_dim + i];
    __syncthreads();
    for (int g = warp; g < n_grp; g += 4) {
        float val = s_q[g * 32 + lane];
        float amax = fabsf(val);
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        float d = amax / 127.0f;
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        s_qq[g * 32 + lane] = (int8_t)__float2int_rn(val * id);
        if (lane == 0) s_qd[g] = d * attn_scale;
    }
    __syncthreads();

    const int* sqq_i32 = reinterpret_cast<const int*>(s_qq);
    float m_w = -1e30f, l_w = 0.0f;
    float acc[8] = {0,0,0,0,0,0,0,0};
    int k_grp = lane >> 2, k_pair = lane & 3;

    for (int t = t_beg + warp; t < t_end; t += 4) {
        int slot = t % ring_size;
        size_t base_grp = ((size_t)slot * n_kv + kv_h) * n_grp;
        float dot = 0.0f;
        if (!kv_is_q4) {
            const int* kq_i32 = reinterpret_cast<const int*>(K_q + base_grp * 32);
            int o = k_grp * 8 + k_pair * 2;
            int2 kv2 = __ldg(reinterpret_cast<const int2*>(kq_i32 + o));
            int dp = __dp4a(sqq_i32[o], kv2.x, 0);
            dp     = __dp4a(sqq_i32[o + 1], kv2.y, dp);
            dot = s_qd[k_grp] * __half2float(__ldg(K_d + base_grp + k_grp)) * (float)dp;
        } else {
            const uint32_t* kq_u32 = reinterpret_cast<const uint32_t*>(K_q + base_grp * 16);
            uint32_t pk = __ldg(kq_u32 + k_grp * 4 + k_pair);
            int qlo = (((int)(pk&0xf)-8)&0xff) | ((((int)((pk>>8)&0xf)-8)&0xff)<<8) | ((((int)((pk>>16)&0xf)-8)&0xff)<<16) | ((((int)((pk>>24)&0xf)-8)&0xff)<<24);
            int qhi = (((int)((pk>>4)&0xf)-8)&0xff) | ((((int)((pk>>12)&0xf)-8)&0xff)<<8) | ((((int)((pk>>20)&0xf)-8)&0xff)<<16) | ((((int)((pk>>28)&0xf)-8)&0xff)<<24);
            int dp = __dp4a(sqq_i32[k_grp * 8 + k_pair], qlo, 0);
            dp     = __dp4a(sqq_i32[k_grp * 8 + 4 + k_pair], qhi, dp);
            dot = s_qd[k_grp] * __half2float(__ldg(K_d + base_grp + k_grp)) * (float)dp;
        }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);

        float m_new = fmaxf(m_w, dot);
        float alpha = __expf(m_w - m_new);
        float beta  = __expf(dot - m_new);
        l_w = l_w * alpha + beta;
        m_w = m_new;
        if (!kv_is_q4) {
            for (int g = 0; g < n_grp; ++g) {
                float dv = __half2float(__ldg(V_d + base_grp + g)) * beta;
                acc[g] = fmaf(acc[g], alpha, dv * (float)__ldg(V_q + (base_grp + g) * 32 + lane));
            }
        } else {
            for (int g = 0; g < n_grp; ++g) {
                float dv = __half2float(__ldg(V_d + base_grp + g)) * beta;
                uint8_t pk = __ldg(reinterpret_cast<const uint8_t*>(V_q) + (base_grp + g) * 16 + (lane & 15));
                int qv = (lane < 16) ? ((int)(pk & 0xF) - 8) : ((int)(pk >> 4) - 8);
                acc[g] = fmaf(acc[g], alpha, dv * (float)qv);
            }
        }
    }
    __shared__ float s_m[4], s_l[4], s_acc[4][256];
    if (lane == 0) { s_m[warp] = m_w; s_l[warp] = l_w; }
    for (int g = 0; g < n_grp; ++g) s_acc[warp][g * 32 + lane] = acc[g];
    __syncthreads();
    float mg = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float w0 = (s_l[0]>0)?__expf(s_m[0]-mg):0, w1 = (s_l[1]>0)?__expf(s_m[1]-mg):0;
    float w2 = (s_l[2]>0)?__expf(s_m[2]-mg):0, w3 = (s_l[3]>0)?__expf(s_m[3]-mg):0;
    if (tid == 0) { p_ml[0] = mg; p_ml[1] = s_l[0]*w0 + s_l[1]*w1 + s_l[2]*w2 + s_l[3]*w3; }
    float* pout = partial_out + ((size_t)qh * QWEN_N_SPLITS + sp) * head_dim;
    for (int i = tid; i < head_dim; i += 128) pout[i] = s_acc[0][i]*w0 + s_acc[1][i]*w1 + s_acc[2][i]*w2 + s_acc[3][i]*w3;
}

// Pass 2: Merge splits + apply * sigmoid(gate) + quantize Q8_1 directly for W_o!
extern "C" __global__ void qwen35_flash_decode_p2_gated(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_ml,
    const float* __restrict__ G_gate, // [n_head, head_dim]
    block_q8_1_ex* __restrict__ out_q8,
    int n_head, int head_dim
) {
    int qh = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (qh >= n_head) return;
    const float* ml = partial_ml + (size_t)qh * QWEN_N_SPLITS * 2;
    float mg = -1e30f;
    for (int s = 0; s < QWEN_N_SPLITS; ++s) mg = fmaxf(mg, ml[s * 2]);
    float ws[QWEN_N_SPLITS], lg = 0.0f;
    for (int s = 0; s < QWEN_N_SPLITS; ++s) {
        ws[s] = (ml[s * 2 + 1] > 0.0f) ? __expf(ml[s * 2] - mg) : 0.0f;
        lg += ml[s * 2 + 1] * ws[s];
    }
    float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    const float* pbase = partial_out + (size_t)qh * QWEN_N_SPLITS * head_dim;
    int n_grp = head_dim >> 5;
    block_q8_1_ex* oq = out_q8 + (size_t)qh * n_grp;

    for (int g = warp; g < n_grp; g += 8) {
        int i = g * 32 + lane;
        float sum = 0.0f;
        #pragma unroll
        for (int s = 0; s < QWEN_N_SPLITS; ++s) {
            if (ws[s] > 0.0f) sum = fmaf(pbase[(size_t)s * head_dim + i], ws[s], sum);
        }
        float gv = G_gate[(size_t)qh * head_dim + i];
        float val = (sum * inv_l) * (1.0f / (1.0f + __expf(-gv)));
        float amax = fabsf(val), ssum = val;
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
            ssum += __shfl_xor_sync(0xffffffff, ssum, off);
        }
        float d = amax / 127.0f;
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        oq[g].qs[lane] = (int8_t)__float2int_rn(val * id);
        if (lane == 0) { oq[g].d = d; oq[g].s = ssum; }
    }
}

// Batched causal attention for Qwen3.6 Prefill -> outputs FP16 * sigmoid(gate) directly for W_o cuBLAS!
extern "C" __global__ void qwen35_flash_prefill_attn_gated(
    const float* __restrict__ Q,      // [B, n_head, head_dim]
    const float* __restrict__ G_gate, // [B, n_head, head_dim]
    const int8_t* __restrict__ K_q, const half* __restrict__ K_d,
    const int8_t* __restrict__ V_q, const half* __restrict__ V_d,
    half* __restrict__ out_f16,       // [B, n_head, head_dim]
    int pos_start, int B, int n_head, int n_kv, int head_dim, int ring_size, float attn_scale, int kv_is_q4
) {
    int qh = blockIdx.x, bt = blockIdx.y;
    if (qh >= n_head || bt >= B) return;
    int kv_h = qh / (n_head / n_kv);
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int pos = pos_start + bt;
    int min_ring = max(0, pos - ring_size + 1);
    int n_grp = head_dim >> 5;

    __shared__ float s_q[256];
    const float* qp = Q + ((size_t)bt * n_head + qh) * head_dim;
    s_q[tid] = qp[tid] * attn_scale;
    __syncthreads();

    float m_w = -1e30f, l_w = 0.0f;
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int t = min_ring + warp; t <= pos; t += 8) {
        int slot = t % ring_size;
        size_t base_grp = ((size_t)slot * n_kv + kv_h) * n_grp;
        float dot = 0.0f;
        if (!kv_is_q4) {
            for (int g = 0; g < n_grp; ++g) {
                float dk = __half2float(__ldg(K_d + base_grp + g));
                dot = fmaf(s_q[g * 32 + lane], (float)__ldg(K_q + (base_grp + g) * 32 + lane) * dk, dot);
            }
        } else {
            for (int g = 0; g < n_grp; ++g) {
                float dk = __half2float(__ldg(K_d + base_grp + g));
                uint8_t pk = __ldg(reinterpret_cast<const uint8_t*>(K_q) + (base_grp + g) * 16 + (lane & 15));
                int qv = (lane < 16) ? ((int)(pk & 0xF) - 8) : ((int)(pk >> 4) - 8);
                dot = fmaf(s_q[g * 32 + lane], (float)qv * dk, dot);
            }
        }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
        float m_new = fmaxf(m_w, dot);
        float alpha = __expf(m_w - m_new);
        float beta  = __expf(dot - m_new);
        l_w = l_w * alpha + beta;
        m_w = m_new;
        if (!kv_is_q4) {
            for (int g = 0; g < n_grp; ++g) {
                float dv = __half2float(__ldg(V_d + base_grp + g)) * beta;
                acc[g] = fmaf(acc[g], alpha, dv * (float)__ldg(V_q + (base_grp + g) * 32 + lane));
            }
        } else {
            for (int g = 0; g < n_grp; ++g) {
                float dv = __half2float(__ldg(V_d + base_grp + g)) * beta;
                uint8_t pk = __ldg(reinterpret_cast<const uint8_t*>(V_q) + (base_grp + g) * 16 + (lane & 15));
                int qv = (lane < 16) ? ((int)(pk & 0xF) - 8) : ((int)(pk >> 4) - 8);
                acc[g] = fmaf(acc[g], alpha, dv * (float)qv);
            }
        }
    }
    __shared__ float s_m[8], s_l[8], s_acc[8][256];
    if (lane == 0) { s_m[warp] = m_w; s_l[warp] = l_w; }
    for (int g = 0; g < n_grp; ++g) s_acc[warp][g * 32 + lane] = acc[g];
    __syncthreads();
    float mg = -1e30f;
    for (int w = 0; w < 8; ++w) mg = fmaxf(mg, s_m[w]);
    float lg = 0.0f, ws[8];
    for (int w = 0; w < 8; ++w) { ws[w] = (s_l[w]>0)?__expf(s_m[w]-mg):0; lg += s_l[w]*ws[w]; }
    float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    float sum = 0.0f;
    for (int w = 0; w < 8; ++w) sum = fmaf(s_acc[w][tid], ws[w], sum);
    float gv = G_gate[((size_t)bt * n_head + qh) * head_dim + tid];
    out_f16[((size_t)bt * n_head + qh) * head_dim + tid] = __float2half((sum * inv_l) * (1.0f / (1.0f + __expf(-gv))));
}
)CUDA";

} // namespace yoke
