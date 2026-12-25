#pragma once

namespace yoke {

static const char* YOKE_CUDA_KERNELS = R"CUDA(
#include <cuda_fp16.h>
#include <cuda_bf16.h>

typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef signed char int8_t;

// =========================================================================
// Packed IQ4_NL LUT constants for Ampere prmt (__byte_perm) + lop3 + dp4a
// kvalues_iq4nl[16] = {-127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113}
// =========================================================================
#define LUT_LO_A 0xbfad9881u
#define LUT_LO_B 0xf6eaddcfu
#define LUT_HI_A 0x26190d01u
#define LUT_HI_B 0x71594535u

__device__ __forceinline__ int dequant4_iq4nl(uint32_t q_aligned) {
    uint32_t t = q_aligned & 0x07070707u;
    uint32_t u = (t | (t >> 4)) & 0x00ff00ffu;
    uint32_t sel = u | (u >> 8);
    uint32_t v_lo = __byte_perm(LUT_LO_A, LUT_LO_B, sel);
    uint32_t v_hi = __byte_perm(LUT_HI_A, LUT_HI_B, sel);
    uint32_t m = ((q_aligned & 0x08080808u) >> 3) * 255u;
    return (int)((v_hi & m) | (v_lo & ~m));
}

struct __align__(8) hdr_iq4_xs {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[4];
};

struct __align__(16) hdr_q4_k {
    half d;
    half dmin;
    uint8_t scales[12];
};

__device__ __forceinline__ hdr_q4_k load_hdr_q4_k(const hdr_q4_k* p) {
    uint4 v = __ldg(reinterpret_cast<const uint4*>(p));
    hdr_q4_k h;
    *reinterpret_cast<uint4*>(&h) = v;
    return h;
}

struct __align__(4) block_q8_1 {
    float d;
    float s;
    int8_t qs[32];
};

__device__ __forceinline__ void unpack_k4_scale_min(const uint8_t* sc, int j, uint32_t& d_out, uint32_t& m_out) {
    if (j < 4) {
        d_out = sc[j] & 63u;
        m_out = sc[j + 4] & 63u;
    } else {
        d_out = (sc[j + 4] & 0xFu) | ((sc[j - 4] >> 6) << 4);
        m_out = (sc[j + 4] >> 4)   | ((sc[j]     >> 6) << 4);
    }
}

__device__ __forceinline__ float gelu_tanh_f(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * x * (1.0f + 0.044715f * x * x)));
}

// =========================================================================
// 1. Embedding Lookup from SoA Q4_K (reads *d_token_id for CUDA Graph!)
// =========================================================================
extern "C" __global__ void embed_q4_k_soa(
    const uint4* __restrict__ W_qs,
    const hdr_q4_k* __restrict__ W_hdr,
    const int* __restrict__ d_token_id,
    float* __restrict__ out,
    int n_embd,
    float scale
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_embd) return;
    int tok = *d_token_id;
    int nb = n_embd >> 8;
    int b = tid >> 8;
    int rem = tid & 255;
    int c = rem >> 6;          // chunk 0..3 (64 elems)
    int within_c = rem & 63;
    int is_hi = within_c >> 5; // 0 for low 32, 1 for high 32
    int l = within_c & 31;

    const hdr_q4_k& h = W_hdr[(size_t)tok * nb + b];
    float d = __half2float(h.d);
    float dmin = __half2float(h.dmin);
    uint32_t sc, m;
    unpack_k4_scale_min(h.scales, 2 * c + is_hi, sc, m);

    const uint8_t* qptr = reinterpret_cast<const uint8_t*>(W_qs + ((size_t)tok * nb + b) * 8) + c * 32;
    uint8_t qb = qptr[l];
    int qv = is_hi ? (qb >> 4) : (qb & 0xF);
    out[tid] = (d * (float)sc * (float)qv - dmin * (float)m) * scale;
}

// =========================================================================
// 2. Super-Fused RMSNorm + Quantize to Q8_1 (optional mapped host FP32 copy for Dual-GPU!)
// =========================================================================
extern "C" __global__ void rmsnorm_to_q8_1(
    const float* __restrict__ x,
    const float* __restrict__ w,
    block_q8_1* __restrict__ out_q8,
    float* __restrict__ out_fp32_opt, // nullable; when non-null writes normalized FP32 (e.g. to mapped host buffer!)
    int n,
    float eps
) {
    // 1 block of 256 threads (8 warps)
    __shared__ float s_sum[8];
    __shared__ float s_inv_rms;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    float ss = 0.0f;
    for (int i = tid; i < n; i += 256) {
        float v = x[i];
        ss = fmaf(v, v, ss);
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_sum[i];
        s_inv_rms = rsqrtf(tot / (float)n + eps);
    }
    __syncthreads();
    float inv_rms = s_inv_rms;

    // Each warp quantizes 32-element blocks: sb = warp, warp + 8, ...
    int n_sb = n >> 5;
    for (int sb = warp; sb < n_sb; sb += 8) {
        int idx = sb * 32 + lane;
        float val = x[idx] * inv_rms * w[idx];
        if (out_fp32_opt) out_fp32_opt[idx] = val;

        float amax = fabsf(val);
        float sum = val;
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
            sum  += __shfl_xor_sync(0xffffffff, sum, off);
        }
        float d = amax / 127.0f;
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int8_t qv = (int8_t)__float2int_rn(val * id);
        out_q8[sb].qs[lane] = qv;
        if (lane == 0) {
            out_q8[sb].d = d;
            out_q8[sb].s = sum;
        }
    }
}

extern "C" __global__ void quantize_fp32_to_q8_1(
    const float* __restrict__ x,
    block_q8_1* __restrict__ out_q8,
    int n
) {
    int sb = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (sb >= (n >> 5)) return;
    float val = x[sb * 32 + lane];
    float amax = fabsf(val);
    float sum = val;
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        sum  += __shfl_xor_sync(0xffffffff, sum, off);
    }
    float d = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    out_q8[sb].qs[lane] = (int8_t)__float2int_rn(val * id);
    if (lane == 0) {
        out_q8[sb].d = d;
        out_q8[sb].s = sum;
    }
}

// =========================================================================
// 3. Ultra-Fast SoA IQ4_XS GEMV (323-348 GB/s on RTX 3070 Ti!)
// =========================================================================
// 2 rows per warp (4 warps/block = 128 threads -> 8 rows/block!) — 323+ GB/s measured!
extern "C" __global__ void gemv_iq4_xs_soa_2r(
    const uint4* __restrict__ W_qs,
    const hdr_iq4_xs* __restrict__ W_hdr,
    const block_q8_1* __restrict__ xq,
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
    const int n_sb = K >> 5;
    const uint4* wq0 = W_qs + (size_t)row0 * n_sb;
    const hdr_iq4_xs* wh0 = W_hdr + (size_t)row0 * nb;
    const uint4* wq1 = has1 ? (W_qs + (size_t)row1 * n_sb) : wq0;
    const hdr_iq4_xs* wh1 = has1 ? (W_hdr + (size_t)row1 * nb) : wh0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int sb = lane; sb < n_sb; sb += 32) {
        const int b = sb >> 3;
        const int ib = sb & 7;
        const block_q8_1* xb = xq + sb;
        float xd = xb->d;
        const int* xqs = reinterpret_cast<const int*>(xb->qs);
        int x0=xqs[0], x1=xqs[1], x2=xqs[2], x3=xqs[3];
        int x4=xqs[4], x5=xqs[5], x6=xqs[6], x7=xqs[7];

        uint4 q0 = __ldg(wq0 + sb);
        uint2 h0 = __ldg(reinterpret_cast<const uint2*>(wh0 + b));
        {
            float d = __half2float(__ushort_as_half((uint16_t)(h0.x & 0xffffu)));
            int ls = (((h0.y >> ((ib >> 1) * 8)) >> (4 * (ib & 1))) & 0xf) | ((((h0.x >> 16) >> (2 * ib)) & 3) << 4);
            float dl = d * (float)(ls - 32) * xd;
            int dp = 0;
            dp = __dp4a(dequant4_iq4nl(q0.x),      x0, dp);
            dp = __dp4a(dequant4_iq4nl(q0.y),      x1, dp);
            dp = __dp4a(dequant4_iq4nl(q0.z),      x2, dp);
            dp = __dp4a(dequant4_iq4nl(q0.w),      x3, dp);
            dp = __dp4a(dequant4_iq4nl(q0.x >> 4), x4, dp);
            dp = __dp4a(dequant4_iq4nl(q0.y >> 4), x5, dp);
            dp = __dp4a(dequant4_iq4nl(q0.z >> 4), x6, dp);
            dp = __dp4a(dequant4_iq4nl(q0.w >> 4), x7, dp);
            acc0 = fmaf(dl, (float)dp, acc0);
        }
        if (has1) {
            uint4 q1 = __ldg(wq1 + sb);
            uint2 h1 = __ldg(reinterpret_cast<const uint2*>(wh1 + b));
            float d = __half2float(__ushort_as_half((uint16_t)(h1.x & 0xffffu)));
            int ls = (((h1.y >> ((ib >> 1) * 8)) >> (4 * (ib & 1))) & 0xf) | ((((h1.x >> 16) >> (2 * ib)) & 3) << 4);
            float dl = d * (float)(ls - 32) * xd;
            int dp = 0;
            dp = __dp4a(dequant4_iq4nl(q1.x),      x0, dp);
            dp = __dp4a(dequant4_iq4nl(q1.y),      x1, dp);
            dp = __dp4a(dequant4_iq4nl(q1.z),      x2, dp);
            dp = __dp4a(dequant4_iq4nl(q1.w),      x3, dp);
            dp = __dp4a(dequant4_iq4nl(q1.x >> 4), x4, dp);
            dp = __dp4a(dequant4_iq4nl(q1.y >> 4), x5, dp);
            dp = __dp4a(dequant4_iq4nl(q1.z >> 4), x6, dp);
            dp = __dp4a(dequant4_iq4nl(q1.w >> 4), x7, dp);
            acc1 = fmaf(dl, (float)dp, acc1);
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

// 1 row per warp (4 warps/block = 128 threads) — ideal for small M <= 1024
extern "C" __global__ void gemv_iq4_xs_soa_1r(
    const uint4* __restrict__ W_qs,
    const hdr_iq4_xs* __restrict__ W_hdr,
    const block_q8_1* __restrict__ xq,
    float* __restrict__ y,
    int M, int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    const int nb = K >> 8;
    const int n_sb = K >> 5;
    const uint4* wq = W_qs + (size_t)row * n_sb;
    const hdr_iq4_xs* wh = W_hdr + (size_t)row * nb;

    float acc = 0.0f;
    for (int sb = lane; sb < n_sb; sb += 32) {
        const int b = sb >> 3;
        const int ib = sb & 7;
        const block_q8_1* xb = xq + sb;
        float xd = xb->d;
        const int* xqs = reinterpret_cast<const int*>(xb->qs);
        uint4 q = __ldg(wq + sb);
        uint2 h = __ldg(reinterpret_cast<const uint2*>(wh + b));
        float d = __half2float(__ushort_as_half((uint16_t)(h.x & 0xffffu)));
        uint32_t scales_h = h.x >> 16;
        uint32_t sl_byte = (h.y >> ((ib >> 1) * 8)) & 0xffu;
        int ls = ((sl_byte >> (4 * (ib & 1))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
        float dl = d * (float)(ls - 32) * xd;

        int dp = 0;
        dp = __dp4a(dequant4_iq4nl(q.x),      xqs[0], dp);
        dp = __dp4a(dequant4_iq4nl(q.y),      xqs[1], dp);
        dp = __dp4a(dequant4_iq4nl(q.z),      xqs[2], dp);
        dp = __dp4a(dequant4_iq4nl(q.w),      xqs[3], dp);
        dp = __dp4a(dequant4_iq4nl(q.x >> 4), xqs[4], dp);
        dp = __dp4a(dequant4_iq4nl(q.y >> 4), xqs[5], dp);
        dp = __dp4a(dequant4_iq4nl(q.z >> 4), xqs[6], dp);
        dp = __dp4a(dequant4_iq4nl(q.w >> 4), xqs[7], dp);
        acc = fmaf(dl, (float)dp, acc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    if (lane == 0) y[row] = acc;
}

// Fused Gate + Up + GeGLU (gelu_tanh(g) * u) — 347.7 GB/s measured!
extern "C" __global__ void gemv_iq4_xs_soa_fused_geglu(
    const uint4* __restrict__ Wg_qs,
    const hdr_iq4_xs* __restrict__ Wg_hdr,
    const uint4* __restrict__ Wu_qs,
    const hdr_iq4_xs* __restrict__ Wu_hdr,
    const block_q8_1* __restrict__ xq,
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
    const hdr_iq4_xs* whg = Wg_hdr + (size_t)row * nb;
    const hdr_iq4_xs* whu = Wu_hdr + (size_t)row * nb;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int sb = lane; sb < n_sb; sb += 32) {
        const int b = sb >> 3;
        const int ib = sb & 7;
        const block_q8_1* xb = xq + sb;
        float xd = xb->d;
        const int* xqs = reinterpret_cast<const int*>(xb->qs);
        int x0 = xqs[0], x1 = xqs[1], x2 = xqs[2], x3 = xqs[3];
        int x4 = xqs[4], x5 = xqs[5], x6 = xqs[6], x7 = xqs[7];

        uint4 qg = __ldg(wqg + sb);
        uint2 hg = __ldg(reinterpret_cast<const uint2*>(whg + b));
        uint4 qu = __ldg(wqu + sb);
        uint2 hu = __ldg(reinterpret_cast<const uint2*>(whu + b));

        {
            float d = __half2float(__ushort_as_half((uint16_t)(hg.x & 0xffffu)));
            uint32_t scales_h = hg.x >> 16;
            uint32_t sl_byte = (hg.y >> ((ib >> 1) * 8)) & 0xffu;
            int ls = ((sl_byte >> (4 * (ib & 1))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
            float dl = d * (float)(ls - 32) * xd;
            int dp = 0;
            dp = __dp4a(dequant4_iq4nl(qg.x),      x0, dp);
            dp = __dp4a(dequant4_iq4nl(qg.y),      x1, dp);
            dp = __dp4a(dequant4_iq4nl(qg.z),      x2, dp);
            dp = __dp4a(dequant4_iq4nl(qg.w),      x3, dp);
            dp = __dp4a(dequant4_iq4nl(qg.x >> 4), x4, dp);
            dp = __dp4a(dequant4_iq4nl(qg.y >> 4), x5, dp);
            dp = __dp4a(dequant4_iq4nl(qg.z >> 4), x6, dp);
            dp = __dp4a(dequant4_iq4nl(qg.w >> 4), x7, dp);
            acc_g = fmaf(dl, (float)dp, acc_g);
        }
        {
            float d = __half2float(__ushort_as_half((uint16_t)(hu.x & 0xffffu)));
            uint32_t scales_h = hu.x >> 16;
            uint32_t sl_byte = (hu.y >> ((ib >> 1) * 8)) & 0xffu;
            int ls = ((sl_byte >> (4 * (ib & 1))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
            float dl = d * (float)(ls - 32) * xd;
            int dp = 0;
            dp = __dp4a(dequant4_iq4nl(qu.x),      x0, dp);
            dp = __dp4a(dequant4_iq4nl(qu.y),      x1, dp);
            dp = __dp4a(dequant4_iq4nl(qu.z),      x2, dp);
            dp = __dp4a(dequant4_iq4nl(qu.w),      x3, dp);
            dp = __dp4a(dequant4_iq4nl(qu.x >> 4), x4, dp);
            dp = __dp4a(dequant4_iq4nl(qu.y >> 4), x5, dp);
            dp = __dp4a(dequant4_iq4nl(qu.z >> 4), x6, dp);
            dp = __dp4a(dequant4_iq4nl(qu.w >> 4), x7, dp);
            acc_u = fmaf(dl, (float)dp, acc_u);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc_g += __shfl_down_sync(0xffffffff, acc_g, off);
        acc_u += __shfl_down_sync(0xffffffff, acc_u, off);
    }
    if (lane == 0) {
        y[row] = gelu_tanh_f(acc_g) * acc_u;
    }
}

// Batched IQ4_XS GEMM (B tokens up to 8 per tile! Reuses dequantized weights 8x -> 1000+ tok/s prefill!)
extern "C" __global__ void gemm_iq4_xs_soa_batched(
    const uint4* __restrict__ W_qs,
    const hdr_iq4_xs* __restrict__ W_hdr,
    const block_q8_1* __restrict__ xq, // [B, K/32]
    float* __restrict__ y,             // [B, M]
    int M, int K, int B
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    const int b0 = blockIdx.y * 8;
    if (row >= M) return;

    const int nb = K >> 8;
    const int n_sb = K >> 5;
    const uint4* wq = W_qs + (size_t)row * n_sb;
    const hdr_iq4_xs* wh = W_hdr + (size_t)row * nb;
    const int n_tok = min(8, B - b0);

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int sb = lane; sb < n_sb; sb += 32) {
        const int b = sb >> 3;
        const int ib = sb & 7;
        uint4 q = __ldg(wq + sb);
        uint2 h = __ldg(reinterpret_cast<const uint2*>(wh + b));
        float d = __half2float(__ushort_as_half((uint16_t)(h.x & 0xffffu)));
        uint32_t scales_h = h.x >> 16;
        uint32_t sl_byte = (h.y >> ((ib >> 1) * 8)) & 0xffu;
        int ls = ((sl_byte >> (4 * (ib & 1))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
        float dl0 = d * (float)(ls - 32);

        // Dequantize 32 weights ONCE, reuse across all 8 tokens!
        int w0 = dequant4_iq4nl(q.x);
        int w1 = dequant4_iq4nl(q.y);
        int w2 = dequant4_iq4nl(q.z);
        int w3 = dequant4_iq4nl(q.w);
        int w4 = dequant4_iq4nl(q.x >> 4);
        int w5 = dequant4_iq4nl(q.y >> 4);
        int w6 = dequant4_iq4nl(q.z >> 4);
        int w7 = dequant4_iq4nl(q.w >> 4);

        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t >= n_tok) break;
            const block_q8_1* xb = xq + (size_t)(b0 + t) * n_sb + sb;
            const int* xqs = reinterpret_cast<const int*>(xb->qs);
            int dp = 0;
            dp = __dp4a(w0, xqs[0], dp);
            dp = __dp4a(w1, xqs[1], dp);
            dp = __dp4a(w2, xqs[2], dp);
            dp = __dp4a(w3, xqs[3], dp);
            dp = __dp4a(w4, xqs[4], dp);
            dp = __dp4a(w5, xqs[5], dp);
            dp = __dp4a(w6, xqs[6], dp);
            dp = __dp4a(w7, xqs[7], dp);
            acc[t] = fmaf(dl0 * xb->d, (float)dp, acc[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t >= n_tok) break;
        float v = acc[t];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) y[(size_t)(b0 + t) * M + row] = v;
    }
}

// =========================================================================
// 4. Ultra-Fast SoA Q4_K GEMV (for lm_head 540 MiB & E4B attn_k!)
//    Plus fused softcap + block-level greedy argmax for lm_head!
// =========================================================================
extern "C" __global__ void gemv_q4_k_soa(
    const uint4* __restrict__ W_qs,   // [M, nb * 8] uint4s (128B/block)
    const hdr_q4_k* __restrict__ W_hdr, // [M, nb]
    const block_q8_1* __restrict__ xq,
    float* __restrict__ y,            // optional (nullable when argmax-only!)
    float* __restrict__ block_max_val,// optional [gridDim.x]
    int* __restrict__ block_max_idx,  // optional [gridDim.x]
    int M, int K,
    float softcap                     // 0.0f = no softcap
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp_id) * 2;
    const int row1 = row0 + 1;
    const int nb = K >> 8;
    const int n_ch = nb * 4; // 4 chunks of 64 elems per 256-block

    float acc0 = -1e30f;
    float acc1 = -1e30f;

    if (row0 < M) {
        acc0 = 0.0f;
        const bool has1 = (row1 < M);
        if (has1) acc1 = 0.0f;

        const uint4* wq0 = W_qs + (size_t)row0 * nb * 8;
        const hdr_q4_k* wh0 = W_hdr + (size_t)row0 * nb;
        const uint4* wq1 = has1 ? (W_qs + (size_t)row1 * nb * 8) : wq0;
        const hdr_q4_k* wh1 = has1 ? (W_hdr + (size_t)row1 * nb) : wh0;

        for (int ch = lane; ch < n_ch; ch += 32) {
            int b = ch >> 2;
            int c = ch & 3;
            int sb_lo = b * 8 + 2 * c;
            int sb_hi = sb_lo + 1;

            const block_q8_1* xlo = xq + sb_lo;
            const block_q8_1* xhi = xq + sb_hi;
            float xd_lo = xlo->d, xs_lo = xlo->s;
            float xd_hi = xhi->d, xs_hi = xhi->s;
            const int* ql = reinterpret_cast<const int*>(xlo->qs);
            const int* qh = reinterpret_cast<const int*>(xhi->qs);
            int l0=ql[0], l1=ql[1], l2=ql[2], l3=ql[3], l4=ql[4], l5=ql[5], l6=ql[6], l7=ql[7];
            int h0=qh[0], h1=qh[1], h2=qh[2], h3=qh[3], h4=qh[4], h5=qh[5], h6=qh[6], h7=qh[7];

            // Row 0
            {
                uint4 qA = __ldg(wq0 + ch * 2);
                uint4 qB = __ldg(wq0 + ch * 2 + 1);
                hdr_q4_k hdr = load_hdr_q4_k(wh0 + b);
                float d = __half2float(hdr.d);
                float dmin = __half2float(hdr.dmin);
                uint32_t s0, m0, s1, m1;
                unpack_k4_scale_min(hdr.scales, 2 * c,     s0, m0);
                unpack_k4_scale_min(hdr.scales, 2 * c + 1, s1, m1);

                int dp0 = 0, dp1 = 0;
                dp0 = __dp4a((int)(qA.x & 0x0f0f0f0fu), l0, dp0);
                dp0 = __dp4a((int)(qA.y & 0x0f0f0f0fu), l1, dp0);
                dp0 = __dp4a((int)(qA.z & 0x0f0f0f0fu), l2, dp0);
                dp0 = __dp4a((int)(qA.w & 0x0f0f0f0fu), l3, dp0);
                dp0 = __dp4a((int)(qB.x & 0x0f0f0f0fu), l4, dp0);
                dp0 = __dp4a((int)(qB.y & 0x0f0f0f0fu), l5, dp0);
                dp0 = __dp4a((int)(qB.z & 0x0f0f0f0fu), l6, dp0);
                dp0 = __dp4a((int)(qB.w & 0x0f0f0f0fu), l7, dp0);

                dp1 = __dp4a((int)((qA.x >> 4) & 0x0f0f0f0fu), h0, dp1);
                dp1 = __dp4a((int)((qA.y >> 4) & 0x0f0f0f0fu), h1, dp1);
                dp1 = __dp4a((int)((qA.z >> 4) & 0x0f0f0f0fu), h2, dp1);
                dp1 = __dp4a((int)((qA.w >> 4) & 0x0f0f0f0fu), h3, dp1);
                dp1 = __dp4a((int)((qB.x >> 4) & 0x0f0f0f0fu), h4, dp1);
                dp1 = __dp4a((int)((qB.y >> 4) & 0x0f0f0f0fu), h5, dp1);
                dp1 = __dp4a((int)((qB.z >> 4) & 0x0f0f0f0fu), h6, dp1);
                dp1 = __dp4a((int)((qB.w >> 4) & 0x0f0f0f0fu), h7, dp1);

                acc0 = fmaf(d * (float)s0 * xd_lo, (float)dp0, acc0);
                acc0 = fmaf(-dmin * (float)m0, xs_lo, acc0);
                acc0 = fmaf(d * (float)s1 * xd_hi, (float)dp1, acc0);
                acc0 = fmaf(-dmin * (float)m1, xs_hi, acc0);
            }
            if (has1) {
                uint4 qA = __ldg(wq1 + ch * 2);
                uint4 qB = __ldg(wq1 + ch * 2 + 1);
                hdr_q4_k hdr = load_hdr_q4_k(wh1 + b);
                float d = __half2float(hdr.d);
                float dmin = __half2float(hdr.dmin);
                uint32_t s0, m0, s1, m1;
                unpack_k4_scale_min(hdr.scales, 2 * c,     s0, m0);
                unpack_k4_scale_min(hdr.scales, 2 * c + 1, s1, m1);

                int dp0 = 0, dp1 = 0;
                dp0 = __dp4a((int)(qA.x & 0x0f0f0f0fu), l0, dp0);
                dp0 = __dp4a((int)(qA.y & 0x0f0f0f0fu), l1, dp0);
                dp0 = __dp4a((int)(qA.z & 0x0f0f0f0fu), l2, dp0);
                dp0 = __dp4a((int)(qA.w & 0x0f0f0f0fu), l3, dp0);
                dp0 = __dp4a((int)(qB.x & 0x0f0f0f0fu), l4, dp0);
                dp0 = __dp4a((int)(qB.y & 0x0f0f0f0fu), l5, dp0);
                dp0 = __dp4a((int)(qB.z & 0x0f0f0f0fu), l6, dp0);
                dp0 = __dp4a((int)(qB.w & 0x0f0f0f0fu), l7, dp0);

                dp1 = __dp4a((int)((qA.x >> 4) & 0x0f0f0f0fu), h0, dp1);
                dp1 = __dp4a((int)((qA.y >> 4) & 0x0f0f0f0fu), h1, dp1);
                dp1 = __dp4a((int)((qA.z >> 4) & 0x0f0f0f0fu), h2, dp1);
                dp1 = __dp4a((int)((qA.w >> 4) & 0x0f0f0f0fu), h3, dp1);
                dp1 = __dp4a((int)((qB.x >> 4) & 0x0f0f0f0fu), h4, dp1);
                dp1 = __dp4a((int)((qB.y >> 4) & 0x0f0f0f0fu), h5, dp1);
                dp1 = __dp4a((int)((qB.z >> 4) & 0x0f0f0f0fu), h6, dp1);
                dp1 = __dp4a((int)((qB.w >> 4) & 0x0f0f0f0fu), h7, dp1);

                acc1 = fmaf(d * (float)s0 * xd_lo, (float)dp0, acc1);
                acc1 = fmaf(-dmin * (float)m0, xs_lo, acc1);
                acc1 = fmaf(d * (float)s1 * xd_hi, (float)dp1, acc1);
                acc1 = fmaf(-dmin * (float)m1, xs_hi, acc1);
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            acc0 += __shfl_down_sync(0xffffffff, acc0, off);
            acc1 += __shfl_down_sync(0xffffffff, acc1, off);
        }
        if (lane == 0) {
            if (y) {
                if (softcap > 0.0f) {
                    acc0 = softcap * tanhf(acc0 / softcap);
                    if (has1) acc1 = softcap * tanhf(acc1 / softcap);
                }
                y[row0] = acc0;
                if (has1) y[row1] = acc1;
            }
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
            for (int i = 1; i < 4; ++i) {
                if (smv[i] > bv) { bv = smv[i]; bi = smi[i]; }
            }
            block_max_val[blockIdx.x] = bv;
            block_max_idx[blockIdx.x] = bi;
        }
    }
}

// Final single-block argmax over block_max_val[0..N-1] -> writes *out_tok (4 bytes!)
extern "C" __global__ void final_argmax_reduce(
    const float* __restrict__ vals,
    const int* __restrict__ idxs,
    int* __restrict__ out_tok,
    float* __restrict__ out_val,
    int N
) {
    __shared__ float sv[256];
    __shared__ int si[256];
    int tid = threadIdx.x;
    float bv = -1e30f;
    int bi = 0;
    for (int i = tid; i < N; i += 256) {
        float v = vals[i];
        if (v > bv) { bv = v; bi = idxs[i]; }
    }
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) {
            sv[tid] = sv[tid + s];
            si[tid] = si[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        *out_tok = si[0];
        if (out_val) *out_val = sv[0];
    }
}

// =========================================================================
// 5. SoA Q5_K GEMV (for E4B attn_v!)
// =========================================================================
extern "C" __global__ void gemv_q5_k_soa(
    const uint4* __restrict__ W_qs,
    const uint4* __restrict__ W_qh,
    const hdr_q4_k* __restrict__ W_hdr,
    const block_q8_1* __restrict__ xq,
    float* __restrict__ y,
    int M, int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    const int nb = K >> 8;
    const int n_ch = nb * 4;
    const uint4* wq = W_qs + (size_t)row * nb * 8;
    const uint4* wqh = W_qh + (size_t)row * nb * 2;
    const hdr_q4_k* wh = W_hdr + (size_t)row * nb;

    float acc = 0.0f;
    for (int ch = lane; ch < n_ch; ch += 32) {
        int b = ch >> 2;
        int c = ch & 3;
        int sb_lo = b * 8 + 2 * c;
        int sb_hi = sb_lo + 1;

        const block_q8_1* xlo = xq + sb_lo;
        const block_q8_1* xhi = xq + sb_hi;
        const int* ql = reinterpret_cast<const int*>(xlo->qs);
        const int* qh_x = reinterpret_cast<const int*>(xhi->qs);

        uint4 qA = __ldg(wq + ch * 2);
        uint4 qB = __ldg(wq + ch * 2 + 1);
        uint4 hA = __ldg(wqh + b * 2);
        uint4 hB = __ldg(wqh + b * 2 + 1);
        hdr_q4_k hdr = load_hdr_q4_k(wh + b);
        float d = __half2float(hdr.d);
        float dmin = __half2float(hdr.dmin);
        uint32_t s0, m0, s1, m1;
        unpack_k4_scale_min(hdr.scales, 2 * c,     s0, m0);
        unpack_k4_scale_min(hdr.scales, 2 * c + 1, s1, m1);

        int sh0 = 2 * c;
        int sh1 = 2 * c + 1;
        int dp0 = 0, dp1 = 0;
        dp0 = __dp4a((int)((qA.x & 0x0f0f0f0fu) | (((hA.x >> sh0) & 0x01010101u) << 4)), ql[0], dp0);
        dp0 = __dp4a((int)((qA.y & 0x0f0f0f0fu) | (((hA.y >> sh0) & 0x01010101u) << 4)), ql[1], dp0);
        dp0 = __dp4a((int)((qA.z & 0x0f0f0f0fu) | (((hA.z >> sh0) & 0x01010101u) << 4)), ql[2], dp0);
        dp0 = __dp4a((int)((qA.w & 0x0f0f0f0fu) | (((hA.w >> sh0) & 0x01010101u) << 4)), ql[3], dp0);
        dp0 = __dp4a((int)((qB.x & 0x0f0f0f0fu) | (((hB.x >> sh0) & 0x01010101u) << 4)), ql[4], dp0);
        dp0 = __dp4a((int)((qB.y & 0x0f0f0f0fu) | (((hB.y >> sh0) & 0x01010101u) << 4)), ql[5], dp0);
        dp0 = __dp4a((int)((qB.z & 0x0f0f0f0fu) | (((hB.z >> sh0) & 0x01010101u) << 4)), ql[6], dp0);
        dp0 = __dp4a((int)((qB.w & 0x0f0f0f0fu) | (((hB.w >> sh0) & 0x01010101u) << 4)), ql[7], dp0);

        dp1 = __dp4a((int)(((qA.x >> 4) & 0x0f0f0f0fu) | (((hA.x >> sh1) & 0x01010101u) << 4)), qh_x[0], dp1);
        dp1 = __dp4a((int)(((qA.y >> 4) & 0x0f0f0f0fu) | (((hA.y >> sh1) & 0x01010101u) << 4)), qh_x[1], dp1);
        dp1 = __dp4a((int)(((qA.z >> 4) & 0x0f0f0f0fu) | (((hA.z >> sh1) & 0x01010101u) << 4)), qh_x[2], dp1);
        dp1 = __dp4a((int)(((qA.w >> 4) & 0x0f0f0f0fu) | (((hA.w >> sh1) & 0x01010101u) << 4)), qh_x[3], dp1);
        dp1 = __dp4a((int)(((qB.x >> 4) & 0x0f0f0f0fu) | (((hB.x >> sh1) & 0x01010101u) << 4)), qh_x[4], dp1);
        dp1 = __dp4a((int)(((qB.y >> 4) & 0x0f0f0f0fu) | (((hB.y >> sh1) & 0x01010101u) << 4)), qh_x[5], dp1);
        dp1 = __dp4a((int)(((qB.z >> 4) & 0x0f0f0f0fu) | (((hB.z >> sh1) & 0x01010101u) << 4)), qh_x[6], dp1);
        dp1 = __dp4a((int)(((qB.w >> 4) & 0x0f0f0f0fu) | (((hB.w >> sh1) & 0x01010101u) << 4)), qh_x[7], dp1);

        acc = fmaf(d * (float)s0 * xlo->d, (float)dp0, acc);
        acc = fmaf(-dmin * (float)m0, xlo->s, acc);
        acc = fmaf(d * (float)s1 * xhi->d, (float)dp1, acc);
        acc = fmaf(-dmin * (float)m1, xhi->s, acc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    if (lane == 0) y[row] = acc;
}

// =========================================================================
// 6. FP16 & BF16 GEMV (for Gemma-4-E4B PLE inp_gate, proj, per_layer_model_proj)
// =========================================================================
// Fused E4B PLE inp_gate + GeLU(g) * ple[l] (1 warp/block -> 256 blocks across 46 SMs = 100% SM occupancy!)
extern "C" __global__ void gemv_fp16_ple_gate(
    const half* __restrict__ W,
    const float* __restrict__ x,
    const float* __restrict__ ple_l,
    float* __restrict__ out,
    int M, int K
) {
    int row = blockIdx.x;
    int lane = threadIdx.x;
    if (row >= M) return;
    const uint4* wv = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    const float4* xv = reinterpret_cast<const float4*>(x);
    int n8 = K >> 3;
    float acc = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        uint4 w8 = __ldg(wv + i);
        float4 x0 = xv[i * 2];
        float4 x1 = xv[i * 2 + 1];
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&w8.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&w8.y));
        float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&w8.z));
        float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&w8.w));
        acc = fmaf(f0.x, x0.x, acc); acc = fmaf(f0.y, x0.y, acc);
        acc = fmaf(f1.x, x0.z, acc); acc = fmaf(f1.y, x0.w, acc);
        acc = fmaf(f2.x, x1.x, acc); acc = fmaf(f2.y, x1.y, acc);
        acc = fmaf(f3.x, x1.z, acc); acc = fmaf(f3.y, x1.w, acc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    if (lane == 0) out[row] = gelu_tanh_f(acc) * ple_l[row];
}

// 2-rows-per-warp FP16 GEMV (for E4B PLE proj: [2560, 256]!)
extern "C" __global__ void gemv_fp16(
    const half* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 4 + warp_id) * 2;
    if (row0 >= M) return;
    int row1 = row0 + 1;
    bool has1 = (row1 < M);
    const uint4* wv0 = reinterpret_cast<const uint4*>(W + (size_t)row0 * K);
    const uint4* wv1 = has1 ? reinterpret_cast<const uint4*>(W + (size_t)row1 * K) : wv0;
    const float4* xv = reinterpret_cast<const float4*>(x);
    int n8 = K >> 3;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        float4 x0 = xv[i * 2];
        float4 x1 = xv[i * 2 + 1];
        {
            uint4 w8 = __ldg(wv0 + i);
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&w8.x));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&w8.y));
            float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&w8.z));
            float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&w8.w));
            acc0 = fmaf(f0.x, x0.x, acc0); acc0 = fmaf(f0.y, x0.y, acc0);
            acc0 = fmaf(f1.x, x0.z, acc0); acc0 = fmaf(f1.y, x0.w, acc0);
            acc0 = fmaf(f2.x, x1.x, acc0); acc0 = fmaf(f2.y, x1.y, acc0);
            acc0 = fmaf(f3.x, x1.z, acc0); acc0 = fmaf(f3.y, x1.w, acc0);
        }
        if (has1) {
            uint4 w8 = __ldg(wv1 + i);
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&w8.x));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&w8.y));
            float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&w8.z));
            float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&w8.w));
            acc1 = fmaf(f0.x, x0.x, acc1); acc1 = fmaf(f0.y, x0.y, acc1);
            acc1 = fmaf(f1.x, x0.z, acc1); acc1 = fmaf(f1.y, x0.w, acc1);
            acc1 = fmaf(f2.x, x1.x, acc1); acc1 = fmaf(f2.y, x1.y, acc1);
            acc1 = fmaf(f3.x, x1.z, acc1); acc1 = fmaf(f3.y, x1.w, acc1);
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

extern "C" __global__ void gemv_bf16_ple_proj(
    const uint16_t* __restrict__ W, // [n_layer * 256, n_embd] BF16
    const float* __restrict__ h_embd,
    const float* __restrict__ tok_ple,  // [n_layer * 256] (already * sqrt(256)!)
    const float* __restrict__ proj_norm,// [256]
    float* __restrict__ out_ple,        // [n_layer * 256]
    int n_layer, int n_embd, int n_ple, float eps
) {
    // 1 block per layer! (256 threads = 8 warps; each thread computes 1 of 256 PLE dims? Wait: K=2560, 256 rows!)
    // Better: 1 block per layer (256 threads = 8 warps), loop 32 iterations of 8 rows/iter, store in smem[256], then RMSNorm + combine!
    int l = blockIdx.x;
    if (l >= n_layer) return;
    __shared__ float s_p[256];
    __shared__ float s_ss[8];
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    float inv_sqrt_embd = rsqrtf((float)n_embd);

    for (int r = warp; r < n_ple; r += 8) {
        size_t row = (size_t)l * n_ple + r;
        const uint4* wv = reinterpret_cast<const uint4*>(W + row * n_embd);
        const float4* xv = reinterpret_cast<const float4*>(h_embd);
        int n8 = n_embd >> 3;
        float acc = 0.0f;
        for (int i = lane; i < n8; i += 32) {
            uint4 w8 = __ldg(wv + i);
            float4 x0 = xv[i * 2];
            float4 x1 = xv[i * 2 + 1];
            float f0 = __uint_as_float((w8.x & 0xffffu) << 16);
            float f1 = __uint_as_float(w8.x & 0xffff0000u);
            float f2 = __uint_as_float((w8.y & 0xffffu) << 16);
            float f3 = __uint_as_float(w8.y & 0xffff0000u);
            float f4 = __uint_as_float((w8.z & 0xffffu) << 16);
            float f5 = __uint_as_float(w8.z & 0xffff0000u);
            float f6 = __uint_as_float((w8.w & 0xffffu) << 16);
            float f7 = __uint_as_float(w8.w & 0xffff0000u);
            acc = fmaf(f0, x0.x, acc); acc = fmaf(f1, x0.y, acc);
            acc = fmaf(f2, x0.z, acc); acc = fmaf(f3, x0.w, acc);
            acc = fmaf(f4, x1.x, acc); acc = fmaf(f5, x1.y, acc);
            acc = fmaf(f6, x1.z, acc); acc = fmaf(f7, x1.w, acc);
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
        if (lane == 0) s_p[r] = acc * inv_sqrt_embd;
    }
    __syncthreads();

    // RMSNorm over s_p[0..255] with proj_norm, then (normed + tok_ple) * rsqrt(2)
    float v = (tid < n_ple) ? s_p[tid] : 0.0f;
    float ss = v * v;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
    if (lane == 0) s_ss[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_ss[i];
        s_ss[0] = rsqrtf(tot / (float)n_ple + eps);
    }
    __syncthreads();
    if (tid < n_ple) {
        float normed = v * s_ss[0] * proj_norm[tid];
        float tp = tok_ple[(size_t)l * n_ple + tid];
        out_ple[(size_t)l * n_ple + tid] = (normed + tp) * 0.7071067811865475f;
    }
}

// =========================================================================
// 7. Fused QK-Norm + NeoX RoPE + Parameterless V-Norm + Q8/Q4 KV Cache Write!
// =========================================================================
extern "C" __global__ void qk_norm_rope_kv_write(
    float* __restrict__ Q,              // [n_head, head_dim] (in-place norm + rope)
    const float* __restrict__ K_raw,    // [n_kv, head_dim] (nullable on shared KV layers)
    const float* __restrict__ V_raw,    // [n_kv, head_dim] (nullable when V=K or shared KV)
    const float* __restrict__ q_norm_w, // [head_dim]
    const float* __restrict__ k_norm_w, // [head_dim]
    const float* __restrict__ rope_freqs,// [head_dim/2] or null
    int8_t* __restrict__ K_cache_q,     // SoA KV quant data (Q8: 1B/elem, Q4: 0.5B/elem)
    half* __restrict__ K_cache_d,       // SoA KV scales [ring_size, n_kv, head_dim/32]
    int8_t* __restrict__ V_cache_q,
    half* __restrict__ V_cache_d,
    const int* __restrict__ d_pos,
    int n_head, int n_kv, int head_dim,
    int ring_size,                      // swa_ring for SWA, max_ctx for Global
    float freq_base, float eps,
    int write_kv,                       // 1 if owns KV cache, 0 if shared KV layer
    int kv_is_q4                        // 0 = Q8_0, 1 = Turbo-Q4_0
) {
    // Grid: n_head + (write_kv ? 2 * n_kv : 0) blocks; 256 threads per block
    int blk = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int pos = *d_pos;
    int slot = pos % ring_size;
    int half_d = head_dim >> 1;

    __shared__ float s_vec[512];
    __shared__ float s_ss[8];

    // Mode 0: Q heads [0 .. n_head - 1]
    if (blk < n_head) {
        float* qh = Q + (size_t)blk * head_dim;
        float ss = 0.0f;
        for (int i = tid; i < head_dim; i += 256) {
            float v = qh[i];
            s_vec[i] = v;
            ss = fmaf(v, v, ss);
        }
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
        if (lane == 0) s_ss[warp] = ss;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int i = 0; i < 8; ++i) tot += s_ss[i];
            s_ss[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        float inv = s_ss[0];
        for (int i = tid; i < head_dim; i += 256) s_vec[i] = s_vec[i] * inv * q_norm_w[i];
        __syncthreads();

        // NeoX split-half RoPE
        for (int i = tid; i < half_d; i += 256) {
            float ff = rope_freqs ? rope_freqs[i] : 1.0f;
            float theta = (ff > 1e15f) ? 0.0f : ((float)pos * powf(freq_base, -2.0f * (float)i / (float)head_dim) / ff);
            float cs, sn;
            __sincosf(theta, &sn, &cs);
            float x0 = s_vec[i];
            float x1 = s_vec[i + half_d];
            qh[i]          = x0 * cs - x1 * sn;
            qh[i + half_d] = x0 * sn + x1 * cs;
        }
        return;
    }

    if (!write_kv) return;

    // Mode 1: K heads [n_head .. n_head + n_kv - 1]
    if (blk < n_head + n_kv) {
        int kh_idx = blk - n_head;
        const float* kh = K_raw + (size_t)kh_idx * head_dim;
        float ss = 0.0f;
        for (int i = tid; i < head_dim; i += 256) {
            float v = kh[i];
            s_vec[i] = v;
            ss = fmaf(v, v, ss);
        }
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
        if (lane == 0) s_ss[warp] = ss;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int i = 0; i < 8; ++i) tot += s_ss[i];
            s_ss[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        float inv = s_ss[0];
        for (int i = tid; i < head_dim; i += 256) s_vec[i] = s_vec[i] * inv * k_norm_w[i];
        __syncthreads();

        for (int i = tid; i < half_d; i += 256) {
            float ff = rope_freqs ? rope_freqs[i] : 1.0f;
            float theta = (ff > 1e15f) ? 0.0f : ((float)pos * powf(freq_base, -2.0f * (float)i / (float)head_dim) / ff);
            float cs, sn;
            __sincosf(theta, &sn, &cs);
            float x0 = s_vec[i];
            float x1 = s_vec[i + half_d];
            s_vec[i]          = x0 * cs - x1 * sn;
            s_vec[i + half_d] = x0 * sn + x1 * cs;
        }
        __syncthreads();

        // Quantize and store K to cache slot
        int n_grp = head_dim >> 5;
        size_t base_grp = ((size_t)slot * n_kv + kh_idx) * n_grp;
        for (int g = warp; g < n_grp; g += 8) {
            float val = s_vec[g * 32 + lane];
            float amax = fabsf(val);
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
            if (!kv_is_q4) {
                float d = amax / 127.0f;
                float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                K_cache_q[(base_grp + g) * 32 + lane] = (int8_t)__float2int_rn(val * id);
                if (lane == 0) K_cache_d[base_grp + g] = __float2half(d);
            } else {
                float d = amax / 7.0f;
                float id = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
                int q = __float2int_rn(val * id);
                q = max(-7, min(7, q)) + 8; // 1..15
                int q_hi = __shfl_down_sync(0xffffffff, q, 16);
                if (lane < 16) {
                    reinterpret_cast<uint8_t*>(K_cache_q)[(base_grp + g) * 16 + lane] = (uint8_t)((q & 0xF) | ((q_hi & 0xF) << 4));
                }
                if (lane == 0) K_cache_d[base_grp + g] = __float2half(d);
            }
        }
        return;
    }

    // Mode 2: V heads [n_head + n_kv .. n_head + 2*n_kv - 1]
    {
        int vh_idx = blk - n_head - n_kv;
        const float* vh = (V_raw ? V_raw : K_raw) + (size_t)vh_idx * head_dim;
        float ss = 0.0f;
        for (int i = tid; i < head_dim; i += 256) {
            float v = vh[i];
            s_vec[i] = v;
            ss = fmaf(v, v, ss);
        }
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
        if (lane == 0) s_ss[warp] = ss;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int i = 0; i < 8; ++i) tot += s_ss[i];
            s_ss[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        float inv = s_ss[0];
        for (int i = tid; i < head_dim; i += 256) s_vec[i] = s_vec[i] * inv; // parameterless v_norm!
        __syncthreads();

        int n_grp = head_dim >> 5;
        size_t base_grp = ((size_t)slot * n_kv + vh_idx) * n_grp;
        for (int g = warp; g < n_grp; g += 8) {
            float val = s_vec[g * 32 + lane];
            float amax = fabsf(val);
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
            if (!kv_is_q4) {
                float d = amax / 127.0f;
                float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                V_cache_q[(base_grp + g) * 32 + lane] = (int8_t)__float2int_rn(val * id);
                if (lane == 0) V_cache_d[base_grp + g] = __float2half(d);
            } else {
                float d = amax / 7.0f;
                float id = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
                int q = __float2int_rn(val * id);
                q = max(-7, min(7, q)) + 8;
                int q_hi = __shfl_down_sync(0xffffffff, q, 16);
                if (lane < 16) {
                    reinterpret_cast<uint8_t*>(V_cache_q)[(base_grp + g) * 16 + lane] = (uint8_t)((q & 0xF) | ((q_hi & 0xF) << 4));
                }
                if (lane == 0) V_cache_d[base_grp + g] = __float2half(d);
            }
        }
    }
}

// =========================================================================
// 8. ULTRA-FAST Split-K Vectorized FlashDecode Attention (64-128 blocks -> 100% SM86!)
//    Pass 1: Grid = (n_head, N_SPLITS), Block = 128 threads (4 warps)
//    Uses quantized Q8_0 Q + vectorized int4 / __dp4a for 15-20x faster decode attention!
// =========================================================================
#define ATTN_N_SPLITS 8

extern "C" __global__ void flash_decode_splitk_p1(
    const float* __restrict__ Q,       // [n_head, head_dim]
    const int8_t* __restrict__ K_q,
    const half* __restrict__ K_d,
    const int8_t* __restrict__ V_q,
    const half* __restrict__ V_d,
    float* __restrict__ partial_out,   // [n_head, ATTN_N_SPLITS, head_dim]
    float* __restrict__ partial_ml,    // [n_head, ATTN_N_SPLITS, 2] -> (m, l)
    const int* __restrict__ d_pos,
    int n_head, int n_kv, int head_dim,
    int ring_size, int swa_window,
    int kv_is_q4
) {
    int qh = blockIdx.x;
    int sp = blockIdx.y;
    if (qh >= n_head) return;
    int kv_h = qh / (n_head / n_kv);
    int tid = threadIdx.x;
    int warp = tid >> 5;   // 0..3
    int lane = tid & 31;   // 0..31

    int pos = *d_pos;
    int min_ring = max(0, pos - ring_size + 1);
    int start = (swa_window > 0) ? max(min_ring, pos - swa_window + 1) : min_ring;
    int total_len = pos - start + 1;

    // Partition [start .. pos] across ATTN_N_SPLITS blocks
    int chunk = (total_len + ATTN_N_SPLITS - 1) / ATTN_N_SPLITS;
    int t_beg = start + sp * chunk;
    int t_end = min(pos + 1, t_beg + chunk);

    float* p_ml = partial_ml + ((size_t)qh * ATTN_N_SPLITS + sp) * 2;
    if (t_beg >= t_end) {
        if (tid == 0) { p_ml[0] = -1e30f; p_ml[1] = 0.0f; }
        return;
    }

    int n_grp = head_dim >> 5; // 8 for head_dim=256, 16 for head_dim=512

    // Load Q into shared memory + quantize Q to Q8_0 for hardware __dp4a!
    __shared__ float s_q[512];
    __shared__ int8_t s_qq[512];
    __shared__ float s_qd[16];

    for (int i = tid; i < head_dim; i += 128) s_q[i] = Q[(size_t)qh * head_dim + i];
    __syncthreads();

    // 4 warps quantize n_grp (8 or 16) groups of 32 floats -> s_qq + s_qd
    for (int g = warp; g < n_grp; g += 4) {
        float val = s_q[g * 32 + lane];
        float amax = fabsf(val);
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        float d = amax / 127.0f;
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        s_qq[g * 32 + lane] = (int8_t)__float2int_rn(val * id);
        if (lane == 0) s_qd[g] = d;
    }
    __syncthreads();

    // Each warp handles positions t = t_beg + warp, t_beg + warp + 4, ...
    // For Q8_0 K: 32 lanes map to 8 groups (head_dim=256: 4 lanes/group, each lane reads 8 bytes = int2 -> 2x __dp4a!)
    // For head_dim=512: 2 iterations of 256 (each lane reads 2x int2 = 16 bytes -> 4x __dp4a!)
    const int* sqq_i32 = reinterpret_cast<const int*>(s_qq);
    float m_w = -1e30f;
    float l_w = 0.0f;
    float acc[16];
    for (int g = 0; g < 16; ++g) acc[g] = 0.0f;

    int k_grp_lane = lane >> 2;  // 0..7
    int k_pair_lane = lane & 3;  // 0..3 (2 int32s = 8 bytes per lane!)

    for (int t = t_beg + warp; t < t_end; t += 4) {
        int slot = t % ring_size;
        size_t base_grp = ((size_t)slot * n_kv + kv_h) * n_grp;

        float dot = 0.0f;
        if (!kv_is_q4) {
            const int* kq_i32 = reinterpret_cast<const int*>(K_q + base_grp * 32);
            // Pass 0: groups 0..7 (dims 0..255)
            {
                int g = k_grp_lane;
                int o = g * 8 + k_pair_lane * 2;
                int2 kv2 = __ldg(reinterpret_cast<const int2*>(kq_i32 + o));
                int dp = __dp4a(sqq_i32[o],     kv2.x, 0);
                dp     = __dp4a(sqq_i32[o + 1], kv2.y, dp);
                float dk = __half2float(__ldg(K_d + base_grp + g));
                dot = fmaf(s_qd[g] * dk, (float)dp, dot);
            }
            // Pass 1: groups 8..15 (dims 256..511 if head_dim == 512)
            if (n_grp == 16) {
                int g = 8 + k_grp_lane;
                int o = g * 8 + k_pair_lane * 2;
                int2 kv2 = __ldg(reinterpret_cast<const int2*>(kq_i32 + o));
                int dp = __dp4a(sqq_i32[o],     kv2.x, 0);
                dp     = __dp4a(sqq_i32[o + 1], kv2.y, dp);
                float dk = __half2float(__ldg(K_d + base_grp + g));
                dot = fmaf(s_qd[g] * dk, (float)dp, dot);
            }
        } else {
            // Q4_0 K: each group is 16 bytes = 4 uint32s; 4 lanes per group -> 1 uint32 per lane (4 low + 4 high = 8 elems!)
            const uint32_t* kq_u32 = reinterpret_cast<const uint32_t*>(K_q + base_grp * 16);
            for (int pass = 0; pass < (n_grp >> 3); ++pass) {
                int g = pass * 8 + k_grp_lane;
                uint32_t pk = __ldg(kq_u32 + g * 4 + k_pair_lane);
                float dk = __half2float(__ldg(K_d + base_grp + g));
                // Borrow-free byte-wise signed int8x4 unpack of (nibble - 8) for __dp4a
                int b0 = ((int)(pk & 0xf) - 8) & 0xff;
                int b1 = ((int)((pk >> 8) & 0xf) - 8) & 0xff;
                int b2 = ((int)((pk >> 16) & 0xf) - 8) & 0xff;
                int b3 = ((int)((pk >> 24) & 0xf) - 8) & 0xff;
                int qlo = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                int h0 = ((int)((pk >> 4) & 0xf) - 8) & 0xff;
                int h1 = ((int)((pk >> 12) & 0xf) - 8) & 0xff;
                int h2 = ((int)((pk >> 20) & 0xf) - 8) & 0xff;
                int h3 = ((int)((pk >> 28) & 0xf) - 8) & 0xff;
                int qhi = h0 | (h1 << 8) | (h2 << 16) | (h3 << 24);
                int dp = __dp4a(sqq_i32[g * 8 + k_pair_lane],     qlo, 0);
                dp     = __dp4a(sqq_i32[g * 8 + 4 + k_pair_lane], qhi, dp);
                dot = fmaf(s_qd[g] * dk, (float)dp, dot);
            }
        }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);

        float m_new = fmaxf(m_w, dot);
        float alpha = __expf(m_w - m_new);
        float beta  = __expf(dot - m_new);
        l_w = l_w * alpha + beta;
        m_w = m_new;

        // Accumulate V: each lane holds dims [g * 32 + lane] for g = 0..n_grp-1
        // Wait: 32 consecutive lanes read 32 consecutive int8s = 1 coalesced 32-byte sector!
        if (!kv_is_q4) {
            for (int g = 0; g < n_grp; ++g) {
                float dv = __half2float(__ldg(V_d + base_grp + g)) * beta;
                float vv = (float)__ldg(V_q + (base_grp + g) * 32 + lane);
                acc[g] = fmaf(acc[g], alpha, dv * vv);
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

    // Merge 4 warps inside this split
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][512]; // 8 KB smem -> 6 blocks/SM!
    if (lane == 0) { s_m[warp] = m_w; s_l[warp] = l_w; }
    for (int g = 0; g < n_grp; ++g) s_acc[warp][g * 32 + lane] = acc[g];
    __syncthreads();

    float mg = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float w0 = (s_l[0] > 0.0f) ? __expf(s_m[0] - mg) : 0.0f;
    float w1 = (s_l[1] > 0.0f) ? __expf(s_m[1] - mg) : 0.0f;
    float w2 = (s_l[2] > 0.0f) ? __expf(s_m[2] - mg) : 0.0f;
    float w3 = (s_l[3] > 0.0f) ? __expf(s_m[3] - mg) : 0.0f;
    float lg = s_l[0]*w0 + s_l[1]*w1 + s_l[2]*w2 + s_l[3]*w3;

    if (tid == 0) { p_ml[0] = mg; p_ml[1] = lg; }
    float* pout = partial_out + ((size_t)qh * ATTN_N_SPLITS + sp) * head_dim;
    for (int i = tid; i < head_dim; i += 128) {
        pout[i] = s_acc[0][i]*w0 + s_acc[1][i]*w1 + s_acc[2][i]*w2 + s_acc[3][i]*w3;
    }
}

// Pass 2: Merge ATTN_N_SPLITS partial results AND directly quantize to block_q8_1 for W_o!
// (Eliminates d_attn_out global round-trip + 48 quantize_fp32_to_q8_1 launches!)
extern "C" __global__ void flash_decode_splitk_p2(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_ml,
    block_q8_1* __restrict__ out_q8,
    int n_head, int head_dim
) {
    int qh = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    if (qh >= n_head) return;

    const float* ml = partial_ml + (size_t)qh * ATTN_N_SPLITS * 2;
    float mg = -1e30f;
    for (int s = 0; s < ATTN_N_SPLITS; ++s) mg = fmaxf(mg, ml[s * 2]);
    float ws[ATTN_N_SPLITS];
    float lg = 0.0f;
    for (int s = 0; s < ATTN_N_SPLITS; ++s) {
        float ls = ml[s * 2 + 1];
        ws[s] = (ls > 0.0f) ? __expf(ml[s * 2] - mg) : 0.0f;
        lg += ls * ws[s];
    }
    float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    const float* pbase = partial_out + (size_t)qh * ATTN_N_SPLITS * head_dim;
    int n_grp = head_dim >> 5;
    block_q8_1* oq = out_q8 + (size_t)qh * n_grp;

    for (int g = warp; g < n_grp; g += 8) {
        int i = g * 32 + lane;
        float sum = 0.0f;
        #pragma unroll
        for (int s = 0; s < ATTN_N_SPLITS; ++s) {
            if (ws[s] > 0.0f) sum = fmaf(pbase[(size_t)s * head_dim + i], ws[s], sum);
        }
        float val = sum * inv_l;
        float amax = fabsf(val);
        float ssum = val;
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

extern "C" __global__ void flash_decode_attn(
    const float* __restrict__ Q,       // [n_head, head_dim]
    const int8_t* __restrict__ K_q,
    const half* __restrict__ K_d,
    const int8_t* __restrict__ V_q,
    const half* __restrict__ V_d,
    float* __restrict__ out,           // [n_head, head_dim]
    const int* __restrict__ d_pos,
    int n_head, int n_kv, int head_dim,
    int ring_size, int swa_window,     // 0 = global, >0 = sliding window size
    int kv_is_q4
) {
    int qh = blockIdx.x;
    if (qh >= n_head) return;
    int kv_h = qh / (n_head / n_kv);
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int pos = *d_pos;
    int min_ring = max(0, pos - ring_size + 1);
    int start = (swa_window > 0) ? max(min_ring, pos - swa_window + 1) : min_ring;
    int n_grp = head_dim >> 5;

    // Load Q into shared memory
    __shared__ float s_q[512];
    for (int i = tid; i < head_dim; i += 256) s_q[i] = Q[(size_t)qh * head_dim + i];
    __syncthreads();

    // Each warp handles a stripe of positions: t = start + warp, start + warp + 8, ...
    // Each lane accumulates 2 dims (for head_dim=512: lane + g*32, g=0..15; for 256: g=0..7)
    float m_w = -1e30f;
    float l_w = 0.0f;
    float acc[16];
    for (int g = 0; g < 16; ++g) acc[g] = 0.0f;

    for (int t = start + warp; t <= pos; t += 8) {
        int slot = t % ring_size;
        size_t base_grp = ((size_t)slot * n_kv + kv_h) * n_grp;

        // Compute dot(Q, K[slot])
        float dot = 0.0f;
        if (!kv_is_q4) {
            for (int g = 0; g < n_grp; ++g) {
                float dk = __half2float(__ldg(K_d + base_grp + g));
                float kv = (float)__ldg(K_q + (base_grp + g) * 32 + lane) * dk;
                dot = fmaf(s_q[g * 32 + lane], kv, dot);
            }
        } else {
            for (int g = 0; g < n_grp; ++g) {
                float dk = __half2float(__ldg(K_d + base_grp + g));
                uint8_t pk = __ldg(reinterpret_cast<const uint8_t*>(K_q) + (base_grp + g) * 16 + (lane & 15));
                int qv = (lane < 16) ? ((pk & 0xF) - 8) : ((pk >> 4) - 8);
                dot = fmaf(s_q[g * 32 + lane], (float)qv * dk, dot);
            }
        }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
        // Gemma 4 attn_scale = 1.0f!

        float m_new = fmaxf(m_w, dot);
        float alpha = __expf(m_w - m_new);
        float beta  = __expf(dot - m_new);
        l_w = l_w * alpha + beta;
        m_w = m_new;

        if (!kv_is_q4) {
            for (int g = 0; g < n_grp; ++g) {
                float dv = __half2float(__ldg(V_d + base_grp + g));
                float vv = (float)__ldg(V_q + (base_grp + g) * 32 + lane) * dv;
                acc[g] = fmaf(acc[g], alpha, beta * vv);
            }
        } else {
            for (int g = 0; g < n_grp; ++g) {
                float dv = __half2float(__ldg(V_d + base_grp + g));
                uint8_t pk = __ldg(reinterpret_cast<const uint8_t*>(V_q) + (base_grp + g) * 16 + (lane & 15));
                int qv = (lane < 16) ? ((pk & 0xF) - 8) : ((pk >> 4) - 8);
                acc[g] = fmaf(acc[g], alpha, beta * ((float)qv * dv));
            }
        }
    }

    // Merge 8 warps in shared memory
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][512]; // 16 KB smem!
    if (lane == 0) { s_m[warp] = m_w; s_l[warp] = l_w; }
    for (int g = 0; g < n_grp; ++g) s_acc[warp][g * 32 + lane] = acc[g];
    __syncthreads();

    // Final reduction across 8 warps by 256 threads
    float mg = -1e30f;
    for (int w = 0; w < 8; ++w) mg = fmaxf(mg, s_m[w]);
    float lg = 0.0f;
    float w_scale[8];
    for (int w = 0; w < 8; ++w) {
        w_scale[w] = (s_l[w] > 0.0f) ? __expf(s_m[w] - mg) : 0.0f;
        lg += s_l[w] * w_scale[w];
    }
    float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    for (int i = tid; i < head_dim; i += 256) {
        float sum = 0.0f;
        for (int w = 0; w < 8; ++w) sum = fmaf(s_acc[w][i], w_scale[w], sum);
        out[(size_t)qh * head_dim + i] = sum * inv_l;
    }
}

// =========================================================================
// 9. Fused Post-Norm + Residual Add (+ optional iGPU partial + layer scale!)
// =========================================================================
extern "C" __global__ void post_norm_residual(
    float* __restrict__ h,              // residual in/out [n]
    const float* __restrict__ sub,      // sublayer output [n]
    const float* __restrict__ igpu_add, // nullable! zero-copy mapped host partial sum from AMD 680M!
    const float* __restrict__ norm_w,   // post_norm weight [n]
    float layer_scale,                  // 1.0f if none, else layer_output_scale
    int n, float eps
) {
    __shared__ float s_sum[8];
    __shared__ float s_inv;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    float ss = 0.0f;
    for (int i = tid; i < n; i += 256) {
        float v = sub[i] + (igpu_add ? igpu_add[i] : 0.0f);
        ss = fmaf(v, v, ss);
    }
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
    for (int i = tid; i < n; i += 256) {
        float v = sub[i] + (igpu_add ? igpu_add[i] : 0.0f);
        h[i] = (h[i] + v * inv * norm_w[i]) * layer_scale;
    }
}

// =========================================================================
// 9b. SUPER-FUSED Post-Norm + Residual (+ zero-copy iGPU wait/add) + Next RMSNorm->Q8_1 (+ zero-copy iGPU wake!)
//     Allows ENTIRE 48-layer Dual-GPU RTX side to stay inside ONE SINGLE CUDA GRAPH!!
// =========================================================================
extern "C" __global__ void post_norm_residual_and_next_q8(
    float* __restrict__ h,                 // residual in/out [n]
    const float* __restrict__ sub,         // sublayer output [n]
    const float* __restrict__ igpu_add,    // nullable mapped host partial from AMD 680M
    const float* __restrict__ post_norm_w, // [n]
    float layer_scale,                     // 1.0f or layer_output_scale
    const float* __restrict__ next_norm_w, // nullable; if non-null computes next RMSNorm -> out_q8
    block_q8_1* __restrict__ out_q8,       // nullable
    float* __restrict__ out_fp32_mapped,   // nullable mapped host x_norm for AMD 680M
    volatile int* d_wait_flag,             // nullable: wait until *d_wait_flag >= (*d_seq + wait_off)
    volatile int* d_signal_flag,           // nullable: store (*d_seq + sig_off) after writing out_fp32_mapped
    const int* __restrict__ d_seq,         // per-token base sequence number (e.g. token_idx * 128)
    int wait_off, int sig_off,
    int n, float eps
) {
    __shared__ float s_h[4096]; // supports up to n_embd=4096 (16 KB smem!)
    __shared__ float s_sum[8];
    __shared__ float s_inv;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    // 1. Optional zero-latency GPU wait for iGPU partial result in mapped host memory (with abort sentinel + watchdog!)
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

    // 2. Post-Norm on (sub + igpu_add)
    float ss = 0.0f;
    for (int i = tid; i < n; i += 256) {
        float v = sub[i] + (igpu_add ? igpu_add[i] : 0.0f);
        s_h[i] = v;
        ss = fmaf(v, v, ss);
    }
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

    // 3. Update h in BOTH global memory and s_h, accumulating ss2 for next RMSNorm in the SAME pass!
    float ss2 = 0.0f;
    for (int i = tid; i < n; i += 256) {
        float hv = (h[i] + s_h[i] * inv * post_norm_w[i]) * layer_scale;
        h[i] = hv;
        s_h[i] = hv;
        ss2 = fmaf(hv, hv, ss2);
    }

    if (!next_norm_w) return;

    // 4. Next RMSNorm + Quantize Q8_1 (+ optional mapped host FP32 write + atomic wake signal!)
    for (int off = 16; off > 0; off >>= 1) ss2 += __shfl_down_sync(0xffffffff, ss2, off);
    if (lane == 0) s_sum[warp] = ss2;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_sum[i];
        s_inv = rsqrtf(tot / (float)n + eps);
    }
    __syncthreads();
    float inv2 = s_inv;

    int n_sb = n >> 5;
    for (int sb = warp; sb < n_sb; sb += 8) {
        int idx = sb * 32 + lane;
        float val = s_h[idx] * inv2 * next_norm_w[idx];
        if (out_fp32_mapped) out_fp32_mapped[idx] = val;
        float amax = fabsf(val);
        float sum = val;
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
            sum  += __shfl_xor_sync(0xffffffff, sum, off);
        }
        float d = amax / 127.0f;
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        out_q8[sb].qs[lane] = (int8_t)__float2int_rn(val * id);
        if (lane == 0) {
            out_q8[sb].d = d;
            out_q8[sb].s = sum;
        }
    }
    if (d_signal_flag) {
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            *d_signal_flag = *d_seq + sig_off;
        }
    }
}

extern "C" __global__ void copy_f32(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

// Elementwise GeLU(gate) * ple[l] for E4B PLE block
extern "C" __global__ void ple_geglu_mul(
    const float* __restrict__ gate,
    const float* __restrict__ ple_l,
    float* __restrict__ out,
    int n_ple
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_ple) out[i] = gelu_tanh_f(gate[i]) * ple_l[i];
}

// =========================================================================
// 10. Batched Prefill Kernels (B tokens in parallel -> ~1000+ tok/s prompt!)
// =========================================================================
extern "C" __global__ void embed_q4_k_soa_batched(
    const uint4* __restrict__ W_qs,
    const hdr_q4_k* __restrict__ W_hdr,
    const int* __restrict__ token_ids, // [B]
    float* __restrict__ out,           // [B, n_embd]
    int n_embd, int B, float scale
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (tid >= n_embd || t >= B) return;
    int tok = token_ids[t];
    int nb = n_embd >> 8;
    int b = tid >> 8;
    int rem = tid & 255;
    int c = rem >> 6;
    int within_c = rem & 63;
    int is_hi = within_c >> 5;
    int l = within_c & 31;

    const hdr_q4_k& h = W_hdr[(size_t)tok * nb + b];
    float d = __half2float(h.d);
    float dmin = __half2float(h.dmin);
    uint32_t sc, m;
    unpack_k4_scale_min(h.scales, 2 * c + is_hi, sc, m);
    const uint8_t* qptr = reinterpret_cast<const uint8_t*>(W_qs + ((size_t)tok * nb + b) * 8) + c * 32;
    uint8_t qb = qptr[l];
    int qv = is_hi ? (qb >> 4) : (qb & 0xF);
    out[(size_t)t * n_embd + tid] = (d * (float)sc * (float)qv - dmin * (float)m) * scale;
}

extern "C" __global__ void rmsnorm_to_q8_1_batched(
    const float* __restrict__ x,      // [B, n]
    const float* __restrict__ w,      // [n]
    block_q8_1* __restrict__ out_q8,  // [B, n/32]
    float* __restrict__ out_fp32_opt, // [B, n] or null
    int n, int B, float eps
) {
    int t = blockIdx.x;
    if (t >= B) return;
    const float* xt = x + (size_t)t * n;
    block_q8_1* ot = out_q8 + (size_t)t * (n >> 5);
    float* oft = out_fp32_opt ? (out_fp32_opt + (size_t)t * n) : nullptr;

    __shared__ float s_sum[8];
    __shared__ float s_inv_rms;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    float ss = 0.0f;
    for (int i = tid; i < n; i += 256) { float v = xt[i]; ss = fmaf(v, v, ss); }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_sum[i];
        s_inv_rms = rsqrtf(tot / (float)n + eps);
    }
    __syncthreads();
    float inv_rms = s_inv_rms;

    int n_sb = n >> 5;
    for (int sb = warp; sb < n_sb; sb += 8) {
        int idx = sb * 32 + lane;
        float val = xt[idx] * inv_rms * w[idx];
        if (oft) oft[idx] = val;
        float amax = fabsf(val);
        float sum = val;
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
            sum  += __shfl_xor_sync(0xffffffff, sum, off);
        }
        float d = amax / 127.0f;
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        ot[sb].qs[lane] = (int8_t)__float2int_rn(val * id);
        if (lane == 0) { ot[sb].d = d; ot[sb].s = sum; }
    }
}

extern "C" __global__ void gemm_iq4_xs_soa_fused_geglu_batched(
    const uint4* __restrict__ Wg_qs,
    const hdr_iq4_xs* __restrict__ Wg_hdr,
    const uint4* __restrict__ Wu_qs,
    const hdr_iq4_xs* __restrict__ Wu_hdr,
    const block_q8_1* __restrict__ xq, // [B, K/32]
    float* __restrict__ y,             // [B, M]
    int M, int K, int B
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    const int b0 = blockIdx.y * 8;
    if (row >= M) return;

    const int nb = K >> 8;
    const int n_sb = K >> 5;
    const uint4* wqg = Wg_qs + (size_t)row * n_sb;
    const hdr_iq4_xs* whg = Wg_hdr + (size_t)row * nb;
    const uint4* wqu = Wu_qs + (size_t)row * n_sb;
    const hdr_iq4_xs* whu = Wu_hdr + (size_t)row * nb;
    const int n_tok = min(8, B - b0);

    float acc_g[8] = {0,0,0,0,0,0,0,0};
    float acc_u[8] = {0,0,0,0,0,0,0,0};
    for (int sb = lane; sb < n_sb; sb += 32) {
        const int b = sb >> 3;
        const int ib = sb & 7;

        uint4 qg = __ldg(wqg + sb);
        uint2 hg = __ldg(reinterpret_cast<const uint2*>(whg + b));
        float dg = __half2float(__ushort_as_half((uint16_t)(hg.x & 0xffffu)));
        int lsg = (((hg.y >> ((ib >> 1) * 8)) >> (4 * (ib & 1))) & 0xf) | ((((hg.x >> 16) >> (2 * ib)) & 3) << 4);
        float dlg = dg * (float)(lsg - 32);
        int g0=dequant4_iq4nl(qg.x), g1=dequant4_iq4nl(qg.y), g2=dequant4_iq4nl(qg.z), g3=dequant4_iq4nl(qg.w);
        int g4=dequant4_iq4nl(qg.x>>4), g5=dequant4_iq4nl(qg.y>>4), g6=dequant4_iq4nl(qg.z>>4), g7=dequant4_iq4nl(qg.w>>4);

        uint4 qu = __ldg(wqu + sb);
        uint2 hu = __ldg(reinterpret_cast<const uint2*>(whu + b));
        float du = __half2float(__ushort_as_half((uint16_t)(hu.x & 0xffffu)));
        int lsu = (((hu.y >> ((ib >> 1) * 8)) >> (4 * (ib & 1))) & 0xf) | ((((hu.x >> 16) >> (2 * ib)) & 3) << 4);
        float dlu = du * (float)(lsu - 32);
        int u0=dequant4_iq4nl(qu.x), u1=dequant4_iq4nl(qu.y), u2=dequant4_iq4nl(qu.z), u3=dequant4_iq4nl(qu.w);
        int u4=dequant4_iq4nl(qu.x>>4), u5=dequant4_iq4nl(qu.y>>4), u6=dequant4_iq4nl(qu.z>>4), u7=dequant4_iq4nl(qu.w>>4);

        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t >= n_tok) break;
            const block_q8_1* xb = xq + (size_t)(b0 + t) * n_sb + sb;
            const int* xqs = reinterpret_cast<const int*>(xb->qs);
            int x0=xqs[0], x1=xqs[1], x2=xqs[2], x3=xqs[3], x4=xqs[4], x5=xqs[5], x6=xqs[6], x7=xqs[7];
            int dpg = 0, dpu = 0;
            dpg = __dp4a(g0, x0, dpg); dpg = __dp4a(g1, x1, dpg); dpg = __dp4a(g2, x2, dpg); dpg = __dp4a(g3, x3, dpg);
            dpg = __dp4a(g4, x4, dpg); dpg = __dp4a(g5, x5, dpg); dpg = __dp4a(g6, x6, dpg); dpg = __dp4a(g7, x7, dpg);
            dpu = __dp4a(u0, x0, dpu); dpu = __dp4a(u1, x1, dpu); dpu = __dp4a(u2, x2, dpu); dpu = __dp4a(u3, x3, dpu);
            dpu = __dp4a(u4, x4, dpu); dpu = __dp4a(u5, x5, dpu); dpu = __dp4a(u6, x6, dpu); dpu = __dp4a(u7, x7, dpu);
            acc_g[t] = fmaf(dlg * xb->d, (float)dpg, acc_g[t]);
            acc_u[t] = fmaf(dlu * xb->d, (float)dpu, acc_u[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t >= n_tok) break;
        float vg = acc_g[t], vu = acc_u[t];
        for (int off = 16; off > 0; off >>= 1) {
            vg += __shfl_down_sync(0xffffffff, vg, off);
            vu += __shfl_down_sync(0xffffffff, vu, off);
        }
        if (lane == 0) y[(size_t)(b0 + t) * M + row] = gelu_tanh_f(vg) * vu;
    }
}

extern "C" __global__ void post_norm_residual_batched(
    float* __restrict__ h,              // [B, n]
    const float* __restrict__ sub,      // [B, n]
    const float* __restrict__ igpu_add, // [B, n] or null
    const float* __restrict__ norm_w,
    float layer_scale,
    int n, int B, float eps
) {
    int t = blockIdx.x;
    if (t >= B) return;
    float* ht = h + (size_t)t * n;
    const float* st = sub + (size_t)t * n;
    const float* it = igpu_add ? (igpu_add + (size_t)t * n) : nullptr;
    __shared__ float s_sum[8];
    __shared__ float s_inv;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    float ss = 0.0f;
    for (int i = tid; i < n; i += 256) {
        float v = st[i] + (it ? it[i] : 0.0f);
        ss = fmaf(v, v, ss);
    }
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
    for (int i = tid; i < n; i += 256) {
        float v = st[i] + (it ? it[i] : 0.0f);
        ht[i] = (ht[i] + v * inv * norm_w[i]) * layer_scale;
    }
}

extern "C" __global__ void qk_norm_rope_kv_write_batched(
    float* __restrict__ Q,              // [B, n_head, head_dim]
    const float* __restrict__ K_raw,    // [B, n_kv, head_dim]
    const float* __restrict__ V_raw,    // [B, n_kv, head_dim] or null
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ rope_freqs,
    int8_t* __restrict__ K_cache_q,
    half* __restrict__ K_cache_d,
    int8_t* __restrict__ V_cache_q,
    half* __restrict__ V_cache_d,
    int pos_start, int B,
    int n_head, int n_kv, int head_dim,
    int ring_size, float freq_base, float eps,
    int write_kv, int kv_is_q4
) {
    int blk = blockIdx.x;
    int t = blockIdx.y;
    if (t >= B) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int pos = pos_start + t;
    int slot = pos % ring_size;
    int half_d = head_dim >> 1;

    __shared__ float s_vec[512];
    __shared__ float s_ss[8];

    if (blk < n_head) {
        float* qh = Q + ((size_t)t * n_head + blk) * head_dim;
        float ss = 0.0f;
        for (int i = tid; i < head_dim; i += 256) { float v = qh[i]; s_vec[i] = v; ss = fmaf(v, v, ss); }
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
        if (lane == 0) s_ss[warp] = ss;
        __syncthreads();
        if (tid == 0) { float tot = 0; for (int i = 0; i < 8; ++i) tot += s_ss[i]; s_ss[0] = rsqrtf(tot / (float)head_dim + eps); }
        __syncthreads();
        float inv = s_ss[0];
        for (int i = tid; i < head_dim; i += 256) s_vec[i] = s_vec[i] * inv * q_norm_w[i];
        __syncthreads();
        for (int i = tid; i < half_d; i += 256) {
            float ff = rope_freqs ? rope_freqs[i] : 1.0f;
            float theta = (ff > 1e15f) ? 0.0f : ((float)pos * powf(freq_base, -2.0f * (float)i / (float)head_dim) / ff);
            float cs, sn; __sincosf(theta, &sn, &cs);
            float x0 = s_vec[i], x1 = s_vec[i + half_d];
            qh[i] = x0 * cs - x1 * sn;
            qh[i + half_d] = x0 * sn + x1 * cs;
        }
        return;
    }
    if (!write_kv) return;
    if (blk < n_head + n_kv) {
        int kh_idx = blk - n_head;
        const float* kh = K_raw + ((size_t)t * n_kv + kh_idx) * head_dim;
        float ss = 0.0f;
        for (int i = tid; i < head_dim; i += 256) { float v = kh[i]; s_vec[i] = v; ss = fmaf(v, v, ss); }
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
        if (lane == 0) s_ss[warp] = ss;
        __syncthreads();
        if (tid == 0) { float tot = 0; for (int i = 0; i < 8; ++i) tot += s_ss[i]; s_ss[0] = rsqrtf(tot / (float)head_dim + eps); }
        __syncthreads();
        float inv = s_ss[0];
        for (int i = tid; i < head_dim; i += 256) s_vec[i] = s_vec[i] * inv * k_norm_w[i];
        __syncthreads();
        for (int i = tid; i < half_d; i += 256) {
            float ff = rope_freqs ? rope_freqs[i] : 1.0f;
            float theta = (ff > 1e15f) ? 0.0f : ((float)pos * powf(freq_base, -2.0f * (float)i / (float)head_dim) / ff);
            float cs, sn; __sincosf(theta, &sn, &cs);
            float x0 = s_vec[i], x1 = s_vec[i + half_d];
            s_vec[i] = x0 * cs - x1 * sn;
            s_vec[i + half_d] = x0 * sn + x1 * cs;
        }
        __syncthreads();
        int n_grp = head_dim >> 5;
        size_t base_grp = ((size_t)slot * n_kv + kh_idx) * n_grp;
        for (int g = warp; g < n_grp; g += 8) {
            float val = s_vec[g * 32 + lane];
            float amax = fabsf(val);
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
            if (!kv_is_q4) {
                float d = amax / 127.0f;
                float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                K_cache_q[(base_grp + g) * 32 + lane] = (int8_t)__float2int_rn(val * id);
                if (lane == 0) K_cache_d[base_grp + g] = __float2half(d);
            } else {
                float d = amax / 7.0f;
                float id = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
                int q = max(-7, min(7, __float2int_rn(val * id))) + 8;
                int q_hi = __shfl_down_sync(0xffffffff, q, 16);
                if (lane < 16) reinterpret_cast<uint8_t*>(K_cache_q)[(base_grp + g) * 16 + lane] = (uint8_t)((q & 0xF) | ((q_hi & 0xF) << 4));
                if (lane == 0) K_cache_d[base_grp + g] = __float2half(d);
            }
        }
        return;
    }
    {
        int vh_idx = blk - n_head - n_kv;
        const float* vh = (V_raw ? V_raw : K_raw) + ((size_t)t * n_kv + vh_idx) * head_dim;
        float ss = 0.0f;
        for (int i = tid; i < head_dim; i += 256) { float v = vh[i]; s_vec[i] = v; ss = fmaf(v, v, ss); }
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
        if (lane == 0) s_ss[warp] = ss;
        __syncthreads();
        if (tid == 0) { float tot = 0; for (int i = 0; i < 8; ++i) tot += s_ss[i]; s_ss[0] = rsqrtf(tot / (float)head_dim + eps); }
        __syncthreads();
        float inv = s_ss[0];
        for (int i = tid; i < head_dim; i += 256) s_vec[i] = s_vec[i] * inv;
        __syncthreads();
        int n_grp = head_dim >> 5;
        size_t base_grp = ((size_t)slot * n_kv + vh_idx) * n_grp;
        for (int g = warp; g < n_grp; g += 8) {
            float val = s_vec[g * 32 + lane];
            float amax = fabsf(val);
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
            if (!kv_is_q4) {
                float d = amax / 127.0f;
                float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                V_cache_q[(base_grp + g) * 32 + lane] = (int8_t)__float2int_rn(val * id);
                if (lane == 0) V_cache_d[base_grp + g] = __float2half(d);
            } else {
                float d = amax / 7.0f;
                float id = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
                int q = max(-7, min(7, __float2int_rn(val * id))) + 8;
                int q_hi = __shfl_down_sync(0xffffffff, q, 16);
                if (lane < 16) reinterpret_cast<uint8_t*>(V_cache_q)[(base_grp + g) * 16 + lane] = (uint8_t)((q & 0xF) | ((q_hi & 0xF) << 4));
                if (lane == 0) V_cache_d[base_grp + g] = __float2half(d);
            }
        }
    }
}

extern "C" __global__ void flash_prefill_attn(
    const float* __restrict__ Q,       // [B, n_head, head_dim]
    const int8_t* __restrict__ K_q,
    const half* __restrict__ K_d,
    const int8_t* __restrict__ V_q,
    const half* __restrict__ V_d,
    float* __restrict__ out,           // [B, n_head, head_dim]
    int pos_start, int B,
    int n_head, int n_kv, int head_dim,
    int ring_size, int swa_window,
    int kv_is_q4
) {
    int qh = blockIdx.x;
    int bt = blockIdx.y;
    if (qh >= n_head || bt >= B) return;
    int kv_h = qh / (n_head / n_kv);
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int pos = pos_start + bt;
    int min_ring = max(0, pos - ring_size + 1);
    int start = (swa_window > 0) ? max(min_ring, pos - swa_window + 1) : min_ring;
    int n_grp = head_dim >> 5;

    __shared__ float  s_q[512];
    __shared__ int8_t s_qq[512];
    __shared__ float  s_qd[16];
    const float* qp = Q + ((size_t)bt * n_head + qh) * head_dim;
    for (int i = tid; i < head_dim; i += 256) s_q[i] = qp[i];
    __syncthreads();
    for (int g = warp; g < n_grp; g += 8) {
        float val = s_q[g * 32 + lane];
        float amax = fabsf(val);
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        float d = amax / 127.0f;
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        s_qq[g * 32 + lane] = (int8_t)__float2int_rn(val * id);
        if (lane == 0) s_qd[g] = d;
    }
    __syncthreads();

    const int* sqq_i32 = reinterpret_cast<const int*>(s_qq);
    int k_grp0 = lane >> 2;
    int k_pair = lane & 3;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float acc[16];
    for (int g = 0; g < 16; ++g) acc[g] = 0.0f;

    for (int t = start + warp; t <= pos; t += 8) {
        int slot = t % ring_size;
        size_t base_grp = ((size_t)slot * n_kv + kv_h) * n_grp;
        float dot = 0.0f;
        if (!kv_is_q4) {
            const int* kq_i32 = reinterpret_cast<const int*>(K_q + base_grp * 32);
            for (int g = k_grp0; g < n_grp; g += 8) {
                int o = g * 8 + k_pair * 2;
                int2 kv2 = __ldg(reinterpret_cast<const int2*>(kq_i32 + o));
                int dp = __dp4a(sqq_i32[o],     kv2.x, 0);
                dp     = __dp4a(sqq_i32[o + 1], kv2.y, dp);
                dot = fmaf(s_qd[g] * __half2float(__ldg(K_d + base_grp + g)), (float)dp, dot);
            }
        } else {
            const uint32_t* kq_u32 = reinterpret_cast<const uint32_t*>(K_q + base_grp * 16);
            for (int g = k_grp0; g < n_grp; g += 8) {
                uint32_t pk = __ldg(kq_u32 + g * 4 + k_pair);
                int qlo = (((int)(pk & 0xf) - 8) & 0xff)
                        | ((((int)((pk >>  8) & 0xf) - 8) & 0xff) <<  8)
                        | ((((int)((pk >> 16) & 0xf) - 8) & 0xff) << 16)
                        | ((((int)((pk >> 24) & 0xf) - 8) & 0xff) << 24);
                int qhi = (((int)((pk >>  4) & 0xf) - 8) & 0xff)
                        | ((((int)((pk >> 12) & 0xf) - 8) & 0xff) <<  8)
                        | ((((int)((pk >> 20) & 0xf) - 8) & 0xff) << 16)
                        | ((((int)((pk >> 28) & 0xf) - 8) & 0xff) << 24);
                int dp = __dp4a(sqq_i32[g * 8 + k_pair],     qlo, 0);
                dp     = __dp4a(sqq_i32[g * 8 + 4 + k_pair], qhi, dp);
                dot = fmaf(s_qd[g] * __half2float(__ldg(K_d + base_grp + g)), (float)dp, dot);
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
                float dv = __half2float(__ldg(V_d + base_grp + g));
                float vv = (float)__ldg(V_q + (base_grp + g) * 32 + lane) * dv;
                acc[g] = fmaf(acc[g], alpha, beta * vv);
            }
        } else {
            for (int g = 0; g < n_grp; ++g) {
                float dv = __half2float(__ldg(V_d + base_grp + g));
                uint8_t pk = __ldg(reinterpret_cast<const uint8_t*>(V_q) + (base_grp + g) * 16 + (lane & 15));
                int qv = (lane < 16) ? ((pk & 0xF) - 8) : ((pk >> 4) - 8);
                acc[g] = fmaf(acc[g], alpha, beta * ((float)qv * dv));
            }
        }
    }
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][512];
    if (lane == 0) { s_m[warp] = m_w; s_l[warp] = l_w; }
    for (int g = 0; g < n_grp; ++g) s_acc[warp][g * 32 + lane] = acc[g];
    __syncthreads();

    float mg = -1e30f;
    for (int w = 0; w < 8; ++w) mg = fmaxf(mg, s_m[w]);
    float lg = 0.0f;
    float w_scale[8];
    for (int w = 0; w < 8; ++w) {
        w_scale[w] = (s_l[w] > 0.0f) ? __expf(s_m[w] - mg) : 0.0f;
        lg += s_l[w] * w_scale[w];
    }
    float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    float* op = out + ((size_t)bt * n_head + qh) * head_dim;
    for (int i = tid; i < head_dim; i += 256) {
        float sum = 0.0f;
        for (int w = 0; w < 8; ++w) sum = fmaf(s_acc[w][i], w_scale[w], sum);
        op[i] = sum * inv_l;
    }
}
)CUDA";

} // namespace yoke
