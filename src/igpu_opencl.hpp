#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <stdexcept>
#include <algorithm>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

namespace yoke {

using cl_platform_id = void*;
using cl_device_id = void*;
using cl_context = void*;
using cl_command_queue = void*;
using cl_mem = void*;
using cl_program = void*;
using cl_kernel = void*;
using cl_event = void*;
using cl_int = int32_t;
using cl_uint = uint32_t;
using cl_ulong = uint64_t;
using cl_mem_flags = uint64_t;

static constexpr cl_mem_flags CL_MEM_READ_WRITE     = (1ULL << 0);
static constexpr cl_mem_flags CL_MEM_WRITE_ONLY     = (1ULL << 1);
static constexpr cl_mem_flags CL_MEM_READ_ONLY      = (1ULL << 2);
static constexpr cl_mem_flags CL_MEM_USE_HOST_PTR   = (1ULL << 3);
static constexpr cl_mem_flags CL_MEM_ALLOC_HOST_PTR = (1ULL << 4);
static constexpr cl_mem_flags CL_MEM_COPY_HOST_PTR  = (1ULL << 5);
static constexpr cl_ulong CL_DEVICE_TYPE_ALL        = 0xFFFFFFFFULL;

static const char* YOKE_OPENCL_KERNELS = R"OCL(
__constant float k_iq4nl[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};

inline float gelu_tanh_ocl(float x) {
    return 0.5f * x * (1.0f + tanh(0.7978845608f * x * (1.0f + 0.044715f * x * x)));
}

inline float silu_ocl(float x) {
    return x / (1.0f + exp(-x));
}

// Fused Gate + Up + GeGLU on AMD Radeon 680M (gfx1035 RDNA2!)
// Each workgroup = 64 threads = 2 rows x 32 lanes (perfect for RDNA2 wave32!)
// AoS block_iq4_xs = 136 bytes = 34 uints: u[0]=(d|scales_h<<16), u[1]=scales_l, u[2..33]=qs
__kernel void igpu_ffn_geglu_iq4xs(
    __global const uint* restrict W_gate,
    __global const uint* restrict W_up,
    __global const float* restrict x,
    __global float* restrict mid_out,
    int M, int K
) {
    __local float l_g[64];
    __local float l_u[64];
    int lid = get_local_id(0);
    int sub = lid >> 5;
    int lane = lid & 31;
    int row = get_group_id(0) * 2 + sub;
    if (row >= M) return;

    int nb = K >> 8;
    int ib = lane >> 2;
    int q_off = lane & 3;
    int x_lo = ib * 32 + q_off * 4;
    int x_hi = x_lo + 16;

    __global const uint* wg_row = W_gate + ((ulong)row * (ulong)nb) * 34UL;
    __global const uint* wu_row = W_up   + ((ulong)row * (ulong)nb) * 34UL;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (int b = 0; b < nb; ++b) {
        __global const float* xp = x + b * 256;
        float4 xv_lo = vload4(0, xp + x_lo);
        float4 xv_hi = vload4(0, xp + x_hi);

        // Gate block
        {
            __global const uint* blk = wg_row + b * 34;
            uint h0 = blk[0];
            uint h1 = blk[1];
            uint q4 = blk[2 + lane];
            float d = vload_half(0, (__global const half*)blk);
            uint scales_h = h0 >> 16;
            uint sl_byte = (h1 >> ((ib >> 1) * 8)) & 0xffu;
            int ls = (int)(((sl_byte >> (4 * (ib & 1))) & 0xfu) | (((scales_h >> (2 * ib)) & 3u) << 4));
            float dl = d * (float)(ls - 32);

            float s = 0.0f;
            s = fma(k_iq4nl[(q4      ) & 0xfu], xv_lo.x, s);
            s = fma(k_iq4nl[(q4 >>  8) & 0xfu], xv_lo.y, s);
            s = fma(k_iq4nl[(q4 >> 16) & 0xfu], xv_lo.z, s);
            s = fma(k_iq4nl[(q4 >> 24) & 0xfu], xv_lo.w, s);
            s = fma(k_iq4nl[(q4 >>  4) & 0xfu], xv_hi.x, s);
            s = fma(k_iq4nl[(q4 >> 12) & 0xfu], xv_hi.y, s);
            s = fma(k_iq4nl[(q4 >> 20) & 0xfu], xv_hi.z, s);
            s = fma(k_iq4nl[(q4 >> 28) & 0xfu], xv_hi.w, s);
            acc_g = fma(dl, s, acc_g);
        }
        // Up block
        {
            __global const uint* blk = wu_row + b * 34;
            uint h0 = blk[0];
            uint h1 = blk[1];
            uint q4 = blk[2 + lane];
            float d = vload_half(0, (__global const half*)blk);
            uint scales_h = h0 >> 16;
            uint sl_byte = (h1 >> ((ib >> 1) * 8)) & 0xffu;
            int ls = (int)(((sl_byte >> (4 * (ib & 1))) & 0xfu) | (((scales_h >> (2 * ib)) & 3u) << 4));
            float dl = d * (float)(ls - 32);

            float s = 0.0f;
            s = fma(k_iq4nl[(q4      ) & 0xfu], xv_lo.x, s);
            s = fma(k_iq4nl[(q4 >>  8) & 0xfu], xv_lo.y, s);
            s = fma(k_iq4nl[(q4 >> 16) & 0xfu], xv_lo.z, s);
            s = fma(k_iq4nl[(q4 >> 24) & 0xfu], xv_lo.w, s);
            s = fma(k_iq4nl[(q4 >>  4) & 0xfu], xv_hi.x, s);
            s = fma(k_iq4nl[(q4 >> 12) & 0xfu], xv_hi.y, s);
            s = fma(k_iq4nl[(q4 >> 20) & 0xfu], xv_hi.z, s);
            s = fma(k_iq4nl[(q4 >> 28) & 0xfu], xv_hi.w, s);
            acc_u = fma(dl, s, acc_u);
        }
    }

    l_g[lid] = acc_g;
    l_u[lid] = acc_u;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 16) { l_g[lid] += l_g[lid + 16]; l_u[lid] += l_u[lid + 16]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8)  { l_g[lid] += l_g[lid + 8];  l_u[lid] += l_u[lid + 8]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4)  { l_g[lid] += l_g[lid + 4];  l_u[lid] += l_u[lid + 4]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2)  { l_g[lid] += l_g[lid + 2];  l_u[lid] += l_u[lid + 2]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0) {
        float g = l_g[lid] + l_g[lid + 1];
        float u = l_u[lid] + l_u[lid + 1];
        mid_out[row] = gelu_tanh_ocl(g) * u;
    }
}

// W_down slice GEMV on AMD Radeon 680M -> writes partial [n_embd] directly to shared pinned host buffer!
__kernel void igpu_gemv_iq4xs(
    __global const uint* restrict W,
    __global const float* restrict x,
    __global float* restrict y,
    int M, int K
) {
    __local float l_acc[64];
    int lid = get_local_id(0);
    int sub = lid >> 5;
    int lane = lid & 31;
    int row = get_group_id(0) * 2 + sub;
    if (row >= M) return;

    int nb = K >> 8;
    int ib = lane >> 2;
    int q_off = lane & 3;
    int x_lo = ib * 32 + q_off * 4;
    int x_hi = x_lo + 16;

    __global const uint* wrow = W + ((ulong)row * (ulong)nb) * 34UL;
    float acc = 0.0f;

    for (int b = 0; b < nb; ++b) {
        __global const uint* blk = wrow + b * 34;
        uint h0 = blk[0];
        uint h1 = blk[1];
        uint q4 = blk[2 + lane];
        float d = vload_half(0, (__global const half*)blk);
        uint scales_h = h0 >> 16;
        uint sl_byte = (h1 >> ((ib >> 1) * 8)) & 0xffu;
        int ls = (int)(((sl_byte >> (4 * (ib & 1))) & 0xfu) | (((scales_h >> (2 * ib)) & 3u) << 4));
        float dl = d * (float)(ls - 32);

        __global const float* xp = x + b * 256;
        float4 xv_lo = vload4(0, xp + x_lo);
        float4 xv_hi = vload4(0, xp + x_hi);

        float s = 0.0f;
        s = fma(k_iq4nl[(q4      ) & 0xfu], xv_lo.x, s);
        s = fma(k_iq4nl[(q4 >>  8) & 0xfu], xv_lo.y, s);
        s = fma(k_iq4nl[(q4 >> 16) & 0xfu], xv_lo.z, s);
        s = fma(k_iq4nl[(q4 >> 24) & 0xfu], xv_lo.w, s);
        s = fma(k_iq4nl[(q4 >>  4) & 0xfu], xv_hi.x, s);
        s = fma(k_iq4nl[(q4 >> 12) & 0xfu], xv_hi.y, s);
        s = fma(k_iq4nl[(q4 >> 20) & 0xfu], xv_hi.z, s);
        s = fma(k_iq4nl[(q4 >> 28) & 0xfu], xv_hi.w, s);
        acc = fma(dl, s, acc);
    }
    l_acc[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 16) l_acc[lid] += l_acc[lid + 16];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8)  l_acc[lid] += l_acc[lid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4)  l_acc[lid] += l_acc[lid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2)  l_acc[lid] += l_acc[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0) y[row] = l_acc[lid] + l_acc[lid + 1];
}

// Horizontal LM-Head slice on AMD Radeon 680M (Q4_K, 144 bytes = 36 uints/block)
// Computes group-level max (val, idx) so only a few KB return to host!
inline void unpack_k4_sm(const uchar* sc, int j, uint* d_out, uint* m_out) {
    if (j < 4) {
        *d_out = sc[j] & 63u;
        *m_out = sc[j + 4] & 63u;
    } else {
        *d_out = (sc[j + 4] & 0xFu) | ((sc[j - 4] >> 6) << 4);
        *m_out = (sc[j + 4] >> 4)   | ((sc[j]     >> 6) << 4);
    }
}

__kernel void igpu_lm_head_q4k(
    __global const uint* restrict W,   // [M, nb * 36] uints
    __global const float* restrict x,
    __global float* restrict grp_max_v,
    __global int* restrict grp_max_i,
    __global float* restrict y_out,
    int M, int K, int row_offset, float softcap, int write_y
) {
    __local float l_acc[64];
    int lid = get_local_id(0);
    int sub = lid >> 5;
    int lane = lid & 31;
    int row = get_group_id(0) * 2 + sub;

    if (row < M) {
        int nb = K >> 8;
        int c = lane >> 3;       // chunk 0..3
        int off = (lane & 7) * 4;
        __global const uint* wrow = W + ((ulong)row * (ulong)nb) * 36UL;
        float acc = 0.0f;

        for (int b = 0; b < nb; ++b) {
            __global const uint* blk = wrow + b * 36;
            float d    = vload_half(0, (__global const half*)blk);
            float dmin = vload_half(1, (__global const half*)blk);
            // Coalesced 3x uint32 loads instead of 12 byte loads!
            uint u1 = blk[1];
            uint u2 = blk[2];
            uint u3 = blk[3];
            uint j0 = 2 * c;
            uint j1 = j0 + 1;
            uint s0, m0, s1, m1;
            if (c < 2) {
                s0 = (u1 >> (j0 * 8)) & 63u;
                m0 = (u2 >> (j0 * 8)) & 63u;
                s1 = (u1 >> (j1 * 8)) & 63u;
                m1 = (u2 >> (j1 * 8)) & 63u;
            } else {
                uint b0 = (u3 >> ((j0 - 4) * 8)) & 0xffu;
                uint b1 = (u3 >> ((j1 - 4) * 8)) & 0xffu;
                uint h0s = (u1 >> ((j0 - 4) * 8 + 6)) & 3u;
                uint h0m = (u2 >> ((j0 - 4) * 8 + 6)) & 3u;
                uint h1s = (u1 >> ((j1 - 4) * 8 + 6)) & 3u;
                uint h1m = (u2 >> ((j1 - 4) * 8 + 6)) & 3u;
                s0 = (b0 & 0xfu) | (h0s << 4);
                m0 = (b0 >> 4)   | (h0m << 4);
                s1 = (b1 & 0xfu) | (h1s << 4);
                m1 = (b1 >> 4)   | (h1m << 4);
            }
            float d0 = d * (float)s0, mn0 = dmin * (float)m0;
            float d1 = d * (float)s1, mn1 = dmin * (float)m1;

            uint q4 = blk[4 + c * 8 + (lane & 7)];
            __global const float* xp = x + b * 256 + c * 64 + off;
            float4 xlo = vload4(0, xp);
            float4 xhi = vload4(0, xp + 32);

            float sum_lo = fma((float)((q4      ) & 0xfu), xlo.x,
                           fma((float)((q4 >>  8) & 0xfu), xlo.y,
                           fma((float)((q4 >> 16) & 0xfu), xlo.z,
                               (float)((q4 >> 24) & 0xfu) * xlo.w)));
            float sum_hi = fma((float)((q4 >>  4) & 0xfu), xhi.x,
                           fma((float)((q4 >> 12) & 0xfu), xhi.y,
                           fma((float)((q4 >> 20) & 0xfu), xhi.z,
                               (float)((q4 >> 28) & 0xfu) * xhi.w)));
            float sx_lo = (xlo.x + xlo.y) + (xlo.z + xlo.w);
            float sx_hi = (xhi.x + xhi.y) + (xhi.z + xhi.w);
            acc = fma(d0, sum_lo, fma(-mn0, sx_lo, fma(d1, sum_hi, fma(-mn1, sx_hi, acc))));
        }
        l_acc[lid] = acc;
    } else {
        l_acc[lid] = 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 16) l_acc[lid] += l_acc[lid + 16];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8)  l_acc[lid] += l_acc[lid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4)  l_acc[lid] += l_acc[lid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2)  l_acc[lid] += l_acc[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid == 0) {
        int r0 = get_group_id(0) * 2;
        int r1 = r0 + 1;
        float v0 = (r0 < M) ? (l_acc[0] + l_acc[1]) : -1e30f;
        float v1 = (r1 < M) ? (l_acc[32] + l_acc[33]) : -1e30f;
        if (softcap > 0.0f) {
            if (r0 < M) v0 = softcap * tanh(v0 / softcap);
            if (r1 < M) v1 = softcap * tanh(v1 / softcap);
        }
        if (write_y) {
            if (r0 < M) y_out[r0] = v0;
            if (r1 < M) y_out[r1] = v1;
        }
        if (v1 > v0) {
            grp_max_v[get_group_id(0)] = v1;
            grp_max_i[get_group_id(0)] = row_offset + r1;
        } else {
            grp_max_v[get_group_id(0)] = v0;
            grp_max_i[get_group_id(0)] = row_offset + r0;
        }
    }
}

// Fused Gate + Up + SwiGLU (silu(g)*u) on AMD Radeon 680M (for Qwen3.6 & Sparse MoE Tier-2!)
__kernel void igpu_ffn_swiglu_iq4xs(
    __global const uint* restrict W_gate,
    __global const uint* restrict W_up,
    __global const float* restrict x,
    __global float* restrict mid_out,
    int M, int K
) {
    __local float l_g[64];
    __local float l_u[64];
    int lid = get_local_id(0);
    int sub = lid >> 5;
    int lane = lid & 31;
    int row = get_group_id(0) * 2 + sub;
    if (row >= M) return;

    int nb = K >> 8;
    int ib = lane >> 2;
    int q_off = lane & 3;
    int x_lo = ib * 32 + q_off * 4;
    int x_hi = x_lo + 16;

    __global const uint* wg_row = W_gate + ((ulong)row * (ulong)nb) * 34UL;
    __global const uint* wu_row = W_up   + ((ulong)row * (ulong)nb) * 34UL;
    float acc_g = 0.0f, acc_u = 0.0f;

    for (int b = 0; b < nb; ++b) {
        __global const float* xp = x + b * 256;
        float4 xv_lo = vload4(0, xp + x_lo);
        float4 xv_hi = vload4(0, xp + x_hi);
        {
            __global const uint* blk = wg_row + b * 34;
            uint h0 = blk[0], h1 = blk[1], q4 = blk[2 + lane];
            float d = vload_half(0, (__global const half*)blk);
            uint sl_byte = (h1 >> ((ib >> 1) * 8)) & 0xffu;
            int ls = (int)(((sl_byte >> (4 * (ib & 1))) & 0xfu) | ((((h0 >> 16) >> (2 * ib)) & 3u) << 4));
            float dl = d * (float)(ls - 32);
            float s = 0.0f;
            s = fma(k_iq4nl[(q4      ) & 0xfu], xv_lo.x, s);
            s = fma(k_iq4nl[(q4 >>  8) & 0xfu], xv_lo.y, s);
            s = fma(k_iq4nl[(q4 >> 16) & 0xfu], xv_lo.z, s);
            s = fma(k_iq4nl[(q4 >> 24) & 0xfu], xv_lo.w, s);
            s = fma(k_iq4nl[(q4 >>  4) & 0xfu], xv_hi.x, s);
            s = fma(k_iq4nl[(q4 >> 12) & 0xfu], xv_hi.y, s);
            s = fma(k_iq4nl[(q4 >> 20) & 0xfu], xv_hi.z, s);
            s = fma(k_iq4nl[(q4 >> 28) & 0xfu], xv_hi.w, s);
            acc_g = fma(dl, s, acc_g);
        }
        {
            __global const uint* blk = wu_row + b * 34;
            uint h0 = blk[0], h1 = blk[1], q4 = blk[2 + lane];
            float d = vload_half(0, (__global const half*)blk);
            uint sl_byte = (h1 >> ((ib >> 1) * 8)) & 0xffu;
            int ls = (int)(((sl_byte >> (4 * (ib & 1))) & 0xfu) | ((((h0 >> 16) >> (2 * ib)) & 3u) << 4));
            float dl = d * (float)(ls - 32);
            float s = 0.0f;
            s = fma(k_iq4nl[(q4      ) & 0xfu], xv_lo.x, s);
            s = fma(k_iq4nl[(q4 >>  8) & 0xfu], xv_lo.y, s);
            s = fma(k_iq4nl[(q4 >> 16) & 0xfu], xv_lo.z, s);
            s = fma(k_iq4nl[(q4 >> 24) & 0xfu], xv_lo.w, s);
            s = fma(k_iq4nl[(q4 >>  4) & 0xfu], xv_hi.x, s);
            s = fma(k_iq4nl[(q4 >> 12) & 0xfu], xv_hi.y, s);
            s = fma(k_iq4nl[(q4 >> 20) & 0xfu], xv_hi.z, s);
            s = fma(k_iq4nl[(q4 >> 28) & 0xfu], xv_hi.w, s);
            acc_u = fma(dl, s, acc_u);
        }
    }
    l_g[lid] = acc_g; l_u[lid] = acc_u;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 16) { l_g[lid] += l_g[lid + 16]; l_u[lid] += l_u[lid + 16]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8)  { l_g[lid] += l_g[lid + 8];  l_u[lid] += l_u[lid + 8]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4)  { l_g[lid] += l_g[lid + 4];  l_u[lid] += l_u[lid + 4]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2)  { l_g[lid] += l_g[lid + 2];  l_u[lid] += l_u[lid + 2]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0) {
        mid_out[row] = silu_ocl(l_g[lid] + l_g[lid + 1]) * (l_u[lid] + l_u[lid + 1]);
    }
}

// Q5_K GEMV on AMD Radeon 680M (176 bytes = 44 uints/block, for Qwen3.6 Q5_K ffn_down!)
__kernel void igpu_gemv_q5k(
    __global const uint* restrict W,
    __global const float* restrict x,
    __global float* restrict y,
    int M, int K
) {
    __local float l_acc[64];
    int lid = get_local_id(0);
    int sub = lid >> 5;
    int lane = lid & 31;
    int row = get_group_id(0) * 2 + sub;
    if (row >= M) return;

    int nb = K >> 8;
    int c = lane >> 3;
    int off = (lane & 7) * 4;
    uint sh0 = (uint)(2 * c);
    uint sh1 = sh0 + 1u;
    __global const uint* wrow = W + ((ulong)row * (ulong)nb) * 44UL;
    float acc = 0.0f;

    for (int b = 0; b < nb; ++b) {
        __global const uint* blk = wrow + b * 44;
        float d    = vload_half(0, (__global const half*)blk);
        float dmin = vload_half(1, (__global const half*)blk);
        uint u1 = blk[1], u2 = blk[2], u3 = blk[3];
        uint j0 = 2 * c, j1 = j0 + 1;
        uint s0, m0, s1, m1;
        if (c < 2) {
            s0 = (u1 >> (j0 * 8)) & 63u; m0 = (u2 >> (j0 * 8)) & 63u;
            s1 = (u1 >> (j1 * 8)) & 63u; m1 = (u2 >> (j1 * 8)) & 63u;
        } else {
            uint b0 = (u3 >> ((j0 - 4) * 8)) & 0xffu;
            uint b1 = (u3 >> ((j1 - 4) * 8)) & 0xffu;
            s0 = (b0 & 0xfu) | (((u1 >> ((j0 - 4) * 8 + 6)) & 3u) << 4);
            m0 = (b0 >> 4)   | (((u2 >> ((j0 - 4) * 8 + 6)) & 3u) << 4);
            s1 = (b1 & 0xfu) | (((u1 >> ((j1 - 4) * 8 + 6)) & 3u) << 4);
            m1 = (b1 >> 4)   | (((u2 >> ((j1 - 4) * 8 + 6)) & 3u) << 4);
        }
        float d0 = d * (float)s0, mn0 = dmin * (float)m0;
        float d1 = d * (float)s1, mn1 = dmin * (float)m1;

        uint qh4 = blk[4 + (lane & 7)];
        uint q4  = blk[12 + c * 8 + (lane & 7)];
        __global const float* xp = x + b * 256 + c * 64 + off;
        float4 xlo = vload4(0, xp);
        float4 xhi = vload4(0, xp + 32);

        float sum_lo = fma((float)(((q4      ) & 0xfu) | ((((qh4      ) >> sh0) & 1u) << 4)), xlo.x,
                       fma((float)(((q4 >>  8) & 0xfu) | ((((qh4 >>  8) >> sh0) & 1u) << 4)), xlo.y,
                       fma((float)(((q4 >> 16) & 0xfu) | ((((qh4 >> 16) >> sh0) & 1u) << 4)), xlo.z,
                           (float)(((q4 >> 24) & 0xfu) | ((((qh4 >> 24) >> sh0) & 1u) << 4)) * xlo.w)));
        float sum_hi = fma((float)(((q4 >>  4) & 0xfu) | ((((qh4      ) >> sh1) & 1u) << 4)), xhi.x,
                       fma((float)(((q4 >> 12) & 0xfu) | ((((qh4 >>  8) >> sh1) & 1u) << 4)), xhi.y,
                       fma((float)(((q4 >> 20) & 0xfu) | ((((qh4 >> 16) >> sh1) & 1u) << 4)), xhi.z,
                           (float)(((q4 >> 28) & 0xfu) | ((((qh4 >> 24) >> sh1) & 1u) << 4)) * xhi.w)));
        float sx_lo = (xlo.x + xlo.y) + (xlo.z + xlo.w);
        float sx_hi = (xhi.x + xhi.y) + (xhi.z + xhi.w);
        acc = fma(d0, sum_lo, fma(-mn0, sx_lo, fma(d1, sum_hi, fma(-mn1, sx_hi, acc))));
    }
    l_acc[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 16) l_acc[lid] += l_acc[lid + 16];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8)  l_acc[lid] += l_acc[lid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4)  l_acc[lid] += l_acc[lid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2)  l_acc[lid] += l_acc[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0) y[row] = l_acc[lid] + l_acc[lid + 1];
}

// Weighted IQ4_XS GEMV accumulate for Strata 3-Tier Sparse MoE Tier-2 (y[row] = scale * dot(W[row], x))
__kernel void igpu_gemv_iq4xs_scaled(
    __global const uint* restrict W,
    __global const float* restrict x,
    __global float* restrict y,
    int M, int K, float scale, int accumulate
) {
    __local float l_acc[64];
    int lid = get_local_id(0);
    int sub = lid >> 5;
    int lane = lid & 31;
    int row = get_group_id(0) * 2 + sub;
    if (row >= M) return;

    int nb = K >> 8;
    int ib = lane >> 2;
    int q_off = lane & 3;
    int x_lo = ib * 32 + q_off * 4;
    int x_hi = x_lo + 16;

    __global const uint* wrow = W + ((ulong)row * (ulong)nb) * 34UL;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        __global const uint* blk = wrow + b * 34;
        uint h0 = blk[0], h1 = blk[1], q4 = blk[2 + lane];
        float d = vload_half(0, (__global const half*)blk);
        uint sl_byte = (h1 >> ((ib >> 1) * 8)) & 0xffu;
        int ls = (int)(((sl_byte >> (4 * (ib & 1))) & 0xfu) | ((((h0 >> 16) >> (2 * ib)) & 3u) << 4));
        float dl = d * (float)(ls - 32);
        __global const float* xp = x + b * 256;
        float4 xv_lo = vload4(0, xp + x_lo);
        float4 xv_hi = vload4(0, xp + x_hi);
        float s = 0.0f;
        s = fma(k_iq4nl[(q4      ) & 0xfu], xv_lo.x, s);
        s = fma(k_iq4nl[(q4 >>  8) & 0xfu], xv_lo.y, s);
        s = fma(k_iq4nl[(q4 >> 16) & 0xfu], xv_lo.z, s);
        s = fma(k_iq4nl[(q4 >> 24) & 0xfu], xv_lo.w, s);
        s = fma(k_iq4nl[(q4 >>  4) & 0xfu], xv_hi.x, s);
        s = fma(k_iq4nl[(q4 >> 12) & 0xfu], xv_hi.y, s);
        s = fma(k_iq4nl[(q4 >> 20) & 0xfu], xv_hi.z, s);
        s = fma(k_iq4nl[(q4 >> 28) & 0xfu], xv_hi.w, s);
        acc = fma(dl, s, acc);
    }
    l_acc[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 16) l_acc[lid] += l_acc[lid + 16];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8)  l_acc[lid] += l_acc[lid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4)  l_acc[lid] += l_acc[lid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2)  l_acc[lid] += l_acc[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0) {
        float val = (l_acc[lid] + l_acc[lid + 1]) * scale;
        if (accumulate) y[row] += val;
        else            y[row] = val;
    }
}

// SoA Q6_K Horizontal LM-Head Slice on AMD Radeon 680M (100% coalesced wave32!)
__kernel void igpu_lm_head_q6k(
    __global const uchar* restrict W_ql,  // [M, nb * 128]
    __global const uchar* restrict W_qh,  // [M, nb * 64]
    __global const char*  restrict W_sc,  // [M, nb * 16]
    __global const half*  restrict W_d,   // [M, nb]
    __global const float* restrict x,
    __global float* restrict grp_max_v,
    __global int*   restrict grp_max_i,
    __global float* restrict y_out,
    int M, int K, int row_offset, int write_y
) {
    __local float l_acc[64];
    int lid = get_local_id(0);
    int sub = lid >> 5;
    int lane = lid & 31;
    int row = get_group_id(0) * 2 + sub;

    if (row < M) {
        int nb = K >> 8;
        int is = lane >> 4; // 0 for lane<16, 1 for lane>=16
        float acc = 0.0f;

        for (int b = 0; b < nb; ++b) {
            ulong bi = (ulong)row * (ulong)nb + (ulong)b;
            float d = vload_half(0, W_d + bi);
            __global const uchar* ql_b = W_ql + bi * 128UL;
            __global const uchar* qh_b = W_qh + bi * 64UL;
            __global const char*  sc_b = W_sc + bi * 16UL;
            __global const float* xb   = x + b * 256;

            float bs = 0.0f;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                uchar qa = ql_b[h * 64 + lane];
                uchar qb = ql_b[h * 64 + 32 + lane];
                uchar qh = qh_b[h * 32 + lane];
                int q1 = (int)((qa & 0xFu) | (((qh >> 0) & 3u) << 4)) - 32;
                int q2 = (int)((qb & 0xFu) | (((qh >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((qa >> 4)   | (((qh >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((qb >> 4)   | (((qh >> 6) & 3u) << 4)) - 32;

                __global const float* xh = xb + h * 128;
                __global const char* sch = sc_b + h * 8 + is;
                bs = fma((float)sch[0] * (float)q1, xh[lane],      bs);
                bs = fma((float)sch[2] * (float)q2, xh[32 + lane], bs);
                bs = fma((float)sch[4] * (float)q3, xh[64 + lane], bs);
                bs = fma((float)sch[6] * (float)q4, xh[96 + lane], bs);
            }
            acc = fma(d, bs, acc);
        }
        l_acc[lid] = acc;
    } else {
        l_acc[lid] = 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 16) l_acc[lid] += l_acc[lid + 16];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8)  l_acc[lid] += l_acc[lid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4)  l_acc[lid] += l_acc[lid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2)  l_acc[lid] += l_acc[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid == 0) {
        int r0 = get_group_id(0) * 2;
        int r1 = r0 + 1;
        float v0 = (r0 < M) ? (l_acc[0] + l_acc[1]) : -1e30f;
        float v1 = (r1 < M) ? (l_acc[32] + l_acc[33]) : -1e30f;
        if (write_y) {
            if (r0 < M) y_out[r0] = v0;
            if (r1 < M) y_out[r1] = v1;
        }
        if (v1 > v0) {
            grp_max_v[get_group_id(0)] = v1;
            grp_max_i[get_group_id(0)] = row_offset + r1;
        } else {
            grp_max_v[get_group_id(0)] = v0;
            grp_max_i[get_group_id(0)] = row_offset + r0;
        }
    }
}
)OCL";

class IgpuOpenCL {
public:
    HMODULE hCL = nullptr;
    cl_device_id dev = nullptr;
    cl_context ctx = nullptr;
    cl_command_queue queue = nullptr;
    cl_program prog = nullptr;
    cl_kernel krn_geglu = nullptr;
    cl_kernel krn_swiglu = nullptr;
    cl_kernel krn_gemv = nullptr;
    cl_kernel krn_gemv_q5k = nullptr;
    cl_kernel krn_gemv_scaled = nullptr;
    cl_kernel krn_lm_head = nullptr;
    cl_kernel krn_lm_head_q6k = nullptr;
    bool available = false;
    std::string device_name;
    size_t allocated_bytes = 0;
    std::vector<cl_mem> mem_objs_;
    cl_mem dummy_y_ = nullptr;

    IgpuOpenCL() = default;
    IgpuOpenCL(const IgpuOpenCL&) = delete;
    IgpuOpenCL& operator=(const IgpuOpenCL&) = delete;

    ~IgpuOpenCL() {
        if (queue && clFinish) clFinish(queue);
        if (clReleaseMemObject) {
            for (cl_mem m : mem_objs_) if (m) clReleaseMemObject(m);
        }
        if (clReleaseKernel) {
            if (krn_geglu)       clReleaseKernel(krn_geglu);
            if (krn_swiglu)      clReleaseKernel(krn_swiglu);
            if (krn_gemv)        clReleaseKernel(krn_gemv);
            if (krn_gemv_q5k)    clReleaseKernel(krn_gemv_q5k);
            if (krn_gemv_scaled) clReleaseKernel(krn_gemv_scaled);
            if (krn_lm_head)     clReleaseKernel(krn_lm_head);
            if (krn_lm_head_q6k) clReleaseKernel(krn_lm_head_q6k);
        }
        if (prog && clReleaseProgram) clReleaseProgram(prog);
        if (queue && clReleaseCommandQueue) clReleaseCommandQueue(queue);
        if (ctx && clReleaseContext) clReleaseContext(ctx);
        if (hCL) { FreeLibrary(hCL); hCL = nullptr; }
    }

    cl_int (*clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*) = nullptr;
    cl_int (*clGetPlatformInfo)(cl_platform_id, cl_uint, size_t, void*, size_t*) = nullptr;
    cl_int (*clGetDeviceIDs)(cl_platform_id, cl_ulong, cl_uint, cl_device_id*, cl_uint*) = nullptr;
    cl_int (*clGetDeviceInfo)(cl_device_id, cl_uint, size_t, void*, size_t*) = nullptr;
    cl_context (*clCreateContext)(const void*, cl_uint, const cl_device_id*, void*, void*, cl_int*) = nullptr;
    cl_command_queue (*clCreateCommandQueue)(cl_context, cl_device_id, cl_ulong, cl_int*) = nullptr;
    cl_mem (*clCreateBuffer)(cl_context, cl_mem_flags, size_t, void*, cl_int*) = nullptr;
    cl_int (*clReleaseMemObject)(cl_mem) = nullptr;
    cl_int (*clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (*clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_program (*clCreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*) = nullptr;
    cl_int (*clBuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*) = nullptr;
    cl_int (*clGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*) = nullptr;
    cl_kernel (*clCreateKernel)(cl_program, const char*, cl_int*) = nullptr;
    cl_int (*clSetKernelArg)(cl_kernel, cl_uint, size_t, const void*) = nullptr;
    cl_int (*clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (*clFlush)(cl_command_queue) = nullptr;
    cl_int (*clFinish)(cl_command_queue) = nullptr;
    cl_int (*clReleaseKernel)(cl_kernel) = nullptr;
    cl_int (*clReleaseProgram)(cl_program) = nullptr;
    cl_int (*clReleaseCommandQueue)(cl_command_queue) = nullptr;
    cl_int (*clReleaseContext)(cl_context) = nullptr;

    template<typename T>
    static bool load_sym(HMODULE h, const char* name, T& dst) {
        dst = reinterpret_cast<T>(reinterpret_cast<void*>(GetProcAddress(h, name)));
        return dst != nullptr;
    }

    bool init() {
        hCL = LoadLibraryA("OpenCL.dll");
        if (!hCL) return false;
        if (!load_sym(hCL, "clGetPlatformIDs", clGetPlatformIDs) ||
            !load_sym(hCL, "clGetPlatformInfo", clGetPlatformInfo) ||
            !load_sym(hCL, "clGetDeviceIDs", clGetDeviceIDs) ||
            !load_sym(hCL, "clGetDeviceInfo", clGetDeviceInfo) ||
            !load_sym(hCL, "clCreateContext", clCreateContext) ||
            !load_sym(hCL, "clCreateCommandQueue", clCreateCommandQueue) ||
            !load_sym(hCL, "clCreateBuffer", clCreateBuffer) ||
            !load_sym(hCL, "clReleaseMemObject", clReleaseMemObject) ||
            !load_sym(hCL, "clEnqueueWriteBuffer", clEnqueueWriteBuffer) ||
            !load_sym(hCL, "clEnqueueReadBuffer", clEnqueueReadBuffer) ||
            !load_sym(hCL, "clCreateProgramWithSource", clCreateProgramWithSource) ||
            !load_sym(hCL, "clBuildProgram", clBuildProgram) ||
            !load_sym(hCL, "clGetProgramBuildInfo", clGetProgramBuildInfo) ||
            !load_sym(hCL, "clCreateKernel", clCreateKernel) ||
            !load_sym(hCL, "clSetKernelArg", clSetKernelArg) ||
            !load_sym(hCL, "clEnqueueNDRangeKernel", clEnqueueNDRangeKernel) ||
            !load_sym(hCL, "clFlush", clFlush) ||
            !load_sym(hCL, "clFinish", clFinish)) return false;
        load_sym(hCL, "clReleaseKernel", clReleaseKernel);
        load_sym(hCL, "clReleaseProgram", clReleaseProgram);
        load_sym(hCL, "clReleaseCommandQueue", clReleaseCommandQueue);
        load_sym(hCL, "clReleaseContext", clReleaseContext);

        cl_uint np = 0;
        if (clGetPlatformIDs(0, nullptr, &np) != 0 || np == 0) return false;
        std::vector<cl_platform_id> plats(np);
        clGetPlatformIDs(np, plats.data(), nullptr);

        char buf[256] = {};
        for (cl_uint i = 0; i < np; ++i) {
            clGetPlatformInfo(plats[i], 0x0902, sizeof(buf), buf, nullptr);
            std::string pname(buf);
            if (pname.find("AMD") != std::string::npos || pname.find("Intel") != std::string::npos) {
                cl_uint nd = 0;
                if (clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_ALL, 0, nullptr, &nd) == 0 && nd > 0) {
                    std::vector<cl_device_id> devs(nd);
                    clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_ALL, nd, devs.data(), nullptr);
                    dev = devs[0];
                    clGetDeviceInfo(dev, 0x102B, sizeof(buf), buf, nullptr);
                    device_name = std::string(buf) + " (" + pname + ")";
                    break;
                }
            }
        }
        if (!dev) return false;

        cl_int err = 0;
        ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
        if (err != 0) return false;
        queue = clCreateCommandQueue(ctx, dev, 0, &err);
        if (err != 0) return false;

        const char* src = YOKE_OPENCL_KERNELS;
        size_t len = std::strlen(src);
        prog = clCreateProgramWithSource(ctx, 1, &src, &len, &err);
        if (err != 0) return false;
        if (clBuildProgram(prog, 1, &dev, "-cl-fast-relaxed-math", nullptr, nullptr) != 0) {
            size_t bsz = 0;
            clGetProgramBuildInfo(prog, dev, 0x1183, 0, nullptr, &bsz);
            std::string log(bsz, '\0');
            clGetProgramBuildInfo(prog, dev, 0x1183, bsz, &log[0], nullptr);
            std::fprintf(stderr, "OpenCL build error:\n%s\n", log.c_str());
            return false;
        }
        krn_geglu       = clCreateKernel(prog, "igpu_ffn_geglu_iq4xs", &err);
        krn_swiglu      = clCreateKernel(prog, "igpu_ffn_swiglu_iq4xs", &err);
        krn_gemv        = clCreateKernel(prog, "igpu_gemv_iq4xs", &err);
        krn_gemv_q5k    = clCreateKernel(prog, "igpu_gemv_q5k", &err);
        krn_gemv_scaled = clCreateKernel(prog, "igpu_gemv_iq4xs_scaled", &err);
        krn_lm_head     = clCreateKernel(prog, "igpu_lm_head_q4k", &err);
        krn_lm_head_q6k = clCreateKernel(prog, "igpu_lm_head_q6k", &err);
        available = (krn_geglu && krn_swiglu && krn_gemv && krn_gemv_q5k && krn_gemv_scaled && krn_lm_head && krn_lm_head_q6k);
        if (available) dummy_y_ = alloc_uma_rw(16);
        return available;
    }

    // Zero-copy UMA buffer on AMD 680M (ALLOC_HOST_PTR = 33.98 GB/s, zero extra copy!)
    cl_mem alloc_uma_ro(const void* data, size_t bytes) {
        cl_int err = 0;
        cl_mem m = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR, bytes, nullptr, &err);
        if (err != 0) throw std::runtime_error("OpenCL alloc_uma_ro failed: " + std::to_string(err));
        if (data) {
            err = clEnqueueWriteBuffer(queue, m, 1, 0, bytes, data, 0, nullptr, nullptr);
            if (err != 0) throw std::runtime_error("OpenCL write failed: " + std::to_string(err));
        }
        allocated_bytes += bytes;
        mem_objs_.push_back(m);
        return m;
    }

    cl_mem alloc_uma_rw(size_t bytes) {
        cl_int err = 0;
        cl_mem m = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, bytes, nullptr, &err);
        if (err != 0) throw std::runtime_error("OpenCL alloc_uma_rw failed");
        allocated_bytes += bytes;
        mem_objs_.push_back(m);
        return m;
    }

    // Wrap CUDA pinned mapped host pointer with ZERO COPY!
    cl_mem wrap_host_ptr(void* host_ptr, size_t bytes, cl_mem_flags rw_flag) {
        cl_int err = 0;
        cl_mem m = clCreateBuffer(ctx, rw_flag | CL_MEM_USE_HOST_PTR, bytes, host_ptr, &err);
        if (err != 0) throw std::runtime_error("OpenCL wrap_host_ptr failed: " + std::to_string(err));
        mem_objs_.push_back(m);
        return m;
    }

    static void cl_check(cl_int err, const char* where) {
        if (err != 0) {
            throw std::runtime_error(std::string("OpenCL error ") + std::to_string(err) + " at " + where);
        }
    }

    void read_buf(cl_mem buf, void* dst, size_t bytes, bool blocking = true) {
        cl_check(clEnqueueReadBuffer(queue, buf, blocking ? 1 : 0, 0, bytes, dst, 0, nullptr, nullptr), "clEnqueueReadBuffer");
    }

    void write_buf(cl_mem buf, const void* src, size_t bytes, bool blocking = true) {
        cl_check(clEnqueueWriteBuffer(queue, buf, blocking ? 1 : 0, 0, bytes, src, 0, nullptr, nullptr), "clEnqueueWriteBuffer");
    }

    void run_ffn_slice(cl_mem w_gate, cl_mem w_up, cl_mem w_down,
                       cl_mem x_in, cl_mem mid_buf, cl_mem y_out,
                       int M_igpu, int n_embd) {
        // 1. Fused Gate + Up + GeGLU -> mid_buf[M_igpu]
        cl_check(clSetKernelArg(krn_geglu, 0, sizeof(cl_mem), &w_gate), "geglu arg0");
        cl_check(clSetKernelArg(krn_geglu, 1, sizeof(cl_mem), &w_up), "geglu arg1");
        cl_check(clSetKernelArg(krn_geglu, 2, sizeof(cl_mem), &x_in), "geglu arg2");
        cl_check(clSetKernelArg(krn_geglu, 3, sizeof(cl_mem), &mid_buf), "geglu arg3");
        cl_check(clSetKernelArg(krn_geglu, 4, sizeof(int), &M_igpu), "geglu arg4");
        cl_check(clSetKernelArg(krn_geglu, 5, sizeof(int), &n_embd), "geglu arg5");
        size_t g1 = (size_t)((M_igpu + 1) / 2) * 64;
        size_t l1 = 64;
        cl_check(clEnqueueNDRangeKernel(queue, krn_geglu, 1, nullptr, &g1, &l1, 0, nullptr, nullptr), "enqueue igpu_ffn_geglu");

        // 2. W_down @ mid_buf -> y_out[n_embd] (shared pinned host memory!)
        cl_check(clSetKernelArg(krn_gemv, 0, sizeof(cl_mem), &w_down), "gemv arg0");
        cl_check(clSetKernelArg(krn_gemv, 1, sizeof(cl_mem), &mid_buf), "gemv arg1");
        cl_check(clSetKernelArg(krn_gemv, 2, sizeof(cl_mem), &y_out), "gemv arg2");
        cl_check(clSetKernelArg(krn_gemv, 3, sizeof(int), &n_embd), "gemv arg3");
        cl_check(clSetKernelArg(krn_gemv, 4, sizeof(int), &M_igpu), "gemv arg4");
        size_t g2 = (size_t)((n_embd + 1) / 2) * 64;
        cl_check(clEnqueueNDRangeKernel(queue, krn_gemv, 1, nullptr, &g2, &l1, 0, nullptr, nullptr), "enqueue igpu_gemv");

        cl_check(clFlush(queue), "clFlush");
    }

    void launch_lm_head_slice(cl_mem w_lm, cl_mem x_in, cl_mem grp_v, cl_mem grp_i,
                              int M_igpu, int n_embd, int row_offset, float softcap,
                              cl_mem y_logits = nullptr) {
        cl_mem y_buf = y_logits ? y_logits : dummy_y_;
        int write_y = y_logits ? 1 : 0;
        cl_check(clSetKernelArg(krn_lm_head, 0, sizeof(cl_mem), &w_lm), "lm arg0");
        cl_check(clSetKernelArg(krn_lm_head, 1, sizeof(cl_mem), &x_in), "lm arg1");
        cl_check(clSetKernelArg(krn_lm_head, 2, sizeof(cl_mem), &grp_v), "lm arg2");
        cl_check(clSetKernelArg(krn_lm_head, 3, sizeof(cl_mem), &grp_i), "lm arg3");
        cl_check(clSetKernelArg(krn_lm_head, 4, sizeof(cl_mem), &y_buf), "lm arg4");
        cl_check(clSetKernelArg(krn_lm_head, 5, sizeof(int), &M_igpu), "lm arg5");
        cl_check(clSetKernelArg(krn_lm_head, 6, sizeof(int), &n_embd), "lm arg6");
        cl_check(clSetKernelArg(krn_lm_head, 7, sizeof(int), &row_offset), "lm arg7");
        cl_check(clSetKernelArg(krn_lm_head, 8, sizeof(float), &softcap), "lm arg8");
        cl_check(clSetKernelArg(krn_lm_head, 9, sizeof(int), &write_y), "lm arg9");
        size_t g = (size_t)((M_igpu + 1) / 2) * 64;
        size_t l = 64;
        cl_check(clEnqueueNDRangeKernel(queue, krn_lm_head, 1, nullptr, &g, &l, 0, nullptr, nullptr), "enqueue igpu_lm_head_q4k");
        cl_check(clFlush(queue), "clFlush");
    }

    void run_ffn_slice_swiglu(cl_mem w_gate, cl_mem w_up, cl_mem w_down, bool down_is_q5k,
                              cl_mem x_in, cl_mem mid_buf, cl_mem y_out,
                              int M_igpu, int n_embd) {
        cl_check(clSetKernelArg(krn_swiglu, 0, sizeof(cl_mem), &w_gate), "swiglu arg0");
        cl_check(clSetKernelArg(krn_swiglu, 1, sizeof(cl_mem), &w_up), "swiglu arg1");
        cl_check(clSetKernelArg(krn_swiglu, 2, sizeof(cl_mem), &x_in), "swiglu arg2");
        cl_check(clSetKernelArg(krn_swiglu, 3, sizeof(cl_mem), &mid_buf), "swiglu arg3");
        cl_check(clSetKernelArg(krn_swiglu, 4, sizeof(int), &M_igpu), "swiglu arg4");
        cl_check(clSetKernelArg(krn_swiglu, 5, sizeof(int), &n_embd), "swiglu arg5");
        size_t g1 = (size_t)((M_igpu + 1) / 2) * 64;
        size_t l1 = 64;
        cl_check(clEnqueueNDRangeKernel(queue, krn_swiglu, 1, nullptr, &g1, &l1, 0, nullptr, nullptr), "enqueue igpu_ffn_swiglu");

        cl_kernel kd = down_is_q5k ? krn_gemv_q5k : krn_gemv;
        cl_check(clSetKernelArg(kd, 0, sizeof(cl_mem), &w_down), "down arg0");
        cl_check(clSetKernelArg(kd, 1, sizeof(cl_mem), &mid_buf), "down arg1");
        cl_check(clSetKernelArg(kd, 2, sizeof(cl_mem), &y_out), "down arg2");
        cl_check(clSetKernelArg(kd, 3, sizeof(int), &n_embd), "down arg3");
        cl_check(clSetKernelArg(kd, 4, sizeof(int), &M_igpu), "down arg4");
        size_t g2 = (size_t)((n_embd + 1) / 2) * 64;
        cl_check(clEnqueueNDRangeKernel(queue, kd, 1, nullptr, &g2, &l1, 0, nullptr, nullptr), "enqueue igpu_down");
        cl_check(clFlush(queue), "clFlush");
    }

    void run_moe_expert_swiglu(cl_mem w_gate, cl_mem w_up, cl_mem w_down,
                               cl_mem x_in, cl_mem mid_buf, cl_mem y_out,
                               int n_ff_exp, int n_embd, float scale, bool accumulate) {
        cl_check(clSetKernelArg(krn_swiglu, 0, sizeof(cl_mem), &w_gate), "moe swiglu arg0");
        cl_check(clSetKernelArg(krn_swiglu, 1, sizeof(cl_mem), &w_up), "moe swiglu arg1");
        cl_check(clSetKernelArg(krn_swiglu, 2, sizeof(cl_mem), &x_in), "moe swiglu arg2");
        cl_check(clSetKernelArg(krn_swiglu, 3, sizeof(cl_mem), &mid_buf), "moe swiglu arg3");
        cl_check(clSetKernelArg(krn_swiglu, 4, sizeof(int), &n_ff_exp), "moe swiglu arg4");
        cl_check(clSetKernelArg(krn_swiglu, 5, sizeof(int), &n_embd), "moe swiglu arg5");
        size_t g1 = (size_t)((n_ff_exp + 1) / 2) * 64;
        size_t l1 = 64;
        cl_check(clEnqueueNDRangeKernel(queue, krn_swiglu, 1, nullptr, &g1, &l1, 0, nullptr, nullptr), "enqueue moe_swiglu");

        int acc_i = accumulate ? 1 : 0;
        cl_check(clSetKernelArg(krn_gemv_scaled, 0, sizeof(cl_mem), &w_down), "moe down arg0");
        cl_check(clSetKernelArg(krn_gemv_scaled, 1, sizeof(cl_mem), &mid_buf), "moe down arg1");
        cl_check(clSetKernelArg(krn_gemv_scaled, 2, sizeof(cl_mem), &y_out), "moe down arg2");
        cl_check(clSetKernelArg(krn_gemv_scaled, 3, sizeof(int), &n_embd), "moe down arg3");
        cl_check(clSetKernelArg(krn_gemv_scaled, 4, sizeof(int), &n_ff_exp), "moe down arg4");
        cl_check(clSetKernelArg(krn_gemv_scaled, 5, sizeof(float), &scale), "moe down arg5");
        cl_check(clSetKernelArg(krn_gemv_scaled, 6, sizeof(int), &acc_i), "moe down arg6");
        size_t g2 = (size_t)((n_embd + 1) / 2) * 64;
        cl_check(clEnqueueNDRangeKernel(queue, krn_gemv_scaled, 1, nullptr, &g2, &l1, 0, nullptr, nullptr), "enqueue moe_down");
        cl_check(clFlush(queue), "clFlush");
    }

    void launch_lm_head_slice_q6k(cl_mem w_ql, cl_mem w_qh, cl_mem w_sc, cl_mem w_d,
                                  cl_mem x_in, cl_mem grp_v, cl_mem grp_i,
                                  int M_igpu, int n_embd, int row_offset,
                                  cl_mem y_logits = nullptr) {
        cl_mem y_buf = y_logits ? y_logits : dummy_y_;
        int write_y = y_logits ? 1 : 0;
        cl_check(clSetKernelArg(krn_lm_head_q6k, 0, sizeof(cl_mem), &w_ql), "q6k lm arg0");
        cl_check(clSetKernelArg(krn_lm_head_q6k, 1, sizeof(cl_mem), &w_qh), "q6k lm arg1");
        cl_check(clSetKernelArg(krn_lm_head_q6k, 2, sizeof(cl_mem), &w_sc), "q6k lm arg2");
        cl_check(clSetKernelArg(krn_lm_head_q6k, 3, sizeof(cl_mem), &w_d), "q6k lm arg3");
        cl_check(clSetKernelArg(krn_lm_head_q6k, 4, sizeof(cl_mem), &x_in), "q6k lm arg4");
        cl_check(clSetKernelArg(krn_lm_head_q6k, 5, sizeof(cl_mem), &grp_v), "q6k lm arg5");
        cl_check(clSetKernelArg(krn_lm_head_q6k, 6, sizeof(cl_mem), &grp_i), "q6k lm arg6");
        cl_check(clSetKernelArg(krn_lm_head_q6k, 7, sizeof(cl_mem), &y_buf), "q6k lm arg7");
        cl_check(clSetKernelArg(krn_lm_head_q6k, 8, sizeof(int), &M_igpu), "q6k lm arg8");
        cl_check(clSetKernelArg(krn_lm_head_q6k, 9, sizeof(int), &n_embd), "q6k lm arg9");
        cl_check(clSetKernelArg(krn_lm_head_q6k, 10, sizeof(int), &row_offset), "q6k lm arg10");
        cl_check(clSetKernelArg(krn_lm_head_q6k, 11, sizeof(int), &write_y), "q6k lm arg11");
        size_t g = (size_t)((M_igpu + 1) / 2) * 64;
        size_t l = 64;
        cl_check(clEnqueueNDRangeKernel(queue, krn_lm_head_q6k, 1, nullptr, &g, &l, 0, nullptr, nullptr), "enqueue igpu_lm_head_q6k");
        cl_check(clFlush(queue), "clFlush");
    }

    void finish() { cl_check(clFinish(queue), "clFinish"); }
};

} // namespace yoke
