#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include "gguf.hpp"

namespace yoke {

static constexpr int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            f = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

inline uint16_t fp32_to_fp16(float x) {
    uint32_t f;
    std::memcpy(&f, &x, 4);
    uint32_t sign = (f >> 16) & 0x8000u;
    int32_t exp = (int32_t)((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x00001000u) >> 13));
}

inline float bf16_to_fp32(uint16_t b) {
    uint32_t f = ((uint32_t)b) << 16;
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

// CPU Dequantization for 1 row of IQ4_XS (used for NVMe-streamed token_embd in Qwen3.6-12B!)
inline void dequant_row_iq4_xs(const uint8_t* src, float* dst, int K) {
    int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + (size_t)b * 136;
        uint16_t d_u16, scales_h;
        std::memcpy(&d_u16, blk, 2);
        std::memcpy(&scales_h, blk + 2, 2);
        const uint8_t* scales_l = blk + 4;
        const uint8_t* qs = blk + 8;
        float d = fp16_to_fp32(d_u16);
        float* y = dst + b * 256;
        for (int ib = 0; ib < 8; ++ib) {
            int ls = ((scales_l[ib / 2] >> (4 * (ib & 1))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
            float dl = d * (float)(ls - 32);
            const uint8_t* q = qs + ib * 16;
            for (int l = 0; l < 16; ++l) {
                y[ib * 32 + l]      = dl * (float)KVALUES_IQ4NL[q[l] & 0xF];
                y[ib * 32 + 16 + l] = dl * (float)KVALUES_IQ4NL[q[l] >> 4];
            }
        }
    }
}

// CPU Dequantization for 1 row of Q4_K (for CPU embedding lookup if needed)
inline void dequant_row_q4_k(const uint8_t* src, float* dst, int K) {
    int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + (size_t)b * 144;
        uint16_t d_u16, dmin_u16;
        std::memcpy(&d_u16, blk, 2);
        std::memcpy(&dmin_u16, blk + 2, 2);
        float d = fp16_to_fp32(d_u16);
        float dmin = fp16_to_fp32(dmin_u16);
        const uint8_t* sc = blk + 4;
        const uint8_t* qs = blk + 16;
        float* y = dst + b * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t s1, m1, s2, m2;
            get_scale_min_k4(is + 0, sc, s1, m1);
            get_scale_min_k4(is + 1, sc, s2, m2);
            float d1 = d * s1, min1 = dmin * m1;
            float d2 = d * s2, min2 = dmin * m2;
            const uint8_t* q = qs + (j / 2);
            for (int l = 0; l < 32; ++l) y[j + l]      = d1 * (q[l] & 0xF) - min1;
            for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * (q[l] >> 4)  - min2;
            is += 2;
        }
    }
}

// CPU Dequantization for 1 row of Q5_K (used for NVMe-streamed per_layer_token_embd in Gemma-4-E4B!)
inline void dequant_row_q5_k(const uint8_t* src, float* dst, int K) {
    int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + (size_t)b * 176;
        uint16_t d_u16, dmin_u16;
        std::memcpy(&d_u16, blk, 2);
        std::memcpy(&dmin_u16, blk + 2, 2);
        float d = fp16_to_fp32(d_u16);
        float dmin = fp16_to_fp32(dmin_u16);
        const uint8_t* sc = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48;
        float* y = dst + b * 256;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t s1, m1, s2, m2;
            get_scale_min_k4(is + 0, sc, s1, m1);
            get_scale_min_k4(is + 1, sc, s2, m2);
            float d1 = d * s1, min1 = dmin * m1;
            float d2 = d * s2, min2 = dmin * m2;
            const uint8_t* q = qs + (j / 2);
            for (int l = 0; l < 32; ++l) {
                int v1 = (q[l] & 0xF) + ((qh[l] & u1) ? 16 : 0);
                int v2 = (q[l] >> 4)  + ((qh[l] & u2) ? 16 : 0);
                y[j + l]      = d1 * v1 - min1;
                y[j + 32 + l] = d2 * v2 - min2;
            }
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

// =========================================================================
// SoA 128-Byte Aligned Repackers (ZERO extra bytes! Unlocks 348+ GB/s!)
// =========================================================================

// Repack AoS IQ4_XS (n_blocks * 136B) -> SoA qs (n_blocks * 128B) + hdr (n_blocks * 8B)
inline void repack_iq4_xs_to_soa(const uint8_t* src, uint8_t* dst_qs, uint8_t* dst_hdr, size_t n_blocks) {
    #pragma omp parallel for schedule(static) if(n_blocks > 4096)
    for (int64_t b = 0; b < (int64_t)n_blocks; ++b) {
        const uint8_t* blk = src + (size_t)b * 136;
        std::memcpy(dst_hdr + (size_t)b * 8, blk, 8);
        std::memcpy(dst_qs + (size_t)b * 128, blk + 8, 128);
    }
}

// Repack AoS Q4_K (n_blocks * 144B) -> SoA qs (n_blocks * 128B) + hdr (n_blocks * 16B)
inline void repack_q4_k_to_soa(const uint8_t* src, uint8_t* dst_qs, uint8_t* dst_hdr, size_t n_blocks) {
    #pragma omp parallel for schedule(static) if(n_blocks > 4096)
    for (int64_t b = 0; b < (int64_t)n_blocks; ++b) {
        const uint8_t* blk = src + (size_t)b * 144;
        std::memcpy(dst_hdr + (size_t)b * 16, blk, 16);
        std::memcpy(dst_qs + (size_t)b * 128, blk + 16, 128);
    }
}

// Repack AoS Q5_K (n_blocks * 176B) -> SoA qs (n_blocks * 128B) + qh (n_blocks * 32B) + hdr (n_blocks * 16B)
inline void repack_q5_k_to_soa(const uint8_t* src, uint8_t* dst_qs, uint8_t* dst_qh, uint8_t* dst_hdr, size_t n_blocks) {
    #pragma omp parallel for schedule(static) if(n_blocks > 4096)
    for (int64_t b = 0; b < (int64_t)n_blocks; ++b) {
        const uint8_t* blk = src + (size_t)b * 176;
        std::memcpy(dst_hdr + (size_t)b * 16, blk, 16);
        std::memcpy(dst_qh + (size_t)b * 32, blk + 16, 32);
        std::memcpy(dst_qs + (size_t)b * 128, blk + 48, 128);
    }
}

// Repack AoS Q6_K (n_blocks * 210B) -> SoA ql (128B) + qh (64B) + scales (16B) + d (2B)
inline void repack_q6_k_to_soa(const uint8_t* src, uint8_t* dst_ql, uint8_t* dst_qh,
                               uint8_t* dst_sc, uint8_t* dst_d, size_t n_blocks) {
    #pragma omp parallel for schedule(static) if(n_blocks > 4096)
    for (int64_t b = 0; b < (int64_t)n_blocks; ++b) {
        const uint8_t* blk = src + (size_t)b * 210;
        std::memcpy(dst_ql + (size_t)b * 128, blk,       128);
        std::memcpy(dst_qh + (size_t)b * 64,  blk + 128, 64);
        std::memcpy(dst_sc + (size_t)b * 16,  blk + 192, 16);
        std::memcpy(dst_d  + (size_t)b * 2,   blk + 208, 2);
    }
}

// Extract Q5_K column-slice (for Qwen3.6 Q5_K ffn_down horizontal split!)
inline void extract_q5_k_col_slice_soa(
    const uint8_t* src_aos, int M, int K_full,
    int col_start_blk, int col_n_blks,
    uint8_t* dst_qs, uint8_t* dst_qh, uint8_t* dst_hdr
) {
    int nb_full = K_full / 256;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < M; ++r) {
        const uint8_t* row_src = src_aos + ((size_t)r * nb_full + col_start_blk) * 176;
        uint8_t* row_qs  = dst_qs  + ((size_t)r * col_n_blks) * 128;
        uint8_t* row_qh  = dst_qh  + ((size_t)r * col_n_blks) * 32;
        uint8_t* row_hdr = dst_hdr + ((size_t)r * col_n_blks) * 16;
        for (int b = 0; b < col_n_blks; ++b) {
            std::memcpy(row_hdr + b * 16,  row_src + b * 176,      16);
            std::memcpy(row_qh  + b * 32,  row_src + b * 176 + 16, 32);
            std::memcpy(row_qs  + b * 128, row_src + b * 176 + 48, 128);
        }
    }
}

inline void extract_q5_k_col_slice_aos(
    const uint8_t* src_aos, int M, int K_full,
    int col_start_blk, int col_n_blks,
    uint8_t* dst_aos
) {
    int nb_full = K_full / 256;
    size_t slice_row_bytes = (size_t)col_n_blks * 176;
    for (int r = 0; r < M; ++r) {
        const uint8_t* row_src = src_aos + ((size_t)r * nb_full + col_start_blk) * 176;
        std::memcpy(dst_aos + (size_t)r * slice_row_bytes, row_src, slice_row_bytes);
    }
}

// Extract column-slice [col_start_blk .. col_start_blk + n_col_blks) from each row of a [M, K] matrix (for Megatron W_down split!)
// Notice: W_down has shape [n_embd, n_ff] where K = n_ff (columns) is split along blocks of 256!
inline void extract_iq4_xs_col_slice_soa(
    const uint8_t* src_aos, int M, int K_full,
    int col_start_blk, int col_n_blks,
    uint8_t* dst_qs, uint8_t* dst_hdr
) {
    int nb_full = K_full / 256;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < M; ++r) {
        const uint8_t* row_src = src_aos + ((size_t)r * nb_full + col_start_blk) * 136;
        uint8_t* row_qs = dst_qs + ((size_t)r * col_n_blks) * 128;
        uint8_t* row_hdr = dst_hdr + ((size_t)r * col_n_blks) * 8;
        for (int b = 0; b < col_n_blks; ++b) {
            std::memcpy(row_hdr + b * 8, row_src + b * 136, 8);
            std::memcpy(row_qs + b * 128, row_src + b * 136 + 8, 128);
        }
    }
}

// Extract column-slice in AoS format (for AMD 680M OpenCL which reads AoS or SoA)
inline void extract_iq4_xs_col_slice_aos(
    const uint8_t* src_aos, int M, int K_full,
    int col_start_blk, int col_n_blks,
    uint8_t* dst_aos
) {
    int nb_full = K_full / 256;
    size_t slice_row_bytes = (size_t)col_n_blks * 136;
    for (int r = 0; r < M; ++r) {
        const uint8_t* row_src = src_aos + ((size_t)r * nb_full + col_start_blk) * 136;
        std::memcpy(dst_aos + (size_t)r * slice_row_bytes, row_src, slice_row_bytes);
    }
}

} // namespace yoke
