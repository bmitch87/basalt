// src/kernels/cuda/exl3_swar_i8.cuh - STQ PAIR1 0.375h SWAR direct-to-INT8 dequantization and Hadamard-basis
// activation/epilogue kernels for INT8 Tensor Core MoE prefill (zero clamp, Lean-verified [-127, 127] range).
#pragma once

#include "exl3_codes.cuh"
#include "exl3_rows_dev.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {

// Largest FP16 inv_sw_h per PAIR1 rate (n = 16, 18, ..., 64) such that fma(w_unscaled, inv_sw_h, 0.375h)
// stays strictly inside [0x3581, 0x367F] (signed low byte in [-127, 127]) for every codeword.
__host__ __device__ constexpr uint16_t pair_inv_sw_h(int n) {
    constexpr uint16_t kPairInvSwH[25] = {
        0x51ceu, 0x51ceu, 0x51ceu, 0x51ceu, 0x51ceu, 0x51ceu,   // n16..n26
        0x51d1u, 0x51d1u, 0x51d1u,                              // n28..n32
        0x507eu, 0x507eu, 0x507eu, 0x507eu, 0x507eu, 0x507eu,   // n34..n44
        0x507eu, 0x507eu, 0x507eu, 0x507eu, 0x507eu,            // n46..n54
        0x5087u,                                                // n56
        0x5034u,                                                // n58
        0x5045u, 0x5045u, 0x5045u,                              // n60..n64
    };
    return kPairInvSwH[(n - cpu::kStqPairMinN) / 2];
}

// Host-side FP16 bits -> float conversion for sw = 1 / float(inv_sw_h).
inline float f16_bits_to_f32_host(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    const uint32_t bits = s | ((e + 112u) << 23) | (m << 13);
    float f = 0.f;
    static_assert(sizeof(f) == sizeof(bits));
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
}

__device__ __forceinline__ uint32_t pair_bits_swar_i8_pair(uint32_t cw0, uint32_t cw1, uint32_t mult, uint32_t mask0,
                                                           uint32_t mask1_rot3, __half2 inv_sw, __half2 bias) {
    const uint32_t u0 = pair_bits_unscaled_rot3(cw0, mult, mask0, mask1_rot3);
    const uint32_t u1 = pair_bits_unscaled_rot3(cw1, mult, mask0, mask1_rot3);
    const __half2 q0 = __hfma2(*(const __half2*) &u0, inv_sw, bias);
    const __half2 q1 = __hfma2(*(const __half2*) &u1, inv_sw, bias);
    return __byte_perm(*(const uint32_t*) &q0, *(const uint32_t*) &q1, 0x6420);
}

// 1 warp per 16x16 PAIR1 tile, 8 warps/block. Decodes 1 (down) or 2 (gate+up) matrices directly into row-major
// int8_t in the Hadamard basis with zero Hadamard work and zero clamping.
template<int N, int W>
__global__ void exl3_dequant_swar_i8_kernel(const uint32_t* __restrict__ w0, int8_t* __restrict__ dst0,
                                            const uint32_t* __restrict__ w1, int8_t* __restrict__ dst1,
                                            int n_in, int n_out, int n_mat) {
    const int warp_id = (int) ((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = threadIdx.x & 31;
    const int n_it = n_in >> 4;
    const int n_ot = n_out >> 4;
    const int tiles_per_mat = n_it * n_ot;
    if (warp_id >= tiles_per_mat * n_mat) return;
    const int mat = warp_id / tiles_per_mat;
    const int tid = warp_id - mat * tiles_per_mat;
    const int ot = tid / n_it;
    const int it = tid - ot * n_it;

    const uint32_t* w = mat == 0 ? w0 : w1;
    int8_t* dst = mat == 0 ? dst0 : dst1;
    const uint32_t* tile = w + band_words<0, N>(ot, n_it) + (size_t) it * tile_stride<0, N>();

    using LW = LaneWin<0, N, W>;
    const LW lw(lane);
    uint32_t words[LW::NW];
    uint32_t st[8];
    lw.load_global(tile, words);
    lw.states(words, st);

    constexpr PairRow pr = pair_row(N);
    constexpr uint32_t m1 = pair_mask1_rot3(pr);
    const __half inv_h = __ushort_as_half(pair_inv_sw_h(N));
    const __half2 inv_sw = __halves2half2(inv_h, inv_h);
    const __half2 bias = __halves2half2(__ushort_as_half(0x3600u), __ushort_as_half(0x3600u));

    const uint32_t p_lo = pair_bits_swar_i8_pair(st[1], st[3], pr.mult, pr.mask0, m1, inv_sw, bias);
    const uint32_t p_hi = pair_bits_swar_i8_pair(st[5], st[7], pr.mult, pr.mask0, m1, inv_sw, bias);

    const uint32_t mate_lo = __shfl_xor_sync(0xffffffffu, p_lo, 1);
    const uint32_t mate_hi = __shfl_xor_sync(0xffffffffu, p_hi, 1);
    const uint32_t out_lo = (lane & 1) ? __byte_perm(mate_lo, p_lo, 0x7632) : __byte_perm(p_lo, mate_lo, 0x5410);
    const uint32_t out_hi = (lane & 1) ? __byte_perm(mate_hi, p_hi, 0x7632) : __byte_perm(p_hi, mate_hi, 0x5410);

    const int g = lane >> 2;
    const int col = (lane & 1) ? (8 + ((lane & 2) << 1)) : ((lane & 2) << 1);
    const int row0 = ot * 16 + g;
    const int row1 = row0 + 8;
    *(uint32_t*) (dst + (size_t) row0 * (size_t) n_in + (size_t) it * 16 + col) = out_lo;
    *(uint32_t*) (dst + (size_t) row1 * (size_t) n_in + (size_t) it * 16 + col) = out_hi;
}

__device__ __forceinline__ float block_reduce_max_128(float v, float* sm, int tid) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    if ((tid & 31) == 0) sm[tid >> 5] = v;
    __syncthreads();
    if (tid < 4) {
        float m = sm[tid];
        m = fmaxf(m, __shfl_xor_sync(0xFu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xFu, m, 2));
        sm[0] = m;
    }
    __syncthreads();
    return sm[0];
}

// Grid = (nc, 2), Block = 128. blockIdx.y == 0 prepares gate (suh_g -> xg_i8, sc_g), blockIdx.y == 1 prepares up.
__global__ void exl3_swar_i8_prep_gu_kernel(const float* __restrict__ xlat, const int32_t* __restrict__ tok,
                                            const __half* __restrict__ vec, int L, int F, int nc,
                                            int8_t* __restrict__ xg_i8, int8_t* __restrict__ xu_i8,
                                            float* __restrict__ sc_g, float* __restrict__ sc_u) {
    __shared__ float sm[kHad];
    const int r = (int) blockIdx.x;
    const int mat = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    if (r >= nc) return;
    const int nblk = L / kHad;
    const float* xrow = xlat + (size_t) tok[r] * (size_t) L;
    const __half* suh = vec + (mat ? (L + F) : 0);
    float vals[32];
    float amax = 0.f;
    for (int b = 0; b < nblk; ++b) {
        const int idx = b * kHad + tid;
        const float v = fwht128(xrow[idx] * __half2float(suh[idx]), sm, tid);
        vals[b] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    amax = block_reduce_max_128(amax, sm, tid);
    const float sc = amax > 0.f ? (amax * (1.0f / 127.0f)) : 0.f;
    const float inv = amax > 0.f ? (127.0f / amax) : 0.f;
    int8_t* dst = (mat == 0 ? xg_i8 : xu_i8) + (size_t) r * (size_t) L;
    if (tid == 0) (mat == 0 ? sc_g : sc_u)[r] = sc;
    for (int b = 0; b < nblk; ++b) {
        const int q = __float2int_rn(fminf(fmaxf(vals[b] * inv, -127.0f), 127.0f));
        dst[b * kHad + tid] = (int8_t) q;
    }
}

// Grid = (nc), Block = 128. Fused gate/up output Hadamard + svh + clamped SwiGLU + suh_dn + down input Hadamard + INT8 quant.
__global__ void exl3_swar_i8_mid_swiglu_kernel(const int32_t* __restrict__ gate_i32,
                                               const int32_t* __restrict__ up_i32,
                                               const float* __restrict__ sc_g, const float* __restrict__ sc_u,
                                               const __half* __restrict__ vec, int L, int F, int nc,
                                               float sw_gu, float limit,
                                               int8_t* __restrict__ h_i8, float* __restrict__ sc_h) {
    __shared__ float sm[kHad];
    const int r = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (r >= nc) return;
    const int nblk = F / kHad;
    const __half* svh_g = vec + L;
    const __half* svh_u = vec + 2 * L + F;
    const __half* suh_d = vec + 2 * (L + F);
    const float sg = sw_gu * sc_g[r];
    const float su = sw_gu * sc_u[r];
    const int32_t* grow = gate_i32 + (size_t) r * (size_t) F;
    const int32_t* urow = up_i32 + (size_t) r * (size_t) F;
    float vals[32];
    float amax = 0.f;
    for (int b = 0; b < nblk; ++b) {
        const int idx = b * kHad + tid;
        float g = fwht128((float) grow[idx] * sg, sm, tid) * __half2float(svh_g[idx]);
        float u = fwht128((float) urow[idx] * su, sm, tid) * __half2float(svh_u[idx]);
        if (limit > 0.f) {
            g = fminf(g, limit);
            u = fminf(fmaxf(u, -limit), limit);
        }
        const float h = (g / (1.f + expf(-g))) * u;
        const float hr = fwht128(h * __half2float(suh_d[idx]), sm, tid);
        vals[b] = hr;
        amax = fmaxf(amax, fabsf(hr));
    }
    amax = block_reduce_max_128(amax, sm, tid);
    const float sc = amax > 0.f ? (amax * (1.0f / 127.0f)) : 0.f;
    const float inv = amax > 0.f ? (127.0f / amax) : 0.f;
    int8_t* dst = h_i8 + (size_t) r * (size_t) F;
    if (tid == 0) sc_h[r] = sc;
    for (int b = 0; b < nblk; ++b) {
        const int q = __float2int_rn(fminf(fmaxf(vals[b] * inv, -127.0f), 127.0f));
        dst[b * kHad + tid] = (int8_t) q;
    }
}

// Grid = (L / 128, nc), Block = 128. In-place int32 -> float Hadamard output + svh_dn.
__global__ void exl3_swar_i8_out_kernel(int32_t* __restrict__ dn_i32_inplace, const float* __restrict__ sc_h,
                                        const __half* __restrict__ vec, int L, int F, int nc, float sw_dn) {
    __shared__ float sm[kHad];
    const int b = (int) blockIdx.x;
    const int r = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    if (r >= nc) return;
    const __half* svh_d = vec + 2 * (L + F) + F;
    const int idx = b * kHad + tid;
    const size_t pos = (size_t) r * (size_t) L + (size_t) idx;
    const float v = fwht128((float) dn_i32_inplace[pos] * (sw_dn * sc_h[r]), sm, tid) * __half2float(svh_d[idx]);
    ((float*) dn_i32_inplace)[pos] = v;
}

template<int W>
inline void launch_swar_i8_pair(int n, const uint32_t* w0, int8_t* dst0, const uint32_t* w1, int8_t* dst1,
                                int n_in, int n_out, int n_mat, cudaStream_t s) {
    const int warps = (n_in >> 4) * (n_out >> 4) * n_mat;
    const unsigned grid = (unsigned) ((warps + 7) / 8);
    switch (n) {
#define CASE_N(R) \
    case R: exl3_dequant_swar_i8_kernel<R, W><<<grid, 256, 0, s>>>(w0, dst0, w1, dst1, n_in, n_out, n_mat); break;
        CASE_N(16) CASE_N(18) CASE_N(20) CASE_N(22) CASE_N(24) CASE_N(26) CASE_N(28) CASE_N(30) CASE_N(32)
        CASE_N(34) CASE_N(36) CASE_N(38) CASE_N(40) CASE_N(42) CASE_N(44) CASE_N(46) CASE_N(48) CASE_N(50)
        CASE_N(52) CASE_N(54) CASE_N(56) CASE_N(58) CASE_N(60) CASE_N(62) CASE_N(64)
#undef CASE_N
        default: break;
    }
}

}  // namespace
}  // namespace basalt::kernels
