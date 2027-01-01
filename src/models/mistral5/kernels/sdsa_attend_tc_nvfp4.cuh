// src/models/mistral5/kernels/sdsa_attend_tc_nvfp4.cuh - SM120 native mxf4nvf4 (m16n8k64 e2m1 x e2m1, UE4M3
// scale_vec::4X) QK^T + hardware kv4_decode8 (cvt.rn.f16x2.e2m1x2) in-register transposed FP16 PV whole-row sparse
// attention for Mistral 5 --kv nvfp4.
#pragma once

#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/throw.hpp"
#include "sdsa_attend.cuh"
#include "sdsa_attend_tc.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

namespace basalt::models::mistral5 {
namespace {

// 16-byte-chunk XOR swizzle on 128-byte (8 x 16B) NVFP4 code rows to avoid SMEM bank conflicts.
__device__ __forceinline__ int tc_nv4_swz(int row, int byte_off) {
    return (byte_off & ~15) ^ ((row & 7) << 4) | (byte_off & 15);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__device__ __forceinline__ void tc_mma_nvfp4(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                             uint32_t sfa, uint32_t sfb) {
    constexpr unsigned short kId = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sfa), "h"(kId), "h"(kId), "r"(sfb), "h"(kId), "h"(kId));
}

__device__ __forceinline__ uint32_t tc_pack_e2m1x8(float4 f0, float4 f1, float inv) {
    uint32_t out;
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n"
        "}\n"
        : "=r"(out)
        : "f"(f0.x * inv), "f"(f0.y * inv), "f"(f0.z * inv), "f"(f0.w * inv),
          "f"(f1.x * inv), "f"(f1.y * inv), "f"(f1.z * inv), "f"(f1.w * inv));
    return out;
}
#endif

// Compact SMEM for NVFP4 TC attention (~20.6 KiB for MAX_H=16, ~16.8 KiB for MAX_H=8 -> 4+ CTAs/SM in 100 KiB).
template <int MAX_H>
struct AttnTcNvfp4Smem {
    union {
        struct {
            alignas(16) uint8_t k_code[kTcKeys][128];
            alignas(16) uint8_t k_sc[kTcKeys][16];
            alignas(16) uint8_t q_code[3][MAX_H][128];
            alignas(16) uint8_t q_sc[3][MAX_H][16];
            union {
                alignas(16) float rot[8][kTcD];   // per-warp scratch during Q rotation (8 KiB)
                struct {
                    alignas(16) uint8_t v_code[kTcKeys][128];
                    alignas(16) uint8_t v_sc[kTcKeys][16];
                    union {
                        alignas(16) float s[2][MAX_H][kTcKeys];
                        alignas(16) __half p[MAX_H][kTcKeys];
                    };
                };
            };
        };
        alignas(16) float o_rot[MAX_H][kTcD];   // epilogue inverse-Hadamard scratch
    };
    float q_scale[MAX_H];
    float m[MAX_H], l[MAX_H], alpha[MAX_H];
};
static_assert(sizeof(AttnTcNvfp4Smem<8>) <= 24576, "AttnTcNvfp4Smem<8> must fit 4+ CTAs/SM in 100 KiB");
static_assert(sizeof(AttnTcNvfp4Smem<kSdsaMaxHeads>) <= 24576, "AttnTcNvfp4Smem<16> must fit 4+ CTAs/SM in 100 KiB");

// Issue 32 keys of NVFP4 K (PART=0) or V (PART=1) codes (128B/row) + UE4M3 scales (16B/row).
// 256 threads x 16B = 4,096B codes (1 cp.async.cg per thread) + 32 threads x 16B = 512B scales.
template <int PART, bool ALIGNED16>
__device__ __forceinline__ void tc_nv4_issue_part(uint8_t (*dst_c)[128], uint8_t (*dst_s)[16],
                                                  const uint8_t* __restrict__ cache, size_t rb,
                                                  const int32_t* __restrict__ sel_r, int32_t t_base, int nt, int tid,
                                                  bool use_sel) {
    const int k = tid >> 3;
    const int col = (tid & 7) * 16;
    const bool vk = k < nt;
    const int32_t idx = vk ? (use_sel ? __ldg(sel_r + t_base + k) : (t_base + k)) : 0;
    const uint8_t* row = cache + (size_t) idx * rb + PART * 128;
    const int sc = tc_nv4_swz(k, col);
    if constexpr (ALIGNED16) {
        tc_cp_async16(&dst_c[k][sc], row + col, vk ? 16 : 0);
        if (tid < kTcKeys) {
            const bool vs = tid < nt;
            const int32_t idxs = vs ? (use_sel ? __ldg(sel_r + t_base + tid) : (t_base + tid)) : 0;
            tc_cp_async16(&dst_s[tid][0], cache + (size_t) idxs * rb + 256 + PART * 16, vs ? 16 : 0);
        }
    } else {
#pragma unroll
        for (int w = 0; w < 4; ++w) tc_cp_async4(&dst_c[k][sc + 4 * w], row + col + 4 * w, vk ? 4 : 0);
        if (tid < kTcKeys) {
            const bool vs = tid < nt;
            const int32_t idxs = vs ? (use_sel ? __ldg(sel_r + t_base + tid) : (t_base + tid)) : 0;
            const uint8_t* sp = cache + (size_t) idxs * rb + 256 + PART * 16;
#pragma unroll
            for (int w = 0; w < 4; ++w) tc_cp_async4(&dst_s[tid][4 * w], sp + 4 * w, vs ? 4 : 0);
        }
    }
    tc_cp_async_commit();
}

template <int MAX_H, bool ALIGNED16>
__device__ void attend_rows_tc_nvfp4_impl(const float* __restrict__ qr, int heads, float scale,
                                          const uint8_t* __restrict__ cache, size_t rb,
                                          const int32_t* __restrict__ sel_r, int32_t nk, float* __restrict__ out, int r,
                                          AttnTcNvfp4Smem<MAX_H>& sm, bool use_sel) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int grp = warp >> 2, wq = warp & 3;

    // Prefetch tile 0 K codes + scales into sm.k_code / sm.k_sc while rotating & quantizing Q.
    tc_nv4_issue_part<0, ALIGNED16>(sm.k_code, sm.k_sc, cache, rb, sel_r, 0, min(kTcKeys, nk), tid, use_sel);

    // Hadamard-rotate Q and quantize into 2-term residual NVFP4 (Q_hi + Q_lo) with per-head normalization.
    const float scale_log2 = scale * kTcLog2e;
#pragma unroll
    for (int hi = 0; hi < MAX_H / 8; ++hi) {
        const int h = warp + hi * 8;
        const int gb = lane >> 1;      // 0..15 (16-dim scale group)
        const int half_g = lane & 1;   // 0..1 (8 dims per lane)
        const int coff = tc_nv4_swz(h, gb * 8 + half_g * 4);
        if (h < heads) {
            float v[8];
            rotate_head(qr + (size_t) h * kTcD, v, lane);
            float q_amax = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) q_amax = fmaxf(q_amax, fabsf(v[i]));
            q_amax = tc_red_max<32>(q_amax);
            const float q_norm = fmaxf(q_amax, kTcMinAmax);
            const float q_inv = (q_amax > 0.f) ? (1.0f / q_norm) : 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) sm.rot[warp][32 * i + lane] = v[i] * q_inv;
            if (lane == 0) sm.q_scale[h] = (q_amax > 0.f) ? (q_norm * scale_log2) : 0.0f;
            __syncwarp();

            const int d0 = gb * 16 + half_g * 8;
            float4 r0 = *reinterpret_cast<const float4*>(&sm.rot[warp][d0]);
            float4 r1 = *reinterpret_cast<const float4*>(&sm.rot[warp][d0 + 4]);
#pragma unroll
            for (int term = 0; term < 3; ++term) {
                float a = fmaxf(fmaxf(fabsf(r0.x), fabsf(r0.y)), fmaxf(fabsf(r0.z), fabsf(r0.w)));
                a = fmaxf(a, fmaxf(fmaxf(fabsf(r1.x), fabsf(r1.y)), fmaxf(fabsf(r1.z), fabsf(r1.w))));
                a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
                uint32_t sc = 0u, cc = 0u;
                if (a > 0.f) {
                    sc = bk::kv4_group_scale(a);
                    const float inv = 1.0f / bk::kv4_e4m3_value(sc);
                    cc = tc_pack_e2m1x8(r0, r1, inv);
                }
                *reinterpret_cast<uint32_t*>(&sm.q_code[term][h][coff]) = cc;
                if (half_g == 0) sm.q_sc[term][h][gb] = (uint8_t) sc;
                if (term < 2 && sc != 0u) {
                    const uint4 dq = bk::kv4_decode8(cc, sc);
                    const float2 d01 = __half22float2(*reinterpret_cast<const __half2*>(&dq.x));
                    const float2 d23 = __half22float2(*reinterpret_cast<const __half2*>(&dq.y));
                    const float2 d45 = __half22float2(*reinterpret_cast<const __half2*>(&dq.z));
                    const float2 d67 = __half22float2(*reinterpret_cast<const __half2*>(&dq.w));
                    r0 = make_float4(r0.x - d01.x, r0.y - d01.y, r0.z - d23.x, r0.w - d23.y);
                    r1 = make_float4(r1.x - d45.x, r1.y - d45.y, r1.z - d67.x, r1.w - d67.y);
                }
            }
        } else {
#pragma unroll
            for (int term = 0; term < 3; ++term) {
                *reinterpret_cast<uint32_t*>(&sm.q_code[term][h][coff]) = 0u;
                if (half_g == 0) sm.q_sc[term][h][gb] = 0u;
            }
            if (lane == 0) sm.q_scale[h] = 0.0f;
        }
    }
    if (tid < MAX_H) {
        sm.m[tid] = -INFINITY;
        sm.l[tid] = 0.f;
    }

    constexpr int kORegs = (MAX_H == 8) ? 2 : 4;
    float o[4][kORegs] = {};
    const int sfa_row = ((lane & 1) << 3) | g;

    for (int32_t t0 = 0; t0 < nk; t0 += kTcKeys) {
        tc_cp_async_wait_all();
        __syncthreads();   // K[t0] + k_sc[t0] ready; rot / prev V dead

        const int nt_cur = min(kTcKeys, nk - t0);
        tc_nv4_issue_part<1, ALIGNED16>(sm.v_code, sm.v_sc, cache, rb, sel_r, t0, nt_cur, tid, use_sel);

        // QK^T: 2 native mxf4nvf4 m16n8k64 steps per 128-dim warp group, accumulating Q_hi + Q_lo into acc[4].
        {
            const int kb = wq * 8 + g;
            const int kk = wq * 8 + 2 * t;
            float acc[4] = {};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int bbase = grp * 64 + ks * 32;
                const int sbase = grp * 8 + ks * 4;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.k_code[kb][tc_nv4_swz(kb, bbase + 4 * t)]);
                const uint32_t b1 =
                    *reinterpret_cast<const uint32_t*>(&sm.k_code[kb][tc_nv4_swz(kb, bbase + 16 + 4 * t)]);
                const uint32_t sfb = *reinterpret_cast<const uint32_t*>(&sm.k_sc[kb][sbase]);

                const int q0_g = tc_nv4_swz(g, bbase + 4 * t);
                const int q1_g = tc_nv4_swz(g, bbase + 16 + 4 * t);
                const int q0_g8 = (MAX_H > 8) ? tc_nv4_swz(g + 8, bbase + 4 * t) : 0;
                const int q1_g8 = (MAX_H > 8) ? tc_nv4_swz(g + 8, bbase + 16 + 4 * t) : 0;

#pragma unroll
                for (int term = 0; term < 3; ++term) {
                    const uint32_t aq[4] = {
                        *reinterpret_cast<const uint32_t*>(&sm.q_code[term][g][q0_g]),
                        (MAX_H > 8) ? *reinterpret_cast<const uint32_t*>(&sm.q_code[term][g + 8][q0_g8]) : 0u,
                        *reinterpret_cast<const uint32_t*>(&sm.q_code[term][g][q1_g]),
                        (MAX_H > 8) ? *reinterpret_cast<const uint32_t*>(&sm.q_code[term][g + 8][q1_g8]) : 0u,
                    };
                    const uint32_t sfa =
                        (MAX_H > 8 || sfa_row < 8) ? *reinterpret_cast<const uint32_t*>(&sm.q_sc[term][sfa_row][sbase]) : 0u;
                    tc_mma_nvfp4(acc, aq, b0, b1, sfa, sfb);
                }
            }
            const float qs0 = sm.q_scale[g];
            sm.s[grp][g][kk] = acc[0] * qs0;
            sm.s[grp][g][kk + 1] = acc[1] * qs0;
            if constexpr (MAX_H > 8) {
                const float qs1 = sm.q_scale[g + 8];
                sm.s[grp][g + 8][kk] = acc[2] * qs1;
                sm.s[grp][g + 8][kk + 1] = acc[3] * qs1;
            }
        }
        __syncthreads();   // sm.s ready; all warps done reading sm.k_code / sm.k_sc

        // Half-warp parallel online softmax -> FP16 sm.p (unioned with sm.s; sync after reading sm.s).
        {
            const int sm_h = tid >> 4;
            const int sm_kp = (tid & 15) * 2;
            float sv0 = -INFINITY, sv1 = -INFINITY;
            if (sm_h < MAX_H) {
                const float2 s0 = *reinterpret_cast<const float2*>(&sm.s[0][sm_h][sm_kp]);
                const float2 s1 = *reinterpret_cast<const float2*>(&sm.s[1][sm_h][sm_kp]);
                const bool live = sm_h < heads;
                sv0 = (live && sm_kp < nt_cur) ? (s0.x + s1.x) : -INFINITY;
                sv1 = (live && sm_kp + 1 < nt_cur) ? (s0.y + s1.y) : -INFINITY;
            }
            __syncthreads();   // sm.s fully read before sm.p reuses its union storage
            if (sm_h < MAX_H) {
                const float mx = tc_red_max<16>(fmaxf(sv0, sv1));
                const float mo = sm.m[sm_h];
                const float mn = fmaxf(mo, mx);
                const float pv0 = (sv0 == -INFINITY) ? 0.f : tc_exp2(sv0 - mn);
                const float pv1 = (sv1 == -INFINITY) ? 0.f : tc_exp2(sv1 - mn);
                const float ps = tc_red_sum<16>(pv0 + pv1);
                const __half2 ph = __floats2half2_rn(pv0, pv1);
                *reinterpret_cast<uint32_t*>(&sm.p[sm_h][sm_kp]) = *reinterpret_cast<const uint32_t*>(&ph);
                if ((tid & 15) == 0) {
                    const float a = (mo == -INFINITY) ? 0.f : tc_exp2(mo - mn);
                    sm.alpha[sm_h] = a;
                    sm.l[sm_h] = sm.l[sm_h] * a + ps;
                    sm.m[sm_h] = mn;
                }
            }
        }
        tc_cp_async_wait_all();
        __syncthreads();   // V[t0] + v_sc[t0] and sm.p / sm.alpha ready

        const int32_t t_next = t0 + kTcKeys;
        if (t_next < nk) {
            tc_nv4_issue_part<0, ALIGNED16>(sm.k_code, sm.k_sc, cache, rb, sel_r, t_next, min(kTcKeys, nk - t_next),
                                           tid, use_sel);
        }

        // PV: hardware kv4_decode8 + in-register 32x8 transpose -> 2 x mma.m16n8k16.f16 per N-tile.
        {
            const float a0 = sm.alpha[g];
            const float a1 = (MAX_H > 8) ? sm.alpha[g + 8] : 0.f;
            const uint32_t pa0[4] = {
                *reinterpret_cast<const uint32_t*>(&sm.p[g][2 * t]),
                (MAX_H > 8) ? *reinterpret_cast<const uint32_t*>(&sm.p[g + 8][2 * t]) : 0u,
                *reinterpret_cast<const uint32_t*>(&sm.p[g][8 + 2 * t]),
                (MAX_H > 8) ? *reinterpret_cast<const uint32_t*>(&sm.p[g + 8][8 + 2 * t]) : 0u,
            };
            const uint32_t pa1[4] = {
                *reinterpret_cast<const uint32_t*>(&sm.p[g][16 + 2 * t]),
                (MAX_H > 8) ? *reinterpret_cast<const uint32_t*>(&sm.p[g + 8][16 + 2 * t]) : 0u,
                *reinterpret_cast<const uint32_t*>(&sm.p[g][24 + 2 * t]),
                (MAX_H > 8) ? *reinterpret_cast<const uint32_t*>(&sm.p[g + 8][24 + 2 * t]) : 0u,
            };
            const int kv = ((g >> 1) << 3) + 2 * t + (g & 1);
            const int g_odd = g & 1;
            const int b0_bit = (g >> 1) & 1;
            const int b1_bit = (g >> 2) & 1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o[j][0] *= a0;
                o[j][1] *= a0;
                if constexpr (MAX_H > 8) {
                    o[j][2] *= a1;
                    o[j][3] *= a1;
                }
                const int dcol = grp * 128 + wq * 32 + j * 8;
                const uint32_t vc = *reinterpret_cast<const uint32_t*>(&sm.v_code[kv][tc_nv4_swz(kv, dcol >> 1)]);
                const uint32_t vs = sm.v_sc[kv][dcol >> 4];
                const uint4 vd = bk::kv4_decode8(vc, vs);

                // Step 1: pair keys (2t, 2t+1) across lane ^ 4; even g keeps even dims, odd g keeps odd dims.
                const uint32_t pr0 = __shfl_xor_sync(0xffffffffu, vd.x, 4);
                const uint32_t pr1 = __shfl_xor_sync(0xffffffffu, vd.y, 4);
                const uint32_t pr2 = __shfl_xor_sync(0xffffffffu, vd.z, 4);
                const uint32_t pr3 = __shfl_xor_sync(0xffffffffu, vd.w, 4);
                const uint32_t p0 = g_odd ? __byte_perm(pr0, vd.x, 0x7632u) : __byte_perm(vd.x, pr0, 0x5410u);
                const uint32_t p1 = g_odd ? __byte_perm(pr1, vd.y, 0x7632u) : __byte_perm(vd.y, pr1, 0x5410u);
                const uint32_t p2 = g_odd ? __byte_perm(pr2, vd.z, 0x7632u) : __byte_perm(vd.z, pr2, 0x5410u);
                const uint32_t p3 = g_odd ? __byte_perm(pr3, vd.w, 0x7632u) : __byte_perm(vd.w, pr3, 0x5410u);

                // Step 2: 4x4 transpose across 8-key blocks (XOR 16 then XOR 8).
                const uint32_t x0 = __shfl_xor_sync(0xffffffffu, b1_bit ? p0 : p2, 16);
                const uint32_t x1 = __shfl_xor_sync(0xffffffffu, b1_bit ? p1 : p3, 16);
                const uint32_t q0 = b1_bit ? x0 : p0;
                const uint32_t q1 = b1_bit ? p2 : x0;
                const uint32_t q2 = b1_bit ? x1 : p1;
                const uint32_t q3 = b1_bit ? p3 : x1;

                const uint32_t y0 = __shfl_xor_sync(0xffffffffu, b0_bit ? q0 : q2, 8);
                const uint32_t y1 = __shfl_xor_sync(0xffffffffu, b0_bit ? q1 : q3, 8);
                const uint32_t b0_0 = b0_bit ? y0 : q0;
                const uint32_t b1_0 = b0_bit ? q2 : y0;
                const uint32_t b0_1 = b0_bit ? y1 : q1;
                const uint32_t b1_1 = b0_bit ? q3 : y1;

                if constexpr (MAX_H == 8) {
                    float oc[4] = {o[j][0], o[j][1], 0.f, 0.f};
                    mma_f16(oc, pa0, b0_0, b1_0);
                    mma_f16(oc, pa1, b0_1, b1_1);
                    o[j][0] = oc[0];
                    o[j][1] = oc[1];
                } else {
                    mma_f16(o[j], pa0, b0_0, b1_0);
                    mma_f16(o[j], pa1, b0_1, b1_1);
                }
            }
        }
    }

    // Epilogue: normalize into sm.o_rot (reusing dead union storage), inverse-Hadamard, and write out.
    __syncthreads();
    const float inv_l0 = 1.0f / sm.l[g];
    const float inv_l1 = (MAX_H > 8 && g + 8 < heads) ? (1.0f / sm.l[g + 8]) : 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = grp * 128 + wq * 32 + j * 8 + 2 * t;
        if (g < heads)
            *reinterpret_cast<float2*>(&sm.o_rot[g][d]) = make_float2(o[j][0] * inv_l0, o[j][1] * inv_l0);
        if constexpr (MAX_H > 8) {
            if (g + 8 < heads)
                *reinterpret_cast<float2*>(&sm.o_rot[g + 8][d]) = make_float2(o[j][2] * inv_l1, o[j][3] * inv_l1);
        }
    }
    __syncthreads();
    for (int h = warp; h < heads; h += 8) {
        float v[8];
        rotate_head(sm.o_rot[h], v, lane);
#pragma unroll
        for (int i = 0; i < 8; ++i) out[((size_t) r * heads + h) * kTcD + 32 * i + lane] = v[i];
    }
#else
    (void) qr; (void) heads; (void) scale; (void) cache; (void) rb;
    (void) sel_r; (void) nk; (void) out; (void) r; (void) sm; (void) use_sel;
#endif
}

template <int MAX_H, bool ALIGNED16>
__global__ void __launch_bounds__(kTcThreads, MAX_H == 8 ? 4 : 3) attend_rows_tc_nvfp4_kernel(
    const float* __restrict__ q, int64_t ld_q, const int32_t* __restrict__ pos, const int32_t* __restrict__ sel,
    int heads, int top_k, float scale, const uint8_t* __restrict__ cache, int64_t cs, float* __restrict__ out, int r0) {
    extern __shared__ __align__(16) uint8_t dyn_smem[];
    const int r = r0 + (int) blockIdx.x;
    const int32_t n = pos[r] + 1;
    const int32_t nk = n > top_k ? top_k : n;
    if (nk <= kAttnChunk) return;
    attend_rows_tc_nvfp4_impl<MAX_H, ALIGNED16>(q + (size_t) r * ld_q, heads, scale, cache, (size_t) cs,
                                               sel + (size_t) r * top_k, nk, out, r,
                                               *reinterpret_cast<AttnTcNvfp4Smem<MAX_H>*>(dyn_smem), n > top_k);
}

template <int MAX_H>
inline bool launch_attend_rows_tc_nvfp4(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows,
                                        int heads, int top_k, float scale, const uint8_t* cache, int64_t cs, float* out,
                                        cudaStream_t st) {
    static const bool kSm120 = [] {
        int dev = 0, maj = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        return maj >= 12;
    }();
    if (!kSm120) return false;
    const bool aligned16 = ((((uintptr_t) cache) | (size_t) cs) & 15u) == 0u;
    const size_t smem = sizeof(AttnTcNvfp4Smem<MAX_H>);
    auto run = [&](auto kernel) {
        kernel<<<(unsigned) rows, kTcThreads, smem, st>>>(q, ld_q, pos, sel, heads, top_k, scale, cache, cs, out, 0);
    };
    if (aligned16) run(attend_rows_tc_nvfp4_kernel<MAX_H, true>);
    else run(attend_rows_tc_nvfp4_kernel<MAX_H, false>);
    return true;
}

}  // namespace
}  // namespace basalt::models::mistral5
