// src/models/mistral5/kernels/iq_deq_w4.cu - fast sm_120a GGUF IQ -> block_mxfp4 expert dequantizer
// for Mistral 5 prefill using hardware cvt.rn.satfinite.e2m1x2.f32 and coalesced global stores.
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace basalt::models::mistral5 {
namespace {

__device__ __forceinline__ uint8_t cvt_e2m1x2_f32_hw(float lo, float hi) {
    uint32_t out;
    asm("{\n.reg .b8 b;\ncvt.rn.satfinite.e2m1x2.f32 b, %2, %1;\ncvt.u32.u8 %0, b;\n}\n"
        : "=r"(out)
        : "f"(lo), "f"(hi));
    return (uint8_t) out;
}

__device__ __forceinline__ void store_mxfp4_ib8_hw(const float v[8], uint8_t* dst_sb, int lane, uint8_t* s_b) {
    const int il = lane >> 3, ib = lane & 7;
    float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                       fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
    uint8_t eb = 0u;
    float inv = 0.0f;
    if (amax > 0.0f) {
        const float ratio = amax * (1.0f / 6.0f);
        const uint32_t bits = __float_as_uint(ratio);
        int exp = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        if (exp < -126) exp = -126;
        if (exp > 127) exp = 127;
        eb = (uint8_t) (exp + 127);
        inv = __uint_as_float((uint32_t) (254 - eb) << 23);
    }
    const uint32_t b0 = cvt_e2m1x2_f32_hw(v[0] * inv, __shfl_xor_sync(0xffffffffu, v[0] * inv, 16));
    const uint32_t b1 = cvt_e2m1x2_f32_hw(v[1] * inv, __shfl_xor_sync(0xffffffffu, v[1] * inv, 16));
    const uint32_t b2 = cvt_e2m1x2_f32_hw(v[2] * inv, __shfl_xor_sync(0xffffffffu, v[2] * inv, 16));
    const uint32_t b3 = cvt_e2m1x2_f32_hw(v[3] * inv, __shfl_xor_sync(0xffffffffu, v[3] * inv, 16));
    const uint32_t b4 = cvt_e2m1x2_f32_hw(v[4] * inv, __shfl_xor_sync(0xffffffffu, v[4] * inv, 16));
    const uint32_t b5 = cvt_e2m1x2_f32_hw(v[5] * inv, __shfl_xor_sync(0xffffffffu, v[5] * inv, 16));
    const uint32_t b6 = cvt_e2m1x2_f32_hw(v[6] * inv, __shfl_xor_sync(0xffffffffu, v[6] * inv, 16));
    const uint32_t b7 = cvt_e2m1x2_f32_hw(v[7] * inv, __shfl_xor_sync(0xffffffffu, v[7] * inv, 16));
    if (il < 2) {
        uint8_t* out = s_b + ib * 17;
        if (il == 0) out[0] = eb;
        uint8_t* q = out + 1 + (il << 3);
        q[0] = (uint8_t) b0;
        q[1] = (uint8_t) b1;
        q[2] = (uint8_t) b2;
        q[3] = (uint8_t) b3;
        q[4] = (uint8_t) b4;
        q[5] = (uint8_t) b5;
        q[6] = (uint8_t) b6;
        q[7] = (uint8_t) b7;
    }
    __syncwarp();
    const uint32_t* s_u32 = reinterpret_cast<const uint32_t*>(s_b);
    uint32_t* d_u32 = reinterpret_cast<uint32_t*>(dst_sb);
    d_u32[lane] = s_u32[lane];
    if (lane < 2) d_u32[lane + 32] = s_u32[lane + 32];
    __syncwarp();
}

template<int TY>
struct GridWords {
    static constexpr int value = (TY == 22 || TY == 19 || TY == 29) ? 2048 :
                                 (TY == 17) ? 1024 :
                                 (TY == 16 || TY == 21) ? 512 : 256;
};

template<int TY>
__global__ void __launch_bounds__(256) deq_mxfp4_iq_hw_kernel(
        const unsigned long long* __restrict__ ptrs, size_t mat_off, int64_t sbs_per_exp,
        uint8_t* __restrict__ dst_base, size_t dst_stride) {
    __shared__ uint32_t s_grid[GridWords<TY>::value];
    __shared__ uint8_t s_ksigns[128];
    __shared__ __align__(4) uint8_t s_out[8][136];
    const int tid = threadIdx.x;
    if constexpr (TY == 16) {
        const uint2* src = (const uint2*) iq2xxs_grid;
        uint2* dst = (uint2*) s_grid;
        for (int i = tid; i < 256; i += 256) dst[i] = src[i];
    } else if constexpr (TY == 17) {
        const uint2* src = (const uint2*) iq2xs_grid;
        uint2* dst = (uint2*) s_grid;
        for (int i = tid; i < 512; i += 256) dst[i] = src[i];
    } else if constexpr (TY == 22) {
        const uint2* src = (const uint2*) iq2s_grid;
        uint2* dst = (uint2*) s_grid;
        for (int i = tid; i < 1024; i += 256) dst[i] = src[i];
    } else if constexpr (TY == 18) {
        s_grid[tid] = iq3xxs_grid[tid];
    } else if constexpr (TY == 21) {
        for (int i = tid; i < 512; i += 256) s_grid[i] = iq3s_grid[i];
    } else if constexpr (TY == 19 || TY == 29) {
        const uint2* src = (const uint2*) iq1s_grid_gpu;
        uint2* dst = (uint2*) s_grid;
        for (int i = tid; i < 1024; i += 256) dst[i] = src[i];
    }
    if constexpr (TY == 16 || TY == 17 || TY == 18) {
        if (tid < 128) s_ksigns[tid] = ksigns_iq2xs[tid];
    }
    __syncthreads();

    const int e = blockIdx.y;
    const void* vx = (const uint8_t*) ptrs[e] + mat_off;
    uint8_t* dst_mat = dst_base + (size_t) e * dst_stride;
    const int warp = tid >> 5, lane = tid & 31;
    const int il = lane >> 3, ib = lane & 7;

    for (int64_t ibs = (int64_t) blockIdx.x * 8 + warp; ibs < sbs_per_exp; ibs += (int64_t) gridDim.x * 8) {
        float v[8];
        if constexpr (TY == 16) {
            const block_iq2_xxs* x = (const block_iq2_xxs*) vx;
            const uint16_t* q2 = x[ibs].qs + 4 * ib;
            const uint8_t* aux8 = (const uint8_t*) q2;
            const uint2 g = ((const uint2*) s_grid)[aux8[il]];
            const uint32_t aux32 = q2[2] | ((uint32_t) q2[3] << 16);
            const float d = (float) x[ibs].d * (0.5f + (aux32 >> 28)) * 0.25f;
            const uint8_t signs = s_ksigns[(aux32 >> (7 * il)) & 127];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g0 = (float) ((g.x >> (8 * j)) & 0xffu);
                const float g1 = (float) ((g.y >> (8 * j)) & 0xffu);
                v[j + 0] = __uint_as_float(__float_as_uint(d * g0) ^ (((signs >> j) & 1u) << 31));
                v[j + 4] = __uint_as_float(__float_as_uint(d * g1) ^ (((signs >> (j + 4)) & 1u) << 31));
            }
        } else if constexpr (TY == 17) {
            const block_iq2_xs* x = (const block_iq2_xs*) vx;
            const uint16_t* q2 = x[ibs].qs + 4 * ib;
            const uint2 g = ((const uint2*) s_grid)[q2[il] & 511];
            const float d = (float) x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> (4 * (il >> 1))) & 0xf)) * 0.25f;
            const uint8_t signs = s_ksigns[q2[il] >> 9];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g0 = (float) ((g.x >> (8 * j)) & 0xffu);
                const float g1 = (float) ((g.y >> (8 * j)) & 0xffu);
                v[j + 0] = __uint_as_float(__float_as_uint(d * g0) ^ (((signs >> j) & 1u) << 31));
                v[j + 4] = __uint_as_float(__float_as_uint(d * g1) ^ (((signs >> (j + 4)) & 1u) << 31));
            }
        } else if constexpr (TY == 22) {
            const block_iq2_s* x = (const block_iq2_s*) vx;
            const uint2 g = ((const uint2*) s_grid)[x[ibs].qs[4 * ib + il] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 0x300)];
            const float d = (float) x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> (4 * (il >> 1))) & 0xf)) * 0.25f;
            const uint8_t signs = x[ibs].qs[QK_K / 8 + 4 * ib + il];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g0 = (float) ((g.x >> (8 * j)) & 0xffu);
                const float g1 = (float) ((g.y >> (8 * j)) & 0xffu);
                v[j + 0] = __uint_as_float(__float_as_uint(d * g0) ^ (((signs >> j) & 1u) << 31));
                v[j + 4] = __uint_as_float(__float_as_uint(d * g1) ^ (((signs >> (j + 4)) & 1u) << 31));
            }
        } else if constexpr (TY == 18) {
            const block_iq3_xxs* x = (const block_iq3_xxs*) vx;
            const uint8_t* q3 = x[ibs].qs + 8 * ib;
            const uint16_t* gas = (const uint16_t*) (x[ibs].qs + QK_K / 4) + 2 * ib;
            const uint8_t* g1 = (const uint8_t*) (s_grid + q3[2 * il + 0]);
            const uint8_t* g2 = (const uint8_t*) (s_grid + q3[2 * il + 1]);
            const uint32_t aux32 = gas[0] | ((uint32_t) gas[1] << 16);
            const float d = (float) x[ibs].d * (0.5f + (aux32 >> 28)) * 0.5f;
            const uint8_t signs = s_ksigns[(aux32 >> (7 * il)) & 127];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j + 0] = d * (float) g1[j] * ((signs & (1u << (j + 0))) ? -1.f : 1.f);
                v[j + 4] = d * (float) g2[j] * ((signs & (1u << (j + 4))) ? -1.f : 1.f);
            }
        } else if constexpr (TY == 21) {
            const block_iq3_s* x = (const block_iq3_s*) vx;
            const uint8_t* qs = x[ibs].qs + 8 * ib;
            const uint8_t* g1 = (const uint8_t*) (s_grid + (qs[2 * il + 0] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 256)));
            const uint8_t* g2 = (const uint8_t*) (s_grid + (qs[2 * il + 1] | ((x[ibs].qh[ib] << (7 - 2 * il)) & 256)));
            const float d = (float) x[ibs].d * (1 + 2 * ((x[ibs].scales[ib >> 1] >> (4 * (ib & 1))) & 0xf));
            const uint8_t signs = x[ibs].signs[4 * ib + il];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j + 0] = d * (float) g1[j] * ((signs & (1u << (j + 0))) ? -1.f : 1.f);
                v[j + 4] = d * (float) g2[j] * ((signs & (1u << (j + 4))) ? -1.f : 1.f);
            }
        } else if constexpr (TY == 19) {
            const block_iq1_s* x = (const block_iq1_s*) vx;
            const int qh = x[ibs].qh[ib];
            const float delta = (qh & 0x8000) ? (-1.f - IQ1S_DELTA) : (-1.f + IQ1S_DELTA);
            const float d = (float) x[ibs].d * (2 * ((qh >> 12) & 7) + 1);
            const float dd = d * delta;
            const uint32_t g0 = s_grid[x[ibs].qs[4 * ib + il] | (((qh >> (3 * il)) & 7) << 8)];
            const uint32_t lo = g0 & 0x0f0f0f0fu, hi = (g0 >> 4) & 0x0f0f0f0fu;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j + 0] = fmaf(d, (float) ((lo >> (8 * j)) & 0xffu), dd);
                v[j + 4] = fmaf(d, (float) ((hi >> (8 * j)) & 0xffu), dd);
            }
        } else if constexpr (TY == 29) {
            const block_iq1_m* x = (const block_iq1_m*) vx;
            const uint16_t* sc = (const uint16_t*) x[ibs].scales;
            iq1m_scale_t scale;
            scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
            const int64_t ib16 = 2 * ib + (il >> 1);
            const float d = (float) scale.f16 * (2 * ((sc[ib16 >> 2] >> (3 * (ib16 & 3))) & 0x7) + 1);
            const float delta = (x[ibs].qh[ib16] & (0x08 << (4 * (il & 1)))) ? (-1.f - IQ1M_DELTA) : (-1.f + IQ1M_DELTA);
            const uint32_t g0 = s_grid[x[ibs].qs[4 * ib + il] | (((x[ibs].qh[ib16] >> (4 * (il & 1))) & 7) << 8)];
            const uint32_t grid32[2] = {g0 & 0x0f0f0f0fu, (g0 >> 4) & 0x0f0f0f0fu};
            const int8_t* q = (const int8_t*) grid32;
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = d * ((float) q[j] + delta);
        }
        store_mxfp4_ib8_hw(v, dst_mat + ibs * 136, lane, s_out[warp]);
    }
}

}  // namespace

bool mistral5_deq_experts_mxfp4_hw(int t, const unsigned long long* ptrs, size_t mat_off, int n_exp,
                                   int64_t n_rows, int64_t n_cols, void* dst, size_t dst_stride, void* stream) {
    if (n_exp <= 0 || n_rows <= 0 || n_cols <= 0) return true;
    static const int max_bpe = [] {
        const char* s = std::getenv("BASALT_M5_W4_BPE");
        const int v = s ? std::atoi(s) : 64;
        return v >= 1 && v <= 512 ? v : 64;
    }();
    const int64_t sbs_per_exp = n_rows * (n_cols / 256);
    const unsigned blocks_per_exp = (unsigned) std::min<int64_t>((sbs_per_exp + 7) / 8, max_bpe);
    const dim3 grid(blocks_per_exp, (unsigned) n_exp);
    cudaStream_t s = (cudaStream_t) stream;
    uint8_t* dst_b = static_cast<uint8_t*>(dst);
    switch (t) {
        case 16: deq_mxfp4_iq_hw_kernel<16><<<grid, 256, 0, s>>>(ptrs, mat_off, sbs_per_exp, dst_b, dst_stride); break;
        case 17: deq_mxfp4_iq_hw_kernel<17><<<grid, 256, 0, s>>>(ptrs, mat_off, sbs_per_exp, dst_b, dst_stride); break;
        case 18: deq_mxfp4_iq_hw_kernel<18><<<grid, 256, 0, s>>>(ptrs, mat_off, sbs_per_exp, dst_b, dst_stride); break;
        case 19: deq_mxfp4_iq_hw_kernel<19><<<grid, 256, 0, s>>>(ptrs, mat_off, sbs_per_exp, dst_b, dst_stride); break;
        case 21: deq_mxfp4_iq_hw_kernel<21><<<grid, 256, 0, s>>>(ptrs, mat_off, sbs_per_exp, dst_b, dst_stride); break;
        case 22: deq_mxfp4_iq_hw_kernel<22><<<grid, 256, 0, s>>>(ptrs, mat_off, sbs_per_exp, dst_b, dst_stride); break;
        case 29: deq_mxfp4_iq_hw_kernel<29><<<grid, 256, 0, s>>>(ptrs, mat_off, sbs_per_exp, dst_b, dst_stride); break;
        default: return false;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "mistral5_deq_experts_mxfp4_hw: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace basalt::models::mistral5
