// src/models/mistral5/kernels/sdsa_nvfp4.cuh - Hadamard-rotated NVFP4 KV row writer for Mistral 5 SDSA.
#pragma once

#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace basalt::models::mistral5 {
namespace {

__device__ __forceinline__ float kv4_hadamard256_fast(float y, float* xs, int d) {
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        const float b = __shfl_xor_sync(0xffffffffu, y, h);
        y = (d & h) ? (b - y) : (y + b);
    }
    __syncthreads();
    xs[d] = y;
    __syncthreads();
    const int w = d >> 5, l = d & 31;
    float t[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) t[k] = xs[k * 32 + l];
#pragma unroll
    for (int h = 1; h < 8; h <<= 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i & h) continue;
            const float a = t[i], b = t[i + h];
            t[i] = a + b;
            t[i + h] = a - b;
        }
    }
    return t[w] * 0.0625f;
}

__device__ void kv_store_nvfp4_stage(const float* k, const float* v, int64_t ld, const int32_t* pos,
                                      uint8_t* cache, int64_t cs) {
    __shared__ float xs[kSdsaHeadDim];
    const int r = blockIdx.x, d = threadIdx.x;
    uint8_t* row = cache + (size_t) pos[r] * cs;
    for (int part = 0; part < 2; ++part) {
        const float y = kv4_hadamard256_fast((part ? v : k)[(size_t) r * ld + d], xs, d);
        const uint32_t sc = ::basalt::kernels::kv4_group_scale(::basalt::kernels::kv4_amax16(y));
        const float s = ::basalt::kernels::kv4_e4m3_value(sc);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        const float qv = y / s;
        const float qv_next = __shfl_down_sync(0xffffffffu, qv, 1);
        if (!(d & 1)) {
            uint32_t packed;
            asm("{\n.reg .b8 b;\ncvt.rn.satfinite.e2m1x2.f32 b, %2, %1;\ncvt.u32.u8 %0, b;\n}\n"
                : "=r"(packed)
                : "f"(qv), "f"(qv_next));
            row[part * 128 + d / 2] = (uint8_t) packed;
        }
#else
        const uint32_t code = ::basalt::kernels::kv4_group_code(y, s);
        const uint32_t next = __shfl_down_sync(0xffffffffu, code, 1);
        if (!(d & 1)) row[part * 128 + d / 2] = (uint8_t) (code | (next << 4));
#endif
        if (!(d & 15)) row[256 + part * 16 + d / 16] = (uint8_t) sc;
    }
}

__global__ void __launch_bounds__(256) kv_store_nvfp4_kernel(const float* k, const float* v, int64_t ld,
                                                             const int32_t* pos, uint8_t* cache, int64_t cs) {
    ::basalt::kernels::pdl_wait();
    kv_store_nvfp4_stage(k, v, ld, pos, cache, cs);
}

inline void launch_kv_store_nvfp4(const float* k, const float* v, int64_t ld, const int32_t* pos, int rows,
                                  uint8_t* cache, int64_t cs, void* stream) {
    ::basalt::kernels::launch_pdl(kv_store_nvfp4_kernel, dim3(rows), dim3(256), 0, (cudaStream_t) stream,
                                  k, v, ld, pos, cache, cs);
}

}  // namespace
}  // namespace basalt::models::mistral5
