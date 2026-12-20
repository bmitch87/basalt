// src/models/mistral5/kernels/sdsa_nvfp4.cuh - Hadamard-rotated NVFP4 KV row writer for Mistral 5 SDSA.
#pragma once

#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace basalt::models::mistral5 {
namespace {

__device__ void kv_store_nvfp4_stage(const float* k, const float* v, int64_t ld, const int32_t* pos,
                                      uint8_t* cache, int64_t cs) {
    __shared__ float xs[kSdsaHeadDim];
    const int r = blockIdx.x, d = threadIdx.x;
    uint8_t* row = cache + (size_t) pos[r] * cs;
    for (int part = 0; part < 2; ++part) {
        const float y = ::basalt::kernels::kv4_hadamard256((part ? v : k)[(size_t) r * ld + d], xs, d);
        const uint32_t sc = ::basalt::kernels::kv4_group_scale(::basalt::kernels::kv4_amax16(y));
        const uint32_t code = ::basalt::kernels::kv4_group_code(y, ::basalt::kernels::kv4_e4m3_value(sc));
        const uint32_t next = __shfl_down_sync(0xffffffffu, code, 1);
        if (!(d & 1)) row[part * 128 + d / 2] = (uint8_t) (code | (next << 4));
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
