#pragma once

#include <cuda_fp4.h>
#include <cuda_fp8.h>

namespace qwen35b::nvfp4 {
// Each token/head stores an FP32 multiplier, then one E4M3 scale per
// 16 elements, then adjacent E2M1 pairs (even column in the low nibble).
__host__ __device__ inline float multiplier(float peak) {
    return peak > 0 ? peak / (448.f * 6.f) : 1.f;
}

__host__ __device__ inline __nv_fp8_e4m3 block_scale(float peak, float global) {
    return __nv_fp8_e4m3(peak / (6.f * global));
}

__host__ __device__ inline unsigned encode(float x, float scale) {
    return scale > 0 ? __nv_fp4_e2m1(x / scale).__x : 0;
}

__host__ __device__ inline float decode(const unsigned char * data, unsigned width,
        unsigned column, float global) {
    __nv_fp8_e4m3 scale;
    scale.__x = data[column / 16];
    __nv_fp4_e2m1 value;
    value.__x = (data[width / 16 + column / 2] >> (4 * (column % 2))) & 15;
    return (global * float(scale)) * float(value);
}
}
