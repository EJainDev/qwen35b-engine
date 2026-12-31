#pragma once

#include "cuda_quant_dot.cuh"

#include <cub/block/block_reduce.cuh>
#include <math_constants.h>

namespace qwen35b::cuda_control {

inline constexpr unsigned streams = 4;
inline constexpr unsigned threads = 256;

__device__ inline float warp_sum(float value) {
    for (unsigned offset = 16; offset; offset /= 2) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

template<unsigned slices = 1, bool batch = false>
__global__ void normalize(const float * input, const float * gain, unsigned width, float * result,
        cuda_quant::InputGroup * packed = nullptr) {
    if constexpr (batch) {
        input += blockIdx.y * width * streams;
        result += blockIdx.y * width * streams;
        if constexpr (slices > 1) packed += blockIdx.y * (width * streams / 32);
    }
    const auto start = (blockIdx.x / slices) * width;
    const auto lane = threadIdx.x % 32;
    const auto warp = threadIdx.x / 32;
    float sum = 0;
    for (unsigned column = threadIdx.x; column < width; column += threads) {
        const auto value = input[start + column];
        sum = fmaf(value, value, sum);
    }
    __shared__ float squares[threads / 32];
    __shared__ float inverse;
    sum = warp_sum(sum);
    if (lane == 0) {
        squares[warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        const auto total = warp_sum(lane < threads / 32 ? squares[lane] : 0.0f);
        if (lane == 0) {
            inverse = rsqrtf(total / float(width) + 1.0e-6f);
        }
    }
    __syncthreads();
    for (unsigned column = threadIdx.x + blockIdx.x % slices * threads; column < width; column += threads * slices) {
        const auto index = start + column;
        const float value = input[index] * (inverse * gain[index]);
        result[index] = value;
        if constexpr (slices > 1) {
            cuda_quant::pack_group(value, packed[index / 32], lane);
        }
    }
}

// One CTA owns an entire residual stream. Keep the eight values per
// lane in registers through the same RMS reduction as normalize(). This
// avoids a distribution launch and the four redundant RMS passes per stream.
template<bool inject>
__global__ void normalize_decode(const float * input, const float * gain, float * normalized,
        cuda_quant::InputGroup * packed, float * residual, const float * output, const float * injection) {
    constexpr unsigned width = 2048;
    constexpr unsigned items = width / threads;
    const unsigned base = blockIdx.x * width + threadIdx.x;
    const auto lane = threadIdx.x % 32;
    const auto warp = threadIdx.x / 32;
    float coefficient = 0;
    if constexpr (inject) {
        const float gate = injection[blockIdx.x];
        const float exponent = expf(-fabsf(gate));
        coefficient = 2.0f * (gate >= 0 ? 1.0f : exponent) / (1.0f + exponent);
    }
    float values[items], sum = 0;
    #pragma unroll
    for (unsigned j = 0; j < items; ++j) {
        const auto i = base + j * threads;
        float x = input[i];
        if constexpr (inject) {
            x = __fadd_rn(x, __fmul_rn(coefficient, output[threadIdx.x + j * threads]));
            residual[i] = x;
        }
        values[j] = x;
        sum = fmaf(x, x, sum);
    }
    __shared__ float squares[threads / 32], inverse;
    sum = warp_sum(sum);
    if (!lane) squares[warp] = sum;
    __syncthreads();
    if (!warp) {
        const float total = warp_sum(lane < threads / 32 ? squares[lane] : 0.f);
        if (!lane) inverse = rsqrtf(total / float(width) + 1.e-6f);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned j = 0; j < items; ++j) {
        const auto i = base + j * threads;
        const float x = values[j] * (inverse * gain[i]);
        normalized[i] = x;
        if (packed) cuda_quant::pack_group(x, packed[i / 32], lane);
    }
}

template<bool pack, bool batch = false>
__global__ void bottleneck(float * hidden, unsigned count, unsigned inject, float * injections,
        cuda_quant::InputGroup * packed, unsigned output_stride = 0) {
    if constexpr (batch) {
        hidden += blockIdx.y * (count + inject);
        injections += blockIdx.y * output_stride;
        if constexpr (pack) packed += blockIdx.y * (count / 32);
    }
    const auto i = blockIdx.x * threads + threadIdx.x;
    if (i < count) {
        const auto value = hidden[i] / streams;
        const auto activated = value / (1.0f + expf(-value));
        if constexpr (pack) {
            cuda_quant::pack_group(activated, packed[i / 32], threadIdx.x % 32);
        } else {
            hidden[i] = activated;
        }
    } else if (i < count + inject) {
        injections[i - count] = hidden[i] / streams;
    }
}

__device__ inline float add_stream(float value, float sample, float gate) {
    const float exponent = expf(-fabsf(gate));
    const float sigmoid = (gate >= 0.0f ? 1.0f : exponent) / (1.0f + exponent);
    return value + sample * sigmoid / streams;
}

// Each warp still computes a whole Q8 row, including both activation terms.
// One CTA owns a complete output packing group across all four streams.
// Keep the 128 gates local instead of materializing a full 8192-float vector.
__global__ void project_combine_q8(const std::uint8_t * weights, unsigned stride,
        const cuda_quant::InputGroup * input, const float * normalized, float * output,
        cuda_quant::InputGroup * packed) {
    constexpr unsigned width = 2048, warps = 16;
    __shared__ float gates[streams][32];
    const auto warp = threadIdx.x / 32;
    const auto lane = threadIdx.x % 32;
    #pragma unroll 2
    for (unsigned j = warp; j < streams * 32; j += warps) {
        const auto row = (j / 32) * width + blockIdx.x * 32 + j % 32;
        const auto gate = cuda_quant::packed_row_dot<Encoding::q8_0, 32, 34>(
                weights + row * stride, 256, input, lane);
        if (!lane) gates[j / 32][j % 32] = gate;
    }
    __syncthreads();
    if (!warp) {
        const auto column = blockIdx.x * 32 + lane;
        float value = 0;
        for (unsigned s = 0; s < streams; ++s)
            value = add_stream(value, normalized[s * width + column], gates[s][lane]);
        output[column] = value;
        if (packed) cuda_quant::pack_group(value, packed[blockIdx.x], lane);
    }
}

template<bool pack = false, bool batch = false>
__global__ void combine(const float * normalized, const float * gates, unsigned width, float * output,
        cuda_quant::InputGroup * packed = nullptr, unsigned output_stride = 0) {
    if constexpr (batch) {
        normalized += blockIdx.y * width * streams;
        gates += blockIdx.y * width * streams;
        output += blockIdx.y * output_stride;
        if constexpr (pack) packed += blockIdx.y * (width / 32);
    }
    const auto column = blockIdx.x * threads + threadIdx.x;
    if (column >= width) {
        return;
    }
    float value = 0;
    for (unsigned stream = 0; stream < streams; ++stream) {
        const auto i = stream * width + column;
        value = add_stream(value, normalized[i], gates[i]);
    }
    output[column] = value;
    if constexpr (pack) {
        cuda_quant::pack_group(value, packed[column / 32], threadIdx.x % 32);
    }
}

template<bool batch = false>
__global__ void distribute(float * residual, const float * output, const float * injection, unsigned width,
        unsigned injection_stride = 0) {
    if constexpr (batch) {
        residual += blockIdx.y * width * streams;
        output += blockIdx.y * width;
        injection += blockIdx.y * injection_stride;
    }
    const unsigned i = blockIdx.x * threads + threadIdx.x;
    if (i < width * streams) {
        const float gate = injection[i / width];
        const float exponent = expf(-fabsf(gate));
        const float coefficient = 2.0f * (gate >= 0.0f ? 1.0f : exponent) / (1.0f + exponent);
        residual[i] = __fadd_rn(residual[i], __fmul_rn(coefficient, output[i % width]));
    }
}

template<unsigned max_routes>
struct ExpertReduction {
    struct Route {
        float coefficient;
        unsigned row;
        bool cached;
    } routes[max_routes];
    unsigned count;
};

template<unsigned max_routes>
__global__ void apply_experts(float * residual, const float * cached, const float * cpu, const float * injection,
        unsigned width, __grid_constant__ const ExpertReduction<max_routes> reduction, float * invalid_blocks,
        unsigned mixed_stride = 0, unsigned * invalid_tile = nullptr) {
    residual += blockIdx.y * streams * width;
    injection += blockIdx.y * mixed_stride;
    const unsigned column = blockIdx.x * threads + threadIdx.x;
    bool invalid = false;
    if (column < width) {
        float output = 0;
        for (unsigned i = 0; i < reduction.count; ++i) {
            const auto route = reduction.routes[blockIdx.y * reduction.count + i];
            const auto * source = route.cached ? cached : cpu;
            output = fmaf(source[route.row * width + column], route.coefficient, output);
        }
        for (unsigned stream = 0; stream < streams; ++stream) {
            const float gate = injection[stream];
            const float exponent = expf(-fabsf(gate));
            const float coefficient = 2.0f * (gate >= 0.0f ? 1.0f : exponent) / (1.0f + exponent);
            const unsigned index = stream * width + column;
            const float value = __fadd_rn(residual[index], __fmul_rn(coefficient, output));
            residual[index] = value;
            invalid |= !isfinite(value);
        }
    }
    const bool block_invalid = __syncthreads_or(invalid);
    if (threadIdx.x == 0) {
        if (invalid_tile) {
            if (block_invalid) atomicOr(invalid_tile, 1u);
        } else {
            invalid_blocks[blockIdx.x] = block_invalid;
        }
    }
}

struct BestLogit {
    float score;
    unsigned token;
    bool invalid;
};

struct SelectLogit {
    __device__ BestLogit operator()(BestLogit a, BestLogit b) const {
        if (a.invalid != b.invalid) {
            return a.invalid ? a : b;
        }
        if (a.score != b.score) {
            return a.score > b.score ? a : b;
        }
        return a.token < b.token ? a : b;
    }
};

inline constexpr unsigned logit_blocks = 128;

__global__ void best_logits(const float * scores, unsigned count, BestLogit * partial) {
    using Reduction = cub::BlockReduce<BestLogit, threads>;
    __shared__ Reduction::TempStorage scratch;
    BestLogit best{-CUDART_INF_F, ~0u, false};
    for (unsigned i = blockIdx.x * threads + threadIdx.x; i < count; i += gridDim.x * threads) {
        const float value = scores[i];
        const bool invalid = !isfinite(value);
        best = SelectLogit{}(best, {invalid ? 0.0f : value, i, invalid});
    }
    best = Reduction(scratch).Reduce(best, SelectLogit{});
    if (threadIdx.x == 0) {
        partial[blockIdx.x] = best;
    }
}

__global__ void best_token(const BestLogit * partial, unsigned * token,
        const float * residual_validity = nullptr, unsigned validity_count = 0) {
    using Reduction = cub::BlockReduce<BestLogit, logit_blocks>;
    __shared__ Reduction::TempStorage scratch;
    auto local = partial[threadIdx.x];
    for (unsigned i = threadIdx.x; i < validity_count; i += logit_blocks) {
        local.invalid |= residual_validity[i] != 0;
    }
    const auto best = Reduction(scratch).Reduce(local, SelectLogit{});
    if (threadIdx.x == 0) {
        *token = best.invalid ? ~0u : best.token;
    }
}

}
