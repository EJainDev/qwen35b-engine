#pragma once

#include "cuda_quant_dot.cuh"

namespace qwen35b::cuda_recurrent {

inline constexpr unsigned width = 128;
inline constexpr unsigned key_heads = 16;
inline constexpr unsigned value_heads = 32;
inline constexpr unsigned qk_channels = 2 * key_heads * width;
inline constexpr unsigned value_channels = value_heads * width;
inline constexpr unsigned channels = qk_channels + value_channels;
inline constexpr unsigned taps = 4;
inline constexpr unsigned ring = 2 * taps; // retain the previous taps across two rejected inputs

__device__ inline float sigmoid(float value) {
    const auto ratio = expf(-fabsf(value));
    return (value >= 0.0f ? 1.0f : ratio) / (1.0f + ratio);
}

__device__ inline float warp_sum(float value) {
    for (unsigned distance = 16; distance; distance /= 2) {
        value += __shfl_down_sync(0xffffffff, value, distance);
    }
    return value;
}

__device__ inline float normalized_inverse(float value, float divisor) {
    __shared__ float partial[width / 32];
    __shared__ float inverse;
    const auto lane = threadIdx.x % 32;
    const auto warp = threadIdx.x / 32;
    const auto sum = warp_sum(value * value);
    if (lane == 0) {
        partial[warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        const auto total = warp_sum(lane < width / 32 ? partial[lane] : 0.0f);
        if (lane == 0) {
            inverse = rsqrtf(total / divisor + 1.0e-6f);
        }
    }
    __syncthreads();
    return inverse;
}

__device__ inline float transform_control(float value, unsigned row, const float * a, const float * bias) {
    if (row < value_heads) {
        return sigmoid(value);
    }
    const auto head = row - value_heads;
    const float dt = value + bias[head];
    const float positive_dt = fmaxf(dt, 0.0f) + log1pf(expf(-fabsf(dt)));
    return expf(a[head] * positive_dt);
}

inline constexpr unsigned control_rows_per_block = width / 32;
static_assert(2 * value_heads % control_rows_per_block == 0);

template<bool project_controls>
__global__ void prepare_delta(const float * packed, const float * coefficients, std::size_t position,
        float * history, float * filtered, float * beta_decay, const float * a, const float * bias,
        const std::uint8_t * control_weights = nullptr, unsigned columns = 0, unsigned row_bytes = 0,
        const cuda_quant::InputGroup * packed_source = nullptr) {
    if (blockIdx.x >= channels / width) {
        if constexpr (project_controls) {
            const auto row = (blockIdx.x - channels / width) * control_rows_per_block + threadIdx.x / 32;
            const auto lane = threadIdx.x % 32;
            const auto * weights = control_weights + std::size_t(row) * row_bytes;
            const float value = cuda_quant::packed_row_dot<Encoding::q8_0, 32, 34>(weights, columns, packed_source, lane);
            if (lane == 0) {
                beta_decay[row] = transform_control(value, row, a, bias);
            }
        } else if (threadIdx.x < 2 * value_heads) {
            const auto row = threadIdx.x;
            beta_decay[row] = transform_control(beta_decay[row], row, a, bias);
        }
        return;
    }
    const auto channel = blockIdx.x * width + threadIdx.x;
    const auto current = position % ring;
    const auto sample = packed[channel];
    history[current * channels + channel] = sample;
    float value = 0;
    #pragma unroll
    for (unsigned tap = 0; tap + 1 < taps; ++tap) {
        const auto age = taps - 1 - tap;
        if (age <= position) {
            const auto slot = (current + ring - age) % ring;
            value = fmaf(history[slot * channels + channel], coefficients[channel * taps + tap], value);
        }
    }
    value = fmaf(sample, coefficients[channel * taps + taps - 1], value);
    value *= sigmoid(value);
    if (blockIdx.x < 2 * key_heads) {
        value *= normalized_inverse(value, 1.0f);
    }
    filtered[channel] = value;
}

// For prefill, a subgroup owns one row. Fold the high warp lanes locally
// in the same order as the scalar warp reduction before using shuffles.
template<unsigned lanes>
__device__ inline float delta_sum(float (&sums)[32 / lanes]) {
    #pragma unroll
    for (unsigned offset = 16 / lanes; offset; offset /= 2) {
        #pragma unroll
        for (unsigned i = 0; i < offset; ++i) {
            sums[i] += sums[i + offset];
        }
    }
    float sum = sums[0];
    #pragma unroll
    for (unsigned distance = lanes / 2; distance; distance /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, distance, lanes);
    }
    return sum;
}

template<unsigned lanes>
__device__ inline float delta_row(const float * qkv, const float * beta_decay, unsigned row, unsigned lane,
        float (&state)[width / lanes]) {
    const auto head = row / width;
    const auto * query = qkv + (head % key_heads) * width;
    const auto * key = query + key_heads * width;
    const float decay = beta_decay[value_heads + head];
    const float beta = beta_decay[head];
    constexpr auto groups = 32 / lanes;
    float prediction[groups]{};
    #pragma unroll
    for (unsigned i = 0; i < width / lanes; ++i) {
        const auto column = lane + i * lanes;
        state[i] *= decay;
        prediction[i % groups] = fmaf(state[i], key[column], prediction[i % groups]);
    }
    const auto predicted = __shfl_sync(0xffffffff, delta_sum<lanes>(prediction), 0, lanes);
    const auto correction = beta * (qkv[qk_channels + row] - predicted);
    float response[groups]{};
    #pragma unroll
    for (unsigned i = 0; i < width / lanes; ++i) {
        const auto column = lane + i * lanes;
        const auto updated = fmaf(correction, key[column], state[i]);
        state[i] = updated;
        response[i % groups] = fmaf(updated, query[column], response[i % groups]);
    }
    return delta_sum<lanes>(response) * rsqrtf(float(width));
}

inline constexpr unsigned batch_lanes = 8;
template<bool batch = false, bool verify = false>
__global__ void delta(const float * qkv, const float * beta_decay, float * memory, float * output, unsigned tokens = 1,
        float * second = nullptr, float * third = nullptr) {
    constexpr unsigned lanes = batch && !verify ? batch_lanes : 32;
    const auto row = blockIdx.x * (blockDim.x / lanes) + threadIdx.x / lanes;
    const auto lane = threadIdx.x % lanes;
    auto * cells = memory + row * width + lane;
    float state[width / lanes];
    for (unsigned i = 0; i < width / lanes; ++i) {
        state[i] = cells[i * lanes];
    }
    for (unsigned token = 0; token < (batch ? tokens : 1); ++token) {
        const float response = delta_row<lanes>(qkv + token * channels, beta_decay + token * 2 * value_heads, row, lane, state);
        if (lane == 0) {
            output[token * value_channels + row] = response;
        }
        if constexpr (verify) {
            auto * plane = token == 0 ? memory : token == 1 ? second : third;
            #pragma unroll
            for (unsigned i = 0; i < width / lanes; ++i)
                plane[row * width + lane + i * lanes] = state[i];
        }
    }
    if constexpr (!verify) {
        for (unsigned i = 0; i < width / lanes; ++i) cells[i * lanes] = state[i];
    }
}

__global__ void prepare_delta_batch(const float * packed, const float * coefficients, std::size_t position,
        const float * history, float * filtered, float * beta_decay, const float * a, const float * bias) {
    constexpr auto packed_channels = channels + value_channels;
    const auto token = blockIdx.y;
    if (blockIdx.x == channels / width) {
        if (threadIdx.x < 2 * value_heads) {
            auto & control = beta_decay[token * 2 * value_heads + threadIdx.x];
            control = transform_control(control, threadIdx.x, a, bias);
        }
        return;
    }
    const auto channel = blockIdx.x * width + threadIdx.x;
    float value = 0;
    for (unsigned tap = 0; tap < taps; ++tap) {
        const auto age = taps - 1 - tap;
        if (age <= position + token) {
            const float sample = age <= token ? packed[(token - age) * packed_channels + channel]
                    : history[((position + token - age) % ring) * channels + channel];
            value = fmaf(sample, coefficients[channel * taps + tap], value);
        }
    }
    value *= sigmoid(value);
    if (blockIdx.x < 2 * key_heads) {
        value *= normalized_inverse(value, 1.0f);
    }
    filtered[token * channels + channel] = value;
}

__global__ void save_convolution_tail(const float * packed, float * history, std::size_t position, unsigned tokens) {
    const auto first = tokens > taps ? tokens - taps : 0;
    const auto id = blockIdx.x * blockDim.x + threadIdx.x;
    const auto token = first + id / channels;
    if (token < tokens) {
        const auto channel = id % channels;
        history[((position + token) % ring) * channels + channel] = packed[token * (channels + value_channels) + channel];
    }
}

template<bool pack = false, bool split = false>
__global__ void normalize_gate(float * values, const float * gain, const float * gate,
        cuda_quant::InputGroup * packed = nullptr, unsigned gate_stride = 0, __half * terms = nullptr) {
    values += blockIdx.y * value_channels;
    gate += blockIdx.y * gate_stride;
    const auto i = blockIdx.x * width + threadIdx.x;
    const auto value = values[i];
    const auto gated = value * (normalized_inverse(value, float(width)) * gain[threadIdx.x]) * sigmoid(gate[i]);
    if constexpr (split) {
        const auto offset = blockIdx.y * value_channels + i;
        const auto primary = __float2half_rn(gated);
        terms[offset] = primary;
        terms[offset + gridDim.y * value_channels] = __float2half_rn(gated - __half2float(primary));
    } else if constexpr (pack) {
        cuda_quant::pack_group(gated, packed[(blockIdx.y * value_channels + i) / 32], threadIdx.x % 32);
    } else {
        values[i] = gated;
    }
}

}
