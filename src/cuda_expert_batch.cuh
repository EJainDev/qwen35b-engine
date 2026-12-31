#pragma once

#include "cuda_quant_dot.cuh"
#include "expert_activation.hpp"

namespace qwen35b::cuda_experts {

struct Projection {
    const std::uint8_t * weights;
    unsigned columns, rows, stride;
    Encoding encoding;
};

struct Expert {
    Projection gate, up, down;
    unsigned input_group;
};

inline constexpr unsigned inline_experts = 9;

struct Batch {
    Expert local[inline_experts];
    const Expert * overflow;

    __device__ const Expert & operator[](unsigned index) const {
        return overflow ? overflow[index] : local[index];
    }
};

__device__ inline int signed_grid(unsigned grid, unsigned signs) {
    // IQ3 grid magnitudes are in [1, 62], so negating selected bytes
    // cannot carry into a neighboring byte.
    const unsigned neg = ((signs & 15u) * 0x00204081u) & 0x01010101u;
    return int((grid ^ (neg * 255u)) + neg);
}

__device__ inline float activation_dot(int codes, const cuda_quant::InputGroup & activation, unsigned chunk) {
    const auto primary = __dp4a(codes, activation.primary[chunk], 0);
    const auto residual = __dp4a(codes, activation.residual[chunk], 0);
    return fmaf(float(residual), 1.0f / 254, float(primary));
}

template<Encoding encoding, unsigned block_values, unsigned block_bytes>
__device__ inline float accumulate(const std::uint8_t * weights, unsigned column, const WeightTables & tables,
        const cuda_quant::InputGroup * input, float sum) {
    const auto * block = weights + column / block_values * block_bytes;
    const unsigned index = column % block_values;
    const unsigned group = index / 32;
    const unsigned chunk = column % 32 / 4;
    const auto & activation = input[column / 32];
    const float delta = cuda_quant::half_scale(block);
    float scale = delta;
    int codes;
    if constexpr (encoding == Encoding::iq3_xxs) {
        const unsigned control = cuda_quant::load_even_u32(block + 66 + 4 * group);
        const unsigned low = (control >> (7 * (chunk / 2))) & 127;
        const unsigned signs = low | ((__popc(low) & 1) << 7);
        codes = signed_grid(tables.small_grid[block[2 + index / 4]], signs >> (4 * (chunk % 2)));
        scale *= 0.25f + 0.5f * float(control >> 28);
    } else if constexpr (encoding == Encoding::iq3_s) {
        const unsigned grid = block[2 + index / 4] | (((block[66 + group] >> chunk) & 1) << 8);
        const unsigned signs = block[74 + index / 8] >> (4 * (chunk % 2));
        codes = signed_grid(tables.large_grid[grid], signs);
        scale *= 1 + 2 * ((block[106 + group / 2] >> (4 * (group % 2))) & 15);
    } else if constexpr (encoding == Encoding::iq4_xs) {
        const unsigned low = (block[4 + group / 2] >> (4 * (group % 2))) & 15;
        const unsigned high = (little_endian(block + 2, 2) >> (2 * group)) & 3;
        const auto values = (*reinterpret_cast<const unsigned *>(block + 8 + 16 * group + index % 16)) >> (4 * (chunk / 4));
        // Two register permutations cover the 16-entry IQ4 codebook.
        const auto * words = reinterpret_cast<const unsigned *>(tables.levels);
        const unsigned compact = (values & 0x0f0f0f0fu) | ((values & 0x0f0f0f0fu) >> 4);
        const unsigned selectors = __byte_perm(compact, 0, 0x20) & 0x7777u;
        const unsigned lower = __byte_perm(words[0], words[1], selectors);
        const unsigned upper = __byte_perm(words[2], words[3], selectors);
        const unsigned mask = ((values >> 3) & 0x01010101u) * 255u;
        codes = int((upper & mask) | (lower & ~mask));
        scale *= int(low | (high << 4)) - 32;
    } else if constexpr (encoding == Encoding::q4_k) {
        const auto * gains = block + 4;
        const unsigned low = group & 3;
        const unsigned gain = group < 4 ? gains[low] & 63 : (gains[8 + low] & 15) | ((gains[low] >> 6) << 4);
        const unsigned bias = group < 4 ? gains[4 + low] & 63 : (gains[8 + low] >> 4) | ((gains[4 + low] >> 6) << 4);
        const auto values = (*reinterpret_cast<const unsigned *>(block + 16 + 32 * (group / 2) + index % 32));
        codes = int((values >> (4 * (group % 2))) & 0x0f0f0f0f);
        scale *= gain;
        sum = fmaf(-cuda_quant::half_scale(block + 2) * float(bias) * activation.scale,
                activation_dot(0x01010101, activation, chunk), sum);
    } else {
        static_assert(encoding == Encoding::q8_0);
        codes = int(cuda_quant::load_even_u32(block + 2 + index));
    }
    return fmaf(scale * activation.scale, activation_dot(codes, activation, chunk), sum);
}

// Gate and up have identical geometry. Interleave their independent FMAs
// so both can reuse the same input codes, without changing reduction order.
template<bool paired, Encoding encoding, unsigned block_values, unsigned block_bytes>
__device__ inline float2 dot(const Projection & projection, const Projection & other, unsigned row, unsigned lane,
        const WeightTables & tables, const cuda_quant::InputGroup * input) {
    const auto * a = projection.weights + std::size_t(row) * projection.stride;
    const auto * b = other.weights + std::size_t(row) * other.stride;
    float2 sums{};
    #pragma unroll 1
    for (unsigned column = 4 * lane; column < projection.columns; column += 128) {
        sums.x = accumulate<encoding, block_values, block_bytes>(a, column, tables, input, sums.x);
        if constexpr (paired) {
            sums.y = accumulate<encoding, block_values, block_bytes>(b, column, tables, input, sums.y);
        }
    }
    return sums;
}

template<bool paired = false>
__device__ inline float2 project(const Projection & projection, const Projection & other, unsigned row, unsigned lane,
        const WeightTables & tables, const cuda_quant::InputGroup * input) {
    const auto run = [&]<Encoding encoding, unsigned values, unsigned bytes>() {
        return dot<paired, encoding, values, bytes>(projection, other, row, lane, tables, input);
    };
    float2 sum;
    switch (projection.encoding) {
        case Encoding::q8_0:    sum = run.template operator()<Encoding::q8_0, 32, 34>(); break;
        case Encoding::q4_k:    sum = run.template operator()<Encoding::q4_k, 256, 144>(); break;
        case Encoding::iq3_xxs: sum = run.template operator()<Encoding::iq3_xxs, 256, 98>(); break;
        case Encoding::iq3_s:   sum = run.template operator()<Encoding::iq3_s, 256, 110>(); break;
        case Encoding::iq4_xs:  sum = run.template operator()<Encoding::iq4_xs, 256, 136>(); break;
        default: return {};
    }
    for (int distance = 16; distance; distance /= 2) {
        sum.x += __shfl_down_sync(0xffffffff, sum.x, distance);
        if constexpr (paired) sum.y += __shfl_down_sync(0xffffffff, sum.y, distance);
    }
    return sum;
}

inline constexpr unsigned rows_per_block = 4;

// The four hyperconnection streams all consume the same eh_proj row.
__global__ void draft_four(const std::uint8_t * weights, unsigned columns, unsigned rows, unsigned row_bytes,
        const WeightTables * tables, const cuda_quant::InputGroup * packed, float * output) {
    const unsigned row = blockIdx.x * rows_per_block + threadIdx.x / 32;
    if (row >= rows) return;
    const auto * data = weights + std::size_t(row) * row_bytes;
    const unsigned lane = threadIdx.x % 32;
    float sums[4]{};
    for (unsigned column = 4 * lane; column < columns; column += 128) {
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i)
            sums[i] = accumulate<Encoding::q4_k, 256, 144>(data, column, *tables, packed + i*(columns/32), sums[i]);
    }
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        for (unsigned d = 16; d; d /= 2) sums[i] += __shfl_down_sync(0xffffffff, sums[i], d);
        if (lane == 0) output[i*rows + row] = sums[i];
    }
}

// Verification routes are already ordered by expert. Keep the descriptor and
// every input offset in the launch parameters, avoiding a separate H2D copy.
struct VerificationBatch {
    struct Group {
        Projection gate, up, down;
        unsigned first, count, input[3];
    } groups[3 * inline_experts];
};

template<bool gate, unsigned N>
__device__ inline void project_group(const VerificationBatch::Group & group, const WeightTables & tables,
        const cuda_quant::InputGroup * input, unsigned hidden, float * output) {
    const auto row = blockIdx.x * rows_per_block + threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32;
    const auto & projection = gate ? group.gate : group.down;
    const unsigned stride = gate ? hidden : group.down.rows;
    if (row >= stride) return;
    float2 sums[N]{};
    if (row < projection.rows) {
        const auto * a = projection.weights + std::size_t(row) * projection.stride;
        const auto * b = gate ? group.up.weights + std::size_t(row) * group.up.stride : a;
        const cuda_quant::InputGroup * sources[N];
        #pragma unroll
        for (unsigned i = 0; i < N; ++i)
            sources[i] = input + (gate ? group.input[i] : (group.first + i) * (hidden / 32));
        const auto run = [&]<Encoding format, unsigned values, unsigned bytes>() {
            #pragma unroll 1
            for (unsigned col = 4 * lane; col < projection.columns; col += 128) {
                #pragma unroll
                for (unsigned i = 0; i < N; ++i) {
                    sums[i].x = accumulate<format, values, bytes>(a, col, tables, sources[i], sums[i].x);
                    if constexpr (gate)
                        sums[i].y = accumulate<format, values, bytes>(b, col, tables, sources[i], sums[i].y);
                }
            }
        };
        switch (projection.encoding) {
            case Encoding::q8_0: run.template operator()<Encoding::q8_0, 32, 34>(); break;
            case Encoding::q4_k: run.template operator()<Encoding::q4_k, 256, 144>(); break;
            case Encoding::iq3_xxs: run.template operator()<Encoding::iq3_xxs, 256, 98>(); break;
            case Encoding::iq3_s: run.template operator()<Encoding::iq3_s, 256, 110>(); break;
            case Encoding::iq4_xs: run.template operator()<Encoding::iq4_xs, 256, 136>(); break;
            default: return;
        }
        #pragma unroll
        for (unsigned distance = 16; distance; distance /= 2) {
            #pragma unroll
            for (unsigned i = 0; i < N; ++i) {
                sums[i].x += __shfl_down_sync(0xffffffff, sums[i].x, distance);
                if constexpr (gate) sums[i].y += __shfl_down_sync(0xffffffff, sums[i].y, distance);
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (unsigned i = 0; i < N; ++i)
            output[(group.first + i) * stride + row] = gate ? expert_activation(sums[i].x, sums[i].y) : sums[i].x;
    }
}

template<bool gate>
__global__ void verify_experts(__grid_constant__ const VerificationBatch experts, const WeightTables * tables,
        const cuda_quant::InputGroup * input, unsigned hidden, float * output) {
    const auto & group = experts.groups[blockIdx.y];
    if (group.count == 3) project_group<gate, 3>(group, *tables, input, hidden, output);
    else if (group.count == 2) project_group<gate, 2>(group, *tables, input, hidden, output);
    else project_group<gate, 1>(group, *tables, input, hidden, output);
}

__device__ inline float activate_row(const Expert & expert, const WeightTables * tables,
        const cuda_quant::InputGroup * input, unsigned row, unsigned lane) {
    if (row >= expert.gate.rows) return 0.f;
    const auto * groups = input + expert.input_group;
    float2 pair;
    if (expert.gate.encoding == expert.up.encoding) {
        pair = project<true>(expert.gate, expert.up, row, lane, *tables, groups);
    } else {
        pair.x = project(expert.gate, expert.gate, row, lane, *tables, groups).x;
        pair.y = project(expert.up, expert.up, row, lane, *tables, groups).x;
    }
    return lane ? 0.f : expert_activation(pair.x, pair.y);
}

__global__ void activate(__grid_constant__ const Batch experts, const WeightTables * tables,
        const cuda_quant::InputGroup * input, unsigned hidden, float * output) {
    const auto row = blockIdx.x * rows_per_block + threadIdx.x / 32;
    if (row >= hidden) return;
    const auto lane = threadIdx.x % 32;
    const float value = activate_row(experts[blockIdx.y], tables, input, row, lane);
    if (!lane) output[blockIdx.y * hidden + row] = value;
}

// Eight warps own one complete activation group. Each still reduces its
// row in the scalar order. Warp zero packs directly from shared memory.
__global__ void activate_packed(__grid_constant__ const Batch experts, const WeightTables * tables,
        const cuda_quant::InputGroup * input, unsigned hidden, cuda_quant::InputGroup * output) {
    __shared__ float values[32];
    const auto lane = threadIdx.x % 32;
    const auto warp = threadIdx.x / 32;
    const auto & expert = experts[blockIdx.y];
    #pragma unroll 1
    for (unsigned i = warp; i < 32; i += 8) {
        const float value = activate_row(expert, tables, input, blockIdx.x * 32 + i, lane);
        if (!lane) values[i] = value;
    }
    __syncthreads();
    if (!warp) cuda_quant::pack_group(values[lane], output[blockIdx.y * (hidden / 32) + blockIdx.x], lane);
}

__global__ void down(__grid_constant__ const Batch experts, const WeightTables * tables, const cuda_quant::InputGroup * activations,
        unsigned hidden, float * output) {
    const auto & expert = experts[blockIdx.y];
    const auto row = blockIdx.x * rows_per_block + threadIdx.x / 32;
    const auto lane = threadIdx.x % 32;
    if (row >= expert.down.rows) {
        return;
    }
    const auto value = project(expert.down, expert.down, row, lane, *tables,
            activations + blockIdx.y * (hidden / 32)).x;
    if (lane == 0) {
        output[blockIdx.y * expert.down.rows + row] = value;
    }
}

}
