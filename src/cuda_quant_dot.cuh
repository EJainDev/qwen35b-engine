#pragma once

#include "qwen35b/weight_codec.hpp"

#include <cuda_fp16.h>

namespace qwen35b::cuda_quant {

struct alignas(16) InputGroup {
    int primary[8], residual[8];
    float scale, eighth_sum;
};

template<bool keep_sum = false>
__device__ inline void pack_group(float value, InputGroup & result, unsigned lane) {
    float maximum = fabsf(value);
    for (int distance = 16; distance; distance /= 2) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, distance));
    }
    const float scaled = maximum ? value * (127.0f / maximum) : 0.0f;
    const int primary = __float2int_rn(scaled);
    const int residual = __float2int_rn((scaled - primary) * 254.0f);
    if constexpr (keep_sum) {
        const int primary_sum = __reduce_add_sync(0xffffffff, primary);
        const int residual_sum = __reduce_add_sync(0xffffffff, residual);
        if (lane == 0) {
            result.eighth_sum = fmaf(float(residual_sum), 1.0f / 254, float(primary_sum)) * (maximum / 1016.0f);
        }
    }
    auto pack_four = [](int code) {
        unsigned bytes = unsigned(code) & 255;
        bytes |= (__shfl_xor_sync(0xffffffff, bytes, 1) & 255) << 8;
        bytes |= (__shfl_xor_sync(0xffffffff, bytes, 2) & 65535) << 16;
        return int(bytes);
    };
    const int packed_primary = pack_four(primary);
    const int packed_residual = pack_four(residual);
    if (lane % 4 == 0) {
        result.primary[lane / 4] = packed_primary;
        result.residual[lane / 4] = packed_residual;
    }
    if (lane == 0) {
        result.scale = maximum / 127.0f;
    }
}

template<bool keep_sum = false>
__global__ void pack_input(const float * input, InputGroup * groups, unsigned count, unsigned stride = 0) {
    input += blockIdx.y * stride;
    groups += blockIdx.y * count;
    const unsigned lane = threadIdx.x % 32;
    const unsigned group = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (group < count) {
        pack_group<keep_sum>(input[group * 32 + lane], groups[group], lane);
    }
}

__device__ inline unsigned load_even_u32(const std::uint8_t * bytes) {
    const auto * words = reinterpret_cast<const std::uint16_t *>(bytes);
    return words[0] | (unsigned(words[1]) << 16);
}

__device__ inline float half_scale(const std::uint8_t * bytes) {
    return __half2float(__ushort_as_half(*reinterpret_cast<const std::uint16_t *>(bytes)));
}

__device__ inline int q6_codes(unsigned low, unsigned high, unsigned quarter) {
    auto codes = ((low >> (4 * (quarter / 2))) & 0x0f0f0f0f) | (((high >> (2 * quarter)) & 0x03030303) << 4);
    // All four lanes are in [0, 63]. Flipping the sign bit before the
    // byte-wise subtraction prevents carries between lanes.
    codes = (codes | 0x80808080u) - 0x20202020u;
    return int(codes ^ 0x80808080u);
}

inline constexpr unsigned q6_row_lanes = 16;
inline constexpr unsigned q6_threads = 128;
inline constexpr unsigned q6_block_bytes = layout(Encoding::q6_k).bytes;

// Keep one resident copy. An eight-row slab is the unit of both in-place
// conversion and scalar Q6 dispatch. Every plane starts on a sector boundary.
template<Encoding format>
struct RecurrentSlab {
    static_assert(format == Encoding::q6_k || format == Encoding::q8_0);
    static constexpr unsigned columns = format == Encoding::q6_k ? 2048 : 4096;
    static constexpr unsigned rows = 8;
    static constexpr auto block = layout(format);
    static constexpr unsigned blocks = rows * columns / block.values;
    static constexpr unsigned bytes = blocks * block.bytes;
    static constexpr unsigned values = columns * rows;
    static_assert(bytes % 32 == 0);
};

template<Encoding format>
__global__ void arrange_recurrent(std::uint8_t * data) {
    using S = RecurrentSlab<format>;
    __shared__ unsigned original[S::bytes / 4];
    auto * slab = data + blockIdx.x * S::bytes;
    for (unsigned i = threadIdx.x; i < S::bytes / 4; i += blockDim.x)
        original[i] = reinterpret_cast<unsigned *>(slab)[i];
    __syncthreads();
    const auto * src = reinterpret_cast<const std::uint8_t *>(original);
    if constexpr (format == Encoding::q6_k) {
        for (unsigned i = threadIdx.x; i < S::blocks * 32; i += blockDim.x) {
            const auto * b = src + i / 32 * S::block.bytes;
            const unsigned lane = i % 32;
            reinterpret_cast<unsigned *>(slab)[i] = load_even_u32(b + lane * 4);
            if (lane < 16) reinterpret_cast<unsigned *>(slab + S::values / 2)[i / 32 * 16 + lane] =
                    load_even_u32(b + 128 + lane * 4);
            if (lane < 4) reinterpret_cast<unsigned *>(slab + S::values * 3 / 4)[i / 32 * 4 + lane] =
                    load_even_u32(b + 192 + lane * 4);
            if (!lane) reinterpret_cast<unsigned short *>(slab + S::values * 13 / 16)[i / 32] =
                    *reinterpret_cast<const unsigned short *>(b + 208);
        }
    } else {
        for (unsigned i = threadIdx.x; i < S::blocks * 8; i += blockDim.x) {
            const auto * b = src + i / 8 * S::block.bytes;
            reinterpret_cast<unsigned *>(slab)[i] = load_even_u32(b + 2 + i % 8 * 4);
            if (!(i % 8)) reinterpret_cast<unsigned short *>(slab + S::values)[i / 8] =
                    *reinterpret_cast<const unsigned short *>(b);
        }
    }
}

// Change only addressing. Keep the original two DP4A terms, half-warp
// accumulators, scale products and FP32 reduction in the same order.
template<Encoding format>
__device__ inline const std::uint8_t * recurrent_slab(const std::uint8_t * weights, unsigned row) {
    using S = RecurrentSlab<format>;
    return weights + row / S::rows * S::bytes;
}

template<bool rank = false, unsigned positions = 1, bool arranged = false>
__global__ void project_q6_pairs(const std::uint8_t * weights, unsigned columns, unsigned rows, unsigned stride,
        const InputGroup * input, float * output, std::uint64_t * keys = nullptr,
        const float * validity = nullptr, unsigned validity_count = 0, unsigned output_stride = 0,
        const unsigned * shortlist = nullptr) {
    constexpr auto lanes = q6_row_lanes;
    const unsigned lane = threadIdx.x % lanes;
    const unsigned row = blockIdx.x * (q6_threads / lanes) + threadIdx.x / lanes;
    if (row >= rows) {
        return;
    }
    const unsigned id = shortlist ? shortlist[row] : row;
    using S = RecurrentSlab<Encoding::q6_k>;
    const auto * data = arranged ? recurrent_slab<Encoding::q6_k>(weights, id) : weights + std::size_t(id) * stride;
    if constexpr (arranged) columns = S::columns;
    static_assert(positions >= 1 && positions <= 4);
    float low[positions]{}, high[positions]{};
    for (unsigned pair = lane; pair < columns / 8; pair += lanes) {
        const unsigned index = pair % 32;
        const unsigned half = index / 16;
        const unsigned offset = index % 8;
        const unsigned quarter = index / 8 % 2;
        unsigned low_nibbles, high_bits;
        float scale;
        const std::int8_t * group_scales;
        if constexpr (arranged) {
            const unsigned block = (id % S::rows) * (S::columns / 256) + pair / 32;
            low_nibbles = reinterpret_cast<const unsigned *>(data)[block * 32 + index];
            high_bits = reinterpret_cast<const unsigned *>(data + S::values / 2)[block * 16 + half * 8 + offset];
            scale = half_scale(data + S::values * 13 / 16 + block * 2);
            group_scales = reinterpret_cast<const std::int8_t *>(data + S::values * 3 / 4 + block * 16);
        } else {
            const auto * codes = data + pair / 32 * q6_block_bytes;
            low_nibbles = load_even_u32(codes + index * 4);
            high_bits = load_even_u32(codes + 128 + half * 32 + offset * 4);
            scale = half_scale(codes + 208);
            group_scales = reinterpret_cast<const std::int8_t *>(codes + 192);
        }
        group_scales += half * 8 + quarter * 2 + offset / 4;
        const auto * activation = input + pair / 32 * 8 + half * 4 + quarter;
        const int codes0 = q6_codes(low_nibbles, high_bits, quarter);
        const int codes2 = q6_codes(low_nibbles, high_bits, quarter + 2);
        const float d0 = scale * float(group_scales[0]);
        const float d2 = scale * float(group_scales[4]);
        #pragma unroll
        for (unsigned t = 0; t < positions; ++t) {
            const auto * groups = activation + t * (columns / 32);
            const auto accumulate = [&](float sum, int values, float d, const InputGroup & group) {
                const auto primary = __dp4a(values, group.primary[offset], 0);
                const auto residual = __dp4a(values, group.residual[offset], 0);
                return fmaf(d * group.scale, fmaf(float(residual), 1.0f / 254, float(primary)), sum);
            };
            low[t] = accumulate(low[t], codes0, d0, groups[0]);
            high[t] = accumulate(high[t], codes2, d2, groups[2]);
        }
    }
    #pragma unroll
    for (unsigned t = 0; t < positions; ++t) {
        float sum = low[t] + high[t];
        const auto active = __activemask();
        for (unsigned distance = lanes / 2; distance; distance /= 2) {
            sum += __shfl_down_sync(active, sum, distance, lanes);
        }
        if (lane == 0) {
            if constexpr (rank) {
                // Monotone float bits, followed by the complemented ID for stable ties.
                const unsigned bits = sum == 0 ? 0u : __float_as_uint(sum);
                const unsigned sortable = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
                const bool invalid = !isfinite(sum) || (row < validity_count && validity[row] != 0);
                keys[t * rows + row] = invalid ? ~std::uint64_t{0} : (std::uint64_t(sortable) << 32) | ~id;
            } else {
                output[t * (output_stride ? output_stride : rows) + row] = sum;
            }
        }
    }
}

template<Encoding encoding, unsigned row_lanes, unsigned threads>
__global__ void project_planar(const std::uint8_t * weights, unsigned columns, unsigned rows,
        const InputGroup * input, float * output) {
    static_assert(32 % row_lanes == 0 && row_lanes % 8 == 0);
    const unsigned lane = threadIdx.x % row_lanes;
    const unsigned row_index = blockIdx.x * (threads / row_lanes) + threadIdx.x / row_lanes;
    if (row_index >= rows) {
        return;
    }
    const auto values = std::size_t(rows) * columns;
    const auto row = std::size_t(row_index) * columns;
    float sum = 0;
    for (unsigned chunk = lane; chunk < columns / 4; chunk += row_lanes) {
        const unsigned group = chunk / 8;
        const auto & activation = input[group];
        int codes;
        float scale;
        if constexpr (encoding == Encoding::q8_0) {
            codes = reinterpret_cast<const int *>(weights + row)[chunk];
            scale = __half2float(reinterpret_cast<const __half *>(weights + values)[row / 32 + group]);
        } else {
            static_assert(encoding == Encoding::q6_k);
            const unsigned half = chunk / 32;
            const unsigned quarter = chunk / 8 % 4;
            const unsigned offset = chunk % 8;
            const auto * low = reinterpret_cast<const unsigned *>(weights + row / 2);
            const auto * high = reinterpret_cast<const unsigned *>(weights + values / 2 + row / 4);
            const auto * group_scales = reinterpret_cast<const std::int8_t *>(weights + values * 3 / 4 + row / 16);
            const auto * block_scales = reinterpret_cast<const __half *>(weights + values * 13 / 16);
            codes = q6_codes(low[16 * half + 8 * (quarter % 2) + offset], high[8 * half + offset], quarter);
            scale = __half2float(block_scales[row / 256 + chunk / 64]) * float(group_scales[chunk / 4]);
        }
        const auto primary = __dp4a(codes, activation.primary[chunk % 8], 0);
        const auto residual = __dp4a(codes, activation.residual[chunk % 8], 0);
        sum = fmaf(scale * activation.scale,
                fmaf(float(residual), 1.0f / 254, float(primary)), sum);
    }
    const auto mask = __activemask();
    for (unsigned distance = row_lanes / 2; distance; distance /= 2) {
        sum += __shfl_down_sync(mask, sum, distance, row_lanes);
    }
    if (lane == 0) {
        output[row_index] = sum;
    }
}

template<Encoding encoding, unsigned block_values, unsigned block_bytes, unsigned lanes = 32>
__device__ inline float packed_row_dot(const std::uint8_t * row, unsigned columns, const InputGroup * input,
        unsigned lane) {
    float sum = 0;
    for (unsigned column = 4 * lane; column < columns; column += 4 * lanes) {
        const auto * packed = row + column / block_values * block_bytes;
        unsigned codes;
        float scale;
        if constexpr (encoding == Encoding::q8_0) {
            codes = load_even_u32(packed + 2 + column % 32);
            scale = half_scale(packed);
        } else if constexpr (encoding == Encoding::q4_0) {
            const auto values = load_even_u32(packed + 2 + column % 16);
            const auto nibbles = (values >> (4 * (column % 32 / 16))) & 0x0f0f0f0fu;
            codes = ((nibbles | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
            scale = half_scale(packed);
        } else {
            static_assert(encoding == Encoding::q6_k);
            const unsigned position = column % 256;
            const unsigned half = position / 128;
            const unsigned quarter = (position / 32) % 4;
            const unsigned offset = column % 32;
            const auto low = load_even_u32(packed + 64 * half + 32 * (quarter % 2) + offset);
            const auto high = load_even_u32(packed + 128 + 32 * half + offset);
            codes = q6_codes(low, high, quarter);
            scale = half_scale(packed + 208) * float(static_cast<std::int8_t>(packed[192 + position / 16]));
        }
        const auto & activation = input[column / 32];
        const unsigned chunk = column % 32 / 4;
        const auto primary = __dp4a(int(codes), activation.primary[chunk], 0);
        const auto residual = __dp4a(int(codes), activation.residual[chunk], 0);
        sum = fmaf(scale * activation.scale, fmaf(float(residual), 1.0f / 254, float(primary)), sum);
    }
    for (int distance = 16; distance; distance /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, distance);
    }
    return sum;
}

// Preserve the scalar warp's FP32 reduction order for each column.
template<unsigned positions, unsigned rows_per_block, bool arranged = false>
__global__ void project_q8_multi(const std::uint8_t * weights, unsigned columns, unsigned rows, unsigned row_bytes,
        const InputGroup * input, float * output, unsigned stride) {
    const unsigned row = blockIdx.x * rows_per_block + threadIdx.x / 32;
    if (row >= rows) return;
    const unsigned lane = threadIdx.x % 32;
    float sums[positions]{};
    using S = RecurrentSlab<Encoding::q8_0>;
    if constexpr (arranged) columns = S::columns;
    for (unsigned column = 4*lane; column < columns; column += 128) {
        int codes;
        float d;
        if constexpr (arranged) {
            const auto * slab = recurrent_slab<Encoding::q8_0>(weights, row);
            const unsigned index = row % S::rows * S::columns + column;
            codes = reinterpret_cast<const int *>(slab)[index / 4];
            d = half_scale(slab + S::values + index / 32 * 2);
        } else {
            const auto * block = weights + std::size_t(row)*row_bytes + (column/32)*34;
            codes = load_even_u32(block + 2 + column%32);
            d = half_scale(block);
        }
        #pragma unroll
        for (unsigned t = 0; t < positions; ++t) {
            const auto & group = input[(t*columns + column)/32];
            const int primary = __dp4a(codes, group.primary[lane%8], 0);
            const int correction = __dp4a(codes, group.residual[lane%8], 0);
            sums[t] = fmaf(d*group.scale, fmaf(float(correction), 1.f/254, float(primary)), sums[t]);
        }
    }
    #pragma unroll
    for (unsigned t = 0; t < positions; ++t) {
        for (unsigned step = 16; step; step >>= 1)
            sums[t] += __shfl_down_sync(0xffffffff, sums[t], step);
        if (!lane) output[t*stride + row] = sums[t];
    }
}

// The wide scalar projection uses eight warps. Match its reduction tree
// independently in each position while reusing weights and block scales.
template<unsigned N>
__global__ void project_wide_multi(const std::uint8_t * weights, unsigned row_bytes,
        const InputGroup * input, float * output, unsigned stride) {
    const auto * row = weights + std::size_t(blockIdx.x) * row_bytes;
    const auto lane = threadIdx.x % 32;
    float sums[N]{};
    #pragma unroll
    for (unsigned col = 4 * threadIdx.x; col < 8192; col += 1024) {
        const auto * block = row + (col / 32) * 34;
        const auto codes = int(load_even_u32(block + 2 + col%32));
        const float scale = half_scale(block);
        #pragma unroll
        for (unsigned i = 0; i < N; ++i) {
            const auto & x = input[i*256 + col/32];
            const int p = __dp4a(codes, x.primary[lane%8], 0);
            const int r = __dp4a(codes, x.residual[lane%8], 0);
            sums[i] = fmaf(scale*x.scale, fmaf(float(r), 1.f/254, float(p)), sums[i]);
        }
    }
    __shared__ float partial[N][8];
    #pragma unroll
    for (unsigned i = 0; i < N; ++i) {
        for (unsigned d = 16; d; d /= 2) sums[i] += __shfl_down_sync(0xffffffff, sums[i], d);
        if (!lane) partial[i][threadIdx.x/32] = sums[i];
    }
    __syncthreads();
    if (threadIdx.x < 8) {
        #pragma unroll
        for (unsigned i = 0; i < N; ++i) {
            float sum = partial[i][threadIdx.x];
            for (unsigned d = 4; d; d /= 2) sum += __shfl_down_sync(0xff, sum, d, 8);
            if (!threadIdx.x) output[i*stride + blockIdx.x] = sum;
        }
    }
}

// Long hyperconnection rows have too little parallelism at one warp per row.
// Keep both activation terms and reduce eight FP32 partials in the same block.
__global__ void project_wide_q8(const std::uint8_t * weights, unsigned row_bytes,
        const InputGroup * input, float * output) {
    const auto * row = weights + std::size_t(blockIdx.x) * row_bytes;
    const float sum = packed_row_dot<Encoding::q8_0, 32, 34, 256>(row, 8192, input, threadIdx.x);
    __shared__ float partial[8];
    if (threadIdx.x % 32 == 0) {
        partial[threadIdx.x / 32] = sum;
    }
    __syncthreads();
    if (threadIdx.x < 8) {
        float total = partial[threadIdx.x];
        for (unsigned offset = 4; offset; offset /= 2) {
            total += __shfl_down_sync(0xff, total, offset, 8);
        }
        if (!threadIdx.x) {
            output[blockIdx.x] = total;
        }
    }
}

template<Encoding encoding, unsigned rows_per_block, unsigned block_values, unsigned block_bytes>
__global__ void project_rows(const std::uint8_t * weights, unsigned columns, unsigned rows, unsigned row_bytes,
        const InputGroup * input, float * output) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned row_index = blockIdx.x * rows_per_block + threadIdx.x / 32;
    if (row_index >= rows) {
        return;
    }
    const auto * row = weights + std::size_t(row_index) * row_bytes;
    const float sum = columns == 256
            ? packed_row_dot<encoding, block_values, block_bytes>(row, 256, input, lane)
            : packed_row_dot<encoding, block_values, block_bytes>(row, columns, input, lane);
    if (lane == 0) {
        output[row_index] = sum;
    }
}

}
