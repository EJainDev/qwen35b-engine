#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>

namespace qwen35b {

enum class Encoding : std::uint32_t {
    f32 = 0, f16 = 1, q4_0 = 2, q8_0 = 8, q4_k = 12, q6_k = 14,
    iq3_xxs = 18, iq4_nl = 20, iq3_s = 21, iq4_xs = 23, bf16 = 30,
};

struct BlockLayout { std::size_t values; std::size_t bytes; };
constexpr BlockLayout layout(Encoding type) {
    switch (type) {
        case Encoding::f32:     return {1, 4};
        case Encoding::f16:
        case Encoding::bf16:    return {1, 2};
        case Encoding::q4_0:
        case Encoding::iq4_nl:  return {32, 18};
        case Encoding::q8_0:    return {32, 34};
        case Encoding::q4_k:    return {256, 144};
        case Encoding::q6_k:    return {256, 210};
        case Encoding::iq3_xxs: return {256, 98};
        case Encoding::iq3_s:   return {256, 110};
        case Encoding::iq4_xs:  return {256, 136};
    }
    throw std::invalid_argument("unsupported GGUF encoding " + std::to_string(static_cast<unsigned>(type)));
}
std::size_t row_size(Encoding type, std::size_t columns);
std::uint16_t half_bits(float value);

struct WeightTables {
    std::uint32_t small_grid[256];
    std::uint32_t large_grid[512];
    std::int8_t levels[16];
};
const WeightTables & weight_tables();

#if defined(__CUDACC__)
#define QWEN_DEVICE_INLINE __host__ __device__ inline
#else
#define QWEN_DEVICE_INLINE inline
#endif

QWEN_DEVICE_INLINE std::uint32_t little_endian(const std::uint8_t * data, int width) {
    std::uint32_t result = 0;
    for (int byte = 0; byte < width; ++byte) {
        result |= std::uint32_t(data[byte]) << (8 * byte);
    }
    return result;
}

QWEN_DEVICE_INLINE float bits_to_float(std::uint32_t bits) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    return std::bit_cast<float>(bits);
#endif
}

QWEN_DEVICE_INLINE float half_value(std::uint16_t bits) {
    const std::uint32_t sign = std::uint32_t(bits & 0x8000) << 16;
    const std::uint32_t exponent = (bits >> 10) & 31;
    const std::uint32_t fraction = bits & 1023;
    if (exponent == 0) {
        return (sign ? -1.0f : 1.0f) * (float(fraction) * 0x1p-24f);
    }
    const std::uint32_t fp32_exponent = exponent == 31 ? 255 : exponent + 112;
    return bits_to_float(sign | (fp32_exponent << 23) | (fraction << 13));
}

QWEN_DEVICE_INLINE float packed_value(Encoding type, const std::uint8_t * block, unsigned i,
        const WeightTables & tables) {
    const unsigned group = i / 32;
    switch (type) {
        case Encoding::f32:
            return bits_to_float(little_endian(block, 4));
        case Encoding::bf16:
            return bits_to_float(little_endian(block, 2) << 16);
        case Encoding::q6_k: {
            const unsigned half = i / 128;
            const unsigned quarter = group % 4;
            const unsigned low = (block[64 * half + 32 * (quarter % 2) + i % 32] >> (4 * (quarter / 2))) & 15;
            const unsigned high = (block[128 + 32 * half + i % 32] >> (2 * quarter)) & 3;
            const int gain = static_cast<std::int8_t>(block[192 + i / 16]);
            return half_value(little_endian(block + 208, 2)) * float(gain * (int(low | (high << 4)) - 32));
        }
        default:
            break;
    }
    const float scale = half_value(little_endian(block, 2));
    switch (type) {
        case Encoding::f16:
            return scale;
        case Encoding::q8_0:
            return scale * static_cast<std::int8_t>(block[2 + i]);
        case Encoding::q4_0: {
            const unsigned code = block[2 + i % 16] >> (4 * (i / 16));
            return scale * (int(code & 15) - 8);
        }
        case Encoding::q4_k: {
            const auto * gains = block + 4;
            const unsigned low = group & 3;
            const unsigned gain = group < 4 ? gains[low] & 63 : (gains[8 + low] & 15) | ((gains[low] >> 6) << 4);
            const unsigned bias = group < 4 ? gains[4 + low] & 63 : (gains[8 + low] >> 4) | ((gains[4 + low] >> 6) << 4);
            const unsigned value = (block[16 + 32 * (group / 2) + i % 32] >> (4 * (group % 2))) & 15;
            return scale * float(gain * value) - half_value(little_endian(block + 2, 2)) * float(bias);
        }
        case Encoding::iq4_nl: {
            const unsigned code = block[2 + i % 16] >> (4 * (i / 16));
            return scale * tables.levels[code & 15];
        }
        case Encoding::iq4_xs: {
            const unsigned low = (block[4 + group / 2] >> (4 * (group % 2))) & 15;
            const unsigned high = (little_endian(block + 2, 2) >> (2 * group)) & 3;
            const unsigned code = block[8 + 16 * group + i % 16] >> (4 * ((i / 16) % 2));
            return scale * float((int(low | (high << 4)) - 32) * tables.levels[code & 15]);
        }
        case Encoding::iq3_xxs: {
            const unsigned signs_and_gain = little_endian(block + 66 + 4 * group, 4);
            unsigned signs = (signs_and_gain >> (7 * ((i % 32) / 8))) & 127;
            unsigned parity = signs ^ (signs >> 4);
            parity ^= parity >> 2;
            parity ^= parity >> 1;
            signs |= (parity & 1) << 7;
            const unsigned magnitude = (tables.small_grid[block[2 + i / 4]] >> (8 * (i % 4))) & 255;
            const float gain = 0.25f + 0.5f * float(signs_and_gain >> 28);
            return scale * gain * float(magnitude) * ((signs >> (i % 8)) & 1 ? -1.0f : 1.0f);
        }
        case Encoding::iq3_s: {
            const unsigned high = (block[66 + group] >> ((i % 32) / 4)) & 1;
            const unsigned code = block[2 + i / 4] | (high << 8);
            const unsigned magnitude = (tables.large_grid[code] >> (8 * (i % 4))) & 255;
            const unsigned gain = (block[106 + group / 2] >> (4 * (group % 2))) & 15;
            const bool negative = (block[74 + i / 8] >> (i % 8)) & 1;
            return scale * float((1 + 2 * gain) * magnitude) * (negative ? -1.0f : 1.0f);
        }
        default:
            return 0;
    }
}

#undef QWEN_DEVICE_INLINE

void decode_row(Encoding type, std::span<const std::uint8_t> input, std::span<float> output);
void encode_q4_0(std::span<const float> input, std::span<std::uint8_t> output);

}
