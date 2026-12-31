#pragma once

#include "qwen35b/weight_codec.hpp"

#include <sycl/sycl.hpp>

namespace qwen35b::intel_quant {

inline float signed_grid(std::uint32_t grid, unsigned signs, const float * input, float sum) {
    for (unsigned i = 0; i < 4; ++i) {
        const int magnitude = (grid >> (8 * i)) & 255;
        const float coefficient = (signs >> i) & 1 ? -magnitude : magnitude;
        sum = sycl::fma(coefficient, input[i], sum);
    }
    return sum;
}

template<Encoding encoding>
float dot_group(const std::uint8_t * block, unsigned group, const WeightTables & tables, const float * input) {
    const auto scale = [](const std::uint8_t * bytes) {
        return static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<std::uint16_t>(little_endian(bytes, 2))));
    };
    const auto base_scale = scale(block);
    float dot = 0;
    if constexpr (encoding == Encoding::iq3_xxs) {
        const auto control = little_endian(block + 66 + 4 * group, 4);
        const auto * codes = block + 2 + 8 * group;
        for (unsigned octet = 0; octet < 4; ++octet) {
            const auto seven = (control >> (7 * octet)) & 127;
            const auto signs = seven | ((sycl::popcount(seven) & 1) << 7);
            dot = signed_grid(tables.small_grid[codes[2 * octet]], signs, input + 8 * octet, dot);
            dot = signed_grid(tables.small_grid[codes[2 * octet + 1]], signs >> 4, input + 8 * octet + 4, dot);
        }
        return base_scale * (0.25f + 0.5f * float(control >> 28)) * dot;
    } else if constexpr (encoding == Encoding::iq3_s) {
        const auto high = block[66 + group];
        const auto * codes = block + 2 + group * 8;
        const auto * signs = block + 74 + group * 4;
        for (unsigned quartet = 0; quartet < 8; ++quartet) {
            const auto code = codes[quartet] | (((high >> quartet) & 1) << 8);
            dot = signed_grid(tables.large_grid[code], signs[quartet / 2] >> (4 * (quartet % 2)),
                    input + 4 * quartet, dot);
        }
        const auto gain = (block[106 + group / 2] >> (4 * (group % 2))) & 15;
        return base_scale * float(1 + 2 * gain) * dot;
    } else if constexpr (encoding == Encoding::iq4_xs) {
        const auto high = (little_endian(block + 2, 2) >> (2 * group)) & 3;
        const auto low = (block[4 + group / 2] >> (4 * (group % 2))) & 15;
        const auto * codes = block + 8 + group * 16;
        for (unsigned j = 0; j < 16; ++j) {
            const auto byte = codes[j];
            dot = sycl::fma(float(tables.levels[byte & 15]), input[j], dot);
            dot = sycl::fma(float(tables.levels[byte >> 4]), input[j + 16], dot);
        }
        return base_scale * float(int(low | (high << 4)) - 32) * dot;
    } else {
        static_assert(encoding == Encoding::q4_k);
        const auto * control = block + 4;
        const unsigned i = group & 3;
        const unsigned gain = group < 4 ? control[i] & 63 : (control[8 + i] & 15) | ((control[i] >> 6) << 4);
        const unsigned bias = group < 4 ? control[4 + i] & 63 : (control[8 + i] >> 4) | ((control[4 + i] >> 6) << 4);
        const auto * codes = block + 16 + 32 * (group / 2);
        const auto shift = 4 * (group % 2);
        float source_sum = 0;
        for (unsigned j = 0; j < 32; ++j) {
            dot = sycl::fma(float((codes[j] >> shift) & 15), input[j], dot);
            source_sum += input[j];
        }
        const auto bias_scale = scale(block + 2);
        return base_scale * float(gain) * dot - bias_scale * float(bias) * source_sum;
    }
}

}
