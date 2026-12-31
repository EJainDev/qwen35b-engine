#pragma once

#include "qwen35b/model_archive.hpp"

#include <cstring>

namespace qwen35b {

inline std::vector<std::uint8_t> pack_planar_projection(const TensorView & view) {
    std::vector<std::uint8_t> result(view.bytes.size());
    const auto values = view.rows() * view.columns();
    if (view.encoding == Encoding::q8_0) {
        auto * codes = result.data();
        auto * scales = codes + values;
        for (std::size_t offset = 0; offset < view.bytes.size(); offset += 34) {
            std::memcpy(scales, view.bytes.data() + offset, 2);
            std::memcpy(codes, view.bytes.data() + offset + 2, 32);
            scales += 2;
            codes += 32;
        }
    } else {
        auto * low = result.data();
        auto * high = low + values / 2;
        auto * subgroup = high + values / 4;
        auto * scales = subgroup + values / 16;
        for (std::size_t offset = 0; offset < view.bytes.size(); offset += 210) {
            const auto * block = view.bytes.data() + offset;
            std::memcpy(low, block, 128);
            std::memcpy(high, block + 128, 64);
            std::memcpy(subgroup, block + 192, 16);
            std::memcpy(scales, block + 208, 2);
            low += 128;
            high += 64;
            subgroup += 16;
            scales += 2;
        }
    }
    return result;
}

}
