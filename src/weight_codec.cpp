/* weight_tables() includes the ggml initializer from format_codebooks.inc.
Original engine portions
MIT License

Copyright (c) 2026 Ekansh Jain

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Upstream material
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#include "qwen35b/weight_codec.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace qwen35b {

const WeightTables & weight_tables() {
    static constexpr WeightTables tables =
#include "format_codebooks.inc"
    ;
    return tables;
}

std::size_t row_size(Encoding type, std::size_t columns) {
    const auto [values, bytes] = layout(type);
    if (columns == 0 || columns % values || columns / values > std::numeric_limits<std::size_t>::max() / bytes) {
        throw std::invalid_argument("invalid columns for packed tensor");
    }
    return columns / values * bytes;
}

std::uint16_t half_bits(float value) {
    static_assert(sizeof(_Float16) == 2);
    return std::bit_cast<std::uint16_t>(static_cast<_Float16>(value));
}

void decode_row(Encoding type, std::span<const std::uint8_t> input, std::span<float> output) {
    if (input.size() != row_size(type, output.size())) {
        throw std::invalid_argument("packed row has the wrong byte count");
    }
    const auto [values, bytes] = layout(type);
    const auto & tables = weight_tables();
    for (std::size_t start = 0; start < output.size(); start += values) {
        const auto * block = input.data() + start / values * bytes;
        for (unsigned i = 0; i < values; ++i) {
            output[start + i] = packed_value(type, block, i, tables);
        }
    }
}

void encode_q4_0(std::span<const float> input, std::span<std::uint8_t> output) {
    if (output.size() != row_size(Encoding::q4_0, input.size())) {
        throw std::invalid_argument("Q4_0 destination has the wrong byte count");
    }
    for (std::size_t offset = 0; offset < input.size(); offset += 32) {
        const auto group = input.subspan(offset, 32);
        float extreme = 0;
        for (float value : group) {
            if (!std::isfinite(value)) {
                throw std::invalid_argument("non-finite value in Q4_0 input");
            }
            if (std::abs(value) > std::abs(extreme)) {
                extreme = value;
            }
        }
        const float scale = extreme / -8.0f;
        const auto bits = half_bits(scale);
        auto * block = output.data() + offset / 32 * 18;
        block[0] = bits & 255;
        block[1] = bits >> 8;
        auto code = [scale](float value) {
            const float biased = scale != 0 ? value / scale + 8.5f : 8.0f;
            return std::clamp(static_cast<int>(biased), 0, 15);
        };
        for (unsigned i = 0; i < 16; ++i) {
            block[2 + i] = code(group[i]) | (code(group[i + 16]) << 4);
        }
    }
}

}
