#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

namespace qwen35b {

// At the first tile, another request may still be rendering. Later tiles
// only wait for active engine callers. Empty slots cannot contribute a row.
inline std::size_t join_target(bool initial, unsigned active, unsigned incoming, std::size_t slots) {
    return std::min<std::size_t>(slots, initial ? std::max(active, incoming) : active);
}

// A waiting decoder gets another turn after each tile. Larger tiles amortize
// streaming the missing experts, at the cost of a longer single token gap.
inline std::size_t mixed_prefill_limit() {
    const auto * value = std::getenv("QWEN35B_MIXED_PREFILL_TOKENS");
    if (!value) return 2048;
    const std::string_view setting(value);
    if (setting == "512") return 512;
    if (setting == "1024") return 1024;
    if (setting == "2048") return 2048;
    if (setting == "4096") return 4096;
    throw std::invalid_argument("QWEN35B_MIXED_PREFILL_TOKENS must be 512, 1024, 2048 or 4096");
}

// A single prompt can otherwise leave a short CPU or scalar tail immediately
// before a checkpoint. Move enough whole blocks into that tail for a GPU tile.
constexpr std::size_t prefill_capacity(std::size_t limit, std::size_t remaining, bool single) {
    constexpr std::size_t threshold = 192;
    if (single && limit > 512 && remaining > limit && remaining - limit < threshold)
        return (remaining - threshold) / 32 * 32;
    return limit;
}

} // namespace qwen35b
