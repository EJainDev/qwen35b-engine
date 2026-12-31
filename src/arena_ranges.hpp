#pragma once

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>

namespace qwen35b {

// Offset-only allocation policy. The backing allocation never moves. Track
// free intervals by address so a release can join both neighbors immediately.
class ArenaRanges {
public:
    static constexpr std::size_t alignment = 256;
    static constexpr auto none = std::numeric_limits<std::size_t>::max();

    explicit ArenaRanges(std::size_t capacity) : available_(capacity) {
        if (!capacity || capacity % alignment) throw std::invalid_argument("invalid RTX arena size");
        free_.emplace(0, capacity);
    }

    std::size_t available() const { return available_; }
    std::size_t largest() const {
        std::size_t result = 0;
        for (const auto & gap : free_) result = std::max(result, gap.second);
        return result;
    }

    static std::size_t size_for(std::size_t bytes) {
        if (!bytes || bytes > none - (alignment - 1)) throw std::invalid_argument("invalid RTX allocation size");
        return (bytes + alignment - 1) & ~(alignment - 1);
    }

    std::size_t take(std::size_t bytes, bool expert, std::size_t keep_gap = 0) {
        const auto size = size_for(bytes);
        if (size > available_) return none;
        auto found = free_.end();
        if (expert) {
            for (auto it = free_.rbegin(); it != free_.rend(); ++it) {
                if (it->second >= size) {
                    found = std::prev(it.base());
                    break;
                }
            }
        } else {
            found = std::find_if(free_.begin(), free_.end(), [size](auto & gap) { return gap.second >= size; });
        }
        if (found == free_.end()) return none;
        const auto [start, length] = *found;
        // A smaller hole is safe if another interval still holds the scratch.
        if (length - size < keep_gap && std::none_of(free_.begin(), free_.end(), [&](const auto & gap) {
                return gap.first != start && gap.second >= keep_gap;
            })) return none;
        const auto offset = expert ? start + length - size : start;
        // Reserve the return node before changing a range. Destructors
        // must be able to release GPU memory even at the host budget limit.
        if (size == length) {
            live_.insert(free_.extract(found));
        } else {
            live_.emplace(offset, size);
            if (expert) {
                found->second -= size;
            } else {
                auto node = free_.extract(found);
                node.key() += size;
                node.mapped() -= size;
                free_.insert(std::move(node));
            }
        }
        available_ -= size;
        return offset;
    }

    void give(std::size_t offset, std::size_t bytes) {
        auto size = size_for(bytes);
        auto range = live_.find(offset);
        if (range == live_.end() || range->second != size) throw std::logic_error("invalid RTX range release");
        auto node = live_.extract(range);
        available_ += size;
        auto right = free_.lower_bound(offset);
        if (right != free_.end() && offset + size == right->first) {
            size += right->second;
            right = free_.erase(right);
        }
        if (right != free_.begin()) {
            auto left = std::prev(right);
            if (left->first + left->second == offset) {
                left->second += size;
                return;
            }
        }
        node.mapped() = size;
        free_.insert(right, std::move(node));
    }

private:
    std::map<std::size_t, std::size_t> free_, live_;
    std::size_t available_;
};

}
