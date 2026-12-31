#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace qwen35b {

struct PromptCheckpoints {
    static constexpr std::size_t mib = 1024 * 1024;
    std::size_t budget, interval;
    // Scheduling lower bound only. Admission counts each retained buffer.
    std::size_t charge = 1;

    static PromptCheckpoints plan(std::size_t memory, std::size_t spacing) {
        if (memory > std::numeric_limits<std::size_t>::max() / mib)
            throw std::invalid_argument("prompt cache budget overflow");
        return {memory * mib, spacing};
    }

    // Long tool turns can be replayed with a changed suffix. Save only
    // committed positions and avoid per-token copies on short turns.
    std::size_t decode_spacing() const {
        return interval && budget / charge >= 3 ? std::max<std::size_t>(2048, interval / 8) : 0;
    }

    // Give an idle agent a few fallback prefixes when other agents churn
    // through the shared cache. Prefer the last live-path snapshot in each
    // completed band, even if a generation crossed a grid line.
    struct Anchors {
        std::size_t step, tip;
        std::array<std::size_t, 3> lengths{};

        void consider(std::size_t length) {
            if (!step || !length || length >= tip) return;
            const auto age = (tip - 1) / step - (length - 1) / step;
            if (age && age <= lengths.size()) lengths[age - 1] = std::max(lengths[age - 1], length);
        }
        bool contains(std::size_t length) const {
            return length && std::ranges::find(lengths, length) != lengths.end();
        }
    };
    Anchors anchors(std::size_t tip) const {
        return {interval ? std::max<std::size_t>(2048, interval / 2) : 0, tip};
    }

    // Keep a coarse grid throughout the prompt. Each finer grid covers
    // its final four intervals, down to 2K by default.
    std::size_t next(std::size_t pos, std::size_t end, bool live_append = false) const {
        if (!interval || budget / charge < 3) return end;
        auto next = interval > end ? end : std::min(end, (pos / interval + 1) * interval);
        // A short live extension already has nearby endpoint coverage. Avoid
        // splitting a single GPU batch at a fine grid line. Preserve coarse
        // anchors and explicit conversation, tool, fork and suffix splits.
        if (live_append && end - pos <= 4096) return next;
        for (auto step = interval; step >= 4096 && step % 2 == 0;) {
            step /= 2;
            if (step >= end) continue;
            const auto candidate = (pos / step + 1) * step;
            if (candidate < next && end - candidate <= 4 * step) next = candidate;
        }
        return next;
    }

    static std::size_t setting(const char * name, std::size_t fallback) {
        const char * value = std::getenv(name);
        if (!value) return fallback;
        const auto end = value + std::string_view(value).size();
        std::size_t result{};
        auto [ptr, error] = std::from_chars(value, end, result);
        if (error != std::errc{} || ptr != end)
            throw std::invalid_argument(std::string(name) + " must be a nonnegative integer");
        return result;
    }

    static std::size_t tokenizer_budget() {
        const auto limit = setting("QWEN35B_PROMPT_CACHE_MIB", 4096);
        return plan(std::min(limit, setting("QWEN35B_TOKENIZER_CACHE_MIB", 8)), 0).budget;
    }

    static PromptCheckpoints configured() {
        return plan(setting("QWEN35B_PROMPT_CACHE_MIB", 4096),
                setting("QWEN35B_CHECKPOINT_TOKENS", 16384));
    }
};

} // namespace qwen35b
