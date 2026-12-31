#pragma once

#include <cstddef>
#include <iomanip>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

namespace qwen35b {

struct RequestLog {
    std::size_t limit = 0, reasoning_tokens = 0, matched = 0;
    unsigned source = 0, busy = 0;
    bool default_limit = false, has_source = false, pinned = false;
    std::string region, effort, policy, failure, prior_effort, change;

    void consider(unsigned agent, std::size_t prefix, std::string next, std::string prior = {},
            std::string difference = {}) {
        if (has_source && matched >= prefix) return;
        has_source = true;
        matched = prefix;
        source = agent;
        region = std::move(next);
        prior_effort = std::move(prior);
        change = std::move(difference);
    }

    std::string start(std::string_view id, unsigned agent, std::size_t input, std::size_t cached,
            bool live, std::string_view bypass) const {
        std::ostringstream out;
        out << id << "  slot " << agent << (pinned ? " pinned" : "") << "  ";
        if (!bypass.empty()) out << "cache off (" << bypass << ")";
        else if (cached) out << (live ? "live " : "restored ") << cached << "/" << input;
        else out << (has_source ? "miss" : "cold");
        out << "  prefill " << input - cached;
        if (bypass.empty() && has_source && (!cached || matched > cached)) {
            out << "  slot " << source << " matched " << matched << " tokens";
            if (matched > cached) out << ", replay " << matched - cached;
            if (matched < input) out << ", next " << region;
            if (change == "effort") out << " (" << prior_effort << " -> " << effort << ")";
            else if (!change.empty()) out << " (" << change << ")";
        }
        if (busy) out << "  busy slots " << busy;
        if (!effort.empty()) out << "  reasoning " << effort;
        if (!policy.empty()) out << "  tools " << policy;
        return out.str();
    }

    std::string finish(std::string_view id, unsigned agent, std::string_view reason, bool thinking,
            std::size_t generated, std::size_t calls, double prefill, double first, double elapsed) const {
        std::ostringstream out;
        out << id << "  slot " << agent << "  " << (reason == "length" ? "limit reached" : reason);
        if (reason == "length" && thinking) out << " during reasoning";
        out << "  output " << generated << "/" << limit;
        if (default_limit) out << " (default limit)";
        if (reasoning_tokens) out << "  reasoning " << reasoning_tokens;
        if (calls) out << "  tool calls " << calls;
        out << std::fixed << std::setprecision(2);
        if (first > 0) out << "  prefill " << prefill << "s  first token " << first << "s";
        out << "  total " << elapsed << "s";
        return out.str();
    }
};

} // namespace qwen35b
