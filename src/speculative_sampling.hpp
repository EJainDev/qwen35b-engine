#pragma once

#include "qwen35b/text_inference.hpp"
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace qwen35b::speculative {

struct Outcome {
    std::uint32_t id;
    double mass;
};

using Distribution = std::vector<Outcome>;

// Choose a width from committed outcomes only. Never use live timings to
// change the RNG path. Estimated 1/2/3-row costs are 15/24/33 ms.
inline unsigned adaptive_depth(const Completion & stats, double confidence = 1.0) {
    if (stats.first_trials < 6) return 2;
    if (stats.first_trials >= 12 && 5 * stats.first_hits < 3 * stats.first_trials)
        return 0;
    if (confidence < 0.15 || !stats.second_trials) return 1;
    // A second proposal must earn > (33/24 - 1) times the first round's
    // expected output. Use conditional trials (excluding early rejection).
    return 8 * stats.first_hits * stats.second_hits >
            3 * (stats.first_trials + stats.first_hits) * stats.second_trials ? 2 : 1;
}

// Input is sorted by descending logit, breaking ties by ascending vocabulary ID.
template<class Ranked>
Distribution normalize(std::span<Ranked> ranked, const Sampling & sampling) {
    if (ranked.empty() || !sampling.top_k || !std::isfinite(ranked.front().score))
        throw std::invalid_argument("missing or invalid speculative logits");
    if (!sampling.temperature) return {{ranked.front().id, 1}};
    const auto k = std::min<std::size_t>(ranked.size(), sampling.top_k);
    Distribution dist;
    dist.reserve(k);
    double sum = 0;
    for (auto candidate : ranked.first(k)) {
        const double mass = std::exp(double(candidate.score - ranked.front().score) / sampling.temperature);
        if (!std::isfinite(mass)) throw std::runtime_error("invalid speculative mass");
        if (mass) dist.push_back({candidate.id, mass});
        sum += mass;
    }
    double prefix = 0;
    std::size_t keep = 0;
    while (keep < dist.size() && prefix < sampling.top_p * sum) prefix += dist[keep++].mass;
    dist.resize(keep);
    for (auto & entry : dist) entry.mass /= prefix;
    return dist;
}

inline double probability(const Distribution & dist, std::uint32_t id) {
    for (const auto & entry : dist) if (entry.id == id) return entry.mass;
    return 0;
}

inline std::uint32_t draw(const Distribution & dist, std::mt19937_64 & rng) {
    if (dist.empty()) throw std::invalid_argument("empty distribution");
    if (dist.size() == 1) return dist.front().id;
    double at = std::generate_canonical<double, 53>(rng);
    for (const auto & entry : dist) {
        if (at < entry.mass) return entry.id;
        at -= entry.mass;
    }
    return dist.back().id;
}

struct Decision { std::uint32_t id; bool accepted; };

inline Decision verify(const Distribution & target, const Distribution & draft, std::uint32_t proposal,
        std::mt19937_64 & rng) {
    const double p = probability(target, proposal);
    const double q = probability(draft, proposal);
    if (!(q > 0)) throw std::invalid_argument("proposal outside draft support");
    if (p >= q || (p > 0 && std::generate_canonical<double, 53>(rng) * q < p)) return {proposal, true};
    // IDs unique to q contribute zero to the positive part of p-q.
    Distribution residual;
    double total = 0;
    for (const auto & entry : target) {
        const auto mass = entry.mass - probability(draft, entry.id);
        if (mass > 0) {
            total += mass;
            residual.push_back({entry.id, mass});
        }
    }
    if (!total) return {draw(target, rng), false}; // roundoff for indistinguishable distributions
    for (auto & entry : residual) entry.mass /= total;
    return {draw(residual, rng), false};
}

} // namespace qwen35b::speculative
