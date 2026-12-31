#include "qwen35b/expert_executor.hpp"
#include "qwen35b/recurrent_state.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace qwen35b {
namespace {

std::vector<float> project(const TensorView & weights, std::span<const float> input) {
    if (weights.columns() != input.size()) {
        throw std::invalid_argument("expert projection input width mismatch");
    }
    std::vector<float> output(weights.rows());
    std::vector<float> row(input.size());
    for (std::size_t i = 0; i < output.size(); ++i) {
        decode_row(weights.encoding, weights.row(i), row);
        output[i] = static_cast<float>(std::inner_product(row.begin(), row.end(), input.begin(), 0.0));
    }
    return output;
}

}

std::array<ExpertRoute, routed_experts + 1> select_experts(unsigned layer, std::span<const float> logits, bool shared) {
    const auto shared_count = shared ? 1u : 0u;
    if (logits.size() < routed_experts + shared_count || (shared && !std::isfinite(logits.back()))) {
        throw std::runtime_error("invalid Qwen4 expert router output");
    }
    // Visit IDs in ascending order and insert only strictly better scores.
    // Equal logits therefore keep the lower ID without sorting all 256 rows.
    std::array<float, compact_router_width + 1> row{};
    std::fill_n(row.begin(), routed_experts, -std::numeric_limits<float>::infinity());
    for (unsigned i = 0; i < logits.size() - shared_count; ++i) {
        const auto value = logits[i];
        if (!std::isfinite(value)) throw std::runtime_error("invalid Qwen4 expert router output");
        if (value <= row[routed_experts - 1]) continue;
        unsigned j = routed_experts - 1;
        while (j && value > row[j - 1]) {
            row[j] = row[j - 1];
            row[routed_experts + j] = row[routed_experts + j - 1];
            --j;
        }
        row[j] = value;
        row[routed_experts + j] = float(i);
    }
    row.back() = logits.back();
    return unpack_experts(layer, std::span(row).first(compact_router_width + shared_count), shared);
}

std::array<ExpertRoute, routed_experts + 1> unpack_experts(unsigned layer, std::span<const float> row, bool shared) {
    if (row.size() != compact_router_width + shared) {
        throw std::invalid_argument("incorrect compact router width");
    }
    std::array<ExpertRoute, routed_experts + 1> routes{};
    float sum = 0;
    for (std::size_t i = 0; i < routed_experts; ++i) {
        const auto id = row[routed_experts + i];
        if (!(id >= 0 && id < float(std::numeric_limits<unsigned>::max())) || !std::isfinite(row[i])) {
            throw std::runtime_error("invalid compact expert route");
        }
        const float weight = std::exp(row[i] - row[0]);
        routes[i] = {{layer, unsigned(id)}, weight};
        sum += weight;
    }
    for (auto & route : std::span(routes).first(routed_experts)) {
        route.coefficient /= sum;
    }
    if (shared) {
        routes.back() = {{layer, ExpertKey::shared}, sigmoid(row.back())};
    }
    return routes;
}

ExpertWeights ExpertWeights::from_model(const ModelArchive & archive, ExpertKey key) {
    const auto prefix = "blk." + std::to_string(key.layer) + ".ffn_";
    const auto select = [&](const char * projection) {
        if (key.expert == ExpertKey::shared) {
            return archive.tensor(prefix + projection + "_shexp.weight");
        }
        return archive.tensor(prefix + projection + "_exps.weight").slice(key.expert);
    };
    ExpertWeights weights{{select("gate"), select("up"), select("down")}};
    const auto & [gate, up, down] = weights.projections;
    if (gate.axes != up.axes || down.columns() != gate.rows() || down.rows() != gate.columns()) {
        throw std::runtime_error("incompatible expert gate, up or down projection dimensions");
    }
    return weights;
}

std::size_t ExpertWeights::bytes() const {
    std::size_t bytes = 0;
    for (const auto & projection : projections) {
        bytes += projection.bytes.size();
    }
    return bytes;
}

std::vector<float> reference_expert(const ExpertWeights & weights, std::span<const float> input) {
    auto gate = project(weights.projections[0], input);
    const auto up = project(weights.projections[1], input);
    for (std::size_t i = 0; i < gate.size(); ++i) {
        gate[i] = up[i] * gate[i] / (1.0f + std::exp(-gate[i]));
    }
    return project(weights.projections[2], gate);
}

}
