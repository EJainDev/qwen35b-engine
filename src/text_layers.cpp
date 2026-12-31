#include "text_model_state.hpp"
#include "cpu_workers.hpp"
#include "decode_profile.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace qwen35b {
namespace {

constexpr std::size_t projection_tile = 1024;

void distribute(std::span<float> residual, std::span<const float> output, std::span<const float> injection) {
    for (std::size_t stream = 0; stream < Profile::streams; ++stream) {
        const float weight = 2 * sigmoid(injection[stream]);
        for (std::size_t i = 0; i < Profile::width; ++i) {
            residual[stream * Profile::width + i] += weight * output[i];
        }
    }
}

auto expert_routers(const ModelArchive & archive, const std::string & prefix) {
    const auto shared = prefix + "ffn_gate_inp_shexp.weight";
    return std::array{&archive.tensor(prefix + "ffn_gate_inp.weight"), archive.contains(shared) ? &archive.tensor(shared) : nullptr};
}

auto recurrent_weights(const ModelArchive & archive, const std::string & prefix) {
    const auto tensor = [&](const char * name) -> const TensorView & { return archive.tensor(prefix + name); };
    return std::tuple{RecurrentWeights{tensor("attn_qkv_gate.weight"), tensor("ssm_beta_alpha.weight"),
            tensor("ssm_conv1d.weight"), tensor("ssm_a"), tensor("ssm_dt.bias"), tensor("ssm_norm.weight"),
            tensor("ssm_out.weight")},
        MixWeights{tensor("hc_attn_norm.weight"), tensor("hc_attn_down_inject.weight"), tensor("hc_attn_up.weight")},
        MixWeights{tensor("hc_ffn_norm.weight"), tensor("hc_ffn_down_inject.weight"), tensor("hc_ffn_up.weight")}};
}

template<std::size_t Count>
auto projections(ExpertExecutor & device, const ModelArchive & archive, const std::string & prefix,
        const std::array<const char *, Count> & names, std::span<const float> input) {
    const DecodeScope elapsed(DecodePhase::cuda_dense);
    std::array<const TensorView *, Count> weights;
    for (std::size_t i = 0; i < Count; ++i) {
        weights[i] = &archive.tensor(prefix + names[i]);
    }
    return device.linear_many(weights, input);
}

}

// Resolve names once. The archive owns all views for the engine lifetime.
void TextInference::State::prepare_block(unsigned id, bool recurrent) {
    const auto prefix = "blk." + std::to_string(id) + ".";
    layer_routers[id] = expert_routers(archive, prefix);
    if (recurrent) {
        recurrent_blocks[id].emplace(recurrent_weights(archive, prefix));
        next_projections[id] = &std::get<0>(*recurrent_blocks[id]).qkv_gate;
        return;
    }
    const auto tensor = [&](const char * name) { return &archive.tensor(prefix + name); };
    sparse_blocks[id].emplace(SparseBlock{
        {*tensor("hc_attn_norm.weight"), *tensor("hc_attn_down_inject.weight"), *tensor("hc_attn_up.weight")},
        {*tensor("hc_ffn_norm.weight"), *tensor("hc_ffn_down_inject.weight"), *tensor("hc_ffn_up.weight")},
        {tensor("attn_q.weight"), tensor("attn_k.weight"), tensor("attn_v.weight"),
            tensor("indexer.q_proj.weight"), tensor("indexer.k_proj.weight")},
        {tensor("attn_q_norm.weight"), tensor("attn_k_norm.weight"),
            tensor("indexer.q_norm.weight"), tensor("indexer.k_norm.weight")},
        tensor("attn_output.weight")});
    if (id < Profile::trunk) next_projections[id] = sparse_blocks[id]->dense.front();
}

LayerState::LayerState(bool recurrent, std::size_t context, ExpertExecutor & device) {
    if (recurrent) {
        recurrence = device.make_recurrence();
    } else {
        attention.emplace(context, Profile::dense_width, Profile::dense_keys, Profile::index_width,
                Profile::pool, Profile::index_budget, device.sparse_attention(context));
    }
}

Vector TextInference::State::matrix(std::string_view name, std::span<const float> input) {
    const DecodeScope elapsed(name == "output.weight" ? DecodePhase::cuda_head : DecodePhase::cuda_dense);
    const auto & tensor = archive.tensor(name);
    if (input.size() != tensor.columns()) {
        throw std::runtime_error("projection input width mismatch for " + std::string(name));
    }
    return device.linear(tensor, input);
}

const Vector & TextInference::State::small(std::string_view name) {
    const auto & view = archive.tensor(name);
    const auto found = small_weights.find(view.bytes.data());
    if (found != small_weights.end()) {
        return found->second;
    }
    if (view.axes.size() > 2 || view.rows() * view.columns() > 100'000) {
        throw std::runtime_error("unexpected large control weight " + std::string(name));
    }
    const MappedRead access(view);
    Vector result(view.rows() * view.columns());
    for (std::size_t row = 0; row < view.rows(); ++row) {
        decode_row(view.encoding, view.row(row), std::span(result).subspan(row * view.columns(), view.columns()));
    }
    return small_weights.emplace(view.bytes.data(), std::move(result)).first->second;
}

Vector TextInference::State::embed(std::uint32_t token) const {
    const auto & embeddings = archive.tensor("token_embd.weight");
    Vector result(embeddings.columns());
    embeddings.decode_file_row(embeddings.row(token), result);
    return result;
}

TextInference::State::Mixed TextInference::State::mix(std::span<const float> residual, const std::string & prefix, bool inject,
        std::span<const TensorView * const> routers) {
    const DecodeScope elapsed(DecodePhase::cuda_dense);
    auto output = device.mix(archive.tensor(prefix + "_norm.weight"),
            archive.tensor(prefix + (inject ? "_down_inject.weight" : "_down.weight")),
            archive.tensor(prefix + "_up.weight"), residual, routers);
    Vector injection;
    const auto routing_start = output.begin() + Profile::width + (inject ? Profile::streams : 0);
    Vector routing(routing_start, output.end());
    if (inject) {
        injection.assign(output.begin() + Profile::width, routing_start);
    }
    output.resize(Profile::width);
    return {std::move(output), std::move(injection), std::move(routing)};
}

void TextInference::State::insert_engram(Vector & residual, const std::string & prefix,
        std::span<const float> row, EngramFilter & filter) {
    auto pair = projections(device, archive, prefix, std::array{"ple_key.weight", "ple_value.weight"}, row);
    insert_projected_engram(residual, prefix, pair[0], pair[1], filter);
}

void TextInference::State::insert_projected_engram(std::span<float> residual, const std::string & prefix,
        std::span<const float> keys, std::span<const float> values, EngramFilter & filter) {
    constexpr auto width = Profile::width, wide = Profile::wide, stride = wide + width;
    constexpr auto dilation = EngramFilter::dilation;
    const auto tokens = residual.size() / wide;
    const std::span<const float> key_gain = small(prefix + "ple_norm_key.weight");
    const std::span<const float> query_gain = small(prefix + "ple_norm_query.weight");
    const std::span<const float> norm_gain = small(prefix + "ple_norm_conv.weight");
    const std::span<const float> conv = small(prefix + "ple_conv1d.weight");
    if (!tokens || residual.size() % wide || keys.size() < (tokens - 1) * stride + wide ||
            values.size() < (tokens - 1) * stride + width || key_gain.size() != wide ||
            query_gain.size() != wide || norm_gain.size() != wide || conv.size() != wide * 4) {
        throw std::runtime_error("incompatible Engram projection or gains");
    }
    const auto apply = [&](std::size_t first, std::size_t last) {
        // Scratch lives for one worker pass. Reuse query for the convolution
        // output and key for the normalized input once the gate is known.
        std::array<float, width> key, query, gated;
        for (auto job = first; job < last; ++job) {
            const auto stream = job % Profile::streams;
            const auto phase = job / Profile::streams;
            auto & chain = filter.chains[((filter.phase + phase) % dilation) * Profile::streams + stream];
            const auto offset = stream * width;
            for (auto row = phase; row < tokens; row += dilation) {
                auto * dest = residual.data() + row * wide + offset;
                std::copy_n(keys.data() + row * stride + offset, width, key.begin());
                std::copy_n(dest, width, query.begin());
                rms_normalize(key, key_gain.subspan(offset, width), token_epsilon);
                rms_normalize(query, query_gain.subspan(offset, width), token_epsilon);
                const float score = std::inner_product(key.begin(), key.end(), query.begin(), 0.0f) / std::sqrt(float(width));
                const float root = score == 0 ? 0 : std::copysign(std::sqrt(std::max(1.0e-6f, std::abs(score))), score);
                const float weight = sigmoid(root);
                for (std::size_t i = 0; i < width; ++i) {
                    gated[i] = weight * values[row * stride + i];
                }
                key = gated;
                rms_normalize(key, norm_gain.subspan(offset, width), token_epsilon);
                chain.advance(key, conv.subspan(offset * 4, width * 4), query);
                for (std::size_t i = 0; i < width; ++i) {
                    dest[i] += gated[i] + silu(query[i]);
                }
            }
        }
    };
    if (tokens >= 32) {
        device.cpu_workers().run(filter.chains.size(), 1, apply);
    } else {
        apply(0, std::min<std::size_t>(tokens, dilation) * Profile::streams);
    }
    filter.phase = (filter.phase + tokens) % dilation;
}

void TextInference::State::prepare_rotation(RotaryPosition position) {
    if (position != rotation_position) {
        rotary_coefficients(rotation, position, rotary_base);
        rotation_position = position;
    }
}

Vector TextInference::State::attend(const std::string & prefix, LayerState & layer, std::vector<Vector> projected,
        RotaryPosition position, const SparseAttentionResidual * residual) {
    auto & query_gate = projected[0];
    Vector query, gate;
    auto & key = projected[1];
    const auto & value = projected[2];
    auto & index_query = projected[3];
    const auto & index_key = projected[4];
    prepare_rotation(position);
    query.reserve(query_gate.size() / 2);
    gate.reserve(query_gate.size() / 2);
    const auto & q_gain = small(prefix + "attn_q_norm.weight");
    for (std::size_t start = 0; start < query_gate.size(); start += 2 * Profile::dense_width) {
        auto head = std::span(query_gate).subspan(start, Profile::dense_width);
        rms_normalize(head, q_gain, token_epsilon);
        rotary_interleaved(head, rotation);
        query.insert(query.end(), head.begin(), head.end());
        gate.insert(gate.end(), query_gate.begin() + start + Profile::dense_width,
                query_gate.begin() + start + 2 * Profile::dense_width);
    }
    const auto & k_gain = small(prefix + "attn_k_norm.weight");
    for (std::size_t start = 0; start < key.size(); start += Profile::dense_width) {
        auto head = std::span(key).subspan(start, Profile::dense_width);
        rms_normalize(head, k_gain, token_epsilon);
        rotary_interleaved(head, rotation);
    }
    const auto & index_q_gain = small(prefix + "indexer.q_norm.weight");
    for (std::size_t start = 0; start < index_query.size(); start += Profile::index_width) {
        auto head = std::span(index_query).subspan(start, Profile::index_width);
        rms_normalize(head, index_q_gain, token_epsilon);
        rotary_interleaved(head, rotation);
    }
    const auto fused = layer.attention->uses_backend_next();
    const auto & output_weights = archive.tensor(prefix + "attn_output.weight");
    auto output = [&] {
        const DecodeScope elapsed(DecodePhase::attention);
        return layer.attention->attend(query, key, value, index_query, index_key, small(prefix + "indexer.k_norm.weight"),
                rotary_dimensions, rotary_base, token_epsilon, position,
                fused ? SparseAttentionOutput{gate, &output_weights, residual} : SparseAttentionOutput{});
    }();
    if (fused) {
        return output;
    }
    for (std::size_t i = 0; i < output.size(); ++i) {
        output[i] *= sigmoid(gate[i]);
    }
    const DecodeScope elapsed(DecodePhase::cuda_dense);
    return device.linear(output_weights, output);
}

Vector TextInference::State::experts(unsigned layer, std::span<const float> input, std::span<const float> logits,
        bool shared, bool admit) {
    const auto routes = select_experts(layer, logits, shared);
    return device.execute(std::span(routes).first(routed_experts + shared), input, admit);
}

// A projection tile may cut through a sequence or span several agents.
template<class T, class Select>
static auto tile_rows(std::span<const SequenceRows<LayerState *>> segments, std::size_t offset,
        std::size_t count, std::array<SequenceRows<T>, RtxDevice::max_agents> & rows, Select select) {
    unsigned n = 0;
    for (const auto & [memory, size] : segments) {
        if (offset >= size) {
            offset -= size;
            continue;
        }
        const auto take = std::min(count, size - offset);
        rows.at(n++) = {select(*memory), unsigned(take)};
        offset = 0;
        count -= take;
        if (!count) break;
    }
    return std::span(rows).first(n);
}

void TextInference::State::recurrent_tile(unsigned id, LayerState & memory, std::span<float> residuals, LayerRows segments) {
    const auto & routers = layer_routers[id];
    const bool shared = routers[1] != nullptr;
    const auto & [weights, attention, ffn] = *recurrent_blocks[id];
    Vector output;
    for (std::size_t i = 0; i < residuals.size(); i += projection_tile * Profile::wide) {
        const auto tile = residuals.subspan(i, std::min(projection_tile * Profile::wide, residuals.size() - i));
        std::array<SequenceRows<RtxDevice::History>, RtxDevice::max_agents> histories;
        const auto parts = tile_rows(segments, i / Profile::wide, tile.size() / Profile::wide,
                histories, [](auto & m) { return m.recurrence; });
        const auto rows = device.recurrent_batch(memory.recurrence, weights, attention, ffn, tile,
                std::span(routers).first(shared ? 2 : 1), parts);
        output.insert(output.end(), rows.begin(), rows.end());
    }
    apply_prompt_experts(id, residuals, output, shared);
}

void TextInference::State::sparse_tile(unsigned id, LayerState & memory, std::span<float> residuals,
        std::span<const PromptItem> prompt, bool history_only, LayerRows segments) {
    const auto & block = *sparse_blocks[id];
    const auto & routers = layer_routers[id];
    const bool shared = routers[1] != nullptr;
    Vector output;
    output.reserve(prompt.size() * (device.has_prompt() ? compact_router_width + shared :
            Profile::width + Profile::streams + routers[0]->rows() + shared));
    std::array<RotaryPosition, projection_tile> positions;
    for (std::size_t i = 0; i < prompt.size(); i += projection_tile) {
        const auto count = std::min(projection_tile, prompt.size() - i);
        std::ranges::transform(prompt.subspan(i, count), positions.begin(), &PromptItem::position);
        std::array<SequenceRows<SparseAttention *>, RtxDevice::max_agents> histories;
        const auto parts = tile_rows(segments, i, count, histories, [](auto & m) { return &*m.attention; });
        const SparseBatch batch{*memory.attention, block.attention, block.ffn, block.dense, block.gains,
            *block.output, std::span(routers).first(shared ? 2 : 1),
            std::span(positions).first(count), rotary_dimensions, rotary_base, history_only, parts};
        const auto rows = device.sparse_batch(batch, residuals.subspan(i * Profile::wide, count * Profile::wide));
        output.insert(output.end(), rows.begin(), rows.end());
    }
    if (!history_only) apply_prompt_experts(id, residuals, output, shared);
}

void TextInference::State::apply_prompt_experts(unsigned id, std::span<float> residuals,
        std::span<const float> output, bool shared) {
    const auto tokens = residuals.size() / Profile::wide;
    const auto stride = output.size() / tokens;
    const auto routes_per_token = routed_experts + shared;
    const bool retained = device.has_prompt() && tokens > RtxDevice::max_agents;
    std::vector<ExpertRoute> routes;
    routes.reserve(tokens * routes_per_token);
    Vector inputs;
    if (!retained) {
        inputs.reserve(tokens * Profile::width);
    }
    for (std::size_t i = 0; i < tokens; ++i) {
        const auto values = output.subspan(i * stride, stride);
        const auto selected = retained ? unpack_experts(id, values, shared) :
                select_experts(id, values.subspan(Profile::width + Profile::streams), shared);
        routes.insert(routes.end(), selected.begin(), selected.begin() + routes_per_token);
        if (!retained) {
            inputs.insert(inputs.end(), values.begin(), values.begin() + Profile::width);
        }
    }
    const auto experts = device.execute_prompt_layer(routes, routes_per_token, inputs, Profile::width);
    if (device.has_prompt()) {
        return;
    }
    for (std::size_t i = 0; i < tokens; ++i) {
        distribute(residuals.subspan(i * Profile::wide, Profile::wide),
                std::span(experts).subspan(i * Profile::width, Profile::width),
                output.subspan(i * stride + Profile::width, Profile::streams));
    }
    if (!std::ranges::all_of(residuals, [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("nonfinite residual in prompt tile at layer " + std::to_string(id));
    }
}

void TextInference::State::block(unsigned id, LayerState & memory, std::span<float> residual, RotaryPosition position, bool admit,
        RecurrentPlacement placement, const TensorView * next_projection) {
    const auto & routers = layer_routers[id];
    const bool shared = routers[1] != nullptr;
    const auto routing_weights = std::span(routers).first(shared ? 2 : 1);
    // The previous layer has recorded its routes. Run lookahead after this
    // layer's GPU work is in flight, before the next host routing decision.
    const auto lookahead = [this, id, admit] {
        if (admit && id && id < Profile::trunk) device.prefetch_experts(id - 1);
    };
    if (memory.recurrence) {
        placement.before_routes = lookahead;
        const auto & [weights, attention, ffn] = *recurrent_blocks[id];
        Vector owned;
        const auto values = [&]() -> std::span<const float> {
            const DecodeScope elapsed(DecodePhase::recurrent);
            if (placement.keep_on_device)
                return device.recurrent_layer_view(memory.recurrence, weights, attention, ffn, residual, routing_weights, placement);
            // Unchained expert execution can reuse host_result immediately.
            owned = device.recurrent_layer(memory.recurrence, weights, attention, ffn, residual, routing_weights, placement);
            return owned;
        }();
        if (placement.keep_on_device) {
            const auto routes = select_experts(id, values.subspan(Profile::width + Profile::streams), shared);
            device.execute_recurrent(std::span(routes).first(routed_experts + shared), values.first(Profile::width), admit,
                    next_projection);
            return;
        }
        distribute(residual, experts(id, values.first(Profile::width), values.subspan(Profile::width + Profile::streams),
                shared, admit), values.subspan(Profile::width, Profile::streams));
    } else {
        const auto & [attention, ffn, dense, gains, projection] = *sparse_blocks[id];
        if (memory.attention->uses_backend_next()) {
            const SparseAttentionResidual tail{residual, {}, ffn, routing_weights, placement.keep_on_device, true};
            const auto output = [&] {
                const auto prepared = [&] {
                    const DecodeScope elapsed(DecodePhase::cuda_dense);
                    return device.sparse_inputs_device(attention, residual, dense, gains, placement.input_on_device);
                }();
                prepare_rotation(position);
                const DecodeScope elapsed(DecodePhase::attention);
                return memory.attention->attend_device(prepared, rotation, rotary_dimensions, rotary_base, position,
                        {{}, projection, &tail, lookahead});
            }();
            if (placement.keep_on_device) {
                const std::span routed(output);
                const auto routes = select_experts(id, routed.subspan(Profile::width + Profile::streams), shared);
                device.execute_recurrent(std::span(routes).first(routed_experts + shared), routed.first(Profile::width),
                        admit, next_projection);
                return;
            }
            std::ranges::copy(std::span(output).first(residual.size()), residual.begin());
            const auto routed = std::span(output).subspan(residual.size());
            distribute(residual, experts(id, routed.first(Profile::width), routed.subspan(Profile::width + Profile::streams),
                    shared, admit), routed.subspan(Profile::width, Profile::streams));
        } else {
            // No in-flight GPU work to hide speculative scheduling here.
            const auto mixed = [&] {
                const DecodeScope elapsed(DecodePhase::cuda_dense);
                return placement.input_on_device ? device.mix_from_recurrent(attention, residual) :
                        device.mix(attention.norm, attention.down, attention.up, residual, {});
            }();
            const std::span values(mixed);
            auto projected = [&] {
                const DecodeScope elapsed(DecodePhase::cuda_dense);
                return device.linear_many(dense, values.first(Profile::width));
            }();
            const auto prefix = "blk." + std::to_string(id) + ".";
            distribute(residual, attend(prefix, memory, std::move(projected), position), values.subspan(Profile::width));
            const auto ffn = mix(residual, prefix + "hc_ffn", true, routing_weights);
            distribute(residual, experts(id, ffn.values, ffn.routing, shared, admit), ffn.injection);
        }
    }
    if (!std::ranges::all_of(residual, [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("nonfinite residual at layer " + std::to_string(id) +
                " and rotary position " + std::to_string(position[0]));
    }
}

}
