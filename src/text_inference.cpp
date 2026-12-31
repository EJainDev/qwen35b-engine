#include "text_model_state.hpp"
#include "cpu_workers.hpp"
#include "decode_profile.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <exception>
#include <iterator>
#include <numeric>
#include <ranges>
#include <stdexcept>
#include "speculative_sampling.hpp"

namespace qwen35b {

TextInference::State::State(const ModelArchive & model, const Engram & lookup, std::size_t limit, bool use_mtp, unsigned agents) :
    archive(model), engram(lookup), context(limit), mtp(use_mtp), device(model, ExpertExecutor::capacity, false, agents),
    recurrent_layers(model.integers("qwen4exp.attention.recurrent_layers")),
    engram_layers(model.integers("qwen4exp.ple.layers")), rotary_base(model.number("qwen4exp.rope.freq_base")),
    rotary_dimensions(model.integer("qwen4exp.rope.dimension_count")), eos(model.integer("tokenizer.ggml.eos_token_id")) {
    if (context < 4 || context > max_context || model.string("general.architecture") != "qwen4exp" ||
            recurrent_layers.size() != Profile::trunk + 1 || recurrent_layers.back() ||
            model.integer("qwen4exp.embedding_length") != Profile::width ||
            model.integer("qwen4exp.hyper_connection.count") != Profile::streams ||
            rotary_dimensions % 2 || rotary_dimensions > Profile::index_width ||
            model.integer("qwen4exp.expert_used_count") != 8 || model.integer("qwen4exp.nextn_predict_layers") != 1 ||
            engram_layers != Numbers{1} || model.integers("qwen4exp.rope.dimension_sections") != Numbers{11, 11, 10, 0}) {
        throw std::invalid_argument("incompatible Qwen4 35B-A3B configuration");
    }
    static_assert(Profile::trunk <= 40 && max_context <= 1048576 && Profile::wide <= 8192);
    checkpoint_plan = PromptCheckpoints::configured();
    checkpoint_plan.charge = Profile::wide * sizeof(float);
    rotation.resize(rotary_dimensions / 2);
    sequences.resize(agents);
    for (auto & sequence : sequences) sequence.history.reserve(Profile::trunk);
    for (std::size_t i = 0; i < Profile::trunk; ++i) {
        for (auto & sequence : sequences)
            sequence.history.emplace_back(recurrent_layers[i] != 0, context, device);
        if (recurrent_layers[i]) {
            checkpoint_plan.charge += RtxDevice::recurrence_bytes();
        }
        prepare_block(i, recurrent_layers[i] != 0);
    }
    sparse_layers = std::ranges::count(recurrent_layers | std::views::take(Profile::trunk), 0u);
    if (sparse_layers != 10) throw std::invalid_argument("expected ten sparse trunk layers");
    if (mtp) {
        prepare_block(Profile::draft, false);
        draft_history.emplace(false, context, device);
    }
}

TextInference::TextInference(const ModelArchive & model, const Engram & engram, std::size_t context, bool mtp, unsigned agents) {
    static_assert(max_agents == RtxDevice::max_agents);
    if (!agents || agents > max_agents || (mtp && agents != 1))
        throw std::invalid_argument("expected 1-4 agents or a single speculative sequence");
    state_ = std::make_unique<State>(model, engram, context, mtp, agents);
}
TextInference::~TextInference() = default;

Vector TextInference::State::project_engram_batch(std::span<const std::uint32_t> tokens, std::size_t start) {
    const auto prefix = "blk." + std::to_string(engram_layers.front()) + ".";
    const std::array weights{&archive.tensor(prefix + "ple_key.weight"), &archive.tensor(prefix + "ple_value.weight")};
    if (weights[0]->rows() != Profile::wide || weights[1]->rows() != Profile::width) {
        throw std::invalid_argument("invalid batched Engram projection shape");
    }
    // Bound Engram GPU input and output staging independently of the MoE
    // batch. The host projections are consumed in causal order below.
    constexpr std::size_t tile = 1024;
    const auto width = weights.front()->columns();
    Vector rows(std::min(tile, tokens.size() - start) * width), projected;
    if (tokens.size() - start > tile) projected.reserve((tokens.size() - start) * (Profile::wide + Profile::width));
    for (auto base = start; base < tokens.size(); base += tile) {
        const auto count = std::min(tile, tokens.size() - base);
        // Independent lookups read SSD-backed Q8 rows concurrently. Workers
        // fill disjoint slices and report exceptions back to the caller.
        std::array<std::exception_ptr, tile> errors{};
        device.cpu_workers().run(count, 8, [&](std::size_t first, std::size_t last) {
            try {
                for (auto i = first; i < last; ++i) {
                    engram.lookup(tokens.first(base + i + 1), std::span(rows).subspan(i * width, width));
                }
            } catch (...) {
                errors[first] = std::current_exception();
            }
        });
        for (const auto & error : errors) {
            if (error) std::rethrow_exception(error);
        }
        auto values = device.linear_batch_bf16(weights, std::span(rows).first(count * width));
        if (count == tokens.size() - start) return values;
        projected.insert(projected.end(), values.begin(), values.end());
    }
    return projected;
}

TextInference::State::TrunkResult TextInference::State::trunk_step(std::span<const std::uint32_t> tokens,
        std::vector<LayerState> & history, EngramFilter & engram_filter, const PromptItem & item, bool admit,
        bool keep_for_head, bool warm_decode) {
    const auto owned = item.embedding.empty() ? embed(item.token) : Vector{};
    const auto embedding = item.embedding.empty() ? std::span<const float>(owned) : item.embedding;
    Vector residual;
    residual.reserve(Profile::wide);
    for (unsigned stream = 0; stream < Profile::streams; ++stream) {
        residual.insert(residual.end(), embedding.begin(), embedding.end());
    }
    const auto engram_rows = [&] {
        const DecodeScope elapsed(DecodePhase::engram);
        return engram.prepare(tokens);
    }();
    bool residual_on_device = false;
    try {
        device.begin_token(item.token, warm_decode);
        for (unsigned i = 0; i < Profile::trunk; ++i) {
            if (i == engram_layers.front()) {
                const auto values = [&] {
                    const DecodeScope elapsed(DecodePhase::engram);
                    return engram.read(engram_rows);
                }();
                insert_engram(residual, "blk." + std::to_string(i) + ".", values, engram_filter);
            }
            const auto next = i + 1;
            const auto & layer = history[i];
            const bool cuda_residual = layer.recurrence || layer.attention->uses_backend_next();
            const bool keep_on_device = cuda_residual &&
                    (next < Profile::trunk ? next != engram_layers.front() : keep_for_head);
            const auto * next_projection = keep_on_device && next < Profile::trunk ? next_projections[next] : nullptr;
            block(i, history[i], residual, item.position, admit, {residual_on_device, keep_on_device}, next_projection);
            residual_on_device = keep_on_device;
        }
    } catch (...) {
        device.cancel_recurrent();
        throw;
    }
    return {std::move(residual), residual_on_device};
}

TextInference::State::TrunkResult TextInference::State::prefill_tile(std::span<const std::uint32_t> tokens,
        std::vector<LayerState> & history, EngramFilter & engram_filter, std::span<const PromptItem> prompt,
        std::span<const float> previous, LayerState * draft) {
    Vector residuals;
    residuals.reserve(prompt.size() * Profile::wide);
    for (const auto & item : prompt) {
        const auto owned = item.embedding.empty() ? embed(item.token) : Vector{};
        const auto embedding = item.embedding.empty() ? std::span<const float>(owned) : item.embedding;
        for (unsigned stream = 0; stream < Profile::streams; ++stream) {
            residuals.insert(residuals.end(), embedding.begin(), embedding.end());
        }
    }
    device.begin_prefill_batch(tokens.last(prompt.size()));
    try {
        if (device.grouped_prompt(prompt.size())) {
            device.upload_prompt(residuals);
        }
        for (unsigned layer = 0; layer < Profile::trunk; ++layer) {
            auto & memory = history[layer];
            if (layer == engram_layers.front()) {
                if (device.has_prompt()) {
                    device.finish_prompt(residuals);
                }
                const auto prefix = "blk." + std::to_string(layer) + ".";
                const auto projected = project_engram_batch(tokens, tokens.size() - prompt.size());
                insert_projected_engram(residuals, prefix, projected, std::span(projected).subspan(Profile::wide), engram_filter);
                if (device.grouped_prompt(prompt.size())) {
                    device.upload_prompt(residuals);
                }
            }
            if (memory.recurrence) {
                recurrent_tile(layer, memory, residuals);
            } else {
                sparse_tile(layer, memory, residuals, prompt);
            }
        }
        if (device.has_prompt()) {
            device.finish_prompt(draft ? std::span(residuals) : std::span(residuals).last(Profile::wide));
        }
        if (draft) {
            // Position zero consumes the initial zero hidden row. Never shift the
            // pooled-index boundaries by dropping it from the draft KV history.
            for (std::size_t base = 0; base < prompt.size(); base += 256) {
                const auto tile = prompt.subspan(base, std::min<std::size_t>(256, prompt.size() - base));
                const auto before = base ? std::span(residuals).subspan((base-1)*Profile::wide, Profile::wide) : previous;
                auto inputs = draft_inputs(before, std::span(residuals).subspan(base*Profile::wide), tile);
                sparse_tile(Profile::draft, *draft, inputs, tile, true);
            }
        }
    } catch (...) {
        device.cancel_recurrent();
        throw;
    }
    device.finish_prefill_batch();
    return {{residuals.end() - Profile::wide, residuals.end()}, false};
}

Vector TextInference::State::verify_tile(std::span<const std::uint32_t> tokens, std::span<const PromptItem> inputs,
        EngramFilter & filter, std::array<EngramFilter, 2> & snapshots) {
    const unsigned n = inputs.size();
    if (n < 2 || n > 3) throw std::invalid_argument("invalid verification width");
    Vector residuals(n * Profile::wide);
    for (unsigned i = 0; i < n; ++i) {
        const auto embedding = embed(inputs[i].token);
        for (unsigned s = 0; s < Profile::streams; ++s)
            std::ranges::copy(embedding, residuals.begin() + i*Profile::wide + s*Profile::width);
    }
    device.begin_prefill_batch(tokens.last(n));
    try {
        for (unsigned layer = 0; layer < Profile::trunk; ++layer) {
            if (layer == engram_layers.front()) {
                Vector row(Profile::wide);
                for (unsigned i = 0; i < n; ++i) {
                    auto output = std::span(residuals).subspan(i*Profile::wide, Profile::wide);
                    std::ranges::copy(output, row.begin());
                    const auto values = engram.read(engram.prepare(tokens.first(tokens.size()-n+i+1)));
                    insert_engram(row, "blk.1.", values, filter);
                    std::ranges::copy(row, output.begin());
                    if (i+1 < n) snapshots[i] = filter;
                }
                device.upload_prompt(residuals);
            }
            auto & memory = sequences.front().history[layer];
            if (memory.recurrence) recurrent_tile(layer, memory, residuals);
            else sparse_tile(layer, memory, residuals, inputs);
        }
        device.finish_prompt(residuals);
    } catch (...) {
        device.cancel_recurrent();
        throw;
    }
    return residuals;
}

Vector TextInference::State::draft_inputs(std::span<const float> previous, std::span<const float> hidden,
        std::span<const PromptItem> items) {
    const DecodeScope projection_time(DecodePhase::mtp_input);
    const auto & hgain = small("blk.40.nextn.hnorm.weight");
    const auto & egain = small("blk.40.nextn.enorm.weight");
    Vector merged(items.size() * 2 * Profile::wide);
    Vector row(Profile::wide);
    auto out = merged.begin();
    for (std::size_t t = 0; t < items.size(); ++t) {
        const auto & item = items[t];
        auto embedding = item.embedding.empty() ? embed(item.token) : Vector(item.embedding.begin(), item.embedding.end());
        rms_normalize(embedding, egain, token_epsilon);
        std::ranges::copy(t ? hidden.subspan((t-1)*Profile::wide, Profile::wide) : previous, row.begin());
        rms_normalize(row, hgain, token_epsilon);
        for (unsigned s = 0; s < Profile::streams; ++s) {
            out = std::ranges::copy(embedding, out).out;
            out = std::ranges::copy(std::span(row).subspan(s*Profile::width, Profile::width), out).out;
        }
    }
    const std::array projection{&archive.tensor("blk.40.nextn.eh_proj.weight")};
    return device.linear_batch_bf16(projection, merged);
}

Vector TextInference::State::draft_step(LayerState & draft, std::span<const float> previous, const PromptItem & item,
        bool admit) {
    const DecodeScope elapsed(DecodePhase::mtp_total);
    auto residual = draft_inputs(previous, {}, std::span(&item, 1));
    block(Profile::draft, draft, residual, item.position, admit);
    return residual;
}

Vector TextInference::State::scores(std::span<const float> residual, bool draft) {
    auto logits = matrix("output.weight", mix(residual, draft ? "blk.40.nextn.hc_head" : "output_hc", false).values);
    if (!std::ranges::all_of(logits, [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error(draft ? "nonfinite logits in MTP head" : "nonfinite logits in trunk head");
    }
    return logits;
}

std::uint32_t TextInference::State::head_token(const TrunkResult & hidden, const Sampling & sampling,
        std::mt19937_64 & random) {
    const DecodeScope elapsed(DecodePhase::cuda_head);
    try {
        const MixWeights head{archive.tensor("output_hc_norm.weight"), archive.tensor("output_hc_down.weight"),
            archive.tensor("output_hc_up.weight")};
        const auto & vocab = archive.tensor("output.weight");
        if (sampling.temperature == 0) {
            return device.greedy_head(head, vocab, hidden.residual, hidden.on_device);
        }
        std::vector<RankedToken> candidates(sampling.top_k);
        device.greedy_head(head, vocab, hidden.residual, hidden.on_device, candidates);
        Vector logits(candidates.size());
        std::ranges::transform(candidates, logits.begin(), &RankedToken::score);
        return candidates[sample(logits, sampling, random)].id;
    } catch (...) {
        device.cancel_recurrent();
        throw;
    }
}

std::uint32_t sample(std::span<const float> scores, const Sampling & settings, std::mt19937_64 & random) {
    if (scores.empty()) {
        throw std::runtime_error("empty model logits");
    }
    if (settings.temperature == 0) {
        return std::ranges::max_element(scores) - scores.begin();
    }
    std::vector<std::uint32_t> order(scores.size());
    std::iota(order.begin(), order.end(), 0);
    const auto k = std::min<std::size_t>(scores.size(), settings.top_k);
    std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](std::uint32_t a, std::uint32_t b) {
        return scores[a] != scores[b] ? scores[a] > scores[b] : a < b;
    });
    order.resize(k);
    std::vector<double> probabilities(k);
    double total = 0;
    for (std::size_t i = 0; i < k; ++i) {
        probabilities[i] = std::exp(double(scores[order[i]] - scores[order[0]]) / settings.temperature);
        total += probabilities[i];
    }
    double prefix = 0;
    std::size_t cutoff = 0;
    while (cutoff < k && prefix < settings.top_p * total) {
        prefix += probabilities[cutoff++];
    }
    std::discrete_distribution<std::size_t> distribution(probabilities.begin(), probabilities.begin() + cutoff);
    return order[distribution(random)];
}

Completion TextInference::complete(std::span<const std::uint32_t> prompt, std::size_t limit, Sampling sampling,
        CompletionTiming * timing, std::size_t synthetic_history) {
    std::vector<PromptItem> items;
    items.reserve(prompt.size());
    for (std::size_t i = 0; i < prompt.size(); ++i) {
        const auto position = i + synthetic_history;
        items.push_back({prompt[i], {position, position, position}});
    }
    return complete_with_history(items, limit, sampling, timing, synthetic_history);
}

Completion TextInference::complete(std::span<const PromptItem> prompt, std::size_t limit, Sampling sampling,
        CompletionTiming * timing) {
    return complete_with_history(prompt, limit, sampling, timing, 0);
}

Completion TextInference::complete_with_history(std::span<const PromptItem> prompt, std::size_t limit, Sampling sampling,
        CompletionTiming * timing, std::size_t synthetic_history) {
    using Clock = std::chrono::steady_clock;
    const auto started = timing ? Clock::now() : Clock::time_point{};
    auto & state = *state_;
    if (synthetic_history >= state.context || sampling.draft_depth > 2 || prompt.empty() ||
            prompt.size() >= state.context - synthetic_history || limit > state.context - synthetic_history - prompt.size() ||
            !std::isfinite(sampling.temperature) || sampling.temperature < 0 || !sampling.top_k ||
            !(sampling.top_p > 0 && sampling.top_p <= 1)) {
        throw std::invalid_argument("invalid prompt length, generation limit, or sampling settings");
    }
    Completion result;
    if (limit == 0) {
        return result;
    }
    auto & sequence = state.sequences.at(timing ? timing->agent : 0);
    std::unique_lock lease(sequence.lease, std::try_to_lock);
    if (!lease) throw std::logic_error("agent already generating");
    auto reservation = timing ? timing->reservation : nullptr;
    const auto requested = prompt.size() + synthetic_history + limit;
    if (!reservation) reservation = reserve(timing ? timing->agent : 0, requested);
    {
        std::lock_guard lock(state.cache_mutex);
        if (!reservation || reservation != sequence.reservation.lock() || reservation->tokens < requested)
            throw std::invalid_argument("context capacity busy");
        sequence.running = true;
    }
    auto & history = sequence.history;
    const bool parallel = state.sequences.size() > 1;
    struct Active {
        State & state;
        State::Sequence & seq;
        ~Active() {
            --state.active;
            std::lock_guard lock(state.cache_mutex);
            seq.running = false;
        }
    } active{state, sequence};
    ++state.active;
    std::unique_lock gpu(state.compute, std::defer_lock);
    if (parallel) gpu.lock();
    auto * phases = timing ? timing->phases : nullptr;
    if (phases) phases->compute_wait_ms = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
    const auto initial_stats = phases ? state.device.stats() : RoutingStats{};
    const auto record_stats = [&] {
        const auto stats = state.device.stats();
        phases->streamed_routes = stats.streamed_routes - initial_stats.streamed_routes;
        phases->streamed_bytes = stats.streamed_bytes - initial_stats.streamed_bytes;
        phases->hits = stats.cuda_hits - initial_stats.cuda_hits - phases->streamed_routes;
        phases->misses = stats.cpu_misses - initial_stats.cpu_misses;
        phases->evictions = stats.evictions - initial_stats.evictions;
        phases->resident_bytes = stats.resident_bytes;
    };
    const auto elapsed_ms = [](auto start) {
        return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
    };
    auto phase_start = phases ? Clock::now() : Clock::time_point{};
    const auto & vocabulary = state.archive.tensor("output.weight");
    const bool collect_scores = timing && timing->token_scores;
    const bool device_head = !collect_scores && (sampling.temperature == 0 || (sampling.top_k <= 512 &&
            sampling.top_k <= vocabulary.rows() && vocabulary.encoding == Encoding::q6_k));
    auto * draft = state.draft_history && sampling.draft_depth && device_head && vocabulary.encoding == Encoding::q6_k
            ? &*state.draft_history : nullptr;
    const auto plan = state.checkpoint_plan;
    bool cacheable = plan.budget >= plan.charge && timing && timing->cache_prompt && !synthetic_history && !state.mtp &&
            !timing->scalar_prefill && !timing->first_logits;
    for (std::size_t j = 0; cacheable && j < prompt.size(); ++j) {
        cacheable = prompt[j].embedding.empty() && prompt[j].position == RotaryPosition{j,j,j};
    }
    State::EngramFilter engram_filter;
    State::TrunkResult trunk_hidden;
    const auto reused = state.restore_cache(sequence, cacheable ? prompt : prompt.first(0),
            engram_filter, trunk_hidden.residual, timing);
    if (phases) phases->restore_ms = elapsed_ms(phase_start);
    const auto before_pages = Clock::now();
    state.ensure_history(sequence, prompt.size() + synthetic_history);
    if (phases) phases->kv_pin_ms = elapsed_ms(before_pages);
    if (timing) {
        timing->cached_tokens = reused;
        timing->cache_write_tokens = 0;
        timing->prefill_batch = timing->decode_batch = 0;
        timing->shared_decode_steps = 0;
        if (timing->cache_ready) timing->cache_ready(timing->generated_token_context);
    }
    const auto boundary = cacheable && plan.budget >= 2 * plan.charge && timing->cache_boundary < prompt.size()
            ? timing->cache_boundary : 0;
    if (draft) draft->attention->reset();
    if (!reused) {
        for (auto & layer : history) {
            if (layer.attention) layer.attention->reset();
            else RtxDevice::reset_recurrence(layer.recurrence);
        }
    }
    if (synthetic_history) {
        // Seed distinct NVFP4 KV and FP8 index rows for bandwidth and pool-selection measurements.
        // The recurrent and Engram histories still start at the first prompt token.
        constexpr auto kv_width = Profile::dense_width * Profile::dense_keys;
        constexpr std::size_t patterns = 4093;
        std::vector<std::array<float, 2 * kv_width + Profile::index_width>> rows(patterns);
        std::minstd_rand random(42);
        for (auto & row : rows) {
            for (auto & value : row) {
                value = float(int(random() % 511) - 255) / 256.0f;
            }
        }
        for (std::size_t idx = 0; idx < history.size() + (draft != nullptr); ++idx) {
            auto & layer = idx < history.size() ? history[idx] : *draft;
            if (!layer.attention) {
                continue;
            }
            for (std::size_t i = 0; i < synthetic_history; ++i) {
                const std::span row(rows[i % patterns]);
                layer.attention->append(row.first(kv_width), row.subspan(kv_width, kv_width),
                        row.last(Profile::index_width), {}, state.rotary_dimensions, state.rotary_base,
                        token_epsilon, {i, i, i});
            }
        }
    }
    std::vector<std::uint32_t> tokens;
    tokens.reserve(prompt.size() + limit);
    const bool capture = timing && timing->first_logits;
    bool keep_for_head = !draft && device_head && !capture;
    if (draft) trunk_hidden.residual.resize(Profile::wide, 0.f);
    std::size_t next_position = 0;
    for (const auto & item : prompt) {
        if (!item.embedding.empty() && item.embedding.size() != Profile::width) {
            throw std::invalid_argument("incorrect width for a projected prompt token");
        }
        next_position = std::max(next_position, *std::ranges::max_element(item.position) + 1);
    }
    const auto report_prefill = [&](std::size_t completed) {
        if (timing && timing->prefill_progress && completed % 4096 == 0) {
            timing->prefill_progress(completed, prompt.size(), std::chrono::duration<double>(Clock::now() - started).count());
        }
    };
    const auto capacity = state.device.tile_limit();
    const std::size_t batch_size = state.device.grouped_prompt(capacity) ? capacity : 64;
    std::size_t i = reused;
    if (reused)
        std::ranges::transform(prompt.first(i), std::back_inserter(tokens), &PromptItem::token);
    auto prefill_to = [&](std::size_t end) {
        const auto start = i;
        if (!(timing && timing->scalar_prefill)) {
            while (end - i >= 32) {
                const auto tile_start = i;
                const auto tile = prompt.subspan(i, std::min(batch_size, end - i));
                std::ranges::transform(tile, std::back_inserter(tokens), &PromptItem::token);
                if (parallel) {
                    State::Step step{sequence, engram_filter, tokens, tile, trunk_hidden, timing};
                    step.remaining = end - i;
                    gpu.unlock();
                    state.submit(step);
                    i += step.input.size();
                    tokens.resize(i);
                } else {
                    trunk_hidden = state.prefill_tile(tokens, history, engram_filter, tile, trunk_hidden.residual, draft);
                    i += tile.size();
                }
                if (phases) phases->tiles.push_back(i - tile_start);
                report_prefill(i);
                // A keep-alive write can block. Leave the device free for peers.
                const bool stop = timing && timing->stop_requested && timing->stop_requested(timing->generated_token_context);
                if (parallel) gpu.lock();
                if (stop) {
                    state.device.release_prompt_buffers();
                    return false;
                }
            }
            if (i > start) state.device.release_prompt_buffers();
        }
        if (phases) phases->scalar_tokens += end - i;
        for (; i < end; ++i) {
            const auto & item = prompt[i];
            tokens.push_back(item.token);
            if (draft) state.draft_step(*draft, trunk_hidden.residual, item, true);
            if (parallel && !(timing && timing->scalar_prefill) && !synthetic_history) {
                State::Step step{sequence, engram_filter, tokens, prompt.subspan(i, 1), trunk_hidden, timing};
                gpu.unlock();
                state.submit(step);
                gpu.lock();
            } else {
                trunk_hidden = state.trunk_step(tokens, history, engram_filter, item, true,
                        !cacheable && keep_for_head && i + 1 == prompt.size());
            }
            report_prefill(i + 1);
        }
        return true;
    };
    auto collect_kv = [&](KvCacheStats & stats) {
        for (auto & layer : history) if (layer.attention) layer.attention->collect_kv_stats(stats);
        if (draft) draft->attention->collect_kv_stats(stats);
    };
    while (i < prompt.size()) {
        auto end = boundary > i ? boundary : prompt.size();
        if (cacheable) {
            // Spend the limited periodic snapshots near the editable suffix.
            // Skip earlier grid cuts entirely so they don't fragment a batch.
            const auto window = 3 * std::min(plan.interval, end);
            const auto cursor = window && end > window ? std::max(i, end - window - 1) : i;
            end = plan.next(cursor, end, state.device.fast_prefill() && timing->live_cache_hit &&
                    prompt.size() - reused <= batch_size);
        }
        // Keep the part before the latest user turn and tool outputs stable
        // across edits and retries. Avoid fragmenting very short prompts.
        std::size_t turn = 0;
        if (cacheable && plan.budget >= 3 * plan.charge) {
            for (auto split : {timing->conversation_boundary, timing->tool_boundary})
                if (split >= i + 128 && split <= end && prompt.size() - split >= 32)
                    turn = end = split;
        }
        // A fork can land between snapshots. Replay to the exact split once
        // and keep its recurrent state for subsequent branches.
        if (cacheable && plan.interval && plan.budget >= 3 * plan.charge) {
            const auto split = timing->matching_tokens;
            if (split >= i + std::min<std::size_t>(256, (plan.interval / 2) + 1) && split < end)
                end = split;
        }
        if (phases) phase_start = Clock::now();
        if (!prefill_to(end)) return result;
        if (phases) phases->model_ms += elapsed_ms(phase_start);
        if (!cacheable) break;
        using Snapshot = State::PromptCache;
        const auto kind = i == prompt.size() ? Snapshot::full : (i == boundary || i == turn) ? Snapshot::chat :
                (plan.interval && i % plan.interval == 0) ? Snapshot::coarse : Snapshot::fine;
        if (phases) phase_start = Clock::now();
        state.save_cache(sequence, tokens, engram_filter, trunk_hidden.residual, kind, timing->effort);
        if (phases) {
            phases->save_ms += elapsed_ms(phase_start);
            ++phases->saves;
        }
    }
    if (timing && timing->profile) collect_kv(timing->profile->prefill_kv);
    if (cacheable && reused != prompt.size()) {
        timing->cache_write_tokens = prompt.size() - reused;
    }
    if (draft) {
        for (auto & layer : history) if (layer.recurrence) RtxDevice::prepare_verification(layer.recurrence);
    }
    if (timing) {
        timing->prefill_seconds = std::chrono::duration<double>(Clock::now() - started).count();
    }
    std::mt19937_64 random(sampling.seed);
    auto emit = [&](std::uint32_t token) {
        if (token == state.eos) return false;
        result.tokens.push_back(token);
        if (timing && timing->generated_token)
            timing->generated_token(token, timing->generated_token_context);
        return result.tokens.size() < limit &&
                !(timing && timing->stop_requested && timing->stop_requested(timing->generated_token_context));
    };
    const auto choose = [&] {
        if (device_head) return state.head_token(trunk_hidden, sampling, random);
        auto scores = state.scores(trunk_hidden.residual, false);
        auto token = sample(scores, sampling, random);
        if (collect_scores && token != state.eos)
            timing->token_scores(token,scores,timing->generated_token_context);
        return token;
    };
    if (capture) {
        *timing->first_logits = state.scores(trunk_hidden.residual, false);
    }
    const auto first = capture ? sample(*timing->first_logits, sampling, random) : choose();
    if (timing) {
        timing->first_token_seconds = std::chrono::duration<double>(Clock::now() - started).count();
    }
    const DecodeProfileSession profile(timing ? timing->profile : nullptr);
    if (phases) record_stats();
    if (parallel) gpu.unlock();
    if (!emit(first)) {
        if (cacheable) state.mark_resident(sequence, tokens.size());
        return result;
    }
    const unsigned k = sampling.temperature == 0 ? 1 : sampling.top_k;
    // Only q is restricted. Ranking p still visits all vocabulary rows.
    std::vector<unsigned> shortlist;
    if (draft) {
        const auto common = std::min<std::size_t>(8192, vocabulary.rows());
        shortlist.resize(common);
        std::iota(shortlist.begin(), shortlist.end(), 0u);
        for (const auto id : std::span(tokens).last(std::min<std::size_t>(tokens.size(), 8192)))
            if (id >= common && id < vocabulary.rows()) shortlist.push_back(id);
        shortlist.push_back(state.eos);
        std::ranges::sort(shortlist);
        shortlist.erase(std::unique(shortlist.begin(), shortlist.end()), shortlist.end());
    }
    auto rank = [&](std::span<const float> rows, unsigned n, bool drafting) {
        const auto start = Clock::now();
        const DecodeScope elapsed(DecodePhase::cuda_head);
        const std::string prefix = drafting ? "blk.40.nextn.hc_head" : "output_hc";
        const MixWeights head{state.archive.tensor(prefix+"_norm.weight"), state.archive.tensor(prefix+"_down.weight"),
            state.archive.tensor(prefix+"_up.weight")};
        std::vector<RankedToken> candidates(n*k);
        state.device.rank_heads(head, vocabulary, rows, n, candidates,
                drafting ? std::span<const unsigned>(shortlist) : std::span<const unsigned>{});
        result.head_ms += elapsed_ms(start);
        return candidates;
    };
    using Snapshots = std::array<State::EngramFilter, 2>;
    auto snapshots = draft ? std::make_unique<Snapshots>() : nullptr;
    const auto spacing = cacheable ? plan.decode_spacing() : 0;
    auto next_snapshot = spacing;
    while (result.tokens.size() < limit) {
        // The most recent sampled token is still pending. The previous step
        // has finished and will be extended, so this cannot duplicate the
        // final generated endpoint. Parallel steps retain a private device row.
        if (spacing && tokens.size() - prompt.size() == next_snapshot) {
            if (parallel) gpu.lock();
            if (trunk_hidden.on_device) state.device.copy_head_residual(trunk_hidden.residual, trunk_hidden.endpoint);
            state.save_cache(sequence, tokens, engram_filter, trunk_hidden.residual, State::PromptCache::fine,
                    timing->effort);
            if (parallel) gpu.unlock();
            next_snapshot += spacing;
        }
        if (tokens.size() + synthetic_history + 3 > sequence.pages.size() * HistoryPage::tokens) {
            if (parallel) gpu.lock();
            state.ensure_history(sequence, std::min(requested, tokens.size() + synthetic_history + 3));
            if (parallel) gpu.unlock();
        }
        ++result.rounds;
        const auto remaining = limit - result.tokens.size();
        const auto make_item = [&](std::uint32_t token, unsigned offset) {
            const auto pos = next_position + offset;
            return PromptItem{token, {pos, pos, pos}};
        };
        const auto pending = make_item(result.tokens.back(), 0);
        // A short CPU attention prefix must complete before switching to device-only history.
        if (!draft || remaining == 1 || !draft->attention->uses_backend_next()) {
            tokens.push_back(pending.token);
            ++next_position;
            if (draft && remaining > 1) state.draft_step(*draft, trunk_hidden.residual, pending, true);
            const auto start = Clock::now();
            if (parallel && device_head && !synthetic_history) {
                State::Step step{sequence, engram_filter, tokens, {&pending, 1}, trunk_hidden, timing, &sampling, &random};
                state.submit(step);
                result.verify_ms += elapsed_ms(start);
                if (!emit(step.next)) break;
                continue;
            }
            if (parallel) gpu.lock();
            trunk_hidden = state.trunk_step(tokens, history, engram_filter, pending, true, keep_for_head,
                    !parallel && !state.mtp && result.rounds > 1 && tokens.size() > 32);
            result.verify_ms += elapsed_ms(start);
            const auto head_start = Clock::now();
            const auto token = choose();
            if (parallel) gpu.unlock();
            result.head_ms += elapsed_ms(head_start);
            if (!emit(token)) break;
            continue;
        }
        // Only pending is committed at entry. Each accepted input earns one more target row.
        std::array<PromptItem, 3> items{pending};
        std::array<speculative::Distribution, 2> q;
        unsigned depth = 0;
        auto start = Clock::now();
        Vector hidden;
        while (depth < sampling.draft_depth && depth + 1 < remaining) {
            hidden = state.draft_step(*draft, depth ? hidden : trunk_hidden.residual, items[depth], depth == 0);
            auto logits = rank(hidden, 1, true);
            q[depth] = speculative::normalize(std::span(logits), sampling);
            const auto proposal = speculative::draw(q[depth], random);
            ++depth;
            items[depth] = make_item(proposal, depth);
            if (proposal == state.eos) break;
            if (sampling.adaptive && depth == 1 &&
                    speculative::adaptive_depth(result, q[0].front().mass) < 2) break;
        }
        // The second draft consumed a tentative hidden state. Teacher force the accepted prefix below.
        if (depth == 2) draft->attention->truncate(draft->attention->position()-1);
        result.proposed += depth;
        result.draft_ms += elapsed_ms(start);
        start = Clock::now();
        const unsigned n = depth+1;
        for (unsigned i = 0; i < n; ++i) tokens.push_back(items[i].token);
        const auto rows = state.verify_tile(tokens, std::span(items).first(n), engram_filter, *snapshots);
        const auto logits = rank(rows, n, false);
        result.verify_ms += elapsed_ms(start);
        start = Clock::now();
        unsigned keep = 0;
        bool more = true;
        for (unsigned i = 0; i < n; ++i) {
            const auto p = speculative::normalize(std::span(logits).subspan(i*k, k), sampling);
            if (!shortlist.empty()) {
                for (const auto & candidate : std::span(logits).subspan(i*k, k)) {
                    auto at = std::ranges::lower_bound(shortlist, candidate.id);
                    if (at == shortlist.end() || *at != candidate.id) shortlist.insert(at, candidate.id);
                }
            }
            ++keep;
            if (i == depth) {
                more = emit(speculative::draw(p, random));
                break;
            }
            const auto decision = speculative::verify(p, q[i], items[i+1].token, random);
            ++(i ? result.second_trials : result.first_trials);
            (i ? result.second_hits : result.first_hits) += decision.accepted;
            result.matched += decision.accepted;
            more = emit(decision.id);
            if (!more || !decision.accepted) break;
        }
        state.device.finish_prefill_batch(keep);
        tokens.resize(tokens.size() - (n-keep));
        next_position += keep;
        if (keep < n) engram_filter = (*snapshots)[keep-1];
        for (auto & layer : history) {
            if (layer.recurrence) RtxDevice::commit_verification(layer.recurrence, n, keep);
            else if (keep < n) layer.attention->truncate(layer.attention->position() - (n-keep));
        }
        if (sampling.adaptive && speculative::adaptive_depth(result) == 0) {
            draft = nullptr;
            keep_for_head = device_head && !capture;
        }
        if (draft && more && keep > 1) {
            const auto accepted = std::span(items).subspan(1, keep-1);
            auto inputs = state.draft_inputs(std::span(rows).first(Profile::wide), std::span(rows).subspan(Profile::wide), accepted);
            state.sparse_tile(Profile::draft, *draft, inputs, accepted, true);
        }
        trunk_hidden.residual.assign(rows.begin()+(keep-1)*Profile::wide, rows.begin()+keep*Profile::wide);
        result.commit_ms += elapsed_ms(start);
        if (!more) break;
    }
    // Only consumed tokens have KV and recurrent state. The final sampled
    // token may be pending, or EOS may have ended the response.
    if (cacheable && tokens.size() > prompt.size() && tokens.size() < state.context) {
        if (parallel) gpu.lock();
        if (trunk_hidden.on_device) state.device.copy_head_residual(trunk_hidden.residual, trunk_hidden.endpoint);
        state.save_cache(sequence, tokens, engram_filter, trunk_hidden.residual, State::PromptCache::generated,
                timing->effort);
    }
    if (phases) {
        if (parallel && !gpu.owns_lock()) gpu.lock();
        const auto prefill_hits = phases->hits, prefill_misses = phases->misses;
        record_stats();
        phases->decode_hits = phases->hits - prefill_hits;
        phases->decode_misses = phases->misses - prefill_misses;
    }
    if (timing && timing->profile) {
        if (parallel && !gpu.owns_lock()) gpu.lock();
        collect_kv(timing->profile->decode_kv);
    }
    return result;
}

}
