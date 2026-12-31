#include "text_model_state.hpp"
#include "decode_profile.hpp"

#include <cstdio>
#include <cstdlib>

#include <algorithm>
#include <chrono>

namespace qwen35b {

// A caller lends its step to the head of the queue until completion. No
// callback or socket I/O runs here. Only one batch owns the CUDA workspace.
void TextInference::State::submit(Step & step) {
    using namespace std::chrono_literals;
    using Clock = std::chrono::steady_clock;
    if (!step.sampling && step.timing && step.timing->phases &&
            step.tokens.size() - step.input.size() == step.timing->cached_tokens)
        step.first_submission = Clock::now();
    std::unique_lock lock(queue_mutex);
    queue.push_back(&step);
    ready.notify_all();
    ready.wait(lock, [&] { return step.done || (!running && queue.front() == &step); });
    if (!step.done) {
        running = true;
        const bool prompt = step.input.size() > 1;
        // Allow peers to finish sending their previous token. A slow reader
        // never forms a barrier and an isolated decode has no join delay.
        const bool initial = prompt && step.tokens.size() == step.input.size();
        const auto goal = join_target(initial, active.load(),
                step.timing ? step.timing->concurrent_requests : 0, sequences.size());
        if (goal > queue.size()) {
            const auto delay = initial && step.remaining > RtxDevice::prompt_capacity ? 25ms : 2ms;
            ready.wait_for(lock, prompt ? delay : 250us, [&] { return queue.size() >= goal; });
        }
        std::array<Step *, max_agents> group{};
        unsigned n = 0;
        // Service the oldest phase first, including any other ready peers.
        for (auto it = queue.begin(); it != queue.end();) {
            if (((*it)->input.size() > 1) == prompt) {
                group[n++] = *it;
                it = queue.erase(it);
            } else ++it;
        }
        auto steps = std::span(group).first(n);
        if (prompt) {
            // Preserve the old scheduling for CPU-only experts. Only grouped
            // prompt work benefits from amortizing transfers across more rows.
            const auto capacity = std::min<std::size_t>(device.tile_limit(), queue.empty() ? RtxDevice::prompt_capacity :
                    device.grouped_prompt(mixed_prefill) ?
                    prefill_capacity(mixed_prefill, steps.front()->remaining, n == 1) : 512);
            // A late joiner may be a tile behind. Give everyone a fair
            // minimum, then catch up nearby prompts in 32-row blocks so
            // they can enter decode together. Keep short requests moving
            // at an equal share when prompt lengths are very different.
            const auto [lo, hi] = std::ranges::minmax(steps, {}, &Step::remaining);
            const bool nearby = hi->remaining - lo->remaining <= capacity;
            std::array<std::size_t, max_agents> sizes{};
            std::size_t available = capacity;
            for (unsigned i = 0; i < n; ++i) {
                const auto share = capacity / n / (nearby ? 64 : 32) * 32;
                sizes[i] = std::min<std::size_t>(share, steps[i]->input.size());
                available -= sizes[i];
            }
            while (available >= 32) {
                unsigned best = n;
                for (unsigned i = 0; i < n; ++i) {
                    if (sizes[i] == steps[i]->input.size()) continue;
                    if (best == n || steps[i]->remaining - sizes[i] > steps[best]->remaining - sizes[best])
                        best = i;
                }
                if (best == n) break;
                const auto add = std::min<std::size_t>(32, steps[best]->input.size() - sizes[best]);
                sizes[best] += add;
                available -= add;
            }
            for (unsigned i = 0; i < n; ++i) {
                auto * s = steps[i];
                const auto count = sizes[i];
                s->tokens = s->tokens.first(s->tokens.size() - s->input.size() + count);
                s->input = s->input.first(count);
            }
        }
        lock.unlock();
        std::exception_ptr error;
        try {
            std::lock_guard gpu(compute);
            for (auto * s : steps) {
                if (s->first_submission == Clock::time_point{}) continue;
                s->timing->phases->first_batch_wait_ms =
                        std::chrono::duration<double, std::milli>(Clock::now() - s->first_submission).count();
            }
            batch(steps);
        } catch (...) {
            error = std::current_exception();
        }
        lock.lock();
        for (auto * s : steps) {
            s->error = error;
            s->done = true;
        }
        running = false;
        ready.notify_all();
    }
    if (step.error) std::rethrow_exception(step.error);
}

void TextInference::State::batch(std::span<Step *> steps) {
    const bool prompt = steps.front()->input.size() > 1;
    const auto previous_rows = std::exchange(previous_decode_rows, 0u);
    // The first 31 scalar positions still have a CPU attention prefix.
    // Finish that prefix before taking the device-only path, even if the
    // next request switches from batched back to scalar decode.
    const auto single = [&](Step & s) {
        auto & history = s.sequence.history;
        if (prompt) {
            s.hidden = prefill_tile(s.tokens, history, s.filter, s.input, {}, nullptr);
        } else {
            const bool decode = steps.size() == 1 && s.sampling && s.tokens.size() >= 32;
            s.hidden = trunk_step(s.tokens, history, s.filter, s.input.front(), true, s.sampling != nullptr,
                    decode && previous_rows == 1);
            if (s.sampling) s.next = head_token(s.hidden, *s.sampling, *s.random);
            if (s.sampling && s.timing && s.timing->cache_prompt && s.hidden.on_device) {
                // Preserve the row across interleaved agents without a
                // blocking D2H round trip on every streamed token.
                s.hidden.endpoint = s.timing->agent;
                device.stage_head_residual(s.hidden.endpoint);
            }
            if (decode) previous_decode_rows = 1;
        }
    };
    if (!prompt) {
        const auto tiled = std::ranges::partition(steps, [](const Step * s) { return s->tokens.size() <= 31; });
        for (auto it = steps.begin(); it != tiled.begin(); ++it) single(**it);
        steps = steps.last(tiled.size());
    }
    if (steps.empty()) return;
    for (auto * s : steps) {
        if (!s->timing) continue;
        auto & width = s->sampling ? s->timing->decode_batch : s->timing->prefill_batch;
        width = std::max(width, unsigned(steps.size()));
        if (!prompt && s->sampling && steps.size() > 1) ++s->timing->shared_decode_steps;
    }
    if (steps.size() == 1) return single(*steps.front());

    std::vector<PromptItem> items;
    for (auto * s : steps) items.insert(items.end(), s->input.begin(), s->input.end());
    std::vector<std::uint32_t> ids;
    Vector residuals;
    residuals.reserve(items.size() * Profile::wide);
    for (const auto & item : items) {
        ids.push_back(item.token);
        const auto owned = item.embedding.empty() ? embed(item.token) : Vector{};
        const auto embedding = item.embedding.empty() ? std::span<const float>(owned) : item.embedding;
        for (unsigned stream = 0; stream < Profile::streams; ++stream)
            residuals.insert(residuals.end(), embedding.begin(), embedding.end());
    }
    const bool retain = !prompt || device.grouped_prompt(items.size());
    const bool decoding = !prompt &&
            std::ranges::all_of(steps, [](const Step * s) { return s->sampling != nullptr; });
    static const bool diagnostics = std::getenv("QWEN35B_AGENT_PROFILE") != nullptr;
    std::optional<DecodeProfile> profile;
    std::optional<DecodeProfileSession> session;
    const auto before = device.stats();
    if (diagnostics && decoding) {
        profile.emplace().peak_resident = before.resident_bytes;
        session.emplace(&*profile);
    }
    device.begin_prefill_batch(ids, decoding && previous_rows == steps.size());
    try {
        if (retain) device.upload_prompt(residuals);
        for (unsigned layer = 0; layer < Profile::trunk; ++layer) {
            if (layer == engram_layers.front()) {
                if (retain) device.finish_prompt(residuals);
                const auto prefix = "blk." + std::to_string(layer) + ".";
                auto remaining = std::span(residuals);
                for (auto * s : steps) {
                    const auto size = s->input.size();
                    auto rows = remaining.first(size * Profile::wide);
                    if (prompt) {
                        auto values = project_engram_batch(s->tokens, s->tokens.size() - size);
                        insert_projected_engram(rows, prefix, values, std::span(values).subspan(Profile::wide), s->filter);
                    } else {
                        Vector row(rows.begin(), rows.end());
                        insert_engram(row, prefix, engram.read(engram.prepare(s->tokens)), s->filter);
                        std::ranges::copy(row, rows.begin());
                    }
                    remaining = remaining.subspan(rows.size());
                }
                if (retain) device.upload_prompt(residuals);
            }
            std::array<SequenceRows<LayerState *>, max_agents> segments;
            auto parts = std::span(segments).first(steps.size());
            std::ranges::transform(steps, parts.begin(), [layer](Step * s) {
                return SequenceRows<LayerState *>{&s->sequence.history[layer], unsigned(s->input.size())};
            });
            auto & first = *parts.front().history;
            if (first.recurrence) recurrent_tile(layer, first, residuals, parts);
            else sparse_tile(layer, first, residuals, items, false, parts);
        }
        if (retain) device.finish_prompt(residuals);
        device.finish_prefill_batch();
        if (!prompt) {
            rank_batch(steps, residuals);
            if (decoding) previous_decode_rows = steps.size();
            if (profile) {
                const auto after = device.stats();
                const auto hits = after.cuda_hits - before.cuda_hits;
                const auto misses = after.cpu_misses - before.cpu_misses;
                const auto cpu = profile->seconds[static_cast<std::size_t>(DecodePhase::cpu_miss)];
                std::fprintf(stderr, "agent_decode rows=%zu hits=%zu cpu_misses=%zu hit_rate=%.5f "
                        "admitted_bytes=%zu evictions=%zu cpu_ms=%.3f peak_resident_bytes=%zu\n",
                        steps.size(), hits, misses, double(hits) / std::max<std::size_t>(1, hits + misses),
                        profile->cached_bytes, after.evictions - before.evictions, cpu * 1000, profile->peak_resident);
            }
            return;
        }
        auto remaining = std::span(residuals);
        for (auto * s : steps) {
            const auto rows = remaining.first(s->input.size() * Profile::wide);
            s->hidden = {{rows.end() - Profile::wide, rows.end()}, false};
            remaining = remaining.subspan(rows.size());
        }
    } catch (...) {
        device.cancel_recurrent();
        throw;
    }
}

void TextInference::State::rank_batch(std::span<Step *> steps, std::span<const float> residuals) {
    const auto k = [](const Step & s) {
        return !s.sampling ? 0u : s.sampling->temperature == 0 ? 1u : s.sampling->top_k;
    };
    unsigned width = 0;
    for (auto * s : steps) width = std::max(width, k(*s));
    std::vector<RankedToken> candidates(steps.size() * width);
    if (width) {
        const MixWeights head{archive.tensor("output_hc_norm.weight"), archive.tensor("output_hc_down.weight"),
                archive.tensor("output_hc_up.weight")};
        device.rank_heads(head, archive.tensor("output.weight"), residuals, steps.size(), candidates);
    }
    for (unsigned i = 0; i < steps.size(); ++i) {
        auto & s = *steps[i];
        if (!s.sampling || (s.timing && s.timing->cache_prompt)) {
            const auto row = residuals.subspan(i * Profile::wide, Profile::wide);
            s.hidden = {{row.begin(), row.end()}, false};
        }
        if (!s.sampling) continue;
        auto ranked = std::span(candidates).subspan(i * width, k(s));
        Vector logits(ranked.size());
        std::ranges::transform(ranked, logits.begin(), &RankedToken::score);
        s.next = ranked[sample(logits, *s.sampling, *s.random)].id;
    }
}

}
