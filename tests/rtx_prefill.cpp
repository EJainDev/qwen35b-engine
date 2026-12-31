#include "qwen35b/expert_executor.hpp"
#include "qwen35b/recurrent_state.hpp"
#include "qwen35b/text_inference.hpp"
#include "qwen35b/byte_pair_text.hpp"
#include "../src/rtx_arena.hpp"
#include "../src/arena_ranges.hpp"
#include "../src/rtx_attention_tiles.cuh"
#include <cstdlib>
#include "../src/cpu_experts.hpp"
#include <random>
#include <set>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <numeric>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace {
using namespace qwen35b;
constexpr unsigned width = 2048, wide = 4 * width;

void check_arena(RtxDevice & device) {
    constexpr std::size_t mib = 1024 * 1024;
    const auto free = device.available_memory();
    ArenaBuffer scratch, first, second, added;
    scratch.reserve(64 * mib);
    if (!first.try_expert(mib) || !second.try_expert(2 * mib)) {
        throw std::runtime_error("cannot allocate arena probe experts");
    }
    auto * original = first.as<unsigned>();
    auto * other = second.as<unsigned>();
    if (original <= other || other <= scratch.as<unsigned>() ||
            cudaMemset(original, 0x3c, mib) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        throw std::runtime_error("invalid arena allocation order");
    }
    scratch.reset();
    unsigned value = 0;
    if (!added.try_expert(32 * mib) || added.as<unsigned>() >= other || first.as<unsigned>() != original ||
            second.as<unsigned>() != other || device.available_memory() != free - 35 * mib ||
            cudaMemcpy(&value, original, sizeof(value), cudaMemcpyDeviceToHost) != cudaSuccess || value != 0x3c3c3c3cu) {
        throw std::runtime_error("growing expert cache moved or corrupted a live allocation");
    }
    second.reset();
    ArenaBuffer reused;
    if (!reused.try_expert(2 * mib) || reused.as<unsigned>() != other) {
        throw std::runtime_error("arena did not reuse evicted expert space");
    }
    std::cout << "Arena preserved expert addresses and contents across growth and eviction\n";
}

double error(std::span<const float> actual, std::span<const float> reference) {
    if (actual.size() != reference.size() || actual.empty()) {
        throw std::runtime_error("incorrect prefill result shape");
    }
    double diff = 0, norm = 0;
    for (unsigned i = 0; i < actual.size(); ++i) {
        diff += std::pow(double(actual[i]) - reference[i], 2);
        norm += double(reference[i]) * reference[i];
    }
    return std::sqrt(diff / norm);
}

void check_grouped(const ModelArchive & model, RtxDevice & device) {
    std::vector<RtxDevice::PromptGroup> groups;
    std::vector<ExpertRoute> routes;
    std::vector<unsigned> order;
    std::vector<float> inputs(5 * width);
    const auto & embeddings = model.tensor("token_embd.weight");
    for (unsigned i = 0; i < 5; ++i) {
        decode_row(embeddings.encoding, embeddings.row(100 + i), std::span(inputs).subspan(i * width, width));
    }
    std::array<bool, 31> checked{};
    double maximum = 0;
    for (unsigned layer = 0; layer < 40; ++layer) {
        const auto weights = ExpertWeights::from_model(model, {layer, 0});
        bool fresh = false;
        for (const auto & projection : weights.projections) {
            fresh |= !std::exchange(checked.at(unsigned(projection.encoding)), true);
        }
        if (!fresh) {
            continue;
        }
        groups.clear();
        order.clear();
        routes.clear();
        for (const auto expert : {0u, 1u, ExpertKey::shared}) {
            ExpertKey key{layer, expert};
            groups.push_back({key, ExpertWeights::from_model(model, key), {}, 0});
        }
        groups[0].resident = device.upload(groups[0].mapped);
        groups[1].keep = false;
        for (unsigned i = 0; i < 5; ++i) {
            routes.push_back({groups[i % 2].key, 0.35f});
            routes.push_back({groups[2].key, 0.65f});
        }
        for (auto & group : groups) {
            for (unsigned index = 0; index < routes.size(); ++index) {
                if (group.key == routes[index].key) {
                    order.push_back(index);
                    ++group.count;
                }
            }
        }
        auto actual = device.prompt_gemm(groups, order, routes, 2, inputs);
        groups[1].keep = true;
        if (actual != device.prompt_gemm(groups, order, routes, 2, inputs)) {
            throw std::runtime_error("cache hit changed grouped projection");
        }
        for (unsigned i = 0; i < 5; ++i) {
            const auto row = std::span(inputs).subspan(i * width, width);
            auto a = reference_expert(groups[i % 2].mapped, row);
            const auto b = reference_expert(groups[2].mapped, row);
            for (unsigned j = 0; j < width; ++j) {
                a[j] = std::fma(b[j], 0.65f, a[j] * 0.35f);
            }
            const auto rms = error(std::span(actual).subspan(i * width, width), a);
            if (!(rms < 0.002)) {
                throw std::runtime_error("grouped projections differ from FP32 reference");
            }
            maximum = std::max(maximum, rms);
        }
        order[0] = order[1];
        try {
            device.prompt_gemm(groups, order, routes, 2, inputs);
            throw std::runtime_error("accepted duplicate prompt route");
        } catch (const std::invalid_argument &) {}
    }
    std::cout << "Grouped expert max relative RMS " << maximum << '\n';
}

void check_sparse(const ModelArchive & model, RtxDevice & device) {
    const auto available = device.available_memory();
    {
        constexpr unsigned context = 131072;
        auto history = device.sparse_attention(context);
        // Pages are acquired on demand. Only descriptors and the raw FP8 ring are eager.
        constexpr auto index_bytes = context / HistoryPage::tokens * sizeof(PageView) + 1024;
        if (available - device.available_memory() != index_bytes) {
            throw std::runtime_error("unexpected sparse index and KV cache arena allocation");
        }
    }
    if (device.available_memory() != available) {
        throw std::runtime_error("sparse index or KV cache was not released");
    }
    constexpr unsigned count = 41;
    const auto tensor = [&](const char * key) { return &model.tensor(std::string("blk.3.") + key); };
    const std::array routers{tensor("ffn_gate_inp.weight"), tensor("ffn_gate_inp_shexp.weight")};
    const auto make_history = [&] {
        return SparseAttention(128, 256, 2, 128, 4, 2048, device.sparse_attention(128));
    };
    const auto base = float(model.number("qwen4exp.rope.freq_base"));
    const auto dims = unsigned(model.integer("qwen4exp.rope.dimension_count"));
    std::array<RotaryPosition, count> positions;
    std::vector<float> source(count * wide);
    const auto & embeddings = model.tensor("token_embd.weight");
    for (unsigned i = 0; i < count; ++i) {
        positions[i] = {i, i / 3, i % 7};
        for (unsigned s = 0; s < 4; ++s) {
            decode_row(embeddings.encoding, embeddings.row(300 + i + s),
                    std::span(source).subspan(i * wide + s * width, width));
        }
    }
    auto reference = source;
    auto scalar = make_history();
    auto batched = make_history();
    SparseBatch batch{batched,
        {*tensor("hc_attn_norm.weight"), *tensor("hc_attn_down_inject.weight"), *tensor("hc_attn_up.weight")},
        {*tensor("hc_ffn_norm.weight"), *tensor("hc_ffn_down_inject.weight"), *tensor("hc_ffn_up.weight")},
        {tensor("attn_q.weight"), tensor("attn_k.weight"), tensor("attn_v.weight"),
            tensor("indexer.q_proj.weight"), tensor("indexer.k_proj.weight")},
        {tensor("attn_q_norm.weight"), tensor("attn_k_norm.weight"),
            tensor("indexer.q_norm.weight"), tensor("indexer.k_norm.weight")},
        *tensor("attn_output.weight"), routers, positions, dims, base};
    std::vector<float> expected;
    std::vector<std::array<float, 2>> rotation(dims / 2);
    for (unsigned i = 0; i < count; ++i) {
        auto row = std::span(reference).subspan(i * wide, wide);
        const auto input = device.sparse_inputs_device(batch.attention, row, batch.projections, batch.gains, false);
        const SparseAttentionResidual tail{row, {}, batch.ffn, routers, false, true};
        rotary_coefficients(rotation, positions[i], base);
        const auto result = scalar.attend_device(input, rotation, dims, base, positions[i], {{}, &batch.output, &tail});
        std::copy_n(result.begin(), wide, row.begin());
        expected.insert(expected.end(), result.begin() + wide, result.end());
    }
    auto actual = source;
    const auto run = [&](SparseAttention & history, bool checkpoint = false) {
        std::vector<float> values;
        unsigned first = history.position();
        for (const auto n : {7u, 33u, 1u}) {
            if (n == 7 && first == 7) continue;
            SparseBatch tile{history, batch.attention, batch.ffn, batch.projections, batch.gains,
                batch.output, routers, std::span(positions).subspan(first, n), dims, base};
            const auto result = device.sparse_batch(tile, std::span(actual).subspan(first * wide, n * wide));
            values.insert(values.end(), result.begin(), result.end());
            first += n;
            if (checkpoint && first == 7) history.save_prompt(0);
        }
        return values;
    };
    const auto rows = run(batched);
    const auto residual_error = error(actual, reference), route_error = error(rows, expected);
    std::cout << "Sparse residual relative RMS " << residual_error << ", FFN RMS " << route_error << '\n';
    if (!(residual_error < 0.02 && route_error < 0.02) || batched.position() != count) {
        throw std::runtime_error("sparse batch differs from scalar attention");
    }
    batched.reset();
    const auto first_result = actual;
    actual = source;
    if (batched.position() || run(batched) != rows || actual != first_result) {
        throw std::runtime_error("reusing host KV storage changed the sparse batch");
    }
    std::cout << "Reused KV cache matched fresh sparse attention exactly\n";
    batched.reset();
    actual = source;
    std::rotate(actual.begin() + 7 * wide, actual.begin() + 8 * wide, actual.end());
    run(batched, true);
    batched.restore_prompt(7, 0);
    std::copy(source.begin() + 7 * wide, source.end(), actual.begin() + 7 * wide);
    const auto suffix = run(batched);
    if (actual != first_result || !std::ranges::equal(suffix, std::span(rows).last(suffix.size()))) {
        throw std::runtime_error("restored partial pool reused stale prompt suffix");
    }
    std::cout << "Changed suffix after prompt restore matched fresh attention exactly\n";
    auto retained = make_history();
    device.upload_prompt(source);
    const auto logits = run(retained);
    constexpr auto stride = width + 4 + 257;
    std::vector<float> inputs;
    std::vector<ExpertRoute> routes;
    std::vector<unsigned> order;
    const ExpertKey key{3, 0};
    for (unsigned i = 0; i < count; ++i) {
        auto row = std::span(rows).subspan(i * stride, stride);
        const auto expected_routes = select_experts(key.layer, row.last(257), true);
        constexpr auto compact = compact_router_width + 1;
        const auto actual_routes = unpack_experts(key.layer, std::span(logits).subspan(i * compact, compact), true);
        for (unsigned j = 0; j < expected_routes.size(); ++j) {
            if (expected_routes[j].key != actual_routes[j].key ||
                    expected_routes[j].coefficient != actual_routes[j].coefficient) {
                throw std::runtime_error("retained routing mismatch");
            }
        }
        inputs.insert(inputs.end(), row.begin(), row.begin() + width);
        routes.push_back({key, 0.75f});
        order.push_back(i);
    }
    std::array groups{RtxDevice::PromptGroup{key, ExpertWeights::from_model(model, key), {}, count}};
    device.prompt_gemm(groups, order, routes, 1, {});
    std::vector<float> last(wide);
    device.finish_prompt(last);
    const auto outputs = device.prompt_gemm(groups, order, routes, 1, inputs);
    auto baseline = std::span(actual).last(wide);
    for (unsigned i = 0; i < wide; ++i) {
        baseline[i] += 2 * sigmoid(rows[(count - 1) * stride + width + i / width]) * outputs[(count - 1) * width + i % width];
    }
    const auto rms = error(last, baseline);
    std::cout << "Retained residual relative RMS " << rms << '\n';
    if (!(rms < 1e-6)) {
        throw std::runtime_error("retained expert handoff mismatch");
    }
    device.release_prompt_buffers();
}

void check_expert_replay(const ModelArchive & model, RtxDevice & device) {
    CpuExperts cpu;
    std::mt19937 random(49);
    std::normal_distribution<float> normal;
    std::vector<float> input(width);
    std::set<std::array<Encoding,3>> layouts;
    for (unsigned i = 0; i <= 41; ++i) {
        const auto expert = ExpertWeights::from_model(model, i == 41 ? ExpertKey{0, ExpertKey::shared} : ExpertKey{i, 13});
        const auto & [gate, up, down] = expert.projections;
        if (!layouts.insert({gate.encoding,up.encoding,down.encoding}).second) continue;
        const auto cached = device.upload(expert);
        std::vector<float> rows, expected;
        for (unsigned trial = 0; trial < 4; ++trial) {
            std::ranges::generate(input, [&] { return normal(random); });
            const auto miss = cpu.execute(std::span(&expert,1), input);
            const auto hit = device.execute(cached, input);
            rows.insert(rows.end(), input.begin(), input.end());
            expected.insert(expected.end(), hit.begin(), hit.end());
            if (miss != hit) {
                const auto j = std::mismatch(hit.begin(),hit.end(),miss.begin()).first-hit.begin();
                std::cerr << "cache precision mismatch at layer " << i << " index " << j << " CPU "
                          << std::hexfloat << miss[j] << " CUDA " << hit[j] << '\n';
                throw std::runtime_error("CPU and CUDA expert results differ");
            }
        }
        constexpr std::array<std::size_t, 2> offsets{0, 4};
        constexpr std::array<std::uint16_t, 4> indices{0, 1, 2, 3};
        if (cpu.execute_grouped(std::span(&expert, 1), offsets, indices, rows, width) != expected)
            throw std::runtime_error("four-row CPU miss changed CUDA expert output");
    }
    std::cout << "CPU/CUDA exact expert replay across " << layouts.size() << " layouts\n";
}

void check_top_k(const ModelArchive & model, RtxDevice & device) {
    const auto & eh = model.tensor("blk.40.nextn.eh_proj.weight");
    std::vector<float> streams(eh.columns() * 4);
    for (unsigned i = 0; i < streams.size(); ++i) streams[i] = std::sin(float(i)*.0231f);
    const auto projected = device.linear_batch_bf16(std::array{&eh}, streams);
    double worst = 0;
    for (unsigned i = 0; i < 4; ++i) {
        const auto ref = device.linear(eh, std::span(streams).subspan(i*eh.columns(),eh.columns()));
        worst = std::max(worst, error(std::span(projected).subspan(i*eh.rows(),eh.rows()), ref));
    }
    if (!(worst < .001)) throw std::runtime_error("draft projection mismatch");
    std::cout << "Four-stream draft projection max relative RMS " << worst << '\n';
    const MixWeights head{model.tensor("output_hc_norm.weight"), model.tensor("output_hc_down.weight"),
        model.tensor("output_hc_up.weight")};
    const auto & vocabulary = model.tensor("output.weight");
    std::vector<float> row(wide);
    for (unsigned trial = 0; trial < 2; ++trial) {
        if (trial) {
            const auto & embedding = model.tensor("token_embd.weight");
            for (unsigned s = 0; s < 4; ++s) {
                decode_row(embedding.encoding, embedding.row(124 + s), std::span(row).subspan(s * width, width));
            }
        }
        const auto mixed = device.mix(head.norm, head.down, head.up, row, {});
        const auto scores = device.linear(vocabulary, mixed);
        std::vector<unsigned> ids(scores.size());
        std::iota(ids.begin(), ids.end(), 0u);
        std::partial_sort(ids.begin(), ids.begin() + 512, ids.end(), [&](unsigned i, unsigned j) {
            return scores[i] == scores[j] ? i < j : scores[i] > scores[j];
        });
        for (unsigned k : {1u, 20u, 512u}) {
            std::vector<RankedToken> best(k);
            device.greedy_head(head, vocabulary, row, false, best);
            for (unsigned i = 0; i < k; ++i) {
                if (best[i].id != ids[i] || best[i].score != scores[ids[i]]) {
                    throw std::runtime_error("CUDA top-k changed vocabulary scores or tie order");
                }
            }
        }
    }
    std::vector<float> batch(3 * wide);
    std::ranges::copy(row, batch.begin() + wide);
    std::ranges::transform(row, batch.begin() + 2 * wide, [](float v){ return -v; });
    for (unsigned k : {1u, 20u, 512u}) {
        std::vector<RankedToken> reference(k);
        for (unsigned n : {2u, 3u}) {
            std::vector<RankedToken> many(n * k);
            device.rank_heads(head, vocabulary, std::span(batch).first(n * wide), n, many);
            for (unsigned t = 0; t < n; ++t) {
                device.greedy_head(head, vocabulary, std::span(batch).subspan(t * wide, wide), false, reference);
                std::vector<unsigned> ids;
                for (auto & entry : reference) ids.push_back(entry.id);
                std::ranges::sort(ids);
                std::vector<RankedToken> subset(k);
                device.rank_heads(head, vocabulary, std::span(batch).subspan(t * wide, wide), 1, subset, ids);
                for (unsigned j = 0; j < k; ++j)
                    if (subset[j].id != reference[j].id || subset[j].score != reference[j].score)
                        throw std::runtime_error("draft shortlist changed token or logit");
                for (unsigned j = 0; j < k; ++j) {
                    const auto & got = many[t*k+j];
                    if (got.id != reference[j].id || got.score != reference[j].score)
                        throw std::runtime_error("verification head changed token or logit");
                }
            }
        }
    }
    std::cout << "CUDA top-k matches full vocabulary at k=1,20,512 including tied scores\n";
}

void check_prompt_branches(const ModelArchive & model, const char * table_path) {
    const ModelArchive table(table_path, true);
    const Engram engram(model, table);
    const BytePairText text(model);
    TextInference engine(model, engram);
    CompletionTiming timing;
    timing.cache_prompt = true;
    const auto run = [&](const auto & ids, unsigned limit, std::size_t expected) {
        const auto result = engine.complete(ids, limit, Sampling{0, 1, 1, 0}, &timing);
        if (timing.cached_tokens != expected) throw std::runtime_error("wrong cached branch length");
        return result.tokens;
    };
    const auto hello = text.encode(" hello").at(0);
    const auto world = text.encode(" world").at(0);
    for (const unsigned length : {7u, 67u}) {
        std::vector<std::uint32_t> ids(length, hello);
        timing.cache_prompt = false;
        const auto cold = run(ids, 8, 0);
        timing.cache_prompt = true;
        if (cold.size() != 8 || run(ids, 8, 0) != cold)
            throw std::runtime_error("expected eight greedy tokens");
        auto continuation = ids;
        continuation.insert(continuation.end(), cold.begin(), cold.end() - 1);
        if (run(continuation, 1, continuation.size()) != std::vector<std::uint32_t>{cold.back()} ||
                !timing.live_cache_hit || !timing.cache_bytes_before)
            throw std::runtime_error("live generated state changed next token");
        if (run(ids, 8, ids.size()) != cold)
            throw std::runtime_error("repeat after live hit changed answer");
        // A shorter unrelated request overwrites mapped KV and pooled rows.
        run(std::vector<std::uint32_t>(5, world), 1, 0);
        if (run(continuation, 1, 0) != std::vector<std::uint32_t>{cold.back()})
            throw std::runtime_error("replayed generated prefix changed next token");
        if (run(ids, 8, 0) != cold)
            throw std::runtime_error("restored original prompt changed answer");
        continuation.push_back(cold.back());
        run(continuation, 1, continuation.size() - 1);
        if (!timing.live_cache_hit) throw std::runtime_error("append restored a snapshot instead of live state");
    }
    std::cout << "Scalar and device generated branches matched greedy decode\n";
}

void compare_logits(const ModelArchive & model, const char * table_path, const char * prompt_path) {
    const ModelArchive table(table_path, true);
    const Engram engram(model, table);
    const BytePairText text(model);
    std::ifstream file(prompt_path);
    if (!file) {
        throw std::invalid_argument("cannot open quality prompt");
    }
    const auto ids = text.encode(std::string(std::istreambuf_iterator<char>(file), {}));
    if (ids.size() < 32) {
        throw std::invalid_argument("expected a prompt of at least 32 tokens");
    }
    TextInference inference(model, engram);
    const auto distribution = [&](bool scalar) {
        std::vector<float> logits;
        CompletionTiming timing;
        timing.scalar_prefill = scalar;
        timing.first_logits = &logits;
        inference.complete(ids, 1, Sampling{0, 1, 1, 0}, &timing);
        const auto best = std::ranges::max_element(logits);
        std::cout << (scalar ? "Scalar" : "Batched") << " prefill " << ids.size() << " tokens, best ID "
                  << best - logits.begin() << ", time " << timing.prefill_seconds << " s\n";
        double sum = 0;
        for (const auto value : logits) {
            sum += std::exp(double(value) - *best);
        }
        const double normalizer = double(*best) + std::log(sum);
        std::vector<double> logp;
        for (const auto value : logits) {
            logp.push_back(value - normalizer);
        }
        return logp;
    };
    const auto p = distribution(true);
    const auto q = distribution(false);
    double kl = 0, variation = 0;
    for (unsigned i = 0; i < p.size(); ++i) {
        kl += std::exp(p[i]) * (p[i] - q[i]);
        variation += 0.5 * std::abs(std::exp(p[i]) - std::exp(q[i]));
    }
    std::cout << "Next-token KL (nats) " << kl << ", total variation " << variation << '\n';
    if (!std::isfinite(kl) || !std::isfinite(variation)) {
        throw std::runtime_error("nonfinite next-token distribution");
    }
}
}

int main(int argc, char ** argv) try {
    if (argc < 2 || argc > 4) {
        throw std::invalid_argument("expected model path and optionally Engram and prompt paths");
    }
    const qwen35b::ModelArchive model(argv[1]);
    if (argc == 3) {
        check_prompt_branches(model, argv[2]);
        return 0;
    }
    if (argc == 4) {
        compare_logits(model, argv[2], argv[3]);
        return 0;
    }
    qwen35b::RtxDevice device;
    check_arena(device);
    check_grouped(model, device);
    check_sparse(model, device);
    check_top_k(model, device);
    check_expert_replay(model, device);
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
