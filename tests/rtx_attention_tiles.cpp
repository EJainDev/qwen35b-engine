#include "qwen35b/attention_history.hpp"
#include "qwen35b/text_inference.hpp"
#include "../src/rtx_attention_tiles.cuh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>

namespace {
using namespace qwen35b;
constexpr unsigned context = 131072; // keep the transfer fixture below 80 MiB
constexpr unsigned pool_tokens = 4, retained = attention_pool_budget;
constexpr unsigned count = retained * pool_tokens, pools = context / pool_tokens;
constexpr unsigned tiles = count / attention_tile_tokens;
constexpr unsigned queries = attention_query_heads * attention_head_width;
constexpr unsigned kv_width = 2 * attention_head_width;
constexpr unsigned selection_sets = pools / retained;
constexpr std::size_t kv_bytes = context * 2 * PackedRows::head_bytes(attention_head_width);
constexpr auto total_bytes = 2 * kv_bytes + sizeof(float) * (3 * queries + queries * tiles)
        + sizeof(unsigned) * retained * (selection_sets + 1) + sizeof(AttentionTileScale) * attention_query_heads * tiles;
static_assert(context == 131072 && total_bytes < 80 * 1024 * 1024);

void check(cudaError_t result) {
    if (result != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(result));
    }
}

struct Free { void operator()(void * p) const { cudaFree(p); } };

template<typename T>
std::unique_ptr<T, Free> buffer(std::size_t size) {
    void * data = nullptr;
    check(cudaMalloc(&data, size * sizeof(T)));
    return std::unique_ptr<T, Free>(static_cast<T *>(data));
}

void check_pool_selection() {
    constexpr auto pools = unsigned(TextInference::max_context / pool_tokens);
    static_assert(pools == attention_pool_id_mask + 1);
    const auto keys = buffer<std::uint64_t>(pools);
    const auto top = buffer<std::uint64_t>(retained);
    const auto ids = buffer<unsigned>(retained);
    constexpr unsigned rows = 4;
    const auto batch_scores = buffer<unsigned>(rows * pools);
    const auto batch_ids = buffer<unsigned>(rows * retained);
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::size_t workspace_bytes = 0;
    rtx_select_attention_pools(nullptr, workspace_bytes, keys.get(), top.get(), ids.get(), pools, stream);
    if (workspace_bytes > 1024 * 1024) {
        throw std::runtime_error("selection workspace exceeds diagnostic cap");
    }
    const auto workspace = buffer<std::uint8_t>(workspace_bytes);
    for (const unsigned n : {8192u, 32767u, 32768u, 65537u, pools - 1, pools}) {
        for (const bool all_equal : {false, true}) {
            std::vector<float> scores(n);
            std::vector<std::uint64_t> ranked(n);
            std::vector<unsigned> expected(n);
            std::iota(expected.begin(), expected.end(), 0);
            for (unsigned i = 0; i < n; ++i) {
                scores[i] = all_equal ? 0 : float((i * 239173u) % 251) / 16;
                ranked[i] = (std::uint64_t(std::bit_cast<unsigned>(scores[i])) << attention_pool_id_bits) |
                        (attention_pool_id_mask - i);
            }
            std::stable_sort(expected.begin(), expected.end(), [&](unsigned a, unsigned b) { return scores[a] > scores[b]; });
            check(cudaMemcpyAsync(keys.get(), ranked.data(), ranked.size() * sizeof(ranked.front()), cudaMemcpyHostToDevice, stream));
            auto bytes = workspace_bytes;
            rtx_select_attention_pools(workspace.get(), bytes, keys.get(), top.get(), ids.get(), n, stream);
            std::array<unsigned, retained> actual;
            check(cudaMemcpyAsync(actual.data(), ids.get(), sizeof(actual), cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            if (!std::equal(actual.begin(), actual.end(), expected.begin())) {
                throw std::runtime_error("CUDA selected pools differ from the stable score ordering");
            }
            for (unsigned row = 0; row < rows; ++row) {
                check(cudaMemcpyAsync(batch_scores.get() + row * n, scores.data(), n * sizeof(float),
                        cudaMemcpyHostToDevice, stream));
            }
            rtx_batch_pool_selection(batch_scores.get(), n, 4 * n - 2, rows, batch_ids.get(), stream);
            for (unsigned row = 0; row < rows; ++row) {
                check(cudaMemcpyAsync(actual.data(), batch_ids.get() + row * retained, sizeof(actual),
                        cudaMemcpyDeviceToHost, stream));
                check(cudaStreamSynchronize(stream));
                auto causal = expected;
                if (row < 2) {
                    std::erase(causal, n - 1);
                }
                if (!std::equal(actual.begin(), actual.end(), causal.begin())) {
                    throw std::runtime_error("batched CUDA selection violated score order or causality");
                }
            }
        }
    }
    std::cout << "Stable top-512 selection passed through 262144 pools with score ties, "
              << (pools + retained) * sizeof(std::uint64_t) + retained * sizeof(unsigned) + workspace_bytes
              << " CUDA allocation bytes\n";
    check(cudaStreamDestroy(stream));
}
}

int main(int argc, char ** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--selection") {
        check_pool_selection();
        return 0;
    }
    if (argc != 1) {
        throw std::invalid_argument("usage: qwen35b_rtx_attention_tiles [--selection]");
    }
    std::array<float, kv_width> ordinary, last;
    std::array<std::array<float, kv_width>, 13> key_patterns;
    for (unsigned i = 0; i < key_patterns.size(); ++i) {
        for (unsigned j = 0; j < kv_width; ++j) {
            key_patterns[i][j] = std::sin(.23f * float(i) + .32f * float(j));
        }
    }
    ordinary.fill(1.0f);
    last.fill(-1.0f);
    std::fill(ordinary.begin() + attention_head_width, ordinary.end(), 0.5f);
    std::fill(last.begin() + attention_head_width, last.end(), -0.5f);
    PackedRows packed_keys(kv_width, context), packed_values(kv_width, context);
    for (unsigned i = 0; i < context; ++i) {
        packed_keys.append(key_patterns[i % key_patterns.size()]);
        packed_values.append(i >= context - pool_tokens ? last : ordinary);
    }
    std::array<unsigned, retained> ids;
    for (unsigned i = 0; i < retained - 1; ++i) {
        ids[i] = i * 63;
    }
    ids.back() = pools - 1;
    const auto keys = buffer<std::uint8_t>(kv_bytes);
    const auto values = buffer<std::uint8_t>(kv_bytes);
    const auto query = buffer<float>(queries);
    const auto gate = buffer<float>(queries);
    const auto selection = buffer<unsigned>(retained * (selection_sets + 1));
    const auto partial = buffer<float>(queries * tiles);
    const auto scales = buffer<AttentionTileScale>(attention_query_heads * tiles);
    const auto result = buffer<float>(queries);
    cudaDeviceProp device{};
    check(cudaGetDeviceProperties(&device, 0));
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaMemcpyAsync(keys.get(), packed_keys.packed().data(), kv_bytes, cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(values.get(), packed_values.packed().data(), kv_bytes, cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(selection.get(), ids.data(), sizeof(ids), cudaMemcpyHostToDevice, stream));
    check(cudaMemsetAsync(query.get(), 0, queries * sizeof(float), stream));
    cudaEvent_t begin, end;
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    std::array<float, 5> times;
    for (float & elapsed : times) {
        check(cudaEventRecord(begin, stream));
        rtx_attention_tiles(keys.get(), values.get(), query.get(), selection.get(), pools, retained, count,
                partial.get(), scales.get(), result.get(), stream);
        check(cudaEventRecord(end, stream));
        check(cudaEventSynchronize(end));
        check(cudaEventElapsedTime(&elapsed, begin, end));
    }
    std::array<float, queries> output;
    check(cudaMemcpyAsync(output.data(), result.get(), sizeof(output), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    constexpr float expected = float(retained - 2) / float(retained);
    for (unsigned i = 0; i < queries; ++i) {
        const float target = (i < queries / 2 ? 1.0f : 0.5f) * expected;
        if (!(std::abs(output[i] - target) <= 1e-6f)) {
            throw std::runtime_error("128K CUDA tile pair differs from the sparse attention reference");
        }
    }
    std::ranges::sort(times);
    std::cout << device.name << ", " << context << " positions, " << count << " selected tokens, " << total_bytes
              << " CUDA allocation bytes, attention tile pair median " << times[2] * 1000 << " us, all heads passed\n";

    const auto ungated = output;
    std::array<float, queries> activation_gate;
    for (unsigned i = 0; i < queries; ++i) {
        activation_gate[i] = float(int(i % 65) - 32) * .5f;
    }
    check(cudaMemcpyAsync(gate.get(), activation_gate.data(), sizeof(activation_gate), cudaMemcpyHostToDevice, stream));
    rtx_attention_tiles(keys.get(), values.get(), query.get(), selection.get(), pools, retained, count,
            partial.get(), scales.get(), result.get(), stream, 0, gate.get());
    check(cudaMemcpyAsync(output.data(), result.get(), sizeof(output), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    for (unsigned i = 0; i < queries; ++i) {
        const auto signal = activation_gate[i];
        const auto exponent = std::exp(-std::abs(signal));
        const auto scaled = ungated[i] * (signal >= 0 ? 1.0f : exponent) / (1.0f + exponent);
        if (!(std::abs(output[i] - scaled) <= 1e-6f)) {
            throw std::runtime_error("CUDA attention reduction gate differs from host reference");
        }
    }
    std::cout << "128K sparse attention reduction gate passed the host reference\n";

    std::array<float, queries> nonzero_query;
    for (unsigned i = 0; i < queries; ++i) {
        nonzero_query[i] = std::cos(0.07f * float(i)) + std::sin(0.31f * float(i));
    }
    check(cudaMemcpyAsync(query.get(), nonzero_query.data(), sizeof(nonzero_query), cudaMemcpyHostToDevice, stream));
    std::vector<unsigned> disjoint_ids(retained * selection_sets);
    for (unsigned set = 0; set < selection_sets; ++set) {
        for (unsigned index = 0; index < retained; ++index) {
            disjoint_ids[set * retained + index] = index * selection_sets + set;
        }
    }
    check(cudaMemcpyAsync(selection.get() + retained, disjoint_ids.data(), disjoint_ids.size() * sizeof(unsigned),
            cudaMemcpyHostToDevice, stream));
    for (const unsigned selected_count : {128u, 256u, 512u, 1024u, 1536u, count - 1, count}) {
        std::array<float, queries> baseline;
        std::array<std::array<float, 7>, 4> timings;
        const auto launch = [&](unsigned group, unsigned set) {
            rtx_attention_tiles(keys.get(), values.get(), query.get(), selection.get() + set * retained,
                    pools, retained, selected_count,
                    partial.get(), scales.get(), result.get(), stream, group);
        };
        for (unsigned i = 0; i < timings.size(); ++i) {
            launch(1u << i, 0);
            check(cudaMemcpyAsync(output.data(), result.get(), sizeof(output), cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            if (i == 0) {
                baseline = output;
            } else if (baseline != output) {
                throw std::runtime_error("grouped attention heads changed the tile-pair output");
            }
        }
        launch(0u, 0);
        check(cudaMemcpyAsync(output.data(), result.get(), sizeof(output), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        if (baseline != output) {
            throw std::runtime_error("automatic attention tile grouping changed the output");
        }
        if (selected_count == count) {
            // Check nonuniform scores against CPU decoding for both KV heads.
            for (unsigned h : {0u, 1u}) {
                const auto q = nonzero_query.begin() + h * queries / 2;
                double mass = 0, weighted = 0;
                std::array<float, kv_width> k, v;
                for (unsigned t = 0; t < count; ++t) {
                    const auto token = ids[t / pool_tokens] * pool_tokens + t % pool_tokens;
                    packed_keys.read(token, k);
                    packed_values.read(token, v);
                    const auto key = k.begin() + h * attention_head_width;
                    const double score = std::inner_product(key, key + attention_head_width, q, 0.0);
                    const double weight = std::exp(score / std::sqrt(double(attention_head_width)));
                    mass += weight;
                    weighted += weight * v[h * attention_head_width];
                }
                if (!(std::abs(output[h * queries / 2] - weighted / mass) < 1e-5)) {
                    throw std::runtime_error("NVFP4 CUDA attention differs from CPU decoding");
                }
            }
        }
        constexpr unsigned repeats = 12;
        for (unsigned sample = 0; sample < timings.front().size(); ++sample) {
            for (unsigned i = 0; i < timings.size(); ++i) {
                const auto index = (i + sample) % timings.size();
                check(cudaEventRecord(begin, stream));
                for (unsigned repeat = 0; repeat < repeats; ++repeat) {
                    launch(1u << index, 1 + (sample * repeats + repeat) % selection_sets);
                }
                check(cudaEventRecord(end, stream));
                check(cudaEventSynchronize(end));
                check(cudaEventElapsedTime(&timings[index][sample], begin, end));
            }
        }
        std::cout << selected_count << " selected tokens, exact match, grouped tile-pair medians";
        for (auto & samples : timings) {
            std::ranges::sort(samples);
            std::cout << ' ' << samples[samples.size() / 2] * 1000 / repeats;
        }
        std::cout << " us for 1/2/4/8 heads per tile\n";
    }
    // Use distinct value rows and all four possible causal tails. The last
    // launch is a partial batch, so stale partials must never be consumed.
    constexpr unsigned rows = 17, first = context - rows + 1;
    const auto elements = AttentionQueryBatch::elements(rows, pools) - rows * (2 * queries + retained);
    const auto workspace = buffer<float>(elements);
    const auto inputs = buffer<float>(2 * rows * queries);
    const auto outputs = buffer<float>(rows * queries);
    const auto single = buffer<float>(rows * queries);
    const auto tile_scales = buffer<AttentionTileScale>(attention_query_heads * (tiles + 1));
    check(cudaMemcpyAsync(values.get(), keys.get(), kv_bytes, cudaMemcpyDeviceToDevice, stream));
    // Half the pools are common to every query. The final query also
    // selects a complete pool that earlier rows read as a partial tail.
    for (unsigned i = 1; i < rows; ++i) {
        std::copy_n(disjoint_ids.begin(), retained / 2, disjoint_ids.begin() + i * retained);
    }
    disjoint_ids[rows * retained - 1] = pools - 1;
    check(cudaMemcpyAsync(selection.get() + retained, disjoint_ids.data(), rows * retained * sizeof(unsigned),
            cudaMemcpyHostToDevice, stream));
    for (unsigned i = 0; i < rows; ++i) {
        auto * q = inputs.get() + 2 * i * queries;
        check(cudaMemcpyAsync(q, query.get(), sizeof(nonzero_query), cudaMemcpyDeviceToDevice, stream));
        check(cudaMemcpyAsync(q + queries, gate.get(), sizeof(activation_gate), cudaMemcpyDeviceToDevice, stream));
        rtx_attention_tiles(keys.get(), values.get(), q, selection.get() + (i + 1) * retained,
                (first + i) / pool_tokens, retained, count + (first + i) % pool_tokens, workspace.get(),
                tile_scales.get(), single.get() + i * queries, stream, 8, q + queries);
    }
    for (float & elapsed : times) {
        check(cudaEventRecord(begin, stream));
        rtx_attention_batch(keys.get(), values.get(), inputs.get(), selection.get() + retained,
                first, rows, workspace.get(), elements, outputs.get(), stream);
        check(cudaEventRecord(end, stream));
        check(cudaEventSynchronize(end));
        check(cudaEventElapsedTime(&elapsed, begin, end));
    }
    std::vector<float> ref(rows * queries), actual(rows * queries);
    check(cudaMemcpyAsync(ref.data(), single.get(), ref.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(actual.data(), outputs.get(), actual.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    if (actual != ref) {
        throw std::runtime_error("batched sparse tiles changed the gated output");
    }
    std::ranges::sort(times);
    std::cout << "Batched attention exact for all causal tails, median " << times[2] * 1000 / rows << " us/query\n";
    {
        KvCache cache(context, 16384, stream, true);
        rtx_attention_batch(keys.get(), values.get(), inputs.get(), selection.get() + retained,
                first, rows, workspace.get(), elements, outputs.get(), stream, &cache);
        const auto compare = [&] {
            check(cudaMemcpyAsync(actual.data(), outputs.get(), actual.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            if (actual != ref) throw std::runtime_error("KV cache changed attention output");
        };
        compare();
        for (unsigned i = 0; i < rows; ++i) {
            auto * q = inputs.get() + 2 * i * queries;
            rtx_attention_tiles(keys.get(), values.get(), q, selection.get() + (i + 1) * retained,
                    (first + i) / pool_tokens, retained, count + (first + i) % pool_tokens, workspace.get(),
                    tile_scales.get(), outputs.get() + i * queries, stream, 8, q + queries, &cache);
        }
        compare();
        rtx_attention_batch(keys.get(), values.get(), inputs.get(), selection.get() + retained,
                first, rows, workspace.get(), elements, outputs.get(), stream, &cache);
        compare();
        // Repeatedly choose a contiguous range to displace formerly hot pools.
        std::iota(ids.begin(), ids.end(), 12000u);
        check(cudaMemcpyAsync(selection.get(), ids.data(), sizeof(ids), cudaMemcpyHostToDevice, stream));
        for (unsigned i = 0; i < 32; ++i) {
            cache.admit(cache.gather(keys.get(), values.get(), selection.get(), context, 1));
        }
        KvCacheStats stats;
        cache.collect(stats);
        std::cout << "Mixed KV hits " << stats.hits << " misses " << stats.misses
                  << " admissions " << stats.admissions << " evictions " << stats.evictions << '\n';
        if (!stats.hits || !stats.misses || !stats.admissions || !stats.evictions || !stats.host_bytes)
            throw std::runtime_error("missing mixed KV traffic");
    }
    {
        // All 512 misses contend for one set in arbitrary append order.
        // Equal scores must keep the eight smallest IDs across warp batches.
        KvCache cache(context, 8 * pool_tokens, stream, true);
        std::iota(ids.rbegin(), ids.rend(), 0u);
        check(cudaMemcpyAsync(selection.get(), ids.data(), sizeof(ids), cudaMemcpyHostToDevice, stream));
        cache.admit(cache.gather(keys.get(), values.get(), selection.get(), context, 1));
        const auto next = cache.gather(keys.get(), values.get(), selection.get(), context, 1);
        std::array<KvRows, retained> resolved{};
        check(cudaMemcpyAsync(resolved.data(), next.rows, sizeof(resolved), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        for (unsigned i = 0; i < retained; ++i) {
            const auto offset = i * pool_tokens * (kv_bytes / context);
            const bool miss = ids[i] >= 8;
            if ((resolved[i].keys == next.staged.keys + offset) != miss ||
                    (resolved[i].values == next.staged.values + offset) != miss)
                throw std::runtime_error("incorrect direct KV hit or miss after set contention");
        }
        cache.admit(next);
        KvCacheStats stats;
        cache.collect(stats);
        if (stats.hits != 8 || stats.misses != 2 * retained - 8 || stats.admissions != 8 || stats.evictions)
            throw std::runtime_error("unexpected admission under equal priorities");
        std::cout << "Single-set KV contention and direct reads exact\n";
    }
    // Exercise the last chronological group before the first ranked query.
    constexpr auto dense_first = count + pool_tokens - rows;
    for (unsigned i = 0; i < rows; ++i) {
        const auto tokens = dense_first + i;
        const auto * q = inputs.get() + 2 * i * queries;
        rtx_attention_tiles(keys.get(), values.get(), q, nullptr, tokens / pool_tokens, tokens / pool_tokens,
                tokens, workspace.get(), tile_scales.get(), single.get() + i * queries, stream, 8, q + queries);
    }
    rtx_attention_batch(keys.get(), values.get(), inputs.get(), nullptr, dense_first, rows,
            workspace.get(), elements, outputs.get(), stream);
    check(cudaMemcpyAsync(ref.data(), single.get(), ref.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(actual.data(), outputs.get(), actual.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    if (actual != ref) {
        throw std::runtime_error("staged chronological prefix changed the gated output");
    }
    std::cout << "Staged chronological prefix exact through 2051 tokens\n";
    {
        KvCache cache(65, 36, stream, true);
        const auto gather = [&](unsigned n) {
            const auto staged = cache.gather(keys.get(), values.get(), nullptr, n, 1);
            std::array<std::uint8_t, 65 * kv_bytes / context> got{}, expected{};
            const auto size = n * kv_bytes / context;
            std::array<KvRows, 17> rows{};
            const auto pools = (n + pool_tokens - 1) / pool_tokens;
            check(cudaMemcpyAsync(rows.data(), staged.rows, pools * sizeof(KvRows), cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            constexpr auto bytes = pool_tokens * kv_bytes / context;
            for (unsigned i = 0; i < pools; ++i) {
                const auto offset = i * bytes;
                if (n == 35 && (rows[i].values == staged.staged.values + offset) != (i == 8))
                    throw std::runtime_error("only the incomplete tail should use staging");
                check(cudaMemcpyAsync(got.data() + offset, rows[i].values, std::min(bytes, size - offset),
                        cudaMemcpyDeviceToHost, stream));
            }
            cache.admit(staged);
            check(cudaMemcpyAsync(expected.data(), values.get(), size, cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            if (got != expected) throw std::runtime_error("stale cached suffix");
        };
        gather(36);
        gather(36);
        KvCacheStats stats;
        cache.collect(stats);
        if (stats.hits != 9 || stats.misses != 9 || stats.admissions != 9)
            throw std::runtime_error("partial final KV set lost capacity");
        cache.truncate(35);
        check(cudaMemsetAsync(values.get() + 35 * kv_bytes / context, 0, kv_bytes / context, stream));
        gather(35);
        gather(36);
        cache.truncate(13);
        check(cudaMemsetAsync(values.get() + 13 * kv_bytes / context, 0, 23 * kv_bytes / context, stream));
        gather(36);
        cache.truncate(0);
        check(cudaMemsetAsync(values.get(), 0, 13 * kv_bytes / context, stream));
        gather(36);
        gather(65);
        gather(65);
        std::cout << "KV cache mixed selection, eviction, rollback, prefix restore and reset exact\n";
    }
    check(cudaEventDestroy(end));
    check(cudaEventDestroy(begin));
    check(cudaStreamDestroy(stream));
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
