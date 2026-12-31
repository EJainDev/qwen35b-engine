#include "qwen35b/expert_executor.hpp"
#include "qwen35b/attention_history.hpp"
#include "qwen35b/recurrent_state.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace qwen35b;
using Clock = std::chrono::steady_clock;
constexpr unsigned width = 2048;
constexpr unsigned streams = 4;

void distribute(std::span<float> residual, std::span<const float> output, std::span<const float> injection) {
    for (unsigned stream = 0; stream < streams; ++stream) {
        const float coefficient = 2 * sigmoid(injection[stream]);
        for (unsigned i = 0; i < width; ++i) {
            residual[stream * width + i] += coefficient * output[i];
        }
    }
}

double relative_error(std::span<const float> expected, std::span<const float> actual) {
    double diff = 0, base = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        diff += std::pow(double(expected[i]) - actual[i], 2);
        base += double(expected[i]) * expected[i];
    }
    return std::sqrt(diff / base);
}

void check_prompt_experts(const ModelArchive & model) {
    constexpr auto tokens = 64;
    constexpr auto fanout = 9;
    const auto & embedding = model.tensor("token_embd.weight");
    ExpertExecutor device(model, 24 * 1024 * 1024, true);
    std::vector<float> inputs(tokens * width);
    std::vector<ExpertRoute> routes;
    const std::array hot{ExpertRoute{{0, ExpertKey::shared}, .8f}, ExpertRoute{{0, 0}, .2f}};
    for (unsigned token = 0; token < tokens; ++token) {
        decode_row(embedding.encoding, embedding.row(100 + token), std::span(inputs).subspan(token * width, width));
        routes.insert(routes.end(), hot.begin(), hot.end());
        for (unsigned i = 0; i < fanout - hot.size(); ++i) {
            routes.push_back({{0, 1 + (token * 3 + i) % 23}, 0.1f - 0.005f * i});
        }
    }
    device.execute(hot, std::span(inputs).first(width));
    const auto grouped = [&] { return device.execute_prompt_layer(routes, fanout, inputs, width, false); };
    const auto scalar = [&] {
        std::vector<float> result;
        result.reserve(inputs.size());
        for (unsigned token = 0; token < tokens; ++token) {
            const auto row = device.execute(std::span(routes).subspan(token * fanout, fanout),
                    std::span(inputs).subspan(token * width, width), false);
            result.insert(result.end(), row.begin(), row.end());
        }
        return result;
    };
    grouped();
    for (unsigned round = 0; round < 3; ++round) {
        const auto before = device.stats();
        const auto grouped_start = Clock::now();
        const auto actual = grouped();
        const auto grouped_time = std::chrono::duration<double, std::milli>(Clock::now() - grouped_start).count();
        const auto after = device.stats();
        if (after.cuda_hits - before.cuda_hits != tokens * hot.size() ||
                after.cpu_misses - before.cpu_misses != tokens * (fanout - hot.size())) {
            throw std::runtime_error("prompt expert batch did not exercise both cache hits and CPU misses");
        }
        const auto scalar_start = Clock::now();
        const auto expected = scalar();
        const auto scalar_time = std::chrono::duration<double, std::milli>(Clock::now() - scalar_start).count();
        if (actual != expected) {
            throw std::runtime_error("prompt expert batch changed the original route-ordered output");
        }
        std::cout << "64 layer-0 routed inputs, serial " << scalar_time << " ms, grouped " << grouped_time
                  << " ms, exact output, " << tokens * hot.size() << " RTX hits and "
                  << tokens * (fanout - hot.size()) << " CPU misses\n";
    }
}

void check_engram_batch(const ModelArchive & model) {
    RtxDevice device;
    const std::array weights{&model.tensor("blk.1.ple_key.weight"), &model.tensor("blk.1.ple_value.weight")};
    const auto input_width = weights[0]->columns();
    const auto output_width = weights[0]->rows() + weights[1]->rows();
    const auto & embedding = model.tensor("token_embd.weight");
    std::vector<float> inputs(64 * input_width);
    for (unsigned i = 0; i < 64; ++i) {
        decode_row(embedding.encoding, embedding.row(100 + i), std::span(inputs).subspan(i * input_width, input_width));
    }
    for (const auto count : {1u, 7u, 64u}) {
        const auto input = std::span(inputs).first(count * input_width);
        device.linear_batch_bf16(weights, input);
        const auto start = Clock::now();
        const auto batch = device.linear_batch_bf16(weights, input);
        const auto batch_time = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        if (batch.size() != count * output_width) {
            throw std::runtime_error("incorrect CUDA Engram batch size");
        }
        double max_error = 0;
        double scalar_time = 0;
        for (unsigned i = 0; i < count; ++i) {
            const auto scalar_start = Clock::now();
            const auto expected = device.linear_many(weights, input.subspan(i * input_width, input_width));
            scalar_time += std::chrono::duration<double, std::micro>(Clock::now() - scalar_start).count();
            auto output = std::span(batch).subspan(i * output_width, output_width);
            for (const auto & matrix : expected) {
                const auto error = relative_error(matrix, output.first(matrix.size()));
                if (!(error < 3e-5)) {
                    throw std::runtime_error("CUDA Engram batch projection differs from the scalar projection");
                }
                max_error = std::max(max_error, error);
                output = output.subspan(matrix.size());
            }
        }
        std::cout << count << " Engram projection inputs, scalar " << scalar_time / count << " us/token, batch "
                  << batch_time / count << " us/token, max relative RMS " << max_error << '\n';
    }
}

std::vector<float> split(RtxDevice & device, const RtxDevice::History & history, const RecurrentWeights & weights,
        const MixWeights & attention, const MixWeights & ffn, std::span<float> residual,
        std::span<const TensorView * const> routers) {
    const auto mix = device.mix(attention.norm, attention.down, attention.up, residual, {});
    const auto attended = device.recurrent(history, weights, std::span(mix).first(width));
    distribute(residual, attended, std::span(mix).subspan(width));
    return device.mix(ffn.norm, ffn.down, ffn.up, residual, routers);
}

std::vector<float> input_for(const TensorView & embedding, unsigned token) {
    std::vector<float> input(width * streams);
    decode_row(embedding.encoding, embedding.row(token), std::span(input).first(width));
    for (unsigned stream = 1; stream < streams; ++stream) {
        std::copy_n(input.begin(), width, input.begin() + stream * width);
    }
    return input;
}

void check_recurrent_batch(const TensorView & embedding, const RecurrentWeights & weights, const MixWeights & attention,
        const MixWeights & ffn, std::span<const TensorView * const> routers) {
    RtxDevice device;
    const auto reference_history = device.make_recurrence();
    const auto batch_history = device.make_recurrence();
    unsigned next_token = 100;
    for (const auto count : {64u, 7u, 1u}) {
        std::vector<float> residuals;
        for (unsigned i = 0; i < count; ++i) {
            const auto row = input_for(embedding, next_token++);
            residuals.insert(residuals.end(), row.begin(), row.end());
        }
        if (count == 64) {
            auto warm = residuals;
            device.recurrent_batch(device.make_recurrence(), weights, attention, ffn, warm, routers);
        }
        auto reference = residuals;
        std::vector<std::vector<float>> expected;
        const auto scalar_start = Clock::now();
        for (unsigned i = 0; i < count; ++i) {
            expected.push_back(device.recurrent_layer(reference_history, weights, attention, ffn,
                        std::span(reference).subspan(i * width * streams, width * streams), routers));
        }
        const auto scalar_time = std::chrono::duration<double, std::micro>(Clock::now() - scalar_start).count();
        const auto batch_start = Clock::now();
        const auto actual = count == 1 ? device.recurrent_layer(batch_history, weights, attention, ffn, residuals, routers)
                : device.recurrent_batch(batch_history, weights, attention, ffn, residuals, routers);
        const auto batch_time = std::chrono::duration<double, std::micro>(Clock::now() - batch_start).count();
        if (actual.size() != expected.front().size() * count) {
            throw std::runtime_error("incorrect CUDA recurrent batch output size");
        }
        double route_error = 0, residual_error = 0;
        unsigned changed = 0;
        for (unsigned i = 0; i < count; ++i) {
            const auto values = std::span(actual).subspan(i * expected[i].size(), expected[i].size());
            const auto routing_rms = relative_error(expected[i], values);
            const auto residual_rms = relative_error(
                        std::span(reference).subspan(i * width * streams, width * streams),
                        std::span(residuals).subspan(i * width * streams, width * streams));
            if (!std::isfinite(routing_rms) || !std::isfinite(residual_rms)) {
                throw std::runtime_error("nonfinite CUDA recurrent tile output");
            }
            route_error = std::max(route_error, routing_rms);
            residual_error = std::max(residual_error, residual_rms);
            const auto reference_routes = select_experts(0, std::span(expected[i]).subspan(width + streams), true);
            const auto batch_routes = select_experts(0, values.subspan(width + streams), true);
            for (const auto & route : std::span(reference_routes).first(routed_experts)) {
                changed += std::ranges::none_of(batch_routes, [&](const auto & candidate) { return candidate.key == route.key; });
            }
        }
        std::cout << count << " recurrent inputs, scalar " << scalar_time / count << " us/token, tile " << batch_time / count
                  << " us/token, max routing inputs RMS " << route_error << ", residual RMS " << residual_error
                  << ", changed expert selections " << changed << '/' << count * routed_experts << std::endl;
        if (!(route_error < 0.003 && residual_error < 0.003)) {
            throw std::runtime_error("CUDA recurrent tile differs from sequential execution");
        }
    }
}

double micros(Clock::time_point begin) {
    return std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
}

void check_sparse_tail(const TensorView & weights, const MixWeights & ffn, std::span<const TensorView * const> routers,
        const MixWeights & head, const TensorView & vocabulary) {
    constexpr unsigned tokens = 512;
    constexpr unsigned query_width = 4096, kv_width = 512, index_width = 128;
    PackedRows keys(kv_width, tokens), values(kv_width, tokens), index(index_width, tokens / 4, PackedRows::Format::fp8);
    std::array<float, kv_width> key, value;
    std::array<float, index_width> index_key{};
    for (unsigned token = 0; token < tokens; ++token) {
        for (unsigned i = 0; i < kv_width; ++i) {
            key[i] = std::sin(float(i) * .019f + float(token) * .03f);
            value[i] = std::cos(float(i) * .002f + float(token) * .017f);
        }
        keys.append(key);
        values.append(value);
        if (token % 4 == 3) {
            index.append(index_key);
        }
    }
    std::array<float, query_width> query, gate;
    std::array<float, index_width * 4> index_query{};
    for (unsigned i = 0; i < query.size(); ++i) {
        query[i] = std::cos(float(i) * .02f);
        gate[i] = 3 * std::sin(float(i) * .05f);
    }
    RtxDevice device;
    auto backend = device.sparse_attention(tokens);
    std::array<float, width * streams> residual;
    const std::array<float, streams> injection{.1f, .4f, -.3f, 1.8f};
    for (unsigned i = 0; i < residual.size(); ++i) {
        residual[i] = std::sin(float(i) * .042f);
    }
    const auto split = [&] {
        auto output = backend->attend(query, index_query, keys, values, index, {});
        for (unsigned i = 0; i < output.size(); ++i) {
            output[i] *= sigmoid(gate[i]);
        }
        auto updated = residual;
        distribute(updated, device.linear(weights, output), injection);
        auto mixed = device.mix(ffn.norm, ffn.down, ffn.up, updated, routers);
        std::vector<float> bundle(updated.begin(), updated.end());
        bundle.insert(bundle.end(), mixed.begin(), mixed.end());
        return bundle;
    };
    const SparseAttentionResidual tail{residual, injection, ffn, routers};
    const auto fused = [&] { return backend->attend(query, index_query, keys, values, index, {gate, &weights, &tail}); };
    const auto reference = split();
    const auto actual = fused();
    const auto error = relative_error(reference, actual);
    if (reference.size() != actual.size() || !(error < 2e-6)) {
        throw std::runtime_error("CUDA sparse output pipeline differs from the split result");
    }
    const SparseAttentionResidual keep{residual, injection, ffn, routers, true};
    const auto routed = backend->attend(query, index_query, keys, values, index, {gate, &weights, &keep});
    const auto expected_routing = std::span(actual).subspan(residual.size());
    if (!std::ranges::equal(expected_routing, routed)) {
        throw std::runtime_error("device-persistent sparse tail changed FFN router inputs");
    }
    std::array<float, width> cpu_miss;
    cpu_miss.fill(0.25f);
    constexpr std::array coefficient{.5f};
    constexpr std::array<std::size_t, 1> missed{0};
    device.apply_recurrent_experts(coefficient, {}, missed, cpu_miss);
    auto returned = residual;
    const auto from_device = device.mix_from_recurrent(ffn, returned, true);
    if (returned != residual) {
        throw std::runtime_error("sparse attention input handoff overwrote the host residual");
    }
    auto expected_residual = residual;
    std::ranges::copy(std::span(actual).first(residual.size()), expected_residual.begin());
    std::ranges::fill(cpu_miss, 0.125f);
    distribute(expected_residual, cpu_miss, std::span(routed).subspan(width, streams));
    const auto attention_injection = std::span(from_device).subspan(width);
    const SparseAttentionResidual from_gpu{returned, attention_injection, ffn, routers, false, true};
    const auto result_gpu = backend->attend(query, index_query, keys, values, index, {gate, &weights, &from_gpu});
    const SparseAttentionResidual from_host{expected_residual, attention_injection, ffn, routers};
    const auto result_host = backend->attend(query, index_query, keys, values, index, {gate, &weights, &from_host});
    if (result_gpu.size() != result_host.size() || !(relative_error(result_host, result_gpu) < 2e-6)) {
        throw std::runtime_error("device-persistent sparse handoff changed the result after one CPU miss");
    }
    const std::array input_weights{&vocabulary, routers.front()};
    const auto host_mix = device.mix(ffn.norm, ffn.down, ffn.up, expected_residual, {});
    const auto host_projections = device.linear_many(input_weights, std::span(host_mix).first(width));
    const auto gpu_projections = device.linear_many(input_weights, std::span(from_device).first(width));
    const SparseAttentionResidual fused_input{residual, {}, ffn, routers, false, true};
    for (const bool from_device : {false, true}) {
        if (from_device) {
            static_cast<void>(backend->attend(query, index_query, keys, values, index, {gate, &weights, &keep}));
            cpu_miss.fill(0.25f);
            device.apply_recurrent_experts(coefficient, {}, missed, cpu_miss);
        }
        const auto projected = device.sparse_inputs(ffn, expected_residual, input_weights, from_device);
        const auto tail = backend->attend(query, index_query, keys, values, index, {gate, &weights, &fused_input});
        if (projected != (from_device ? gpu_projections : host_projections) ||
                !(relative_error(from_device ? result_gpu : result_host, tail) < 2e-6)) {
            throw std::runtime_error("fused sparse attention inputs changed the projections or retained residual");
        }
    }
    const auto expected_token = device.greedy_head(head, vocabulary, expected_residual);
    const auto retained_token = [&](std::span<const float> coefficients) {
        static_cast<void>(backend->attend(query, index_query, keys, values, index, {gate, &weights, &keep}));
        cpu_miss.fill(0.25f);
        device.apply_recurrent_experts(coefficients, {}, missed, cpu_miss);
        return device.greedy_head(head, vocabulary, residual, true);
    };
    if (retained_token(coefficient) != expected_token) {
        throw std::runtime_error("sparse tail device residual changed the greedy token");
    }
    bool rejected = false;
    try {
        const std::array invalid{std::numeric_limits<float>::quiet_NaN()};
        static_cast<void>(retained_token(invalid));
    } catch (const std::runtime_error & error) {
        if (std::string_view(error.what()) != "nonfinite values in CUDA greedy head") {
            throw;
        }
        rejected = true;
    }
    if (!rejected || retained_token(coefficient) != expected_token) {
        throw std::runtime_error("sparse tail greedy head failed residual validation or recovery");
    }
    std::cout << "Sparse tail greedy head passed token parity and nonfinite residual recovery\n";
    const auto elapsed = [&](auto & invoke) {
        const auto begin = Clock::now();
        static_cast<void>(invoke());
        return micros(begin);
    };
    std::array<double, 13> a, b;
    for (unsigned i = 0; i < a.size(); ++i) {
        if (i % 2) {
            a[i] = elapsed(split);
            b[i] = elapsed(fused);
        } else {
            b[i] = elapsed(fused);
            a[i] = elapsed(split);
        }
    }
    std::ranges::sort(a);
    std::ranges::sort(b);
    std::cout << "Synthetic 512-token sparse output and router with layer-0 weights, split median " << a[a.size() / 2]
              << " us, on-device median " << b[b.size() / 2] << " us, relative RMS " << error
              << ", residual handoff passed with one CPU miss\n";
}

void check_handoff(ExpertExecutor & device, const RecurrentWeights & weights, const MixWeights & attention,
        const MixWeights & ffn, const TensorView & embedding, std::span<const TensorView * const> routers,
        const MixWeights & head) {
    const auto initial = input_for(embedding, 803);
    const auto warm = [&](const RtxDevice::History & history) {
        auto prior = input_for(embedding, 802);
        static_cast<void>(device.recurrent_layer(history, weights, attention, ffn, prior, routers));
    };
    auto probe = initial;
    const auto probe_history = device.make_recurrence();
    warm(probe_history);
    RtxDevice::save_recurrence(probe_history, 0);
    if (!RtxDevice::compress_recurrence(probe_history, 0))
        throw std::runtime_error("expected compressible short recurrent state");
    const auto probe_mix = device.recurrent_layer(probe_history, weights, attention, ffn, probe, routers);
    RtxDevice::restore_recurrence(probe_history, 0);
    auto replay = initial;
    if (device.recurrent_layer(probe_history, weights, attention, ffn, replay, routers) != probe_mix || replay != probe)
        throw std::runtime_error("lossless recurrent checkpoint changed layer output");
    RtxDevice::drop_recurrence(probe_history, 0);
    const auto seed = select_experts(0, std::span(probe_mix).subspan(width + streams), true);
    auto mixed_seed = seed;
    mixed_seed[7] = seed.back();
    const auto greedy = [&](bool keep) {
        auto residual = initial;
        const auto history = device.make_recurrence();
        warm(history);
        const auto started = Clock::now();
        const auto mixed = device.recurrent_layer(history, weights, attention, ffn, residual, routers, {false, keep});
        const std::span values(mixed);
        const auto routes = select_experts(0, values.subspan(width + streams), true);
        if (keep) {
            device.execute_recurrent(routes, values.first(width), false);
        } else {
            distribute(residual, device.execute(routes, values.first(width), false), values.subspan(width, streams));
        }
        const auto token = device.greedy_head(head, weights.qkv_gate, residual, keep);
        return std::pair{token, micros(started)};
    };

    struct Run {
        std::vector<float> residual;
        std::size_t hits, misses;
        double elapsed;
    };
    const auto exercise = [&](bool chained, bool attention_boundary = false, bool warm_next = false) {
        auto residual = initial;
        const std::array histories{device.make_recurrence(), device.make_recurrence()};
        for (const auto & history : histories) {
            warm(history);
        }
        const auto started = Clock::now();
        RoutingStats before, after;
        for (unsigned step = 0; step < histories.size(); ++step) {
            if (step == 1 && attention_boundary) {
                const auto mixed = chained ? device.mix_from_recurrent(attention, residual) :
                        device.mix(attention.norm, attention.down, attention.up, residual, {});
                residual.insert(residual.end(), mixed.begin(), mixed.end());
                break;
            }
            const bool keep = chained && step == 0;
            const auto mixed = device.recurrent_layer(histories[step], weights, attention, ffn, residual, routers,
                    {chained && step == 1, keep});
            const std::span values(mixed);
            const auto routes = select_experts(0, values.subspan(width + streams), true);
            if (step == 0) {
                before = device.stats();
            }
            if (keep) {
                device.execute_recurrent(routes, values.first(width), false, warm_next ? &weights.qkv_gate : nullptr);
            } else {
                distribute(residual, device.execute(routes, values.first(width), false), values.subspan(width, streams));
            }
            if (step == 0) {
                after = device.stats();
            }
        }
        return Run{std::move(residual), after.cuda_hits - before.cuda_hits, after.cpu_misses - before.cpu_misses,
            micros(started)};
    };

    // Warm buffers and exercise cancellation without leaving stale expert work queued.
    static_cast<void>(device.recurrent_layer(device.make_recurrence(), weights, attention, ffn, probe, routers, {false, true}));
    device.cancel_recurrent();
    static_cast<void>(exercise(false));
    for (const unsigned hits : {0u, 8u, 9u}) {
        if (hits) {
            const std::span<const ExpertRoute> admitted = hits == 8 ? mixed_seed : seed;
            static_cast<void>(device.execute(admitted.first(hits), std::span(probe_mix).first(width), true));
        }
        static_cast<void>(greedy(false));
        std::array<double, 7> greedy_host, greedy_device;
        for (unsigned trial = 0; trial < greedy_host.size(); ++trial) {
            const bool device_first = trial % 2;
            const auto first = greedy(device_first);
            const auto second = greedy(!device_first);
            if (first.first != second.first) {
                throw std::runtime_error("layer 0 device residual handoff changed the greedy token");
            }
            greedy_host[trial] = (device_first ? second : first).second;
            greedy_device[trial] = (device_first ? first : second).second;
        }
        std::ranges::sort(greedy_host);
        std::ranges::sort(greedy_device);
        std::cout << "layer 0 greedy head parity, " << 9 - hits << " misses, host median "
                  << greedy_host[greedy_host.size() / 2] << " us, device median "
                  << greedy_device[greedy_device.size() / 2] << " us\n";
        std::array<double, 7> host, gpu;
        double max_error = 0;
        for (unsigned trial = 0; trial < host.size(); ++trial) {
            const bool chain_first = trial % 2;
            const auto first = exercise(chain_first);
            const auto second = exercise(!chain_first);
            const auto & expected = chain_first ? second : first;
            const auto & actual = chain_first ? first : second;
            const auto error = relative_error(expected.residual, actual.residual);
            if (expected.hits != hits || actual.hits != hits || actual.misses != 9 - hits || !(error < 3e-5)) {
                throw std::runtime_error("layer 0 device residual handoff failed parity or routing");
            }
            host[trial] = expected.elapsed;
            gpu[trial] = actual.elapsed;
            max_error = std::max(max_error, error);
        }
        std::ranges::sort(host);
        std::ranges::sort(gpu);
        std::cout << "layer 0 repeated with warmed histories, first visit " << hits << " hits and " << 9 - hits
                  << " misses, host handoff median " << host[host.size() / 2] << " us, device handoff median "
                  << gpu[gpu.size() / 2] << " us, max final relative RMS " << max_error << '\n';
        if (hits == 0) {
            const auto reference = exercise(true);
            const auto warmed = exercise(true, false, true);
            if (warmed.misses != 9 || reference.residual != warmed.residual) {
                throw std::runtime_error("recurrent projection cache warming changed the residual handoff");
            }
            std::cout << "layer 0 next QKV cache warming preserved the residual with nine CPU misses\n";
        }
        if (hits == 8) {
            const auto expected = exercise(false, true);
            const auto actual = exercise(true, true);
            const auto error = relative_error(expected.residual, actual.residual);
            if (!(error < 3e-5) || actual.hits != hits || actual.misses != 1) {
                throw std::runtime_error("layer 0 handoff to an attention hyperconnection failed parity or routing");
            }
            std::cout << "layer 0 handoff to attention hyperconnection, one miss, relative RMS " << error << '\n';
        }
    }
}
}

int main(int argc, char ** argv) try {
    const bool sparse_tail = argc == 3 && std::string_view(argv[2]) == "--sparse-tail";
    const bool engram_batch = argc == 3 && std::string_view(argv[2]) == "--engram-batch";
    const bool recurrent_batch = argc == 3 && std::string_view(argv[2]) == "--recurrent-batch";
    const bool prompt_experts = argc == 3 && std::string_view(argv[2]) == "--prompt-experts";
    if (argc != 2 && !sparse_tail && !engram_batch && !recurrent_batch && !prompt_experts) {
        throw std::runtime_error("usage: qwen35b_rtx_layer MODEL.gguf "
                "[--sparse-tail|--engram-batch|--recurrent-batch|--prompt-experts]");
    }
    const ModelArchive model(argv[1], true);
    if (engram_batch) {
        check_engram_batch(model);
        return 0;
    }
    if (prompt_experts) {
        check_prompt_experts(model);
        return 0;
    }
    const auto tensor = [&](const char * name) -> const TensorView & { return model.tensor(std::string("blk.0.") + name); };
    const RecurrentWeights weights{tensor("attn_qkv_gate.weight"), tensor("ssm_beta_alpha.weight"),
        tensor("ssm_conv1d.weight"), tensor("ssm_a"), tensor("ssm_dt.bias"), tensor("ssm_norm.weight"), tensor("ssm_out.weight")};
    const MixWeights attention{tensor("hc_attn_norm.weight"), tensor("hc_attn_down_inject.weight"), tensor("hc_attn_up.weight")};
    const MixWeights ffn{tensor("hc_ffn_norm.weight"), tensor("hc_ffn_down_inject.weight"), tensor("hc_ffn_up.weight")};
    const std::array routers{&tensor("ffn_gate_inp.weight"), &tensor("ffn_gate_inp_shexp.weight")};
    if (recurrent_batch) {
        check_recurrent_batch(model.tensor("token_embd.weight"), weights, attention, ffn, routers);
        return 0;
    }
    const MixWeights head{model.tensor("output_hc_norm.weight"), model.tensor("output_hc_down.weight"),
        model.tensor("output_hc_up.weight")};
    if (head.norm.bytes.size() + head.down.bytes.size() + head.up.bytes.size() > 32 * 1024 * 1024) {
        throw std::runtime_error("greedy head hyperconnection exceeds the diagnostic's 32 MiB cap");
    }
    if (sparse_tail) {
        check_sparse_tail(weights.output, ffn, routers, head, weights.qkv_gate);
        return 0;
    }
    constexpr std::size_t expert_cache = 24 * 1024 * 1024;
    constexpr std::size_t parameter_limit = 64 * 1024 * 1024;
    std::size_t parameter_bytes = 0;
    for (const auto & [name, view] : model.tensors()) {
        if (name.starts_with("blk.0.") && name.find("_exps.") == std::string::npos && name.find("_shexp.") == std::string::npos) {
            parameter_bytes += view.bytes.size();
        }
    }
    if (parameter_bytes > parameter_limit) {
        throw std::runtime_error("layer 0 parameters exceed the diagnostic's 64 MiB cap");
    }
    RtxDevice device;
    ExpertExecutor experts(model, expert_cache, true);
    const auto first_history = device.make_recurrence();
    const auto second_history = device.make_recurrence();
    const auto & embedding = model.tensor("token_embd.weight");
    std::cout << device.name() << ", layer 0 (zero-based), parameter bytes " << parameter_bytes
              << ", expert cache cap " << expert_cache << " bytes\n";
    check_handoff(experts, weights, attention, ffn, embedding, routers, head);
    double max_intermediate = 0, max_residual = 0, max_expert = 0;
    for (unsigned iteration = 0; iteration < 5; ++iteration) {
        auto expected = input_for(embedding, 791 + iteration);
        auto actual = expected;
        const auto split_begin = Clock::now();
        const auto reference = split(device, first_history, weights, attention, ffn, expected, routers);
        const auto split_elapsed = micros(split_begin);
        const auto fused_begin = Clock::now();
        const auto mixed = device.recurrent_layer(second_history, weights, attention, ffn, actual, routers);
        const auto fused_elapsed = micros(fused_begin);
        max_intermediate = std::max(max_intermediate, relative_error(reference, mixed));
        const auto logged = std::span(mixed).subspan(width + streams);
        const auto routes = select_experts(0, logged, true);
        const auto reference_routes = select_experts(0, std::span(reference).subspan(width + streams), true);
        if (!std::equal(routes.begin(), routes.end(), reference_routes.begin(),
                [](const ExpertRoute & a, const ExpertRoute & b) { return a.key == b.key; })) {
            throw std::runtime_error("split and fused route IDs differ");
        }
        const auto values = std::span(mixed).first(width);
        const auto injection = std::span(mixed).subspan(width, streams);
        const auto first_begin = Clock::now();
        static_cast<void>(experts.execute(routes, values, false));
        const auto first_elapsed = micros(first_begin);
        if (iteration > 0) {
            auto seed = routes;
            seed[7] = routes.back();
            static_cast<void>(experts.execute(std::span(seed).first(8), values, true));
        }
        const auto existing = experts.stats();
        const auto expert_begin = Clock::now();
        const auto routed = experts.execute(routes, values, false);
        const auto expert_elapsed = micros(expert_begin);
        std::vector<float> cpu_reference(width);
        for (const auto & route : reference_routes) {
            const auto response = reference_expert(ExpertWeights::from_model(model, route.key), std::span(reference).first(width));
            for (unsigned i = 0; i < width; ++i) {
                cpu_reference[i] = std::fma(response[i], route.coefficient, cpu_reference[i]);
            }
        }
        max_expert = std::max(max_expert, relative_error(cpu_reference, routed));
        distribute(expected, cpu_reference, std::span(reference).subspan(width, streams));
        distribute(actual, routed, injection);
        max_residual = std::max(max_residual, relative_error(expected, actual));
        const auto after = experts.stats();
        std::cout << "step " << iteration << ", split " << split_elapsed << " us, fused " << fused_elapsed
                  << " us, first expert evaluation " << first_elapsed << " us, repeated expert evaluation " << expert_elapsed
                  << " us, misses " << after.cpu_misses - existing.cpu_misses
                  << ", hits " << after.cuda_hits - existing.cuda_hits << '\n';
    }
    const auto stats = experts.stats();
    std::cout << "maximum intermediate RMS " << max_intermediate << ", expert RMS " << max_expert
              << ", final residual RMS " << max_residual
              << ", expert bytes resident " << stats.resident_bytes << '\n';
    if (!(max_intermediate < 1e-5 && max_expert < 3e-4 && max_residual < 3e-4) || !stats.cuda_hits || !stats.cpu_misses) {
        throw std::runtime_error("layer 0 parity or mixed CPU/RTX expert check failed");
    }
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
