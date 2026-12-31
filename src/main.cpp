#include "qwen35b/expert_executor.hpp"
#include "qwen35b/text_inference.hpp"
#include "qwen35b/byte_pair_text.hpp"
#include "local_service.hpp"
#include "decode_profile.hpp"
#include "expert_pack.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string_view>

namespace {
using namespace qwen35b;

void require(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

double relative_error(std::span<const float> expected, std::span<const float> actual) {
    require(expected.size() == actual.size(), "wrong result shape");
    double squared_error = 0;
    double squared_reference = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const double difference = double(expected[i]) - actual[i];
        squared_error += difference * difference;
        squared_reference += double(expected[i]) * expected[i];
    }
    return std::sqrt(squared_error / std::max(1.0e-30, squared_reference));
}

void check_cuda_tail() {
    constexpr std::size_t width = 257;
    RtxDevice device;

    std::array<float, 2 * width> routes{};
    routes[0] = 4.0f;
    routes[width - 1] = 8.0f;
    routes.back() = -2.0f;
    const std::array coefficients{0.5f, -0.25f};
    std::vector<float> expected(width);
    expected[0] = 2.0f;
    expected.back() = 4.5f;
    require(device.merge(routes, coefficients, width) == expected, "CUDA route merge lost a partial block");

    std::array<float, width> gate{}, up{}, down{};
    gate.back() = -1.0f;
    up.back() = 3.0f;
    down.back() = 2.0f;
    const auto matrix = [](std::span<const float> weights, std::size_t columns, std::size_t rows) {
        return TensorView{Encoding::f32, {columns, rows},
                {reinterpret_cast<const std::uint8_t *>(weights.data()), weights.size_bytes()}};
    };
    const auto result = device.gated_linear(matrix(gate, 1, width), matrix(up, 1, width), matrix(down, width, 1),
            std::array{2.0f});
    const float expected_activation = -24.0f / (1.0f + std::exp(2.0f));
    require(result.size() == 1 && std::abs(result[0] - expected_activation) < 1.0e-5f,
            "CUDA expert activation lost a partial block");
    std::cout << "CUDA SIMT activation and route merge passed at width 257\n";
}

void check_experts(const ModelArchive & model, std::size_t width) {
    ExpertExecutor executor(model, ExpertExecutor::capacity, true);
    std::cout << "CUDA expert cache on " << executor.device_name() << "\nCPU routed expert fallback" << std::endl;
    std::vector<float> input(width);
    for (std::size_t i = 0; i < width; ++i) {
        input[i] = 0.1f * std::sin(float(i) * 0.017f);
    }
    auto run = [&](std::span<const ExpertRoute> routes, bool admit = true) {
        std::vector<float> expected(width);
        for (const auto & route : routes) {
            const auto values = reference_expert(ExpertWeights::from_model(model, route.key), input);
            for (std::size_t i = 0; i < width; ++i) {
                expected[i] += route.coefficient * values[i];
            }
        }
        const auto actual = executor.execute(routes, input, admit);
        const double error = relative_error(expected, actual);
        require(error < 2.0e-4, "expert result differs from CPU reference");
        return error;
    };
    const std::array first{ExpertRoute{{0, 2}, 0.75f}, ExpertRoute{{0, 17}, 0.25f}};
    const double cold = run(first);
    require(executor.stats().cpu_misses == 2 && executor.stats().cuda_hits == 0, "unexpected cold routing");
    const double warm = run(first);
    require(executor.stats().cpu_misses == 2 && executor.stats().cuda_hits == 2, "unexpected warm routing");
    const std::array mixed{ExpertRoute{{0, 17}, 0.2f}, ExpertRoute{{0, 37}, 0.5f}, ExpertRoute{{0, 17}, 0.3f}};
    const double combined = run(mixed, false);
    require(executor.stats().cpu_misses == 3 && executor.stats().cuda_hits == 4, "unexpected mixed routing");
    const std::array draft{ExpertRoute{{40, 5}, 1.0f}};
    const double draft_cold = run(draft);
    const double draft_warm = run(draft);
    const auto counts = executor.stats();
    require(counts.cpu_misses == 4 && counts.cuda_hits == 5 && counts.resident_bytes <= ExpertExecutor::capacity,
            "MTP layer expert routing or cache limit mismatch");
    const auto & eh = model.tensor("blk.40.nextn.eh_proj.weight");
    std::vector<float> draft_input(input);
    draft_input.insert(draft_input.end(), input.begin(), input.end());
    const double draft_projection = relative_error(executor.linear(eh, draft_input), executor.draft_projection(eh, draft_input));
    require(draft_projection < 1.0e-3, "CUTLASS MTP projection differs from packed reference");

    const auto bytes = ExpertWeights::from_model(model, first.front().key).bytes();
    ExpertExecutor small_cache(model, bytes, true);
    static_cast<void>(small_cache.execute(std::span(first).first(1), input));
    static_cast<void>(small_cache.execute(std::span(first).last(1), input));
    static_cast<void>(small_cache.execute(std::span(first).first(1), input));
    require(small_cache.stats().evictions == 2 && small_cache.stats().cpu_misses == 3 &&
            small_cache.stats().resident_bytes == bytes, "one-expert cache failed LRU eviction");
    std::cout << "Relative RMS error (cold, warm, mixed, draft cold, draft warm) "
              << cold << ' ' << warm << ' ' << combined << ' ' << draft_cold << ' ' << draft_warm << '\n'
              << "Routing: " << counts.cuda_hits << " CUDA hits, " << counts.cpu_misses << " CPU misses, "
              << counts.resident_bytes << " cached bytes; two forced evictions passed\n"
              << "MTP projection relative RMS error " << draft_projection << '\n';
}

template<typename T = std::uint32_t>
T unsigned_argument(std::string_view text) {
    T value = 0;
    const auto [end, status] = std::from_chars(text.begin(), text.end(), value);
    if (status != std::errc{} || end != text.end()) {
        throw std::invalid_argument("invalid unsigned integer argument");
    }
    return value;
}

void benchmark(const ModelArchive & model, const Engram & engram, std::string_view prompt,
        unsigned limit, unsigned repeats, Sampling sampling, unsigned count) {
    using Clock = std::chrono::steady_clock;
    require(limit > 1 && repeats > 0, "benchmark needs at least two generated tokens and one request");
    const BytePairText tokenizer(model);
    auto ids = tokenizer.encode(prompt);
    require(count <= ids.size(), "fixture has fewer tokens than requested");
    if (count) ids.resize(count);
    const bool mtp = sampling.draft_depth != 0;
    const auto * history_setting = std::getenv("QWEN35B_BENCHMARK_HISTORY");
    const auto synthetic_history = history_setting ? unsigned_argument(history_setting) : 0;
    std::cout << "Benchmark concurrency 1, temperature " << sampling.temperature << ", k " << sampling.top_k << ", p " << sampling.top_p << ", seed " << sampling.seed << ", MTP " << (sampling.adaptive ? "auto (initial 2)" : std::to_string(sampling.draft_depth)) << ", NVFP4 KV, initial context "
              << synthetic_history + ids.size() << ", synthetic history " << synthetic_history
              << ", requested generation " << limit << ", prompt IDs";
    constexpr std::size_t displayed_ids = 64;
    for (std::size_t i = 0; i < std::min(displayed_ids, ids.size()); ++i) {
        std::cout << ' ' << ids[i];
    }
    if (ids.size() > displayed_ids) {
        std::cout << " ... (" << ids.size() - displayed_ids << " more)";
    }
    std::cout << std::endl;
    TextInference inference(model, engram, TextInference::max_context, mtp);
    std::ofstream expert_trace;
    if (const auto * path = std::getenv("QWEN35B_EXPERT_TRACE")) {
        expert_trace.open(path);
        require(expert_trace.is_open(), "could not open benchmark expert trace");
    }
    for (unsigned i = 0; i < repeats; ++i) {
        CompletionTiming timing;
        std::vector<Clock::time_point> arrivals;
        arrivals.reserve(limit);
        timing.generated_token_context = &arrivals;
        timing.generated_token = [](std::uint32_t, void * ctx) {
            static_cast<std::vector<Clock::time_point> *>(ctx)->push_back(Clock::now());
        };
        if (ids.size() >= 4096) {
            timing.prefill_progress = [](std::size_t processed, std::size_t total, double seconds) {
                std::cout << "prefill_tokens " << processed << '/' << total << " elapsed_s " << seconds << std::endl;
            };
        }
        DecodeProfile profile;
        if (expert_trace.is_open()) {
            expert_trace << "request " << i + 1 << '\n';
            profile.expert_trace = &expert_trace;
        }
        if (profile.expert_trace || std::getenv("QWEN35B_DECODE_PROFILE")) {
            timing.profile = &profile;
        }
        const auto start = Clock::now();
        const auto result = inference.complete(ids, limit, sampling, &timing, synthetic_history);
        const auto total = std::chrono::duration<double>(Clock::now() - start).count();
        const double decode = total - timing.first_token_seconds;
        const auto decoded = result.tokens.empty() ? 0 : result.tokens.size() - 1;
        std::vector<double> intervals;
        for (std::size_t j = 1; j < arrivals.size(); ++j) {
            intervals.push_back(std::chrono::duration<double, std::milli>(arrivals[j]-arrivals[j-1]).count());
        }
        std::ranges::sort(intervals);
        if (decoded) std::cout << "itl_ms mean "
                << std::chrono::duration<double, std::milli>(arrivals.back()-arrivals.front()).count()/decoded
                << " median " << intervals[decoded/2] << " p95 " << intervals[(95*decoded-1)/100] << '\n';
        std::cout << "request " << i + 1 << " prefill_s " << timing.prefill_seconds
                  << " prefill_tps " << double(ids.size()) / timing.prefill_seconds << " ttft_s "
                  << timing.first_token_seconds << " decode_s " << decode << " decode_tps " << double(decoded) / decode
                  << " generated " << result.tokens.size() << " final_context " << synthetic_history + ids.size() + decoded
                  << " occupied " << synthetic_history + ids.size() + result.tokens.size()
                  << " mtp_proposed " << result.proposed << " mtp_matched " << result.matched
                  << " rounds " << result.rounds << " tokens_per_round " << double(decoded)/std::max<std::size_t>(1, result.rounds)
                  << " first " << result.first_hits << '/' << result.first_trials
                  << " second_conditional " << result.second_hits << '/' << result.second_trials
                  << " round_ms " << 1000*decode/std::max<std::size_t>(1, result.rounds)
                  << " draft_ms " << result.draft_ms << " verify_ms " << result.verify_ms
                  << " commit_ms " << result.commit_ms << " head_ms " << result.head_ms
                  << "\nresult IDs";
        for (const auto id : result.tokens) {
            std::cout << ' ' << id;
        }
        std::cout << std::endl;
        if (timing.profile) {
            constexpr std::array labels{"cuda_dense", "cuda_head", "cuda_hit_submit_and_wait", "cpu_miss",
                    "intel_staging_inclusive", "cache_admit", "route_merge", "engram", "sparse_attention", "cuda_recurrent",
                    "mtp_input", "mtp_total_inclusive", "intel_kernels_inclusive"};
            static_assert(labels.size() == DecodeProfile::count);
            for (std::size_t phase = 0; phase < labels.size(); ++phase) {
                if (!profile.calls[phase]) {
                    continue;
                }
                std::cout << "profile " << labels[phase] << " ms/token "
                          << profile.seconds[phase] * 1000 / std::max<std::size_t>(1, decoded)
                          << " calls " << profile.calls[phase] << '\n';
            }
            if (profile.verification_layers) {
                std::cout << "profile verification_layers " << profile.verification_layers << " unique_experts_per_layer "
                          << double(profile.unique_experts) / profile.verification_layers << " expert_reuse "
                          << 1.0 - double(profile.unique_experts) / profile.verification_routes << '\n';
            }
            const auto kv_stats = [](const char * phase, const KvCacheStats & stats) {
                if (!stats.hits && !stats.misses) return;
                std::cout << "profile " << phase << "_kv hits " << stats.hits << " misses " << stats.misses
                          << " admissions " << stats.admissions << " evictions " << stats.evictions
                          << " host_bytes " << stats.host_bytes << '\n';
            };
            kv_stats("prefill", profile.prefill_kv);
            kv_stats("decode", profile.decode_kv);
            std::cout << "profile expert_hits " << profile.expert_hits << " expert_misses " << profile.expert_misses
                      << " expert_bytes_admitted " << profile.admitted_bytes << " expert_bytes_resident "
                      << profile.resident_bytes << " expert_evictions_total " << profile.evictions
                      << " expert_bytes_prefetch_queued " << profile.prefetched_bytes << " expert_prefetch_hits "
                      << profile.prefetched_hits << '\n';
            std::cout << "profile predictor_frozen " << profile.predictor_frozen
                      << " predictor_drops " << profile.predictor_drops << " predictor_ready " << profile.predictor_ready
                      << " learned_bytes_queued " << profile.learned_bytes << " learned_hits " << profile.learned_hits
                      << " prefetch_expired " << profile.prefetch_expired << '\n';
            std::cout << "profile scalar_ready_weight_bytes " << profile.hit_bytes
                      << " cpu_weight_bytes " << profile.cpu_weight_bytes << " cpu_return_bytes " << profile.activation_bytes
                      << " demand_submitted " << profile.demand_submitted << " demand_used " << profile.demand_used
                      << " demand_late " << profile.demand_late << " demand_requested_bytes " << profile.demand_bytes
                      << " demand_submit_us " << profile.demand_ready_us << " demand_host_wait_us " << profile.demand_wait_us
                      << " estimated_join_saved_us " << profile.estimated_saved_us << '\n';
            std::cout << std::flush;
        }
    }
}
}

int main(int argc, char ** argv) try {
    const std::string_view command = argc > 1 ? argv[1] : "";
    if (command == "pack-experts" && argc == 4) {
        const ModelArchive model(argv[2]);
        const auto bytes = ExpertPack::build(model, argv[3]);
        std::cout << "Expert SSD export ready with " << bytes << " bytes at " << argv[3] << '\n';
        return 0;
    }
    const bool generate = command == "tokens";
    const bool serve = command == "serve";
    const bool measure = command == "benchmark";
    if ((generate && argc < 7) || (serve && argc != 6) || (measure && argc < 8) ||
            (!generate && !serve && !measure && (argc != 5 || (command != "inspect" && command != "check-gpu")))) {
        std::cerr << "usage: qwen35b {inspect|check-gpu} MODEL ENGRAM PROJECTOR\n"
                  << "       qwen35b tokens MODEL ENGRAM PROJECTOR LIMIT TOKEN...\n"
                  << "       qwen35b benchmark MODEL ENGRAM PROJECTOR LIMIT REPEATS {PROMPT|--prompt-file PATH}\n"
                  << "       qwen35b pack-experts MODEL OUTPUT\n"
                  << "       qwen35b serve MODEL ENGRAM PROJECTOR PORT\n";
        return 2;
    }
    const unsigned port = serve ? unsigned_argument(argv[5]) : 0;
    if (serve && (!port || port > 65535)) throw std::invalid_argument("listen port is out of range");
    const ModelArchive model(argv[2], false, serve);
    const ModelArchive engram_file(argv[3], true);
    const ModelArchive projector(argv[4], true);
    require(model.string("general.architecture") == "qwen4exp", "expected a Qwen4 model");
    require(model.integer("qwen4exp.block_count") == 41 && model.integer("qwen4exp.nextn_predict_layers") == 1,
            "expected the Qwen4 35B-A3B trunk and embedded draft layer");
    const auto width = model.integer("qwen4exp.embedding_length");
    const Engram engram(model, engram_file);
    const auto read = engram.lookup(std::array<std::uint32_t, 3>{124, 653, 3841});
    for (float value : read) {
        require(std::isfinite(value), "non-finite Engram data");
    }
    std::cout << "Loaded " << model.tensors().size() << " model tensor descriptors and "
              << projector.tensors().size() << " projector tensor descriptors. Read " << read.size()
              << " SSD-backed Engram values.\n";
    if (command == "check-gpu") {
        const BytePairText tokenizer(model);
        const std::string sample_text = "Hello, 世界! 123\n";
        require(tokenizer.decode(tokenizer.encode(sample_text)) == sample_text, "Qwen tokenizer round trip failed");
        check_cuda_tail();
        check_experts(model, width);
    } else if (serve) {
        serve_local(model, engram, projector, port);
    } else if (measure) {
        std::string prompt;
        const auto * flag = std::getenv("QWEN35B_BENCHMARK_MTP");
        Sampling settings{0, 20, 0.95f, 0, flag && std::string_view(flag) == "1" ? 2u : 0u};
        unsigned count = 0;

        for (int i = 7; i < argc; ++i) {
            const std::string_view key(argv[i]);
            if (key == "--decode-profile") { setenv("QWEN35B_DECODE_PROFILE", "1", 1); continue; }
            if (key == "--arena-stats") { setenv("QWEN35B_ARENA_STATS", "1", 1); continue; }
            if (!key.starts_with("--")) {
                require(prompt.empty(), "multiple prompts");
                prompt = key;
                continue;
            }
            require(++i < argc, "missing benchmark option value");
            const std::string_view value(argv[i]);
            if (key == "--prompt-file") {
                require(prompt.empty(), "multiple prompts");
                std::ifstream file(argv[i], std::ios::binary);
                require(file.is_open(), "could not open benchmark prompt file");
                prompt.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
                require(!file.bad(), "could not read benchmark prompt file");
            } else if (key == "--draft-depth") {
                settings.adaptive = value == "auto";
                settings.draft_depth = settings.adaptive ? 2 : unsigned_argument(value);
                require(settings.draft_depth <= 2, "invalid draft depth");
            } else if (key == "--prompt-tokens") count = unsigned_argument(value);
            else if (key == "--top-k") settings.top_k = unsigned_argument(value);
            else if (key == "--seed") settings.seed = unsigned_argument<std::uint64_t>(value);
            else if (key == "--top-p" || key == "--temperature") {
                auto & dest = key == "--top-p" ? settings.top_p : settings.temperature;
                auto parsed = std::from_chars(value.data(), value.data()+value.size(), dest);
                require(parsed.ec == std::errc{} && parsed.ptr == value.data()+value.size(), "invalid sampling option");
            } else throw std::invalid_argument("unknown benchmark option");
        }
        benchmark(model, engram, prompt, unsigned_argument(argv[5]), unsigned_argument(argv[6]), settings, count);
    } else if (generate) {
        std::vector<std::uint32_t> prompt;
        for (int i = 6; i < argc; ++i) {
            prompt.push_back(unsigned_argument(argv[i]));
        }
        std::cout << "Running Qwen4 text inference with NVFP4 attention\n" << std::flush;
        TextInference inference(model, engram);
        const auto result = inference.complete(prompt, unsigned_argument(argv[5]), Sampling{0, 20, 0.95f, 0});
        for (const auto token : result.tokens) {
            std::cout << token << ' ';
        }
        std::cout << "\nMTP proposed " << result.proposed << ", matched " << result.matched << '\n';
    }
    return 0;
} catch (const std::exception & error) {
    std::cerr << "qwen35b: " << error.what() << '\n';
    return 1;
}
