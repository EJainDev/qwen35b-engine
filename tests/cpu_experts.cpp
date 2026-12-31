#include "../src/cpu_experts.hpp"
#include "../src/expert_pack.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <set>
#include <string_view>

using namespace qwen35b;

int main(int argc, char ** argv) try {
    const bool check_pack = argc == 5 && std::string_view(argv[3]) == "--mmap-pack";
    if (argc != 3 && !check_pack) {
        std::cerr << "usage: cpu-experts MODEL THREADS [--mmap-pack PATH]\n";
        return 2;
    }
    const ModelArchive model(argv[1], true);
    auto pack = check_pack ? ExpertPack::open(model, argv[4]) : nullptr;
    if (check_pack && !pack) {
        throw std::runtime_error("CPU expert pack could not be opened for this model");
    }
    const auto load = [&](ExpertKey key) {
        auto weights = ExpertWeights::from_model(model, key);
        if (pack) {
            const auto expected = weights;
            pack->redirect(key, weights);
            const auto & [gate, up, down] = weights.projections;
            if (gate.bytes.data() + gate.bytes.size() != up.bytes.data() ||
                    up.bytes.data() + up.bytes.size() != down.bytes.data()) {
                throw std::runtime_error("expert pack projections are not adjacent");
            }
            for (unsigned i = 0; i < weights.projections.size(); ++i) {
                if (!std::ranges::equal(weights.projections[i].bytes, expected.projections[i].bytes)) {
                    throw std::runtime_error("expert pack bytes differ from the original archive");
                }
            }
        }
        return weights;
    };
    CpuExperts cpu(std::stoul(argv[2]));
    std::mt19937 rng(49);
    std::normal_distribution<float> normal;
    std::vector<float> input(model.integer("qwen4exp.embedding_length"));
    std::ranges::generate(input, [&] { return normal(rng); });
    std::array<std::vector<ExpertWeights>, 40> trunk;
    std::set<std::array<Encoding, 3>> layouts;
    double max_error = 0;
    for (unsigned layer = 0; layer <= trunk.size() + 1; ++layer) {
        std::vector<ExpertWeights> weights;
        if (layer <= trunk.size()) {
            for (unsigned i = 0; i < 8; ++i) {
                weights.push_back(load({layer, i * 17}));
            }
        } else {
            weights.push_back(load({0, ExpertKey::shared}));
        }
        const auto & [gate, up, down] = weights.front().projections;
        if (layouts.insert({gate.encoding, up.encoding, down.encoding}).second) {
            const auto actual = cpu.execute(weights, input);
            double error = 0, squared_reference = 0;
            for (std::size_t i = 0; i < weights.size(); ++i) {
                const auto expected = reference_expert(weights[i], input);
                for (std::size_t j = 0; j < input.size(); ++j) {
                    const double difference = actual[i * input.size() + j] - expected[j];
                    error += difference * difference;
                    squared_reference += double(expected[j]) * expected[j];
                }
            }
            const auto relative_error = std::sqrt(error / squared_reference);
            if (!std::isfinite(relative_error) || relative_error >= 2.0e-4) {
                throw std::runtime_error("CPU expert output differs from the float reference");
            }
            max_error = std::max(max_error, relative_error);
        }
        if (layer < trunk.size()) {
            trunk[layer] = std::move(weights);
        }
    }
    if (pack) {
        std::cout << "Verified byte-identical adjacent projection ranges for the sampled experts\n";
    }
    std::cout << "maximum relative RMS " << max_error << " across " << layouts.size() << " layouts\n";
    for (std::size_t count : {1, 2, 3, 8}) {
        const auto pass = [&] {
            for (const auto & experts : trunk) {
                cpu.execute(std::span(experts).first(count), input);
            }
        };
        pass();
        std::array<double, 7> timings;
        for (auto & time : timings) {
            const auto start = std::chrono::steady_clock::now();
            pass();
            time = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        }
        std::ranges::sort(timings);
        std::cout << count << " misses per layer over " << trunk.size() << " layers, median " << timings[3]
                  << " ms, min " << timings.front() << " ms\n";
    }
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
