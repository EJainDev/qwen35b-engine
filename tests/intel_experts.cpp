#include "qwen35b/expert_executor.hpp"
#include "../src/decode_profile.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <set>

using namespace qwen35b;

int main(int argc, char ** argv) try {
    if (argc != 2) {
        std::cerr << "usage: intel-experts MODEL\n";
        return 2;
    }
    ModelArchive model(argv[1], true);
    IntelDevice intel;
    std::cout << intel.name() << '\n';
    std::set<std::array<Encoding, 3>> layouts;
    std::mt19937 rng(49);
    std::normal_distribution<float> normal;
    double max_error = 0;

    for (const auto & [name, gate] : model.tensors()) {
        if (!name.ends_with(".ffn_gate_exps.weight")) {
            continue;
        }
        auto prefix = name.substr(0, name.size() - std::string_view("gate_exps.weight").size());
        const auto & up = model.tensor(prefix + "up_exps.weight");
        const auto & down = model.tensor(prefix + "down_exps.weight");
        const std::array encodings{gate.encoding, up.encoding, down.encoding};
        if (!layouts.insert(encodings).second) {
            continue;
        }
        std::array<ExpertWeights, 8> weights;
        for (std::size_t i = 0; i < weights.size(); ++i) {
            const auto id = i * 17;
            weights[i] = ExpertWeights{{gate.slice(id), up.slice(id), down.slice(id)}};
        }
        std::vector<float> input(gate.columns());
        std::ranges::generate(input, [&] { return normal(rng); });
        std::cout << prefix << " w " << gate.columns() << " hidden " << gate.rows() << " types "
                  << unsigned(gate.encoding) << '/' << unsigned(up.encoding) << '/' << unsigned(down.encoding) << '\n';

        const auto observed = intel.execute_batch(weights, input);
        double squared = 0, reference_squared = 0;
        for (std::size_t i = 0; i < weights.size(); ++i) {
            const auto expected = reference_expert(weights[i], input);
            for (std::size_t j = 0; j < input.size(); ++j) {
                const double difference = observed[i * input.size() + j] - expected[j];
                squared += difference * difference;
                reference_squared += double(expected[j]) * expected[j];
            }
        }
        const double relative_rms = std::sqrt(squared / reference_squared);
        if (!std::isfinite(relative_rms)) {
            throw std::runtime_error("nonfinite expert output");
        }
        max_error = std::max(max_error, relative_rms);

        for (std::size_t batch : {1, 3, 8}) {
            const auto group = std::span(weights).first(batch);
            for (int i = 0; i < 3; ++i) {
                intel.execute_batch(group, input);
            }
            constexpr int repeats = 16;
            DecodeProfile profile;
            const DecodeProfileSession session(&profile);
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < repeats; ++i) {
                intel.execute_batch(group, input);
            }
            const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            const auto kernel = profile.seconds[static_cast<std::size_t>(DecodePhase::intel_kernels)];
            const auto staging = profile.seconds[static_cast<std::size_t>(DecodePhase::intel_staging)];
            std::cout << std::setprecision(7) << "batch " << batch << " kernel_us " << kernel * 1e6 / repeats
                      << " wall_us " << elapsed * 1e6 / repeats << " staging_us " << staging * 1e6 / repeats
                      << " relative_rms " << relative_rms << '\n';
        }
    }
    if (layouts.empty()) {
        throw std::runtime_error("no experts in benchmark model");
    }
    std::cout << "maximum relative RMS " << max_error << '\n';
    return 0;
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
