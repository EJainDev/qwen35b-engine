#include "../src/cpu_experts.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>

using namespace qwen35b;

namespace {
constexpr std::array encodings{Encoding::q8_0, Encoding::iq3_xxs, Encoding::iq3_s,
        Encoding::iq4_xs, Encoding::q4_k};

ExpertWeights make_expert(Encoding encoding, std::size_t width, std::size_t hidden, std::uint32_t seed,
        std::vector<std::vector<std::uint8_t>> & owned) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<unsigned> byte(0, 255);
    std::uniform_real_distribution<float> scale(.004f, .02f);
    ExpertWeights expert{};
    for (unsigned p = 0; p < 3; ++p) {
        auto & tensor = expert.projections[p];
        tensor.encoding = encoding;
        tensor.axes = {p == 2 ? hidden : width, p == 2 ? width : hidden};
        std::vector<std::uint8_t> data(row_size(encoding, tensor.columns()) * tensor.rows());
        for (auto & b : data) b = static_cast<std::uint8_t>(byte(rng));
        const auto blocks = tensor.columns() / 256;
        for (std::size_t row = 0; row < tensor.rows(); ++row) {
            auto * r = data.data() + row * row_size(encoding, tensor.columns());
            if (encoding == Encoding::q8_0) {
                for (std::size_t i = 0; i < tensor.columns() / 32; ++i) {
                    auto h = half_bits(scale(rng));
                    std::copy_n(reinterpret_cast<const std::uint8_t *>(&h), 2, r + i * 34);
                }
            } else {
                for (std::size_t i = 0; i < blocks; ++i) {
                    auto * block = r + i * layout(encoding).bytes;
                    auto h = half_bits(scale(rng));
                    std::copy_n(reinterpret_cast<const std::uint8_t *>(&h), 2, block);
                    if (encoding == Encoding::q4_k) {
                        h = half_bits(.005f);
                        std::copy_n(reinterpret_cast<const std::uint8_t *>(&h), 2, block + 2);
                    }
                }
            }
        }
        owned.push_back(std::move(data));
        tensor.bytes = owned.back();
    }
    return expert;
}

void compare(const std::vector<float> & got, const std::vector<float> & expected) {
    if (got.size() != expected.size()) throw std::runtime_error("output size mismatch");
    for (std::size_t i = 0; i < got.size(); ++i)
        if (!std::isfinite(got[i]) || std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(expected[i]))
            throw std::runtime_error("grouped output differs from execute");
}

std::uint64_t hash(const std::vector<float> & values, std::uint64_t h = 1469598103934665603ULL) {
    for (auto v : values) {
        const auto x = std::bit_cast<std::uint32_t>(v);
        for (int i = 0; i < 4; ++i) {
            h ^= (x >> (8 * i)) & 255;
            h *= 1099511628211ULL;
        }
    }
    return h;
}

double median(std::array<double, 15> x) {
    std::ranges::sort(x);
    return x[7];
}
}

int main(int argc, char ** argv) try {
    const bool bench = argc == 2 && std::string_view(argv[1]) == "--bench";
    if (argc > 1 && !bench) throw std::runtime_error("usage: cpu-decode [--bench]");
    CpuExperts cpu(12);
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> input_dist(-.7f, .7f);
    std::uint64_t digest = 1469598103934665603ULL;
    for (auto enc : encodings) {
        std::vector<ExpertWeights> experts;
        std::vector<std::vector<std::uint8_t>> owned;
        for (unsigned i = 0; i < 3; ++i) experts.push_back(make_expert(enc, 256, 256, 100 + i, owned));
        std::vector<float> inputs(6 * 256);
        for (auto & x : inputs) x = input_dist(rng);
        const std::array<std::uint16_t, 6> routes{5, 0, 3, 2, 1, 4};
        for (std::size_t rows = 0; rows <= 4; ++rows) {
            std::array<std::size_t, 4> ends{0, rows, rows + 1, rows + 2};
            std::vector<std::uint16_t> selected(routes.begin(), routes.begin() + rows + 2);
            auto grouped = cpu.execute_grouped(experts, ends, selected, inputs, 256);
            std::vector<float> expected;
            for (std::size_t e = 0; e < experts.size(); ++e) {
                for (auto i = ends[e]; i < ends[e + 1]; ++i) {
                    auto one = cpu.execute(std::span(experts).subspan(e, 1),
                            std::span(inputs).subspan(std::size_t(selected[i]) * 256, 256));
                    expected.insert(expected.end(), one.begin(), one.end());
                }
            }
            compare(grouped, expected);
            digest = hash(grouped, digest);
        }
    }
    std::cout << "CPU grouped decode exactness passed for 5 encodings, 0-4 routes per expert\n";
    if (!bench) return 0;

    constexpr std::size_t width = 2048, hidden = 512;
    std::vector<ExpertWeights> experts;
    std::vector<std::vector<std::uint8_t>> owned;
    for (unsigned i = 0; i < 12; ++i) {
        const auto encoding = i % 2 ? Encoding::iq3_s : Encoding::iq3_xxs;
        experts.push_back(make_expert(encoding, width, hidden, 701 + i, owned));
    }
    std::vector<float> all_inputs(4 * width);
    for (auto & x : all_inputs) x = input_dist(rng);
    // Synthetic misses only. Include fully disjoint routes as a control.
    const auto measure = [&](std::size_t rows, std::size_t shared) {
        const std::span<const float> inputs(all_inputs.data(), rows * width);
        std::vector<std::size_t> offsets{0};
        std::vector<std::uint16_t> indices;
        for (std::size_t e = 0; e < shared; ++e) {
            for (std::size_t i = 0; i < rows; ++i) indices.push_back(i);
            offsets.push_back(indices.size());
        }
        for (std::size_t i = 0; i < rows * (3 - shared); ++i) {
            indices.push_back(i % rows);
            offsets.push_back(indices.size());
        }
        const auto used_experts = offsets.size() - 1;
        auto grouped_fn = [&] {
            if (rows == 1) return cpu.execute(std::span(experts).first(used_experts), inputs);
            return cpu.execute_grouped(std::span(experts).first(used_experts), offsets, indices, inputs, width);
        };
        auto isolated_fn = [&] {
            std::vector<float> out;
            for (std::size_t e = 0; e < used_experts; ++e) {
                for (auto i = offsets[e]; i < offsets[e + 1]; ++i) {
                    auto v = cpu.execute(std::span(experts).subspan(e, 1),
                            inputs.subspan(std::size_t(indices[i]) * width, width));
                    out.insert(out.end(), v.begin(), v.end());
                }
            }
            return out;
        };
        auto grouped = grouped_fn(), isolated = isolated_fn();
        compare(grouped, isolated);
        digest = hash(grouped, digest);
        std::array<double, 15> gt{}, it{};
        for (std::size_t rep = 0; rep < gt.size(); ++rep) {
            auto t = std::chrono::steady_clock::now();
            grouped_fn();
            gt[rep] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
            t = std::chrono::steady_clock::now();
            isolated_fn();
            it[rep] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        }
        std::cout << rows << " rows, " << used_experts << " experts, shared=" << (rows > 1 ? shared : 0)
                  << ", batch median " << median(gt) << " ms, isolated median " << median(it) << " ms\n";
    };
    measure(1, 0);
    for (std::size_t rows = 2; rows <= 4; ++rows)
        for (std::size_t shared = 0; shared <= 2; ++shared)
            measure(rows, shared);
    std::cout << "output hash " << std::hex << digest << '\n';
} catch (const std::exception & error) { std::cerr << error.what() << '\n'; return 1; }
