#pragma once

#include "qwen35b/expert_executor.hpp"
#include "cpu_workers.hpp"

namespace qwen35b {

class CpuExperts {
public:
    explicit CpuExperts(std::size_t threads = 12);
    ~CpuExperts();
    CpuWorkers & workers() { return workers_; }
    void execute_into(std::span<const ExpertWeights * const> experts, std::span<const float> input, std::span<float> output);
    std::vector<float> execute(std::span<const ExpertWeights> experts, std::span<const float> input);
    void execute_grouped_into(std::span<const ExpertWeights * const> experts, std::span<const std::size_t> offsets,
            std::span<const std::uint16_t> input_rows, std::span<const float> inputs, std::size_t width,
            std::span<float> output);
    std::vector<float> execute_grouped(std::span<const ExpertWeights> experts, std::span<const std::size_t> offsets,
            std::span<const std::uint16_t> input_rows, std::span<const float> inputs, std::size_t width);

private:
    struct Scratch;
    std::unique_ptr<Scratch> scratch_;
    CpuWorkers workers_;
};

}
