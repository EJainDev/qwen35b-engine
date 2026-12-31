#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace qwen35b {

class CausalFilter {
public:
    CausalFilter(std::size_t channels, std::size_t kernel, std::size_t dilation);
    std::size_t storage_bytes() const { return history_.capacity() * sizeof(float); }
    std::vector<float> advance(std::span<const float> input, std::span<const float> coefficients);
    void advance(std::span<const float> input, std::span<const float> coefficients, std::span<float> output);
private:
    std::size_t channels_;
    std::size_t kernel_;
    std::size_t dilation_;
    std::size_t position_ = 0;
    std::vector<float> history_;
};

class DeltaMemory {
public:
    DeltaMemory(std::size_t key_heads, std::size_t value_heads, std::size_t head_width);
    std::vector<float> advance(std::span<float> qkv, std::span<const float> decay,
            std::span<const float> beta, float epsilon);
private:
    std::size_t key_heads_;
    std::size_t value_heads_;
    std::size_t width_;
    std::vector<float> memory_;
};

inline constexpr float token_epsilon = 1.0e-6f;
float sigmoid(float value);
float silu(float value);
float softplus(float value);

}
