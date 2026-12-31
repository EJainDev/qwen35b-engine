#include "qwen35b/recurrent_state.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace qwen35b {

float sigmoid(float value) {
    const float ratio = std::exp(-std::abs(value));
    return value >= 0 ? 1.0f / (1.0f + ratio) : ratio / (1.0f + ratio);
}

float silu(float value) { return value * sigmoid(value); }
float softplus(float value) { return std::max(value, 0.0f) + std::log1p(std::exp(-std::abs(value))); }

CausalFilter::CausalFilter(std::size_t channels, std::size_t kernel, std::size_t dilation) :
    channels_(channels), kernel_(kernel), dilation_(dilation) {
    if (channels == 0 || kernel == 0 || dilation == 0) {
        throw std::invalid_argument("invalid causal convolution dimensions");
    }
    history_.resize(((kernel - 1) * dilation + 1) * channels);
}

std::vector<float> CausalFilter::advance(std::span<const float> input, std::span<const float> coefficients) {
    std::vector<float> output(channels_);
    advance(input, coefficients, output);
    return output;
}

void CausalFilter::advance(std::span<const float> input, std::span<const float> coefficients, std::span<float> output) {
    if (input.size() != channels_ || coefficients.size() != kernel_ * channels_ || output.size() != channels_) {
        throw std::invalid_argument("causal convolution shape mismatch");
    }
    const auto slots = history_.size() / channels_;
    const auto current = position_ % slots;
    std::ranges::copy(input, history_.begin() + current * channels_);
    std::ranges::fill(output, 0.0f);
    for (std::size_t tap = 0; tap < kernel_; ++tap) {
        const auto age = (kernel_ - 1 - tap) * dilation_;
        if (age > position_) {
            continue;
        }
        const auto offset = ((current + slots - age) % slots) * channels_;
        for (std::size_t channel = 0; channel < channels_; ++channel) {
            output[channel] += coefficients[channel * kernel_ + tap] * history_[offset + channel];
        }
    }
    ++position_;
}

DeltaMemory::DeltaMemory(std::size_t key_heads, std::size_t value_heads, std::size_t head_width) :
    key_heads_(key_heads), value_heads_(value_heads), width_(head_width),
    memory_(value_heads * head_width * head_width) {
    if (!key_heads || !width_ || !value_heads || value_heads % key_heads) {
        throw std::invalid_argument("invalid recurrent head dimensions");
    }
}

std::vector<float> DeltaMemory::advance(std::span<float> qkv, std::span<const float> decay,
        std::span<const float> beta, float epsilon) {
    const auto group_width = key_heads_ * width_;
    if (qkv.size() != (2 * key_heads_ + value_heads_) * width_ ||
            decay.size() != value_heads_ || beta.size() != value_heads_) {
        throw std::invalid_argument("recurrent projection shape mismatch");
    }
    for (std::size_t offset = 0; offset < 2 * group_width; offset += width_) {
        auto head = qkv.subspan(offset, width_);
        const auto scale = 1.0f / std::sqrt(std::inner_product(head.begin(), head.end(), head.begin(), epsilon));
        for (float & value : head) {
            value *= scale;
        }
    }
    const float scale = 1.0f / std::sqrt(float(width_));
    std::vector<float> output(value_heads_ * width_);
    for (std::size_t h = 0; h < value_heads_; ++h) {
        const auto start = (h % key_heads_) * width_;
        const auto query = qkv.subspan(start, width_);
        const auto key = qkv.subspan(group_width + start, width_);
        const auto value = qkv.subspan(2 * group_width + h * width_, width_);
        for (std::size_t dim = 0; dim < width_; ++dim) {
            auto row = std::span(memory_).subspan((h * width_ + dim) * width_, width_);
            float prediction = 0;
            for (std::size_t col = 0; col < width_; ++col) {
                row[col] *= decay[h];
                prediction += row[col] * key[col];
            }
            const float correction = beta[h] * (value[dim] - prediction);
            float response = 0;
            for (std::size_t col = 0; col < width_; ++col) {
                row[col] += correction * key[col];
                response += row[col] * query[col];
            }
            output[h * width_ + dim] = response * scale;
        }
    }
    return output;
}

}
