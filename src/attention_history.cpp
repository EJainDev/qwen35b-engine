#include "qwen35b/attention_history.hpp"

#include "nvfp4.hpp"
#include <cstring>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace qwen35b {
namespace {
float dot(std::span<const float> a, std::span<const float> b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0f);
}

std::array<float, 2> rotary_pair(unsigned i, unsigned dimensions, RotaryPosition position, float base) {
    // Qwen4's [11, 11, 10, 0] sections interleave time, height and width.
    const float angle = float(position[i % 3]) * std::pow(base, -2.0f * float(i) / float(dimensions));
    return {std::cos(angle), std::sin(angle)};
}

void rotate_pair(float & first, float & second, std::array<float, 2> pair) {
    const auto [cosine, sine] = pair;
    const float value = first;
    first = value * cosine - second * sine;
    second = value * sine + second * cosine;
}
}

PackedRows::PackedRows(std::size_t width, std::size_t limit, Format format, std::size_t head_width) :
    format_(format), head_width_(std::min(width, head_width)), width_(width), limit_(limit) {
    if (!width || (format == Format::nvfp4 && (!head_width_ || head_width_ % 16 || width % head_width_))) {
        throw std::invalid_argument("invalid cache head width");
    }
    stride_ = format == Format::nvfp4 ? width / head_width_ * head_bytes(head_width_) :
            width;
    if (!limit || limit > std::numeric_limits<std::size_t>::max() / stride_) {
        throw std::invalid_argument("invalid attention cache capacity");
    }
}

void PackedRows::append(std::span<const float> values) {
    if (values.size() != width_ || rows() >= limit_) {
        throw std::out_of_range("attention cache row width or sequence limit");
    }
    const auto offset = storage_.size();
    storage_.resize(offset + stride_);
    try {
        if (format_ == Format::fp8) {
            for (std::size_t i = 0; i < width_; ++i) {
                if (!std::isfinite(values[i])) throw std::invalid_argument("nonfinite FP8 index");
                storage_[offset + i] = __nv_fp8_e4m3(values[i]).__x;
            }
            return;
        }
        auto * dst = storage_.data() + offset;
        for (std::size_t h = 0; h < width_; h += head_width_, dst += head_bytes(head_width_)) {
            const auto head = values.subspan(h, head_width_);
            float peak = 0;
            for (float x : head) {
                if (!std::isfinite(x)) throw std::invalid_argument("nonfinite KV entry");
                peak = std::max(peak, std::abs(x));
            }
            const float global = nvfp4::multiplier(peak);
            std::memcpy(dst, &global, sizeof(global));
            auto * scales = dst + sizeof(global);
            auto * codes = scales + head_width_ / 16;
            for (std::size_t i = 0; i < head_width_; i += 16) {
                float local = 0;
                for (float x : head.subspan(i, 16)) local = std::max(local, std::abs(x));
                const auto factor = nvfp4::block_scale(local, global);
                scales[i / 16] = factor.__x;
                const float scale = global * float(factor);
                for (auto j = i; j < i + 16; j += 2) {
                    codes[j / 2] = nvfp4::encode(head[j], scale) | (nvfp4::encode(head[j + 1], scale) << 4);
                }
            }
        }
    } catch (...) {
        storage_.resize(offset);
        throw;
    }
}

void PackedRows::read(std::size_t row, std::span<float> output) const {
    if (row >= rows() || output.size() != width_) {
        throw std::out_of_range("attention cache row");
    }
    const auto bytes = std::span(storage_).subspan(row * stride_, stride_);
    if (format_ == Format::fp8) {
        for (std::size_t i = 0; i < width_; ++i) {
            __nv_fp8_e4m3 x;
            x.__x = bytes[i];
            output[i] = float(x);
        }
        return;
    }
    const auto * src = bytes.data();
    for (std::size_t h = 0; h < width_; h += head_width_, src += head_bytes(head_width_)) {
        float global;
        std::memcpy(&global, src, sizeof(global));
        for (unsigned j = 0; j < head_width_; ++j) {
            output[h + j] = nvfp4::decode(src + sizeof(global), head_width_, j, global);
        }
    }
}

void PackedRows::truncate(std::size_t count) {
    if (count > rows()) {
        throw std::out_of_range("cannot extend attention cache by truncation");
    }
    storage_.resize(count * stride_);
}

void rms_normalize(std::span<float> values, std::span<const float> gain, float epsilon) {
    if (values.empty() || (!gain.empty() && values.size() != gain.size())) {
        throw std::invalid_argument("RMS normalization width mismatch");
    }
    const float inverse = 1.0f / std::sqrt(dot(values, values) / float(values.size()) + epsilon);
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] *= inverse * (gain.empty() ? 1.0f : gain[i]);
    }
}

void rotary_coefficients(std::span<std::array<float, 2>> coefficients, RotaryPosition position, float base) {
    for (unsigned i = 0; i < coefficients.size(); ++i) {
        coefficients[i] = rotary_pair(i, 2 * coefficients.size(), position, base);
    }
}

void rotary_interleaved(std::span<float> head, std::span<const std::array<float, 2>> coefficients) {
    if (coefficients.size() > head.size() / 2) {
        throw std::invalid_argument("invalid rotary dimensions");
    }
    for (std::size_t i = 0; i < coefficients.size(); ++i) {
        rotate_pair(head[i], head[i + coefficients.size()], coefficients[i]);
    }
}

void rotary_interleaved(std::span<float> head, unsigned dimensions, RotaryPosition position, float base) {
    if (dimensions > head.size() || dimensions % 2) {
        throw std::invalid_argument("invalid rotary dimensions");
    }
    for (unsigned i = 0; i < dimensions / 2; ++i) {
        rotate_pair(head[i], head[i + dimensions / 2], rotary_pair(i, dimensions, position, base));
    }
}

void rotary_text(std::span<float> head, unsigned dimensions, std::size_t position, float base) {
    rotary_interleaved(head, dimensions, {position, position, position}, base);
}

SparseAttention::SparseAttention(std::size_t context, std::size_t columns, std::size_t kv_heads,
        std::size_t index_columns, std::size_t pool_width, std::size_t budget,
        std::unique_ptr<SparseAttentionBackend> backend) :
    columns_(columns), kv_heads_(kv_heads), index_columns_(index_columns),
    pool_width_(std::max<std::size_t>(pool_width, 1)), pool_budget_(budget / pool_width_),
    keys_(columns * kv_heads, context, PackedRows::Format::nvfp4, columns),
    values_(columns * kv_heads, context, PackedRows::Format::nvfp4, columns),
    index_raw_(index_columns, context, PackedRows::Format::fp8),
    index_pooled_(index_columns, context / pool_width_, PackedRows::Format::fp8), coordinates_(pool_width_ * 2), backend_(std::move(backend)) {
    if (!pool_width || !pool_budget_) {
        throw std::invalid_argument("invalid sparse attention budget");
    }
}

std::vector<std::size_t> SparseAttention::select(std::span<const float> query) const {
    const auto completed = index_pooled_.rows();
    std::vector<std::size_t> pools(completed);
    std::iota(pools.begin(), pools.end(), 0);
    if (completed > pool_budget_) {
        std::vector<float> scores(completed);
        std::vector<float> key(index_columns_);
        for (std::size_t pool = 0; pool < completed; ++pool) {
            index_pooled_.read(pool, key);
            for (std::size_t head = 0; head < query.size(); head += index_columns_) {
                scores[pool] += std::max(0.0f, dot(query.subspan(head, index_columns_), key));
            }
        }
        auto order = [&](std::size_t a, std::size_t b) {
            return scores[a] != scores[b] ? scores[a] > scores[b] : a < b;
        };
        std::partial_sort(pools.begin(), pools.begin() + pool_budget_, pools.end(), order);
        pools.resize(pool_budget_);
        std::ranges::sort(pools);
    }
    std::vector<std::size_t> tokens;
    for (const auto pool : pools) {
        for (std::size_t member = 0; member < pool_width_; ++member) {
            tokens.push_back(pool * pool_width_ + member);
        }
    }
    for (std::size_t token = completed * pool_width_; token < position(); ++token) {
        tokens.push_back(token);
    }
    return tokens;
}

void SparseAttention::append(std::span<const float> key, std::span<const float> value, std::span<const float> index_key,
        std::span<const float> index_gain, unsigned rotary_dimensions, float rotary_base, float epsilon,
        RotaryPosition coordinates) {
    const auto pos = position();
    if (keys_.rows() != pos) {
        throw std::logic_error("cannot append host rows to a device attention history");
    }
    try {
        keys_.append(key);
        values_.append(value);
        index_raw_.append(index_key);
        coordinates_[position_++ % coordinates_.size()] = coordinates;
        if ((pos + 1) % pool_width_ == 0) {
            std::vector<float> row(index_columns_);
            std::vector<float> pool(index_columns_);
            const auto start = pos + 1 - pool_width_;
            for (std::size_t token = start; token <= pos; ++token) {
                index_raw_.read(token, row);
                for (std::size_t i = 0; i < pool.size(); ++i) {
                    pool[i] += row[i];
                }
            }
            for (float & item : pool) {
                item /= float(pool_width_);
            }
            rms_normalize(pool, index_gain, epsilon);
            rotary_interleaved(pool, rotary_dimensions, coordinates_[start % coordinates_.size()], rotary_base);
            index_pooled_.append(pool);
        }
    } catch (...) {
        truncate(pos);
        throw;
    }
}

std::vector<float> SparseAttention::attend(std::span<const float> query, std::span<const float> key,
        std::span<const float> value, std::span<const float> index_query, std::span<const float> index_key,
        std::span<const float> index_gain, unsigned rotary_dimensions, float rotary_base, float epsilon,
        RotaryPosition coordinates, SparseAttentionOutput projection) {
    if (query.empty() || query.size() % (columns_ * kv_heads_) || index_query.empty() ||
            index_query.size() % index_columns_) {
        throw std::invalid_argument("invalid sparse attention query dimensions");
    }
    const auto pos = position();
    const bool use_backend = uses_backend_next();
    if (projection.projection && !use_backend) {
        throw std::invalid_argument("sparse attention output projection requires the CUDA backend");
    }
    append(key, value, index_key, index_gain, rotary_dimensions, rotary_base, epsilon, coordinates);
    try {
        if (use_backend) {
            return backend_->attend(query, index_query, keys_, values_, index_pooled_, projection);
        }
        const auto selected = select(index_query);
        const std::size_t n_heads = query.size() / columns_;
        const std::size_t ratio = n_heads / kv_heads_;
        const float scale = 1.0f / std::sqrt(float(columns_));
        std::vector<float> output(query.size());
        std::vector<float> peak(n_heads, -std::numeric_limits<float>::infinity());
        std::vector<float> norm(n_heads);
        std::vector<float> k(key.size()), v(value.size());
        for (const auto token : selected) {
            keys_.read(token, k);
            values_.read(token, v);
            for (std::size_t head = 0; head < n_heads; ++head) {
                const auto offset = (head / ratio) * columns_;
                const auto q = query.subspan(head * columns_, columns_);
                const auto k_head = std::span(k).subspan(offset, columns_);
                const auto v_head = std::span(v).subspan(offset, columns_);
                const float score = scale * dot(q, k_head);
                const float previous = peak[head];
                peak[head] = std::max(previous, score);
                const float carry = std::exp(previous - peak[head]);
                const float weight = std::exp(score - peak[head]);
                norm[head] = carry * norm[head] + weight;
                for (std::size_t i = 0; i < columns_; ++i) {
                    float & sum = output[head * columns_ + i];
                    sum = carry * sum + weight * v_head[i];
                }
            }
        }
        for (std::size_t head = 0; head < n_heads; ++head) {
            for (std::size_t i = 0; i < columns_; ++i) {
                output[head * columns_ + i] /= norm[head];
            }
        }
        return output;
    } catch (...) {
        truncate(pos);
        throw;
    }
}

std::vector<float> SparseAttention::attend_device(const SparseDeviceInput & input,
        std::span<const std::array<float, 2>> rotation, unsigned rotary_dimensions, float rotary_base,
        RotaryPosition coordinates, SparseAttentionOutput output) {
    if (!backend_ || keys_.rows() > position() || !output.projection || rotation.size() * 2 != rotary_dimensions) {
        throw std::invalid_argument("invalid device attention inputs");
    }
    const auto pos = position();
    auto & pool_rotation = pool_rotation_;
    pool_rotation.clear();
    if ((pos + 1) % pool_width_ == 0) {
        const auto first = pos + 1 - pool_width_;
        pool_rotation.resize(rotation.size());
        rotary_coefficients(pool_rotation, first == pos ? coordinates : coordinates_[first % coordinates_.size()], rotary_base);
    }
    coordinates_[position_++ % coordinates_.size()] = coordinates;
    try {
        return backend_->attend_device(input, {keys_, values_, index_raw_, index_pooled_}, pos,
                rotation, pool_rotation, output);
    } catch (...) {
        --position_;
        throw;
    }
}

void SparseAttention::save_text(unsigned slot) {
    // A short scalar history is still read by CPU attention. Also populate
    // the mapped rows so an eventual device continuation can share this block.
    if (keys_.rows() == position() && (!backend_ || position() <= 31)) {
        seeds_.insert_or_assign(slot, TextSeed{keys_, values_, index_raw_, index_pooled_, coordinates_});
        if (backend_) backend_->sync_seed({keys_, values_, index_raw_, index_pooled_});
    }
    if (backend_) backend_->save_prompt(slot);
}

std::size_t SparseAttention::text_bytes(unsigned slot) const {
    auto bytes = backend_ ? backend_->prompt_bytes() : 0;
    if (auto it = seeds_.find(slot); it != seeds_.end()) {
        const auto & s = it->second;
        bytes += sizeof(*it) + s.keys.storage_bytes() + s.values.storage_bytes() +
                s.raw.storage_bytes() + s.pooled.storage_bytes() + s.coordinates.capacity() * sizeof(RotaryPosition);
    }
    return bytes;
}

void SparseAttention::restore_text(std::size_t tokens, unsigned slot, std::size_t common) {
    if (backend_) backend_->restore_prompt(slot, common);
    if (auto it = seeds_.find(slot); it != seeds_.end()) {
        if (tokens != it->second.keys.rows()) throw std::invalid_argument("checkpoint length mismatch");
        keys_ = it->second.keys;
        values_ = it->second.values;
        index_raw_ = it->second.raw;
        index_pooled_ = it->second.pooled;
        coordinates_ = it->second.coordinates;
        position_ = tokens;
        return;
    } else {
        if (!backend_) throw std::out_of_range("missing host checkpoint");
        keys_.truncate(0);
        values_.truncate(0);
        index_raw_.truncate(0);
        index_pooled_.truncate(0);
    }
    position_ = tokens;
    const auto start = tokens - std::min(tokens, coordinates_.size());
    for (auto i = start; i < tokens; ++i) coordinates_[i % coordinates_.size()] = {i, i, i};
}

void SparseAttention::reset() {
    if (backend_) {
        backend_->reset();
    }
    keys_.truncate(0);
    values_.truncate(0);
    index_raw_.truncate(0);
    index_pooled_.truncate(0);
    position_ = 0;
}

void SparseAttention::truncate(std::size_t tokens) {
    if (tokens > position()) {
        throw std::out_of_range("cannot extend attention history by truncation");
    }
    if (backend_) {
        backend_->truncate(tokens, tokens / pool_width_);
    }
    keys_.truncate(std::min(tokens, keys_.rows()));
    values_.truncate(std::min(tokens, values_.rows()));
    index_raw_.truncate(std::min(tokens, index_raw_.rows()));
    index_pooled_.truncate(std::min(tokens / pool_width_, index_pooled_.rows()));
    position_ = tokens;
}

}
