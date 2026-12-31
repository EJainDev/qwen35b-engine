#include "image_projector.hpp"
#include "arena_ranges.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace qwen35b {
namespace {

constexpr std::size_t channels = 1152;
constexpr std::size_t heads = 16;
constexpr std::size_t lane_count = channels / heads;
constexpr std::size_t patch = 16;
static_assert(image_token_side == 2 * patch);
constexpr std::size_t learned_grid = 48;

struct Cell { std::size_t y, x; };
using Row = std::vector<float>;
using Grid = std::vector<Row>;

void add(std::span<float> a, std::span<const float> b) {
    if (a.size() != b.size()) {
        throw std::runtime_error("projector residual or bias width is incompatible");
    }
    std::transform(a.begin(), a.end(), b.begin(), a.begin(), std::plus<>{});
}

void gelu(std::span<float> values) {
    for (float & x : values) {
        x *= 0.5f * (1.0f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
    }
}

void rotate_vision(std::span<float> values, Cell cell) {
    constexpr auto half = lane_count / 2;
    constexpr auto quarter = half / 2;
    std::array<float, half> cosine{}, sine{};
    for (std::size_t i = 0; i < half; ++i) {
        const float coordinate = i < quarter ? cell.y : cell.x;
        const float angle = coordinate * std::pow(10000.0f, -2.0f * float(i % quarter) / float(half));
        cosine[i] = std::cos(angle);
        sine[i] = std::sin(angle);
    }
    for (std::size_t h = 0; h < values.size(); h += lane_count) {
        for (std::size_t i = 0; i < half; ++i) {
            const float a = values[h + i], b = values[h + half + i];
            values[h + i] = a * cosine[i] - b * sine[i];
            values[h + half + i] = a * sine[i] + b * cosine[i];
        }
    }
}

Row attend_image(const Grid & qkv, const Row & query) {
    Row output(channels);
    for (std::size_t h = 0; h < channels; h += lane_count) {
        float largest = -std::numeric_limits<float>::infinity();
        float normalizer = 0;
        for (const auto & key_value : qkv) {
            const float score = std::inner_product(query.begin() + h, query.begin() + h + lane_count,
                    key_value.begin() + channels + h, 0.0f) / std::sqrt(float(lane_count));
            const auto peak = std::max(largest, score);
            const float carry = std::exp(largest - peak), weight = std::exp(score - peak);
            largest = peak;
            normalizer = carry * normalizer + weight;
            for (std::size_t i = h; i < h + lane_count; ++i) {
                output[i] = carry * output[i] + weight * key_value[2 * channels + i];
            }
        }
        for (std::size_t i = h; i < h + lane_count; ++i) {
            output[i] /= normalizer;
        }
    }
    return output;
}

Row bilinear_position(const TensorView & weights, Cell cell, std::size_t width, std::size_t height) {
    const float y = float(cell.y * (learned_grid - 1)) / float(height - 1);
    const float x = float(cell.x * (learned_grid - 1)) / float(width - 1);
    const std::size_t i = std::floor(y), j = std::floor(x);
    Row result(channels), read(channels);
    for (std::size_t dy = 0; dy < 2; ++dy) {
        for (std::size_t dx = 0; dx < 2; ++dx) {
            const float alpha = (dy ? y - i : 1 - (y - i)) * (dx ? x - j : 1 - (x - j));
            const auto n = std::min(i + dy, learned_grid - 1) * learned_grid + std::min(j + dx, learned_grid - 1);
            decode_row(weights.encoding, weights.row(n), read);
            for (std::size_t c = 0; c < channels; ++c) {
                result[c] += alpha * read[c];
            }
        }
    }
    return result;
}

}

ImageProjector::ImageProjector(const ModelArchive & archive) : archive_(archive) {
    const auto & deepstack = archive.integers("clip.vision.is_deepstack_layers");
    if (archive.string("clip.projector_type") != "qwen3vl_merger" ||
            archive.integer("clip.vision.embedding_length") != channels ||
            archive.integer("clip.vision.attention.head_count") != heads ||
            archive.integer("clip.vision.image_size") != patch * learned_grid ||
            archive.integer("clip.vision.patch_size") != patch ||
            archive.integer("clip.vision.spatial_merge_size") != 2 ||
            archive.integer("clip.vision.projection_dim") != 2048 ||
            std::ranges::any_of(deepstack, [](auto value) { return value != 0; })) {
        throw std::invalid_argument("incompatible BF16 Qwen4 vision projector");
    }

    // Reserve the largest simultaneously live group before the language
    // executor computes its expert budget. Nothing here scales with image area.
    std::size_t max_input = patch * patch * 3, max_output = channels;
    auto size = [&](const std::string & name) {
        const auto & tensor = archive.tensor(name);
        if (tensor.encoding != Encoding::bf16 && tensor.encoding != Encoding::f16 && tensor.encoding != Encoding::f32)
            throw std::invalid_argument("expected floating-point vision projections");
        if (tensor.axes.size() == 2) {
            max_input = std::max(max_input, tensor.columns());
            max_output = std::max(max_output, tensor.rows());
        }
        return ArenaRanges::size_for(tensor.bytes.size());
    };
    auto workspace = size("v.patch_embd.weight") + size("v.patch_embd.weight.1");
    for (std::size_t i = 0; i < archive.integer("clip.vision.block_count"); ++i) {
        const auto prefix = "v.blk." + std::to_string(i) + ".";
        std::size_t block = 0;
        for (const auto * name : {"attn_qkv", "attn_out", "ffn_up", "ffn_down"})
            block += size(prefix + name + ".weight");
        workspace = std::max(workspace, block);
    }
    workspace = std::max(workspace, size("mm.0.weight") + size("mm.2.weight"));
    device_.reserve_vision(workspace, max_input, max_output);
}

const Row & ImageProjector::control(const std::string & name) {
    if (const auto found = controls_.find(name); found != controls_.end()) {
        return found->second;
    }
    const auto & view = archive_.tensor(name);
    Row values(view.columns());
    view.decode_file_row(view.row(0), values);
    return controls_.emplace(name, std::move(values)).first->second;
}

Row ImageProjector::project(const std::string & prefix, std::span<const float> input) {
    auto result = device_.linear(archive_.tensor(prefix + ".weight"), input);
    add(result, control(prefix + ".bias"));
    return result;
}

Row ImageProjector::normalize(const std::string & prefix, std::span<const float> input) {
    const auto & gain = control(prefix + ".weight");
    const auto & bias = control(prefix + ".bias");
    if (gain.size() != input.size() || bias.size() != input.size()) {
        throw std::runtime_error("projector normalization width is incompatible");
    }
    const float mean = std::accumulate(input.begin(), input.end(), 0.0f) / float(input.size());
    Row result(input.size());
    float sum = 0;
    for (std::size_t i = 0; i < input.size(); ++i) {
        result[i] = input[i] - mean;
        sum += result[i] * result[i];
    }
    const float epsilon = archive_.number("clip.vision.attention.layer_norm_epsilon");
    const float scale = 1.0f / std::sqrt(sum / float(input.size()) + epsilon);
    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i] = result[i] * scale * gain[i] + bias[i];
    }
    return result;
}

ImageFeatures ImageProjector::encode(const ImagePixels & image) {
    device_.release_projections();
    const auto width = image.width / patch, height = image.height / patch;
    auto first = archive_.tensor("v.patch_embd.weight");
    auto second = archive_.tensor("v.patch_embd.weight.1");
    for (auto * kernel : {&first, &second}) {
        if (kernel->axes != std::vector<std::size_t>{patch, patch, 3, channels}) {
            throw std::runtime_error("unexpected temporal patch kernel shape");
        }
        kernel->axes = {patch * patch * 3, channels};
    }
    const auto & learned = archive_.tensor("v.position_embd.weight");
    const MappedRead positions(learned);
    const auto & bias = control("v.patch_embd.bias");
    Grid patches;
    std::vector<Cell> cells;
    patches.reserve(width * height);
    cells.reserve(width * height);
    Row pixels(patch * patch * 3);
    for (std::size_t y = 0; y < height; y += 2) {
        for (std::size_t x = 0; x < width; x += 2) {
            for (std::size_t c = 0; c < 4; ++c) {
                const Cell cell{y + c / 2, x + c % 2};
                for (std::size_t i = 0; i < patch; ++i) {
                    for (std::size_t j = 0; j < patch; ++j) {
                        const auto n = 3 * ((cell.y * patch + i) * image.width + cell.x * patch + j);
                        for (std::size_t color = 0; color < 3; ++color) {
                            pixels[(color * patch + i) * patch + j] = float(image.rgb[n + color]) * (2.0f / 255) - 1.0f;
                        }
                    }
                }
                auto encoded = device_.linear(first, pixels);
                add(encoded, device_.linear(second, pixels));
                add(encoded, bias);
                add(encoded, bilinear_position(learned, cell, width, height));
                cells.push_back(cell);
                patches.push_back(std::move(encoded));
            }
        }
    }
    // All patches use each block before moving on. Only this projector's
    // private device cache is released, leaving the language weights intact.
    device_.release_projections();
    const auto blocks = archive_.integer("clip.vision.block_count");
    for (std::size_t i = 0; i < blocks; ++i) {
        const auto prefix = "v.blk." + std::to_string(i) + ".";
        Grid qkv;
        qkv.reserve(patches.size());
        for (std::size_t j = 0; j < patches.size(); ++j) {
            auto row = project(prefix + "attn_qkv", normalize(prefix + "ln1", patches[j]));
            rotate_vision(std::span(row).first(2 * channels), cells[j]);
            qkv.push_back(std::move(row));
        }
        for (std::size_t j = 0; j < patches.size(); ++j) {
            add(patches[j], project(prefix + "attn_out", attend_image(qkv, qkv[j])));
            auto hidden = project(prefix + "ffn_up", normalize(prefix + "ln2", patches[j]));
            gelu(hidden);
            add(patches[j], project(prefix + "ffn_down", hidden));
        }
        device_.release_projections();
    }
    ImageFeatures result{width / 2, height / 2, {}};
    result.rows.reserve(result.width * result.height);
    Row merged;
    merged.reserve(4 * channels);
    for (std::size_t i = 0; i < patches.size(); i += 4) {
        merged.clear();
        for (std::size_t j = 0; j < 4; ++j) {
            const auto corrected = normalize("v.post_ln", patches[i + j]);
            merged.insert(merged.end(), corrected.begin(), corrected.end());
        }
        auto hidden = project("mm.0", merged);
        gelu(hidden);
        auto features = project("mm.2", hidden);
        if (!std::ranges::all_of(features, [](float value) { return std::isfinite(value); })) {
            throw std::runtime_error("vision projector produced nonfinite features");
        }
        result.rows.push_back(std::move(features));
    }
    return result;
}

}
