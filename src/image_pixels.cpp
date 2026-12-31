#include "image_projector.hpp"

#include <png.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace qwen35b {
namespace {

std::vector<std::uint8_t> png_bytes(std::string_view url) {
    constexpr std::string_view prefix = "data:image/png;base64,";
    constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    if (!url.starts_with(prefix)) {
        throw std::invalid_argument("image_url must contain a base64 PNG data URL");
    }
    url.remove_prefix(prefix.size());
    if (url.empty() || url.size() % 4 || url.size() > 16 * 1024 * 1024) {
        throw std::invalid_argument("invalid base64 image size");
    }
    std::vector<std::uint8_t> result;
    result.reserve(url.size() / 4 * 3);
    for (std::size_t i = 0; i < url.size(); i += 4) {
        unsigned bits = 0, padding = 0;
        for (unsigned j = 0; j < 4; ++j) {
            bits <<= 6;
            const auto letter = url[i + j];
            const auto index = alphabet.find(letter);
            if (index != std::string_view::npos && !padding) {
                bits |= index;
            } else if (letter == '=' && j >= 2 && i + 4 == url.size()) {
                ++padding;
            } else {
                throw std::invalid_argument("invalid base64 image data");
            }
        }
        for (unsigned j = 0; j < 3 - padding; ++j) {
            result.push_back(static_cast<std::uint8_t>(bits >> (16 - 8 * j)));
        }
    }
    return result;
}

float cubic(float distance) {
    const float x = std::abs(distance);
    if (x <= 1) {
        return ((1.5f * x - 2.5f) * x) * x + 1;
    }
    if (x < 2) {
        return ((-0.5f * x + 2.5f) * x - 4) * x + 2;
    }
    return 0;
}

struct Tap {
    std::size_t pixel;
    float weight;
};

std::vector<std::vector<Tap>> antialias(std::size_t from, std::size_t to) {
    std::vector<std::vector<Tap>> result(to);
    const float step = float(from) / float(to);
    const float filter = std::max(step, 1.0f);
    for (std::size_t i = 0; i < to; ++i) {
        const float center = (float(i) + 0.5f) * step - 0.5f;
        const int first = std::max(0, int(std::ceil(center - 2 * filter)));
        const int end = std::min(int(from), int(std::floor(center + 2 * filter)) + 1);
        float sum = 0;
        for (int p = first; p < end; ++p) {
            const float weight = cubic((float(p) - center) / filter);
            result[i].push_back({std::size_t(p), weight});
            sum += weight;
        }
        for (auto & tap : result[i]) {
            tap.weight /= sum;
        }
    }
    return result;
}

ImagePixels resize(const ImagePixels & image) {
    constexpr int align = image_token_side;
    constexpr double min_area = 8.0 * align * align;
    constexpr double max_area = 4096.0 * align * align;
    const double w = image.width, h = image.height;
    if (std::max(w, h) / std::min(w, h) > 200) {
        throw std::invalid_argument("image aspect ratio exceeds 200");
    }
    auto width = std::max(align, int(std::nearbyint(w / align)) * align);
    auto height = std::max(align, int(std::nearbyint(h / align)) * align);
    if (width * height > max_area) {
        const auto factor = std::sqrt(max_area / (w * h));
        width = std::max(align, int(std::floor(w * factor / align)) * align);
        height = std::max(align, int(std::floor(h * factor / align)) * align);
    } else if (width * height < min_area) {
        const auto factor = std::sqrt(min_area / (w * h));
        width = std::max(align, int(std::ceil(w * factor / align)) * align);
        height = std::max(align, int(std::ceil(h * factor / align)) * align);
    }
    if (std::size_t(width) == image.width && std::size_t(height) == image.height) {
        return image;
    }
    const auto horizontal = antialias(image.width, width);
    const auto vertical = antialias(image.height, height);
    const auto stride = std::size_t(width) * 3;
    std::vector<float> intermediate(stride * image.height);
    for (std::size_t y = 0; y < image.height; ++y) {
        for (int x = 0; x < width; ++x) {
            for (const auto & tap : horizontal[x]) {
                for (unsigned c = 0; c < 3; ++c) {
                    intermediate[y * stride + 3 * x + c] += tap.weight * image.rgb[(y * image.width + tap.pixel) * 3 + c];
                }
            }
        }
    }
    ImagePixels result{std::size_t(width), std::size_t(height), std::vector<std::uint8_t>(stride * height)};
    for (int y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < stride; ++x) {
            float value = 0;
            for (const auto & tap : vertical[y]) {
                value += tap.weight * intermediate[tap.pixel * stride + x];
            }
            result.rgb[y * stride + x] = std::lround(std::clamp(value, 0.0f, 255.0f));
        }
    }
    return result;
}

}

ImagePixels read_image(std::string_view url) {
    const auto data = png_bytes(url);
    struct Png {
        png_image image{};
        ~Png() { png_image_free(&image); }
    } png;
    png.image.version = PNG_IMAGE_VERSION;
    if (!png_image_begin_read_from_memory(&png.image, data.data(), data.size())) {
        throw std::invalid_argument("could not open PNG image");
    }
    if (!png.image.width || !png.image.height || std::uint64_t(png.image.width) * png.image.height > 32ull * 1024 * 1024 ||
            png.image.width > 16'384 || png.image.height > 16'384) {
        throw std::invalid_argument("PNG dimensions are out of range");
    }
    png.image.format = PNG_FORMAT_RGB;
    ImagePixels image{png.image.width, png.image.height, std::vector<std::uint8_t>(PNG_IMAGE_SIZE(png.image))};
    const png_color black{};
    if (!png_image_finish_read(&png.image, &black, image.rgb.data(), 0, nullptr)) {
        throw std::invalid_argument("could not decode PNG image");
    }
    return resize(image);
}

}
