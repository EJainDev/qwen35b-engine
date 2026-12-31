#pragma once

#include "qwen35b/expert_executor.hpp"

namespace qwen35b {

inline constexpr std::size_t image_token_side = 32;

struct ImagePixels {
    std::size_t width;
    std::size_t height;
    std::vector<std::uint8_t> rgb;
    std::size_t tokens() const { return (width / image_token_side) * (height / image_token_side); }
};

struct ImageFeatures {
    std::size_t width;
    std::size_t height;
    std::vector<std::vector<float>> rows;
};

class ImageProjector {
public:
    explicit ImageProjector(const ModelArchive & archive);
    ImageFeatures encode(const ImagePixels & image);
private:
    const ModelArchive & archive_;
    RtxDevice device_;
    std::map<std::string, std::vector<float>, std::less<>> controls_;
    std::vector<float> project(const std::string & prefix, std::span<const float> input);
    std::vector<float> normalize(const std::string & prefix, std::span<const float> input);
    const std::vector<float> & control(const std::string & name);
};

ImagePixels read_image(std::string_view url);

}
