#pragma once

#include "image_projector.hpp"
#include "qwen35b/text_inference.hpp"

#include <algorithm>
#include <stdexcept>

namespace qwen35b {

// Keep just IDs while counting, validating and truncating. Expand positions
// once, after the request fits. Count-only requests need no rows at all.
class PromptTokens {
    struct Image {
        std::size_t offset;
        ImagePixels pixels;
        ImageFeatures features;
    };
    std::vector<Image> images_;
    std::vector<std::uint32_t> ids_;
    std::size_t size_ = 0;
    std::size_t limit_;

public:
    explicit PromptTokens(bool count_only = false) : limit_(count_only ? 0 : TextInference::max_context) {}
    std::size_t size() const { return size_; }
    bool has_images() const { return !images_.empty(); }

    void token(std::uint32_t id) {
        if (++size_ <= limit_) ids_.push_back(id);
    }

    void append(std::span<const std::uint32_t> ids) {
        size_ += ids.size();
        if (size_ <= limit_) ids_.insert(ids_.end(), ids.begin(), ids.end());
    }

    void image(std::uint32_t pad, ImagePixels pixels) {
        const auto count = pixels.tokens();
        size_ += count;
        if (size_ <= limit_) {
            images_.push_back({ids_.size(), std::move(pixels), {}});
            ids_.insert(ids_.end(), count, pad);
        }
    }

    // Returned embedding spans borrow features kept alive by this prompt.
    template<class Project>
    std::vector<PromptItem> expand(Project project) {
        if (ids_.size() != size_) throw std::logic_error("cannot expand an incomplete prompt");
        std::vector<PromptItem> items;
        items.reserve(size_);
        std::size_t position = 0;
        const auto text_until = [&](std::size_t end) {
            while (items.size() < end) {
                items.push_back({ids_[items.size()], {position, position, position}});
                ++position;
            }
        };
        for (auto & image : images_) {
            text_until(image.offset);
            auto & features = image.features;
            features = project(image.pixels);
            if (features.width != image.pixels.width / image_token_side ||
                    features.height != image.pixels.height / image_token_side ||
                    features.rows.size() != image.pixels.tokens())
                throw std::logic_error("unexpected projected image dimensions");
            image.pixels = {};
            for (std::size_t i = 0; i < features.rows.size(); ++i)
                items.push_back({ids_[items.size()], {position, position + i / features.width,
                                 position + i % features.width}, features.rows[i]});
            position += std::max(features.width, features.height);
        }
        text_until(size_);
        std::vector<std::uint32_t>().swap(ids_);
        return items;
    }
};

} // namespace qwen35b
