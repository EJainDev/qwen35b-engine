#pragma once

#include "qwen35b/model_archive.hpp"

namespace qwen35b {

class BytePairText {
public:
    explicit BytePairText(const ModelArchive & model);
    ~BytePairText();
    std::vector<std::uint32_t> encode(std::string_view text) const;
    std::string decode_bytes(std::span<const std::uint32_t> ids) const;
    std::string decode(std::span<const std::uint32_t> ids) const;
    std::uint32_t special(std::string_view spelling) const;
private:
    struct Data;
    std::unique_ptr<Data> data_;
};

}
