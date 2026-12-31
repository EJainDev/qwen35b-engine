#pragma once

#include "qwen35b/expert_executor.hpp"

namespace qwen35b {

class ExpertPack {
public:
    static std::unique_ptr<ExpertPack> open(const ModelArchive & model, const std::filesystem::path & path);
    static std::size_t build(const ModelArchive & model, const std::filesystem::path & path);
    ~ExpertPack();
    void redirect(ExpertKey key, ExpertWeights & expert) const;

private:
    struct Layer {
        std::size_t offset, routed_stride, routed_count;
        bool shared;
    };
    explicit ExpertPack(const ModelArchive & model);

    std::vector<Layer> layers_;
    std::size_t size_ = 0;
    int fd_ = -1;
    mutable std::map<ExpertKey, std::vector<std::uint8_t>> samples_;

};

}
