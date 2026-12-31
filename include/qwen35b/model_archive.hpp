#pragma once

#include "qwen35b/weight_codec.hpp"

#include <array>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <variant>
#include <vector>

namespace qwen35b {

using Numbers = std::vector<std::uint64_t>;
using Strings = std::vector<std::string>;
using Metadata = std::variant<std::uint64_t, double, std::string, Numbers, Strings, std::vector<double>>;

struct TensorView {
    Encoding encoding;
    std::vector<std::size_t> axes;
    std::span<const std::uint8_t> bytes;
    int file = -1;
    std::size_t offset = 0;
    void decode_file_row(std::span<const std::uint8_t> row, std::span<float> output) const;

    std::size_t columns() const { return axes.at(0); }
    std::size_t rows() const { return axes.size() > 1 ? axes[1] : 1; }
    std::span<const std::uint8_t> row(std::size_t index) const;
    TensorView slice(std::size_t index) const;
};

// Charge mapped CPU working sets before touching them, then discard PTEs
// after their last use. Expert tensors have no file backing.
class MappedRead {
public:
    explicit MappedRead(const TensorView & tensor);
    MappedRead(const MappedRead &) = delete;
    ~MappedRead();
private:
    void * base_ = nullptr;
    std::size_t bytes_ = 0;
};

class ModelArchive {
public:
    using FileIdentity = std::array<std::uint64_t, 7>;
    explicit ModelArchive(const std::filesystem::path & path, bool on_demand = false, bool trunk_only = false);
    ~ModelArchive();
    ModelArchive(ModelArchive &&) noexcept;
    ModelArchive & operator=(ModelArchive &&) noexcept;

    const TensorView & tensor(std::string_view name) const;
    bool contains(std::string_view name) const;
    bool has_metadata(std::string_view name) const { return metadata_.contains(name); }
    std::uint64_t integer(std::string_view name) const;
    double number(std::string_view name) const;
    const std::string & string(std::string_view name) const;
    const Numbers & integers(std::string_view name) const;
    const Strings & strings(std::string_view name) const;
    const auto & tensors() const { return tensors_; }
    std::size_t expert_bytes() const { return expert_bytes_; }
    const FileIdentity & file_identity() const;
private:
    std::size_t expert_bytes_ = 0;
    struct Mapping;
    std::unique_ptr<Mapping> storage_;
    std::map<std::string, TensorView, std::less<>> tensors_;
    std::map<std::string, Metadata, std::less<>> metadata_;
    const Metadata & value(std::string_view name) const;
};

class Engram {
public:
    using Rows = std::vector<std::span<const std::uint8_t>>;
    Engram(const ModelArchive & model, const ModelArchive & table);
    std::vector<float> lookup(std::span<const std::uint32_t> tokens) const;
    void lookup(std::span<const std::uint32_t> tokens, std::span<float> output) const;
    Rows prepare(std::span<const std::uint32_t> tokens) const;
    std::vector<float> read(const Rows & rows) const;
private:
    Rows select(std::span<const std::uint32_t> tokens) const;
    TensorView table_;
    Numbers multipliers_;
    Numbers offsets_;
    Numbers vocab_sizes_;
    Numbers head_orders_;
    std::uint32_t eos_;
};

}
