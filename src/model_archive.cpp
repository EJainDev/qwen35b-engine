#include "host_budget.hpp"
#include "qwen35b/model_archive.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace qwen35b {
namespace {

std::size_t multiply(std::size_t a, std::size_t b) {
    if (b == 0 || a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::runtime_error("invalid GGUF tensor size");
    }
    return a * b;
}

void read_exact(int fd, std::size_t offset, std::span<std::uint8_t> data) {
    while (!data.empty()) {
        const auto n = pread(fd, data.data(), std::min<std::size_t>(data.size(), 16u << 20), offset);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw std::system_error(n ? errno : EIO, std::generic_category(), "read GGUF");
        data = data.subspan(n);
        offset += n;
    }
}

class Cursor {
public:
    Cursor(int fd, std::size_t size) : fd_(fd), size_(size) {}

    std::uint64_t read(unsigned width) {
        const auto bytes = take(width);
        std::uint64_t value = 0;
        for (unsigned i = 0; i < width; ++i) {
            value |= std::uint64_t(bytes[i]) << (i * 8);
        }
        return value;
    }

    std::string text() {
        const auto value = take(read(8));
        return {reinterpret_cast<const char *>(value.data()), value.size()};
    }

    Metadata metadata(unsigned type, bool list = false) {
        switch (type) {
            case 0: case 1: case 7: return read(1);
            case 2: case 3: return read(2);
            case 4: case 5: return read(4);
            case 6: return static_cast<double>(std::bit_cast<float>(static_cast<std::uint32_t>(read(4))));
            case 8: return text();
            case 9:
                if (!list) {
                    return array();
                }
                break;
            case 10: case 11: return read(8);
            case 12: return std::bit_cast<double>(read(8));
        }
        throw std::runtime_error("unsupported GGUF metadata type");
    }

    std::size_t position() const { return pos_; }
private:
    std::span<const std::uint8_t> take(std::size_t count) {
        if (count > size_ - pos_) {
            throw std::runtime_error("truncated GGUF metadata or descriptor");
        }
        if (pos_ + count > data_.size()) {
            const auto previous = data_.size();
            data_.resize(std::min(size_, std::max(pos_ + count, previous + (1u << 20))));
            read_exact(fd_, previous, std::span(data_).subspan(previous));
        }
        const auto bytes = std::span(data_).subspan(pos_, count);
        pos_ += count;
        return bytes;
    }

    template<class T> Metadata read_array(unsigned type, std::size_t count) {
        std::vector<T> result;
        result.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            result.push_back(std::get<T>(metadata(type, true)));
        }
        return result;
    }

    Metadata array() {
        const unsigned type = read(4);
        const auto count = read(8);
        if (count > 4'000'000 || count > size_ - pos_ || type == 9) {
            throw std::runtime_error("invalid GGUF metadata array");
        }
        if (type == 8) {
            return read_array<std::string>(type, count);
        }
        if (type == 6 || type == 12) {
            return read_array<double>(type, count);
        }
        return read_array<std::uint64_t>(type, count);
    }

    int fd_;
    std::size_t size_;
    std::vector<std::uint8_t> data_;
    std::size_t pos_ = 0;
};

}

struct ModelArchive::Mapping {
    Mapping(const std::filesystem::path & path, bool on_demand) {
        fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            throw std::system_error(errno, std::generic_category(), "open " + path.string());
        }
        struct stat info{};
        if (fstat(fd, &info) < 0 || !S_ISREG(info.st_mode) || info.st_size < 24) {
            close(fd);
            throw std::runtime_error("invalid GGUF file " + path.string());
        }
        size = static_cast<std::size_t>(info.st_size);
        identity = {std::uint64_t(info.st_dev), std::uint64_t(info.st_ino), std::uint64_t(info.st_size),
            std::uint64_t(info.st_mtim.tv_sec), std::uint64_t(info.st_mtim.tv_nsec),
            std::uint64_t(info.st_ctim.tv_sec), std::uint64_t(info.st_ctim.tv_nsec)};
        random = on_demand;
    }
    ~Mapping() {
        for (const auto & [base, length] : regions) munmap(base, length);
        close(fd);
    }
    std::span<const std::uint8_t> tensor(std::size_t offset, std::size_t bytes, bool expert) {
        if (expert) {
            auto & buf = residents.emplace_back(std::make_unique_for_overwrite<std::uint8_t[]>(bytes));
            read_exact(fd, offset, {buf.get(), bytes});
            return {buf.get(), bytes};
        }
        const auto delta = offset % std::size_t(sysconf(_SC_PAGESIZE));
        regions.emplace_back();
        auto * base = mmap(nullptr, bytes + delta, PROT_READ, MAP_PRIVATE, fd, offset - delta);
        if (base == MAP_FAILED) {
            regions.pop_back();
            throw std::system_error(errno, std::generic_category(), "map dense tensor");
        }
        regions.back() = {base, bytes + delta};
        if (random) madvise(base, bytes + delta, MADV_RANDOM);
        return {static_cast<const std::uint8_t *>(base) + delta, bytes};
    }
    std::vector<std::pair<void *, std::size_t>> regions;
    std::vector<std::unique_ptr<std::uint8_t[]>> residents;
    int fd;
    bool random = false;
    std::size_t size;
    FileIdentity identity;
};

ModelArchive::ModelArchive(const std::filesystem::path & path, bool on_demand, bool trunk_only) :
    storage_(std::make_unique<Mapping>(path, on_demand)) {
    Cursor header(storage_->fd, storage_->size);
    if (header.read(4) != 0x46554747 || header.read(4) != 3) {
        throw std::runtime_error("expected little-endian GGUF version 3 in " + path.string());
    }
    const auto tensors = header.read(8);
    const auto entries = header.read(8);
    if (tensors > 100'000 || entries > 100'000) {
        throw std::runtime_error("too many GGUF tensors or metadata entries");
    }
    for (std::size_t i = 0; i < entries; ++i) {
        auto key = header.text();
        const auto kind = header.read(4);
        if (!metadata_.emplace(std::move(key), header.metadata(kind)).second) {
            throw std::runtime_error("duplicate GGUF metadata key");
        }
    }
    struct Descriptor {
        std::string name;
        TensorView tensor;
        std::size_t offset;
    };
    std::vector<Descriptor> descriptors;
    for (std::size_t i = 0; i < tensors; ++i) {
        auto name = header.text();
        const auto dimensions = header.read(4);
        if (dimensions < 1 || dimensions > 4) {
            throw std::runtime_error("invalid GGUF tensor dimensions for " + name);
        }
        std::vector<std::size_t> axes(dimensions);
        for (auto & axis : axes) {
            axis = header.read(8);
            if (!axis) throw std::runtime_error("zero GGUF tensor dimension");
        }
        const auto encoding = static_cast<Encoding>(header.read(4));
        descriptors.push_back({std::move(name), {encoding, std::move(axes), {}}, header.read(8)});
    }
    const auto alignment = has_metadata("general.alignment") ? integer("general.alignment") : 32;
    if (!std::has_single_bit(alignment) || alignment > 4096) {
        throw std::runtime_error("invalid GGUF data alignment");
    }
    const auto payload = (header.position() + alignment - 1) & ~(alignment - 1);
    if (payload > storage_->size) {
        throw std::runtime_error("GGUF tensor data is missing");
    }
    const auto available = storage_->size - payload;
    for (auto & [name, view, offset] : descriptors) {
        auto bytes = row_size(view.encoding, view.columns());
        for (std::size_t i = 1; i < view.axes.size(); ++i) {
            bytes = multiply(bytes, view.axes[i]);
        }
        if (offset % alignment || offset > available || bytes > available - offset) {
            throw std::runtime_error("out-of-bounds GGUF tensor " + name);
        }
        const bool expert = name.ends_with("_exps.weight") || name.ends_with("_shexp.weight");
        if (trunk_only && expert && name.starts_with("blk.40.")) continue;
        view.bytes = storage_->tensor(payload + offset, bytes, expert);
        if (expert) expert_bytes_ += bytes;
        else {
            view.file = storage_->fd;
            view.offset = payload + offset;
        }
        if (!tensors_.emplace(std::move(name), std::move(view)).second) {
            throw std::runtime_error("duplicate GGUF tensor");
        }
    }
}

ModelArchive::~ModelArchive() = default;
ModelArchive::ModelArchive(ModelArchive &&) noexcept = default;
const ModelArchive::FileIdentity & ModelArchive::file_identity() const { return storage_->identity; }
ModelArchive & ModelArchive::operator=(ModelArchive &&) noexcept = default;

const Metadata & ModelArchive::value(std::string_view name) const {
    const auto it = metadata_.find(name);
    if (it == metadata_.end()) {
        throw std::runtime_error("missing GGUF metadata " + std::string(name));
    }
    return it->second;
}
std::uint64_t ModelArchive::integer(std::string_view name) const { return std::get<std::uint64_t>(value(name)); }
double ModelArchive::number(std::string_view name) const {
    const auto & entry = value(name);
    if (const auto * integer_value = std::get_if<std::uint64_t>(&entry)) {
        return static_cast<double>(*integer_value);
    }
    return std::get<double>(entry);
}
const std::string & ModelArchive::string(std::string_view name) const { return std::get<std::string>(value(name)); }
const Numbers & ModelArchive::integers(std::string_view name) const { return std::get<Numbers>(value(name)); }
const Strings & ModelArchive::strings(std::string_view name) const { return std::get<Strings>(value(name)); }

bool ModelArchive::contains(std::string_view name) const { return tensors_.contains(name); }
const TensorView & ModelArchive::tensor(std::string_view name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("missing GGUF tensor " + std::string(name));
    }
    return it->second;
}

std::span<const std::uint8_t> TensorView::row(std::size_t index) const {
    const auto size = row_size(encoding, columns());
    if (index >= bytes.size() / size) {
        throw std::out_of_range("weight row");
    }
    return bytes.subspan(index * size, size);
}

TensorView TensorView::slice(std::size_t index) const {
    if (axes.size() != 3 || index >= axes[2]) {
        throw std::out_of_range("expert slice");
    }
    const auto size = row_size(encoding, columns()) * rows();
    return {encoding, {columns(), rows()}, bytes.subspan(index * size, size)};
}

MappedRead::MappedRead(const TensorView & tensor) {
    if (tensor.file < 0 || tensor.bytes.empty()) return;
    static const auto page = std::size_t(sysconf(_SC_PAGESIZE));
    const auto start = reinterpret_cast<std::uintptr_t>(tensor.bytes.data());
    const auto delta = start % page;
    base_ = reinterpret_cast<void *>(start - delta);
    bytes_ = (delta + tensor.bytes.size() + page - 1) / page * page;
    host::acquire(bytes_);
}

MappedRead::~MappedRead() {
    // If the kernel cannot drop the mapping, keep it charged.
    if (bytes_ && madvise(base_, bytes_, MADV_DONTNEED) == 0) host::release(bytes_);
}

void TensorView::decode_file_row(std::span<const std::uint8_t> src, std::span<float> output) const {
    if (file < 0) return decode_row(encoding, src, output);
    const auto delta = reinterpret_cast<std::uintptr_t>(src.data()) - reinterpret_cast<std::uintptr_t>(bytes.data());
    if (delta > bytes.size() || src.size() > bytes.size() - delta) throw std::out_of_range("invalid file row");
    // Keep random SSD rows out of process RSS. The kernel may retain them
    // in its reclaimable filesystem cache. Typical rows fit on the stack.
    std::array<std::uint8_t, 8192> small;
    std::vector<std::uint8_t> large;
    if (src.size() > small.size()) large.resize(src.size());
    auto row = large.empty() ? std::span(small).first(src.size()) : std::span(large);
    read_exact(file, offset + delta, row);
    decode_row(encoding, row, output);
}

Engram::Engram(const ModelArchive & model, const ModelArchive & table) :
    table_(table.tensor("per_layer_token_embd.weight")),
    multipliers_(model.integers("qwen4exp.ple.layer_multipliers")),
    offsets_(model.integers("qwen4exp.ple.head_offsets")),
    vocab_sizes_(model.integers("qwen4exp.ple.head_vocab_sizes")),
    eos_(model.integer("qwen4exp.ple.eos_token_id")) {
    const auto heads = model.integer("qwen4exp.ple.heads_per_ngram");
    if (table_.encoding != Encoding::q8_0 || table_.axes.size() != 2 || heads == 0 ||
        multipliers_.size() < 2 || offsets_.size() != vocab_sizes_.size() ||
        offsets_.size() % heads || offsets_.size() / heads != multipliers_.size() - 1) {
        throw std::runtime_error("incompatible Q8_0 Engram shard");
    }
    for (std::size_t i = 0; i < offsets_.size(); ++i) {
        if (!vocab_sizes_[i] || offsets_[i] >= table_.rows() || vocab_sizes_[i] > table_.rows() - offsets_[i]) {
            throw std::runtime_error("Engram head lies outside the table");
        }
        head_orders_.push_back(i / heads + 2);
    }
}

Engram::Rows Engram::select(std::span<const std::uint32_t> tokens) const {
    if (tokens.empty()) {
        throw std::invalid_argument("Engram lookup requires a current token");
    }
    Numbers hashes(multipliers_.size() + 1);
    hashes[1] = static_cast<std::uint64_t>(tokens.back()) * multipliers_[0];
    bool reset = false;
    for (std::size_t age = 1; age < multipliers_.size(); ++age) {
        const auto token = age < tokens.size() ? tokens[tokens.size() - 1 - age] : eos_;
        reset = reset || token == eos_;
        hashes[age + 1] = hashes[age] ^ (std::uint64_t(reset ? eos_ : token) * multipliers_[age]);
    }
    Rows rows;
    rows.reserve(offsets_.size());
    for (std::size_t head = 0; head < offsets_.size(); ++head) {
        const auto index = offsets_[head] + hashes[head_orders_[head]] % vocab_sizes_[head];
        rows.push_back(table_.row(index));
    }
    return rows;
}

Engram::Rows Engram::prepare(std::span<const std::uint32_t> tokens) const {
    auto rows = select(tokens);
    for (const auto row : rows) {
        if (table_.file >= 0)
            posix_fadvise(table_.file, table_.offset + (row.data() - table_.bytes.data()), row.size(), POSIX_FADV_WILLNEED);
    }
    return rows;
}

std::vector<float> Engram::read(const Rows & rows) const {
    const auto columns = table_.columns();
    std::vector<float> result(rows.size() * columns);
    for (std::size_t head = 0; head < rows.size(); ++head) {
        table_.decode_file_row(rows[head], std::span(result).subspan(head * columns, columns));
    }
    return result;
}

std::vector<float> Engram::lookup(std::span<const std::uint32_t> tokens) const { return read(select(tokens)); }

void Engram::lookup(std::span<const std::uint32_t> tokens, std::span<float> output) const {
    const auto columns = table_.columns();
    if (output.size() != offsets_.size() * columns) {
        throw std::invalid_argument("invalid Engram output width");
    }
    const auto rows = select(tokens);
    for (std::size_t head = 0; head < rows.size(); ++head) {
        table_.decode_file_row(rows[head], output.subspan(head * columns, columns));
    }
}

}
