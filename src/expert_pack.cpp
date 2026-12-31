#include "expert_pack.hpp"

#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <stdexcept>
#include <system_error>

#include <sys/stat.h>
#include <unistd.h>

namespace qwen35b {
namespace {

constexpr std::size_t file_alignment = 4096;
constexpr std::uint64_t format = 0x314b434150573351ULL;
using Header = std::array<std::uint64_t, 2 + std::tuple_size_v<ModelArchive::FileIdentity>>;

struct File {
    int fd;
    ~File() { if (fd >= 0) close(fd); }
};

struct TemporaryFile {
    std::string path;
    ~TemporaryFile() { if (!path.empty()) unlink(path.c_str()); }
};

std::size_t aligned(std::size_t size) {
    if (size > std::numeric_limits<std::size_t>::max() - (file_alignment - 1)) {
        throw std::runtime_error("expert pack exceeds the address space");
    }
    return (size + file_alignment - 1) & ~(file_alignment - 1);
}

Header header(const ModelArchive & model, std::size_t size) {
    Header result{format, size};
    std::ranges::copy(model.file_identity(), result.begin() + 2);
    return result;
}

void write_bytes(int fd, const void * data, std::size_t size) {
    auto * next = static_cast<const std::uint8_t *>(data);
    while (size) {
        const auto written = write(fd, next, size);
        if (written < 0 && errno == EINTR) {
            continue;
        }
        if (written <= 0) {
            throw std::system_error(written < 0 ? errno : EIO, std::generic_category(), "write expert pack");
        }
        next += written;
        size -= written;
    }
}

void write_expert(int fd, const ExpertWeights & expert) {
    for (const auto & tensor : expert.projections) {
        write_bytes(fd, tensor.bytes.data(), tensor.bytes.size());
    }
    constexpr std::array<std::uint8_t, file_alignment> padding{};
    const auto bytes = expert.bytes();
    write_bytes(fd, padding.data(), aligned(bytes) - bytes);
}

}

ExpertPack::ExpertPack(const ModelArchive & model) : size_(file_alignment) {
    const auto count = model.integer("qwen4exp.block_count");
    for (unsigned layer = 0; layer < count; ++layer) {
        const auto prefix = "blk." + std::to_string(layer) + ".ffn_gate_";
        const auto routed = model.tensor(prefix + "exps.weight").axes.at(2);
        const auto stride = aligned(ExpertWeights::from_model(model, {layer, 0}).bytes());
        const bool shared = model.contains(prefix + "shexp.weight");
        const auto shared_bytes = shared ? aligned(ExpertWeights::from_model(model, {layer, ExpertKey::shared}).bytes()) : 0;
        if (shared_bytes > std::numeric_limits<std::size_t>::max() - size_ ||
                routed > (std::numeric_limits<std::size_t>::max() - size_ - shared_bytes) / stride) {
            throw std::runtime_error("expert pack exceeds the address space");
        }
        layers_.push_back({size_, stride, routed, shared});
        size_ += stride * routed + shared_bytes;
    }
}

ExpertPack::~ExpertPack() { if (fd_ >= 0) close(fd_); }

// The standalone export checker reads only the requested samples.
void ExpertPack::redirect(ExpertKey key, ExpertWeights & expert) const {
    const auto & layer = layers_.at(key.layer);
    const auto index = key.expert == ExpertKey::shared ? layer.routed_count : key.expert;
    if (index >= layer.routed_count && (key.expert != ExpertKey::shared || !layer.shared))
        throw std::out_of_range("expert pack key");
    auto & data = samples_[key];
    if (data.empty()) {
        std::vector<std::uint8_t> bytes(expert.bytes());
        const auto offset = layer.offset + index * layer.routed_stride;
        if (pread(fd_, bytes.data(), bytes.size(), offset) != ssize_t(bytes.size()))
            throw std::runtime_error("short expert pack read");
        data.swap(bytes);
    }
    auto * next = data.data();
    for (auto & tensor : expert.projections) {
        tensor.bytes = {next, tensor.bytes.size()};
        next += tensor.bytes.size();
    }
}

std::unique_ptr<ExpertPack> ExpertPack::open(const ModelArchive & model, const std::filesystem::path & path) {
    const File file{::open(path.c_str(), O_RDONLY | O_CLOEXEC)};
    if (file.fd < 0 && errno == ENOENT) {
        return {};
    }
    if (file.fd < 0) {
        throw std::system_error(errno, std::generic_category(), "open expert pack " + path.string());
    }
    Header actual{};
    struct stat info{};
    if (fstat(file.fd, &info) != 0 || !S_ISREG(info.st_mode) ||
            pread(file.fd, actual.data(), sizeof(actual), 0) != sizeof(actual)) {
        return {};
    }
    auto pack = std::unique_ptr<ExpertPack>(new ExpertPack(model));
    if (std::uint64_t(info.st_size) != pack->size_ || actual != header(model, pack->size_)) {
        return {};
    }
    pack->fd_ = fcntl(file.fd, F_DUPFD_CLOEXEC, 0);
    if (pack->fd_ < 0) throw std::system_error(errno, std::generic_category(), "duplicate expert pack");
    return pack;
}

std::size_t ExpertPack::build(const ModelArchive & model, const std::filesystem::path & path) {
    const ExpertPack pack(model);
    if (auto existing = open(model, path)) {
        return existing->size_;
    }
    if (std::filesystem::exists(path)) {
        throw std::runtime_error("expert pack destination already exists: " + path.string());
    }
    if (std::filesystem::space(path.has_parent_path() ? path.parent_path() : ".").available < pack.size_) {
        throw std::runtime_error("insufficient SSD space for " + std::to_string(pack.size_) + " expert pack bytes");
    }
    auto template_path = path.string() + ".XXXXXX";
    const File file{mkstemp(template_path.data())};
    if (file.fd < 0) {
        throw std::system_error(errno, std::generic_category(), "create temporary expert pack");
    }
    const TemporaryFile temporary{std::move(template_path)};
    constexpr std::array<std::uint8_t, file_alignment - sizeof(Header)> padding{};
    const auto fields = header(model, pack.size_);
    write_bytes(file.fd, fields.data(), sizeof(fields));
    write_bytes(file.fd, padding.data(), padding.size());
    for (unsigned layer = 0; layer < pack.layers_.size(); ++layer) {
        const auto & layout = pack.layers_[layer];
        for (unsigned expert = 0; expert < layout.routed_count; ++expert) {
            write_expert(file.fd, ExpertWeights::from_model(model, {layer, expert}));
        }
        if (layout.shared) {
            write_expert(file.fd, ExpertWeights::from_model(model, {layer, ExpertKey::shared}));
        }
    }
    if (fdatasync(file.fd) != 0) {
        throw std::system_error(errno, std::generic_category(), "flush expert pack");
    }
    if (link(temporary.path.c_str(), path.c_str()) != 0) {
        const int error = errno;
        if (error != EEXIST || !open(model, path)) {
            throw std::system_error(error, std::generic_category(), "publish expert pack " + path.string());
        }
    }
    return pack.size_;
}

}
