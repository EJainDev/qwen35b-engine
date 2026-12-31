#pragma once

#include "route_predictor.hpp"
#include <bit>
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace qwen35b {
namespace route_file {
using Header = std::array<std::uint64_t, 17>;
inline Header header(const ModelArchive::FileIdentity & id, unsigned distance, unsigned gate, unsigned stride) {
    Header result{0x3152445057353351ULL, 1, RoutePredictor::layers, RoutePredictor::width,
        RoutePredictor::experts, routed_experts, RoutePredictor::rank, distance, stride, gate};
    std::ranges::copy(id, result.begin() + 10);
    return result;
}

// Accidental corruption check. Only load checkpoints from a trusted directory.
inline std::uint64_t checksum(const Header & header, std::span<const std::byte> payload) {
    std::uint64_t hash = 14695981039346656037ull;
    for (auto bytes : {std::as_bytes(std::span(header)).subspan(0), payload})
        for (auto b : bytes) hash = (hash ^ std::to_integer<unsigned>(b)) * 1099511628211ull;
    return hash;
}

template<bool writing, class T>
bool transfer(int fd, std::span<T> bytes) {
    while (!bytes.empty()) {
        ssize_t n;
        if constexpr (writing) n = ::write(fd, bytes.data(), bytes.size());
        else n = ::read(fd, bytes.data(), bytes.size());
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        bytes = bytes.subspan(n);
    }
    return true;
}
} // namespace route_file

inline void RoutePredictor::configure_path() {
    const auto * dir = std::getenv("QWEN35B_PREDICTOR_DIR");
    if (!dir) dir = "build";
    if (*dir) path = std::string(dir) + "/route-v1-" + std::to_string(identity[0]) + "-" +
            std::to_string(identity[1]) + "-d" + std::to_string(distance) + ".bin";
}

inline bool RoutePredictor::load() {
    using namespace route_file;
    static_assert(std::is_trivially_copyable_v<Head> && sizeof(float) == 4 && std::endian::native == std::endian::little);
    if (path.empty()) return false;
    const auto fd = open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return false;
    Header stored{};
    std::uint64_t digest{};
    struct stat info{};
    auto content = std::span(heads).first(layers - distance);
    auto payload = std::as_writable_bytes(content);
    const bool ok = !fstat(fd, &info) && S_ISREG(info.st_mode) &&
            std::uint64_t(info.st_size) == sizeof(stored) + payload.size() + sizeof(digest) &&
            transfer<false>(fd, std::as_writable_bytes(std::span(&stored, 1))) &&
            stored[9] >= 1 && stored[9] <= 100 &&
            stored == header(identity, distance, stored[9], sizeof(Head)) &&
            transfer<false>(fd, payload) &&
            transfer<false>(fd, std::as_writable_bytes(std::span(&digest, 1))) && digest == checksum(stored, payload);
    close(fd);
    if (!ok) return false;
    for (const auto & h : content) {
        if (h.trained > training || h.tested > validation || (h.tested && h.trained != training) ||
                h.hits > h.tested * routed_experts) return false;
        unsigned total = 0, positives = 0;
        for (auto b : h.reliability) {
            if (b.hits > b.count || b.count > validation * experts) return false;
            total += b.count;
            positives += b.hits;
        }
        if (total != h.tested * experts || positives != h.tested * routed_experts) return false;
        for (auto b : h.bias) if (!(std::abs(b) <= 16)) return false;
        for (const auto & row : h.projection) for (auto v : row) if (!(std::abs(v) <= 1)) return false;
        for (const auto & row : h.classifier) for (auto v : row) if (!(std::abs(v) <= 4)) return false;
    }
    return true;
}

inline bool RoutePredictor::save() const {
    using namespace route_file;
    if (path.empty()) return true;
    // Same directory, exclusive private temporary, never truncate a previous generation.
    try {
        auto temp = path + ".XXXXXX";
        const auto fd = mkostemp(temp.data(), O_CLOEXEC);
        if (fd < 0) return false;
        const auto stored = header(identity, distance, gate, sizeof(Head));
        const auto payload = std::as_bytes(std::span(heads).first(layers - distance));
        const auto digest = checksum(stored, payload);
        const bool ok = transfer<true>(fd, std::as_bytes(std::span(&stored, 1))) &&
                transfer<true>(fd, payload) && transfer<true>(fd, std::as_bytes(std::span(&digest, 1))) &&
                !fsync(fd);
        if (!close(fd) && ok && !rename(temp.c_str(), path.c_str())) return true;
        unlink(temp.c_str());
    } catch (...) {
        // Keep the in-memory learner even when the host ledger is exhausted.
    }
    return false;
}

} // namespace qwen35b
