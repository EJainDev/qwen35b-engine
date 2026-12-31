#include "rtx_arena.hpp"
#include "arena_ranges.hpp"

#include <cuda_runtime_api.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

namespace qwen35b {
namespace {
constexpr std::size_t mib = 1024 * 1024;

void checked(cudaError_t status, const char * operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

std::size_t capacity() {
    std::size_t free, total;
    checked(cudaMemGetInfo(&free, &total), "query RTX capacity");
    if (free < cuda_headroom + mib) throw std::runtime_error("insufficient RTX memory for arena");
    return (free - cuda_headroom) / mib * mib;
}
}

class RtxArena {
public:
    RtxArena() : size_(capacity()), ranges_(size_) {
        void * memory = nullptr;
        checked(cudaMalloc(&memory, size_), "preallocate RTX arena");
        base_ = static_cast<std::byte *>(memory);
        if (report_) std::fprintf(stderr, "RTX arena reserved %zu MiB, external headroom %zu MiB\n",
                size_ / mib, cuda_headroom / mib);
    }

    ~RtxArena() {
        if (report_) std::fprintf(stderr,
                "RTX arena peak %zu MiB, expert peak %zu MiB, expert allocations %zu, misses %zu, live bytes %zu, "
                "largest gap at peak %zu MiB\n",
                peak_ / mib, expert_peak_ / mib, allocations_, misses_, size_ - ranges_.available(), peak_gap_ / mib);
        cudaFree(base_);
    }

    void * take(std::size_t bytes, bool expert, std::size_t keep_gap = 0) {
        std::lock_guard lock(mutex_);
        const auto offset = ranges_.take(bytes, expert, keep_gap);
        if (offset == ArenaRanges::none) {
            if (expert) {
                ++misses_;
                return nullptr;
            }
            throw std::runtime_error("RTX arena cannot fit " + std::to_string(bytes) + " bytes, free " +
                    std::to_string(ranges_.available()) + ", largest gap " + std::to_string(ranges_.largest()));
        }
        if (expert) {
            ++allocations_;
            expert_bytes_ += ArenaRanges::size_for(bytes);
            expert_peak_ = std::max(expert_peak_, expert_bytes_);
        }
        if (peak_ < size_ - ranges_.available()) {
            peak_ = size_ - ranges_.available();
            if (report_) peak_gap_ = ranges_.largest();
        }
        return base_ + offset;
    }

    void give(void * pointer, std::size_t bytes, bool expert) {
        std::lock_guard lock(mutex_);
        ranges_.give(static_cast<std::byte *>(pointer) - base_, bytes);
        if (expert) expert_bytes_ -= ArenaRanges::size_for(bytes);
    }

    std::size_t available() {
        std::lock_guard lock(mutex_);
        return ranges_.available();
    }
    std::size_t largest() {
        std::lock_guard lock(mutex_);
        return ranges_.largest();
    }
    std::size_t peak() {
        std::lock_guard lock(mutex_);
        return peak_;
    }

private:
    const std::size_t size_;
    ArenaRanges ranges_;
    std::byte * base_ = nullptr;
    std::mutex mutex_;
    bool report_ = std::getenv("QWEN35B_ARENA_STATS") != nullptr;
    std::size_t peak_gap_ = 0;
    std::size_t peak_ = 0, expert_bytes_ = 0, expert_peak_ = 0, allocations_ = 0, misses_ = 0;
};

// The standalone server uses device zero. Multiple executors in one process
// must share its reservation, including handles retained past executor teardown.
std::shared_ptr<RtxArena> device_arena() {
    static std::mutex mutex;
    static std::weak_ptr<RtxArena> active;
    std::lock_guard lock(mutex);
    auto arena = active.lock();
    if (!arena) {
        arena = std::make_shared<RtxArena>();
        active = arena;
    }
    return arena;
}

std::size_t arena_available(const std::shared_ptr<RtxArena> & arena) {
    return arena->available();
}

std::size_t arena_largest(const std::shared_ptr<RtxArena> & arena) {
    return arena->largest();
}

std::size_t arena_peak(const std::shared_ptr<RtxArena> & arena) {
    return arena->peak();
}

void ArenaBuffer::reset() noexcept {
    if (data_) arena_->give(data_, bytes_, expert_);
    data_ = nullptr;
    bytes_ = 0;
}

void ArenaBuffer::reserve(std::size_t bytes) {
    if (bytes <= bytes_) return;
    if (!arena_) arena_ = device_arena();
    if (data_) {
        // Growth discards scratch. An upload stream may immediately claim
        // the old range, so drain outstanding accesses before publishing it.
        // Compute-only scratch has no users on admission or lookahead.
        // The transient transfer slots still require the full fence.
        checked(compute_ ? cudaStreamSynchronize(compute_) : cudaDeviceSynchronize(),
                "retire growing RTX workspace");
        reset();
    }
    expert_ = false;
    data_ = arena_->take(bytes, false);
    bytes_ = bytes;
}

bool ArenaBuffer::try_expert(std::size_t bytes, std::size_t keep_gap) {
    if (data_) throw std::logic_error("cannot resize a live expert");
    if (!arena_) arena_ = device_arena();
    expert_ = true;
    data_ = arena_->take(bytes, true, keep_gap);
    bytes_ = data_ ? bytes : 0;
    return data_ != nullptr;
}

}
