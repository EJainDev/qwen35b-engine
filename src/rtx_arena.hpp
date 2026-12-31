#pragma once

#include <cstddef>
#include <memory>

struct CUstream_st;

namespace qwen35b {

class RtxArena;
std::shared_ptr<RtxArena> device_arena();
std::size_t arena_available(const std::shared_ptr<RtxArena> & arena);
std::size_t arena_largest(const std::shared_ptr<RtxArena> & arena);
std::size_t arena_peak(const std::shared_ptr<RtxArena> & arena);
inline constexpr std::size_t cuda_headroom = 320ull * 1024 * 1024;

class ArenaBuffer {
public:
    ArenaBuffer() = default;
    ~ArenaBuffer() { reset(); }
    ArenaBuffer(const ArenaBuffer &) = delete;
    ArenaBuffer & operator=(const ArenaBuffer &) = delete;

    // Bind only when all reads and writes run on this stream.
    void bind_compute(CUstream_st * stream) { compute_ = stream; }
    std::size_t capacity() const { return bytes_; }
    void reserve(std::size_t bytes);
    bool try_expert(std::size_t bytes, std::size_t keep_gap = 0);
    // The owner drains all users before explicitly releasing a buffer.
    void reset() noexcept;
    template<typename T> T * as() const { return static_cast<T *>(data_); }

private:
    std::shared_ptr<RtxArena> arena_;
    void * data_ = nullptr;
    std::size_t bytes_ = 0;
    bool expert_ = false;
    CUstream_st * compute_ = nullptr;
};

}
