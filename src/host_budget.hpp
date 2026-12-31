#pragma once
#include <atomic>
#include <cstddef>
#include <new>

namespace qwen35b::host {
// One process-wide ledger. The allocator and CUDA pinning paths acquire
// before allocating, and release only after freeing the old allocation.
inline constexpr std::size_t limit = 22'000'000'000ULL;
inline constexpr std::size_t reserve = 256ull << 20; // stacks, C libraries, allocator slack
inline constexpr std::size_t capacity = limit - reserve;
extern std::atomic_size_t used, peak, pinned;
inline std::size_t available() { return capacity - used.load(std::memory_order_relaxed); }
inline void acquire(std::size_t n) {
    auto prior = used.load(std::memory_order_relaxed);
    do {
        if (n > capacity - prior) throw std::bad_alloc();
    } while (!used.compare_exchange_weak(prior, prior + n, std::memory_order_relaxed));
    auto high = peak.load(std::memory_order_relaxed);
    while (high < prior + n && !peak.compare_exchange_weak(high, prior + n, std::memory_order_relaxed)) {}
}
inline void release(std::size_t n) { used.fetch_sub(n, std::memory_order_relaxed); }
}
