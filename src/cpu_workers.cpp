#include "cpu_workers.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace qwen35b {
namespace {
constexpr auto stopped = std::numeric_limits<std::size_t>::max();
}

CpuWorkers::CpuWorkers(std::size_t threads) : threads_(threads) {
    if (!threads_) {
        throw std::invalid_argument("CPU workers require at least one thread");
    }
    workers_.reserve(threads_ - 1);
    try {
        for (std::size_t i = 1; i < threads_; ++i) {
            workers_.emplace_back([this] { worker(); });
        }
    } catch (...) {
        stop();
        throw;
    }
}

CpuWorkers::~CpuWorkers() { stop(); }

void CpuWorkers::stop() {
    available_.store(stopped, std::memory_order_release);
    available_.notify_all();
    for (auto & thread : workers_) {
        thread.join();
    }
}

void CpuWorkers::run_slices() {
    // Claim before reading any pass-specific fields. A late worker can
    // safely join the next pass even if its slice count happens to match.
    std::size_t completed = 0;
    auto left = available_.load(std::memory_order_relaxed);
    while (left && left != stopped) {
        if (!available_.compare_exchange_weak(left, left - 1, std::memory_order_acquire,
                std::memory_order_relaxed)) continue;
        const auto first = (left - 1) * grain_;
        work_(context_, first, std::min(first + grain_, count_));
        ++completed;
        left = available_.load(std::memory_order_relaxed);
    }
    // No participant touches the pass again after retiring its slices.
    // Threads which never acquired a slice need not wake up to finish it.
    if (completed && remaining_.fetch_sub(completed, std::memory_order_acq_rel) == completed) {
        remaining_.notify_one();
    }
}

void CpuWorkers::worker() {
    for (;;) {
        available_.wait(0, std::memory_order_relaxed);
        if (available_.load(std::memory_order_relaxed) == stopped) {
            return;
        }
        run_slices();
    }
}

}
