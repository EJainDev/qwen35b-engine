#pragma once

#include <atomic>
#include <cstddef>
#include <thread>
#include <type_traits>
#include <vector>

namespace qwen35b {

// Reuse the same workers for every layer. The caller participates in each pass.
class CpuWorkers {
public:
    explicit CpuWorkers(std::size_t threads);
    ~CpuWorkers();

    template<class Work>
    void run(std::size_t count, std::size_t grain, Work && work) {
        if (!count) return;
        count_ = count;
        grain_ = grain;
        context_ = &work;
        work_ = [](const void * context, std::size_t first, std::size_t last) {
            (*static_cast<const std::remove_reference_t<Work> *>(context))(first, last);
        };
        const auto slices = (count - 1) / grain + 1;
        remaining_.store(slices, std::memory_order_relaxed);
        available_.store(slices, std::memory_order_release);
        available_.notify_all();
        run_slices();
        for (auto pending = remaining_.load(std::memory_order_acquire); pending;
                pending = remaining_.load(std::memory_order_acquire)) {
            remaining_.wait(pending, std::memory_order_acquire);
        }
    }

private:
    void run_slices();
    void worker();
    void stop();

    std::size_t count_ = 0;
    std::size_t grain_ = 0;
    const void * context_ = nullptr;
    void (*work_)(const void *, std::size_t, std::size_t) = nullptr;
    alignas(64) std::atomic<std::size_t> available_ = 0;
    alignas(64) std::atomic<std::size_t> remaining_ = 0;
    std::size_t threads_;
    std::vector<std::thread> workers_;
};

}
