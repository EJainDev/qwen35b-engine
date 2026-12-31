#pragma once
#include "host_budget.hpp"
#include <cuda_runtime_api.h>

namespace qwen35b {
struct FreePinned {
    std::size_t charge = 0;
    void operator()(void * p) const noexcept {
        if (p && cudaFreeHost(p) == cudaSuccess) {
            host::pinned.fetch_sub(charge, std::memory_order_relaxed);
            host::release(charge);
        }
    }
};
template<class T>
cudaError_t pin(T ** p, std::size_t bytes, unsigned flags, FreePinned & owner) {
    if (bytes > host::capacity) throw std::bad_alloc();
    const auto charge = (bytes + 4095) & ~std::size_t(4095);
    host::acquire(charge);
    const auto status = cudaHostAlloc(reinterpret_cast<void **>(p), bytes, flags);
    if (status != cudaSuccess) host::release(charge);
    else {
        owner.charge = charge;
        host::pinned.fetch_add(charge, std::memory_order_relaxed);
    }
    return status;
}
}
