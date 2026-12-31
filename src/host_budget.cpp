#include "host_budget.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace qwen35b::host {
constinit std::atomic_size_t used{}, peak{}, pinned{};
}

namespace {
struct Header { void * base; std::size_t bytes; };

void * allocate(std::size_t size, std::size_t alignment = alignof(std::max_align_t)) {
    alignment = std::max(alignment, alignof(Header));
    // Include alignment, our header, malloc bookkeeping and rounding. Large
    // allocations can have page granularity. Charge both sides of reallocations.
    const auto rounding = size >= 65536 ? 4096u : 16u;
    if (alignment > qwen35b::host::capacity) throw std::bad_alloc();
    const auto overhead = sizeof(Header) + alignment + 32 + rounding;
    if (size > std::numeric_limits<std::size_t>::max() - overhead) throw std::bad_alloc();
    const auto bytes = (size + overhead) & ~std::size_t(rounding - 1);
    qwen35b::host::acquire(bytes);
    auto * base = std::malloc(size + sizeof(Header) + alignment);
    if (!base) {
        qwen35b::host::release(bytes);
        throw std::bad_alloc();
    }
    const auto addr = reinterpret_cast<std::uintptr_t>(base) + sizeof(Header);
    auto * p = reinterpret_cast<Header *>((addr + alignment - 1) & ~(alignment - 1));
    p[-1] = {base, bytes};
    return p;
}
void deallocate(void * p) noexcept {
    if (!p) return;
    const auto header = static_cast<Header *>(p)[-1];
    std::free(header.base);
    qwen35b::host::release(header.bytes);
}
}

void * operator new(std::size_t n) { return allocate(n); }
void * operator new[](std::size_t n) { return allocate(n); }
void * operator new(std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void * operator new[](std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void operator delete(void * p) noexcept { deallocate(p); }
void operator delete[](void * p) noexcept { deallocate(p); }
void operator delete(void * p, std::size_t) noexcept { deallocate(p); }
void operator delete[](void * p, std::size_t) noexcept { deallocate(p); }
void operator delete(void * p, std::align_val_t) noexcept { deallocate(p); }
void operator delete[](void * p, std::align_val_t) noexcept { deallocate(p); }
void operator delete(void * p, std::size_t, std::align_val_t) noexcept { deallocate(p); }
void operator delete[](void * p, std::size_t, std::align_val_t) noexcept { deallocate(p); }
