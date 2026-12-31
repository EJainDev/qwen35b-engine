#pragma once

#include "rtx_arena.hpp"

#include <cuda_runtime_api.h>
#include <cublas_v2.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <utility>

namespace qwen35b {

inline constexpr unsigned attention_tile_tokens = 32;
inline constexpr unsigned attention_query_heads = 16;
inline constexpr unsigned attention_head_width = 256;
inline constexpr unsigned attention_prepare_blocks = attention_query_heads + 4 + 4 + 1;
inline constexpr unsigned attention_pool_budget = 512;
inline constexpr unsigned attention_pool_id_bits = 18;
inline constexpr unsigned attention_pool_id_mask = (1u << attention_pool_id_bits) - 1;

// Borrowed from the dense result arena until the output GEMM starts.
struct AttentionQueryBatch {
    float * scratch;
    cublasHandle_t blas;
    unsigned row, size;
    static constexpr unsigned limit = 128;
    static std::size_t elements(unsigned rows, unsigned pools);
};

void rtx_batch_pool_selection(const unsigned * scores, unsigned stride, unsigned first_tokens,
        unsigned rows, unsigned * ids, cudaStream_t stream);

struct AttentionTileScale {
    float peak, norm;
};

struct KvCacheStats;
unsigned kv_cache_tokens();

struct alignas(16) KvRows {
    const std::uint8_t * keys;
    const std::uint8_t * values;
};

struct PageView {
    std::uint8_t * keys;
    std::uint8_t * values;
    std::uint8_t * index;
};
struct AttentionWorkspace;

struct KvGather {
    const KvRows * rows = nullptr;
    KvRows staged{};
    unsigned tokens = 0;
};

// Owns packed complete pools and a compact scalar gather buffer. All reads,
// admissions and invalidations use the owning attention layer's stream.
class KvCache {
public:
    KvCache(unsigned context, unsigned tokens, cudaStream_t stream, bool profile);
    static std::size_t bytes(unsigned context, unsigned tokens, bool profile);
    explicit operator bool() const { return slots_ != 0; }
    void truncate(unsigned tokens);
    void collect(KvCacheStats & stats);
    // Consume rows on this stream before admit() can replace their slots.
    KvGather gather(
            const std::uint8_t * keys, const std::uint8_t * values, const unsigned * ids,
            unsigned first, unsigned rows, const unsigned * marks = nullptr,
            std::uint8_t * staged_keys = nullptr, std::uint8_t * staged_values = nullptr, const PageView * pages = nullptr);
    void admit(KvGather gathered);
private:
    ArenaBuffer storage_;
    unsigned pools_, slots_;
    cudaStream_t stream_;
    KvCacheStats * counters_ = nullptr;
    bool overflowed_ = false;
};

class SparseAttentionBackend;
struct SparseAttentionOutput;
struct SparseReadback {
    const float * device;
    std::size_t count;
    const float * mapped = nullptr;
};
struct SparseFlags {
    const float * attention = nullptr;
    const float * residual = nullptr;
    unsigned residual_count = 0;
};
using EnqueueSparseOutput = std::function<SparseReadback(const SparseAttentionOutput &, const float *, SparseFlags)>;
std::unique_ptr<SparseAttentionBackend> make_cuda_attention(std::size_t context, cudaStream_t stream,
        EnqueueSparseOutput enqueue_output, std::shared_ptr<AttentionWorkspace> & workspace);

void rtx_attention_batch(const std::uint8_t * keys, const std::uint8_t * values, const float * queries,
        const unsigned * ids, unsigned first, unsigned rows, float * scratch, std::size_t elements,
        float * output, cudaStream_t stream, KvCache * cache = nullptr, const PageView * pages = nullptr);

void rtx_attention_tiles(const std::uint8_t * keys, const std::uint8_t * values, const float * query,
        const unsigned * selection, unsigned pools, unsigned retained, unsigned count,
        float * partial, AttentionTileScale * scales, float * output, cudaStream_t stream, unsigned heads_per_tile = 0,
        const float * gate = nullptr, KvCache * cache = nullptr, const PageView * pages = nullptr);

// Keys contain a nonnegative float score above the complement of the pool ID.
// A null workspace queries the needed size without launching the selection.
void rtx_select_attention_pools(void * workspace, std::size_t & bytes, const std::uint64_t * keys,
        std::uint64_t * selected, unsigned * pool_ids, unsigned pools, cudaStream_t stream);

void rtx_top_keys(void * workspace, std::size_t & bytes, const std::uint64_t * keys,
        std::uint64_t * selected, unsigned count, unsigned k, cudaStream_t stream);

}
