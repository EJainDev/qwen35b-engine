#include "qwen35b/attention_history.hpp"
#include "qwen35b/model_archive.hpp"
#include "qwen35b/recurrent_state.hpp"
#include "cuda_stream_guard.cuh"
#include "rtx_attention_tiles.cuh"
#include "rtx_arena.hpp"
#include "nvfp4.hpp"
#include "pinned_memory.cuh"

#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_topk.cuh>
#include <cuda/execution>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <algorithm>
#include <charconv>
#include <map>
#include <cstdlib>
#include <string_view>
#include <stdexcept>
#include <utility>

namespace qwen35b {
namespace {

constexpr unsigned head_width = attention_head_width;
constexpr unsigned query_heads = attention_query_heads;
constexpr unsigned key_heads = 2;
constexpr unsigned index_width = 128;
constexpr unsigned index_heads = 4;
constexpr unsigned pool_width = 4;
constexpr unsigned pool_budget = attention_pool_budget;
constexpr unsigned pool_topk_threshold = 8192;
constexpr unsigned pool_order_threads = 128;
constexpr bool has_pool_topk(unsigned pools) {
    return pools >= pool_topk_threshold && pools <= attention_pool_id_mask + 1;
}
constexpr unsigned tile_tokens = attention_tile_tokens;
constexpr unsigned kv_stride = key_heads * PackedRows::head_bytes(head_width);
constexpr unsigned index_stride = index_width;
constexpr unsigned page_tokens = HistoryPage::tokens;
constexpr unsigned page_pools = page_tokens / pool_width;
constexpr unsigned cache_context = 131072;
constexpr unsigned cache_pools = cache_context / pool_width;
static_assert(kv_stride == 296 && page_tokens % pool_width == 0);
static_assert(page_tokens == 1024 && page_pools * index_stride == page_tokens * 32,
        "update prompt_cache.cpp history budget for a new page layout");
constexpr unsigned max_tiles = (pool_width * pool_budget + pool_width - 2) / tile_tokens + 1;

void check(cudaError_t error, const char * message) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(message) + ": " + cudaGetErrorString(error));
    }
}

template<class T>
class DeviceArray {
public:
    void allocate(std::size_t count) {
        if (!data) {
            storage_.reserve(count * sizeof(T));
            data = storage_.as<T>();
        }
    }

    T * data = nullptr;
private:
    ArenaBuffer storage_;
};

constexpr unsigned head_stride = kv_stride / key_heads;

struct StagedHead {
    float scales[head_width / 16];
    unsigned packed[head_width / 8];

    __device__ void load(const std::uint8_t * head, unsigned lane) {
        const auto * factors = head + sizeof(float);
        packed[lane] = reinterpret_cast<const unsigned *>(factors + head_width / 16)[lane];
        if (lane < head_width / 16) {
            __nv_fp8_e4m3 factor;
            factor.__x = factors[lane];
            scales[lane] = *reinterpret_cast<const float *>(head) * float(factor);
        }
    }

    __device__ float read(unsigned dim) const {
        __nv_fp4_e2m1 code;
        code.__x = (packed[dim / 8] >> (4 * (dim % 8))) & 15;
        return scales[dim / 16] * float(code);
    }
};

__device__ void append_kv(float value, std::uint8_t * head) {
    using Reduction = cub::BlockReduce<float, head_width>;
    __shared__ Reduction::TempStorage scratch;
    __shared__ float global;
    const unsigned column = threadIdx.x;
    float local = fabsf(value);
    for (unsigned shift = 8; shift; shift /= 2) {
        local = fmaxf(local, __shfl_xor_sync(0xffffffff, local, shift));
    }
    const float peak = Reduction(scratch).Reduce(local, cuda::maximum<float>());
    if (!column) {
        global = nvfp4::multiplier(peak);
        *reinterpret_cast<float *>(head) = global;
    }
    __syncthreads();
    auto * scales = head + sizeof(float);
    const auto factor = nvfp4::block_scale(local, global);
    if (column % 16 == 0) scales[column / 16] = factor.__x;
    const unsigned code = nvfp4::encode(value, global * float(factor));
    const unsigned upper = __shfl_xor_sync(0xffffffff, code, 1);
    if (column % 2 == 0) scales[head_width / 16 + column / 2] = code | (upper << 4);
}

__device__ float fp8(const std::uint8_t * row, unsigned column) {
    __nv_fp8_e4m3 x;
    x.__x = row[column];
    return float(x);
}

struct AttentionRotation {
    float cosines[index_width / 2];
    float sines[index_width / 2];
    unsigned pairs;
};

AttentionRotation make_rotation(std::span<const std::array<float, 2>> coefficients) {
    if (coefficients.size() > index_width / 2) {
        throw std::invalid_argument("invalid CUDA attention rotation width");
    }
    AttentionRotation result{};
    result.pairs = coefficients.size();
    for (unsigned i = 0; i < result.pairs; ++i) {
        result.cosines[i] = coefficients[i][0];
        result.sines[i] = coefficients[i][1];
    }
    return result;
}

__device__ float normalize_rotate(float value, const float * gain, unsigned columns, float * normalized,
        const AttentionRotation & rotation) {
    using Reduction = cub::BlockReduce<float, head_width>;
    __shared__ Reduction::TempStorage scratch;
    __shared__ float inverse;
    const auto column = threadIdx.x;
    const auto total = Reduction(scratch).Sum(value * value);
    if (column == 0) {
        inverse = 1.0f / sqrtf(total / float(columns) + token_epsilon);
    }
    __syncthreads();
    normalized[column] = column < columns ? value * (inverse * gain[column]) : 0.0f;
    __syncthreads();
    if (column >= 2 * rotation.pairs) {
        return normalized[column];
    }
    const auto pair = column % rotation.pairs;
    const auto first = normalized[pair];
    const auto second = normalized[pair + rotation.pairs];
    return column < rotation.pairs ? fmaf(first, rotation.cosines[pair], -second * rotation.sines[pair]) :
            fmaf(first, rotation.sines[pair], second * rotation.cosines[pair]);
}

__device__ void append_fp8(float value, std::uint8_t * row) {
    row[threadIdx.x] = __nv_fp8_e4m3(value).__x;
}

constexpr unsigned prepare_blocks = query_heads + 2 * key_heads + index_heads + 1;
static_assert(prepare_blocks == attention_prepare_blocks);

__global__ void prepare_attention(SparseDeviceInput input, __grid_constant__ const AttentionRotation rotation,
        __grid_constant__ const AttentionRotation pool_rotation, unsigned position, float * query, float * gate,
        float * index_query, std::uint8_t * key, std::uint8_t * value, std::uint8_t * raw_index,
        std::uint8_t * pooled_index, float * validity) {
    __shared__ float normalized[head_width];
    const unsigned column = threadIdx.x;
    unsigned head = blockIdx.x;
    bool invalid = false;
    if (input.history_only && (head < query_heads ||
            (head >= query_heads + 2 * key_heads && head < query_heads + 2 * key_heads + index_heads))) {
        if (!column) validity[head] = 0;
        return;
    }
    if (head < query_heads) {
        const unsigned offset = head * head_width;
        const auto raw = input.query_gate[2 * offset + column];
        const auto signal = input.query_gate[2 * offset + head_width + column];
        const auto q = normalize_rotate(raw, input.query_gain, head_width, normalized, rotation);
        query[offset + column] = q;
        gate[offset + column] = signal;
        invalid = !isfinite(q) || !isfinite(signal);
    } else if ((head -= query_heads) < key_heads) {
        const auto k = normalize_rotate(input.key[head * head_width + column], input.key_gain,
                head_width, normalized, rotation);
        append_kv(k, key + head * (kv_stride / key_heads));
        invalid = !isfinite(k);
    } else if ((head -= key_heads) < key_heads) {
        const auto v = input.value[head * head_width + column];
        append_kv(v, value + head * (kv_stride / key_heads));
        invalid = !isfinite(v);
    } else if ((head -= key_heads) < index_heads) {
        const auto raw = column < index_width ? input.index_query[head * index_width + column] : 0.0f;
        const auto i = normalize_rotate(raw, input.index_query_gain, index_width, normalized, rotation);
        if (column < index_width) {
            index_query[head * index_width + column] = i;
            invalid = !isfinite(i);
        }
    } else {
        if (column < index_width) {
            const auto raw = input.index_key[column];
            append_fp8(raw, raw_index + (position % pool_width) * index_stride);
            invalid = !isfinite(raw);
        }
        if ((position + 1) % pool_width == 0) {
            __syncthreads();
            float pooled = 0;
            if (column < index_width) {
                for (unsigned row = 0; row < pool_width; ++row) {
                    pooled += fp8(raw_index + row * index_stride, column);
                }
            }
            const auto i = normalize_rotate(pooled / pool_width, input.index_pool_gain, index_width, normalized,
                    pool_rotation);
            if (column < index_width) {
                append_fp8(i, pooled_index);
                invalid |= !isfinite(i);
            }
        }
    }
    const auto block_invalid = __syncthreads_or(invalid);
    if (column == 0) {
        validity[blockIdx.x] = block_invalid;
    }
}

__device__ float warp_sum(float value) {
    for (int step = 16; step; step /= 2) {
        value += __shfl_down_sync(0xffffffff, value, step);
    }
    return value;
}

template<bool ranked>
__global__ void score_pools(const PageView * pages, const float * query, unsigned count,
        float * scores, unsigned * ids, std::uint64_t * ranked_keys) {
    const unsigned pool = blockIdx.x * 16 + threadIdx.x / 8;
    const unsigned lane = threadIdx.x % 8;
    if (pool >= count) {
        return;
    }
    const auto * row = pages[pool / page_pools].index + pool % page_pools * index_stride;
    query += blockIdx.y * index_heads * index_width;
    // Eight lanes per pool. Each aligned 32-byte group supplies four
    // E4M3 dimensions per lane for all four query heads.
    float dots[index_heads][4]{};
    #pragma unroll
    for (unsigned base = 0; base < index_width; base += 32) {
        const auto word = reinterpret_cast<const unsigned *>(row + base)[lane];
        // Every E4M3 value is exactly representable in binary16. Keep the
        // original FP32 accumulation, loading each aligned query quartet once.
        const auto lo = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(word & 0xffff, __NV_E4M3)));
        const auto hi = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(word >> 16, __NV_E4M3)));
        #pragma unroll
        for (unsigned head = 0; head < index_heads; ++head) {
            const auto q = reinterpret_cast<const float4 *>(query + head * index_width + base)[lane];
            dots[head][0] = fmaf(lo.x, q.x, dots[head][0]);
            dots[head][1] = fmaf(lo.y, q.y, dots[head][1]);
            dots[head][2] = fmaf(hi.x, q.z, dots[head][2]);
            dots[head][3] = fmaf(hi.y, q.w, dots[head][3]);
        }
    }
    float score = 0;
    const unsigned mask = 0xffu << (threadIdx.x % 32 / 8 * 8);
    #pragma unroll
    for (unsigned head = 0; head < index_heads; ++head) {
        const auto * d = dots[head];
        float sum = (d[0] + d[2]) + (d[1] + d[3]);
        for (unsigned step = 4; step; step /= 2) {
            sum += __shfl_down_sync(mask, sum, step, 8);
        }
        score += fmaxf(0, sum);
    }
    if (lane == 0) {
        if constexpr (ranked) {
            ranked_keys[pool] = (std::uint64_t(__float_as_uint(score)) << attention_pool_id_bits) |
                    (attention_pool_id_mask - pool);
        } else {
            scores[blockIdx.y * count + pool] = score;
            if (ids) ids[pool] = pool;
        }
    }
}

__global__ void unpack_index(const PageView * pages, float * expanded, unsigned pools) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < pools * index_width) {
        expanded[i] = fp8(pages[i / (index_width * page_pools)].index, i % (index_width * page_pools));
    }
}

__global__ void sum_index_heads(const float * dots, unsigned stride, unsigned * scores) {
    const unsigned pool = blockIdx.x * blockDim.x + threadIdx.x;
    if (pool < stride) {
        const auto offset = blockIdx.y * stride;
        float score = 0;
        for (unsigned i = 0; i < index_heads; ++i) {
            score += fmaxf(0, dots[offset * index_heads + i * stride + pool]);
        }
        scores[offset + pool] = __float_as_uint(score);
    }
}

// Each CTA handles one causal query. Composite keys make the cutoff
// unambiguous even if every pool scores zero. Only the winners need sorting.
constexpr unsigned select_threads = 256;
__global__ void select_rows(const unsigned * scores, unsigned stride, unsigned first_tokens, unsigned * ids) {
    using Scan = cub::BlockScan<unsigned, select_threads>;
    constexpr auto items = pool_budget / select_threads;
    using Sort = cub::BlockRadixSort<std::uint64_t, select_threads, items>;
    __shared__ union {
        Scan::TempStorage scan;
        Sort::TempStorage sort;
    } workspace;
    __shared__ unsigned histogram[256], remaining, found;
    __shared__ std::uint64_t cutoff, winners[pool_budget];
    const unsigned tid = threadIdx.x;
    const unsigned count = (first_tokens + blockIdx.x) / pool_width;
    scores += blockIdx.x * stride;
    const auto key = [&](unsigned pool) {
        return (std::uint64_t(scores[pool]) << attention_pool_id_bits) | (attention_pool_id_mask - pool);
    };
    if (tid == 0) {
        remaining = pool_budget;
        cutoff = 0;
        found = 0;
    }
    for (int shift = 48; shift >= 0; shift -= 8) {
        histogram[tid] = 0;
        __syncthreads();
        const auto prefix = cutoff >> (shift + 8);
        const auto rank = remaining;
        for (unsigned pool = tid; pool < count; pool += select_threads) {
            const auto value = key(pool);
            if ((value >> (shift + 8)) == prefix) {
                const unsigned bin = 255u - ((value >> shift) & 255);
                const auto peers = __match_any_sync(__activemask(), bin);
                if ((tid & 31) == __ffs(peers) - 1) {
                    atomicAdd(&histogram[bin], __popc(peers));
                }
            }
        }
        __syncthreads();
        const unsigned n = histogram[tid];
        unsigned before;
        Scan(workspace.scan).ExclusiveSum(n, before);
        if (before < rank && before + n >= rank) {
            cutoff |= std::uint64_t(255 - tid) << shift;
            remaining = before + n == rank ? 0 : rank - before;
        }
        __syncthreads();
        if (!remaining) {
            break;
        }
    }
    for (unsigned pool = tid; pool < count; pool += select_threads) {
        const auto value = key(pool);
        if (value >= cutoff) {
            winners[atomicAdd(&found, 1u)] = value;
        }
    }
    __syncthreads();
    std::uint64_t keys[items];
    for (unsigned i = 0; i < items; ++i) {
        keys[i] = winners[i * select_threads + tid];
    }
    Sort(workspace.sort).SortDescendingBlockedToStriped(keys, 0, 32 + attention_pool_id_bits);
    for (unsigned i = 0; i < items; ++i) {
        ids[blockIdx.x * pool_budget + i * select_threads + tid] = attention_pool_id_mask - (keys[i] & attention_pool_id_mask);
    }
}

__global__ void order_selected_pools(const std::uint64_t * selected, unsigned * ids) {
    constexpr auto items = pool_budget / pool_order_threads;
    using Sort = cub::BlockRadixSort<std::uint64_t, pool_order_threads, items>;
    __shared__ Sort::TempStorage workspace;
    std::uint64_t keys[items];
    for (unsigned i = 0; i < items; ++i) {
        keys[i] = selected[i * pool_order_threads + threadIdx.x];
    }
    Sort(workspace).SortDescendingBlockedToStriped(keys, 0, 32 + attention_pool_id_bits);
    for (unsigned i = 0; i < items; ++i) {
        ids[i * pool_order_threads + threadIdx.x] = attention_pool_id_mask - (keys[i] & attention_pool_id_mask);
    }
}

__device__ unsigned token_index(unsigned selected, const unsigned * pools, unsigned complete, unsigned retained) {
    if (selected >= retained * pool_width) {
        return selected + (complete - retained) * pool_width;
    }
    return pools ? pools[selected / pool_width] * pool_width + selected % pool_width : selected;
}

// Selections are whole pools except for each row's causal tail. The longest
// requested prefix of each pool is therefore exactly the union of its rows.
template<bool count_uses>
__global__ void mark_pools(const unsigned * ids, unsigned first, unsigned * lengths) {
    const auto row = blockIdx.x;
    for (unsigned i = threadIdx.x; i < pool_budget; i += blockDim.x) {
        auto * mark = lengths + ids[row * pool_budget + i];
        // The low two bits hold the longest incomplete tail until a full
        // selection arrives. Once complete, only the upper bits matter.
        if constexpr (count_uses) atomicAdd(mark, pool_width);
        else atomicMax(mark, pool_width);
    }
    const auto tokens = first + row;
    if (!threadIdx.x && tokens % pool_width) {
        atomicMax(lengths + tokens / pool_width, tokens % pool_width);
    }
}

__global__ void gather_pools(const unsigned * lengths, const unsigned * keys, const unsigned * values,
        unsigned * staged_keys, unsigned * staged_values) {
    constexpr unsigned words = kv_stride / sizeof(unsigned);
    const auto count = lengths[blockIdx.x] * words;
    const auto base = blockIdx.x * pool_width * words;
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x) {
        staged_keys[base + i] = keys[base + i];
        staged_values[base + i] = values[base + i];
    }
}

constexpr unsigned scales_per_row = max_tiles * query_heads;
constexpr unsigned tile_elements = scales_per_row * (head_width + sizeof(AttentionTileScale) / sizeof(float));
constexpr unsigned tile_rows = 8;
constexpr unsigned pool_elements = 1 + 2 * pool_width * kv_stride / sizeof(float);

constexpr unsigned ways = 8;
constexpr unsigned pool_bytes = pool_width * kv_stride;
constexpr unsigned cache_limit = 16384;

struct PoolUsage {
    unsigned slot;   // one-based, zero on a miss
    unsigned source; // one-based staged pool, only valid until admission
    unsigned last;
    float frequency;
};

struct CacheView {
    PoolUsage * usage;
    unsigned * tags; // one-based pool IDs
    uint2 * keys;
    uint2 * values;
    unsigned slots;
    KvCacheStats * stats;
    KvRows * rows;
    unsigned * active_count;
    unsigned * counts;
    unsigned * active;
    unsigned * misses;
    unsigned rounds; // capacity intervals covering the history
};

// All pool starts are 16-byte aligned, but an odd tail has only 8-byte alignment.
constexpr unsigned vectors = pool_bytes / sizeof(uint2);
__device__ void copy_pool(uint2 * dst_k, uint2 * dst_v, const uint2 * src_k, const uint2 * src_v,
        unsigned count, unsigned lane, unsigned stride) {
    for (unsigned i = lane; i < count; i += stride) {
        dst_k[i] = src_k[i];
        dst_v[i] = src_v[i];
    }
}

// Above the hot cache range, gather each selected pool once. All eight
// query heads then read the compact copy instead of repeatedly fetching
// K/V over PCIe. The tail has no ranked ID and may be shorter than a pool.
__global__ void gather_selected(const PageView * pages, const unsigned * ids, unsigned tokens,
        uint2 * keys, uint2 * values) {
    const auto dst = blockIdx.x;
    const unsigned pool = dst < pool_budget ? ids[dst] : tokens / pool_width;
    const auto src = pages[pool / page_pools];
    const auto offset = (pool % page_pools) * vectors;
    const auto length = dst < pool_budget ? pool_width : tokens % pool_width;
    copy_pool(keys + dst * vectors, values + dst * vectors,
            reinterpret_cast<const uint2 *>(src.keys) + offset,
            reinterpret_cast<const uint2 *>(src.values) + offset,
            length * (kv_stride / sizeof(uint2)), threadIdx.x, blockDim.x);
}

template<bool compact>
__global__ void gather_cached(CacheView cache, const uint2 * keys, const uint2 * values,
        const unsigned * ids, const unsigned * marks, unsigned first, unsigned tokens,
        uint2 * staged_keys, uint2 * staged_values, bool direct, const PageView * pages) {
    // One warp resolves a pool. Hits never touch either staging buffer.
    const unsigned lane = threadIdx.x % 32;
    const unsigned dst = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const unsigned complete = tokens / pool_width;
    const unsigned retained = min(complete, pool_budget);
    if (dst >= (compact ? retained : complete) + (tokens % pool_width != 0)) return;
    // Scalar attention resolves directly in selection order. Batched attention
    // keeps original offsets for every query's ordered IDs.
    const unsigned pool = compact ? token_index(dst * pool_width, ids, complete, retained) / pool_width : dst;
    unsigned uses, length;
    if (compact || !marks) {
        length = min(pool_width, tokens - pool * pool_width);
        uses = length == pool_width ? tokens - max(first, (pool + 1) * pool_width) + 1 : 0;
    } else {
        const auto mark = marks[pool];
        if (!mark) return;
        uses = mark / pool_width;
        length = uses ? pool_width : mark;
    }
    const unsigned slot = uses ? cache.usage[pool].slot : 0;
    auto * k = staged_keys + dst * vectors;
    auto * v = staged_values + dst * vectors;
    const bool populate = direct && uses && !slot;
    unsigned target = 0;
    if (slot || populate) {
        // Before overflow each pool owns a unique way. Load cold rows
        // straight into that way, without a second copy through scratch.
        const auto sets = cache.slots / ways;
        target = slot ? slot - 1 : (pool % sets) * ways + pool / sets;
        k = cache.keys + target * vectors;
        v = cache.values + target * vectors;
    }
    if (!slot) {
        const auto offset = (pages ? pool % page_pools : pool) * vectors;
        if (pages) {
            keys = reinterpret_cast<const uint2 *>(pages[pool / page_pools].keys);
            values = reinterpret_cast<const uint2 *>(pages[pool / page_pools].values);
        }
        copy_pool(k, v, keys + offset, values + offset,
                length * (kv_stride / sizeof(uint2)), lane, 32);
        // Complete the warp's slot reads before publishing a new mapping.
        __syncwarp();
    }
    if (!lane) {
        if (populate) {
            cache.usage[pool].slot = target + 1;
            cache.tags[target] = pool + 1;
            if (cache.stats) atomicAdd(&cache.stats->admissions, 1ull);
        }
        cache.rows[dst] = {reinterpret_cast<const std::uint8_t *>(k), reinterpret_cast<const std::uint8_t *>(v)};
        if (uses) {
            auto & entry = cache.usage[pool];
            const unsigned age = tokens - min(tokens, entry.last);
            const float decay = exp2f(-float(age) / 640.f);
            // Mean selection probability in this group, with a 640-query half-life.
            const float rate = float(uses) / float(tokens - first + 1);
            entry.frequency = entry.frequency * decay + rate * (1.f - exp2f(-float(tokens - first + 1) / 640.f));
            entry.last = tokens;
            if (!slot && !direct) {
                entry.source = dst + 1;
                const unsigned set = cache.slots % ways ? pool % cache.slots / ways : pool % (cache.slots / ways);
                const unsigned index = atomicAdd(cache.counts + set, 1u);
                if (!index) cache.active[atomicAdd(cache.active_count, 1u)] = set;
                cache.misses[set * ways * cache.rounds + index] = pool;
            }
        }
        if (cache.stats) {
            atomicAdd(slot ? &cache.stats->hits : &cache.stats->misses, 1ull);
            if (!slot) atomicAdd(&cache.stats->host_bytes, 2ull * length * kv_stride);
        }
    }
}

__device__ unsigned cache_priority(unsigned id, PoolUsage usage, unsigned tokens) {
    const float age = float(tokens - min(tokens, usage.last));
    const float score = 0.85f * usage.frequency * exp2f(-age / 640.f) + 0.15f * exp2f(-age / 160.f);
    // Reserve zero for empty slots. Smaller IDs win equal scores.
    return (__float2uint_rn(fminf(score, 1.f) * 65535.f) << 16) | (65535 - id);
}

// One block owns a set. The first warp merges all of its misses with the
// resident ways. Only final winners are copied, after all gathers have finished.
__global__ void admit_pools(CacheView cache, const uint2 * keys, const uint2 * values, unsigned tokens) {
    if (blockIdx.x >= *cache.active_count) return;
    const unsigned set = cache.active[blockIdx.x];
    const unsigned base = set * ways;
    const unsigned lane = threadIdx.x;
    __shared__ unsigned sources[ways];
    if (lane < 32) {
        const bool valid = lane < ways && base + lane < cache.slots;
        const unsigned tag = valid ? cache.tags[base + lane] : 0;
        unsigned priority = valid ? 0 : ~0u;
        if (tag) priority = cache_priority(tag - 1, cache.usage[tag - 1], tokens);
        unsigned source = 0;
        // The append order can vary. The score includes the pool ID so
        // the winning set is independent of the order of these batches.
        const unsigned count = cache.counts[set];
        for (unsigned start = 0; start < count; start += 32) {
            unsigned candidate = 0, staged = 0;
            if (start + lane < count) {
                const auto id = cache.misses[base * cache.rounds + start + lane];
                const auto usage = cache.usage[id];
                staged = usage.source;
                candidate = cache_priority(id, usage, tokens);
            }
            for (;;) {
                const unsigned best = __reduce_max_sync(0xffffffff, candidate);
                const unsigned worst = __reduce_min_sync(0xffffffff, priority);
                if (best <= worst) break;
                const auto winner = __ffs(__ballot_sync(0xffffffff, candidate == best)) - 1;
                const auto victim = __ffs(__ballot_sync(0xffffffff, priority == worst)) - 1;
                const auto src = __shfl_sync(0xffffffff, staged, winner);
                if (lane == victim) {
                    priority = best;
                    source = src;
                }
                if (lane == winner) candidate = 0;
            }
        }
        if (lane < ways) sources[lane] = source;
        if (source) {
            const auto id = 65535 - (priority & 65535);
            if (tag) cache.usage[tag - 1].slot = 0;
            cache.usage[id].slot = base + lane + 1;
            cache.tags[base + lane] = id + 1;
            if (cache.stats) {
                atomicAdd(&cache.stats->admissions, 1ull);
                if (tag) atomicAdd(&cache.stats->evictions, 1ull);
            }
        }
    }
    __syncthreads();
    for (unsigned way = 0; way < ways; ++way) {
        if (!sources[way]) continue;
        const auto src = (sources[way] - 1) * vectors;
        const auto dst = (base + way) * vectors;
        copy_pool(cache.keys + dst, cache.values + dst, keys + src, values + src, vectors, threadIdx.x, blockDim.x);
    }
}

__global__ void invalidate_tags(unsigned * tags, unsigned slots, unsigned complete) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < slots && tags[i] > complete) tags[i] = 0;
}

template<unsigned heads_per_tile, bool batch = false>
__global__ void attend_tiles(const std::uint8_t * keys, const std::uint8_t * values, const float * query,
        const unsigned * pools, unsigned complete, unsigned retained, unsigned count, float * partial,
        AttentionTileScale * normalizers, const KvRows * rows, const PageView * pages) {
    static_assert(query_heads / key_heads % heads_per_tile == 0);
    const unsigned first_head = blockIdx.y * heads_per_tile;
    const unsigned key_head = first_head / (query_heads / key_heads);
    const unsigned begin = blockIdx.x * tile_tokens;
    if constexpr (batch) {
        // In batched mode count is the causal sequence length of the first row.
        complete = (count + blockIdx.z) / pool_width;
        retained = min(complete, pool_budget);
        count = retained * pool_width + (count + blockIdx.z) % pool_width;
        if (begin >= count) {
            return;
        }
        if (pools) pools += blockIdx.z * pool_budget;
        query += blockIdx.z * 2 * query_heads * head_width;
        partial += blockIdx.z * query_heads * max_tiles * head_width;
        normalizers += blockIdx.z * query_heads * max_tiles;
    }
    const unsigned lane = threadIdx.x % 32;
    const unsigned warp = threadIdx.x / 32;
    __shared__ float scores[heads_per_tile][tile_tokens];
    // Each warp stages a contiguous packed head and computes its 16 scales
    // once. The output threads reuse them without reloading the row headers.
    __shared__ StagedHead k_tile[tile_tokens], v_tile[tile_tokens];
    const unsigned valid = min(tile_tokens, count - begin);
    #pragma unroll
    for (unsigned i = warp; i < tile_tokens; i += head_width / 32) {
        if (i < valid) {
            const auto token = token_index(begin + i, pools, complete, retained);
            KvRows src{keys, values};
            unsigned local = token;
            if (rows) {
                src = rows[token / pool_width];
                local %= pool_width;
            } else if (pages) {
                const auto page = pages[token / page_tokens];
                src = {page.keys, page.values};
                local %= page_tokens;
            }
            const auto offset = local * kv_stride + key_head * head_stride;
            k_tile[i].load(src.keys + offset, lane);
            v_tile[i].load(src.values + offset, lane);
        }
    }
    __syncwarp();
    if (valid == tile_tokens) {
        // Each warp works on four positions concurrently. Reuse each query
        // load for all four dots, keeping the scalar FMA and reduction order.
        constexpr unsigned warps = head_width / 32;
        constexpr unsigned rows = tile_tokens / warps;
        float sums[rows][heads_per_tile]{};
        #pragma unroll
        for (unsigned dim = lane; dim < head_width; dim += 32) {
            float k[rows];
            #pragma unroll
            for (unsigned r = 0; r < rows; ++r) {
                k[r] = k_tile[warp + r * warps].read(dim);
            }
            #pragma unroll
            for (unsigned h = 0; h < heads_per_tile; ++h) {
                const float q = query[(first_head + h) * head_width + dim];
                #pragma unroll
                for (unsigned r = 0; r < rows; ++r) {
                    sums[r][h] = fmaf(q, k[r], sums[r][h]);
                }
            }
        }
        #pragma unroll
        for (unsigned r = 0; r < rows; ++r) {
            #pragma unroll
            for (unsigned h = 0; h < heads_per_tile; ++h) {
                const auto dot = warp_sum(sums[r][h]);
                if (!lane) {
                    scores[h][warp + r * warps] = dot * 0.0625f;
                }
            }
        }
    } else for (unsigned i = warp; i < tile_tokens; i += head_width / 32) {
        float dots[heads_per_tile]{};
        if (begin + i < count) {
            for (unsigned dim = lane; dim < head_width; dim += 32) {
                const float key = k_tile[i].read(dim);
                #pragma unroll
                for (unsigned h = 0; h < heads_per_tile; ++h) {
                    dots[h] = fmaf(query[(first_head + h) * head_width + dim], key, dots[h]);
                }
            }
        }
        #pragma unroll
        for (unsigned h = 0; h < heads_per_tile; ++h) {
            const auto dot = warp_sum(dots[h]);
            if (lane == 0) {
                scores[h][i] = begin + i < count ? dot * 0.0625f : -CUDART_INF_F;
            }
        }
    }
    __syncthreads();

    const auto first_tile = first_head * gridDim.x + blockIdx.x;
    if (warp < heads_per_tile) {
        const float score = scores[warp][lane];
        float peak = score;
        for (int step = 16; step; step /= 2) {
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, step));
        }
        const auto weight = expf(score - peak);
        const auto norm = warp_sum(weight);
        scores[warp][lane] = weight;
        if (lane == 0) {
            normalizers[first_tile + warp * gridDim.x] = {peak, norm};
        }
    }
    __syncthreads();

    const unsigned dim = threadIdx.x;
    float output[heads_per_tile]{};
    #pragma unroll 4
    for (unsigned i = 0; i < valid; ++i) {
        const float value = v_tile[i].read(dim);
        #pragma unroll
        for (unsigned h = 0; h < heads_per_tile; ++h) {
            output[h] = fmaf(scores[h][i], value, output[h]);
        }
    }
    #pragma unroll
    for (unsigned h = 0; h < heads_per_tile; ++h) {
        partial[(first_tile + h * gridDim.x) * head_width + dim] = output[h];
    }
}

template<bool batch = false>
__global__ void reduce_tiles(const float * partial, const AttentionTileScale * normalizers, unsigned count,
        float * output, const float * gate) {
    const unsigned head = blockIdx.x;
    const unsigned stride = batch ? max_tiles : count;
    if constexpr (batch) {
        const auto tokens = count + blockIdx.y;
        const auto selected = min(tokens / pool_width, pool_budget) * pool_width + tokens % pool_width;
        count = (selected + tile_tokens - 1) / tile_tokens;
        partial += blockIdx.y * query_heads * max_tiles * head_width;
        normalizers += blockIdx.y * query_heads * max_tiles;
        output += blockIdx.y * query_heads * head_width;
        gate += blockIdx.y * query_heads * head_width * 2;
    }
    const auto * tiles = normalizers + head * stride;
    __shared__ float weights[max_tiles];
    __shared__ float norm;
    if (threadIdx.x == 0) {
        float peak = -CUDART_INF_F;
        for (unsigned i = 0; i < count; ++i) {
            peak = fmaxf(peak, tiles[i].peak);
        }
        norm = 0;
        for (unsigned i = 0; i < count; ++i) {
            weights[i] = expf(tiles[i].peak - peak);
            norm = fmaf(weights[i], tiles[i].norm, norm);
        }
    }
    __syncthreads();
    const auto * row = partial + head * stride * head_width;
    float sum = 0;
    for (unsigned i = 0; i < count; ++i) {
        sum = fmaf(weights[i], row[i * head_width + threadIdx.x], sum);
    }
    const auto index = head * head_width + threadIdx.x;
    float value = sum / norm;
    if (gate) {
        const float signal = gate[index];
        const float exponent = expf(-fabsf(signal));
        value *= (signal >= 0.0f ? 1.0f : exponent) / (1.0f + exponent);
    }
    output[index] = value;
}

struct PageAllocation final : HistoryPage {
    ArenaBuffer storage;
    std::unique_ptr<std::uint8_t, FreePinned> host;
};

} // namespace

std::shared_ptr<HistoryPage> allocate_history_page(unsigned layers, bool device) {
    auto p = std::make_shared<PageAllocation>();
    p->device = device;
    const auto bytes = layers * page_tokens * 2 * kv_stride;
    const auto index_bytes = layers * page_pools * index_stride;
    p->storage.reserve(index_bytes + (device ? bytes : 0));
    p->index = p->storage.as<std::uint8_t>();
    if (device) p->kv = p->index + index_bytes;
    else {
        std::uint8_t * rows = nullptr;
        check(pin(&rows, bytes, cudaHostAllocMapped, p->host.get_deleter()), "pin shared KV page");
        p->host.reset(rows);
        check(cudaHostGetDevicePointer(&p->kv, rows, 0), "map shared KV page");
    }
    return p;
}

// One workspace per compute stream, shared across agents and layers.
// No transfer stream can borrow these buffers. Stream order protects GPU
// reuse, and every host staging use ends with a completion fence.
struct AttentionWorkspace {
    DeviceArray<std::uint8_t> sort_storage_, long_kv_;
    DeviceArray<float> device_input_, output_, scores_, ordered_scores_, partial_, prepared_validity_;
    DeviceArray<unsigned> pool_ids_, ordered_ids_;
    DeviceArray<std::uint64_t> ranked_keys_, top_keys_;
    DeviceArray<AttentionTileScale> normalizers_;
    std::unique_ptr<float, FreePinned> host_input_, host_output_;
    std::size_t host_output_capacity_ = 0, sort_bytes_ = 0, select_bytes_ = 0;
    bool initialized_ = false;
};
namespace {

class RtxAttention final : public SparseAttentionBackend {
public:
    RtxAttention(std::size_t context, cudaStream_t stream, EnqueueSparseOutput enqueue_output,
            std::shared_ptr<AttentionWorkspace> workspace) :
        context_(context), stream_(stream), enqueue_output_(std::move(enqueue_output)),
        workspace_(std::move(workspace)), cache_tokens_(kv_cache_tokens()) {
        table_.allocate((context + page_tokens - 1) / page_tokens);
        // Keep the preceding raw pool intact across a two-token speculative suffix.
        raw_index_.allocate(2 * pool_width * index_stride);
    }
    ~RtxAttention() override {
        // Even an unused sequence can have cache initialization in flight.
        cudaStreamSynchronize(stream_);
    }

    void bind_history(const HistoryPages & pages, unsigned layer) override {
        if (pages.empty()) {
            check(cudaStreamSynchronize(stream_), "retire shared history pages");
            views_.clear();
            cache_.reset();
            return;
        }
        if (pages.size() > (context_ + page_tokens - 1) / page_tokens)
            throw std::invalid_argument("oversized history table");
        const auto old = views_.size();
        views_.reserve(pages.size());
        for (auto i = old; i < pages.size(); ++i) {
            auto * k = pages[i]->kv + layer * 2 * page_tokens * kv_stride;
            views_.push_back({k, k + page_tokens * kv_stride, pages[i]->index + layer * page_pools * index_stride});
        }
        if (old != views_.size()) {
            try {
                check(cudaMemcpyAsync(table_.data + old, views_.data() + old, (views_.size() - old) * sizeof(PageView),
                        cudaMemcpyHostToDevice, stream_), "publish history pages");
                check(cudaStreamSynchronize(stream_), "finish publishing history pages");
            } catch (...) {
                views_.resize(old);
                throw;
            }
        }
    }

    void ensure(std::size_t tokens) {
        if (tokens <= views_.size() * page_tokens) return;
        // Standalone layer users have no inference scheduler.
        if (views_.size() != local_.size() || tokens > context_)
            throw std::logic_error("missing reserved history page");
        while (local_.size() * page_tokens < tokens) local_.push_back(allocate_history_page(1, false));
        bind_history(local_, 0);
    }

    void append_seed(const PackedRows & keys, const PackedRows & values, const PackedRows & index) {
        ensure(keys.rows());
        auto copy = [&](const PackedRows & src, std::size_t first, unsigned stride, unsigned count,
                std::uint8_t * PageView::* member) {
            while (first < src.rows()) {
                const auto row = first % count;
                const auto n = std::min(src.rows() - first, count - row);
                check(cudaMemcpyAsync(views_[first / count].*member + row * stride, src.packed().data() + first * stride,
                        n * stride, cudaMemcpyDefault, stream_), "seed paged attention");
                first += n;
            }
        };
        copy(keys, copied_tokens_, kv_stride, page_tokens, &PageView::keys);
        copy(values, copied_tokens_, kv_stride, page_tokens, &PageView::values);
        copy(index, copied_pools_, index_stride, page_pools, &PageView::index);
    }

    std::vector<float> attend(std::span<const float> query, std::span<const float> index_query,
            const PackedRows & keys, const PackedRows & values, const PackedRows & pooled_index,
            SparseAttentionOutput output) override {
        if (query.size() != head_width * query_heads || index_query.size() != index_width * index_heads) {
            throw std::invalid_argument("invalid Qwen4 CUDA attention shape");
        }
        if (output.projection && (output.gate.size() != query.size() || output.projection->axes.size() != 2 ||
                output.projection->columns() != query.size() || !output.projection->rows())) {
            throw std::invalid_argument("invalid Qwen4 CUDA attention output projection shape");
        }
        const CudaStreamGuard stream_guard(stream_);
        initialize();
        const auto tokens = unsigned(keys.rows());
        const auto complete = unsigned(pooled_index.rows());
        append_seed(keys, values, pooled_index);
        const auto retained = std::min(pool_budget, complete);
        auto * next = std::ranges::copy(query, workspace_->host_input_.get()).out;
        const float * gate = nullptr;
        if (output.projection) {
            gate = workspace_->device_input_.data + (next - workspace_->host_input_.get());
            next = std::ranges::copy(output.gate, next).out;
        }
        const auto * device_index = workspace_->device_input_.data + (next - workspace_->host_input_.get());
        if (retained < complete) {
            next = std::ranges::copy(index_query, next).out;
        }
        check(cudaMemcpyAsync(workspace_->device_input_.data, workspace_->host_input_.get(), (next - workspace_->host_input_.get()) * sizeof(float),
                cudaMemcpyHostToDevice, stream_), "upload CUDA sparse attention inputs");
        return finish(tokens, complete, gate, device_index, output);
    }

    std::vector<float> attend_device(const SparseDeviceInput & input, const SparseAttentionSeed & seed,
            std::size_t position, std::span<const std::array<float, 2>> rotation,
            std::span<const std::array<float, 2>> pool_rotation, SparseAttentionOutput output) override {
        if (position >= context_ || !output.projection || position != (device_history_ ? copied_tokens_ : seed.keys.rows()) ||
                ((position + 1) % pool_width == 0 && pool_rotation.size() != rotation.size())) {
            throw std::invalid_argument("invalid CUDA device attention position");
        }
        const CudaStreamGuard stream_guard(stream_);
        initialize();
        workspace_->prepared_validity_.allocate(prepare_blocks);
        const unsigned tokens = position + 1;
        const unsigned complete = tokens / pool_width;
        auto * raw = raw_index_.data + ((position / pool_width) & 1) * pool_width * index_stride;
        if (!device_history_) {
            append_seed(seed.keys, seed.values, seed.pooled_index);
            const auto pending = seed.raw_index.packed().last(position % pool_width * index_stride);
            copy_added(raw, pending, 0);
        }
        const auto * batch = input.query_batch;
        auto * query = batch ? batch->scratch + batch->row * 2 * query_heads * head_width : workspace_->device_input_.data;
        auto * gate = query + head_width * query_heads;
        auto * index_query = batch ? batch->scratch + batch->size * 2 * query_heads * head_width +
                batch->row * index_width * index_heads : gate + head_width * query_heads;
        ensure(tokens);
        const auto & page = views_[position / page_tokens];
        const auto offset = position % page_tokens * kv_stride;
        auto * pooled = tokens % pool_width == 0 ? page.index + (complete - 1) % page_pools * index_stride : nullptr;
        prepare_attention<<<prepare_blocks, head_width, 0, stream_>>>(input, make_rotation(rotation), make_rotation(pool_rotation),
                position, query, gate, index_query, page.keys + offset,
                page.values + offset, raw, pooled,
                input.batch_validity ? input.batch_validity : workspace_->prepared_validity_.data);
        check(cudaGetLastError(), "normalize, rotate and pack sparse attention inputs on CUDA");
        device_history_ = true;
        if (input.history_only) {
            copied_tokens_ = tokens;
            copied_pools_ = complete;
            return {};
        }
        if (!batch) {
            return finish(tokens, complete, gate, index_query, output, &input);
        }
        if (batch->row + 1 == batch->size) {
            finish_batch(*batch, tokens, input.batch_output - batch->row * query_heads * head_width);
        }
        copied_tokens_ = tokens;
        copied_pools_ = complete;
        return {};
    }

    // KV and complete pools are append-only. Only the raw index ring
    // can be overwritten by decode, even for a short continuation.
    struct Checkpoint {
        std::array<std::uint8_t, 2 * pool_width * index_stride> ring{};
        std::size_t tokens = 0, pools = 0;
        bool device = false;
    };
    static_assert(sizeof(Checkpoint) <= 1088);
    std::map<unsigned, Checkpoint> checkpoints_;
    std::size_t prompt_bytes() const override { return sizeof(decltype(checkpoints_)::value_type); }

    void drop_prompt(unsigned slot) override { checkpoints_.erase(slot); }

    void sync_seed(const SparseAttentionSeed & seed) override {
        append_seed(seed.keys, seed.values, seed.pooled_index);
        check(cudaStreamSynchronize(stream_), "save scalar attention seed");
        copied_tokens_ = seed.keys.rows();
        copied_pools_ = seed.pooled_index.rows();
    }

    void save_prompt(unsigned slot) override {
        auto & saved = checkpoints_[slot];
        saved.tokens = copied_tokens_;
        saved.pools = copied_pools_;
        saved.device = device_history_;
        if (saved.device) {
            check(cudaMemcpyAsync(saved.ring.data(), raw_index_.data, saved.ring.size(),
                    cudaMemcpyDeviceToHost, stream_), "save prompt index");
            check(cudaStreamSynchronize(stream_), "complete index snapshot");
        }
    }

    void restore_prompt(unsigned slot, std::size_t common) override {
        const auto & saved = checkpoints_.at(slot);
        if (cache_) cache_->truncate(std::min(common, saved.tokens));
        copied_tokens_ = saved.tokens;
        copied_pools_ = saved.pools;
        device_history_ = saved.device;
        if (saved.device) {
            check(cudaMemcpyAsync(raw_index_.data, saved.ring.data(), saved.ring.size(),
                    cudaMemcpyHostToDevice, stream_), "restore prompt index");
            check(cudaStreamSynchronize(stream_), "complete index restore");
        }
    }

    void reset() override {
        // History is read only within the current request's causal prefix.
        // The first pool overwrites every raw slot before reducing it.
        copied_tokens_ = copied_pools_ = 0;
        device_history_ = false;
        if (cache_) cache_->truncate(0);
    }

    void collect_kv_stats(KvCacheStats & stats) override { if (cache_) cache_->collect(stats); }

    void truncate(std::size_t tokens, std::size_t pools) override {
        if (device_history_ && tokens + 2 < copied_tokens_) {
            throw std::logic_error("device attention rollback exceeds two proposals");
        }
        if (cache_ && pools < copied_pools_) cache_->truncate(tokens);
        copied_tokens_ = std::min(copied_tokens_, tokens);
        copied_pools_ = std::min(copied_pools_, pools);
    }

private:
    KvCache * hot_cache(unsigned tokens) {
        if (tokens > cache_context && cache_) {
            check(cudaStreamSynchronize(stream_), "retire short-context KV cache");
            cache_.reset();
        }
        if (!cache_tokens_ || tokens > cache_context) return nullptr;
        if (!cache_) cache_ = std::make_unique<KvCache>(std::min<std::size_t>(context_, cache_context),
                cache_tokens_, stream_, std::getenv("QWEN35B_DECODE_PROFILE") != nullptr);
        return cache_.get();
    }

    void finish_batch(const AttentionQueryBatch & batch, unsigned tokens, float * destination) {
        constexpr unsigned output_width = query_heads * head_width;
        const auto first = tokens - batch.size + 1;
        const auto pools = tokens / pool_width;
        auto * queries = batch.scratch + batch.size * 2 * output_width;
        const auto elements = AttentionQueryBatch::elements(batch.size, pools) -
                batch.size * (2 * output_width + pool_budget);
        if (pools <= pool_budget) {
            rtx_attention_batch(nullptr, nullptr, batch.scratch, nullptr, first, batch.size,
                    queries, elements, destination, stream_, hot_cache(tokens), table_.data);
            return;
        }
        auto * expanded = queries + batch.size * index_heads * index_width;
        if (pools > cache_pools) {
            // Avoid a full FP32 history expansion and four dots per pool.
            // The same packed scorer handles decode and long prompt tiles.
            auto * ids = reinterpret_cast<unsigned *>(queries + elements);
            score_pools<false><<<dim3((pools + 15) / 16, batch.size), 128, 0, stream_>>>(
                    table_.data, queries, pools, expanded, nullptr, nullptr);
            check(cudaGetLastError(), "score paged FP8 index");
            rtx_batch_pool_selection(reinterpret_cast<unsigned *>(expanded), pools, first, batch.size, ids, stream_);
            rtx_attention_batch(nullptr, nullptr, batch.scratch, ids, first, batch.size,
                    queries, elements, destination, stream_, nullptr, table_.data);
            return;
        }
        auto * dots = expanded + pools * index_width;
        auto * scores = reinterpret_cast<unsigned *>(dots + batch.size * index_heads * pools);
        auto * ids = reinterpret_cast<unsigned *>(queries + elements);
        // Use the same FP8 history for every query. The per-row selection bound
        // excludes all pools completed later in this batch.
        unpack_index<<<(pools * index_width + 255) / 256, 256, 0, stream_>>>(table_.data, expanded, pools);
        check(cudaGetLastError(), "expand pooled keys");
        constexpr float one = 1.f, zero = 0.f;
        if (cublasGemmEx(batch.blas, CUBLAS_OP_T, CUBLAS_OP_N, pools, batch.size * index_heads, index_width,
                &one, expanded, CUDA_R_32F, index_width, queries, CUDA_R_32F, index_width, &zero,
                dots, CUDA_R_32F, pools, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("score CUDA attention query batch");
        }
        sum_index_heads<<<dim3((pools + 255) / 256, batch.size), 256, 0, stream_>>>(dots, pools, scores);
        check(cudaGetLastError(), "combine index scores");
        rtx_batch_pool_selection(scores, pools, first, batch.size, ids, stream_);
        // Scoring is finished. Everything between the query/gate rows and
        // the selected IDs is now available for KV staging and tile reductions.
        rtx_attention_batch(nullptr, nullptr, batch.scratch, ids, first, batch.size,
                queries, elements, destination, stream_, hot_cache(tokens), table_.data);
    }

    std::vector<float> finish(unsigned tokens, unsigned complete, const float * gate, const float * device_index,
            SparseAttentionOutput output, const SparseDeviceInput * prepared = nullptr) {
        const auto retained = std::min(pool_budget, complete);
        const unsigned * selected = nullptr;
        if (retained < complete) {
            select_pools(complete, device_index);
            selected = workspace_->ordered_ids_.data;
        }

        const auto count = retained * pool_width + tokens % pool_width;
        auto * destination = prepared ? prepared->batch_output : nullptr;
        const bool compact = tokens > cache_context;
        auto * keys = static_cast<std::uint8_t *>(nullptr);
        auto * values = keys;
        if (compact) {
            constexpr auto half = (pool_budget + 1) * pool_bytes;
            workspace_->long_kv_.allocate(2 * half);
            keys = workspace_->long_kv_.data;
            values = keys + half;
            gather_selected<<<pool_budget + unsigned(tokens % pool_width != 0), 32, 0, stream_>>>(
                    table_.data, selected, tokens, reinterpret_cast<uint2 *>(keys), reinterpret_cast<uint2 *>(values));
            check(cudaGetLastError(), "gather selected long-context pools");
        }
        rtx_attention_tiles(keys, values, workspace_->device_input_.data, compact ? nullptr : selected,
                compact ? retained : complete, retained, count, workspace_->partial_.data,
                workspace_->normalizers_.data, destination ? destination : workspace_->output_.data,
                stream_, 0, gate, hot_cache(tokens), compact ? nullptr : table_.data);
        if (destination) {
            copied_tokens_ = tokens;
            copied_pools_ = complete;
            return {};
        }
        const SparseFlags flags = prepared ? SparseFlags{workspace_->prepared_validity_.data,
                prepared->residual_validity, unsigned(prepared->validity_count)} : SparseFlags{};
        const auto [device_result, result_width, mapped] = output.projection ?
                enqueue_output_(output, workspace_->output_.data, flags) :
                SparseReadback{workspace_->output_.data, query_heads * head_width};
        const auto validity_count = prepared ? prepare_blocks + prepared->validity_count : 0;
        const auto download_count = result_width + validity_count;
        // The retained BF16 router publishes all three spans in its launch.
        // Both paths require the same fence before the CPU can read them.
        if (!mapped) {
            if (download_count > workspace_->host_output_capacity_) {
                float * allocation = nullptr;
                workspace_->host_output_.reset();
                workspace_->host_output_capacity_ = 0;
                check(pin(&allocation, download_count * sizeof(float), cudaHostAllocDefault, workspace_->host_output_.get_deleter()), "allocate pinned CUDA attention result");
                workspace_->host_output_.reset(allocation);
                workspace_->host_output_capacity_ = download_count;
            }
            auto * staging = workspace_->host_output_.get();
            check(cudaMemcpyAsync(staging, device_result, result_width * sizeof(float), cudaMemcpyDeviceToHost, stream_),
                    "download CUDA sparse attention result");
            if (prepared) {
                check(cudaMemcpyAsync(staging + result_width, workspace_->prepared_validity_.data, prepare_blocks * sizeof(float),
                        cudaMemcpyDeviceToHost, stream_), "download CUDA attention input validity");
                if (prepared->validity_count) {
                    check(cudaMemcpyAsync(staging + result_width + prepare_blocks, prepared->residual_validity,
                            prepared->validity_count * sizeof(float), cudaMemcpyDeviceToHost, stream_),
                            "download CUDA sparse residual validity");
                }
            }
        }
        const auto * host = mapped ? mapped : workspace_->host_output_.get();
        // Submit index selection, gather, attention and the FFN router before
        // spending host time on cache collection and speculative lookahead.
        if (output.before_routes) output.before_routes();
        check(cudaStreamSynchronize(stream_), "complete CUDA sparse attention");
        if (std::any_of(host + result_width, host + download_count, [](float invalid) { return invalid != 0; })) {
            throw std::runtime_error("nonfinite CUDA sparse attention inputs");
        }
        copied_tokens_ = tokens;
        copied_pools_ = complete;
        return {host, host + result_width};
    }

    void select_pools(unsigned complete, const float * query) {
        const auto blocks = (complete + 15) / 16;
        if (has_pool_topk(complete)) {
            score_pools<true><<<blocks, 128, 0, stream_>>>(table_.data, query,
                    complete, nullptr, nullptr, workspace_->ranked_keys_.data);
            check(cudaGetLastError(), "score CUDA attention pools for selection");
            auto bytes = workspace_->select_bytes_;
            rtx_select_attention_pools(workspace_->sort_storage_.data, bytes, workspace_->ranked_keys_.data,
                    workspace_->top_keys_.data, workspace_->ordered_ids_.data, complete, stream_);
        } else {
            score_pools<false><<<blocks, 128, 0, stream_>>>(table_.data, query,
                    complete, workspace_->scores_.data, workspace_->pool_ids_.data, nullptr);
            check(cudaGetLastError(), "score CUDA attention pools for sorting");
            auto bytes = workspace_->sort_bytes_;
            check(cub::DeviceRadixSort::SortPairsDescending(workspace_->sort_storage_.data, bytes, workspace_->scores_.data,
                    workspace_->ordered_scores_.data, workspace_->pool_ids_.data, workspace_->ordered_ids_.data, complete, 0, 32, stream_),
                    "sort CUDA attention pools");
        }
    }

    void initialize() {
        if (workspace_->initialized_) {
            return;
        }
        constexpr std::size_t pools = attention_pool_id_mask + 1;
        constexpr auto input_count = 2 * head_width * query_heads + index_width * index_heads;
        workspace_->device_input_.allocate(input_count);
        if (!workspace_->host_input_) {
            float * allocation = nullptr;
            check(pin(&allocation, input_count * sizeof(float), cudaHostAllocDefault, workspace_->host_input_.get_deleter()), "allocate pinned CUDA attention staging");
            workspace_->host_input_.reset(allocation);
        }
        workspace_->output_.allocate(head_width * query_heads);
        workspace_->partial_.allocate(query_heads * max_tiles * head_width);
        workspace_->normalizers_.allocate(query_heads * max_tiles);
        if (pools > pool_budget) {
            const auto sort_count = has_pool_topk(pools) ? pool_topk_threshold - 1 : pools;
            workspace_->scores_.allocate(sort_count);
            workspace_->ordered_scores_.allocate(sort_count);
            workspace_->pool_ids_.allocate(sort_count);
            workspace_->ordered_ids_.allocate(sort_count);
            check(cub::DeviceRadixSort::SortPairsDescending(nullptr, workspace_->sort_bytes_, workspace_->scores_.data,
                    workspace_->ordered_scores_.data, workspace_->pool_ids_.data, workspace_->ordered_ids_.data, sort_count, 0, 32, stream_),
                    "size CUDA attention sort workspace");
            if (pools >= pool_topk_threshold) {
                const auto select_count = std::min<std::size_t>(pools, attention_pool_id_mask + 1);
                workspace_->ranked_keys_.allocate(select_count);
                workspace_->top_keys_.allocate(pool_budget);
                rtx_select_attention_pools(nullptr, workspace_->select_bytes_, workspace_->ranked_keys_.data,
                        workspace_->top_keys_.data, workspace_->ordered_ids_.data, select_count, stream_);
            }
            workspace_->sort_storage_.allocate(std::max(workspace_->sort_bytes_, workspace_->select_bytes_));
        }
        workspace_->initialized_ = true;
    }

    void copy_added(std::uint8_t * device, std::span<const std::uint8_t> packed, std::size_t offset) {
        if (offset < packed.size()) {
            check(cudaMemcpyAsync(device + offset, packed.data() + offset, packed.size() - offset,
                    cudaMemcpyHostToDevice, stream_), "append packed CUDA attention history");
        }
    }

    std::size_t context_, copied_tokens_ = 0, copied_pools_ = 0;
    cudaStream_t stream_;
    EnqueueSparseOutput enqueue_output_;
    std::shared_ptr<AttentionWorkspace> workspace_;
    bool device_history_ = false;
    HistoryPages local_;
    std::vector<PageView> views_;
    DeviceArray<PageView> table_;
    unsigned cache_tokens_;
    std::unique_ptr<KvCache> cache_;
    DeviceArray<std::uint8_t> raw_index_;
};

}

unsigned kv_cache_tokens() {
    const char * setting = std::getenv("QWEN35B_KV_CACHE_TOKENS");
    if (!setting) return cache_limit;
    std::string_view value(setting);
    unsigned tokens = 0;
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, tokens);
    if (parsed.ec != std::errc{} || parsed.ptr != end || tokens > cache_limit || tokens % pool_width) {
        throw std::invalid_argument("QWEN35B_KV_CACHE_TOKENS must be a multiple of 4 between 0 and 16384");
    }
    return tokens;
}

namespace {
unsigned set_count(unsigned slots) { return (slots + ways - 1) / ways; }
unsigned history_rounds(unsigned pools, unsigned slots) { return (pools + slots - 1) / slots; }

// Each capacity interval maps at most eight IDs to each set. The last
// set may have fewer ways, so its list needs only the remaining slots.
unsigned metadata_words(unsigned pools, unsigned slots) {
    const unsigned words = slots + 1 + 2 * set_count(slots) + slots * history_rounds(pools, slots);
    return (words + 3) & ~3u; // align the following KvRows pointer pairs
}

CacheView cache_view(PoolUsage * usage, unsigned pools, unsigned slots, KvCacheStats * stats) {
    auto * tags = reinterpret_cast<unsigned *>(usage + pools);
    auto * count = tags + slots;
    auto * counts = count + 1;
    auto * active = counts + set_count(slots);
    auto * rows = reinterpret_cast<KvRows *>(tags + metadata_words(pools, slots));
    // A non-aligned context can end with a tail beyond the last full pool.
    auto * packed = reinterpret_cast<uint2 *>(rows + pools + 1);
    return {usage, tags, packed, packed + slots * vectors, slots, stats, rows, count, counts, active,
            active + set_count(slots), history_rounds(pools, slots)};
}
}

std::size_t KvCache::bytes(unsigned context, unsigned tokens, bool profile) {
    const auto pools = context / pool_width;
    const auto slots = std::min(context, tokens) / pool_width;
    if (!slots) return 0;
    const auto scratch = std::min(pools + 1, pool_budget + 1);
    return (slots + scratch) * 2 * pool_bytes + pools * sizeof(PoolUsage) +
            (pools + 1) * sizeof(KvRows) + metadata_words(pools, slots) * sizeof(unsigned) +
            (profile ? sizeof(KvCacheStats) : 0);
}

KvCache::KvCache(unsigned context, unsigned tokens, cudaStream_t stream, bool profile) :
        pools_(context / pool_width), slots_(std::min(context, tokens) / pool_width), stream_(stream) {
    if (!slots_) return;
    const auto size = bytes(context, tokens, profile);
    storage_.reserve(size);
    if (profile) {
        counters_ = reinterpret_cast<KvCacheStats *>(storage_.as<std::uint8_t>() + size - sizeof(KvCacheStats));
        check(cudaMemsetAsync(counters_, 0, sizeof(KvCacheStats), stream_), "initialize KV counters");
    }
    truncate(0);
}

void KvCache::truncate(unsigned tokens) {
    const auto complete = tokens / pool_width;
    if (!slots_ || complete >= pools_) return;
    auto * usage = storage_.as<PoolUsage>();
    auto * tags = reinterpret_cast<unsigned *>(usage + pools_);
    if (!complete) {
        overflowed_ = false;
        check(cudaMemsetAsync(usage, 0, pools_ * sizeof(PoolUsage) + slots_ * sizeof(unsigned), stream_),
                "clear KV cache");
    } else {
        check(cudaMemsetAsync(usage + complete, 0, (pools_ - complete) * sizeof(PoolUsage), stream_),
                "discard KV suffix");
        invalidate_tags<<<(slots_ + 127) / 128, 128, 0, stream_>>>(tags, slots_, complete);
        check(cudaGetLastError(), "discard cached KV tags");
    }
}

void KvCache::collect(KvCacheStats & stats) {
    if (!counters_) return;
    KvCacheStats value;
    check(cudaMemcpyAsync(&value, counters_, sizeof(value), cudaMemcpyDeviceToHost, stream_), "read KV counters");
    check(cudaMemsetAsync(counters_, 0, sizeof(value), stream_), "reset KV counters");
    check(cudaStreamSynchronize(stream_), "finish KV profile");
    stats.hits += value.hits;
    stats.misses += value.misses;
    stats.admissions += value.admissions;
    stats.evictions += value.evictions;
    stats.host_bytes += value.host_bytes;
}

KvGather KvCache::gather(
        const std::uint8_t * keys, const std::uint8_t * values, const unsigned * ids,
        unsigned first, unsigned rows, const unsigned * marks,
        std::uint8_t * staged_keys, std::uint8_t * staged_values, const PageView * pages) {
    const auto view = cache_view(storage_.as<PoolUsage>(), pools_, slots_, counters_);
    const auto tokens = first + rows - 1;
    const auto groups = (tokens + pool_width - 1) / pool_width;
    const auto * k = reinterpret_cast<const uint2 *>(keys);
    const auto * v = reinterpret_cast<const uint2 *>(values);
    auto * sk = reinterpret_cast<uint2 *>(staged_keys);
    auto * sv = reinterpret_cast<uint2 *>(staged_values);
    overflowed_ |= tokens / pool_width > slots_;
    const bool direct = !overflowed_ && slots_ % ways == 0;
    if (!direct) {
        check(cudaMemsetAsync(view.active_count, 0, (1 + set_count(slots_)) * sizeof(unsigned), stream_),
                "clear KV miss counts");
    }
    if (sk) {
        gather_cached<false><<<(groups + 3) / 4, 128, 0, stream_>>>(view, k, v, ids, marks, first, tokens, sk, sv, direct, pages);
    } else {
        sk = view.values + slots_ * vectors;
        sv = sk + std::min(pools_ + 1, pool_budget + 1) * vectors;
        const auto count = std::min(tokens / pool_width, pool_budget) + (tokens % pool_width != 0);
        gather_cached<true><<<count, 32, 0, stream_>>>(view, k, v, ids, nullptr, first, tokens, sk, sv, direct, pages);
    }
    check(cudaGetLastError(), "gather cached KV");
    return {view.rows, {reinterpret_cast<const std::uint8_t *>(sk), reinterpret_cast<const std::uint8_t *>(sv)},
            direct ? 0u : tokens};
}

void KvCache::admit(KvGather gathered) {
    if (!gathered.tokens) return;
    const auto view = cache_view(storage_.as<PoolUsage>(), pools_, slots_, counters_);
    admit_pools<<<set_count(slots_), 128, 0, stream_>>>(view,
            reinterpret_cast<const uint2 *>(gathered.staged.keys),
            reinterpret_cast<const uint2 *>(gathered.staged.values), gathered.tokens);
    check(cudaGetLastError(), "admit selected KV");
}

std::size_t AttentionQueryBatch::elements(unsigned rows, unsigned pools) {
    const auto scoring = rows * index_heads * index_width + pools *
            (pools > cache_pools ? rows : index_width + rows * (index_heads + 1));
    // One extra pool covers the incomplete tail. Reuse the scoring workspace
    // across phases, batches and layers, keeping only queries, gates and IDs.
    const auto staging = (pools > cache_pools ? 0 : (pools + 1) * pool_elements) + tile_rows * tile_elements;
    return rows * (2 * query_heads * head_width + pool_budget) + std::max(scoring, staging);
}

void rtx_batch_pool_selection(const unsigned * scores, unsigned stride, unsigned first_tokens,
        unsigned rows, unsigned * ids, cudaStream_t stream) {
    if (!rows || first_tokens / pool_width < pool_budget || (first_tokens + rows - 1) / pool_width > stride ||
            stride > attention_pool_id_mask + 1) {
        throw std::invalid_argument("invalid causal index selection dimensions");
    }
    select_rows<<<rows, select_threads, 0, stream>>>(scores, stride, first_tokens, ids);
    check(cudaGetLastError(), "select CUDA attention pools by row");
}

void rtx_top_keys(void * workspace, std::size_t & bytes, const std::uint64_t * keys,
        std::uint64_t * selected, unsigned count, unsigned k, cudaStream_t stream) {
    const auto env = cuda::std::execution::env{cuda::stream_ref{stream},
        cuda::execution::require(cuda::execution::determinism::not_guaranteed, cuda::execution::output_ordering::unsorted)};
    check(cub::DeviceTopK::MaxKeys(workspace, bytes, keys, selected, count, k, env), "select CUDA top keys");
}

void rtx_select_attention_pools(void * workspace, std::size_t & bytes, const std::uint64_t * keys,
        std::uint64_t * selected, unsigned * pool_ids, unsigned pools, cudaStream_t stream) {
    rtx_top_keys(workspace, bytes, keys, selected, pools, pool_budget, stream);
    if (workspace) {
        // The composite keys make every entry unique. Ordering them restores the old stable sort.
        order_selected_pools<<<1, pool_order_threads, 0, stream>>>(selected, pool_ids);
        check(cudaGetLastError(), "order selected CUDA attention pools");
    }
}

void rtx_attention_batch(const std::uint8_t * keys, const std::uint8_t * values, const float * queries,
        const unsigned * ids, unsigned first, unsigned rows, float * scratch, std::size_t elements,
        float * output, cudaStream_t stream, KvCache * cache, const PageView * pages) {
    constexpr unsigned width = query_heads * head_width;
    const auto tokens = first + rows - 1;
    const auto pools = (tokens + pool_width - 1) / pool_width;
    const bool direct = pages && !(cache && *cache);
    const auto staging = direct ? 0u : pools * pool_elements;
    if (!first || !rows || elements < staging + tile_elements ||
            (ids ? first / pool_width < pool_budget : tokens / pool_width > pool_budget)) {
        throw std::invalid_argument("invalid batched attention tile workspace or history");
    }
    // Preserve the original offsets so each query can use its ranked IDs
    // unchanged. Unmarked slots are never transferred or read.
    auto * staged_keys = reinterpret_cast<std::uint8_t *>(scratch);
    auto * staged_values = direct ? staged_keys : staged_keys + pools * pool_width * kv_stride;
    const bool cached = cache && *cache;
    auto * lengths = direct ? nullptr : reinterpret_cast<unsigned *>(staged_values + pools * pool_width * kv_stride);
    if (ids && !direct) {
        check(cudaMemsetAsync(lengths, 0, pools * sizeof(unsigned), stream), "clear KV pool lengths");
        if (cached) mark_pools<true><<<rows, 256, 0, stream>>>(ids, first, lengths);
        else mark_pools<false><<<rows, 256, 0, stream>>>(ids, first, lengths);
        check(cudaGetLastError(), "mark selected KV pools");
    }
    KvGather gathered;
    if (cached) {
        gathered = cache->gather(keys, values, ids, first, rows, ids ? lengths : nullptr, staged_keys, staged_values, pages);
    } else if (direct) {
        // The tile reads the selected rows from the page table.
    } else if (ids) {
        gather_pools<<<pools, 128, 0, stream>>>(lengths, reinterpret_cast<const unsigned *>(keys),
                reinterpret_cast<const unsigned *>(values), reinterpret_cast<unsigned *>(staged_keys),
                reinterpret_cast<unsigned *>(staged_values));
        check(cudaGetLastError(), "gather selected KV pools");
    } else {
        check(cudaMemcpyAsync(staged_keys, keys, tokens * kv_stride, cudaMemcpyDefault, stream), "stage dense keys");
        check(cudaMemcpyAsync(staged_values, values, tokens * kv_stride, cudaMemcpyDefault, stream), "stage dense values");
    }
    scratch += staging;
    const auto capacity = unsigned(std::min<std::size_t>(tile_rows, (elements - staging) / tile_elements));
    auto * norms = reinterpret_cast<AttentionTileScale *>(scratch + capacity * scales_per_row * head_width);
    for (unsigned i = 0; i < rows; i += capacity) {
        const auto n = std::min(capacity, rows - i);
        const auto * query = queries + i * 2 * width;
        attend_tiles<8, true><<<dim3(max_tiles, query_heads / 8, n), head_width, 0, stream>>>(
                staged_keys, staged_values, query, ids ? ids + i * pool_budget : nullptr,
                0, pool_budget, first + i, scratch, norms, gathered.rows, pages);
        check(cudaGetLastError(), "compute batched CUDA sparse attention tiles");
        reduce_tiles<true><<<dim3(query_heads, n), head_width, 0, stream>>>(
                scratch, norms, first + i, output + i * width, query + width);
        check(cudaGetLastError(), "reduce batched CUDA sparse attention tiles");
    }
    if (cached) cache->admit(gathered);
}

void rtx_attention_tiles(const std::uint8_t * keys, const std::uint8_t * values, const float * query,
        const unsigned * selection, unsigned pools, unsigned retained, unsigned count,
        float * partial, AttentionTileScale * scales, float * output, cudaStream_t stream, unsigned heads_per_tile,
        const float * gate, KvCache * cache, const PageView * pages) {
    KvGather gathered;
    if (cache && *cache) {
        const auto tokens = pools * pool_width + count % pool_width;
        gathered = cache->gather(keys, values, selection, tokens, 1, nullptr, nullptr, nullptr, pages);
        selection = nullptr;
        pools = retained;
    }
    const auto tiles = (count + tile_tokens - 1) / tile_tokens;
    if (heads_per_tile == 0) {
        heads_per_tile = count >= 1024 ? 8 : count >= 512 ? 4 : count >= 128 ? 2 : 1;
    }
    if (heads_per_tile == 8) {
        attend_tiles<8><<<dim3(tiles, query_heads / 8), head_width, 0, stream>>>(keys, values, query, selection,
                pools, retained, count, partial, scales, gathered.rows, pages);
    } else if (heads_per_tile == 4) {
        attend_tiles<4><<<dim3(tiles, query_heads / 4), head_width, 0, stream>>>(keys, values, query, selection,
                pools, retained, count, partial, scales, gathered.rows, pages);
    } else if (heads_per_tile == 2) {
        attend_tiles<2><<<dim3(tiles, query_heads / 2), head_width, 0, stream>>>(keys, values, query, selection,
                pools, retained, count, partial, scales, gathered.rows, pages);
    } else {
        attend_tiles<1><<<dim3(tiles, query_heads), head_width, 0, stream>>>(keys, values, query, selection,
                pools, retained, count, partial, scales, gathered.rows, pages);
    }
    check(cudaGetLastError(), "compute CUDA sparse attention tiles");
    reduce_tiles<><<<query_heads, head_width, 0, stream>>>(partial, scales, tiles, output, gate);
    check(cudaGetLastError(), "reduce CUDA sparse attention tiles");
    if (gathered.rows) cache->admit(gathered);
}

std::unique_ptr<SparseAttentionBackend> make_cuda_attention(std::size_t context, cudaStream_t stream,
        EnqueueSparseOutput enqueue_output, std::shared_ptr<AttentionWorkspace> & workspace) {
    if (!workspace) workspace = std::make_shared<AttentionWorkspace>();
    return std::make_unique<RtxAttention>(context, stream, std::move(enqueue_output), workspace);
}

}
