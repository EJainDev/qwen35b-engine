#pragma once

#include "qwen35b/model_archive.hpp"
#include "qwen35b/attention_history.hpp"

#include <array>
#include <atomic>
#include <compare>
#include <list>
#include <functional>
#include <optional>
#include <limits>
#include <set>
#include <tuple>

namespace qwen35b {

struct ExpertKey {
    static constexpr unsigned shared = std::numeric_limits<unsigned>::max();
    unsigned layer;
    unsigned expert;
    auto operator<=>(const ExpertKey &) const = default;
};

struct ExpertWeights {
    std::array<TensorView, 3> projections; // gate, up, down
    static ExpertWeights from_model(const ModelArchive & archive, ExpertKey key);
    std::size_t bytes() const;
};

struct ExpertRoute {
    ExpertKey key;
    float coefficient;
};

inline constexpr unsigned routed_experts = 8;
// Retained prompt rows contain the winning logits, their IDs, then the optional shared logit.
inline constexpr unsigned compact_router_width = 2 * routed_experts;
std::array<ExpertRoute, routed_experts + 1> unpack_experts(unsigned layer, std::span<const float> row, bool shared);
std::array<ExpertRoute, routed_experts + 1> select_experts(unsigned layer, std::span<const float> logits, bool shared);

struct RoutingStats {
    std::size_t streamed_routes = 0, streamed_bytes = 0;
    std::size_t cuda_hits = 0;
    std::size_t cpu_misses = 0;
    std::size_t evictions = 0;
    std::size_t resident_bytes = 0;
};

struct RecurrentWeights {
    const TensorView & qkv_gate;
    const TensorView & beta_alpha;
    const TensorView & convolution;
    const TensorView & decay;
    const TensorView & bias;
    const TensorView & norm;
    const TensorView & output;
};

struct MixWeights {
    const TensorView & norm;
    const TensorView & down;
    const TensorView & up;
};

// Contiguous rows that advance a single sequence in a shared projection.
template<class T> struct SequenceRows {
    T history;
    unsigned count;
};

struct SparseBatch {
    SparseAttention & history;
    MixWeights attention, ffn;
    std::array<const TensorView *, 5> projections;
    std::array<const TensorView *, 4> gains;
    const TensorView & output;
    std::span<const TensorView * const> routers;
    std::span<const RotaryPosition> positions;
    unsigned rotary_dimensions;
    float rotary_base;
    bool history_only = false;
    std::span<const SequenceRows<SparseAttention *>> sequences{};
};

struct RecurrentPlacement {
    bool input_on_device = false;
    bool keep_on_device = false;
    // Synchronous CPU work after submitting a layer, before reading its routes.
    std::function<void()> before_routes{};
};

struct RankedToken {
    unsigned id;
    float score;
};

class RtxDevice {
public:
    static constexpr std::size_t prompt_capacity = 4096;
    static constexpr unsigned max_agents = 4;
    struct Allocation;
    struct Recurrence;
    using Resident = std::shared_ptr<Allocation>;
    using History = std::shared_ptr<Recurrence>;

    struct PromptGroup {
        ExpertKey key;
        ExpertWeights mapped;
        Resident resident;
        unsigned count;
        bool keep = true;
    };
    std::vector<float> prompt_gemm(std::span<PromptGroup> groups, std::span<const unsigned> order,
            std::span<const ExpertRoute> routes, unsigned fanout, std::span<const float> inputs);
    void upload_prompt(std::span<const float> residuals);
    bool has_prompt() const;
    // Download the full tile for Engram or just the last row for logits.
    void finish_prompt(std::span<float> output);
    void release_prompt_buffers();

    RtxDevice();
    ~RtxDevice();
    Resident upload(const ExpertWeights & weights, bool lookahead = false, std::size_t keep_gap = 0);
    static void complete_upload(const Resident & expert);
    bool cache_transfer_available(bool lookahead = false) const;
    std::size_t available_memory() const;
    std::size_t largest_gap() const;
    static std::uintptr_t resident_address(const Resident & expert);
    void reserve_vision(std::size_t bytes, std::size_t max_input, std::size_t max_output);
    void release_projections();
    std::vector<float> linear(const TensorView & weights, std::span<const float> input);
    std::vector<std::vector<float>> linear_many(std::span<const TensorView * const> weights, std::span<const float> input);
    std::vector<float> linear_batch_bf16(std::span<const TensorView * const> weights, std::span<const float> inputs);
    std::vector<float> mix(const TensorView & norm, const TensorView & down, const TensorView & up,
            std::span<const float> input, std::span<const TensorView * const> routers);
    std::vector<float> mix_from_recurrent(const MixWeights & weights, std::span<float> residual, bool retain_residual = false);
    std::vector<std::vector<float>> sparse_inputs(const MixWeights & mix, std::span<const float> residual,
            std::span<const TensorView * const> weights, bool input_on_device);
    SparseDeviceInput sparse_inputs_device(const MixWeights & mix, std::span<const float> residual,
            std::span<const TensorView * const> weights, std::span<const TensorView * const> gains, bool input_on_device);
    History make_recurrence();
    static void save_recurrence(const History & history, unsigned slot);
    static std::size_t recurrence_bytes();
    static std::size_t compress_recurrence(const History & history, unsigned slot);
    static void restore_recurrence(const History & history, unsigned slot);
    static void drop_recurrence(const History & history, unsigned slot);
    void stage_head_residual(unsigned agent);
    void copy_head_residual(std::span<float> output, unsigned agent = max_agents);
    static void reset_recurrence(const History & history);
    static void prepare_verification(const History & history);
    static void commit_verification(const History & history, unsigned positions, unsigned keep);
    std::vector<float> sparse_batch(const SparseBatch & batch, std::span<float> residuals);
    std::vector<float> recurrent(const History & history, const RecurrentWeights & weights, std::span<const float> input);
    std::vector<float> recurrent_layer(const History & history, const RecurrentWeights & recurrent,
            const MixWeights & attention, const MixWeights & ffn, std::span<float> residual,
            std::span<const TensorView * const> routers, RecurrentPlacement placement = {});
    // Borrowed until the next layer. Chained experts use private miss
    // staging and consume these activations before the next dispatch.
    std::span<const float> recurrent_layer_view(const History & history, const RecurrentWeights & recurrent,
            const MixWeights & attention, const MixWeights & ffn, std::span<float> residual,
            std::span<const TensorView * const> routers, RecurrentPlacement placement = {});
    std::vector<float> recurrent_batch(const History & history, const RecurrentWeights & recurrent,
            const MixWeights & attention, const MixWeights & ffn, std::span<float> residuals,
            std::span<const TensorView * const> routers, std::span<const SequenceRows<History>> sequences = {});
    void cancel_recurrent() noexcept;
    void warm_recurrent_projection(const TensorView & weights);
    std::uint32_t greedy_head(const MixWeights & head, const TensorView & vocabulary, std::span<const float> residual,
            bool input_on_device = false, std::span<RankedToken> candidates = {}, unsigned positions = 1,
            std::span<const unsigned> shortlist = {});
    void rank_heads(const MixWeights & head, const TensorView & vocabulary, std::span<const float> residuals,
            unsigned positions, std::span<RankedToken> candidates, std::span<const unsigned> shortlist = {});
    std::vector<float> draft_projection(const TensorView & weights, std::span<const float> input);
    std::vector<float> gated_linear(const TensorView & gate, const TensorView & up, const TensorView & down,
            std::span<const float> input);
    std::vector<float> execute(const Resident & expert, std::span<const float> input);
    void start_experts(std::span<const Resident> experts, std::span<const float> input, bool recurrent = false,
            std::span<const std::uint16_t> input_rows = {}, bool append = false);
    std::vector<float> finish_experts();
    void merge_verification(std::span<const ExpertRoute> routes, std::span<const std::size_t> cached,
            std::span<const std::size_t> missed, std::span<const float> misses);
    std::span<float> miss_output(std::size_t count);
    void apply_recurrent_experts(std::span<const float> coefficients, std::span<const std::size_t> cached,
            std::span<const std::size_t> missed, std::span<const float> cpu_output);
    std::vector<float> merge(std::span<const float> routes, std::span<const float> coefficients, std::size_t width);
    std::unique_ptr<SparseAttentionBackend> sparse_attention(std::size_t context);
    std::string name() const;
private:
    struct State;
    std::unique_ptr<State> state_;
};

class IntelDevice {
public:
    IntelDevice();
    ~IntelDevice();
    std::vector<float> execute(const ExpertWeights & expert, std::span<const float> input);
    std::vector<float> execute_batch(std::span<const ExpertWeights> experts, std::span<const float> input);
    std::string name() const;
private:
    struct State;
    std::unique_ptr<State> state_;
};

class CpuExperts;
class CpuWorkers;

class ExpertPrefetch;

class ExpertExecutor {
public:
    static constexpr std::size_t capacity = 3584ull * 1024 * 1024;

    explicit ExpertExecutor(const ModelArchive & weights, std::size_t budget = capacity, bool admit_on_first_use = false,
            unsigned agents = 1);
    ~ExpertExecutor();
    void history_budget(std::size_t device_bytes);
    std::size_t tile_limit() const { return tile_limit_.load(std::memory_order_relaxed); }
    void begin_token(std::uint32_t token, bool warm_decode = false);
    void begin_prefill_batch(std::span<const std::uint32_t> tokens, bool warm_decode = false);
    void finish_prefill_batch(std::size_t committed = ~std::size_t{0});
    bool fast_prefill() const { return fast_prefill_ && base_prompt_; }
    bool grouped_prompt(std::size_t tokens) const { return base_prompt_ && tokens >= (fast_prefill_ ? 128u : 192u); }
    void upload_prompt(std::span<const float> residuals) { rtx_.upload_prompt(residuals); }
    void stage_head_residual(unsigned agent) { rtx_.stage_head_residual(agent); }
    void copy_head_residual(std::span<float> output, unsigned agent) { rtx_.copy_head_residual(output, agent); }
    bool has_prompt() const { return rtx_.has_prompt(); }
    void finish_prompt(std::span<float> output) { rtx_.finish_prompt(output); }
    void release_prompt_buffers();
    void prefetch_experts(unsigned completed_layer);
    CpuWorkers & cpu_workers();
    std::vector<float> execute(std::span<const ExpertRoute> routes, std::span<const float> input, bool admit = true);
    std::vector<float> execute_prompt_layer(std::span<const ExpertRoute> routes, std::size_t routes_per_token,
            std::span<const float> inputs, std::size_t width, bool admit = true);
    void execute_recurrent(std::span<const ExpertRoute> routes, std::span<const float> input, bool admit,
            const TensorView * next_projection = nullptr);
    std::vector<float> linear(const TensorView & weights, std::span<const float> input) { return rtx_.linear(weights, input); }
    std::vector<std::vector<float>> linear_many(std::span<const TensorView * const> weights, std::span<const float> input) {
        return rtx_.linear_many(weights, input);
    }
    std::vector<float> linear_batch_bf16(std::span<const TensorView * const> weights, std::span<const float> inputs) {
        return rtx_.linear_batch_bf16(weights, inputs);
    }
    std::vector<float> mix(const TensorView & norm, const TensorView & down, const TensorView & up,
            std::span<const float> input, std::span<const TensorView * const> routers) {
        return rtx_.mix(norm, down, up, input, routers);
    }
    std::vector<float> mix_from_recurrent(const MixWeights & weights, std::span<float> residual, bool retain_residual = false) {
        return rtx_.mix_from_recurrent(weights, residual, retain_residual);
    }
    std::vector<std::vector<float>> sparse_inputs(const MixWeights & mix, std::span<const float> residual,
            std::span<const TensorView * const> weights, bool input_on_device) {
        return rtx_.sparse_inputs(mix, residual, weights, input_on_device);
    }
    SparseDeviceInput sparse_inputs_device(const MixWeights & mix, std::span<const float> residual,
            std::span<const TensorView * const> weights, std::span<const TensorView * const> gains, bool input_on_device);
    RtxDevice::History make_recurrence() { return rtx_.make_recurrence(); }
    std::vector<float> sparse_batch(const SparseBatch & batch, std::span<float> residuals) {
        return rtx_.sparse_batch(batch, residuals);
    }
    std::vector<float> recurrent_layer(const RtxDevice::History & history, const RecurrentWeights & recurrent,
            const MixWeights & attention, const MixWeights & ffn, std::span<float> residual,
            std::span<const TensorView * const> routers, RecurrentPlacement placement = {}) {
        return rtx_.recurrent_layer(history, recurrent, attention, ffn, residual, routers, placement);
    }
    std::span<const float> recurrent_layer_view(const RtxDevice::History & history, const RecurrentWeights & recurrent,
            const MixWeights & attention, const MixWeights & ffn, std::span<float> residual,
            std::span<const TensorView * const> routers, RecurrentPlacement placement = {}) {
        return rtx_.recurrent_layer_view(history, recurrent, attention, ffn, residual, routers, placement);
    }
    std::vector<float> recurrent_batch(const RtxDevice::History & history, const RecurrentWeights & recurrent,
            const MixWeights & attention, const MixWeights & ffn, std::span<float> residuals,
            std::span<const TensorView * const> routers,
            std::span<const SequenceRows<RtxDevice::History>> sequences = {}) {
        return rtx_.recurrent_batch(history, recurrent, attention, ffn, residuals, routers, sequences);
    }
    void cancel_recurrent() noexcept {
        prompt_extra_ = 0;
        rtx_.cancel_recurrent();
    }
    std::uint32_t greedy_head(const MixWeights & head, const TensorView & vocabulary, std::span<const float> residual,
            bool input_on_device = false, std::span<RankedToken> candidates = {}) {
        return rtx_.greedy_head(head, vocabulary, residual, input_on_device, candidates);
    }
    void rank_heads(const MixWeights & head, const TensorView & vocabulary, std::span<const float> residuals,
            unsigned positions, std::span<RankedToken> candidates, std::span<const unsigned> shortlist = {}) {
        rtx_.rank_heads(head, vocabulary, residuals, positions, candidates, shortlist);
    }
    std::vector<float> draft_projection(const TensorView & weights, std::span<const float> input) {
        return rtx_.draft_projection(weights, input);
    }
    std::vector<float> gated_linear(const TensorView & gate, const TensorView & up, const TensorView & down,
            std::span<const float> input) {
        return rtx_.gated_linear(gate, up, down, input);
    }
    RoutingStats stats() const { return stats_; }
    std::string device_name() const { return rtx_.name(); }
    std::unique_ptr<SparseAttentionBackend> sparse_attention(std::size_t context);
private:
    struct Usage {
        void observe(std::size_t current);
        std::size_t epoch = 0;
        float average = 0;
    };
    struct Entry {
        RtxDevice::Resident weights;
        std::list<ExpertKey>::iterator recency;
        std::size_t bytes = 0;
        std::size_t last_miss = 0;
        float avoided_us = 0;
        Usage usage;
    };
    static std::size_t index(ExpertKey key);
    Entry & entry(ExpertKey key) { return entries_[index(key)]; }
    void evict(Entry & old);
    void remember(ExpertKey key, const ExpertWeights & weights, RtxDevice::Resident resident = {});
    void record_use(ExpertKey key);
    void collect_admissions();
    std::size_t decode_budget(bool warm) const;
    void trim_cache(std::size_t required);
    std::vector<float> execute_routes(std::span<const ExpertRoute> routes, std::span<const float> input,
            bool admit, bool keep_residual, const TensorView * next_projection = nullptr);

    const ModelArchive & weights_;
    // Tensor descriptors are immutable for the lifetime of the model.
    std::vector<std::optional<ExpertWeights>> descriptors_;
    const ExpertWeights & descriptor(ExpertKey key);
    std::size_t budget_;
    std::size_t decode_budget_ = 0;
    std::size_t warm_decode_limit_ = 0;
    std::size_t prompt_budget_ = 0;
    std::size_t prompt_extra_ = 0;
    std::size_t base_decode_ = 0, base_prompt_ = 0, base_warm_ = 0;
    std::atomic_size_t tile_limit_{RtxDevice::prompt_capacity};
    bool admit_on_first_use_;
    bool weighted_cache_ = false;
    bool fast_prefill_ = false;
    RtxDevice rtx_;
    std::unique_ptr<CpuExperts> cpu_;
    std::unique_ptr<ExpertPrefetch> prefetch_;
    std::list<ExpertKey> lru_;
    std::vector<Entry> entries_;
    std::size_t route_epoch_ = 0;
    RoutingStats stats_;
};

std::vector<float> reference_expert(const ExpertWeights & weights, std::span<const float> input);

}
