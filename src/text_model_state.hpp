#pragma once

#include "qwen35b/attention_history.hpp"
#include "qwen35b/expert_executor.hpp"
#include "qwen35b/recurrent_state.hpp"
#include "qwen35b/text_inference.hpp"
#include "prompt_checkpoints.hpp"
#include "prefill_schedule.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <tuple>

namespace qwen35b {

using Vector = std::vector<float>;

struct Profile {
    static constexpr std::size_t width = 2048;
    static constexpr std::size_t streams = 4;
    static constexpr std::size_t wide = width * streams;
    static constexpr std::size_t dense_width = 256;
    static constexpr std::size_t dense_keys = 2;
    static constexpr std::size_t index_width = 128;
    static constexpr std::size_t pool = 4;
    static constexpr std::size_t index_budget = 2048;
    static constexpr std::size_t trunk = 40;
    static constexpr std::size_t draft = 40;
};

struct LayerState {
    LayerState(bool recurrent, std::size_t context, ExpertExecutor & device);
    RtxDevice::History recurrence;
    std::optional<SparseAttention> attention;
};

struct TextInference::State {
    struct EngramFilter {
        // Dilation three means positions with different residues never interact.
        static constexpr unsigned dilation = 3;
        std::vector<CausalFilter> chains = std::vector<CausalFilter>(
                dilation * Profile::streams, CausalFilter(Profile::width, 4, 1));
        unsigned phase = 0;
    };
    State(const ModelArchive & archive, const Engram & engram, std::size_t context, bool mtp, unsigned agents);
    const ModelArchive & archive;
    const Engram & engram;
    const std::size_t context;
    const bool mtp;
    ExpertExecutor device;
    struct PromptCache {
        std::string effort;
        std::size_t length = 0;
        EngramFilter filter;
        Vector residual;
        std::uint64_t touched = 0;
        std::size_t bytes = 0;
        bool live_only = false;
        unsigned hits = 0;
        enum Kind { fine, coarse, generated, chat, full } kind = full;

    };
    struct Sequence {
        std::mutex lease;
        HistoryPages pages;
        std::vector<LayerState> history;
        std::map<unsigned, PromptCache> checkpoints;
        std::vector<std::uint32_t> ids;
        std::optional<unsigned> resident;
        std::weak_ptr<const ContextReservation> reservation;
        bool running = false;
        std::size_t host_pages = 0;
    };
    void ensure_history(Sequence &, std::size_t tokens);
    void resize_history(Sequence &, std::size_t count, std::size_t host_count);
    std::size_t page_count = 0, host_count = 0;
    unsigned sparse_layers = 0;
    std::deque<Sequence> sequences;
    std::optional<LayerState> draft_history;
    PromptCheckpoints checkpoint_plan;
    std::mutex cache_mutex;
    std::uint64_t cache_clock = 0;
    using Entry = std::pair<const unsigned, PromptCache>;
    Entry * match(Sequence &, std::span<const PromptItem>, std::size_t * matching = nullptr,
            CacheCandidate * candidate = nullptr);
    void mark_resident(Sequence &, std::size_t length);
    std::size_t cache_bytes() const;
    void discard(Sequence &, unsigned);
    bool reserve_cache(std::size_t bytes, std::size_t work, const Sequence * protect);
    std::size_t restore_cache(Sequence &, std::span<const PromptItem>, EngramFilter &, Vector &, CompletionTiming *);
    void save_cache(Sequence &, std::span<const std::uint32_t>, const EngramFilter &, const Vector &,
            PromptCache::Kind, const std::string & effort);
    std::map<const std::uint8_t *, Vector, std::less<>> small_weights;
    using RecurrentBlock = std::tuple<RecurrentWeights, MixWeights, MixWeights>;
    struct SparseBlock {
        MixWeights attention, ffn;
        std::array<const TensorView *, 5> dense;
        std::array<const TensorView *, 4> gains;
        const TensorView * output;
    };
    std::array<std::optional<RecurrentBlock>, Profile::trunk> recurrent_blocks;
    std::array<std::optional<SparseBlock>, Profile::trunk + 1> sparse_blocks;
    std::array<std::array<const TensorView *, 2>, Profile::trunk + 1> layer_routers{};
    void prepare_block(unsigned id, bool recurrent);
    Numbers recurrent_layers;
    std::array<const TensorView *, Profile::trunk> next_projections{};
    Numbers engram_layers;
    float rotary_base;
    unsigned rotary_dimensions;
    std::uint32_t eos;
    std::vector<std::array<float, 2>> rotation;
    std::optional<RotaryPosition> rotation_position;

    Vector matrix(std::string_view name, std::span<const float> input);
    const Vector & small(std::string_view name);
    Vector embed(std::uint32_t token) const;

    struct Mixed { Vector values; Vector injection; Vector routing; };
    Mixed mix(std::span<const float> residual, const std::string & prefix, bool inject,
            std::span<const TensorView * const> routers = {});
    void insert_engram(Vector & residual, const std::string & prefix, std::span<const float> row, EngramFilter & filter);
    void insert_projected_engram(std::span<float> residual, const std::string & prefix, std::span<const float> key,
            std::span<const float> value, EngramFilter & filter);
    Vector project_engram_batch(std::span<const std::uint32_t> tokens, std::size_t start);
    void prepare_rotation(RotaryPosition position);
    Vector attend(const std::string & prefix, LayerState & layer, std::vector<Vector> projected, RotaryPosition position,
            const SparseAttentionResidual * residual = nullptr);
    Vector experts(unsigned layer, std::span<const float> input, std::span<const float> logits, bool shared, bool admit);
    void block(unsigned layer, LayerState & memory, std::span<float> residual, RotaryPosition position, bool admit,
            RecurrentPlacement placement = {}, const TensorView * next_projection = nullptr);
    using LayerRows = std::span<const SequenceRows<LayerState *>>;
    void recurrent_tile(unsigned layer, LayerState & memory, std::span<float> residuals, LayerRows segments = {});
    void sparse_tile(unsigned layer, LayerState & memory, std::span<float> residuals,
            std::span<const PromptItem> prompt, bool history_only = false, LayerRows segments = {});
    void apply_prompt_experts(unsigned layer, std::span<float> residuals, std::span<const float> routing, bool shared);
    struct TrunkResult { Vector residual; bool on_device = false; unsigned endpoint = max_agents; };
    struct Step {
        Sequence & sequence;
        EngramFilter & filter;
        std::span<const std::uint32_t> tokens;
        std::span<const PromptItem> input;
        TrunkResult & hidden;
        CompletionTiming * timing;
        const Sampling * sampling = nullptr;
        std::mt19937_64 * random = nullptr;
        std::uint32_t next = 0;
        std::size_t remaining = 0;
        bool done = false;
        std::exception_ptr error{};
        std::chrono::steady_clock::time_point first_submission{};
    };
    std::mutex compute, queue_mutex;
    std::condition_variable ready;
    std::deque<Step *> queue;
    bool running = false;
    unsigned previous_decode_rows = 0;
    const std::size_t mixed_prefill = mixed_prefill_limit();
    std::atomic_uint active{0};
    void submit(Step & step);
    void batch(std::span<Step *> steps);
    void rank_batch(std::span<Step *> steps, std::span<const float> residuals);
    TrunkResult trunk_step(std::span<const std::uint32_t> tokens, std::vector<LayerState> & history,
            EngramFilter & engram_filter, const PromptItem & item, bool admit, bool keep_for_head, bool warm_decode = false);
    TrunkResult prefill_tile(std::span<const std::uint32_t> tokens, std::vector<LayerState> & history,
            EngramFilter & engram_filter, std::span<const PromptItem> prompt, std::span<const float> previous,
            LayerState * draft);
    Vector draft_inputs(std::span<const float> previous, std::span<const float> hidden, std::span<const PromptItem> items);
    Vector verify_tile(std::span<const std::uint32_t> tokens, std::span<const PromptItem> inputs,
            EngramFilter & filter, std::array<EngramFilter, 2> & snapshots);
    Vector draft_step(LayerState & draft, std::span<const float> previous, const PromptItem & item, bool admit);
    Vector scores(std::span<const float> residual, bool draft);
    std::uint32_t head_token(const TrunkResult & hidden, const Sampling & sampling, std::mt19937_64 & random);
};

std::uint32_t sample(std::span<const float> scores, const Sampling & settings, std::mt19937_64 & random);

}
