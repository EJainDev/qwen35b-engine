#pragma once

#include "qwen35b/model_archive.hpp"
#include "qwen35b/attention_history.hpp"

namespace qwen35b {

struct Sampling {
    float temperature = 1.0f;
    unsigned top_k = 20;
    float top_p = 0.95f;
    std::uint64_t seed = 0;
    unsigned draft_depth = 2;
    bool adaptive = false;
};

struct Completion {
    std::vector<std::uint32_t> tokens;
    std::size_t proposed = 0;
    std::size_t matched = 0;
    std::size_t rounds = 0, first_trials = 0, first_hits = 0, second_trials = 0, second_hits = 0;
    double draft_ms = 0, verify_ms = 0, commit_ms = 0, head_ms = 0;
};

struct DecodeProfile;

struct RequestProfile {
    double compute_wait_ms = 0, kv_pin_ms = 0, first_batch_wait_ms = 0;
    double render_ms = 0, route_ms = 0, restore_ms = 0, model_ms = 0, save_ms = 0;
    std::vector<std::size_t> tiles;
    std::size_t scalar_tokens = 0, saves = 0;
    std::size_t hits = 0, misses = 0, evictions = 0, resident_bytes = 0;
    std::size_t streamed_routes = 0, streamed_bytes = 0, decode_hits = 0, decode_misses = 0;
};

struct ContextReservation { unsigned agent; std::size_t tokens; };
struct CompletionTiming {
    std::shared_ptr<const ContextReservation> reservation;
    RequestProfile * phases = nullptr;
    std::string effort;
    double prefill_seconds = 0;
    double first_token_seconds = 0;
    DecodeProfile * profile = nullptr;
    void (*prefill_progress)(std::size_t processed, std::size_t total, double seconds) = nullptr;
    void (*cache_ready)(void * context) = nullptr;
    void (*generated_token)(std::uint32_t token, void * context) = nullptr;
    void (*token_scores)(std::uint32_t token, std::span<const float> logits, void * context) = nullptr;
    void * generated_token_context = nullptr;
    // Optional diagnostics for comparing full next-token distributions.
    bool scalar_prefill = false;
    bool cache_prompt = false;
    std::size_t cache_boundary = 0; // Optional stable prefix before the chat generation suffix.
    std::size_t cached_tokens = 0;
    std::size_t matching_tokens = 0, cache_entries = 0;
    bool cache_eligible = false;
    bool live_cache_hit = false;
    std::size_t cache_bytes_before = 0;
    std::size_t conversation_boundary = 0, tool_boundary = 0;
    std::size_t cache_write_tokens = 0;
    bool (*stop_requested)(void *) = nullptr;
    std::vector<float> * first_logits = nullptr;
    unsigned agent = 0;
    unsigned concurrent_requests = 0;
    unsigned prefill_batch = 0, decode_batch = 0;
    std::size_t shared_decode_steps = 0;
};

struct PromptItem {
    std::uint32_t token;
    RotaryPosition position;
    std::span<const float> embedding{};
};

class TextInference {
public:
    static constexpr std::size_t max_context = 1u << 20;
    static constexpr unsigned max_agents = 4;
    TextInference(const ModelArchive & model, const Engram & engram, std::size_t context = max_context,
            bool mtp = false, unsigned agents = 1);
    ~TextInference();
    static constexpr std::size_t share(unsigned active) {
        return active ? (max_context / 1024 / active) * 1024 : max_context;
    }
    std::size_t context_per_agent() const;
    std::size_t expert_bytes() const;
    std::shared_ptr<const ContextReservation> reserve(unsigned agent, std::size_t tokens);
    struct CacheCandidate {
        std::string prior_effort;
        std::size_t prior_length = 0;
        std::size_t tokens = 0;
        std::size_t matching = 0;
        std::uint64_t last_use = 0;
    };
    CacheCandidate cache_candidate(unsigned agent, std::span<const PromptItem> prompt);
    Completion complete(std::span<const std::uint32_t> prompt, std::size_t max_tokens, Sampling sampling = {},
            CompletionTiming * timing = nullptr, std::size_t synthetic_history = 0);
    Completion complete(std::span<const PromptItem> prompt, std::size_t max_tokens, Sampling sampling = {},
            CompletionTiming * timing = nullptr);
private:
    Completion complete_with_history(std::span<const PromptItem> prompt, std::size_t max_tokens, Sampling sampling,
            CompletionTiming * timing, std::size_t synthetic_history);
    struct State;
    std::unique_ptr<State> state_;
};

}
