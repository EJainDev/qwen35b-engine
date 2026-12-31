#pragma once

#include "qwen35b/attention_history.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <iosfwd>
#include <utility>

namespace qwen35b {

enum class DecodePhase {
    cuda_dense, cuda_head, cuda_hit, cpu_miss, intel_staging, cache_admit,
    route_merge, engram, attention, recurrent, mtp_input, mtp_total, intel_kernels, count
};

struct DecodeProfile {
    static constexpr std::size_t count = static_cast<std::size_t>(DecodePhase::count);
    std::array<double, count> seconds{};
    std::array<std::size_t, count> calls{};
    std::size_t expert_hits = 0;
    KvCacheStats prefill_kv, decode_kv;
    std::size_t expert_misses = 0;
    std::size_t verification_layers = 0, unique_experts = 0, verification_routes = 0;
    std::size_t admitted_bytes = 0;
    std::size_t cached_bytes = 0, peak_resident = 0;
    std::size_t resident_bytes = 0;
    std::size_t evictions = 0;
    std::size_t prefetched_bytes = 0;
    std::size_t prefetched_hits = 0;
    std::size_t predictor_drops = 0, predictor_frozen = 0, predictor_ready = 0;
    std::size_t learned_bytes = 0, learned_hits = 0, prefetch_expired = 0;
    std::size_t demand_submitted = 0, demand_used = 0, demand_bytes = 0, demand_late = 0;
    std::size_t hit_bytes = 0, cpu_weight_bytes = 0, activation_bytes = 0;
    double demand_ready_us = 0, demand_wait_us = 0, estimated_saved_us = 0;
    std::ostream * expert_trace = nullptr;
};

inline thread_local DecodeProfile * active_decode_profile = nullptr;

class DecodeProfileSession {
public:
    explicit DecodeProfileSession(DecodeProfile * profile) : previous_(std::exchange(active_decode_profile, profile)) {}
    ~DecodeProfileSession() { active_decode_profile = previous_; }
private:
    DecodeProfile * previous_;
};

class DecodeScope {
public:
    explicit DecodeScope(DecodePhase phase) :
        profile_(active_decode_profile), phase_(static_cast<std::size_t>(phase)),
        start_(profile_ ? Clock::now() : Clock::time_point{}) {}

    ~DecodeScope() {
        if (profile_) {
            profile_->seconds[phase_] += std::chrono::duration<double>(Clock::now() - start_).count();
            ++profile_->calls[phase_];
        }
    }
private:
    using Clock = std::chrono::steady_clock;
    DecodeProfile * profile_;
    std::size_t phase_;
    Clock::time_point start_;
};
}
