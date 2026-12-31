#pragma once

#include "qwen35b/expert_executor.hpp"
#include "host_budget.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <numeric>
#include <semaphore>
#include <thread>
#include <sys/resource.h>

namespace qwen35b {

// One writer (the CPU learner). Only immutable dimensions, the mailbox and
// the convergence bitset cross threads. No CUDA context or model views here.
class RoutePredictor {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr unsigned layers = 40, width = 2048, experts = 256, rank = 16;
    using Ids = std::array<std::uint8_t, routed_experts>;
    using Probabilities = std::array<float, experts>;

    static unsigned setting(const char * name, unsigned initial, unsigned minimum, unsigned maximum) {
        if (const auto * value = std::getenv(name)) {
            const auto end = value + std::char_traits<char>::length(value);
            unsigned parsed{};
            const auto [next, error] = std::from_chars(value, end, parsed);
            if (error == std::errc{} && next == end && parsed >= minimum && parsed <= maximum) return parsed;
        }
        return initial;
    }

    static std::unique_ptr<RoutePredictor> create(const ModelArchive & model, unsigned distance) noexcept {
        if (!setting("QWEN35B_PREDICTOR", 1, 0, 1) || host::available() < sizeof(RoutePredictor) + (768ull << 20))
            return {};
        try {
            return std::unique_ptr<RoutePredictor>(new RoutePredictor(model, distance));
        } catch (...) {
            return {}; // Host pressure or no worker available. Keep history.
        }
    }

    ~RoutePredictor() {
        worker.request_stop();
        wake.release();
        worker.join();
    }

    unsigned converged() const { return std::popcount(frozen.load(std::memory_order_relaxed)); }

    // Single outstanding command. Combine L's observation and L-distance's
    // delayed supervision. A dropped command never shifts the label stream.
    bool offer(std::uint64_t step, unsigned layer, std::span<const float> row, const Ids & ids,
            bool speculate, Clock::time_point finish_by) {
        const auto mask = frozen.load(std::memory_order_relaxed);
        const bool label = layer >= distance && !(mask & (1ull << (layer - distance)));
        const bool capture = layer + distance < layers && (speculate || !(mask & (1ull << layer)));
        if (!label && !capture) return true;
        if (busy.load(std::memory_order_acquire)) return false;
        job.step = step;
        job.layer = layer;
        job.ids = ids;
        job.capture = capture;
        job.finish_by = finish_by;
        if (capture) std::copy_n(row.begin(), width, job.input.begin());
        busy.store(true, std::memory_order_relaxed);
        wake.release();
        return true;
    }

    const Probabilities * poll(std::uint64_t step, unsigned layer) const {
        // Same producer as offer(). Never hold this view across an offer.
        if (busy.load(std::memory_order_acquire) || !job.valid || job.step != step || job.layer != layer)
            return nullptr;
        return &job.output;
    }

private:
    static constexpr unsigned training = 256, validation = 64, bins = 8;
    using Vector = std::array<float, rank>;
    struct Sample {
        std::uint64_t step = 0;
        std::array<float, width> input;
        Vector hidden;
        Probabilities probabilities;
    };
    struct Bin { unsigned count = 0, hits = 0; };
    struct Head {
        std::array<Vector, width> projection;
        std::array<Vector, experts> classifier{};
        Probabilities bias;
        unsigned trained = 0, tested = 0, hits = 0, rounds = 0;
        std::array<Bin, bins> reliability{};
        bool stopped(unsigned gate) const {
            return tested == validation && hits * 100 >= gate * validation * routed_experts;
        }
        void initialize(unsigned source) {
            // Symmetry breaking only. Never issue a hint from an unvalidated head.
            unsigned seed = source + 1;
            for (auto & row : projection) for (auto & v : row) {
                seed = 1664525u * seed + 1013904223u;
                v = (int(seed >> 16) - 32768) * (0.032f / 32768);
            }
            bias.fill(std::log(float(routed_experts) / (experts - routed_experts)));
        }
        bool forward(Sample & sample, const std::array<float, width> & input) const {
            const auto ss = std::inner_product(input.begin(), input.end(), input.begin(), 0.f);
            if (!std::isfinite(ss) || ss < 1.e-12f) return false;
            const auto scale = std::sqrt(width / ss);
            auto & h = sample.hidden;
            h.fill(0);
            for (unsigned j = 0; j < width; ++j) {
                const float x = sample.input[j] = input[j] * scale;
                for (unsigned k = 0; k < rank; ++k) h[k] += x * projection[j][k];
            }
            for (auto & value : h) value = std::tanh(value);
            for (unsigned i = 0; i < experts; ++i) {
                const auto z = std::inner_product(h.begin(), h.end(), classifier[i].begin(), bias[i]);
                sample.probabilities[i] = 1.f / (1.f + std::exp(-std::clamp(z, -20.f, 20.f)));
            }
            return true;
        }
        static unsigned bin(float p) { return std::min(bins - 1, unsigned(p * bins)); }
        float confidence(float p) const {
            const auto & b = reliability[bin(p)];
            // Sparse bins shrink toward zero. Never inflate a model probability.
            return std::min(p, float(b.hits) / (b.count + 4));
        }
        void learn(const Sample & s, const Ids & ids) {
            Probabilities target{};
            for (auto id : ids) target[id] = 1.f;
            if (trained < training) {
                // Online logistic loss on all 256 membership labels. Normalize
                // the input step by width, backpropagate with pre-update weights.
                Vector delta{};
                for (unsigned i = 0; i < experts; ++i) {
                    const float error = target[i] - s.probabilities[i];
                    bias[i] = std::clamp(bias[i] + .05f * error, -16.f, 16.f);
                    for (unsigned k = 0; k < rank; ++k) {
                        auto & w = classifier[i][k];
                        delta[k] += w * error;
                        w = std::clamp(w + .05f * error * s.hidden[k], -4.f, 4.f);
                    }
                }
                for (unsigned k = 0; k < rank; ++k)
                    delta[k] *= (.15f / width) * (1.f - s.hidden[k] * s.hidden[k]);
                for (unsigned j = 0; j < width; ++j) for (unsigned k = 0; k < rank; ++k) {
                    auto & w = projection[j][k];
                    w = std::clamp(w + s.input[j] * delta[k], -1.f, 1.f);
                }
                ++trained;
                return;
            }
            // Consecutive, later, never-trained-on examples, fixed weights.
            std::array<unsigned, experts> order;
            std::iota(order.begin(), order.end(), 0u);
            const auto & p = s.probabilities;
            std::partial_sort(order.begin(), order.begin() + routed_experts, order.end(),
                    [&](unsigned a, unsigned b) { return p[a] == p[b] ? a < b : p[a] > p[b]; });
            for (unsigned i = 0; i < routed_experts; ++i) hits += unsigned(target[order[i]]);
            for (unsigned i = 0; i < experts; ++i) {
                auto & b = reliability[bin(p[i])];
                ++b.count;
                b.hits += unsigned(target[i]);
            }
            ++tested;
        }
        void resume() {
            trained = tested = hits = 0;
            reliability = {};
            ++rounds;
        }
    };

    const unsigned distance, gate;
    const ModelArchive::FileIdentity identity;
    std::array<Head, layers> heads;
    std::array<Sample, layers> samples;
    std::string path;
    std::atomic<std::uint64_t> frozen{0};
    struct {
        std::uint64_t step;
        unsigned layer;
        Ids ids;
        bool capture, valid = false;
        Clock::time_point finish_by;
        std::array<float, width> input;
        Probabilities output;
    } job;
    std::atomic<bool> busy{false};
    std::counting_semaphore<2> wake{0};
    std::jthread worker;

    RoutePredictor(const ModelArchive & model, unsigned gap) :
            distance(gap), gate(setting("QWEN35B_PREDICTOR_ACCURACY", 60, 1, 100)), identity(model.file_identity()) {
        configure_path();
        const bool loaded = load();
        for (unsigned i = 0; i + distance < layers; ++i) {
            auto & h = heads[i];
            if (!loaded) {
                h = Head{};
                h.initialize(i);
            } else if (h.stopped(gate)) frozen.fetch_or(1ull << i);
            else if (h.tested == validation) h.resume(); // higher gate on restart
        }
        worker = std::jthread([this](std::stop_token stop) { run(stop); });
    }

    void run(std::stop_token stop) {
        setpriority(PRIO_PROCESS, 0, std::max(10, getpriority(PRIO_PROCESS, 0)));
        unsigned dirty = 0;
        auto last = Clock::now();
        for (;;) {
            // A short request can leave dirty heads idle indefinitely. The
            // worker alone owns the weights, including during an idle save.
            if (!dirty) wake.acquire();
            else if (!wake.try_acquire_until(last + std::chrono::seconds(30))) {
                if (Clock::now() - last >= std::chrono::seconds(30)) {
                    if (save()) dirty = 0;
                    else std::fputs("route predictor checkpoint write failed\n", stderr);
                    last = Clock::now();
                }
                continue;
            }
            if (stop.stop_requested()) break;
            const auto l = job.layer;
            job.valid = false;
            if (job.capture && Clock::now() < job.finish_by) {
                auto & s = samples[l];
                const auto & head = heads[l];
                if (head.forward(s, job.input)) {
                    s.step = job.step;
                    if (head.stopped(gate)) {
                        std::ranges::transform(s.probabilities, job.output.begin(),
                                [&](float p) { return head.confidence(p); });
                        job.valid = true;
                    }
                }
            }
            if (l >= distance && Clock::now() < job.finish_by) {
                auto & s = samples[l - distance];
                auto & h = heads[l - distance];
                if (s.step == job.step && !h.stopped(gate)) {
                    s.step = 0;
                    h.learn(s, job.ids);
                    ++dirty;
                    if (h.stopped(gate)) frozen.fetch_or(1ull << (l - distance));
                    else if (h.tested == validation) h.resume();
                }
            }
            if (dirty && Clock::now() - last >= std::chrono::seconds(30)) {
                if (save()) dirty = 0;
                else std::fputs("route predictor checkpoint write failed\n", stderr);
                last = Clock::now();
            }
            busy.store(false, std::memory_order_release);
        }
        if (dirty && !save()) std::fputs("route predictor checkpoint write failed\n", stderr);
    }

    void configure_path();
    bool load();
    bool save() const;
};

} // namespace qwen35b
