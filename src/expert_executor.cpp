#include "qwen35b/expert_executor.hpp"
#include "qwen35b/attention_history.hpp"
#include "cpu_experts.hpp"
#include "rtx_arena.hpp"
#include "decode_profile.hpp"
#include "route_checkpoint.hpp"


#include <algorithm>
#include <boost/container/static_vector.hpp>
#include <boost/container/small_vector.hpp>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <numeric>
#include <ostream>
#include <stdexcept>
#include <thread>

namespace qwen35b {
namespace {

constexpr std::size_t decay_steps = 4096;
constexpr std::size_t mib = 1024 * 1024;
constexpr auto staging = 1152 * mib;
struct CacheDecay {
    float usage;
    float recency;
};

const CacheDecay & cache_decay(std::size_t age) {
    static const auto decay = [] {
        std::array<CacheDecay, decay_steps> result{};
        for (std::size_t i = 0; i < result.size(); ++i) {
            result[i] = {std::exp2(-float(i) / 640), std::exp2(-float(i) / 160)};
        }
        return result;
    }();
    return decay[std::min(age, decay.size() - 1)];
}

}

class ExpertPrefetch {
public:
    static constexpr unsigned layers = 40;
    const unsigned distance = 1 + RoutePredictor::setting("QWEN35B_PREDICTOR_SKIP", 1, 0, layers - 2);
    const float threshold = RoutePredictor::setting("QWEN35B_PREDICTOR_CONFIDENCE", 55, 1, 100) / 100.f;
    std::unique_ptr<RoutePredictor> predictor;
    static constexpr unsigned expert_count = 256;
    static constexpr std::size_t space = 24ull * 1024 * 1024;
    static constexpr std::size_t bytes_per_token = 8 * mib;
    // Reserve half the scalar wire budget for current routes. Grouped prompt
    // admissions keep the full allowance. Work can cross token boundaries.
    std::size_t queued_bytes = 0;
    static constexpr std::size_t transfer_limit = 32ull * 1024 * 1024;
    std::size_t background_limit() const { return current ? transfer_limit / 2 : transfer_limit; }
    using Clock = std::chrono::steady_clock;
    static double micros(Clock::duration d) { return std::chrono::duration<double, std::micro>(d).count(); }
    static constexpr double wire = 15000; // bytes/us, lower end of 15–16 GB/s
    static constexpr double gpu = 150000;
    static constexpr double issue = 12;
    // Priors for CPU team dispatch plus packed weight reads. Update by group
    // size: a one-row miss cannot be costed as 1/N of an N-row launch.
    static constexpr double cpu_fixed = 70;
    std::array<double, routed_experts + 2> cpu_us_per_mb{};
    std::array<unsigned, routed_experts + 2> splits_since_sample{};
    double staging_us_per_mb = 40;
    double cpu_time(std::size_t n, std::size_t bytes) const {
        const double rate = cpu_us_per_mb[n];
        return n ? cpu_fixed + (rate ? rate : 60) * bytes / 1e6 : 0;
    }
    void train_cpu(std::size_t n, std::size_t bytes, double us) {
        splits_since_sample[n] = 0;
        auto & rate = cpu_us_per_mb[n];
        const auto sample = std::clamp((us - cpu_fixed) * 1e6 / bytes, 5., 500.);
        rate = rate ? 0.875 * rate + 0.125 * sample : sample;
    }
    static double join(double hits, double cpu, std::size_t rows, std::size_t width) {
        return std::max(hits, cpu) + rows * width * sizeof(float) / wire + (rows > 1 ? 4 : 0);
    }

    using RouteIds = std::array<std::uint8_t, routed_experts>;
    struct Sample {
        RouteIds experts{};
        RouteIds trigger{};
    };
    struct LayerRoutes {
        std::array<Sample, 6> recent{};
        unsigned next = 0;
        unsigned samples = 0;
    };
    struct TokenRoutes {
        std::uint32_t token = std::numeric_limits<std::uint32_t>::max();
        std::array<LayerRoutes, layers> routes;
    };
    std::atomic_size_t outstanding{0};
    struct Transfer {
        std::atomic_size_t * reserved = nullptr;
        ~Transfer() { if (reserved) reserved->fetch_sub(bytes, std::memory_order_relaxed); }
        bool learned = false;
        std::atomic<bool> ready{false};
        RtxDevice::Resident weights;
        bool demand = false; // guarded by mutex after enqueue
        std::size_t bytes = 0;
        Clock::time_point submitted{};
    };
    struct Prediction {
        ExpertKey key{};
        std::shared_ptr<Transfer> transfer;
    };

    explicit ExpertPrefetch(RtxDevice & device, const ModelArchive & model) :
            predictor(RoutePredictor::create(model, distance)), worker([this, &device](std::stop_token stop) {
        // Stage the next upload while the preceding DMA runs. Never publish
        // an in-flight prediction: discarding it on the decode thread would
        // otherwise synchronize its CUDA event in Allocation::~Allocation.
        std::shared_ptr<Transfer> pending_copy;
        auto publish = [&] {
            if (!pending_copy) return;
            try {
                RtxDevice::complete_upload(pending_copy->weights);
            } catch (const std::exception &) {
                pending_copy->weights.reset();
            }
            pending_copy->ready.store(true, std::memory_order_release);
            active_bytes.fetch_sub(pending_copy->bytes, std::memory_order_relaxed);
            pending_copy.reset();
        };
        for (;;) {
            std::unique_lock lock(mutex);
            if (jobs.empty() && pending_copy) {
                lock.unlock();
                publish();
                continue;
            }
            if (!work_available.wait(lock, stop, [this] { return !jobs.empty(); }) || stop.stop_requested()) {
                return;
            }
            auto job = std::move(jobs.front());
            jobs.pop_front();
            auto transfer = job.transfer.lock();
            if (transfer) active_bytes.fetch_add(transfer->bytes, std::memory_order_relaxed);
            lock.unlock();
            if (transfer) {
                try {
                    if ((job.latest == Clock::time_point::max() || Clock::now() < job.latest) &&
                            device.cache_transfer_available(true)) {
                        transfer->weights = device.upload(*job.weights, true, job.keep_gap);
                    }
                } catch (const std::exception &) {
                    // A failed speculative copy leaves the normal CPU route available.
                }
                if (job.foreground) {
                    std::lock_guard handoff(mutex);
                    if (transfer->demand) {
                        // Hand off the event, not a synchronized allocation.
                        // Only start_experts may consume it after publication.
                        transfer->submitted = Clock::now();
                        active_bytes.fetch_sub(transfer->bytes, std::memory_order_relaxed);
                        transfer->ready.store(true, std::memory_order_release);
                        submitted.notify_one();
                        continue;
                    }
                }
                publish();
                pending_copy = std::move(transfer);
            } else {
                publish();
            }
        }
    }) { admissions.reserve(6); }

    bool schedule(Prediction & prediction, ExpertKey key, const ExpertWeights & weights, std::size_t keep_gap = 0,
            bool demand = false, std::size_t ahead = 0, Clock::time_point latest = Clock::time_point::max(),
            bool learned = false) try {
        const bool speculative = latest != Clock::time_point::max();
        std::unique_lock lock(mutex, std::defer_lock);
        if (speculative) {
            if (!lock.try_lock() || !jobs.empty() || active_bytes.load(std::memory_order_relaxed) ||
                    Clock::now() >= latest) return false;
        } else lock.lock();
        if (demand ? active_bytes.load(std::memory_order_relaxed) > ahead : jobs.size() >= 6)
            return false;
        const auto bytes = weights.bytes();
        // Include ready, unclaimed copies and orphaned in-flight work across steps.
        // Reserve the last 8 MiB for foreground work.
        if (bytes + outstanding.load(std::memory_order_relaxed) > (demand ? space : space - bytes_per_token))
            return false;
        auto transfer = std::make_shared<Transfer>();
        transfer->bytes = bytes;
        outstanding.fetch_add(bytes, std::memory_order_relaxed);
        transfer->reserved = &outstanding;
        transfer->demand = demand;
        transfer->learned = learned;
        const Job job{&weights, transfer, keep_gap, demand, latest};
        if (demand) jobs.push_front(job);
        else jobs.push_back(job);
        prediction = {key, std::move(transfer)};
        work_available.notify_one();
        return true;
    } catch (const std::bad_alloc &) {
        // Queue allocations precede publication. Keep this exact route on CPU.
        return false;
    }

    RtxDevice::Resident claim(Transfer & transfer, Clock::time_point deadline) {
        std::unique_lock lock(mutex);
        if (!submitted.wait_until(lock, deadline, [&] { return transfer.ready.load(std::memory_order_acquire); })) {
            // The worker retires any late DMA. Never wait for it on the CPU path.
            transfer.demand = false;
            return {};
        }
        return std::move(transfer.weights);
    }
    std::atomic_size_t active_bytes{0};

    void begin(std::uint32_t token) {
        triggers = {};
        remaining = bytes_per_token;
        current = &history[token % history.size()];
        if (current->token != token) {
            *current = TokenRoutes{};
            current->token = token;
        }
    }

    void observe(std::span<const ExpertRoute> routes) {
        const auto layer = routes.front().key.layer;
        if (!current || layer >= layers || routes.size() < routed_experts) {
            return;
        }
        const auto routed = routes.first(routed_experts);
        if (std::ranges::any_of(routed, [](const ExpertRoute & route) { return route.key.expert >= expert_count; })) {
            return;
        }
        RouteIds ids;
        std::ranges::transform(routed, ids.begin(), [](const ExpertRoute & route) { return route.key.expert; });
        observe(layer, ids);
    }

    void observe(unsigned layer, const RouteIds & ids) {
        auto & previous = current->routes[layer];
        auto & sample = previous.recent[previous.next];
        auto & trigger = triggers[layer % distance];
        sample.trigger = trigger;
        sample.experts = ids;
        trigger = ids;
        previous.next = (previous.next + 1) % previous.recent.size();
        previous.samples = std::min<unsigned>(previous.samples + 1, previous.recent.size());
    }

    RtxDevice::Resident take(ExpertKey key, bool admit) {
        // Admission collection may be blocked behind an older copy. A ready
        // exact match can leave that queue directly at the routing fence.
        for (auto it = admissions.begin(); it != admissions.end(); ++it) {
            if (it->key != key || !it->transfer->ready.load(std::memory_order_acquire)) continue;
            auto weights = std::move(it->transfer->weights);
            admissions.erase(it);
            if (weights) return weights;
            break;
        }
        if (key.layer >= layers) return {};
        for (auto & entry : pending[key.layer]) {
            if (entry.key == key && entry.transfer) {
                auto transfer = std::move(entry.transfer);
                if (!transfer->ready.load(std::memory_order_acquire)) {
                    // A late prediction is still useful to the cache. The CPU
                    // handles this row, and remember() skips a duplicate upload.
                    if (admit && admissions.size() < 6)
                        admissions.push_back({key, std::move(transfer)});
                    return {};
                }
                if (transfer->weights && active_decode_profile) {
                    ++active_decode_profile->prefetched_hits;
                    if (transfer->learned) ++active_decode_profile->learned_hits;
                }
                return std::move(transfer->weights);
            }
        }
        return {};
    }

    std::array<TokenRoutes, 512> history;
    std::vector<std::uint32_t> prompt_tokens;
    bool warm_four_decode = false;
    std::vector<std::array<RouteIds, layers>> prompt_routes;
    TokenRoutes * current = nullptr;
    std::array<std::array<Prediction, 1>, layers> pending;
    std::uint64_t step = 0;
    std::array<Clock::time_point, layers> starts{}, deadlines{};
    std::array<double, layers> window{};
    std::array<RoutePredictor::Probabilities, layers> hints{};
    std::array<bool, layers> valid{};
    static auto us(double value) { return std::chrono::microseconds(static_cast<long long>(value)); }
    void start_step() {
        ++step;
        starts = {};
        deadlines = {};
        valid = {};
        pending = {};
    }
    void stamp(unsigned layer) {
        const auto now = starts[layer] = Clock::now();
        if (layer < distance || starts[layer - distance] == Clock::time_point{}) return;
        const auto source = layer - distance;
        const double elapsed = std::min(micros(now - starts[source]), 1500. * distance);
        auto & prior = window[source];
        // Drop quickly on faster steps, recover slowly. Leave 25% for jitter.
        prior = prior ? std::min(elapsed, .9 * prior + .1 * elapsed) : elapsed;
    }
    bool room() const {
        return remaining && queued_bytes < background_limit() &&
                outstanding.load(std::memory_order_relaxed) < space - bytes_per_token;
    }
    void submit(unsigned layer, std::span<const float> input, double slack, bool demand) {
        const auto now = Clock::now();
        const auto finish = starts[layer] + us(slack - 12.);
        const auto target = layer + distance;
        if (target < layers) deadlines[target] = starts[layer] + us(.75 * window[layer]);
        if (!predictor || input.size() != RoutePredictor::width) return;
        if (active_decode_profile) active_decode_profile->predictor_frozen = predictor->converged();
        // Unconverged heads can still learn without scheduling a transfer.
        const bool speculate = target < layers && room() && deadlines[target] > now + us(60);
        if (demand || finish < now + us(25) ||
                !predictor->offer(step, layer, input, triggers[layer % distance], speculate, finish)) {
            if (active_decode_profile) ++active_decode_profile->predictor_drops;
        }
    }
    std::vector<Prediction> admissions;
    std::array<RouteIds, layers> triggers;
    std::size_t remaining = 0;

private:
    struct Job {
        // Stable descriptor slots outlive the worker. Never borrow prompt-local views.
        const ExpertWeights * weights;
        std::weak_ptr<Transfer> transfer;
        std::size_t keep_gap;
        bool foreground;
        Clock::time_point latest;
    };
    std::mutex mutex;
    std::condition_variable_any work_available;
    std::condition_variable submitted;
    std::deque<Job> jobs;
    std::jthread worker;
};

ExpertExecutor::ExpertExecutor(const ModelArchive & weights, std::size_t budget, bool admit_on_first_use, unsigned agents) :
    weights_(weights), budget_(budget), admit_on_first_use_(admit_on_first_use), cpu_(std::make_unique<CpuExperts>()) {
    if (budget == 0 || budget > capacity) {
        throw std::invalid_argument("RTX expert cache budget must be between 1 byte and 3584 MiB");
    }
    if (budget == capacity && !admit_on_first_use_) {
        if (const auto * mode = std::getenv("QWEN35B_FAST_PREFILL"))
            fast_prefill_ = std::string_view(mode) == "1";
        // Calculate both budgets from free memory before applying the user's cap.
        std::size_t requested = capacity / mib;
        const auto * setting = std::getenv("QWEN35B_EXPERT_CACHE_MIB");
        if (setting) {
            const std::string_view value(setting);
            const auto [end, status] = std::from_chars(value.begin(), value.end(), requested);
            if (status != std::errc{} || end != value.end() || requested > capacity / mib) {
                throw std::invalid_argument("expert cache size must be between 0 and 3584 MiB");
            }
        }
        // Arena capacity already excludes driver and library headroom.
        // Extra contexts own their recurrent planes, sparse indices, KV cache
        // and attention buffers. Weights and projection scratch remain shared.
        const auto reserve = (4096 + 256 * (agents - 1)) * mib - cuda_headroom;
        const auto available = rtx_.available_memory();
        budget_ = available > reserve ? std::min(requested * mib, available - reserve) : 0;
        weighted_cache_ = true;
        if (budget_ > ExpertPrefetch::space) {
            prefetch_ = std::make_unique<ExpertPrefetch>(rtx_, weights);
            budget_ -= ExpertPrefetch::space;
            warm_decode_limit_ = std::min(requested * mib - ExpertPrefetch::space, budget_ + 512 * mib);
        }
        // A second large request also has the vocabulary projection resident.
        // Include retained residual streams and the shared dense/attention arena.
        const auto prompt_reserve = reserve + staging + (prefetch_ ? ExpertPrefetch::space : 0);
        if (available > prompt_reserve) {
            prompt_budget_ = std::min({budget_, available - prompt_reserve,
                    capacity - staging - ExpertPrefetch::space});
        }
    }
    descriptors_.resize((ExpertPrefetch::layers + 1) * (ExpertPrefetch::expert_count + 1));
    entries_.resize(descriptors_.size());
    base_decode_ = decode_budget_ = budget_;
    base_prompt_ = prompt_budget_;
    base_warm_ = warm_decode_limit_;
}

std::size_t ExpertExecutor::index(ExpertKey key) {
    constexpr auto count = ExpertPrefetch::expert_count;
    if (key.layer > ExpertPrefetch::layers || (key.expert != ExpertKey::shared && key.expert >= count))
        throw std::invalid_argument("invalid expert layer or ID");
    const auto id = key.expert == ExpertKey::shared ? count : key.expert;
    return std::size_t(key.layer) * (count + 1) + id;
}

const ExpertWeights & ExpertExecutor::descriptor(ExpertKey key) {
    auto & slot = descriptors_[index(key)];
    if (!slot) slot.emplace(ExpertWeights::from_model(weights_, key));
    return *slot;
}

void ExpertExecutor::history_budget(std::size_t device_bytes) {
    // Backing pages and pooled indices displace replaceable experts.
    // Keep grouped streaming usable even when the retention quota is zero.
    const auto reduce = [device_bytes](std::size_t base) {
        return base - std::min(base, device_bytes);
    };
    decode_budget_ = reduce(base_decode_);
    warm_decode_limit_ = reduce(base_warm_);
    prompt_budget_ = reduce(base_prompt_);
    prompt_extra_ = 0;
    const auto tile = device_bytes > 1536 * mib ? 512u : device_bytes > 768 * mib ? 1024u :
            device_bytes > 256 * mib ? 2048u : RtxDevice::prompt_capacity;
    tile_limit_.store(tile, std::memory_order_relaxed);
    budget_ = decode_budget_;
    trim_cache(0);
}

ExpertExecutor::~ExpertExecutor() = default;

CpuWorkers & ExpertExecutor::cpu_workers() { return cpu_->workers(); }

std::size_t ExpertExecutor::decode_budget(bool warm) const {
    if (!warm || warm_decode_limit_ <= decode_budget_) return decode_budget_;
    // Only count contiguous headroom after a complete step of this width.
    // The transfer worker rechecks the staging reserve at allocation time.
    const auto gap = rtx_.largest_gap();
    constexpr auto reserve = staging + ExpertPrefetch::space;
    const auto growth = gap > reserve ? gap - reserve : 0;
    return std::clamp(stats_.resident_bytes + growth, decode_budget_, warm_decode_limit_);
}

void ExpertExecutor::begin_token(std::uint32_t token, bool warm_decode) {
    prompt_extra_ = 0;
    budget_ = decode_budget(warm_decode);
    trim_cache(0);
    if (prefetch_) {
        collect_admissions();
        prefetch_->queued_bytes = 0;
        prefetch_->start_step();
        prefetch_->begin(token);
    }
}

void ExpertExecutor::begin_prefill_batch(std::span<const std::uint32_t> tokens, bool warm_decode) {
    // Leave room for the full vocabulary head on subsequent requests, the temporary
    // experts of one layer, and retained prompt activations alongside the fixed KV cache.
    budget_ = grouped_prompt(tokens.size()) ? prompt_budget_ + prompt_extra_ :
            decode_budget(warm_decode && tokens.size() >= 2 && tokens.size() <= RtxDevice::max_agents);
    if (prefetch_) {
        collect_admissions();
        prefetch_->queued_bytes = 0;
        prefetch_->start_step();
        prefetch_->current = nullptr;
    }
    trim_cache((384 * mib) + (staging - 384 * mib) * tokens.size() / RtxDevice::prompt_capacity);
    if (prefetch_) {
        prefetch_->warm_four_decode = warm_decode && tokens.size() == RtxDevice::max_agents;
        prefetch_->prompt_tokens.assign(tokens.begin(), tokens.end());
        prefetch_->prompt_routes.resize(tokens.size());
    }
}

void ExpertExecutor::evict(Entry & old) {
    stats_.resident_bytes -= old.bytes;
    lru_.erase(old.recency);
    old.weights.reset();
    old.bytes = 0;
    ++stats_.evictions;
}

void ExpertExecutor::trim_cache(std::size_t required) {
    if (stats_.resident_bytes > budget_ || (required && stats_.resident_bytes && rtx_.largest_gap() < required)) {
        // Experts grow down from the high end. Shrink from their low edge
        // so prefill can grow into a contiguous range even after LRU churn.
        std::vector<Entry *> by_address;
        by_address.reserve(lru_.size());
        for (const auto key : lru_) by_address.push_back(&entry(key));
        std::ranges::sort(by_address, std::greater{}, [](const Entry * item) {
            return RtxDevice::resident_address(item->weights);
        });
        auto target = budget_;
        // Releasing an entry returns its range to the arena immediately.
        for (;;) {
            while (stats_.resident_bytes > target) {
                const auto old = by_address.back();
                by_address.pop_back();
                evict(*old);
            }
            if (!required || !stats_.resident_bytes) break;
            const auto free = rtx_.largest_gap();
            if (free >= required) break;
            target -= std::min(target, std::max(256 * mib, required - free));
        }
    }
}

void ExpertExecutor::finish_prefill_batch(std::size_t committed) {
    budget_ = decode_budget_;
    if (prefetch_) {
        // Train in token order so the first decode token can reuse the entire prompt's route history.
        const auto count = std::min(committed, prefetch_->prompt_tokens.size());
        for (std::size_t i = 0; i < count; ++i) {
            prefetch_->begin(prefetch_->prompt_tokens[i]);
            const auto & routes = prefetch_->prompt_routes[i];
            for (unsigned layer = 0; layer < routes.size(); ++layer) {
                prefetch_->observe(layer, routes[layer]);
            }
        }
        // Only a complete tile has exercised peak scratch and all 40 layers.
        // Retain more of the next tile's hot experts for decode when there
        // is headroom, leaving space for the vocabulary and allocator slack.
        if (!prompt_extra_ && prefetch_->prompt_tokens.size() == RtxDevice::prompt_capacity &&
                prompt_budget_ && prompt_budget_ < decode_budget_) {
            constexpr auto headroom = 1152 * mib;
            const auto free = rtx_.available_memory();
            if (free > headroom) {
                prompt_extra_ = std::min({free - headroom, decode_budget_ - prompt_budget_, 640 * mib});
            }
        }
        prefetch_->prompt_tokens.clear();
        prefetch_->warm_four_decode = false;
        prefetch_->current = nullptr;
    }
}

void ExpertExecutor::release_prompt_buffers() {
    prompt_extra_ = 0;
    rtx_.release_prompt_buffers();
}

void ExpertExecutor::collect_admissions() {
    auto & pending = prefetch_->admissions;
    while (!pending.empty() && pending.front().transfer->ready.load(std::memory_order_acquire)) {
        auto item = std::move(pending.front());
        pending.erase(pending.begin());
        if (item.transfer->weights) {
            remember(item.key, descriptor(item.key), std::move(item.transfer->weights));
        }
    }
}

void ExpertExecutor::prefetch_experts(unsigned completed_layer) {
    using P = ExpertPrefetch;
    if (!budget_ || !prefetch_ || !prefetch_->current || completed_layer >= P::layers - prefetch_->distance) return;
    auto & p = *prefetch_;
    collect_admissions();
    const auto layer = completed_layer + p.distance;
    const auto deadline = p.deadlines[layer];
    if (!p.room() || deadline <= P::Clock::now() + P::us(30)) return;
    const auto * learned = p.predictor ? p.predictor->poll(p.step, completed_layer) : nullptr;
    auto & probabilities = p.hints[layer];
    const auto & recent = p.current->routes[layer];
    if (learned && active_decode_profile) ++active_decode_profile->predictor_ready;
    if (learned && std::ranges::any_of(*learned, [&](float v) { return v >= p.threshold; })) {
        probabilities = *learned;
    } else {
        learned = nullptr;
        if (!recent.samples) return;
        std::array<bool, P::expert_count> active{};
        for (const auto id : p.triggers[completed_layer % p.distance]) active[id] = true;
        probabilities.fill(0);
        float total = 0;
        for (const auto & sample : std::span(recent.recent).first(recent.samples)) {
            unsigned overlap = 0;
            for (const auto id : sample.trigger) overlap += active[id];
            const float weight = 1 + overlap * overlap;
            total += weight;
            for (const auto id : sample.experts) probabilities[id] += weight;
        }
        for (auto & value : probabilities) value /= total;
    }
    p.valid[layer] = true;
    // Only the best positive expected exposed time saved per MB competes
    // for idle staging. The deadline must cover the whole transfer.
    const auto now = P::Clock::now();
    unsigned best = P::expert_count;
    double best_score = 0;
    P::Clock::time_point latest;
    for (unsigned i = 0; i < probabilities.size(); ++i) {
        const auto probability = probabilities[i];
        if (probability < p.threshold) continue;
        const ExpertKey key{layer, i};
        const auto & slot = entry(key);
        if (slot.weights || std::ranges::any_of(p.admissions, [key](const auto & a) { return a.key == key; }))
            continue;
        const auto bytes = descriptor(key).bytes();
        if (bytes > budget_ || bytes > p.remaining || bytes + p.queued_bytes > p.background_limit()) continue;
        const double mb = bytes / 1e6;
        const double cost = 10. + mb * p.staging_us_per_mb + bytes / P::wire;
        const auto cutoff = deadline - P::us(cost + 15.);
        if (cutoff <= now) continue;
        const double saved = slot.avoided_us ? slot.avoided_us : p.cpu_time(1, bytes);
        const auto score = (probability * saved - (1 - probability) * cost) / mb;
        if (score > best_score) {
            best_score = score;
            best = i;
            latest = cutoff;
        }
    }
    if (best == P::expert_count) return;
    const ExpertKey key{layer, best};
    const auto & weights = descriptor(key);
    if (!p.schedule(p.pending[layer].front(), key, weights, budget_ > decode_budget_ ? staging : 0,
                false, 0, latest, learned != nullptr)) return;
    const auto bytes = weights.bytes();
    p.remaining -= bytes;
    p.queued_bytes += bytes;
    if (active_decode_profile) {
        active_decode_profile->prefetched_bytes += bytes;
        if (learned) active_decode_profile->learned_bytes += bytes;
    }
}

std::unique_ptr<SparseAttentionBackend> ExpertExecutor::sparse_attention(std::size_t context) {
    return rtx_.sparse_attention(context);
}

SparseDeviceInput ExpertExecutor::sparse_inputs_device(const MixWeights & mix, std::span<const float> residual,
        std::span<const TensorView * const> weights, std::span<const TensorView * const> gains, bool input_on_device) {
    return rtx_.sparse_inputs_device(mix, residual, weights, gains, input_on_device);
}

void ExpertExecutor::remember(ExpertKey key, const ExpertWeights & weights, RtxDevice::Resident resident) {
    const DecodeScope elapsed(DecodePhase::cache_admit);
    if (weights.bytes() > budget_ || entry(key).weights) {
        return;
    }
    if (!resident && !admit_on_first_use_ && key.expert != ExpertKey::shared) {
        constexpr std::size_t large_cache = 3328ull * 1024 * 1024;
        const std::size_t recent_layers = budget_ >= large_cache ? 640 : 320;
        auto & last = entry(key).last_miss;
        const bool fresh = last == 0;
        const auto age = route_epoch_ - last;
        last = route_epoch_;
        // Fill empty slots without forcing a second CPU miss. Once full, require reuse before admission.
        const bool filling = weighted_cache_ && stats_.resident_bytes < budget_ - budget_ / 100;
        // After warm-up, four independent rows generate many one-off misses.
        // Require sustained reuse before displacing an existing expert.
        if (!filling && prefetch_ && prefetch_->warm_four_decode && entry(key).usage.average < 0.10f) return;
        if (!filling && (fresh || age > recent_layers)) {
            return;
        }
    }
    const bool background = !resident && prefetch_ && (prefetch_->current ||
            (!prefetch_->prompt_tokens.empty() && prefetch_->prompt_tokens.size() <= RtxDevice::max_agents));
    if (background && (prefetch_->queued_bytes + weights.bytes() > prefetch_->background_limit() ||
            prefetch_->admissions.size() >= 6 ||
            std::ranges::any_of(prefetch_->admissions, [key](const auto & item) { return item.key == key; }))) {
        return;
    }
    if (!resident && !background && !rtx_.cache_transfer_available()) {
        return;
    }
    if (weighted_cache_ && stats_.resident_bytes > budget_ - weights.bytes()) {
        const auto now = prefetch_ && prefetch_->current ? ExpertPrefetch::Clock::now() :
                ExpertPrefetch::Clock::time_point::max();
        const auto score = [&](ExpertKey expert) {
            const auto & used = entry(expert).usage;
            const auto & decay = cache_decay(route_epoch_ - used.epoch);
            auto probability = 0.85f * used.average * decay.usage + 0.15f * decay.recency;
            if (prefetch_ && expert.layer < ExpertPrefetch::layers && expert.expert < ExpertPrefetch::expert_count &&
                    prefetch_->valid[expert.layer] && now < prefetch_->deadlines[expert.layer]) {
                const auto confidence = prefetch_->hints[expert.layer][expert.expert];
                if (confidence >= prefetch_->threshold) probability = std::max(probability, confidence);
            }
            const auto & slot = entry(expert);
            const auto bytes = slot.bytes ? slot.bytes : weights.bytes();
            const auto mb = float(bytes) / 1e6f;
            const auto saved = slot.avoided_us ? slot.avoided_us : 70.f + 60.f * mb;
            return probability * saved / mb;
        };
        struct Candidate {
            Entry * entry;
            float score;
        };
        std::array<Candidate, 24> candidates;
        std::size_t count = 0;
        auto old = lru_.rbegin();
        for (std::size_t i = 0; i < candidates.size() && old != lru_.rend(); ++i, ++old) {
            if (old->expert != ExpertKey::shared) {
                candidates[count++] = {&entry(*old), score(*old)};
            }
        }
        const auto eligible = std::span(candidates).first(count);
        // Avoid stable_sort's temporary allocation for a 24-entry sample.
        for (std::size_t i = 1; i < eligible.size(); ++i) {
            const auto current = eligible[i];
            auto j = i;
            while (j && current.score < eligible[j - 1].score) {
                eligible[j] = eligible[j - 1];
                --j;
            }
            eligible[j] = current;
        }
        const auto ceiling = key.expert == ExpertKey::shared ? std::numeric_limits<float>::max() : score(key);
        const auto required = stats_.resident_bytes + weights.bytes() - budget_;
        std::size_t room = 0;
        std::size_t victims = 0;
        while (room < required && victims < eligible.size() && eligible[victims].score <= ceiling) {
            room += eligible[victims++].entry->bytes;
        }
        if (room < required) {
            return;
        }
        // A transfer can be rejected, fail, or outlive this budget. Re-evaluate
        // victims when the completed copy is collected before evicting anything.
        if (!background) {
            for (const auto & candidate : eligible.first(victims)) evict(*candidate.entry);
        }
    }
    while (!background && stats_.resident_bytes > budget_ - weights.bytes()) {
        evict(entry(lru_.back()));
    }
    if (background) {
        // A CPU miss has already produced this layer's result. Let the transfer worker stage
        // the resident weights while the main thread submits the following layer.
        ExpertPrefetch::Prediction pending;
        if (prefetch_->schedule(pending, key, descriptor(key), budget_ > decode_budget_ ? staging : 0)) {
            prefetch_->queued_bytes += weights.bytes();
            prefetch_->admissions.push_back(std::move(pending));
            if (active_decode_profile) {
                active_decode_profile->admitted_bytes += weights.bytes();
            }
        }
        return;
    }
    const bool upload = !resident;
    if (upload) {
        resident = rtx_.upload(weights);
    }
    if (!resident) {
        return;
    }
    auto & slot = entry(key);
    slot.recency = lru_.insert(lru_.begin(), key);
    slot.weights = std::move(resident);
    slot.bytes = weights.bytes();
    stats_.resident_bytes += weights.bytes();
    if (active_decode_profile) {
        active_decode_profile->cached_bytes += weights.bytes();
        active_decode_profile->peak_resident = std::max(active_decode_profile->peak_resident, stats_.resident_bytes);
    }
    if (active_decode_profile && upload) {
        active_decode_profile->admitted_bytes += weights.bytes();
    }
}

void ExpertExecutor::Usage::observe(std::size_t current) {
    if (epoch != current) {
        const float update = 1 - cache_decay(40).usage;
        average = update + average * cache_decay(current - epoch).usage;
        epoch = current;
    }
}

void ExpertExecutor::record_use(ExpertKey key) {
    if (weighted_cache_ && key.expert != ExpertKey::shared) {
        entry(key).usage.observe(route_epoch_);
    }
}

std::vector<float> ExpertExecutor::execute(std::span<const ExpertRoute> routes, std::span<const float> input, bool admit) {
    return execute_routes(routes, input, admit, false);
}

std::vector<float> ExpertExecutor::execute_prompt_layer(std::span<const ExpertRoute> routes,
        std::size_t routes_per_token, std::span<const float> inputs, std::size_t width, bool admit) {
    const bool verify = rtx_.has_prompt() && !inputs.empty();
    const auto retained = rtx_.has_prompt() && !verify;
    if (!width || !routes_per_token || retained != inputs.empty() || inputs.size() % width || routes.empty() ||
            routes.size() > 65535 || routes.size() % routes_per_token) {
        throw std::invalid_argument("invalid prompt expert activations");
    }
    const auto tokens = routes.size() / routes_per_token;
    const bool grouped = width == 2048 && grouped_prompt(tokens);
    if (retained ? !grouped : tokens != inputs.size() / width) {
        throw std::invalid_argument("invalid prompt expert input rows");
    }
    const bool learn = prefetch_ && !prefetch_->prompt_tokens.empty();
    if (learn && tokens <= RtxDevice::max_agents) collect_admissions();
    const auto layer = routes.front().key.layer;
    if (learn && (routes_per_token < routed_experts || prefetch_->prompt_tokens.size() != tokens ||
            layer >= ExpertPrefetch::layers)) {
        throw std::invalid_argument("prompt routes do not match the active cache history tile");
    }
    // The set of resident experts stays fixed until all routes in this layer
    // have been recorded. Consecutive slots preserve expert-ID order, with
    // the shared expert last. Ordinary agent batches need no per-route nodes.
    using boost::container::small_vector;
    struct Group {
        small_vector<std::size_t, RtxDevice::max_agents> indices;
        Usage * usage = nullptr;
        Entry * cached = nullptr;
    };
    constexpr auto shared_slot = ExpertPrefetch::expert_count;
    std::array<Group, shared_slot + 1> groups;
    const auto group_for = [&](ExpertKey key) -> Group & {
        return groups[key.expert == ExpertKey::shared ? shared_slot : key.expert];
    };
    const auto group_key = [layer](unsigned id) {
        return ExpertKey{layer, id == shared_slot ? ExpertKey::shared : id};
    };
    unsigned unique = 0;
    for (std::size_t i = 0; i < routes.size(); ++i) {
        const auto key = routes[i].key;
        const bool shared = key.expert == ExpertKey::shared;
        if (!std::isfinite(routes[i].coefficient) || key.layer != layer ||
                (!shared && key.expert >= ExpertPrefetch::expert_count)) {
            throw std::invalid_argument("invalid prompt expert route");
        }
        auto & group = group_for(key);
        if (group.indices.empty()) {
            ++unique;
            auto & slot = entry(key);
            if (weighted_cache_ && !shared) group.usage = &slot.usage;
            if (slot.weights) group.cached = &slot;
        }
        group.indices.push_back(i);
    }
    // The cache working set stays fixed during the layer so transfers can overlap CPU misses.
    for (std::size_t i = 0; i < routes.size(); i += routes_per_token) {
        ++route_epoch_;
        const auto token_routes = routes.subspan(i, routes_per_token);
        for (const auto & route : token_routes) {
            const auto & group = group_for(route.key);
            if (group.usage) {
                group.usage->observe(route_epoch_);
            }
            if (group.cached) {
                lru_.splice(lru_.begin(), lru_, group.cached->recency);
            }
        }
        if (learn) {
            const auto index = i / routes_per_token;
            auto & ids = prefetch_->prompt_routes[index][layer];
            std::ranges::transform(token_routes.first(routed_experts), ids.begin(),
                    [](const ExpertRoute & route) { return route.key.expert; });
        }
    }
    // Group large prompts by expert. A miss then crosses PCIe once for all its tokens.
    if (grouped) {
        std::vector<RtxDevice::PromptGroup> batches;
        std::vector<unsigned> order;
        batches.reserve(unique);
        order.reserve(routes.size());
        for (unsigned id = 0; id < groups.size(); ++id) {
            const auto & group = groups[id];
            if (group.indices.empty()) continue;
            const auto key = group_key(id);
            auto & item = batches.emplace_back(key, descriptor(key),
                    RtxDevice::Resident{}, unsigned(group.indices.size()));
            if (group.cached) {
                item.resident = group.cached->weights;
            } else {
                stats_.streamed_routes += group.indices.size();
                stats_.streamed_bytes += item.mapped.bytes();

            }
        }
        // Only the hottest groups need a persistent allocation. Stream the others
        // through the reusable transfer ring. Preserve each token's reduction order.
        std::ranges::stable_sort(batches, std::greater{}, [](const auto & item) {
            return item.key.expert == ExpertKey::shared ? std::numeric_limits<unsigned>::max() : item.count;
        });
        auto quota = admit ? budget_ / ExpertPrefetch::layers : 0;
        for (auto & item : batches) {
            const auto & group = group_for(item.key).indices;
            order.insert(order.end(), group.begin(), group.end());
            item.keep = item.mapped.bytes() <= quota;
            if (item.keep) {
                quota -= item.mapped.bytes();
            }
        }
        auto result = rtx_.prompt_gemm(batches, order, routes, routes_per_token, inputs);
        stats_.cuda_hits += routes.size();
        for (auto & item : batches) {
            if (item.keep) {
                remember(item.key, item.mapped, std::move(item.resident));
            }
        }
        return result;
    }
    constexpr auto slots = RtxDevice::max_agents * (routed_experts + 1);
    small_vector<RtxDevice::Resident, slots> hits;
    small_vector<const ExpertWeights *, slots> misses;
    small_vector<ExpertKey, slots> missed_keys;
    small_vector<std::uint16_t, slots> hit_inputs, miss_inputs;
    small_vector<std::size_t, slots + 1> miss_offsets;
    miss_offsets.push_back(0);
    small_vector<std::size_t, slots> hit_indices, miss_indices;
    for (unsigned id = 0; id < groups.size(); ++id) {
        const auto & item = groups[id];
        const auto & group = item.indices;
        if (group.empty()) continue;
        const auto key = group_key(id);
        if (item.cached) {
            hits.insert(hits.end(), group.size(), item.cached->weights);
            for (const auto index : group) {
                hit_inputs.push_back(index / routes_per_token);
                hit_indices.push_back(index);
            }
        } else {
            misses.push_back(&descriptor(key));
            missed_keys.push_back(key);
            for (const auto index : group) {
                miss_inputs.push_back(index / routes_per_token);
                miss_indices.push_back(index);
            }
            miss_offsets.push_back(miss_indices.size());
        }
    }
    const auto view = [](const auto & v) { return std::span(v.data(), v.size()); };
    if (!hits.empty()) {
        rtx_.start_experts(view(hits), inputs, false, view(hit_inputs));
    }
    std::vector<float> owned;
    std::span<float> missed_output;
    try {
        if (!misses.empty()) {
            const DecodeScope elapsed(DecodePhase::cpu_miss);
            if (verify) {
                missed_output = rtx_.miss_output(miss_indices.size());
            } else {
                owned.resize(miss_indices.size() * width);
                missed_output = owned;
            }
            cpu_->execute_grouped_into(view(misses), view(miss_offsets), view(miss_inputs), inputs, width, missed_output);
        }
    } catch (...) {
        if (verify) rtx_.cancel_recurrent();
        else if (!hits.empty()) {
            rtx_.finish_experts();
        }
        throw;
    }
    stats_.cuda_hits += hit_indices.size();
    stats_.cpu_misses += miss_indices.size();
    if (auto * profile = active_decode_profile) {
        profile->expert_hits += hit_indices.size();
        profile->expert_misses += miss_indices.size();
        ++profile->verification_layers;
        profile->verification_routes += routes.size();
        profile->unique_experts += unique;
        profile->resident_bytes = stats_.resident_bytes;
        profile->evictions = stats_.evictions;
        if (auto * trace = profile->expert_trace) {
            for (unsigned i = 0; i < tokens; ++i) {
                *trace << layer;
                for (auto route : routes.subspan(i*routes_per_token, routes_per_token)) *trace << ' ' << route.key.expert;
                *trace << '\n';
            }
        }
    }
    std::vector<float> result;
    if (verify) {
        rtx_.merge_verification(routes, view(hit_indices), view(miss_indices), missed_output);
    } else {
        auto hit_output = hits.empty() ? std::vector<float>{} : rtx_.finish_experts();
        std::vector<const float *> ordered(routes.size());
        for (std::size_t i = 0; i < hit_indices.size(); ++i) {
            ordered[hit_indices[i]] = hit_output.data() + i * width;
        }
        for (std::size_t i = 0; i < miss_indices.size(); ++i) {
            ordered[miss_indices[i]] = missed_output.data() + i * width;
        }
        result.resize(inputs.size());
        for (std::size_t i = 0; i < routes.size(); ++i) {
            auto * row = result.data() + i / routes_per_token * width;
            for (std::size_t j = 0; j < width; ++j) {
                row[j] = std::fma(ordered[i][j], routes[i].coefficient, row[j]);
            }
        }
    }
    if (admit && !missed_keys.empty()) {
        small_vector<std::size_t, slots> admission(missed_keys.size());
        std::iota(admission.begin(), admission.end(), 0);
        const auto uses = [&](std::size_t i) { return miss_offsets[i + 1] - miss_offsets[i]; };
        std::sort(admission.begin(), admission.end(), [&](auto a, auto b) {
            return uses(a) != uses(b) ? uses(a) > uses(b) : a < b;
        });
        for (const auto i : admission) {
            remember(missed_keys[i], *misses[i]);
            if (uses(i) > 1 && !entry(missed_keys[i]).weights) {
                remember(missed_keys[i], *misses[i]);
            }
        }
    }
    return result;
}

void ExpertExecutor::execute_recurrent(std::span<const ExpertRoute> routes, std::span<const float> input, bool admit,
        const TensorView * next_projection) {
    try {
        execute_routes(routes, input, admit, true, next_projection);
    } catch (...) {
        rtx_.cancel_recurrent();
        throw;
    }
}

std::vector<float> ExpertExecutor::execute_routes(std::span<const ExpertRoute> routes, std::span<const float> input,
        bool admit, bool keep_residual, const TensorView * next_projection) {
    if (routes.empty() || input.empty()) {
        throw std::invalid_argument("expert routing requires input and at least one route");
    }
    ++route_epoch_;
    const auto source = routes.front().key.layer;
    const bool scalar = admit && budget_ && prefetch_ && prefetch_->current && source < ExpertPrefetch::layers;
    if (scalar) prefetch_->stamp(source);
    const auto width = input.size();
    constexpr auto count = routed_experts + 1;
    if (routes.size() > count) throw std::invalid_argument("too many scalar routes");
    using boost::container::static_vector;
    static_vector<const ExpertWeights *, count> missing_weights;
    static_vector<std::size_t, count> missed_routes, cached_routes, predicted_weights;
    static_vector<RtxDevice::Resident, count> cached_weights;
    static_vector<float, count> coefficients;
    std::vector<float> output(keep_residual ? 0 : routes.size() * width);
    for (std::size_t i = 0; i < routes.size(); ++i) {
        const auto & route = routes[i];
        if (!std::isfinite(route.coefficient)) {
            throw std::invalid_argument("expert route has a non-finite coefficient");
        }
        auto & present = entry(route.key);
        if (present.weights) {
            lru_.splice(lru_.begin(), lru_, present.recency);
            cached_weights.push_back(present.weights);
            cached_routes.push_back(i);
        } else if (auto predicted = prefetch_ ? prefetch_->take(route.key, admit) : RtxDevice::Resident{}) {
            predicted_weights.push_back(cached_weights.size());
            cached_weights.push_back(std::move(predicted));
            cached_routes.push_back(i);
        } else {
            missed_routes.push_back(i);
        }
        coefficients.push_back(route.coefficient);
    }
    if (!cached_weights.empty()) {
        const DecodeScope elapsed(DecodePhase::cuda_hit);
        rtx_.start_experts(cached_weights, input, keep_residual);
    }
    std::vector<float> owned;
    std::span<float> missed_output;
    try {
        // Submit hits first so usage tracking and descriptor lookups overlap the GPU.
        for (const auto & route : routes) record_use(route.key);
        if (prefetch_) prefetch_->observe(routes);
        using P = ExpertPrefetch;
        std::size_t cpu_bytes = 0, hit_bytes = 0;
        for (const auto i : cached_routes) {
            const auto key = routes[i].key;
            const auto bytes = entry(key).bytes;
            hit_bytes += bytes ? bytes : descriptor(key).bytes();
        }
        if (active_decode_profile) active_decode_profile->hit_bytes += hit_bytes;
        for (const auto i : missed_routes) {
            const auto key = routes[i].key;
            missing_weights.push_back(&descriptor(key));
            cpu_bytes += missing_weights.back()->bytes();
        }
        const bool adaptive = keep_residual && admit && prefetch_ && prefetch_->current && !missed_routes.empty();
        P::Prediction demand{};
        P::Clock::time_point requested{}, deadline{};
        std::size_t selected = count, route_index = 0;
        const ExpertWeights * selected_weights = nullptr;
        double saving = 0;
        const double hits_us = hit_bytes ? P::issue + hit_bytes / P::gpu : 0;
        if (adaptive) {
            auto & planner = *prefetch_;
            const auto n = missed_routes.size();
            const auto ahead = planner.active_bytes.load(std::memory_order_relaxed);
            const auto cpu = planner.cpu_time(n, cpu_bytes);
            const auto base = P::join(hits_us, cpu, n, width);
            // Splitting every group would train only the smaller group.
            // Observe an intact team launch first and after 31 consecutive
            // splits of this size. Ordinary unsplit calls also refresh it.
            const bool sample_team = !planner.cpu_us_per_mb[n] || planner.splits_since_sample[n] >= 31;
            double submit_us = 0;
            for (std::size_t j = 0; j < n; ++j) {
                const auto key = routes[missed_routes[j]].key;
                const auto bytes = missing_weights[j]->bytes();
                const auto other = planner.cpu_time(n - 1, cpu_bytes - bytes);
                const auto hit_join = P::join(P::issue + (hit_bytes + bytes) / P::gpu, other, n - 1, width);
                // A resident row saves only exposed work, including the last
                // CPU dispatch and activation return when it removes a group.
                auto & benefit = entry(key).avoided_us;
                const float sample = std::max(1., base - hit_join);
                benefit = benefit ? 0.75f * benefit + 0.25f * sample : sample;
                if (sample_team || bytes > budget_ || planner.queued_bytes + bytes > P::transfer_limit ||
                        std::ranges::any_of(planner.admissions, [key](const auto & a) { return a.key == key; }))
                    continue;
                // At most one new DMA. Jobs still queued are bypassed, but
                // staging and copies already owned by the worker have priority.
                const auto stage = 10. + bytes * planner.staging_us_per_mb / 1e6;
                const auto submit = stage + ahead / P::wire;
                const auto ready = submit + bytes / P::wire;
                // We can enqueue the second wave only after the CPU team
                // returns. The copy and ready GPU rows overlap that team.
                const auto finish = std::max({hits_us, other, ready}) + P::issue + bytes / P::gpu;
                const auto alternative = P::join(finish, other, n - 1, width);
                if (base - alternative > std::max(12., saving)) {
                    selected = j;
                    saving = base - alternative;
                    submit_us = submit;
                }
            }
            if (selected != count) {
                route_index = missed_routes[selected];
                selected_weights = missing_weights[selected];
                requested = P::Clock::now();
                deadline = requested + std::chrono::microseconds(static_cast<long long>(submit_us + 35));
                if (planner.schedule(demand, routes[route_index].key, *selected_weights,
                        budget_ > decode_budget_ ? staging : 0, true, ahead)) {
                    const auto bytes = selected_weights->bytes();
                    ++planner.splits_since_sample[n];
                    planner.queued_bytes += bytes;
                    cpu_bytes -= bytes;
                    missing_weights.erase(missing_weights.begin() + selected);
                    missed_routes.erase(missed_routes.begin() + selected);
                    if (active_decode_profile) {
                        ++active_decode_profile->demand_submitted;
                        active_decode_profile->demand_bytes += bytes;
                    }
                }
            }
        }
        if (scalar && routes.size() >= routed_experts) {
            auto & expired = prefetch_->pending[source].front();
            if (expired.transfer && active_decode_profile) ++active_decode_profile->prefetch_expired;
            expired = {};
            const auto overlap = std::max(hits_us, prefetch_->cpu_time(missed_routes.size(), cpu_bytes));
            prefetch_->submit(source, input, overlap, bool(demand.transfer));
        }
        const auto run_cpu = [&](auto weights, std::span<float> destination, std::size_t bytes) {
            const DecodeScope elapsed(DecodePhase::cpu_miss);
            const auto start = P::Clock::now();
            cpu_->execute_into(weights, input, destination);
            if (adaptive) prefetch_->train_cpu(weights.size(), bytes, P::micros(P::Clock::now() - start));
            stats_.cpu_misses += weights.size();
            if (active_decode_profile) {
                active_decode_profile->cpu_weight_bytes += bytes;
                if (keep_residual) active_decode_profile->activation_bytes += destination.size_bytes();
            }
        };
        // Reserve the fallback row before writing any outputs. Growing the
        // pinned staging area later would discard completed CPU rows.
        const auto capacity = missed_routes.size() + bool(demand.transfer);
        if (capacity) {
            if (keep_residual) missed_output = rtx_.miss_output(capacity);
            else {
                owned.resize(capacity * width);
                missed_output = owned;
            }
        }
        if (!missing_weights.empty()) {
            if (next_projection && !demand.transfer &&
                    (adaptive ? prefetch_->cpu_time(missed_routes.size(), cpu_bytes) >
                        hits_us + 20 + next_projection->bytes.size() / 250000. : missed_routes.size() >= 2))
                rtx_.warm_recurrent_projection(*next_projection);
            run_cpu(std::span(missing_weights), missed_output.first(missed_routes.size() * width), cpu_bytes);
        }
        if (demand.transfer) {
            const auto join = P::Clock::now();
            auto resident = prefetch_->claim(*demand.transfer, deadline);
            const auto bytes = selected_weights->bytes();
            if (active_decode_profile)
                active_decode_profile->demand_wait_us += P::micros(P::Clock::now() - join);
            if (resident) {
                const auto latency = P::micros(demand.transfer->submitted - requested);
                auto & rate = prefetch_->staging_us_per_mb;
                rate = 0.875 * rate + 0.125 * std::clamp((latency - 10.) * 1e6 / bytes, 10., 300.);
                rtx_.start_experts(std::span(&resident, 1), input, true, {}, !cached_weights.empty());
                predicted_weights.push_back(cached_weights.size());
                cached_weights.push_back(std::move(resident));
                cached_routes.push_back(route_index);
                missed_output = missed_output.first(missed_routes.size() * width);
                if (active_decode_profile) {
                    ++active_decode_profile->demand_used;
                    active_decode_profile->demand_ready_us += latency;
                    active_decode_profile->estimated_saved_us += saving;
                }
            } else {
                if (!demand.transfer->ready.load(std::memory_order_acquire)) {
                    prefetch_->staging_us_per_mb = std::min(300., 1.25 * prefetch_->staging_us_per_mb);
                    if (active_decode_profile) ++active_decode_profile->demand_late;
                    if (prefetch_->admissions.size() < 6) prefetch_->admissions.push_back(std::move(demand));
                }
                missed_routes.push_back(route_index);
                missing_weights.push_back(selected_weights);
                run_cpu(std::span(missing_weights).last(1), missed_output.last(width), bytes);
            }
        }
    } catch (...) {
        if (!keep_residual && !cached_weights.empty()) {
            rtx_.finish_experts();
        }
        throw;
    }
    if (!keep_residual && !cached_weights.empty()) {
        const DecodeScope elapsed(DecodePhase::cuda_hit);
        const auto cached_output = rtx_.finish_experts();
        for (std::size_t i = 0; i < cached_routes.size(); ++i) {
            std::ranges::copy(std::span(cached_output).subspan(i * width, width),
                    output.begin() + cached_routes[i] * width);
        }
    }
    stats_.cuda_hits += cached_routes.size();
    if (active_decode_profile) {
        active_decode_profile->expert_hits += cached_routes.size();
        active_decode_profile->expert_misses += missed_routes.size();
        if (auto * trace = active_decode_profile->expert_trace) {
            *trace << routes.front().key.layer;
            for (const auto & route : routes) {
                *trace << ' ' << route.key.expert;
            }
            *trace << '\n';
        }
    }
    auto merged = [&] {
        const DecodeScope elapsed(DecodePhase::route_merge);
        if (keep_residual) {
            rtx_.apply_recurrent_experts(coefficients, cached_routes, missed_routes, missed_output);
            return std::vector<float>{};
        }
        for (std::size_t i = 0; i < missed_routes.size(); ++i) {
            std::ranges::copy(std::span(missed_output).subspan(i * width, width),
                    output.begin() + missed_routes[i] * width);
        }
        std::vector<float> result(width);
        for (std::size_t route = 0; route < coefficients.size(); ++route) {
            const auto * values = output.data() + route * width;
            for (std::size_t i = 0; i < width; ++i) {
                result[i] = std::fma(values[i], coefficients[route], result[i]);
            }
        }
        return result;
    }();
    if (admit) {
        for (std::size_t i = 0; i < missed_routes.size(); ++i) {
            remember(routes[missed_routes[i]].key, *missing_weights[i]);
        }
        for (const auto index : predicted_weights) {
            const auto key = routes[cached_routes[index]].key;
            remember(key, descriptor(key), std::move(cached_weights[index]));
        }
    }
    if (active_decode_profile) {
        active_decode_profile->resident_bytes = stats_.resident_bytes;
        active_decode_profile->evictions = stats_.evictions;
    }
    return merged;
}

}
