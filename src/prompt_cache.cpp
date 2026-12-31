#include "text_model_state.hpp"
#include "host_budget.hpp"

#include <algorithm>
#include <tuple>
#include <utility>

namespace qwen35b {
namespace {
constexpr std::size_t page = HistoryPage::tokens;
constexpr std::size_t host_pages_limit = 896;
constexpr std::size_t work_floor = 768ull << 20;
constexpr auto pages_for(std::size_t n) { return (n + page - 1) / page; }
}

std::size_t TextInference::expert_bytes() const { return state_->archive.expert_bytes(); }

std::size_t TextInference::context_per_agent() const {
    std::lock_guard lock(state_->cache_mutex);
    unsigned count = 0;
    for (auto & seq : state_->sequences) count += !seq.reservation.expired();
    return std::min(state_->context, share(count));
}

// Reserve prompt + every possible generated token before committing HTTP
// headers. The weak entry expires on all exits, including disconnects.
std::shared_ptr<const ContextReservation> TextInference::reserve(unsigned agent, std::size_t tokens) {
    std::lock_guard lock(state_->cache_mutex);
    auto & target = state_->sequences.at(agent);
    if (!target.reservation.expired()) return {};
    unsigned count = 1;
    auto longest = tokens;
    for (auto & seq : state_->sequences) {
        if (auto active = seq.reservation.lock()) {
            ++count;
            longest = std::max(longest, active->tokens);
        }
    }
    if (longest > std::min(state_->context, share(count))) return {};
    auto result = std::make_shared<ContextReservation>(agent, tokens);
    // Bound retained ancestors on a long sequence of appends. Only the
    // idle owner is eligible here. Keep its newest endpoints intact.
    while (!target.running && target.checkpoints.size() > 4) {
        auto oldest = target.checkpoints.end();
        for (auto it = target.checkpoints.begin(); it != target.checkpoints.end(); ++it) {
            if (target.resident == it->first) continue;
            if (oldest == target.checkpoints.end() || it->second.length < oldest->second.length) oldest = it;
        }
        if (oldest == target.checkpoints.end()) break;
        state_->discard(target, oldest->first);
    }
    target.reservation = result;
    return result;
}

TextInference::State::Entry * TextInference::State::match(Sequence & seq, std::span<const PromptItem> prompt,
        std::size_t * matching, CacheCandidate * candidate) {
    const auto common = std::ranges::mismatch(prompt, seq.ids, {}, &PromptItem::token);
    const auto length = std::size_t(common.in2 - seq.ids.begin());
    if (matching) *matching = length;
    Entry * best = nullptr;
    for (auto & entry : seq.checkpoints) {
        const auto & cp = entry.second;
        if (candidate && cp.length > candidate->prior_length) {
            candidate->prior_length = cp.length;
            candidate->prior_effort = cp.effort;
        }
        if (cp.length <= length && (!best || cp.length > best->second.length)) best = &entry;
    }
    return best;
}

TextInference::CacheCandidate TextInference::cache_candidate(unsigned agent, std::span<const PromptItem> prompt) {
    std::lock_guard lock(state_->cache_mutex);
    auto & seq = state_->sequences.at(agent);
    CacheCandidate candidate;
    if (!prompt.empty()) {
        if (auto * hit = state_->match(seq, prompt, &candidate.matching, &candidate))
            candidate.tokens = hit->second.length;
    }
    for (auto & entry : seq.checkpoints) candidate.last_use = std::max(candidate.last_use, entry.second.touched);
    return candidate;
}

void TextInference::State::discard(Sequence & seq, unsigned slot) {
    if (seq.resident == slot) seq.resident.reset();
    for (auto & layer : seq.history) {
        if (layer.attention) layer.attention->drop_text(slot);
        else RtxDevice::drop_recurrence(layer.recurrence, slot);
    }
    seq.checkpoints.erase(slot);
    if (seq.checkpoints.empty()) std::vector<std::uint32_t>().swap(seq.ids);
}

void TextInference::State::mark_resident(Sequence & seq, std::size_t length) {
    std::lock_guard lock(cache_mutex);
    for (auto & [slot, cp] : seq.checkpoints)
        if (cp.length == length) seq.resident = slot;
}

std::size_t TextInference::State::cache_bytes() const {
    std::size_t bytes = 0;
    for (const auto & seq : sequences) {
        bytes += seq.ids.capacity() * sizeof(std::uint32_t);
        for (const auto & entry : seq.checkpoints) bytes += entry.second.bytes;
    }
    return bytes;
}

// Only inactive endpoints are eviction candidates. KV and index pages
// belong to a single path, independent of how many snapshots refer to it.
bool TextInference::State::reserve_cache(std::size_t bytes, std::size_t work, const Sequence * protect) {
    const auto limit = checkpoint_plan.budget;
    // An impossible request must not flush unrelated idle prefixes.
    if (bytes > limit || bytes > host::capacity || work > host::capacity - bytes) return false;
    while (cache_bytes() > limit - bytes || host::available() < bytes + work) {
        Sequence * owner = nullptr;
        Entry * victim = nullptr;
        auto rank = [](const PromptCache & cp) {
            return std::tuple{cp.kind == PromptCache::full || cp.live_only, cp.touched + std::min(cp.hits, 8u)};
        };
        for (auto & seq : sequences) {
            if (&seq == protect || seq.running || !seq.reservation.expired()) continue;
            for (auto & e : seq.checkpoints)
                if (!victim || rank(e.second) < rank(victim->second)) {
                    owner = &seq;
                    victim = &e;
                }
        }
        if (!victim) return false;
        discard(*owner, victim->first);
    }
    return true;
}

void TextInference::State::resize_history(Sequence & seq, std::size_t count, std::size_t host_target) {
    // compute + cache locks exclude submissions. A shrinking table is
    // fenced by the backend before its last owning reference is dropped.
    auto bind = [&] {
        unsigned i = 0;
        for (auto & layer : seq.history)
            if (layer.attention) layer.attention->bind_history(seq.pages, i++);
        if (draft_history) draft_history->attention->bind_history(seq.pages, i);
    };
    if (count < seq.pages.size()) {
        for (auto & layer : seq.history)
            if (layer.attention) layer.attention->bind_history({}, 0);
        if (draft_history) draft_history->attention->bind_history({}, 0);
        while (seq.pages.size() > count) {
            if (!seq.pages.back()->device) {
                --host_count;
                --seq.host_pages;
            }
            seq.pages.pop_back();
            --page_count;
        }
    }
    const auto layers = sparse_layers + unsigned(mtp);
    const auto added = count - seq.pages.size();
    const auto cpu = std::min(added, host_target);
    const auto gpu_pages = page_count - host_count + added - cpu;
    device.history_budget((gpu_pages * 592 + count * 32 + (page_count - seq.pages.size()) * 32) * page * layers);
    seq.pages.reserve(count);
    while (seq.pages.size() < count) {
        const bool gpu = count - seq.pages.size() <= added - cpu;
        seq.pages.push_back(allocate_history_page(layers, gpu));
        ++page_count;
        if (!gpu) {
            ++host_count;
            ++seq.host_pages;
        }
    }
    bind();
}

void TextInference::State::ensure_history(Sequence & seq, std::size_t tokens) {
    std::lock_guard lock(cache_mutex);
    const auto count = pages_for(tokens);
    const auto total = pages_for(context);
    if (count > total) throw std::invalid_argument("context capacity exceeded");
    const auto layers = sparse_layers + unsigned(mtp);
    for (;;) {
        const auto growth = count > seq.pages.size() ? count - seq.pages.size() : 0;
        const auto cpu = std::min(growth, host_pages_limit - host_count);
        const auto work = work_floor + cpu * page * layers * 592;
        if (page_count + growth <= total && reserve_cache(0, work, &seq)) {
            resize_history(seq, count, cpu);
            return;
        }
        Sequence * cold = nullptr;
        std::uint64_t oldest = ~std::uint64_t{};
        for (auto & other : sequences) {
            if (&seq == &other || other.running || !other.reservation.expired() || other.pages.empty()) continue;
            std::uint64_t touched = 0;
            for (auto & e : other.checkpoints) touched = std::max(touched, e.second.touched);
            if (touched < oldest) { cold = &other; oldest = touched; }
        }
        if (!cold) throw std::bad_alloc();
        while (!cold->checkpoints.empty()) discard(*cold, cold->checkpoints.begin()->first);
        resize_history(*cold, 0, 0);
    }
}

std::size_t TextInference::State::restore_cache(Sequence & seq, std::span<const PromptItem> prompt,
        EngramFilter & filter, Vector & residual, CompletionTiming * timing) {
    std::lock_guard lock(cache_mutex);
    if (timing) {
        timing->cache_entries = seq.checkpoints.size();
        timing->cache_eligible = !prompt.empty();
        timing->matching_tokens = 0;
        timing->live_cache_hit = false;
        timing->cache_bytes_before = cache_bytes();
    }
    auto * hit = prompt.empty() ? nullptr : match(seq, prompt, timing ? &timing->matching_tokens : nullptr);
    const auto resident = seq.resident;
    const auto length = hit ? hit->second.length : 0;
    // Invalidate descendants before the first overwrite. No branch archive,
    // exchange scratch, or second copy of the packed prefix is needed.
    for (auto it = seq.checkpoints.begin(); it != seq.checkpoints.end();) {
        auto & e = *it++;
        if (e.second.length > length) discard(seq, e.first);
    }
    seq.ids.resize(length);
    if (!hit) return 0;
    auto & cp = hit->second;
    const bool direct = resident == hit->first;
    if (!direct) {
        if (cp.live_only) throw std::logic_error("expired live checkpoint");
        for (auto & layer : seq.history) {
            if (layer.attention) layer.attention->restore_text(length, hit->first, length);
            else RtxDevice::restore_recurrence(layer.recurrence, hit->first);
        }
    }
    filter = cp.filter;
    residual = cp.residual;
    seq.resident.reset();
    cp.touched = ++cache_clock;
    ++cp.hits;
    if (timing) timing->live_cache_hit = direct;
    if (cp.live_only) discard(seq, hit->first);
    return length;
}

void TextInference::State::save_cache(Sequence & seq, std::span<const std::uint32_t> tokens,
        const EngramFilter & filter, const Vector & residual, PromptCache::Kind kind, const std::string & effort) {
    std::lock_guard lock(cache_mutex);
    if (tokens.empty() || residual.size() != Profile::wide || tokens.size() < seq.ids.size())
        throw std::logic_error("invalid prompt checkpoint");
    const bool live = kind == PromptCache::generated;
    // Bound opportunistic snapshots per path. Keep room for subsequent
    // page growth even when the caller has reserved a long continuation.
    const auto optional = !live && kind != PromptCache::full;
    if (optional && seq.checkpoints.size() >= 4) return;
    const auto growth = tokens.size() > seq.ids.capacity() ? tokens.size_bytes() : 0;
    const auto estimate = growth + (live ? 0 : checkpoint_plan.charge) + (1u << 20) + effort.size();
    const auto future = (std::min(host_pages_limit, pages_for(context)) - host_count) *
            page * (sparse_layers + unsigned(mtp)) * 592;
    // Optional snapshots must not evict peers when this protected path alone
    // already leaves too little room under the cache cap.
    auto held = seq.ids.capacity() * sizeof(std::uint32_t);
    for (const auto & entry : seq.checkpoints) held += entry.second.bytes;
    if (held > checkpoint_plan.budget || estimate > checkpoint_plan.budget - held) return;
    if (!reserve_cache(estimate, work_floor + future, &seq)) return;
    unsigned slot = 0;
    while (seq.checkpoints.contains(slot)) ++slot;
    try {
        auto & cp = seq.checkpoints[slot];
        cp.length = tokens.size();
        cp.effort = effort;
        cp.kind = kind;
        cp.touched = ++cache_clock;
        cp.filter = filter;
        cp.residual = residual;
        cp.live_only = live;
        cp.bytes = sizeof(Entry) + 128 + cp.effort.capacity() + cp.filter.chains.capacity() * sizeof(CausalFilter) +
                cp.residual.capacity() * sizeof(float);
        for (auto & chain : cp.filter.chains) cp.bytes += chain.storage_bytes();
        if (!live) for (auto & layer : seq.history) {
            if (layer.attention) {
                layer.attention->save_text(slot);
                cp.bytes += layer.attention->text_bytes(slot) + 128;
            } else {
                RtxDevice::save_recurrence(layer.recurrence, slot);
                cp.bytes += RtxDevice::recurrence_bytes() + 128;
            }
        }
        seq.ids.reserve(tokens.size());
        if (cache_bytes() > checkpoint_plan.budget) {
            discard(seq, slot);
            return;
        }
        seq.ids.insert(seq.ids.end(), tokens.begin() + seq.ids.size(), tokens.end());
        if (live) seq.resident = slot;
    } catch (const std::bad_alloc &) {
        discard(seq, slot);
    } catch (...) {
        discard(seq, slot);
        throw;
    }
}
} // namespace qwen35b
