#include "qwen35b/weight_codec.hpp"
#include "qwen35b/attention_history.hpp"
#include "qwen35b/recurrent_state.hpp"
#include "qwen35b/text_inference.hpp"
#include "../src/cpu_workers.hpp"
#include "../src/arena_ranges.hpp"
#include "../src/prompt_checkpoints.hpp"
#include "../src/prefill_schedule.hpp"
#include "../src/prompt_encoding.hpp"
#include "../src/prompt_tokens.hpp"
#include "../src/speculative_sampling.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace {
using namespace qwen35b;

void check_rendering() {
    struct Bytes {
        std::vector<std::uint32_t> encode(std::string_view s) const { return {s.begin(), s.end()}; }
    } tokenizer;
    PromptEncodingCache cache(430); // Two 40-byte strings plus their byte IDs.
    const std::string a(40, 'a'), b(40, 'b'), c = a.substr(0, 39) + '\0';
    auto check = [&](std::string_view s, bool expect_hit) {
        bool consumed = false;
        cache.encode(tokenizer, s, [&](const auto & ids, bool hit) {
            if (ids != tokenizer.encode(s) || hit != expect_hit || consumed)
                throw std::runtime_error("incorrect tokenizer reuse");
            consumed = true;
        });
        if (!consumed) throw std::runtime_error("lost tokens");
    };
    check(a, false);
    check(b, false);
    check(a, true);
    check(c, false);
    check(a, true);
    check(b, false);
    check("short", false);
    check("short", false);
    check(std::string(512, 'x'), false);
    check(a, true);
    {
        std::vector<std::jthread> peers;
        for (unsigned i = 0; i < 4; ++i) peers.emplace_back([&] {
            for (unsigned n = 0; n < 256; ++n)
                for (auto s : {&a, &b, &c}) cache.encode(tokenizer, *s, [&](const auto & ids, bool) {
                    if (ids != tokenizer.encode(*s)) throw std::runtime_error("concurrent tokenizer mismatch");
                });
        });
    }

    const auto build = [&](bool count) {
        PromptTokens tokens(count);
        tokens.append(tokenizer.encode("AB"));
        tokens.image(777, {96, 64, {}});
        tokens.token(88);
        tokens.image(888, {32, 64, {}});
        tokens.token(89);
        return tokens;
    };
    auto prompt = build(false);
    auto count = build(true);
    if (count.has_images() || count.size() != 12 || count.size() != prompt.size())
        throw std::runtime_error("incorrect image count");
    auto rows = prompt.expand([](const ImagePixels & p) {
        return ImageFeatures{p.width / 32, p.height / 32, std::vector<std::vector<float>>(p.tokens(), {1.0f})};
    });
    if (rows.size() != 12 || rows[1].token != 'B' || rows[1].position != RotaryPosition{1,1,1} ||
            rows[7].token != 777 || rows[7].position != RotaryPosition{2,3,4} || rows[7].embedding[0] != 1 ||
            rows[8].position != RotaryPosition{5,5,5} || !rows[8].embedding.empty() ||
            rows[10].token != 888 || rows[10].position != RotaryPosition{6,7,6} ||
            rows[11].position != RotaryPosition{8,8,8})
        throw std::runtime_error("image and text positions");
    PromptTokens oversized;
    oversized.append(std::vector<std::uint32_t>(TextInference::max_context + 1));
    oversized.token(9);
    if (oversized.size() != TextInference::max_context + 2) throw std::runtime_error("oversized prompt count");
}
}

int main() try {
    using namespace qwen35b;
    check_rendering();
    if (join_target(true, 1, 1, 4) != 1 || join_target(true, 1, 2, 4) != 2 ||
            join_target(true, 3, 1, 4) != 3 || join_target(true, 1, 8, 4) != 4 ||
            join_target(false, 1, 3, 4) != 1 || join_target(false, 4, 0, 4) != 4)
        throw std::runtime_error("prefill join target");
    {
        for (std::size_t limit : {512, 1024, 2048, 4096}) {
            for (std::size_t left = 32; left <= 131072; ++left) {
                const auto cap = prefill_capacity(limit, left, true);
                if (cap > limit || cap < 192 || cap % 32 || (limit == 512 && cap != limit) ||
                        (limit > 512 && left > cap && left - cap < 192) ||
                        prefill_capacity(limit, left, false) != limit)
                    throw std::runtime_error("mixed prefill capacity");
            }
        }
    }
    {
        auto plan = PromptCheckpoints::plan(4096, 16384);
        plan.charge = 70 * plan.mib;
        if (plan.budget != 4096 * plan.mib || plan.next(0, 131008) != 16384 ||
                plan.next(98304, 131008) != 106496 || plan.next(114688, 131008) != 118784 ||
                plan.next(122880, 131008) != 124928 || plan.next(129024, 131008) != 131008)
            throw std::runtime_error("adaptive checkpoint positions");
        if (plan.next(107632, 108656, true) != 108656 || plan.next(120768, 121792, true) != 121792 ||
                plan.next(114600, 115000, true) != 114688 || plan.next(107632, 108656) != 108544)
            throw std::runtime_error("live append checkpoint positions");
        auto limited = PromptCheckpoints::plan(192, 64);
        limited.charge = plan.charge;
        auto anchors = plan.anchors(69871);
        for (auto length : {65879, 55253, 49661, 48984, 31535, 63964, 57447, 69871, 45181})
            anchors.consider(length);
        if (!anchors.contains(55253) || !anchors.contains(48984) || !anchors.contains(63964) ||
                anchors.contains(57447) || anchors.contains(69871) || anchors.contains(31535))
            throw std::runtime_error("fallback prefix retention");
        auto aligned = plan.anchors(32769);
        aligned.consider(32768);
        aligned.consider(32767);
        if (!aligned.contains(32768) || aligned.contains(32767) || plan.decode_spacing() != 2048 ||
                limited.decode_spacing() || PromptCheckpoints::plan(4096, 0).decode_spacing())
            throw std::runtime_error("generated checkpoint spacing");
        if (PromptCheckpoints::plan(4096, 0).next(0, 131008) != 131008 ||
                limited.next(0, 256) != 256 ||
                PromptCheckpoints::plan(1536, 64).next(64, 256) != 128)
            throw std::runtime_error("prompt cache limits");
    }
    {
        using namespace speculative;
        Completion stats{};
        if (adaptive_depth(stats) != 2) throw std::runtime_error("initial depth");
        stats.first_trials = 12;
        stats.first_hits = stats.second_trials = 10;
        stats.second_hits = 9;
        if (adaptive_depth(stats) != 2 || adaptive_depth(stats, .1) != 1)
            throw std::runtime_error("adaptive draft confidence");
        stats.second_hits = 2;
        if (adaptive_depth(stats) != 1) throw std::runtime_error("unprofitable second draft");
        stats.first_hits = stats.second_trials = 6;
        if (adaptive_depth(stats) != 0) throw std::runtime_error("unprofitable first draft");
        struct Ranked { unsigned id; float score; };
        std::vector<Ranked> ranked{{1, 0}, {3, -std::log(2.f)}, {2, -20}};
        const auto p = normalize(std::span(ranked), Sampling{1, 2, .95f});
        if (p.size()!=2 || std::abs(p.front().mass-2./3) > 1e-6 ||
                normalize(std::span(ranked), Sampling{.5f, 3, .75f}).size()!=1 ||
                normalize(std::span(ranked), Sampling{0, 3, 1}).front().id!=1)
            throw std::runtime_error("speculative top-k/top-p or temperature");
        for (const Distribution & q : {p, Distribution{{2,1}}, Distribution{{3,.8},{2,.2}},
                Distribution{{3,.5},{1,.5}}}) {
            std::mt19937_64 rng(42), replay(42);
            unsigned hits = 0;
            for (int i=0; i<50000; ++i) {
                const auto a = verify(p, q, draw(q, rng), rng);
                const auto b = verify(p, q, draw(q, replay), replay);
                if (a.id != b.id || a.accepted != b.accepted || (a.id != 1 && a.id != 3))
                    throw std::runtime_error("speculative support or reproducibility");
                hits += a.id == 1;
            }
            if (std::abs(hits/50000. - 2./3) > .01) throw std::runtime_error("biased speculative sampling");
        }
    }
    {
        ArenaRanges guarded(4096);
        const auto top = guarded.take(512, true, 3072);
        if (top != 3584 || guarded.take(512, true, 3072) != 3072 ||
                guarded.take(1, true, 3072) != ArenaRanges::none || guarded.largest() != 3072)
            throw std::runtime_error("expert admission consumed reserved workspace");
        guarded.give(top, 512);
        if (guarded.take(1, true, 3072) != 3840 || guarded.take(513, true, 3072) != ArenaRanges::none ||
                guarded.take(3072, false) != 0)
            throw std::runtime_error("fragmented expert arena broke contiguous workspace");
        ArenaRanges arena(4096);
        const auto fixed = arena.take(1, false);
        const auto scratch = arena.take(1536, false);
        const auto expert = arena.take(768, true);
        const auto neighbor = arena.take(1024, true);
        if (fixed != 0 || scratch != 256 || expert != 3328 || neighbor != 2304 ||
                arena.take(513, false) != ArenaRanges::none) {
            throw std::runtime_error("arena ends overlap or alignment failed");
        }
        arena.give(scratch, 1536);
        const auto grown = arena.take(2048, true);
        if (grown != 256 || arena.available() || arena.take(1, true) != ArenaRanges::none) {
            throw std::runtime_error("expert arena did not expand into released workspace");
        }
        arena.give(grown, 2048);
        arena.give(expert, 768);
        arena.give(neighbor, 1024);
        arena.give(fixed, 1);
        if (arena.available() != 4096 || arena.largest() != 4096) {
            throw std::runtime_error("arena did not coalesce adjacent ranges");
        }
    }
    // Reuse the same slice counts with changing bounds. Slow workers can
    // miss whole passes, but every index must be visited exactly once.
    for (unsigned threads : {1u, 6u}) {
        CpuWorkers pool(threads);
        std::array<std::atomic<unsigned>, 131> seen{};
        for (unsigned pass = 0; pass < 2000; ++pass) {
            const auto n = (pass * 37) % (seen.size() + 1);
            pool.run(n, 1 + pass % 19, [&](auto first, auto last) {
                for (auto i = first; i < last; ++i) seen[i].fetch_add(1, std::memory_order_relaxed);
            });
            for (unsigned i = 0; i < seen.size(); ++i) {
                if (seen[i].exchange(0) != unsigned(i < n)) {
                    throw std::runtime_error("CPU worker missed or repeated a slice");
                }
            }
        }
    }
    std::array<float, 64> values{};
    for (unsigned i = 0; i < values.size(); ++i) {
        values[i] = (int(i % 16) - 8) * (i < 32 ? 0.25f : 1.0f);
    }
    std::array<std::uint8_t, 36> encoded{};
    std::array<float, 64> decoded{};
    encode_q4_0(values, encoded);
    decode_row(Encoding::q4_0, encoded, decoded);
    if (decoded != values) {
        throw std::runtime_error("Q4_0 encoding and decoding failed for exact inputs");
    }
    // E2M1 magnitudes and signs, with an independent E4M3 scale per block.
    constexpr float levels[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (unsigned i = 0; i < values.size(); ++i) {
        values[i] = levels[i % 8] * (i % 16 < 8 ? 1 : -1) * (1u << (i / 16));
    }
    PackedRows cache(64, 2);
    cache.append(values);
    cache.append(values);
    cache.read(1, decoded);
    cache.truncate(1);
    if (cache.rows() != 1 || cache.bytes() != 40 || cache.packed()[7] != 0x7e || cache.packed()[9] != 0x32 || decoded != values) {
        throw std::runtime_error("NVFP4 history failed its round trip and rollback");
    }

    SparseAttention attention(8, 32, 1, 32, 2, 4);
    std::array<float, 32> zeros{};
    std::array<float, 32> ones{};
    ones.fill(1.0f);
    const auto first = attention.attend(zeros, zeros, ones, zeros, zeros, {}, 0, 10000, 1.0e-6f);
    const auto second = attention.attend(zeros, zeros, zeros, zeros, zeros, {}, 0, 10000, 1.0e-6f);
    attention.truncate(1);
    const auto replay = attention.attend(zeros, zeros, zeros, zeros, zeros, {}, 0, 10000, 1.0e-6f);
    if (first[0] != 1.0f || second[0] != 0.5f || second != replay) {
        throw std::runtime_error("sparse attention failed online softmax or pool rollback");
    }

    // Equal index scores retain the earliest full pools and every token in the incomplete pool.
    // Keep this host fixture at 128K and check the serving policy separately.
    static_assert(TextInference::share(1) == 1048576 && TextInference::share(2) == 524288 &&
                  TextInference::share(3) == 349184 && TextInference::share(4) == 262144);
    constexpr std::size_t context = 131072;
    SparseAttention long_attention(context, 256, 2, 128, 4, 2048);
    std::array<float, 512> cache_key{}, positive{}, negative{};
    std::array<float, 128> index_key{};
    std::array<float, 4096> full_query{};
    std::array<float, 512> index_query{};
    positive.fill(1.0f);
    negative.fill(-1.0f);
    for (std::size_t token = 0; token < context - 2; ++token) {
        long_attention.append(cache_key, token < 2048 ? positive : negative, index_key, {}, 0, 10000, 1.0e-6f);
    }
    const auto tail = long_attention.attend(full_query, cache_key, negative, index_query, index_key, {}, 0, 10000, 1.0e-6f);
    const auto full = long_attention.attend(full_query, cache_key, negative, index_query, index_key, {}, 0, 10000, 1.0e-6f);
    if (long_attention.position() != 131072 || std::abs(tail.front() - 2045.0f / 2051.0f) > 1.0e-6f ||
            full.front() != 1.0f || full.back() != 1.0f) {
        throw std::runtime_error("128K NVFP4 attention failed sparse selection or incomplete-pool handling");
    }
    long_attention.truncate(context - 1);
    if (long_attention.attend(full_query, cache_key, negative, index_query, index_key, {}, 0, 10000, 1.0e-6f) != full) {
        throw std::runtime_error("128K NVFP4 attention failed rollback and replay");
    }

    std::array<float, 64> rotary{};
    rotary[0] = rotary[1] = rotary[2] = 1;
    rotary_interleaved(rotary, rotary.size(), {0, 1, 2}, 10000);
    const float expected_y = std::sin(std::pow(10000.0f, -2.0f / 64));
    const float expected_x = std::sin(2 * std::pow(10000.0f, -4.0f / 64));
    if (rotary[32] != 0 || std::abs(rotary[33] - expected_y) > 1.0e-6f ||
            std::abs(rotary[34] - expected_x) > 1.0e-6f) {
        throw std::runtime_error("interleaved rotary axes are out of order");
    }
    auto separate = rotary;
    std::array<std::array<float, 2>, 32> coefficients;
    const RotaryPosition long_position{131071, 109423, 101};
    rotary_coefficients(coefficients, long_position, 10000);
    rotary_interleaved(rotary, coefficients);
    rotary_interleaved(separate, separate.size(), long_position, 10000);
    if (rotary != separate) {
        throw std::runtime_error("reusing rotary coefficients changed long-context rotation");
    }

    CausalFilter filter(1, 2, 2);
    const std::array taps{2.0f, 1.0f};
    if (filter.advance(std::array{3.0f}, taps)[0] != 3.0f ||
            filter.advance(std::array{2.0f}, taps)[0] != 2.0f ||
            filter.advance(std::array{1.0f}, taps)[0] != 7.0f) {
        throw std::runtime_error("dilated causal filter failed");
    }

    CausalFilter dilated(2, 4, 3);
    std::array chains{CausalFilter(2, 4, 1), CausalFilter(2, 4, 1), CausalFilter(2, 4, 1)};
    const std::array weights{2.f, 1.f, -3.f, 4.f, -1.f, 3.f, 5.f, -2.f};
    std::array<float, 2> channel{};
    unsigned position = 0, phase = 0;
    for (const auto n : {4096u, 511u, 1u, 1u, 4u}) {
        for (unsigned i = 0; i < n; ++i, ++position) {
            const std::array input{float(position % 17), float(position % 11)};
            chains[(phase + i) % 3].advance(input, weights, channel);
            if (!std::ranges::equal(dilated.advance(input, weights), channel)) {
                throw std::runtime_error("Engram phase history changed across a prompt boundary");
            }
        }
        phase = (phase + n) % 3;
    }

    std::array<std::uint8_t, 98> small{};
    small[1] = 0x3c;
    small[66] = 1;
    std::array<float, 256> decoded_iq3{};
    decode_row(Encoding::iq3_xxs, small, decoded_iq3);
    if (decoded_iq3[0] >= 0 || decoded_iq3[7] >= 0 || decoded_iq3[1] <= 0 ||
            std::abs(decoded_iq3[0]) != decoded_iq3[1] || decoded_iq3[8] <= 0) {
        throw std::runtime_error("IQ3_XXS sign parity or indexing failed");
    }
    std::cout << "Q4_0, NVFP4 attention rollback, rotary axes, causal convolution, and IQ3_XXS sign decoding passed\n";
    return 0;
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
