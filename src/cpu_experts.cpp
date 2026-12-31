#include "cpu_experts.hpp"
#include "expert_activation.hpp"

#include <algorithm>
#include <bit>
#include <atomic>
#include <cmath>
#include <immintrin.h>
#include <stdexcept>

namespace qwen35b {
namespace {

__m256i signs_from_bits(unsigned packed_signs) {
    const auto signs = _mm256_shuffle_epi8(_mm256_set1_epi32(packed_signs),
            _mm256_setr_epi64x(0, 0x0101010101010101, 0x0202020202020202, 0x0303030303030303));
    const auto bits = _mm256_set1_epi64x(0x8040201008040201ULL);
    const auto negative = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bits), bits);
    return _mm256_or_si256(negative, _mm256_set1_epi8(1));
}

constexpr auto even_signs = [] {
    std::array<std::uint64_t, 128> result{};
    for (unsigned i = 0; i < result.size(); ++i) {
        const auto bits = i | ((std::popcount(i) & 1) << 7);
        for (unsigned j = 0; j < 8; ++j) {
            const std::uint64_t sign = bits & (1u << j) ? 255 : 1;
            result[i] |= sign << (j * 8);
        }
    }
    return result;
}();

__m256i scatter_nibbles(const std::uint8_t * codes) {
    const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i *>(codes));
    const auto split = _mm256_inserti128_si256(_mm256_castsi128_si256(bytes), _mm_srli_epi16(bytes, 4), 1);
    return _mm256_and_si256(split, _mm256_set1_epi8(15));
}

float reduce(__m256 value) {
    const auto halves = _mm_add_ps(_mm256_castps256_ps128(value), _mm256_extractf128_ps(value, 1));
    const auto pair = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
    return _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps(pair, pair, 1)));
}

struct alignas(32) ActivationBlock {
    __m256i primary[8], correction[8];
    float scales[8];
};

// Mirror CUDA's signed byte pair per activation and its scale per 32 values.
// Cache hits and CPU misses must induce the same logits even when admission timing changes.
inline bool pack_group(const float * input, ActivationBlock & block, unsigned group) {
    __m256 values[4];
    auto peak = _mm256_setzero_si256();
    for (int i = 0; i < 4; ++i) {
        values[i] = _mm256_loadu_ps(input + i*8);
        peak = _mm256_max_epi32(peak, _mm256_and_si256(_mm256_castps_si256(values[i]), _mm256_set1_epi32(0x7fffffff)));
    }
    const auto halves = _mm_max_epi32(_mm256_castsi256_si128(peak), _mm256_extracti128_si256(peak, 1));
    const auto pairs = _mm_max_epi32(halves, _mm_srli_si128(halves, 8));
    const auto magnitude = _mm_cvtsi128_si32(_mm_max_epi32(pairs, _mm_srli_si128(pairs, 4)));
    if (magnitude >= 0x7f800000) return false;
    const auto maximum = std::bit_cast<float>(magnitude);
    block.scales[group] = maximum / 127.f;
    const auto factor = _mm256_set1_ps(maximum ? 127.f / maximum : 0.f);
    __m256i p[4], r[4];
    for (int i = 0; i < 4; ++i) {
        const auto value = _mm256_mul_ps(values[i], factor);
        p[i] = _mm256_cvtps_epi32(value);
        const auto error = _mm256_sub_ps(value, _mm256_cvtepi32_ps(p[i]));
        r[i] = _mm256_cvtps_epi32(_mm256_mul_ps(error, _mm256_set1_ps(254.f)));
    }
    const auto pack = [](const __m256i * words) {
        const auto pairs = _mm256_packs_epi16(_mm256_packs_epi32(words[0],words[1]), _mm256_packs_epi32(words[2],words[3]));
        return _mm256_permutevar8x32_epi32(pairs, _mm256_setr_epi32(0,4,1,5,2,6,3,7));
    };
    block.primary[group] = pack(p);
    block.correction[group] = pack(r);
    return true;
}

void pack_activations(const float * input, ActivationBlock * blocks, std::size_t columns) {
    for (std::size_t base = 0; base < columns; base += 32) {
        if (!pack_group(input + base, blocks[base / 256], base / 32 % 8))
            throw std::invalid_argument("nonfinite expert activation");
    }
}

// Eight copies of expert_activation. In the polynomial interval n is
// [-26,127], so constructing a normal power of two is exact. Keep the
// same fused range reduction and the same final multiply then divide.
inline __m256 activate_eight(__m256 gate, __m256 up) {
    const auto v = [](float x) { return _mm256_set1_ps(x); };
    const auto x = _mm256_sub_ps(v(0), gate);
    const auto large = _mm256_cmp_ps(x, v(88), _CMP_GT_OQ);
    const auto small = _mm256_cmp_ps(x, v(-18), _CMP_LT_OQ);
    const auto bounded = _mm256_andnot_ps(_mm256_or_ps(large, small), x);
    const auto n = _mm256_round_ps(_mm256_mul_ps(bounded, v(1.4426950408889634f)),
            _MM_FROUND_CUR_DIRECTION | _MM_FROUND_NO_EXC);
    const auto r = _mm256_fmadd_ps(n, v(-1.42860677e-6f), _mm256_fmadd_ps(n, v(-0.693145751953125f), bounded));
    auto p = _mm256_fmadd_ps(r, v(1.f/40320), v(1.f/5040));
    p = _mm256_fmadd_ps(r, p, v(1.f/720));
    p = _mm256_fmadd_ps(r, p, v(1.f/120));
    p = _mm256_fmadd_ps(r, p, v(1.f/24));
    p = _mm256_fmadd_ps(r, p, v(1.f/6));
    p = _mm256_fmadd_ps(r, p, v(.5f));
    p = _mm256_fmadd_ps(r, p, v(1));
    p = _mm256_fmadd_ps(r, p, v(1));
    const auto power = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(127)), 23));
    const auto product = _mm256_mul_ps(gate, up);
    const auto y = _mm256_div_ps(product, _mm256_add_ps(v(1), _mm256_mul_ps(p, power)));
    return _mm256_andnot_ps(large, _mm256_blendv_ps(y, product, small));
}

inline bool activate_and_pack(float * gate, const float * up, ActivationBlock & block, unsigned group) {
    for (unsigned i = 0; i < 32; i += 8)
        _mm256_store_ps(gate + i, activate_eight(_mm256_load_ps(gate + i), _mm256_load_ps(up + i)));
    return pack_group(gate, block, group);
}

inline __m256 activation_dot(__m256i magnitude, __m256i signs, const ActivationBlock & block, unsigned group) {
    const auto dot = [&](const __m256i values) {
        return _mm256_cvtepi32_ps(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), magnitude,
                _mm256_sign_epi8(values, signs)));
    };
    return _mm256_fmadd_ps(dot(block.correction[group]), _mm256_set1_ps(1.f/254), dot(block.primary[group]));
}

inline __m256 activation_dot(__m256i codes, const ActivationBlock & block, unsigned group) {
    return activation_dot(_mm256_abs_epi8(codes), codes, block, group);
}

// When two agents miss on the same expert, unpack each group once. Keep
// independent accumulators and exactly the scalar reduction order per row.
template<Encoding encoding, unsigned rows>
std::array<float, rows> dot_packed(const std::uint8_t * row, std::array<const ActivationBlock *, rows> input,
        std::size_t blocks, const WeightTables & tables) {
    const auto nibbles = _mm256_set1_epi8(15);
    const auto levels = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(tables.levels)));
    // Four vectors correspond to lanes [0,7], [8,15], [16,23] and [24,31].
    __m256 sums[rows][4]{};
    constexpr auto block_size = encoding == Encoding::q8_0 ? 8*34 : layout(encoding).bytes;
    for (std::size_t base = 0; base < blocks; ++base, row += block_size) {
        for (unsigned group = 0; group < 8; ++group) {
            auto scale = _cvtsh_ss(little_endian(row, 2));
            __m256i codes, signs;
            float bias = 0;
            int gain;
            if constexpr (encoding == Encoding::q8_0) {
                const auto * data = row + group*34;
                codes = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(data+2));
                scale = _cvtsh_ss(little_endian(data, 2));
                gain = 1;
            } else if constexpr (encoding == Encoding::iq3_xxs || encoding == Encoding::iq3_s) {
                auto indexes = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                        reinterpret_cast<const __m128i *>(row + 2 + 8 * group)));
                const std::uint32_t * grid;
                if constexpr (encoding == Encoding::iq3_xxs) {
                    const auto control = little_endian(row + 66 + 4 * group, 4);
                    signs = _mm256_setr_epi64x(even_signs[control & 127], even_signs[(control >> 7) & 127],
                            even_signs[(control >> 14) & 127], even_signs[(control >> 21) & 127]);
                    gain = 1 + 2 * (control >> 28);
                    grid = tables.small_grid;
                } else {
                    const auto shifts = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
                    const auto high = _mm256_srlv_epi32(_mm256_set1_epi32(row[66 + group]), shifts);
                    indexes = _mm256_or_si256(indexes, _mm256_and_si256(_mm256_slli_epi32(high, 8), _mm256_set1_epi32(256)));
                    signs = signs_from_bits(little_endian(row + 74 + group * 4, 4));
                    gain = 1 + 2 * ((row[106 + group / 2] >> (4 * (group % 2))) & 15);
                    grid = tables.large_grid;
                }
                // IQ3 codebooks already hold the unsigned magnitudes needed by
                // VPDPBUSD. Apply the signs once to each activation term.
                codes = _mm256_i32gather_epi32(reinterpret_cast<const int *>(grid), indexes, 4);
            } else if constexpr (encoding == Encoding::iq4_xs) {
                const auto high = (little_endian(row + 2, 2) >> (2 * group)) & 3;
                const auto low = (row[4 + group / 2] >> (4 * (group % 2))) & 15;
                gain = int(low | (high << 4)) - 32;
                codes = _mm256_shuffle_epi8(levels, scatter_nibbles(row + 8 + 16 * group));
            } else {
                const auto * control = row + 4;
                const auto i = group & 3;
                gain = group < 4 ? control[i] & 63 : (control[8 + i] & 15) | ((control[i] >> 6) << 4);
                const auto offset = group < 4 ? control[4 + i] & 63 : (control[8 + i] >> 4) | ((control[4 + i] >> 6) << 4);
                bias = -_cvtsh_ss(little_endian(row+2,2))*float(offset);
                codes = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(row + 16 + 32 * (group / 2)));
                if (group % 2) {
                    codes = _mm256_srli_epi16(codes, 4);
                }
                codes = _mm256_and_si256(codes, nibbles);
            }
            if constexpr (encoding == Encoding::iq3_xxs) scale *= .25f;
            for (unsigned j = 0; j < rows; ++j) {
                auto & sum = sums[j][group%4];
                const auto & activations = input[j][base];
                if constexpr (encoding == Encoding::q4_k) {
                    const auto b = _mm256_set1_ps(bias * activations.scales[group]);
                    sum = _mm256_fmadd_ps(b, activation_dot(_mm256_set1_epi8(1), activations, group), sum);
                }
                const auto d = _mm256_set1_ps(scale * float(gain) * activations.scales[group]);
                if constexpr (encoding == Encoding::iq3_xxs || encoding == Encoding::iq3_s)
                    sum = _mm256_fmadd_ps(d, activation_dot(codes, signs, activations, group), sum);
                else
                    sum = _mm256_fmadd_ps(d, activation_dot(codes, activations, group), sum);
            }
        }
    }
    std::array<float, rows> result;
    for (unsigned j = 0; j < rows; ++j) {
        const auto & s = sums[j];
        result[j] = reduce(_mm256_add_ps(_mm256_add_ps(s[0],s[2]), _mm256_add_ps(s[1],s[3])));
    }
    return result;
}

struct Projection {
    decltype(&dot_packed<Encoding::q8_0, 1>) dot;
    decltype(&dot_packed<Encoding::q8_0, 2>) pair;
    const std::uint8_t * data;
    std::size_t blocks;
    std::size_t stride;
};

Projection projection(const TensorView & weights) {
    const auto columns = weights.columns();
    if (!columns || columns % 256) {
        throw std::invalid_argument("CPU expert projection width must be a multiple of 256");
    }
    const auto make = [&]<Encoding encoding>() -> Projection {
        return {dot_packed<encoding, 1>, dot_packed<encoding, 2>, weights.bytes.data(),
                columns / 256, row_size(encoding, columns)};
    };
    switch (weights.encoding) {
        case Encoding::q8_0: return make.operator()<Encoding::q8_0>();
        case Encoding::iq3_xxs: return make.operator()<Encoding::iq3_xxs>();
        case Encoding::iq3_s: return make.operator()<Encoding::iq3_s>();
        case Encoding::iq4_xs: return make.operator()<Encoding::iq4_xs>();
        case Encoding::q4_k: return make.operator()<Encoding::q4_k>();
        default: throw std::invalid_argument("unsupported CPU routed expert weight encoding");
    }
}

float project(const Projection & matrix, std::size_t row, const ActivationBlock * input, const WeightTables & tables) {
    return matrix.dot(matrix.data + row * matrix.stride, {input}, matrix.blocks, tables)[0];
}

auto project_pair(const Projection & matrix, std::size_t row, const ActivationBlock * a, const ActivationBlock * b,
        const WeightTables & tables) {
    return matrix.pair(matrix.data + row * matrix.stride, {a, b}, matrix.blocks, tables);
}

std::array<Projection, 3> expert_matrices(const ExpertWeights & expert, std::size_t width, std::size_t hidden) {
    const auto & [gate, up, down] = expert.projections;
    if (gate.columns() != width || gate.rows() != hidden || gate.axes != up.axes ||
            down.columns() != hidden || down.rows() != width) {
        throw std::invalid_argument("CPU routed expert shape mismatch");
    }
    return {projection(gate), projection(up), projection(down)};
}

}

struct CpuExperts::Scratch {
    std::vector<std::array<Projection, 3>> matrices;
    std::vector<ActivationBlock> packed_input, packed_hidden;
    // High-water scratch for scalar and up to four independent decode rows.
    void prepare(std::size_t inputs, std::size_t outputs) {
        if (packed_input.size() < inputs) packed_input.resize(inputs);
        if (packed_hidden.size() < outputs) packed_hidden.resize(outputs);
        matrices.clear();
    }
};

CpuExperts::CpuExperts(std::size_t threads) : scratch_(std::make_unique<Scratch>()), workers_(threads) {}
CpuExperts::~CpuExperts() = default;

std::vector<float> CpuExperts::execute(std::span<const ExpertWeights> experts, std::span<const float> input) {
    std::vector<float> output(experts.size() * input.size());
    std::vector<const ExpertWeights *> views;
    views.reserve(experts.size());
    for (auto & e : experts) views.push_back(&e);
    execute_into(views, input, output);
    return output;
}

void CpuExperts::execute_into(std::span<const ExpertWeights * const> experts, std::span<const float> input,
        std::span<float> output) {
    if (output.size() != experts.size() * input.size()) throw std::invalid_argument("CPU expert output size");
    if (experts.empty()) return;
    const auto hidden = experts.front()->projections.front().rows();
    const auto width = input.size();
    const auto hidden_blocks = hidden / 256;
    scratch_->prepare(width / 256, experts.size() * hidden_blocks);
    auto & [matrices, packed_input, packed_hidden] = *scratch_;
    matrices.reserve(experts.size());
    for (const auto & expert : experts) matrices.push_back(expert_matrices(*expert, width, hidden));
    const auto & tables = weight_tables();
    pack_activations(input.data(), packed_input.data(), width);
    // One task owns an entire quantization group. Publish only complete
    // groups and report nonfinite activations after all workers retire.
    std::atomic<bool> invalid = false;
    workers_.run(experts.size() * hidden, 32, [&](auto first, auto) {
        const auto & [gate, up, down] = matrices[first / hidden];
        const auto row = first % hidden;
        alignas(32) float g[32], u[32];
        for (unsigned i = 0; i < 32; ++i) {
            g[i] = project(gate, row + i, packed_input.data(), tables);
            u[i] = project(up, row + i, packed_input.data(), tables);
        }
        if (!activate_and_pack(g, u, packed_hidden[first / 256], first / 32 % 8))
            invalid.store(true, std::memory_order_relaxed);
    });
    if (invalid.load(std::memory_order_relaxed)) throw std::invalid_argument("nonfinite expert activation");
    workers_.run(output.size(), 32, [&](auto first, auto last) {
        for (auto i = first; i < last;) {
            const auto expert = i / width;
            const auto row = i % width;
            const auto count = std::min(last - i, width - row);
            const auto & down = matrices[expert][2];
            const auto * activation = packed_hidden.data() + expert * hidden_blocks;
            for (std::size_t offset = 0; offset < count; ++offset) {
                output[i + offset] = project(down, row + offset, activation, tables);
            }
            i += count;
        }
    });
}

std::vector<float> CpuExperts::execute_grouped(std::span<const ExpertWeights> experts, std::span<const std::size_t> offsets,
        std::span<const std::uint16_t> input_rows, std::span<const float> inputs, std::size_t width) {
    if (experts.empty()) return {};
    std::vector<float> output(input_rows.size() * width);
    std::vector<const ExpertWeights *> views;
    views.reserve(experts.size());
    for (const auto & expert : experts) views.push_back(&expert);
    execute_grouped_into(views, offsets, input_rows, inputs, width, output);
    return output;
}

void CpuExperts::execute_grouped_into(std::span<const ExpertWeights * const> experts, std::span<const std::size_t> offsets,
        std::span<const std::uint16_t> input_rows, std::span<const float> inputs, std::size_t width,
        std::span<float> output) {
    if (experts.empty() || !width || inputs.size() % width || output.size() % width ||
            output.size() / width != input_rows.size() || offsets.size() != experts.size() + 1 || offsets.front() != 0 ||
            offsets.back() != input_rows.size() || !std::ranges::is_sorted(offsets) ||
            std::ranges::any_of(input_rows, [&](auto row) { return row >= inputs.size() / width; })) {
        throw std::invalid_argument("invalid CPU expert groups");
    }
    const auto hidden = experts.front()->projections.front().rows();
    const auto & tables = weight_tables();
    const auto input_blocks = width / 256;
    const auto hidden_blocks = hidden / 256;
    Scratch temporary;
    auto & scratch = inputs.size() <= 4 * width ? *scratch_ : temporary;
    scratch.prepare(inputs.size() / 256, input_rows.size() * hidden_blocks);
    auto & [matrices, packed_input, packed_hidden] = scratch;
    matrices.reserve(experts.size());
    for (const auto & expert : experts) matrices.push_back(expert_matrices(*expert, width, hidden));
    pack_activations(inputs.data(), packed_input.data(), inputs.size());
    const bool four_rows = inputs.size() == 4 * width;
    std::atomic<bool> invalid = false;
    workers_.run(experts.size() * hidden, 32, [&](auto first, auto) {
        const auto expert = first / hidden;
        const auto row = first % hidden;
        const auto & [gate, up, down] = matrices[expert];
        const auto input = [&](auto item) { return packed_input.data() + input_rows[item] * input_blocks; };
        const auto end = offsets[expert + 1];
        for (auto item = offsets[expert]; item < end; item += 2) {
            const auto * a = input(item);
            const bool pair = item + 1 < end;
            alignas(32) float g[2][32], u[2][32];
            if (pair) {
                const auto * b = input(item + 1);
                for (unsigned i = 0; i < 32; ++i) {
                    const auto gates = project_pair(gate, row + i, a, b, tables);
                    const auto ups = project_pair(up, row + i, a, b, tables);
                    g[0][i] = gates[0]; g[1][i] = gates[1];
                    u[0][i] = ups[0]; u[1][i] = ups[1];
                }
            } else {
                for (unsigned i = 0; i < 32; ++i) {
                    g[0][i] = project(gate, row + i, a, tables);
                    u[0][i] = project(up, row + i, a, tables);
                }
            }
            for (unsigned j = 0; j < (pair ? 2u : 1u); ++j) {
                if (!activate_and_pack(g[j], u[j], packed_hidden[(item + j) * hidden_blocks + row / 256], row / 32 % 8))
                    invalid.store(true, std::memory_order_relaxed);
            }
        }
    });
    if (invalid.load(std::memory_order_relaxed)) throw std::invalid_argument("nonfinite expert activation");
    workers_.run(experts.size() * width, four_rows ? 128 : 32, [&](auto first, auto last) {
        for (auto i = first; i < last;) {
            const auto expert = i / width;
            const auto row = i % width;
            const auto count = std::min(last - i, width - row);
            const auto & down = matrices[expert][2];
            const auto end = offsets[expert + 1];
            auto item = offsets[expert];
            for (; item + 1 < end; item += 2) {
                const auto * a = packed_hidden.data() + item * hidden_blocks;
                for (auto r = row; r < row + count; ++r) {
                    const auto y = project_pair(down, r, a, a + hidden_blocks, tables);
                    output[item * width + r] = y[0];
                    output[(item + 1) * width + r] = y[1];
                }
            }
            if (item < end) {
                const auto * a = packed_hidden.data() + item * hidden_blocks;
                for (auto r = row; r < row + count; ++r) output[item * width + r] = project(down, r, a, tables);
            }
            i += count;
        }
    });
}

}
