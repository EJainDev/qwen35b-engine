#pragma once

#include "qwen35b/weight_codec.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <map>
#include <vector>

namespace qwen35b {

struct TensorView;
struct MixWeights;

class PackedRows {
public:
    enum class Format { nvfp4, fp8 };
    static constexpr std::size_t head_bytes(std::size_t width) {
        return sizeof(float) + width / 16 * 9;
    }
    PackedRows(std::size_t width, std::size_t limit, Format format = Format::nvfp4,
            std::size_t head_width = 256);
    void append(std::span<const float> values);
    void read(std::size_t row, std::span<float> output) const;
    void truncate(std::size_t rows);
    std::size_t rows() const { return storage_.size() / stride_; }
    std::size_t bytes() const { return storage_.size(); }
    std::size_t storage_bytes() const { return storage_.capacity(); }
    std::span<const std::uint8_t> packed() const { return storage_; }
private:
    Format format_;
    std::size_t head_width_;
    std::size_t width_;
    std::size_t stride_;
    std::size_t limit_;
    std::vector<std::uint8_t> storage_;
};

void rms_normalize(std::span<float> values, std::span<const float> gain, float epsilon);
using RotaryPosition = std::array<std::size_t, 3>;
void rotary_coefficients(std::span<std::array<float, 2>> coefficients, RotaryPosition position, float base);
void rotary_interleaved(std::span<float> head, std::span<const std::array<float, 2>> coefficients);
void rotary_interleaved(std::span<float> head, unsigned dimensions, RotaryPosition position, float base);
void rotary_text(std::span<float> head, unsigned dimensions, std::size_t position, float base);

struct SparseAttentionResidual {
    std::span<const float> values;
    std::span<const float> injection;
    const MixWeights & ffn;
    std::span<const TensorView * const> routers;
    bool keep_on_device = false;
    bool input_on_device = false;
};

struct SparseAttentionOutput {
    std::span<const float> gate;
    const TensorView * projection = nullptr;
    const SparseAttentionResidual * residual = nullptr;
    std::function<void()> before_routes{};
};

struct AttentionQueryBatch;

struct SparseDeviceInput {
    const float * query_gate;
    const float * key;
    const float * value;
    const float * index_query;
    const float * index_key;
    const float * query_gain;
    const float * key_gain;
    const float * index_query_gain;
    const float * index_pool_gain;
    const float * residual_validity;
    std::size_t validity_count;
    // For prefill the caller owns both destinations until the stream completes.
    float * batch_output = nullptr;
    float * batch_validity = nullptr;
    const AttentionQueryBatch * query_batch = nullptr;
    bool history_only = false;
};

struct SparseAttentionSeed {
    const PackedRows & keys;
    const PackedRows & values;
    const PackedRows & raw_index;
    const PackedRows & pooled_index;
};

struct KvCacheStats {
    unsigned long long hits = 0, misses = 0, admissions = 0, evictions = 0, host_bytes = 0;
};

// A physical page spans every sparse layer of one sequence. Backends
// borrow addresses only while the sequence holds the page reference.
struct HistoryPage {
    static constexpr std::size_t tokens = 1024;
    std::uint8_t * kv = nullptr;
    std::uint8_t * index = nullptr;
    bool device = false;
};
using HistoryPages = std::vector<std::shared_ptr<HistoryPage>>;
std::shared_ptr<HistoryPage> allocate_history_page(unsigned layers, bool device);

class SparseAttentionBackend {
public:
    virtual void bind_history(const HistoryPages &, unsigned) {}
    virtual void collect_kv_stats(KvCacheStats &) {}
    virtual ~SparseAttentionBackend() = default;
    virtual std::vector<float> attend(std::span<const float> query, std::span<const float> index_query,
            const PackedRows & keys, const PackedRows & values, const PackedRows & pooled_index,
            SparseAttentionOutput output) = 0;
    virtual std::vector<float> attend_device(const SparseDeviceInput & input, const SparseAttentionSeed & seed,
            std::size_t position, std::span<const std::array<float, 2>> rotation,
            std::span<const std::array<float, 2>> pool_rotation, SparseAttentionOutput output) = 0;
    virtual void truncate(std::size_t tokens, std::size_t pools) = 0;
    virtual void save_prompt(unsigned slot) = 0;
    virtual std::size_t prompt_bytes() const = 0;
    virtual void restore_prompt(unsigned slot, std::size_t common) = 0;
    virtual void drop_prompt(unsigned slot) = 0;
    virtual void sync_seed(const SparseAttentionSeed & seed) = 0;
    virtual void reset() { truncate(0, 0); }
};

class SparseAttention {
public:
    SparseAttention(std::size_t context, std::size_t columns, std::size_t kv_heads,
            std::size_t index_columns, std::size_t pool_width, std::size_t budget,
            std::unique_ptr<SparseAttentionBackend> backend = {});
    void append(std::span<const float> key, std::span<const float> value, std::span<const float> index_key,
            std::span<const float> index_gain, unsigned rotary_dimensions, float rotary_base, float epsilon,
            RotaryPosition coordinates = {});
    std::vector<float> attend(std::span<const float> query, std::span<const float> key, std::span<const float> value,
            std::span<const float> index_query, std::span<const float> index_key, std::span<const float> index_gain,
            unsigned rotary_dimensions, float rotary_base, float epsilon, RotaryPosition coordinates = {},
            SparseAttentionOutput output = {});
    std::vector<float> attend_device(const SparseDeviceInput & input,
            std::span<const std::array<float, 2>> rotation, unsigned rotary_dimensions, float rotary_base,
            RotaryPosition coordinates, SparseAttentionOutput output);
    bool uses_backend_next() const { return backend_ && position() >= 31; }
    void bind_history(const HistoryPages & pages, unsigned layer) { backend_->bind_history(pages, layer); }
    std::size_t position() const { return position_; }
    void save_prompt(unsigned slot) { backend_->save_prompt(slot); }
    void save_text(unsigned slot);
    std::size_t text_bytes(unsigned slot) const;
    void restore_text(std::size_t tokens, unsigned slot, std::size_t common);
    void drop_text(unsigned slot) {
        seeds_.erase(slot);
        if (backend_) backend_->drop_prompt(slot);
    }
    void collect_kv_stats(KvCacheStats & stats) { if (backend_) backend_->collect_kv_stats(stats); }
    void restore_prompt(std::size_t tokens, unsigned slot) {
        backend_->restore_prompt(slot, tokens);
        truncate(tokens);
    }
    void reset();
    void truncate(std::size_t tokens);
private:
    std::vector<std::size_t> select(std::span<const float> index_query) const;

    std::size_t columns_;
    std::size_t kv_heads_;
    std::size_t index_columns_;
    std::size_t pool_width_;
    std::size_t pool_budget_;
    PackedRows keys_;
    PackedRows values_;
    PackedRows index_raw_;
    PackedRows index_pooled_;
    std::size_t position_ = 0;
    std::vector<RotaryPosition> coordinates_; // current and rollback pools only
    std::vector<std::array<float, 2>> pool_rotation_;
    std::unique_ptr<SparseAttentionBackend> backend_;
    struct TextSeed { PackedRows keys, values, raw, pooled; std::vector<RotaryPosition> coordinates; };
    std::map<unsigned, TextSeed> seeds_;
};

}
