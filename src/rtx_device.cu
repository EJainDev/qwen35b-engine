#include <cuda_runtime.h>
#include <zstd.h>
#include "pinned_memory.cuh"
#include <cuda_bf16.h>
#include <cublas_v2.h>

#include "qwen35b/expert_executor.hpp"
#include "qwen35b/attention_history.hpp"
#include "cuda_control.cuh"
#include "cuda_expert_batch.cuh"
#include "cuda_quant_dot.cuh"
#include "cuda_recurrent.cuh"
#include "cuda_stream_guard.cuh"
#include "rtx_attention_tiles.cuh"
#include "rtx_arena.hpp"
#include "arena_ranges.hpp"

#include <algorithm>
#include <bit>
#include <map>
#include <cstdlib>
#include <string_view>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace qwen35b {

cudaError_t launch_route_merge(float *, const float *, unsigned, float, cudaStream_t);
cudaError_t launch_expert_activation(float *, const float *, unsigned, cudaStream_t);
#ifdef QWEN35B_TENSOR_CORES
void launch_draft_projection(const void *, const void *, float *, int, int, cudaStream_t);
#endif

namespace {

void check(cudaError_t status, const char * operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

void check(cublasStatus_t status, const char * operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": " + cublasGetStatusString(status));
    }
}

bool supports_projection_batch(Encoding encoding) {
    return encoding == Encoding::bf16 || encoding == Encoding::f16 || encoding == Encoding::q6_k ||
            encoding == Encoding::q4_k || encoding == Encoding::q8_0;
}

template<bool bf16>
__global__ void split_gemm_input(const float * input, void * primary, void * remainder,
        unsigned columns, unsigned source_stride, unsigned count) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float input_value = input[i / columns * source_stride + i % columns];
        if constexpr (bf16) {
            const auto value = __float2bfloat16_rn(input_value);
            static_cast<__nv_bfloat16 *>(primary)[i] = value;
            static_cast<__nv_bfloat16 *>(remainder)[i] = __float2bfloat16_rn(input_value - __bfloat162float(value));
        } else {
            const auto value = __float2half_rn(input_value);
            static_cast<__half *>(primary)[i] = value;
            static_cast<__half *>(remainder)[i] = __float2half_rn(input_value - __half2float(value));
        }
    }
}

template<Encoding encoding, unsigned block_values, unsigned block_bytes>
__global__ void unpack_fp16(const std::uint8_t * weights, unsigned count,
        const WeightTables * tables, __half * result) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const auto * block = weights + i / block_values * block_bytes;
        result[i] = __float2half_rn(packed_value(encoding, block, i % block_values, *tables));
    }
}

// Four adjacent codes share their scale and sub-block metadata. Preserve
// the original FP32 product before rounding once to the GEMM weight type.
template<Encoding encoding, unsigned block_values, unsigned block_bytes, bool arranged = false>
__global__ void unpack_four(const std::uint8_t * weights, unsigned count,
        const WeightTables * tables, __half * result) {
    const unsigned chunk = blockIdx.x * blockDim.x + threadIdx.x;
    if (chunk >= count / 4) {
        return;
    }
    const auto * block = weights + (chunk * 4 / block_values) * block_bytes;
    constexpr unsigned group_width = 32;
    const unsigned i = chunk * 4 % block_values;
    const unsigned group = i / group_width;
    unsigned codes;
    float scale;
    if constexpr (arranged) {
        using S = cuda_quant::RecurrentSlab<encoding>;
        const auto * slab = weights + (chunk * 4 / S::values) * S::bytes;
        const unsigned index = chunk * 4 % S::values;
        if constexpr (encoding == Encoding::q6_k) {
            const unsigned half = index / 128;
            const unsigned quarter = group % 4;
            const auto lo = reinterpret_cast<const unsigned *>(slab)[half * 16 + (quarter % 2) * 8 + chunk % 8];
            const auto hi = reinterpret_cast<const unsigned *>(slab + S::values / 2)[half * 8 + chunk % 8];
            codes = unsigned(cuda_quant::q6_codes(lo, hi, quarter));
            scale = cuda_quant::half_scale(slab + S::values * 13 / 16 + index / 256 * 2) *
                    float(static_cast<std::int8_t>(slab[S::values * 3 / 4 + index / 16]));
        } else {
            codes = reinterpret_cast<const unsigned *>(slab)[index / 4];
            scale = cuda_quant::half_scale(slab + S::values + index / 32 * 2);
        }
    } else if constexpr (encoding == Encoding::q6_k) {
        const unsigned base = i / 128;
        const unsigned quarter = group % 4;
        const auto lo = cuda_quant::load_even_u32(block + base * 64 + (quarter % 2) * 32 + i % 32);
        const auto hi = cuda_quant::load_even_u32(block + 128 + base * 32 + i % 32);
        codes = unsigned(cuda_quant::q6_codes(lo, hi, quarter));
        scale = cuda_quant::half_scale(block + 208) * float(static_cast<std::int8_t>(block[192 + i / 16]));
    } else if constexpr (encoding == Encoding::q8_0) {
        codes = cuda_quant::load_even_u32(block + 2 + i);
        scale = cuda_quant::half_scale(block);
    } else {
        static_assert(encoding == Encoding::iq4_xs);
        const auto low = (block[4 + group / 2] >> (4 * (group % 2))) & 15;
        const auto high = (little_endian(block + 2, 2) >> (2 * group)) & 3;
        codes = cuda_quant::load_even_u32(block + 8 + 16 * group + i % 16) >> (4 * (i / 16 % 2));
        scale = cuda_quant::half_scale(block) * float(int(low | (high << 4)) - 32);
    }
    const auto convert = [&](unsigned j) {
        const auto bits = codes >> (8 * j);
        const auto code = encoding == Encoding::iq4_xs ? tables->levels[bits & 15] : static_cast<std::int8_t>(bits);
        return __half_as_ushort(__float2half_rn(scale * float(code)));
    };
    reinterpret_cast<ushort4 *>(result)[chunk] = make_ushort4(convert(0), convert(1), convert(2), convert(3));
}

// Each IQ3 codebook entry contains four magnitudes. Decode its sign bits
// and scale once and issue a single aligned store for all four weights.
template<Encoding encoding, unsigned block_bytes>
__global__ void unpack_iq3(const std::uint8_t * weights, unsigned count, const WeightTables * tables, __half * result) {
    const auto chunk = blockIdx.x * blockDim.x + threadIdx.x;
    if (chunk >= count / 4) {
        return;
    }
    const auto * block = weights + (chunk / 64) * block_bytes;
    const unsigned group = chunk % 64 / 8;
    const unsigned code = block[2 + chunk % 64];
    float scale = cuda_quant::half_scale(block);
    unsigned magnitudes, signs;
    if constexpr (encoding == Encoding::iq3_xxs) {
        const unsigned data = cuda_quant::load_even_u32(block + 66 + 4 * group);
        signs = (data >> (7 * (chunk % 8 / 2))) & 127;
        signs |= (__popc(signs) & 1) << 7;
        magnitudes = tables->small_grid[code];
        scale *= 0.25f + 0.5f * float(data >> 28);
    } else {
        const unsigned high = (block[66 + group] >> (chunk % 8)) & 1;
        magnitudes = tables->large_grid[code | (high << 8)];
        signs = block[74 + chunk % 64 / 2];
        const unsigned gain = (block[106 + group / 2] >> (4 * (group % 2))) & 15;
        scale *= float(1 + 2 * gain);
    }
    signs >>= 4 * (chunk % 2);
    const auto value = [&](unsigned j) {
        const float v = scale * float((magnitudes >> (8 * j)) & 255);
        return __half_as_ushort(__float2half_rn((signs & (1 << j)) ? -v : v));
    };
    reinterpret_cast<ushort4 *>(result)[chunk] = make_ushort4(value(0), value(1), value(2), value(3));
}

using Buffer = ArenaBuffer;

class PinnedBuffer {
public:
    ~PinnedBuffer() { owner_(data_); }

    void reserve(std::size_t count, bool mapped = false) {
        if (count <= count_) {
            return;
        }
        if (data_) {
            owner_(data_);
        }
        data_ = nullptr;
        device_ = nullptr;
        count_ = 0;
        check(pin(&data_, count * sizeof(float), mapped ? cudaHostAllocMapped : cudaHostAllocDefault, owner_),
                "allocate pinned CUDA buffer");
        if (mapped) {
            check(cudaHostGetDevicePointer(&device_, data_, 0), "map pinned buffer into CUDA address space");
        }
        count_ = count;
    }

    float * data() const { return data_; }
    float * device_data() const { return device_; }

private:
    FreePinned owner_;
    float * data_ = nullptr;
    float * device_ = nullptr;
    std::size_t count_ = 0;
};

struct TransferSlot {
    ~TransferSlot() {
        if (done) {
            cudaEventDestroy(done);
        }
        if (consumed) {
            cudaEventDestroy(consumed);
        }
    }
    PinnedBuffer buffer;
    Buffer transient;
    cudaEvent_t done = nullptr, consumed = nullptr;
};

struct TransferQueue {
    ~TransferQueue() {
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
    }
    std::array<TransferSlot, 16> slots;
    cudaStream_t stream = nullptr;
    std::size_t next = 0;
};

std::size_t projection_rows(std::span<const TensorView * const> weights, std::size_t columns) {
    std::size_t rows = 0;
    for (const auto * view : weights) {
        if (view->axes.empty() || view->axes.size() > 2 || columns != view->columns() ||
                view->columns() > std::numeric_limits<unsigned>::max() || view->rows() > std::numeric_limits<int>::max()) {
            throw std::invalid_argument("invalid CUDA matrix projection shape");
        }
        rows += view->rows();
    }
    return rows;
}

std::vector<std::vector<float>> projection_output(std::span<const TensorView * const> weights, const float * first) {
    std::vector<std::vector<float>> output;
    output.reserve(weights.size());
    for (const auto * view : weights) {
        output.emplace_back(first, first + view->rows());
        first += view->rows();
    }
    return output;
}

constexpr unsigned warp_width = 32;
constexpr unsigned rows_per_block = 4;

template<Encoding encoding, unsigned block_values, unsigned block_bytes>
__global__ void project_rows(const std::uint8_t * weights, unsigned columns, unsigned rows, unsigned row_bytes,
        const WeightTables * tables, const float * input, float * output) {
    const auto row_index = blockIdx.x * rows_per_block + threadIdx.x / warp_width;
    const auto lane = threadIdx.x % warp_width;
    if (row_index >= rows) {
        return;
    }
    const auto * row = weights + std::size_t(row_index) * row_bytes;
    float total = 0;
    for (unsigned column = lane; column < columns; column += warp_width) {
        const auto * packed = row + column / block_values * block_bytes;
        total = fmaf(packed_value(encoding, packed, column % block_values, *tables), input[column], total);
    }
    for (unsigned distance = 16; distance != 0; distance /= 2) {
        total += __shfl_down_sync(0xffffffff, total, distance);
    }
    if (lane == 0) {
        output[row_index] = total;
    }
}

// Both router projections use the same activation. Keep the scalar projection's
// column order per lane, including the final shared expert row.
__global__ void router_pair(const __nv_bfloat16 * routed, const __nv_bfloat16 * shared,
        const float * input, float * scores, float * host, const float * validity, unsigned stride = 0,
        const float * attention_flags = nullptr) {
    input += blockIdx.y * stride;
    scores += blockIdx.y * stride;
    const unsigned row = blockIdx.x * rows_per_block + threadIdx.x / warp_width;
    const unsigned lane = threadIdx.x % warp_width;
    // A retained decode layer only needs the CPU copy for route selection
    // and misses. Piggyback that small transfer on the router launch.
    if (host && blockIdx.x < 2048 / blockDim.x) {
        const auto i = blockIdx.x * blockDim.x + threadIdx.x;
        host[i] = input[i];
        if (i < cuda_control::streams) host[2048 + i] = input[2048 + i];
        auto * flags = host + 2048 + cuda_control::streams + 257;
        if (attention_flags) {
            if (i < attention_prepare_blocks) flags[i] = attention_flags[i];
            flags += attention_prepare_blocks;
        }
        if (validity && i < 2048 / cuda_control::threads) flags[i] = validity[i];
    }
    if (row > 256) return;
    const auto * weights = row == 256 ? shared : routed + row * 2048;
    float sum = 0;
    #pragma unroll 8
    for (unsigned column = lane; column < 2048; column += warp_width) {
        sum = fmaf(__bfloat162float(weights[column]), input[column], sum);
    }
    for (unsigned distance = 16; distance; distance /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, distance);
    }
    if (!lane) {
        scores[row] = sum;
        if (host) host[2048 + cuda_control::streams + row] = sum;
    }
}

struct Projection {
    Buffer storage;
    const std::uint8_t * data = nullptr;
    Encoding encoding;
    unsigned columns;
    unsigned rows;
    unsigned row_bytes;
    bool arranged = false;
};

constexpr unsigned cache_read_threads = 128;

__global__ void warm_projection(const uint4 * data, unsigned count, unsigned * checksum) {
    unsigned bits = 0;
    for (unsigned index = blockIdx.x * blockDim.x + threadIdx.x; index < count; index += gridDim.x * blockDim.x) {
        const auto value = __ldcg(data + index);
        bits ^= value.x ^ value.y ^ value.z ^ value.w;
    }
    bits = __reduce_xor_sync(0xffffffff, bits);
    if (threadIdx.x % 32 == 0) {
        checksum[blockIdx.x * (cache_read_threads / 32) + threadIdx.x / 32] = bits;
    }
}

bool uses_packed_input(const Projection & weights) {
    return weights.encoding == Encoding::q8_0 || weights.encoding == Encoding::q6_k;
}

void describe_projection(Projection & matrix, const TensorView & view, const std::uint8_t * data) {
    matrix.data = data;
    matrix.encoding = view.encoding;
    matrix.columns = view.columns();
    matrix.rows = view.rows();
    matrix.row_bytes = row_size(view.encoding, view.columns());
}

void upload_projection(Projection & matrix, const TensorView & view, cudaStream_t stream) {
    matrix.storage.reserve(view.bytes.size());
    auto * data = matrix.storage.as<std::uint8_t>();
    describe_projection(matrix, view, data);
    check(cudaMemcpyAsync(data, view.bytes.data(), view.bytes.size(),
            cudaMemcpyHostToDevice, stream),
            "upload packed RTX projection");
}

std::vector<std::uint16_t> exact_bf16(const TensorView & view) {
    if (view.encoding != Encoding::f32) {
        return {};
    }
    std::vector<std::uint16_t> packed(view.bytes.size() / sizeof(float));
    for (std::size_t i = 0; i < packed.size(); ++i) {
        std::uint32_t value;
        std::memcpy(&value, view.bytes.data() + i * sizeof(value), sizeof(value));
        if (value & 0xffff) {
            return {};
        }
        packed[i] = value >> 16;
    }
    return packed;
}

template<unsigned positions>
void project_recurrent(const Projection & weights, const cuda_quant::InputGroup * packed, float * output,
        unsigned stride, cudaStream_t stream) {
    if (!packed) throw std::logic_error("recurrent projection requires packed activations");
    if (weights.encoding == Encoding::q6_k) {
        constexpr auto rows = cuda_quant::q6_threads / cuda_quant::q6_row_lanes;
        cuda_quant::project_q6_pairs<false, positions, true><<<weights.rows / rows, cuda_quant::q6_threads, 0, stream>>>(
                weights.data, weights.columns, weights.rows, weights.row_bytes, packed, output, nullptr, nullptr, 0, stride);
    } else {
        cuda_quant::project_q8_multi<positions, rows_per_block, true>
                <<<(weights.rows + rows_per_block - 1) / rows_per_block, rows_per_block * 32, 0, stream>>>(
                weights.data, weights.columns, weights.rows, weights.row_bytes, packed, output, stride);
    }
    check(cudaGetLastError(), "project recurrent weight planes");
}

void project(const Projection & weights, const WeightTables * tables, const float * input, float * output,
        cudaStream_t stream, const cuda_quant::InputGroup * packed = nullptr) {
    if (weights.arranged) return project_recurrent<1>(weights, packed, output, weights.rows, stream);
    const auto blocks = (weights.rows + rows_per_block - 1) / rows_per_block;
    const auto launch = [&]<Encoding encoding> {
        constexpr auto block = layout(encoding);
        if constexpr (encoding == Encoding::q6_k) {
            if (packed) {
                constexpr auto q6_rows = cuda_quant::q6_threads / cuda_quant::q6_row_lanes;
                const auto q6_blocks = (weights.rows + q6_rows - 1) / q6_rows;
                cuda_quant::project_q6_pairs<<<q6_blocks, cuda_quant::q6_threads, 0, stream>>>(
                        weights.data, weights.columns, weights.rows, weights.row_bytes, packed, output);
                return;
            }
        } else if constexpr (encoding == Encoding::q8_0) {
            if (packed) {
                if (weights.columns == 8192) {
                    cuda_quant::project_wide_q8<<<weights.rows, 256, 0, stream>>>(
                            weights.data, weights.row_bytes, packed, output);
                    return;
                }
                cuda_quant::project_rows<encoding, rows_per_block, block.values, block.bytes>
                        <<<blocks, rows_per_block * warp_width, 0, stream>>>(
                        weights.data, weights.columns, weights.rows, weights.row_bytes, packed, output);
                return;
            }
        }
        project_rows<encoding, block.values, block.bytes><<<blocks, rows_per_block * warp_width, 0, stream>>>(
                weights.data, weights.columns, weights.rows, weights.row_bytes, tables, input, output);
    };
    switch (weights.encoding) {
        case Encoding::f32:     launch.template operator()<Encoding::f32>(); break;
        case Encoding::f16:     launch.template operator()<Encoding::f16>(); break;
        case Encoding::bf16:    launch.template operator()<Encoding::bf16>(); break;
        case Encoding::q4_0:    launch.template operator()<Encoding::q4_0>(); break;
        case Encoding::q8_0:    launch.template operator()<Encoding::q8_0>(); break;
        case Encoding::q4_k:    launch.template operator()<Encoding::q4_k>(); break;
        case Encoding::q6_k:    launch.template operator()<Encoding::q6_k>(); break;
        case Encoding::iq3_xxs: launch.template operator()<Encoding::iq3_xxs>(); break;
        case Encoding::iq3_s:   launch.template operator()<Encoding::iq3_s>(); break;
        case Encoding::iq4_nl:  launch.template operator()<Encoding::iq4_nl>(); break;
        case Encoding::iq4_xs:  launch.template operator()<Encoding::iq4_xs>(); break;
    }
    check(cudaGetLastError(), "launch CUDA packed projection");
}

const cuda_quant::InputGroup * pack_input(const float * input, unsigned columns, Buffer & storage, cudaStream_t stream) {
    const auto groups = columns / 32;
    auto * packed = storage.as<cuda_quant::InputGroup>();
    cuda_quant::pack_input<><<<(groups + 3) / 4, 128, 0, stream>>>(input, packed, groups);
    check(cudaGetLastError(), "pack CUDA projection activations");
    return packed;
}

}

struct RtxDevice::Allocation {
    explicit Allocation(cudaStream_t stream) : stream(stream) {}
    ~Allocation() {
        if (ready) {
            // A discarded lookahead prediction can still be in flight.
            // Used entries are held through the compute stream's handoff.
            cudaEventSynchronize(ready);
            cudaEventDestroy(ready);
        }
    }

    ArenaBuffer storage;
    std::array<Projection, 3> matrices;
    cudaStream_t stream;
    cudaEvent_t ready = nullptr;
    std::uint8_t * data = nullptr;
};

struct RtxDevice::Recurrence {
    explicit Recurrence(cudaStream_t compute) : stream(compute) {}
    cudaStream_t stream;
    Buffer convolution, planes[3];
    struct Checkpoint {
        std::unique_ptr<float[]> values;
        std::vector<std::uint8_t> compressed;
        std::size_t position = 0;
    };
    std::map<unsigned, Checkpoint> checkpoints;

    void transfer(unsigned slot, bool restore) {
        auto & cp = checkpoints.at(slot);
        std::unique_ptr<float[]> scratch;
        auto & saved = cp.compressed.empty() ? cp.values : scratch;
        using namespace cuda_recurrent;
        constexpr auto matrix = value_channels * width;
        constexpr auto taps_size = ring * channels;
        static_assert((matrix + taps_size) * sizeof(float) <= 2359296); // 2.25 MiB per layer
        if (!saved) saved.reset(new float[matrix + taps_size]);
        if (!cp.compressed.empty()) {
            constexpr auto bytes = (matrix + taps_size) * sizeof(float);
            if (!restore || ZSTD_decompress(saved.get(), bytes, cp.compressed.data(), cp.compressed.size()) != bytes)
                throw std::runtime_error("invalid compressed recurrent checkpoint");
        }
        // The compute stream is nonblocking. Legacy default-stream copies
        // cannot order themselves against updates to the recurrent planes.
        auto copy = [this, restore](float * gpu, float * host, std::size_t count) {
            return restore ? cudaMemcpyAsync(gpu, host, count * sizeof(float), cudaMemcpyHostToDevice, stream)
                           : cudaMemcpyAsync(host, gpu, count * sizeof(float), cudaMemcpyDeviceToHost, stream);
        };
        check(copy(plane().as<float>(), saved.get(), matrix), "transfer recurrent plane");
        auto status = copy(convolution.as<float>(), saved.get() + matrix, taps_size);
        check(cudaStreamSynchronize(stream), "finish prompt recurrence");
        check(status, "transfer convolution ring");
    }
    unsigned active = 0;
    bool snapshots = false;
    Buffer & plane(unsigned offset = 0) { return planes[(active + offset) % 3]; }
    std::size_t position = 0;
};

struct RtxDevice::State {
    std::shared_ptr<AttentionWorkspace> attention_workspace;
    enum class Residual { host, waiting_for_experts, ready_on_device, sparse_ready };
    static constexpr auto max_routes = routed_experts + 1;

    State() {
        cudaDeviceProp properties{};
        check(cudaGetDeviceProperties(&properties, 0), "discover RTX device");
        if (properties.major != 12 || properties.minor != 0) {
            throw std::runtime_error("this build requires CUDA compute capability 12.0");
        }
        name = properties.name;
        maps_host_memory = properties.canMapHostMemory != 0;
        warm_projection_limit = std::size_t(properties.l2CacheSize) * 2 / 3;
        cache_read_blocks = properties.multiProcessorCount * 12;
        check(cudaSetDevice(0), "select RTX device");
        arena = device_arena();
        tables.reserve(sizeof(WeightTables));
        cache_read_checksum.reserve(cache_read_blocks * (cache_read_threads / 32) * sizeof(unsigned));
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create RTX stream");
        for (auto * buffer : prompt_buffers()) buffer->bind_compute(stream);
        for (auto * buffer : {&expert_batch, &mix_packed, &route_rows, &layer_misses, &layer_validity,
                &layer_attention, &head_ids, &head_hidden, &head_partial, &head_token, &recurrent_scratch})
            buffer->bind_compute(stream);
        try {
            check(cudaStreamCreateWithFlags(&admission.stream, cudaStreamNonBlocking), "create RTX cache transfer stream");
            check(cudaMemcpyAsync(tables.as<WeightTables>(), &weight_tables(), sizeof(WeightTables),
                    cudaMemcpyHostToDevice, stream), "upload RTX format codebooks");
        } catch (...) {
            cudaStreamDestroy(stream);
            throw;
        }
    }
    ~State() {
        cudaStreamSynchronize(stream);
        chained_experts.clear();
        if (prefill_blas) {
            cublasDestroy(prefill_blas);
        }
        cudaStreamDestroy(stream);
    }

    const Projection & resident(const TensorView & weights, bool router = false, bool recurrent = false,
            bool vocabulary = false) {
        auto [entry, fresh] = dense.try_emplace(weights.bytes.data());
        if (fresh) {
            try {
                const MappedRead mapped(weights);
                // A conversion launch can fail after its upload was enqueued.
                // Drain before unwinding the mapping or returning arena space.
                const CudaStreamGuard upload_guard(stream);
                auto & matrix = entry->second;
                if (vision_capacity) {
                    const auto size = ArenaRanges::size_for(weights.bytes.size());
                    if (size > vision_capacity - vision_used)
                        throw std::logic_error("vision block exceeds preallocated workspace");
                    auto * destination = vision_workspace.as<std::uint8_t>() + vision_used;
                    describe_projection(matrix, weights, destination);
                    check(cudaMemcpyAsync(destination, weights.bytes.data(), weights.bytes.size(),
                            cudaMemcpyHostToDevice, stream), "upload vision projection");
                    vision_used += size;
                    if (weights.file >= 0) check(cudaStreamSynchronize(stream), "retire vision weight mapping");
                    return matrix;
                }
                const auto compact = router ? exact_bf16(weights) : std::vector<std::uint16_t>{};
                if (!compact.empty()) {
                    const auto bytes = std::as_bytes(std::span(compact));
                    const TensorView bf16{Encoding::bf16, weights.axes,
                        {reinterpret_cast<const std::uint8_t *>(bytes.data()), bytes.size()}};
                    upload_projection(matrix, bf16, stream);
                    check(cudaStreamSynchronize(stream), "complete lossless CUDA router upload");
                } else {
                    upload_projection(matrix, weights, stream);
                    if (recurrent || vocabulary) {
                        const auto arrange = [&]<Encoding format>(unsigned rows) {
                            using S = cuda_quant::RecurrentSlab<format>;
                            if (matrix.encoding != format || matrix.rows != rows || matrix.columns != S::columns ||
                                    rows % S::rows || weights.bytes.size() != rows / S::rows * S::bytes) return;
                            cuda_quant::arrange_recurrent<format><<<rows / S::rows, 256, 0, stream>>>(
                                    matrix.storage.as<std::uint8_t>());
                            check(cudaGetLastError(), "align dense weights in place");
                            matrix.arranged = true;
                        };
                        arrange.template operator()<Encoding::q6_k>(vocabulary ? matrix.rows :
                                cuda_recurrent::channels + cuda_recurrent::value_channels);
                        if (recurrent) arrange.template operator()<Encoding::q8_0>(2048);
                    }
                    if (weights.file >= 0) check(cudaStreamSynchronize(stream), "retire dense weight mapping");
                }
            } catch (...) {
                dense.erase(entry);
                throw;
            }
        }
        return entry->second;
    }

    std::vector<float> gated(const Projection & gate_matrix, const Projection & up_matrix,
            const Projection & down_matrix, std::span<const float> values);
    std::size_t mix_output(const MixWeights & weights, std::size_t columns, std::span<const TensorView * const> routers);
    const cuda_quant::InputGroup * enqueue_mix(const MixWeights & weights, const float * source, float * output,
            std::span<const TensorView * const> routers, bool pack_output = false,
            bool * mapped = nullptr, const float * validity = nullptr, cuda_quant::InputGroup * destination = nullptr,
            float * residual = nullptr, const float * update = nullptr, const float * injection = nullptr,
            const float * attention_flags = nullptr);
    void enqueue_projections(std::span<const TensorView * const> weights, const float * source, float * result,
            const cuda_quant::InputGroup * packed);
    std::pair<std::size_t, std::size_t> enqueue_sparse_inputs(const MixWeights & mix, std::span<const float> residual,
            std::span<const TensorView * const> weights, bool input_on_device);
    void enqueue_recurrent(const History & history, const RecurrentWeights & weights, std::size_t columns,
            const float * source, float * output, const cuda_quant::InputGroup * packed_source = nullptr);
    const float * tiny_source = nullptr;
    unsigned tiny_stride = 0;
    void tile_projection(const Projection & weights, unsigned tokens, float * output, unsigned stride);
    void enqueue_batch_input(const float * source, unsigned columns, unsigned source_stride, unsigned tokens, bool bf16);
    void enqueue_batch_projection(const Projection & weights, unsigned tokens, float * output, unsigned stride,
            bool separate_terms = false);
    void enqueue_batch_mix(const MixWeights & weights, const float * source, float * output,
            unsigned tokens, unsigned output_stride, std::span<const TensorView * const> routers);
    void reserve_expert_handoff(std::size_t width) {
        host_misses.reserve(width * max_routes, maps_host_memory);
        layer_misses.reserve(width * max_routes * sizeof(float));
        constexpr auto threads = cuda_control::threads;
        layer_validity.reserve((width + threads - 1) / threads * sizeof(float));
        chained_experts.reserve(max_routes);
    }

    std::shared_ptr<RtxArena> arena;
    std::string name;
    bool maps_host_memory = false;
    cudaStream_t stream = nullptr;
    cublasHandle_t prefill_blas = nullptr;
    TransferQueue admission;
    TransferQueue lookahead;
    std::size_t warm_projection_limit = 0;
    unsigned cache_read_blocks = 0;
    Buffer vision_workspace;
    std::size_t vision_capacity = 0, vision_used = 0;
    Buffer cache_read_checksum;
    Buffer tables, input, quantized_input, gate, up, result, route_rows, batch_input, batch_weight;
    Buffer batch_attention, batch_controls;
    Buffer prompt_scores, prompt_invalid;
    unsigned prompt_tokens = 0, prompt_offset = 0, prompt_stride = 0;
    // Keep the original GEMM path for a four-row tail of a long prefill.
    bool packed_tile(unsigned tokens) const {
        return tokens <= 3 || (tokens == max_agents && prompt_tokens == tokens);
    }
    float * begin_tile(std::span<const float> residuals, unsigned tokens, unsigned stride);
    std::vector<float> finish_tile(std::span<float> residuals, unsigned tokens, unsigned stride, const float * flags = nullptr);
    Buffer expert_batch;
    Buffer mix_normalized, mix_hidden, mix_packed;
    Buffer recurrent_scratch;
    Buffer layer_residual, layer_attention, layer_recurrent, layer_mixed, layer_misses, layer_validity;
    std::array<Buffer *, 16> prompt_buffers() {
        return {&batch_input, &batch_weight, &batch_attention, &batch_controls,
                &mix_hidden, &layer_recurrent, &prompt_scores, &input, &result, &layer_residual,
                &layer_mixed, &gate, &up, &mix_normalized, &quantized_input, &prompt_invalid};
    }
    Buffer head_hidden, head_partial, head_token, head_ids;
    std::array<Buffer, max_agents> endpoint;
    PinnedBuffer ranked_host;
    std::size_t topk_bytes = 0;
    unsigned topk_count = 0, topk_k = 0;
    PinnedBuffer host_input, host_result;
    PinnedBuffer host_misses, host_routes;
    std::vector<cuda_experts::Expert> host_expert_batch;
    std::vector<Resident> chained_experts;
    std::size_t pending_expert_values = 0;
    std::size_t layer_width = 0;
    Residual residual_state = Residual::host;
    std::map<const std::uint8_t *, Projection, std::less<>> dense;
#ifdef QWEN35B_TENSOR_CORES
    Buffer draft_weights;
    const std::uint8_t * draft_source = nullptr;
#endif
};

RtxDevice::RtxDevice() : state_(std::make_unique<State>()) {}
RtxDevice::~RtxDevice() = default;
std::string RtxDevice::name() const { return state_->name; }

std::unique_ptr<SparseAttentionBackend> RtxDevice::sparse_attention(std::size_t context) {
    return make_cuda_attention(context, state_->stream, [state = state_.get()](
            const SparseAttentionOutput & tail, const float * input, SparseFlags flags) {
        bool mapped = false;
        const auto & matrix = state->resident(*tail.projection);
        const auto * residual = tail.residual;
        const bool keep = residual && residual->keep_on_device;
        const bool device_input = residual && residual->input_on_device;
        std::size_t output_count = matrix.rows;
        if (residual) {
            constexpr auto streams = cuda_control::streams;
            const auto source = device_input ? State::Residual::sparse_ready : State::Residual::host;
            if (state->residual_state != source || (device_input && state->layer_width != matrix.rows) || state->pending_expert_values ||
                    residual->values.size() != matrix.rows * streams || (!device_input && residual->injection.size() != streams) ||
                    residual->ffn.down.rows() != residual->ffn.up.columns() + streams) {
                throw std::invalid_argument("invalid CUDA sparse attention residual handoff");
            }
            const auto ffn_count = state->mix_output(residual->ffn, residual->values.size(), residual->routers);
            if (keep) {
                if (!device_input) {
                    state->layer_residual.reserve((residual->values.size() + streams) * sizeof(float));
                }
                state->layer_mixed.reserve(ffn_count * sizeof(float));
                state->reserve_expert_handoff(matrix.rows);
                output_count = ffn_count;
            } else {
                output_count = residual->values.size() + ffn_count;
            }
            state->layer_recurrent.reserve(matrix.rows * sizeof(float));
        }
        if (!keep) {
            state->result.reserve(output_count * sizeof(float));
        }
        const cuda_quant::InputGroup * packed = nullptr;
        if (matrix.encoding == Encoding::q8_0 || matrix.encoding == Encoding::q6_k) {
            state->quantized_input.reserve(matrix.columns / 32 * sizeof(cuda_quant::InputGroup));
            packed = pack_input(input, matrix.columns, state->quantized_input, state->stream);
        }
        auto * output = keep ? state->layer_mixed.as<float>() : state->result.as<float>();
        auto * projected = residual ? state->layer_recurrent.as<float>() : output;
        project(matrix, state->tables.as<WeightTables>(), input, projected, state->stream, packed);
        if (residual) {
            const auto values = residual->values.size();
            auto * streams = keep || device_input ? state->layer_residual.as<float>() : output;
            const float * injection = device_input ? state->layer_attention.as<float>() + matrix.rows : streams + values;
            if (!device_input) {
                const auto upload_count = values + residual->injection.size();
                state->host_input.reserve(upload_count);
                auto * host = state->host_input.data();
                std::ranges::copy(residual->values, host);
                std::ranges::copy(residual->injection, host + values);
                check(cudaMemcpyAsync(streams, host, upload_count * sizeof(float), cudaMemcpyHostToDevice, state->stream),
                        "upload CUDA sparse attention residual");
            }
            const bool fuse = matrix.rows == 2048;
            if (!fuse) {
                constexpr auto threads = cuda_control::threads;
                cuda_control::distribute<><<<(values + threads - 1) / threads, threads, 0, state->stream>>>(
                        streams, projected, injection, matrix.rows);
                check(cudaGetLastError(), "apply CUDA sparse attention residual");
            }
            const bool map_routes = keep && (!flags.residual_count ||
                    (flags.residual && flags.residual_count == 2048 / cuda_control::threads));
            state->enqueue_mix(residual->ffn, streams, keep ? output : output + values, residual->routers, keep,
                    map_routes ? &mapped : nullptr, flags.residual_count ? flags.residual : nullptr, nullptr,
                    streams, fuse ? projected : nullptr, injection, flags.attention);
            if (device_input && !keep) {
                check(cudaMemcpyAsync(output, streams, values * sizeof(float), cudaMemcpyDeviceToDevice, state->stream),
                        "stage CUDA sparse attention residual for download");
            }
            if (keep) {
                state->layer_width = matrix.rows;
                state->residual_state = State::Residual::waiting_for_experts;
            } else {
                state->residual_state = State::Residual::host;
            }
        }
        return SparseReadback{output, output_count, mapped ? state->host_routes.data() : nullptr};
    }, state_->attention_workspace);
}

std::uintptr_t RtxDevice::resident_address(const Resident & expert) {
    return reinterpret_cast<std::uintptr_t>(expert->data);
}

std::size_t RtxDevice::largest_gap() const {
    return arena_largest(state_->arena);
}

std::size_t RtxDevice::available_memory() const {
    return arena_available(state_->arena);
}

void RtxDevice::complete_upload(const Resident & expert) {
    // Only the transfer worker owns this allocation until publication.
    if (!expert || !expert->ready) return;
    check(cudaEventSynchronize(expert->ready), "finish background expert upload");
    check(cudaEventDestroy(expert->ready), "release completed background upload");
    expert->ready = nullptr;
}

bool RtxDevice::cache_transfer_available(bool lookahead) const {
    const auto & queue = lookahead ? state_->lookahead : state_->admission;
    const auto event = queue.slots[queue.next].done;
    if (event) {
        const auto status = cudaEventQuery(event);
        if (status == cudaErrorNotReady) {
            cudaGetLastError();
            return false;
        }
        check(status, "check CUDA expert cache staging buffer");
    }
    return true;
}

RtxDevice::Resident RtxDevice::upload(const ExpertWeights & weights, bool lookahead, std::size_t keep_gap) {
    auto & queue = lookahead ? state_->lookahead : state_->admission;
    if (!queue.stream) {
        check(cudaStreamCreateWithFlags(&queue.stream, cudaStreamNonBlocking), "create RTX lookahead transfer stream");
    }
    auto & slot = queue.slots[queue.next];
    if (!slot.done) {
        check(cudaEventCreateWithFlags(&slot.done, cudaEventDisableTiming), "create CUDA staging event");
    }
    const auto bytes = weights.bytes();
    slot.buffer.reserve((bytes + sizeof(float) - 1) / sizeof(float));
    auto resident = std::make_shared<Allocation>(queue.stream);
    if (!resident->storage.try_expert(bytes, keep_gap)) {
        return {};
    }
    resident->data = resident->storage.as<std::uint8_t>();
    check(cudaEventCreateWithFlags(&resident->ready, cudaEventDisableTiming), "create CUDA cache upload event");
    auto * staging = reinterpret_cast<std::uint8_t *>(slot.buffer.data());
    std::size_t offset = 0;
    for (unsigned i = 0; i < resident->matrices.size(); ++i) {
        const auto & view = weights.projections[i];
        describe_projection(resident->matrices[i], view, resident->data + offset);
        std::memcpy(staging + offset, view.bytes.data(), view.bytes.size());
        offset += view.bytes.size();
    }
    try {
        check(cudaMemcpyAsync(resident->data, staging, bytes, cudaMemcpyHostToDevice, resident->stream),
                "upload CUDA expert cache weights");
        check(cudaEventRecord(resident->ready, resident->stream), "record CUDA expert cache upload");
        check(cudaEventRecord(slot.done, resident->stream), "record CUDA expert cache staging completion");
    } catch (...) {
        cudaStreamSynchronize(resident->stream);
        throw;
    }
    // Lookahead has at most two DMAs in flight. Keep one extra slot
    // for the staging event recorded just after allocation readiness.
    const auto slots = lookahead ? 3u : queue.slots.size();
    queue.next = (queue.next + 1) % slots;
    return resident;
}

void RtxDevice::reserve_vision(std::size_t bytes, std::size_t max_input, std::size_t max_output) {
    auto & state = *state_;
    state.vision_workspace.reserve(bytes);
    state.vision_capacity = bytes;
    state.input.reserve(max_input * sizeof(float));
    state.result.reserve(max_output * sizeof(float));
}

void RtxDevice::release_projections() {
    check(cudaStreamSynchronize(state_->stream), "finish vision projections");
    state_->dense.clear();
    state_->vision_used = 0;
}

std::vector<float> RtxDevice::linear(const TensorView & weights, std::span<const float> input) {
    const std::array matrices{&weights};
    auto outputs = linear_many(matrices, input);
    return std::move(outputs.front());
}

void RtxDevice::State::enqueue_projections(std::span<const TensorView * const> weights, const float * source,
        float * output, const cuda_quant::InputGroup * packed) {
    for (const auto * view : weights) {
        const auto & matrix = resident(*view);
        project(matrix, tables.as<WeightTables>(), source, output, stream, packed);
        output += matrix.rows;
    }
}

std::vector<std::vector<float>> RtxDevice::linear_many(std::span<const TensorView * const> weights,
        std::span<const float> input) {
    if (weights.empty()) {
        return {};
    }
    auto & state = *state_;
    const CudaStreamGuard stream_guard(state.stream);
    const auto rows = projection_rows(weights, input.size());
    const bool quantized = std::ranges::any_of(weights, [](const TensorView * view) {
        return view->encoding == Encoding::q8_0 || view->encoding == Encoding::q6_k;
    });
    state.input.reserve(input.size_bytes());
    state.result.reserve(rows * sizeof(float));
    state.host_input.reserve(input.size());
    state.host_result.reserve(rows);
    if (quantized) {
        state.quantized_input.reserve(input.size() / 32 * sizeof(cuda_quant::InputGroup));
    }
    std::ranges::copy(input, state.host_input.data());
    check(cudaMemcpyAsync(state.input.as<float>(), state.host_input.data(), input.size_bytes(), cudaMemcpyHostToDevice, state.stream),
            "upload dense input");
    const auto * packed = quantized ? pack_input(state.input.as<float>(), input.size(), state.quantized_input, state.stream) : nullptr;
    state.enqueue_projections(weights, state.input.as<float>(), state.result.as<float>(), packed);
    check(cudaMemcpyAsync(state.host_result.data(), state.result.as<float>(), rows * sizeof(float), cudaMemcpyDeviceToHost,
            state.stream), "download dense output");
    check(cudaStreamSynchronize(state.stream), "complete CUDA dense projection");
    return projection_output(weights, state.host_result.data());
}

void RtxDevice::State::tile_projection(const Projection & weights, unsigned tokens, float * output, unsigned stride) {
    if (!packed_tile(tokens)) return enqueue_batch_projection(weights, tokens, output, stride);
    const auto * packed = batch_input.as<cuda_quant::InputGroup>();
    const auto dispatch = [&]<unsigned N>() {
        if (weights.arranged) return project_recurrent<N>(weights, packed, output, stride, stream);
        if (weights.encoding == Encoding::q6_k) {
            constexpr auto rows = cuda_quant::q6_threads / cuda_quant::q6_row_lanes;
            cuda_quant::project_q6_pairs<false,N><<<(weights.rows+rows-1)/rows, cuda_quant::q6_threads, 0, stream>>>(
                    weights.data, weights.columns, weights.rows, weights.row_bytes, packed, output, nullptr, nullptr, 0, stride);
        } else if (weights.encoding == Encoding::q8_0 && weights.columns == 8192) {
            cuda_quant::project_wide_multi<N><<<weights.rows,256,0,stream>>>(
                    weights.data, weights.row_bytes, packed, output, stride);
        } else if (weights.encoding == Encoding::q8_0) {
            cuda_quant::project_q8_multi<N,rows_per_block><<<(weights.rows+rows_per_block-1)/rows_per_block,
                    rows_per_block*32, 0, stream>>>(weights.data, weights.columns, weights.rows, weights.row_bytes,
                    packed, output, stride);
        } else {
            for (unsigned i = 0; i < N; ++i)
                project(weights, tables.as<WeightTables>(), tiny_source + i*tiny_stride, output + i*stride, stream,
                        uses_packed_input(weights) ? packed + i*(weights.columns/32) : nullptr);
        }
    };
    if (tokens == 4) dispatch.template operator()<4>();
    else if (tokens == 3) dispatch.template operator()<3>();
    else if (tokens == 2) dispatch.template operator()<2>();
    else dispatch.template operator()<1>();
    check(cudaGetLastError(), "project verification tile");
}

void RtxDevice::State::enqueue_batch_input(const float * source, unsigned columns, unsigned source_stride,
        unsigned tokens, bool bf16) {
    const auto count = columns * tokens;
    if (packed_tile(tokens)) {
        tiny_source = source;
        tiny_stride = source_stride;
        if (columns % 32) throw std::invalid_argument("unaligned verification activations");
        const auto groups = columns/32;
        batch_input.reserve(tokens * groups * sizeof(cuda_quant::InputGroup));
        cuda_quant::pack_input<><<<dim3((groups+3)/4,tokens),128,0,stream>>>(
                source, batch_input.as<cuda_quant::InputGroup>(), groups, source_stride);
        check(cudaGetLastError(), "pack verification inputs");
        return;
    }
    batch_input.reserve(std::size_t(count) * sizeof(float));
    auto * primary = batch_input.as<std::uint16_t>();
    auto * remainder = primary + count;
    constexpr unsigned threads = 256;
    const auto blocks = (count + threads - 1) / threads;
    if (bf16) {
        split_gemm_input<true><<<blocks, threads, 0, stream>>>(source, primary, remainder, columns, source_stride, count);
    } else {
        split_gemm_input<false><<<blocks, threads, 0, stream>>>(source, primary, remainder, columns, source_stride, count);
    }
    check(cudaGetLastError(), "split CUDA projection inputs into two terms");
}

void RtxDevice::State::enqueue_batch_projection(const Projection & weights, unsigned tokens, float * output, unsigned stride,
        bool separate_terms) {
    if (!prefill_blas) {
        cublasHandle_t handle{};
        check(cublasCreate(&handle), "create CUDA prefill GEMM handle");
        const auto status = cublasSetStream(handle, stream);
        if (status != CUBLAS_STATUS_SUCCESS) {
            cublasDestroy(handle);
            check(status, "select CUDA prefill GEMM stream");
        }
        prefill_blas = handle;
    }
    const void * matrix = weights.data;
    const auto type = weights.encoding == Encoding::bf16 ? CUDA_R_16BF : CUDA_R_16F;
    const auto expand = [&]<Encoding encoding> {
        constexpr auto block = layout(encoding);
        constexpr unsigned threads = 256;
        const auto count = weights.columns * weights.rows;
        batch_weight.reserve(std::size_t(count) * sizeof(__half));
        auto * expanded = batch_weight.as<__half>();
        if (weights.columns % block.values || weights.row_bytes != weights.columns / block.values * block.bytes) {
            throw std::invalid_argument("noncontiguous CUDA quantized projection rows");
        }
        if constexpr (encoding == Encoding::iq3_xxs || encoding == Encoding::iq3_s) {
            unpack_iq3<encoding, block.bytes><<<(count / 4 + threads - 1) / threads, threads, 0, stream>>>(
                    weights.data, count, tables.as<WeightTables>(), expanded);
        } else if constexpr (encoding == Encoding::q6_k || encoding == Encoding::q8_0 || encoding == Encoding::iq4_xs) {
            const auto unpack = [&]<bool arranged>() {
                unpack_four<encoding, block.values, block.bytes, arranged>
                        <<<(count / 4 + threads - 1) / threads, threads, 0, stream>>>(
                        weights.data, count, tables.as<WeightTables>(), expanded);
            };
            if constexpr (encoding == Encoding::iq4_xs) unpack.template operator()<false>();
            else if (weights.arranged) unpack.template operator()<true>();
            else unpack.template operator()<false>();
        } else {
            unpack_fp16<encoding, block.values, block.bytes><<<(count + threads - 1) / threads, threads, 0, stream>>>(
                    weights.data, count, tables.as<WeightTables>(), expanded);
        }
        check(cudaGetLastError(), "unpack CUDA projection weights for prefill");
        matrix = expanded;
    };
    switch (weights.encoding) {
        case Encoding::bf16:
        case Encoding::f16: break;
        case Encoding::q6_k: expand.template operator()<Encoding::q6_k>(); break;
        case Encoding::q8_0: expand.template operator()<Encoding::q8_0>(); break;
        case Encoding::iq3_xxs: expand.template operator()<Encoding::iq3_xxs>(); break;
        case Encoding::iq3_s: expand.template operator()<Encoding::iq3_s>(); break;
        case Encoding::iq4_xs: expand.template operator()<Encoding::iq4_xs>(); break;
        case Encoding::q4_k: expand.template operator()<Encoding::q4_k>(); break;
        default: throw std::invalid_argument("unsupported batched CUDA projection format");
    }
    const auto * primary = batch_input.as<std::uint16_t>();
    constexpr float one = 1.f, zero = 0.f;
    const auto multiply = [&](const void * values, const float & carry) {
        check(cublasGemmEx(prefill_blas, CUBLAS_OP_T, CUBLAS_OP_N, weights.rows, separate_terms ? 2 * tokens : tokens,
                    weights.columns, &one,
                    matrix, type, weights.columns, values, type, weights.columns, &carry, output, CUDA_R_32F,
                    stride, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "multiply CUDA projection batch");
    };
    multiply(primary, zero);
    if (!separate_terms) {
        multiply(primary + std::size_t(weights.columns) * tokens, one);
    }
}

namespace {
struct PromptRoute {
    unsigned source, result;
    float coefficient;
};

// The normal router visits each token at most once per expert. The stream
// serializes groups, so these FP32 updates need no atomic operations.
__global__ void accumulate_group(const float * rows, const PromptRoute * order, float * sums, bool separate_terms) {
    const auto route = order[blockIdx.y];
    const auto column = blockIdx.x * blockDim.x + threadIdx.x;
    const auto width = gridDim.x * blockDim.x;
    auto & sum = sums[route.source * width + column];
    const auto i = blockIdx.y * width + column;
    const auto value = separate_terms ? rows[i] + rows[i + gridDim.y * width] : rows[i];
    sum = fmaf(value, route.coefficient, sum);
}

__global__ void gather_prompt(const float * inputs, const PromptRoute * order, unsigned width, unsigned stride,
        __half * primary, unsigned count) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const auto value = inputs[order[i / width].source * stride + i % width];
        const auto rounded = __float2half_rn(value);
        primary[i] = rounded;
        primary[count + i] = __float2half_rn(value - __half2float(rounded));
    }
}

__global__ void activate_and_split(const float * paired, unsigned hidden, unsigned count, __half * primary,
        bool separate_terms) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const auto j = i + (i / hidden) * hidden;
        const float gate = separate_terms ? paired[j] + paired[j + 2 * count] : paired[j];
        const float up = separate_terms ? paired[j + hidden] + paired[j + hidden + 2 * count] : paired[j + hidden];
        const float activated = gate * up / (1.0f + expf(-gate));
        const auto value = __float2half_rn(activated);
        primary[i] = value;
        primary[count + i] = __float2half_rn(activated - __half2float(value));
    }
}

__global__ void merge_prompt(const float * grouped, const PromptRoute * order, unsigned width, unsigned fanout,
        float * output, const float * mixed, unsigned stride, unsigned * invalid) {
    const auto token = blockIdx.y;
    const auto column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column < width) {
        float sum = fanout ? 0.f : grouped[token * width + column];
        for (unsigned i = 0; i < fanout; ++i) {
            const auto route = order[token * fanout + i];
            sum = fmaf(grouped[route.result * width + column], route.coefficient, sum);
        }
        if (!mixed) {
            output[token * width + column] = sum;
            return;
        }
        for (unsigned s = 0; s < cuda_control::streams; ++s) {
            const float gate = mixed[token * stride + width + s];
            const float exp = expf(-fabsf(gate));
            const float weight = 2.0f * (gate >= 0.0f ? 1.0f : exp) / (1.0f + exp);
            auto & residual = output[(token * cuda_control::streams + s) * width + column];
            residual = __fadd_rn(residual, __fmul_rn(weight, sum));
            if (!isfinite(residual)) {
                atomicExch(invalid, 1u);
            }
        }
    }
}
}

std::vector<float> RtxDevice::prompt_gemm(std::span<PromptGroup> groups, std::span<const unsigned> order,
        std::span<const ExpertRoute> routes, unsigned fanout, std::span<const float> inputs) {
    constexpr unsigned width = 2048, hidden = 512, threads = 256;
    auto & state = *state_;
    const auto tokens = state.prompt_tokens ? state.prompt_tokens : unsigned(inputs.size() / width);
    if (groups.empty() || !fanout || !tokens || inputs.size() % width || routes.size() > 65535 ||
            (state.prompt_tokens && (state.prompt_offset != tokens || !inputs.empty())) ||
            routes.size() != tokens * fanout || order.size() != routes.size() ||
            state.pending_expert_values || state.residual_state != State::Residual::host) {
        throw std::invalid_argument("invalid prompt GEMM dimensions");
    }
    std::vector<PromptRoute> indices(order.size());
    std::vector<bool> seen(order.size());
    // Also bound the first layer, before Engram enables retained residuals.
    bool stream_groups = tokens > 1024;
    unsigned total = 0, largest = 0;
    for (const auto & group : groups) {
        if (!group.count || group.count > order.size() - total) {
            throw std::invalid_argument("invalid prompt group size");
        }
        largest = std::max(largest, group.count);
        for (unsigned j = 0; j < group.count; ++j, ++total) {
            const auto index = order[total];
            if (index >= routes.size() || seen[index] || routes[index].key != group.key) {
                throw std::invalid_argument("invalid prompt route permutation");
            }
            seen[index] = true;
            indices[total].source = index / fanout;
            if (j && indices[total - 1].source >= indices[total].source) {
                stream_groups = false;
            }
            indices[index].result = total;
            indices[index].coefficient = routes[index].coefficient;
        }
    }
    if (total != order.size()) {
        throw std::invalid_argument("incomplete prompt groups");
    }
    const CudaStreamGuard guard(state.stream);
    if (!state.prompt_tokens) {
        state.input.reserve(tokens * width * sizeof(float));
    }
    // Large retained batches need one running sum per token and one reusable
    // group output, instead of one full output for each of nine routes.
    const auto result_rows = stream_groups ? tokens + largest : total;
    state.result.reserve(std::size_t(result_rows) * width * sizeof(float));
    state.batch_input.reserve(largest * width * sizeof(float));
    state.host_input.reserve(inputs.size());
    state.host_result.reserve(inputs.size());
    state.expert_batch.reserve(total * sizeof(PromptRoute));
    auto * metadata = state.expert_batch.as<PromptRoute>();
    auto * input = state.input.as<float>();
    auto * result = state.result.as<float>();
    if (stream_groups) {
        for (unsigned i = 0; i < total; ++i) {
            indices[i].coefficient = routes[order[i]].coefficient;
        }
        check(cudaMemsetAsync(result, 0, tokens * width * sizeof(float), state.stream), "clear expert sums");
    }
    if (!state.prompt_tokens) {
        std::ranges::copy(inputs, state.host_input.data());
        check(cudaMemcpyAsync(input, state.host_input.data(), inputs.size_bytes(), cudaMemcpyHostToDevice, state.stream),
                "upload grouped inputs");
    }
    check(cudaMemcpyAsync(metadata, indices.data(), total * sizeof(PromptRoute), cudaMemcpyHostToDevice, state.stream),
            "upload grouped route permutation");
    unsigned offset = 0;
    for (auto & group : groups) {
        auto * expert = group.resident.get();
        TransferSlot * transient = nullptr;
        std::array<Projection, 3> scratch;
        if (!expert) {
            // Wait only when recycling the oldest pinned slot. Previously queued GEMMs run concurrently.
            auto & queue = state.admission;
            auto & slot = queue.slots[queue.next];
            if (slot.done) {
                check(cudaEventSynchronize(slot.done), "reuse prompt upload slot");
            }
            if (group.keep) {
                group.resident = upload(group.mapped);
                expert = group.resident.get();
            }
            if (!expert) {
                group.keep = false;
                transient = &slot;
                const auto bytes = group.mapped.bytes();
                slot.buffer.reserve((bytes + sizeof(float) - 1) / sizeof(float));
                slot.transient.reserve(bytes);
                if (!slot.done) {
                    check(cudaEventCreateWithFlags(&slot.done, cudaEventDisableTiming), "create prompt upload event");
                }
                if (!slot.consumed) {
                    check(cudaEventCreateWithFlags(&slot.consumed, cudaEventDisableTiming), "create prompt reuse event");
                }
                auto * dest = slot.transient.as<std::uint8_t>();
                auto * host = reinterpret_cast<std::uint8_t *>(slot.buffer.data());
                std::size_t start = 0;
                for (unsigned i = 0; i < scratch.size(); ++i) {
                    const auto & view = group.mapped.projections[i];
                    describe_projection(scratch[i], view, dest + start);
                    std::memcpy(host + start, view.bytes.data(), view.bytes.size());
                    start += view.bytes.size();
                }
                const CudaStreamGuard copy_guard(queue.stream);
                check(cudaStreamWaitEvent(queue.stream, slot.consumed), "wait for previous prompt projection");
                check(cudaMemcpyAsync(dest, host, bytes, cudaMemcpyHostToDevice, queue.stream), "stage prompt expert");
                check(cudaEventRecord(slot.done, queue.stream), "record prompt upload");
                check(cudaStreamWaitEvent(state.stream, slot.done), "wait for staged prompt expert");
                queue.next = (queue.next + 1) % queue.slots.size();
            }
        }
        const auto & [gate, up, down] = expert ? expert->matrices : scratch;
        if (gate.columns != width || gate.rows != hidden || up.columns != width || up.rows != hidden ||
                down.columns != hidden || down.rows != width) {
            throw std::invalid_argument("incompatible prompt expert shape");
        }
        if (expert && expert->ready) {
            check(cudaStreamWaitEvent(state.stream, expert->ready), "wait for prompt expert");
            check(cudaEventDestroy(expert->ready), "release prompt expert event");
            expert->ready = nullptr;
        }
        const auto n = group.count;
        gather_prompt<<<n * width / threads, threads, 0, state.stream>>>(
                state.prompt_tokens ? state.layer_mixed.as<float>() : input, metadata + offset, width,
                state.prompt_tokens ? state.prompt_stride : width, state.batch_input.as<__half>(), n * width);
        check(cudaGetLastError(), "gather prompt expert inputs");
        // Gate and up die before down writes this group's rows. Even both
        // FP16 input terms together fit in the same FP32 output space.
        static_assert(4 * hidden <= width);
        auto * rows = result + (stream_groups ? tokens : offset) * width;
        auto * paired = rows;
        const bool together = n <= 512;
        if (gate.encoding == up.encoding && up.data == gate.data + gate.rows * gate.row_bytes) {
            Projection pair;
            pair.data = gate.data;
            pair.rows = 2 * hidden;
            pair.columns = width;
            pair.encoding = gate.encoding;
            pair.row_bytes = gate.row_bytes;
            state.enqueue_batch_projection(pair, n, paired, 2 * hidden, together);
        } else {
            state.enqueue_batch_projection(gate, n, paired, 2 * hidden, together);
            state.enqueue_batch_projection(up, n, paired + hidden, 2 * hidden, together);
        }
        activate_and_split<<<n * hidden / threads, threads, 0, state.stream>>>(paired, hidden, n * hidden,
                state.batch_input.as<__half>(), together);
        check(cudaGetLastError(), "activate and split prompt experts");
        const bool split_down = stream_groups && together && 2 * n <= largest;
        state.enqueue_batch_projection(down, n, rows, width, split_down);
        if (stream_groups) {
            accumulate_group<<<dim3(width / threads, n), threads, 0, state.stream>>>(
                    rows, metadata + offset, result, split_down);
            check(cudaGetLastError(), "accumulate retained expert group");
        }
        if (transient) {
            check(cudaEventRecord(transient->consumed, state.stream), "release staged prompt expert");
        }
        offset += n;
    }
    merge_prompt<<<dim3(width / threads, tokens), threads, 0, state.stream>>>(result, metadata, width,
            stream_groups ? 0 : fanout,
            state.prompt_tokens ? state.layer_residual.as<float>() : input,
            state.prompt_tokens ? state.layer_mixed.as<float>() : nullptr, state.prompt_stride,
            state.prompt_invalid.as<unsigned>());
    check(cudaGetLastError(), "merge grouped experts");
    if (state.prompt_tokens) {
        // All transient resident handles may be released after this point.
        check(cudaStreamSynchronize(state.stream), "complete retained prompt layer");
        state.prompt_offset = 0;
        return {};
    }
    check(cudaMemcpyAsync(state.host_result.data(), input, inputs.size_bytes(), cudaMemcpyDeviceToHost, state.stream),
            "download merged prompt experts");
    check(cudaStreamSynchronize(state.stream), "complete grouped expert GEMMs");
    return {state.host_result.data(), state.host_result.data() + inputs.size()};
}

std::vector<float> RtxDevice::linear_batch_bf16(std::span<const TensorView * const> weights, std::span<const float> inputs) {
    if (weights.empty() || inputs.empty() || std::ranges::any_of(weights, [&](const auto * view) {
            return view->encoding != weights.front()->encoding || view->axes.size() != 2 ||
                    (view->encoding != Encoding::bf16 && view->encoding != Encoding::q4_k);
        })) {
        throw std::invalid_argument("invalid BF16 projection batch");
    }
    const auto columns = weights.front()->columns();
    const auto rows = projection_rows(weights, columns);
    if (!columns || !rows || inputs.size() % columns || !std::in_range<int>(columns) || !std::in_range<int>(rows) ||
            !std::in_range<unsigned>(inputs.size()) || !std::in_range<int>(inputs.size() / columns)) {
        throw std::invalid_argument("invalid BF16 batch shape");
    }
    const auto batch = inputs.size() / columns;
    auto & state = *state_;
    const CudaStreamGuard guard(state.stream);
    state.input.reserve(inputs.size_bytes());
    state.result.reserve(rows * batch * sizeof(float));
    state.host_input.reserve(inputs.size());
    state.host_result.reserve(rows * batch);
    std::ranges::copy(inputs, state.host_input.data());
    check(cudaMemcpyAsync(state.input.as<float>(), state.host_input.data(), inputs.size_bytes(), cudaMemcpyHostToDevice,
                state.stream), "upload CUDA projection batch");
    auto * result = state.result.as<float>();
    if (batch == 4 && weights.size() == 1 &&
            weights.front()->encoding == Encoding::q4_k) {
        const auto & matrix = state.resident(*weights.front());
        state.quantized_input.reserve(inputs.size() / 32 * sizeof(cuda_quant::InputGroup));
        const auto * packed = pack_input(state.input.as<float>(), inputs.size(), state.quantized_input, state.stream);
        constexpr auto count = cuda_experts::rows_per_block;
        cuda_experts::draft_four<<<(rows+count-1)/count, count*32, 0, state.stream>>>(matrix.data,
                columns, rows, matrix.row_bytes, state.tables.as<WeightTables>(), packed, result);
        check(cudaGetLastError(), "project packed draft streams");
    } else {
        state.enqueue_batch_input(state.input.as<float>(), columns, columns, batch, weights.front()->encoding == Encoding::bf16);
        for (const auto * view : weights) {
            const auto & matrix = state.resident(*view);
            state.tile_projection(matrix, batch, result, rows);
            result += matrix.rows;
        }
    }
    check(cudaMemcpyAsync(state.host_result.data(), state.result.as<float>(), rows * batch * sizeof(float),
                cudaMemcpyDeviceToHost, state.stream), "download CUDA projection batch");
    check(cudaStreamSynchronize(state.stream), "complete CUDA projection batch");
    return {state.host_result.data(), state.host_result.data() + rows * batch};
}

std::size_t RtxDevice::State::mix_output(const MixWeights & weights, std::size_t columns,
        std::span<const TensorView * const> routers) {
    const auto & [norm, down, up] = weights;
    constexpr auto streams = cuda_control::streams;
    if (norm.encoding != Encoding::f32 || norm.rows() != 1 || columns != norm.columns() ||
            columns % streams || down.columns() != columns || up.rows() != columns ||
            (down.rows() != up.columns() && down.rows() != up.columns() + streams)) {
        throw std::invalid_argument("invalid CUDA hyper-connection dimensions");
    }
    const auto width = columns / streams;
    std::size_t output_count = width + down.rows() - up.columns();
    if (routers.size() > 2) {
        throw std::invalid_argument("invalid CUDA router count");
    }
    for (std::size_t i = 0; i < routers.size(); ++i) {
        const auto & router = *routers[i];
        if (router.columns() != width || (i == 1 && router.rows() != 1)) {
            throw std::invalid_argument("invalid CUDA router shape");
        }
        output_count += router.rows();
    }
    mix_normalized.reserve(columns * sizeof(float));
    mix_hidden.reserve(down.rows() * sizeof(float));
    quantized_input.reserve(std::max(columns, up.columns()) / 32 * sizeof(cuda_quant::InputGroup));
    this->up.reserve(columns * sizeof(float));
    return output_count;
}

void RtxDevice::State::enqueue_batch_mix(const MixWeights & weights, const float * source, float * output,
        unsigned tokens, unsigned output_stride, std::span<const TensorView * const> routers) {
    const auto & [norm, down, up_view] = weights;
    const auto & down_weights = resident(down);
    const auto & up_weights = resident(up_view);
    const auto columns = down_weights.columns;
    const bool small = packed_tile(tokens);
    if ((small && (!uses_packed_input(down_weights) || !uses_packed_input(up_weights) ||
            columns % 128 || up_weights.columns % 32)) ||
            !supports_projection_batch(down_weights.encoding) || !supports_projection_batch(up_weights.encoding)) {
        for (unsigned i = 0; i < tokens; ++i) {
            enqueue_mix(weights, source + i * columns, output + i * output_stride, routers);
        }
        return;
    }
    constexpr auto threads = cuda_control::threads;
    constexpr auto streams = cuda_control::streams;
    const auto width = columns / streams;
    const auto inject = down_weights.rows - up_weights.columns;
    // Dense projections, both mixes and grouped reduction run consecutively
    // on one stream. Their temporary outputs share the same allocation.
    const auto elements = std::size_t(columns) * tokens;
    result.reserve(2 * elements * sizeof(float));
    mix_hidden.reserve(std::size_t(down_weights.rows) * tokens * sizeof(float));
    auto * normalized = result.as<float>();
    auto * hidden = mix_hidden.as<float>();
    auto * gates = normalized + elements;
    const auto * gain = reinterpret_cast<const float *>(resident(norm).data);
    if (small) {
        batch_input.reserve(tokens * (std::max(columns, up_weights.columns) / 32) * sizeof(cuda_quant::InputGroup));
        auto * groups = batch_input.as<cuda_quant::InputGroup>();
        cuda_control::normalize<4,true><<<dim3(streams*4,tokens),threads,0,stream>>>(
                source, gain, width, normalized, groups);
        tile_projection(down_weights, tokens, hidden, down_weights.rows);
        const unsigned blocks = (down_weights.rows + threads - 1) / threads;
        cuda_control::bottleneck<true,true><<<dim3(blocks,tokens),threads,0,stream>>>(
                hidden, up_weights.columns, inject, output + width, groups, output_stride);
        tile_projection(up_weights, tokens, gates, columns);
        cuda_control::combine<false,true><<<dim3((width+threads-1)/threads,tokens),threads,0,stream>>>(
                normalized, gates, width, output, nullptr, output_stride);
        auto * scores = output + width + inject;
        if (routers.size() == 2 && width == 2048 && routers[0]->rows() == 256 &&
                resident(*routers[0], true).encoding == Encoding::bf16 &&
                resident(*routers[1], true).encoding == Encoding::bf16) {
            const auto & routed = resident(*routers[0], true);
            const auto & shared = resident(*routers[1], true);
            router_pair<<<dim3(256/rows_per_block+1,tokens),rows_per_block*warp_width,0,stream>>>(
                    reinterpret_cast<const __nv_bfloat16 *>(routed.data),
                    reinterpret_cast<const __nv_bfloat16 *>(shared.data), output, scores, nullptr, nullptr, output_stride);
        } else {
            for (const auto * view : routers) {
                const auto & matrix = resident(*view, true);
                enqueue_batch_input(output, width, output_stride, tokens, matrix.encoding == Encoding::bf16);
                tile_projection(matrix, tokens, scores, output_stride);
                scores += matrix.rows;
            }
        }
        check(cudaGetLastError(), "mix verification streams and route experts");
        return;
    }
    cuda_control::normalize<1, true><<<dim3(streams, tokens), threads, 0, stream>>>(source, gain, width, normalized);
    check(cudaGetLastError(), "normalize CUDA hyperconnection tile");
    enqueue_batch_input(normalized, columns, columns, tokens, down_weights.encoding == Encoding::bf16);
    enqueue_batch_projection(down_weights, tokens, hidden, down_weights.rows);
    cuda_control::bottleneck<false, true><<<dim3((down_weights.rows + threads - 1) / threads, tokens), threads, 0, stream>>>(
            hidden, up_weights.columns, inject, output + width, nullptr, output_stride);
    check(cudaGetLastError(), "activate CUDA hyperconnection tile bottleneck");
    enqueue_batch_input(hidden, up_weights.columns, down_weights.rows, tokens, up_weights.encoding == Encoding::bf16);
    enqueue_batch_projection(up_weights, tokens, gates, columns);
    cuda_control::combine<false, true><<<dim3((width + threads - 1) / threads, tokens), threads, 0, stream>>>(
            normalized, gates, width, output, nullptr, output_stride);
    check(cudaGetLastError(), "combine CUDA hyperconnection tile");
    auto * scores = output + width + inject;
    for (const auto * view : routers) {
        const auto & router = resident(*view, true);
        if (supports_projection_batch(router.encoding)) {
            enqueue_batch_input(output, width, output_stride, tokens, router.encoding == Encoding::bf16);
            enqueue_batch_projection(router, tokens, scores, output_stride);
        } else {
            for (unsigned i = 0; i < tokens; ++i) {
                project(router, tables.as<WeightTables>(), output + i * output_stride, scores + i * output_stride, stream);
            }
        }
        scores += router.rows;
    }
}

const cuda_quant::InputGroup * RtxDevice::State::enqueue_mix(const MixWeights & weights, const float * source,
        float * output, std::span<const TensorView * const> routers, bool pack_output,
        bool * mapped, const float * validity, cuda_quant::InputGroup * destination,
        float * residual, const float * update, const float * injection, const float * attention_flags) {
    const auto & [norm, down, up] = weights;
    constexpr auto streams = cuda_control::streams;
    constexpr auto threads = cuda_control::threads;
    const auto & norm_weights = resident(norm);
    const auto & down_weights = resident(down);
    const auto & up_weights = resident(up);
    const auto width = unsigned(norm.columns() / streams);
    const auto inject = unsigned(down.rows() - up.columns());
    auto * normalized = mix_normalized.as<float>();
    auto * hidden = mix_hidden.as<float>();
    const auto * codebooks = tables.as<WeightTables>();
    auto * groups = quantized_input.as<cuda_quant::InputGroup>();
    const auto * gains = reinterpret_cast<const float *>(norm_weights.data);
    const cuda_quant::InputGroup * packed_normalized = nullptr;
    if (width == 2048) {
        auto * packed = uses_packed_input(down_weights) ? groups : nullptr;
        if (update)
            cuda_control::normalize_decode<true><<<streams, threads, 0, stream>>>(
                    source, gains, normalized, packed, residual, update, injection);
        else
            cuda_control::normalize_decode<false><<<streams, threads, 0, stream>>>(
                    source, gains, normalized, packed, nullptr, nullptr, nullptr);
        packed_normalized = packed;
    } else if (uses_packed_input(down_weights) && width % 32 == 0) {
        constexpr unsigned slices = 4;
        cuda_control::normalize<slices><<<streams * slices, threads, 0, stream>>>(source, gains, width, normalized, groups);
        packed_normalized = groups;
    } else {
        cuda_control::normalize<><<<streams, threads, 0, stream>>>(source, gains, width, normalized);
        if (uses_packed_input(down_weights)) {
            check(cudaGetLastError(), "normalize CUDA hyper-connection input");
            packed_normalized = pack_input(normalized, down_weights.columns, quantized_input, stream);
        }
    }
    check(cudaGetLastError(), "normalize CUDA hyper-connection input");
    project(down_weights, codebooks, normalized, hidden, stream, packed_normalized);
    const auto blocks = (down.rows() + threads - 1) / threads;
    const bool fused = width == 2048 && up_weights.columns == 256 &&
            up_weights.encoding == Encoding::q8_0 && !up_weights.arranged;
    if (uses_packed_input(up_weights)) {
        cuda_control::bottleneck<true><<<blocks, threads, 0, stream>>>(hidden, up_weights.columns, inject, output + width, groups);
        check(cudaGetLastError(), "activate and pack CUDA hyper-connection bottleneck");
        if (!fused) project(up_weights, codebooks, hidden, this->up.as<float>(), stream, groups);
    } else {
        cuda_control::bottleneck<false><<<blocks, threads, 0, stream>>>(hidden, up_weights.columns, inject, output + width, nullptr);
        check(cudaGetLastError(), "activate CUDA hyper-connection bottleneck");
        project(up_weights, codebooks, hidden, this->up.as<float>(), stream);
    }
    const auto mix_blocks = (width + threads - 1) / threads;
    cuda_quant::InputGroup * packed_mix = nullptr;
    if (pack_output && width % 32 == 0) {
        if (!destination) mix_packed.reserve(width / 32 * sizeof(cuda_quant::InputGroup));
        packed_mix = destination ? destination : mix_packed.as<cuda_quant::InputGroup>();
    }
    if (fused) {
        cuda_control::project_combine_q8<<<width / 32, 512, 0, stream>>>(
                up_weights.data, up_weights.row_bytes, groups, normalized, output, packed_mix);
    } else if (packed_mix) {
        cuda_control::combine<true><<<mix_blocks, threads, 0, stream>>>(normalized, this->up.as<float>(), width, output, packed_mix);
    } else {
        cuda_control::combine<false><<<mix_blocks, threads, 0, stream>>>(normalized, this->up.as<float>(), width, output);
    }
    check(cudaGetLastError(), "combine CUDA hyper-connection streams");
    auto * scores = output + width + inject;
    if (routers.size() == 2 && width == 2048 && routers[0]->rows() == 256) {
        const auto & routed = resident(*routers[0], true);
        const auto & shared = resident(*routers[1], true);
        if (routed.encoding == Encoding::bf16 && shared.encoding == Encoding::bf16) {
            float * host = nullptr;
            if (mapped && maps_host_memory && inject == cuda_control::streams) {
                host_routes.reserve(width + inject + 257 + width / cuda_control::threads + attention_prepare_blocks, true);
                host = host_routes.device_data();
                *mapped = host != nullptr;
            }
            router_pair<<<256 / rows_per_block + 1, rows_per_block * warp_width, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16 *>(routed.data),
                    reinterpret_cast<const __nv_bfloat16 *>(shared.data), output, scores, host, validity, 0, attention_flags);
            check(cudaGetLastError(), "project shared and routed expert scores");
            return packed_mix;
        }
    }
    for (const auto * router : routers) {
        const auto & matrix = resident(*router, true);
        const auto * packed_scores = packed_mix;
        if (!packed_scores && uses_packed_input(matrix)) {
            packed_scores = pack_input(output, matrix.columns, quantized_input, stream);
        }
        project(matrix, codebooks, output, scores, stream, packed_scores);
        scores += matrix.rows;
    }
    return packed_mix;
}

std::vector<float> RtxDevice::mix(const TensorView & norm, const TensorView & down, const TensorView & up,
        std::span<const float> input, std::span<const TensorView * const> routers) {
    auto & state = *state_;
    const CudaStreamGuard stream_guard(state.stream);
    const MixWeights weights{norm, down, up};
    const auto output_count = state.mix_output(weights, input.size(), routers);
    state.input.reserve(input.size_bytes());
    state.result.reserve(output_count * sizeof(float));
    state.host_input.reserve(input.size());
    state.host_result.reserve(output_count);
    std::ranges::copy(input, state.host_input.data());
    check(cudaMemcpyAsync(state.input.as<float>(), state.host_input.data(), input.size_bytes(), cudaMemcpyHostToDevice,
            state.stream), "upload CUDA hyper-connection input");
    state.enqueue_mix(weights, state.input.as<float>(), state.result.as<float>(), routers);
    check(cudaMemcpyAsync(state.host_result.data(), state.result.as<float>(), output_count * sizeof(float),
            cudaMemcpyDeviceToHost, state.stream), "download CUDA hyper-connection output");
    check(cudaStreamSynchronize(state.stream), "complete CUDA hyper-connection");
    return {state.host_result.data(), state.host_result.data() + output_count};
}

std::vector<float> RtxDevice::mix_from_recurrent(const MixWeights & weights, std::span<float> residual, bool retain_residual) {
    auto & state = *state_;
    const CudaStreamGuard guard(state.stream);
    if (state.residual_state != State::Residual::ready_on_device || state.pending_expert_values ||
            state.layer_width * cuda_control::streams != residual.size()) {
        throw std::logic_error("no recurrent CUDA residual for attention hyperconnection");
    }
    const auto output_count = state.mix_output(weights, residual.size(), {});
    if (retain_residual && output_count != state.layer_width + cuda_control::streams) {
        throw std::invalid_argument("sparse attention hyperconnection must provide injection weights");
    }
    auto & mixed = retain_residual ? state.layer_attention : state.result;
    mixed.reserve(output_count * sizeof(float));
    constexpr auto threads = cuda_control::threads;
    const auto host_prefix_count = retain_residual ? (state.layer_width + threads - 1) / threads : residual.size();
    state.host_result.reserve(host_prefix_count + output_count);
    auto * source = state.layer_residual.as<float>();
    auto * host_output = state.host_result.data() + host_prefix_count;
    state.enqueue_mix(weights, source, mixed.as<float>(), {});
    const auto * prefix = retain_residual ? state.layer_validity.as<float>() : source;
    check(cudaMemcpyAsync(state.host_result.data(), prefix, host_prefix_count * sizeof(float),
            cudaMemcpyDeviceToHost, state.stream), "download CUDA residual status for sparse attention");
    check(cudaMemcpyAsync(host_output, mixed.as<float>(), output_count * sizeof(float), cudaMemcpyDeviceToHost,
            state.stream), "download sparse attention hyperconnection output");
    check(cudaStreamSynchronize(state.stream), "complete sparse attention hyperconnection");
    state.chained_experts.clear();
    const auto invalid = std::any_of(state.host_result.data(), host_output,
            [&](float value) { return retain_residual ? value != 0 : !std::isfinite(value); });
    if (invalid) {
        throw std::runtime_error("nonfinite CUDA recurrent residual before sparse attention");
    }
    state.residual_state = retain_residual ? State::Residual::sparse_ready : State::Residual::host;
    if (!retain_residual) {
        std::copy_n(state.host_result.data(), residual.size(), residual.data());
    }
    return {host_output, host_output + output_count};
}

std::pair<std::size_t, std::size_t> RtxDevice::State::enqueue_sparse_inputs(const MixWeights & mix, std::span<const float> residual,
        std::span<const TensorView * const> weights, bool input_on_device) {
    constexpr auto streams = cuda_control::streams;
    const auto width = residual.size() / streams;
    const auto source = input_on_device ? State::Residual::ready_on_device : State::Residual::host;
    if (residual_state != source || pending_expert_values || (input_on_device && layer_width != width)) {
        throw std::logic_error("invalid CUDA sparse attention input handoff");
    }
    const auto mixed_count = mix_output(mix, residual.size(), {});
    if (mixed_count != width + streams || weights.empty() || width % 32) {
        throw std::invalid_argument("invalid CUDA sparse attention input shape");
    }
    const auto rows = projection_rows(weights, width);
    const auto validity_count = input_on_device ? (width + cuda_control::threads - 1) / cuda_control::threads : 0;
    layer_residual.reserve(residual.size_bytes());
    layer_attention.reserve(mixed_count * sizeof(float));
    result.reserve(rows * sizeof(float));
    auto * stream_values = layer_residual.as<float>();
    if (!input_on_device) {
        host_input.reserve(residual.size());
        std::ranges::copy(residual, host_input.data());
        check(cudaMemcpyAsync(stream_values, host_input.data(), residual.size_bytes(), cudaMemcpyHostToDevice,
                stream), "upload CUDA sparse attention residual");
    }
    auto * mixed = layer_attention.as<float>();
    const auto * packed = enqueue_mix(mix, stream_values, mixed, {}, true);
    enqueue_projections(weights, mixed, result.as<float>(), packed);
    layer_width = width;
    residual_state = Residual::sparse_ready;
    return {rows, validity_count};
}

std::vector<std::vector<float>> RtxDevice::sparse_inputs(const MixWeights & mix, std::span<const float> residual,
        std::span<const TensorView * const> weights, bool input_on_device) {
    auto & state = *state_;
    const CudaStreamGuard guard(state.stream);
    const auto [rows, validity_count] = state.enqueue_sparse_inputs(mix, residual, weights, input_on_device);
    state.host_result.reserve(rows + validity_count);
    auto * host = state.host_result.data();
    check(cudaMemcpyAsync(host, state.result.as<float>(), rows * sizeof(float), cudaMemcpyDeviceToHost, state.stream),
            "download CUDA sparse attention input projections");
    if (input_on_device) {
        check(cudaMemcpyAsync(host + rows, state.layer_validity.as<float>(), validity_count * sizeof(float),
                cudaMemcpyDeviceToHost, state.stream), "download CUDA sparse attention residual validity");
    }
    check(cudaStreamSynchronize(state.stream), "complete CUDA sparse attention input projections");
    state.chained_experts.clear();
    if (std::any_of(host + rows, host + rows + validity_count, [](float invalid) { return invalid != 0; })) {
        throw std::runtime_error("nonfinite CUDA recurrent residual before sparse attention");
    }
    return projection_output(weights, host);
}

SparseDeviceInput RtxDevice::sparse_inputs_device(const MixWeights & mix, std::span<const float> residual,
        std::span<const TensorView * const> weights, std::span<const TensorView * const> gains, bool input_on_device) {
    constexpr unsigned heads = attention_query_heads, head = attention_head_width;
    constexpr std::array projection_sizes{2 * heads * head, 2 * head, 2 * head, 4u * 128, 128u};
    constexpr std::array gain_sizes{head, head, 128u, 128u};
    if (weights.size() != projection_sizes.size() || gains.size() != gain_sizes.size()) {
        throw std::invalid_argument("invalid CUDA packed attention tensor count");
    }
    for (std::size_t i = 0; i < weights.size(); ++i) {
        if (weights[i]->rows() != projection_sizes[i]) {
            throw std::invalid_argument("invalid CUDA packed attention projection shape");
        }
    }
    auto & state = *state_;
    const CudaStreamGuard guard(state.stream);
    std::array<const float *, gain_sizes.size()> device_gains;
    for (std::size_t i = 0; i < gains.size(); ++i) {
        if (gains[i]->encoding != Encoding::f32 || gains[i]->columns() != gain_sizes[i] || gains[i]->rows() != 1) {
            throw std::invalid_argument("invalid CUDA packed attention normalization tensor");
        }
        device_gains[i] = reinterpret_cast<const float *>(state.resident(*gains[i]).data);
    }
    const auto [rows, validity_count] = state.enqueue_sparse_inputs(mix, residual, weights, input_on_device);
    const auto * query = state.result.as<float>();
    const auto * key = query + projection_sizes[0];
    const auto * value = key + projection_sizes[1];
    const auto * index_query = value + projection_sizes[2];
    const auto * index_key = index_query + projection_sizes[3];
    return {query, key, value, index_query, index_key, device_gains[0], device_gains[1], device_gains[2], device_gains[3],
        validity_count ? state.layer_validity.as<float>() : nullptr, validity_count};
}

void RtxDevice::rank_heads(const MixWeights & head, const TensorView & vocabulary, std::span<const float> residuals,
        unsigned positions, std::span<RankedToken> candidates, std::span<const unsigned> shortlist) {
    if (candidates.empty()) throw std::invalid_argument("missing candidate output");
    greedy_head(head, vocabulary, residuals, false, candidates, positions, shortlist);
}

std::uint32_t RtxDevice::greedy_head(const MixWeights & head, const TensorView & vocabulary,
        std::span<const float> residual, bool input_on_device, std::span<RankedToken> candidates, unsigned positions,
        std::span<const unsigned> shortlist) {
    auto & state = *state_;
    const CudaStreamGuard guard(state.stream);
    if (!positions || positions > max_agents || residual.size() % positions || candidates.size() % positions ||
            (positions > 1 && (input_on_device || candidates.empty()))) {
        throw std::invalid_argument("invalid verification head shape");
    }
    const auto wide = residual.size() / positions;
    const auto width = state.mix_output(head, wide, {});
    if (vocabulary.columns() != width || vocabulary.rows() == 0 || vocabulary.rows() > std::numeric_limits<int>::max() ||
            head.down.rows() != head.up.columns() || vocabulary.axes.size() != 2) {
        throw std::invalid_argument("invalid CUDA vocabulary projection dimensions");
    }
    const auto source = input_on_device ? State::Residual::ready_on_device : State::Residual::host;
    if (state.residual_state != source || state.pending_expert_values || (input_on_device && state.layer_width != width)) {
        throw std::logic_error("invalid CUDA greedy head residual handoff");
    }
    // Same 2048-column Q6 dot and lane reduction as QKV. Convert once
    // on a fresh resident only. Raw residents and odd tails stay raw.
    const auto & weights = state.resident(vocabulary, false, false, true);
    if (weights.arranged && weights.encoding != Encoding::q6_k)
        throw std::invalid_argument("invalid arranged vocabulary format");
    const auto count = shortlist.empty() ? weights.rows : unsigned(shortlist.size());
    const unsigned * ids = nullptr;
    if (!shortlist.empty()) {
        if (positions != 1 || candidates.empty() || input_on_device || count < candidates.size() ||
                count > weights.rows || shortlist.back() >= weights.rows ||
                std::adjacent_find(shortlist.begin(), shortlist.end(), std::greater_equal<>()) != shortlist.end())
            throw std::invalid_argument("invalid draft vocabulary shortlist");
        state.head_ids.reserve(shortlist.size_bytes());
        check(cudaMemcpyAsync(state.head_ids.as<unsigned>(), shortlist.data(), shortlist.size_bytes(),
                cudaMemcpyHostToDevice, state.stream), "upload CUDA draft vocabulary IDs");
        ids = state.head_ids.as<unsigned>();
    }
    constexpr auto blocks = cuda_control::logit_blocks;
    state.head_hidden.reserve(width * sizeof(float));
    state.result.reserve(positions * count * (candidates.empty() ? sizeof(float) : sizeof(std::uint64_t)));
    state.head_partial.reserve(blocks * sizeof(cuda_control::BestLogit));
    state.head_token.reserve(sizeof(unsigned));
    auto * input = state.layer_residual.as<float>();
    const float * validity = nullptr;
    unsigned validity_count = 0;
    if (input_on_device) {
        validity = state.layer_validity.as<float>();
        validity_count = (width + cuda_control::threads - 1) / cuda_control::threads;
    } else {
        state.input.reserve(residual.size_bytes());
        state.host_input.reserve(residual.size());
        std::ranges::copy(residual, state.host_input.data());
        input = state.input.as<float>();
        check(cudaMemcpyAsync(input, state.host_input.data(), residual.size_bytes(), cudaMemcpyHostToDevice,
                state.stream), "upload CUDA output hyperconnection input");
    }
    auto * hidden = state.head_hidden.as<float>();
    auto * scores = state.result.as<float>();
    auto * partial = state.head_partial.as<cuda_control::BestLogit>();
    const cuda_quant::InputGroup * quantized;
    if (positions == 1) {
        quantized = state.enqueue_mix(head, input, hidden, {}, uses_packed_input(weights));
    } else {
        state.mix_packed.reserve(positions * (width / 32) * sizeof(cuda_quant::InputGroup));
        auto * packed = state.mix_packed.as<cuda_quant::InputGroup>();
        for (unsigned t = 0; t < positions; ++t) {
            state.enqueue_mix(head, input + t * wide, hidden, {}, true, nullptr, nullptr, packed + t * (width / 32));
        }
        quantized = packed;
    }
    if (!candidates.empty()) {
        if (weights.encoding != Encoding::q6_k || candidates.size() / positions > weights.rows || width % 32 || validity_count > weights.rows) {
            throw std::invalid_argument("invalid CUDA top-k vocabulary projection");
        }
        // Reuse the expert workspace once the last residual has been consumed.
        const unsigned k = candidates.size() / positions;
        state.head_partial.reserve(candidates.size_bytes());
        auto * keys = state.result.as<std::uint64_t>();
        auto * selected = state.head_partial.as<std::uint64_t>();
        if (state.topk_count != count || state.topk_k != k) {
            std::size_t required = 0;
            rtx_top_keys(nullptr, required, keys, selected, count, k, state.stream);
            state.topk_bytes = required;
            state.topk_count = count;
            state.topk_k = k;
        }
        auto bytes = state.topk_bytes;
        state.expert_batch.reserve(std::max<std::size_t>(bytes, 1));
        constexpr auto rows = cuda_quant::q6_threads / cuda_quant::q6_row_lanes;
        const auto rank = [&]<unsigned N, bool aligned>() {
            cuda_quant::project_q6_pairs<true,N,aligned><<<(count + rows - 1) / rows, cuda_quant::q6_threads, 0, state.stream>>>(
                weights.data, weights.columns, count, weights.row_bytes, quantized, nullptr, keys,
                validity, validity_count, 0, ids);
        };
        const auto launch = [&]<unsigned N>() {
            if (weights.arranged) rank.template operator()<N, true>();
            else rank.template operator()<N, false>();
        };
        if (positions == 4) launch.template operator()<4>();
        else if (positions == 3) launch.template operator()<3>();
        else if (positions == 2) launch.template operator()<2>();
        else launch.template operator()<1>();
        check(cudaGetLastError(), "rank CUDA vocabulary logits");
        for (unsigned t = 0; t < positions; ++t) {
            rtx_top_keys(state.expert_batch.as<void>(), bytes, keys + t * count, selected + t * k, count, k, state.stream);
        }
        state.ranked_host.reserve(2 * candidates.size());
        std::span ranked(reinterpret_cast<std::uint64_t *>(state.ranked_host.data()), candidates.size());
        check(cudaMemcpyAsync(ranked.data(), selected, ranked.size() * sizeof(std::uint64_t), cudaMemcpyDeviceToHost,
                state.stream), "download CUDA top-k tokens");
        check(cudaStreamSynchronize(state.stream), "complete CUDA top-k head");
        state.residual_state = State::Residual::host;
        state.chained_experts.clear();
        for (unsigned t = 0; t < positions; ++t) {
            auto part = std::span(ranked).subspan(t * k, k);
            std::ranges::sort(part, std::greater{});
            if (part.front() == ~std::uint64_t{0}) throw std::runtime_error("nonfinite values in CUDA top-k head");
        }
        for (unsigned i = 0; i < ranked.size(); ++i) {
            const auto key = unsigned(ranked[i] >> 32);
            const unsigned bits = key & 0x80000000u ? key ^ 0x80000000u : ~key;
            candidates[i] = {~unsigned(ranked[i]), std::bit_cast<float>(bits)};
        }
        return candidates.front().id;
    }
    project(weights, state.tables.as<WeightTables>(), hidden, scores, state.stream, quantized);
    cuda_control::best_logits<<<blocks, cuda_control::threads, 0, state.stream>>>(scores, weights.rows, partial);
    cuda_control::best_token<<<1, blocks, 0, state.stream>>>(partial, state.head_token.as<unsigned>(), validity,
            validity_count);
    check(cudaGetLastError(), "select CUDA greedy token");
    unsigned token = 0;
    check(cudaMemcpyAsync(&token, state.head_token.as<unsigned>(), sizeof(token), cudaMemcpyDeviceToHost,
            state.stream), "download CUDA greedy token");
    check(cudaStreamSynchronize(state.stream), "complete CUDA greedy head");
    if (input_on_device) {
        state.residual_state = State::Residual::host;
        state.chained_experts.clear();
    }
    if (token >= weights.rows) {
        throw std::runtime_error("nonfinite values in CUDA greedy head");
    }
    return token;
}

RtxDevice::History RtxDevice::make_recurrence() { return std::make_shared<Recurrence>(state_->stream); }

std::size_t RtxDevice::recurrence_bytes() {
    using namespace cuda_recurrent;
    return sizeof(std::pair<const unsigned, Recurrence::Checkpoint>) +
            (value_channels * width + ring * channels) * sizeof(float);
}

std::size_t RtxDevice::compress_recurrence(const History & history, unsigned slot) {
    auto & cp = history->checkpoints.at(slot);
    if (!cp.values) return 0;
    const auto bytes = recurrence_bytes() - sizeof(std::pair<const unsigned, Recurrence::Checkpoint>);
    std::vector<std::uint8_t> buffer(ZSTD_compressBound(bytes));
    const auto n = ZSTD_compress(buffer.data(), buffer.size(), cp.values.get(), bytes, 1);
    if (ZSTD_isError(n) || n >= bytes) return 0;
    std::vector<std::uint8_t> packed(buffer.begin(), buffer.begin() + n);
    if (packed.capacity() >= bytes) return 0;
    cp.compressed.swap(packed);
    cp.values.reset();
    return bytes - cp.compressed.capacity();
}

void RtxDevice::save_recurrence(const History & history, unsigned slot) {
    auto & cp = history->checkpoints[slot];
    if (!cp.compressed.empty()) std::vector<std::uint8_t>().swap(cp.compressed);
    cp.position = history->position;
    history->transfer(slot, false);
}

void RtxDevice::restore_recurrence(const History & history, unsigned slot) {
    history->position = history->checkpoints.at(slot).position;
    history->transfer(slot, true);
}

void RtxDevice::drop_recurrence(const History & history, unsigned slot) {
    history->checkpoints.erase(slot);
}

// The scalar head reads layer_residual and projects into separate scratch.
// Capture it before the next step can overwrite that shared device buffer.
void RtxDevice::stage_head_residual(unsigned agent) {
    const auto bytes = cuda_control::streams * state_->layer_width * sizeof(float);
    auto & slot = state_->endpoint.at(agent);
    slot.reserve(bytes);
    check(cudaMemcpyAsync(slot.as<float>(), state_->layer_residual.as<float>(), bytes,
            cudaMemcpyDeviceToDevice, state_->stream), "stage agent endpoint");
}

void RtxDevice::copy_head_residual(std::span<float> output, unsigned agent) {
    if (output.size() != cuda_control::streams * state_->layer_width)
        throw std::logic_error("invalid checkpoint residual size");
    auto & slot = agent == max_agents ? state_->layer_residual : state_->endpoint.at(agent);
    check(cudaMemcpyAsync(output.data(), slot.as<float>(), output.size_bytes(), cudaMemcpyDeviceToHost,
            state_->stream), "checkpoint head residual");
    check(cudaStreamSynchronize(state_->stream), "complete agent endpoint");
}

void RtxDevice::reset_recurrence(const History & history) {
    // Both scalar and batched first steps zero delta and ignore all old taps
    // at position zero. Retain the lazily allocated state across requests.
    history->position = 0;
    history->active = 0;
    history->snapshots = false;
}

void RtxDevice::prepare_verification(const History & history) {
    constexpr auto bytes = cuda_recurrent::value_channels * cuda_recurrent::width * sizeof(float);
    for (auto & plane : history->planes) plane.reserve(bytes);
    history->snapshots = true;
}

void RtxDevice::commit_verification(const History & history, unsigned positions, unsigned keep) {
    if (!history->snapshots || !keep || keep > positions || positions > 3 || history->position < positions)
        throw std::logic_error("invalid verification prefix");
    history->active = (history->active + keep - 1) % 3;
    history->position -= positions - keep;
}

namespace {
void validate_recurrent(const RtxDevice::History & history, const RecurrentWeights & weights, std::size_t columns) {
    using namespace cuda_recurrent;
    constexpr auto packed_channels = channels + value_channels;
    constexpr auto control_channels = 2 * value_heads;
    const auto plain = [](const TensorView & view, std::size_t columns, std::size_t rows) {
        return view.encoding == Encoding::f32 && view.columns() == columns && view.rows() == rows;
    };
    if (!history || columns != weights.qkv_gate.columns() || columns != weights.beta_alpha.columns() ||
            weights.qkv_gate.rows() != packed_channels || weights.beta_alpha.rows() != control_channels ||
            weights.output.columns() != value_channels || weights.output.rows() != columns ||
            !plain(weights.convolution, taps, channels) || !plain(weights.decay, value_heads, 1) ||
            !plain(weights.bias, value_heads, 1) || !plain(weights.norm, width, 1)) {
        throw std::invalid_argument("invalid CUDA recurrent layer dimensions");
    }
}
}

void RtxDevice::State::enqueue_recurrent(const History & history, const RecurrentWeights & weights,
        std::size_t columns, const float * source, float * output, const cuda_quant::InputGroup * packed_source) {
    using namespace cuda_recurrent;
    constexpr auto packed_channels = channels + value_channels;
    constexpr auto control_channels = 2 * value_heads;
    validate_recurrent(history, weights, columns);
    const auto & qkv_gate = resident(weights.qkv_gate, false, true);
    const auto & beta_alpha = resident(weights.beta_alpha);
    const auto & out = resident(weights.output, false, true);
    const auto float_weights = [&](const TensorView & view) {
        return reinterpret_cast<const float *>(resident(view).data);
    };
    const auto * coefficients = float_weights(weights.convolution);
    const auto * a = float_weights(weights.decay);
    const auto * bias = float_weights(weights.bias);
    const auto * gain = float_weights(weights.norm);
    history->convolution.reserve(ring * channels * sizeof(float));
    constexpr auto state_bytes = value_channels * width * sizeof(float);
    history->plane().reserve(state_bytes);
    recurrent_scratch.reserve((packed_channels + control_channels + channels + value_channels) * sizeof(float));
    quantized_input.reserve(std::max<std::size_t>(columns, value_channels) / 32 * sizeof(cuda_quant::InputGroup));
    auto * packed = recurrent_scratch.as<float>();
    auto * beta_decay = packed + packed_channels;
    auto * filtered = beta_decay + control_channels;
    auto * values = filtered + channels;
    auto * memory = history->plane().as<float>();
    if (history->position == 0) {
        check(cudaMemsetAsync(memory, 0, state_bytes, stream), "initialize CUDA recurrent state");
    }
    const auto * codebooks = tables.as<WeightTables>();
    const auto * quantized = packed_source ? packed_source : pack_input(source, columns, quantized_input, stream);
    project(qkv_gate, codebooks, source, packed, stream, quantized);
    auto * convolution_history = history->convolution.as<float>();
    if (beta_alpha.encoding == Encoding::q8_0) {
        constexpr auto blocks = channels / width + control_channels / control_rows_per_block;
        prepare_delta<true><<<blocks, width, 0, stream>>>(packed, coefficients, history->position, convolution_history,
                filtered, beta_decay, a, bias, beta_alpha.data, beta_alpha.columns, beta_alpha.row_bytes, quantized);
    } else {
        project(beta_alpha, codebooks, source, beta_decay, stream, quantized);
        prepare_delta<false><<<channels / width + 1, width, 0, stream>>>(packed, coefficients, history->position,
                convolution_history, filtered, beta_decay, a, bias);
    }
    check(cudaGetLastError(), "prepare CUDA recurrent convolution, controls, and normalized keys and queries");
    delta<><<<value_channels / 4, 128, 0, stream>>>(filtered, beta_decay, memory, values);
    check(cudaGetLastError(), "advance CUDA recurrent delta state");
    auto * packed_output = quantized_input.as<cuda_quant::InputGroup>();
    if (uses_packed_input(out)) {
        normalize_gate<true><<<value_heads, width, 0, stream>>>(values, gain, packed + channels, packed_output);
    } else {
        normalize_gate<false><<<value_heads, width, 0, stream>>>(values, gain, packed + channels);
    }
    check(cudaGetLastError(), "normalize and gate CUDA recurrent output");
    project(out, codebooks, values, output, stream, packed_output);
}

std::vector<float> RtxDevice::recurrent(const History & history, const RecurrentWeights & weights,
        std::span<const float> input) {
    auto & state = *state_;
    const CudaStreamGuard stream_guard(state.stream);
    state.input.reserve(input.size_bytes());
    state.result.reserve(input.size_bytes());
    state.host_input.reserve(input.size());
    state.host_result.reserve(input.size());
    std::ranges::copy(input, state.host_input.data());
    auto * device_input = state.input.as<float>();
    auto * device_output = state.result.as<float>();
    check(cudaMemcpyAsync(device_input, state.host_input.data(), input.size_bytes(), cudaMemcpyHostToDevice, state.stream),
            "upload CUDA recurrent input");
    state.enqueue_recurrent(history, weights, input.size(), device_input, device_output);
    check(cudaMemcpyAsync(state.host_result.data(), device_output, input.size_bytes(), cudaMemcpyDeviceToHost, state.stream),
            "download CUDA recurrent output");
    check(cudaStreamSynchronize(state.stream), "complete CUDA recurrent layer");
    ++history->position;
    return {state.host_result.data(), state.host_result.data() + input.size()};
}

std::vector<float> RtxDevice::recurrent_layer(const History & history, const RecurrentWeights & recurrent,
        const MixWeights & attention, const MixWeights & ffn, std::span<float> residual,
        std::span<const TensorView * const> routers, RecurrentPlacement placement) {
    const auto result = recurrent_layer_view(history, recurrent, attention, ffn, residual, routers, placement);
    return {result.begin(), result.end()};
}

std::span<const float> RtxDevice::recurrent_layer_view(const History & history, const RecurrentWeights & recurrent,
        const MixWeights & attention, const MixWeights & ffn, std::span<float> residual,
        std::span<const TensorView * const> routers, RecurrentPlacement placement) {
    auto & state = *state_;
    const CudaStreamGuard guard(state.stream);
    constexpr auto streams = cuda_control::streams;
    constexpr auto threads = cuda_control::threads;
    const auto width = residual.size() / streams;
    const auto source = placement.input_on_device ? State::Residual::ready_on_device : State::Residual::host;
    if (state.residual_state != source || state.pending_expert_values ||
            (placement.input_on_device && state.layer_width != width)) {
        throw std::logic_error("invalid CUDA recurrent residual handoff");
    }
    const auto attention_count = state.mix_output(attention, residual.size(), {});
    const auto ffn_count = state.mix_output(ffn, residual.size(), routers);
    if (attention_count != width + streams || ffn.down.rows() != ffn.up.columns() + streams) {
        throw std::invalid_argument("recurrent layer hyperconnections must provide injection weights");
    }
    const auto host_residual_count = placement.keep_on_device ? 0 : residual.size();
    const auto result_count = host_residual_count + ffn_count;
    const auto validity_count = (width + threads - 1) / threads;
    state.layer_residual.reserve(residual.size_bytes());
    state.layer_mixed.reserve(ffn_count * sizeof(float));
    state.layer_attention.reserve(attention_count * sizeof(float));
    state.layer_recurrent.reserve(width * sizeof(float));
    if (placement.keep_on_device) {
        state.reserve_expert_handoff(width);
    }
    auto * stream_values = state.layer_residual.as<float>();
    auto * mixed_attention = state.layer_attention.as<float>();
    auto * attended = state.layer_recurrent.as<float>();
    if (!placement.input_on_device) {
        state.host_input.reserve(residual.size());
        std::ranges::copy(residual, state.host_input.data());
        check(cudaMemcpyAsync(stream_values, state.host_input.data(), residual.size_bytes(), cudaMemcpyHostToDevice,
                state.stream), "upload CUDA layer residual");
    }
    const auto * packed_attention = state.enqueue_mix(attention, stream_values, mixed_attention, {}, true);
    state.enqueue_recurrent(history, recurrent, width, mixed_attention, attended, packed_attention);
    if (width != 2048) {
        cuda_control::distribute<><<<(residual.size() + threads - 1) / threads, threads, 0, state.stream>>>(
                stream_values, attended, mixed_attention + width, width);
        check(cudaGetLastError(), "apply CUDA recurrent residual");
    }
    bool mapped = false;
    state.enqueue_mix(ffn, stream_values, state.layer_mixed.as<float>(), routers, placement.keep_on_device,
            placement.keep_on_device ? &mapped : nullptr, placement.input_on_device ? state.layer_validity.as<float>() : nullptr,
            nullptr, stream_values, width == 2048 ? attended : nullptr, mixed_attention + width);
    if (!mapped) state.host_result.reserve(result_count + (placement.input_on_device ? validity_count : 0));
    if (!placement.keep_on_device) {
        check(cudaMemcpyAsync(state.host_result.data(), stream_values, residual.size_bytes(), cudaMemcpyDeviceToHost,
                state.stream), "download CUDA layer residual");
    }
    auto * host = mapped ? state.host_routes.data() : state.host_result.data();
    if (!mapped) {
        check(cudaMemcpyAsync(host + host_residual_count, state.layer_mixed.as<float>(),
                ffn_count * sizeof(float), cudaMemcpyDeviceToHost, state.stream), "download CUDA expert inputs");
    }
    auto * host_validity = host + result_count;
    if (placement.input_on_device && !mapped) {
        check(cudaMemcpyAsync(host_validity, state.layer_validity.as<float>(), validity_count * sizeof(float),
                cudaMemcpyDeviceToHost, state.stream), "check CUDA residual validity");
    }
    if (placement.before_routes) placement.before_routes();
    check(cudaStreamSynchronize(state.stream), "complete CUDA layer before expert routing");
    if (placement.input_on_device && std::any_of(host_validity, host_validity + validity_count,
            [](float invalid) { return invalid != 0; })) {
        throw std::runtime_error("nonfinite CUDA recurrent residual before next recurrent layer");
    }
    ++history->position;
    state.chained_experts.clear();
    state.layer_width = width;
    state.residual_state = placement.keep_on_device ? State::Residual::waiting_for_experts : State::Residual::host;
    std::copy_n(host, host_residual_count, residual.data());
    return {host + host_residual_count, host + result_count};
}

bool RtxDevice::has_prompt() const { return state_->prompt_tokens != 0; }

void RtxDevice::release_prompt_buffers() {
    auto & s = *state_;
    if (s.prompt_tokens || s.pending_expert_values || s.residual_state != State::Residual::host) {
        throw std::logic_error("cannot release active prompt buffers");
    }
    // Preserve decode-sized allocations across short appends. Large prompt
    // tiles still give back their space before the vocabulary projection.
    constexpr std::size_t keep = 128 * 1024;
    bool drained = false;
    for (auto * buffer : s.prompt_buffers()) {
        if (buffer->capacity() <= keep) continue;
        if (!drained) check(cudaStreamSynchronize(s.stream), "complete prompt workspace use");
        drained = true;
        buffer->reset();
    }
}

void RtxDevice::upload_prompt(std::span<const float> residuals) {
    auto & state = *state_;
    const CudaStreamGuard guard(state.stream);
    constexpr unsigned wide = 2048 * cuda_control::streams;
    if (residuals.empty() || residuals.size() % wide || residuals.size() / wide > prompt_capacity ||
            state.prompt_tokens || state.residual_state != State::Residual::host || state.pending_expert_values) {
        throw std::invalid_argument("invalid retained prompt size or state");
    }
    state.layer_residual.reserve(residuals.size_bytes());
    state.prompt_invalid.reserve(sizeof(unsigned));
    check(cudaMemsetAsync(state.prompt_invalid.as<unsigned>(), 0, sizeof(unsigned), state.stream), "clear prompt status");
    check(cudaMemcpyAsync(state.layer_residual.as<float>(), residuals.data(), residuals.size_bytes(),
            cudaMemcpyHostToDevice, state.stream), "upload retained prompt");
    state.prompt_tokens = residuals.size() / wide;
    state.prompt_offset = 0;
}

void RtxDevice::finish_prompt(std::span<float> output) {
    auto & state = *state_;
    const CudaStreamGuard guard(state.stream);
    const auto wide = 2048 * cuda_control::streams;
    const auto size = state.prompt_tokens * wide;
    if (!state.prompt_tokens || state.prompt_offset || (output.size() != wide && output.size() != size)) {
        throw std::logic_error("incomplete retained prompt");
    }
    unsigned invalid;
    check(cudaMemcpyAsync(&invalid, state.prompt_invalid.as<unsigned>(), sizeof(unsigned),
            cudaMemcpyDeviceToHost, state.stream), "download prompt status");
    check(cudaMemcpyAsync(output.data(), state.layer_residual.as<float>() + (size - output.size()),
            output.size_bytes(), cudaMemcpyDeviceToHost, state.stream), "download retained prompt");
    check(cudaStreamSynchronize(state.stream), "complete retained prompt");
    state.prompt_tokens = 0;
    state.chained_experts.clear();
    if (invalid) {
        throw std::runtime_error("nonfinite retained prompt activation");
    }
}

float * RtxDevice::State::begin_tile(std::span<const float> residuals, unsigned tokens, unsigned stride) {
    if (prompt_tokens) {
        if (tokens > prompt_tokens - prompt_offset || residuals.size() != tokens * 8192 ||
                stride <= 2052 || (prompt_offset && prompt_stride != stride)) {
            throw std::invalid_argument("invalid retained prompt tile");
        }
        prompt_stride = stride;
        layer_mixed.reserve(prompt_tokens * stride * sizeof(float));
        if (stride != 2052 + 256 && stride != 2052 + 257) {
            throw std::invalid_argument("expected 256 routed experts");
        }
        prompt_scores.reserve(prompt_tokens * (compact_router_width + 1) * sizeof(float));
        return layer_residual.as<float>() + prompt_offset * 8192;
    }
    layer_residual.reserve(residuals.size_bytes());
    layer_mixed.reserve(tokens * stride * sizeof(float));
    host_input.reserve(residuals.size());
    std::ranges::copy(residuals, host_input.data());
    auto * residual = layer_residual.as<float>();
    check(cudaMemcpyAsync(residual, host_input.data(), residuals.size_bytes(), cudaMemcpyHostToDevice, stream),
            "upload tile residuals");
    return residual;
}

namespace {
// Select before downloading, keeping the original logits for CPU softmax.
// Resolve ties by lowest expert ID, including the two representations of zero.
__global__ void collect_scores(const float * routes, unsigned stride, const float * flags, unsigned * invalid,
        float * scores, unsigned tokens) {
    const unsigned row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32;
    if (row >= tokens) {
        return;
    }
    const auto * logits = routes + row * stride + 2052;
    const bool shared = stride == 2052 + 257;
    auto * out = scores + row * (compact_router_width + shared);
    bool bad = flags && lane < attention_prepare_blocks && flags[row * attention_prepare_blocks + lane] != 0;
    if (shared && lane == 0) {
        out[compact_router_width] = logits[256];
        bad |= !isfinite(logits[256]);
    }
    unsigned keys[8];
    #pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        const float value = logits[lane + 32 * i];
        bad |= !isfinite(value);
        const unsigned bits = value == 0 ? 0 : __float_as_uint(value);
        keys[i] = bits >> 31 ? ~bits : bits ^ 0x80000000u;
    }
    if (__any_sync(0xffffffff, bad) && lane == 0) {
        atomicExch(invalid, 1u);
    }
    for (unsigned rank = 0; rank < routed_experts; ++rank) {
        unsigned best = 0;
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            best = max(best, keys[i]);
        }
        best = __reduce_max_sync(0xffffffff, best);
        unsigned index = 256;
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            if (keys[i] == best) {
                index = min(index, lane + 32 * i);
            }
        }
        const unsigned id = __reduce_min_sync(0xffffffff, index);
        if (lane == id % 32) {
            out[rank] = logits[id];
            out[routed_experts + rank] = float(id);
        }
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            if (id == lane + 32 * i) {
                keys[i] = 0;
            }
        }
    }
}
}

std::vector<float> RtxDevice::State::finish_tile(std::span<float> residuals, unsigned tokens, unsigned stride,
        const float * flags) {
    auto * routes = layer_mixed.as<float>() + prompt_offset * stride;
    if (prompt_tokens > max_agents) {
        const auto columns = compact_router_width + (stride == 2052 + 257);
        auto * scores = prompt_scores.as<float>();
        collect_scores<<<(tokens + 7) / 8, 256, 0, stream>>>(routes, stride, flags, prompt_invalid.as<unsigned>(),
                scores + prompt_offset * columns, tokens);
        check(cudaGetLastError(), "collect prompt scores");
        prompt_offset += tokens;
        if (prompt_offset < prompt_tokens) {
            return {};
        }
        const auto count = prompt_tokens * columns;
        host_result.reserve(count);
        check(cudaMemcpyAsync(host_result.data(), scores, count * sizeof(float), cudaMemcpyDeviceToHost, stream),
                "download prompt routing logits");
        check(cudaStreamSynchronize(stream), "complete prompt routing");
        return {host_result.data(), host_result.data() + count};
    }
    const auto validity = flags ? tokens * attention_prepare_blocks : 0;
    const auto host_residuals = prompt_tokens ? 0 : residuals.size();
    host_result.reserve(host_residuals + stride * tokens + validity);
    auto * host = host_result.data();
    auto * host_routes = host + host_residuals;
    auto * host_flags = host_routes + stride * tokens;
    if (!prompt_tokens) check(cudaMemcpyAsync(host, layer_residual.as<float>(), residuals.size_bytes(), cudaMemcpyDeviceToHost, stream),
            "download tile residuals");
    check(cudaMemcpyAsync(host_routes, routes, stride * tokens * sizeof(float), cudaMemcpyDeviceToHost, stream),
            "download tile expert inputs");
    if (flags) {
        check(cudaMemcpyAsync(host_flags, flags, validity * sizeof(float), cudaMemcpyDeviceToHost, stream),
                "download tile validity");
    }
    check(cudaStreamSynchronize(stream), "complete prompt tile");
    if (std::any_of(host_flags, host_flags + validity, [](float flag) { return flag != 0; })) {
        throw std::runtime_error("nonfinite sparse tile inputs");
    }
    if (!prompt_tokens) std::copy_n(host, residuals.size(), residuals.data());
    else {
        prompt_offset = tokens;
        chained_experts.clear();
    }
    return {host_routes, host_flags};
}

std::vector<float> RtxDevice::sparse_batch(const SparseBatch & batch, std::span<float> residuals) {
    auto & state = *state_;
    const CudaStreamGuard guard(state.stream);
    constexpr unsigned head = attention_head_width, attended = head * attention_query_heads;
    constexpr unsigned streams = cuda_control::streams, threads = cuda_control::threads;
    constexpr std::array sizes{2 * attended, 2 * head, 2 * head, 512u, 128u};
    constexpr std::array gain_sizes{head, head, 128u, 128u};
    const auto width = batch.output.rows();
    const auto wide = width * streams;
    if (!width || batch.positions.empty() || batch.positions.size() > 65535 || residuals.size() != wide * batch.positions.size() ||
            batch.output.columns() != attended || !supports_projection_batch(batch.output.encoding) ||
            state.residual_state != State::Residual::host || state.pending_expert_values) {
        throw std::invalid_argument("invalid CUDA sparse tile");
    }
    const auto tokens = unsigned(batch.positions.size());
    const auto mixed_count = state.mix_output(batch.attention, wide, {});
    const auto ffn_count = state.mix_output(batch.ffn, wide, batch.routers);
    if (mixed_count != width + streams || batch.ffn.down.rows() != batch.ffn.up.columns() + streams) {
        throw std::invalid_argument("sparse tile requires injection weights");
    }
    std::array<const float *, 4> gains;
    for (unsigned i = 0; i < gains.size(); ++i) {
        const auto & view = *batch.gains[i];
        if (view.encoding != Encoding::f32 || view.rows() != 1 || view.columns() != gain_sizes[i]) {
            throw std::invalid_argument("invalid sparse tile gain");
        }
        gains[i] = reinterpret_cast<const float *>(state.resident(view).data);
    }
    const auto stride = projection_rows(batch.projections, width);
    const auto validity = tokens * attention_prepare_blocks;
    auto * residual = state.begin_tile(residuals, tokens, ffn_count);
    state.batch_attention.reserve(mixed_count * tokens * sizeof(float));
    state.batch_controls.reserve(validity * sizeof(float));
    state.layer_recurrent.reserve(width * tokens * sizeof(float));
    auto * mixed = state.batch_attention.as<float>();
    state.enqueue_batch_mix(batch.attention, residual, mixed, tokens, mixed_count, {});
    const SequenceRows<SparseAttention *> single{&batch.history, tokens};
    auto sequences = batch.sequences;
    if (sequences.empty()) sequences = {&single, 1};
    constexpr auto limit = AttentionQueryBatch::limit;
    auto grouped = [&](std::size_t end, unsigned count) {
        return !batch.history_only && count >= 16 && end / 4 <= attention_pool_id_mask + 1;
    };
    std::size_t scratch = 0;
    unsigned rows = 0;
    for (const auto & [history, count] : sequences) {
        if (!history || !count || count > tokens - rows) throw std::invalid_argument("invalid sparse sequence");
        rows += count;
        const auto end = history->position() + count;
        if (grouped(end, count)) {
            // Tiles straddling the switch to packed FP8 scoring may have
            // their largest temporary allocation before the final group.
            const auto n = std::min(limit, count);
            scratch = std::max(scratch, AttentionQueryBatch::elements(n, end / 4));
            if (history->position() <= 131072 && end > 131072)
                scratch = std::max(scratch, AttentionQueryBatch::elements(n, 32768));
        }
    }
    if (rows != tokens) throw std::invalid_argument("incomplete sparse batch");
    // Split at the first query that needs ranking. Earlier rows use the
    // chronological prefix, even when they already contain 512 full pools.
    constexpr auto dense_limit = 4 * (attention_pool_budget + 1) - 1;
    state.result.reserve(((stride + attended) * tokens + scratch) * sizeof(float));
    auto * projected = state.result.as<float>();
    std::array<const float *, 5> starts;
    bool bf16 = false;
    for (unsigned i = 0; i < sizes.size(); ++i) {
        const auto & matrix = state.resident(*batch.projections[i]);
        if (matrix.rows != sizes[i] || !supports_projection_batch(matrix.encoding)) {
            throw std::invalid_argument("invalid sparse tile projection");
        }
        // Catch-up needs only K, V and the unpooled index key.
        if (batch.history_only && (i == 0 || i == 3)) {
            starts[i] = projected;
            projected += matrix.rows;
            continue;
        }
        if (i == (batch.history_only ? 1 : 0) || bf16 != (matrix.encoding == Encoding::bf16)) {
            bf16 = matrix.encoding == Encoding::bf16;
            state.enqueue_batch_input(mixed, width, mixed_count, tokens, bf16);
        }
        starts[i] = projected;
        state.tile_projection(matrix, tokens, projected, stride);
        projected += matrix.rows;
    }
    // Enqueue in causal order. The attention backend writes directly into the next GEMM's input.
    auto * values = state.result.as<float>() + stride * tokens;
    auto * flags = state.batch_controls.as<float>();
    std::vector<std::array<float, 2>> rotation(batch.rotary_dimensions / 2);
    unsigned i = 0;
    for (const auto & [history, count] : sequences) {
        const auto start = history->position();
        const unsigned dense = start < dense_limit ? std::min<std::size_t>(count, dense_limit - start) : 0;
        const bool group = grouped(start + count, count);
        for (unsigned j = 0; j < count; ++j, ++i) {
            const auto pos = batch.positions[i];
            rotary_coefficients(rotation, pos, batch.rotary_base);
            const auto offset = i * stride;
            const unsigned row = (j < dense ? j : j - dense) % limit;
            const AttentionQueryBatch queries{values + attended * tokens, state.prefill_blas, row,
                std::min(limit, (j < dense ? dense : count) - j + row)};
            const SparseDeviceInput input{starts[0] + offset, starts[1] + offset, starts[2] + offset,
                starts[3] + offset, starts[4] + offset, gains[0], gains[1], gains[2], gains[3], nullptr, 0,
                values + i * attended, flags + i * attention_prepare_blocks,
                group && queries.size >= 16 ? &queries : nullptr, batch.history_only};
            history->attend_device(input, rotation, batch.rotary_dimensions, batch.rotary_base, pos, {{}, &batch.output});
        }
    }
    if (batch.history_only) {
        check(cudaStreamSynchronize(state.stream), "complete draft KV append");
        return {};
    }
    auto * output = state.layer_recurrent.as<float>();
    state.enqueue_batch_input(values, attended, attended, tokens, batch.output.encoding == Encoding::bf16);
    state.tile_projection(state.resident(batch.output), tokens, output, width);
    cuda_control::distribute<true><<<dim3((wide + threads - 1) / threads, tokens), threads, 0, state.stream>>>(
            residual, output, mixed + width, width, mixed_count);
    check(cudaGetLastError(), "apply sparse attention tile");
    auto * routes = state.layer_mixed.as<float>() + state.prompt_offset * ffn_count;
    state.enqueue_batch_mix(batch.ffn, residual, routes, tokens, ffn_count, batch.routers);
    return state.finish_tile(residuals, tokens, ffn_count, flags);
}

std::vector<float> RtxDevice::recurrent_batch(const History & history, const RecurrentWeights & weights,
        const MixWeights & attention, const MixWeights & ffn, std::span<float> residuals,
        std::span<const TensorView * const> routers, std::span<const SequenceRows<History>> sequences) {
    using namespace cuda_recurrent;
    auto & state = *state_;
    const CudaStreamGuard guard(state.stream);
    constexpr auto streams = cuda_control::streams;
    constexpr auto threads = cuda_control::threads;
    constexpr auto packed_channels = channels + value_channels;
    constexpr auto control_channels = 2 * value_heads;
    constexpr auto state_bytes = value_channels * width * sizeof(float);
    const auto model_width = weights.output.rows();
    const auto residual_width = model_width * streams;
    validate_recurrent(history, weights, model_width);
    if (!residual_width || residuals.empty() || residuals.size() % residual_width || residuals.size() / residual_width > 65535 ||
            state.residual_state != State::Residual::host || state.pending_expert_values) {
        throw std::invalid_argument("invalid CUDA recurrent tile shape or residual state");
    }
    const auto tokens = unsigned(residuals.size() / residual_width);
    const auto attention_count = state.mix_output(attention, residual_width, {});
    const auto ffn_count = state.mix_output(ffn, residual_width, routers);
    if (attention_count != model_width + streams || ffn.down.rows() != ffn.up.columns() + streams) {
        throw std::invalid_argument("recurrent hyperconnections must provide injection weights");
    }
    auto * residual = state.begin_tile(residuals, tokens, ffn_count);
    state.batch_attention.reserve(attention_count * tokens * sizeof(float));
    state.layer_recurrent.reserve(model_width * tokens * sizeof(float));
    const SequenceRows<History> single{history, tokens};
    if (sequences.empty()) sequences = {&single, 1};
    unsigned rows = 0;
    for (const auto & [seq, count] : sequences) {
        if (!seq || !count || count > tokens - rows) throw std::invalid_argument("invalid recurrent sequence");
        seq->convolution.reserve(ring * channels * sizeof(float));
        seq->plane().reserve(state_bytes);
        rows += count;
    }
    if (rows != tokens) throw std::invalid_argument("incomplete recurrent batch");
    auto * mixed = state.batch_attention.as<float>();
    state.enqueue_batch_mix(attention, residual, mixed, tokens, attention_count, {});
    constexpr auto scratch_width = packed_channels + control_channels + channels + value_channels;
    state.result.reserve(std::size_t(scratch_width) * tokens * sizeof(float));
    auto * qkv = state.result.as<float>();
    auto * control = qkv + packed_channels * tokens;
    auto * filtered = control + control_channels * tokens;
    auto * values = filtered + channels * tokens;
    auto * output = state.layer_recurrent.as<float>();
    const auto & qkv_weights = state.resident(weights.qkv_gate, false, true);
    const auto & control_weights = state.resident(weights.beta_alpha);
    state.enqueue_batch_input(mixed, model_width, attention_count, tokens, qkv_weights.encoding == Encoding::bf16);
    state.tile_projection(qkv_weights, tokens, qkv, packed_channels);
    if ((qkv_weights.encoding == Encoding::bf16) != (control_weights.encoding == Encoding::bf16)) {
        state.enqueue_batch_input(mixed, model_width, attention_count, tokens, control_weights.encoding == Encoding::bf16);
    }
    state.tile_projection(control_weights, tokens, control, control_channels);
    const auto f32 = [&](const TensorView & weight) { return reinterpret_cast<const float *>(state.resident(weight).data); };
    const auto * coefficients = f32(weights.convolution);
    const auto * decay = f32(weights.decay);
    const auto * bias = f32(weights.bias);
    const auto * gain = f32(weights.norm);
    unsigned base = 0;
    for (const auto & [seq, count] : sequences) {
        auto * carry = seq->convolution.as<float>();
        auto * memory = seq->plane().as<float>();
        if (!seq->position)
            check(cudaMemsetAsync(memory, 0, state_bytes, state.stream), "initialize CUDA recurrent tile state");
        auto * input = qkv + base * packed_channels;
        auto * q = filtered + base * channels;
        auto * c = control + base * control_channels;
        auto * v = values + base * value_channels;
        prepare_delta_batch<<<dim3(channels / width + 1, count), width, 0, state.stream>>>(input, coefficients,
                seq->position, carry, q, c, decay, bias);
        check(cudaGetLastError(), "prepare CUDA recurrent tile convolution and controls");
        constexpr unsigned carry_threads = 256;
        save_convolution_tail<<<std::min(count, taps) * channels / carry_threads, carry_threads, 0, state.stream>>>(
                input, carry, seq->position, count);
        check(cudaGetLastError(), "save CUDA recurrent tile convolution history");
        if (seq->snapshots && count <= 3) {
            delta<true,true><<<value_channels / 4, 128, 0, state.stream>>>(q, c, memory, v, count,
                    seq->plane(1).as<float>(), seq->plane(2).as<float>());
        } else if (count == 1 && sequences.size() > 1) {
            delta<><<<value_channels / 4, 128, 0, state.stream>>>(q, c, memory, v);
        } else {
            delta<true><<<value_channels * batch_lanes / 128, 128, 0, state.stream>>>(q, c, memory, v, count);
        }
        seq->position += count;
        base += count;
    }
    check(cudaGetLastError(), "advance CUDA recurrent tile state");
    const auto & output_weights = state.resident(weights.output, false, true);
    if (state.packed_tile(tokens) && uses_packed_input(output_weights)) {
        state.batch_input.reserve(tokens * (value_channels / 32) * sizeof(cuda_quant::InputGroup));
        normalize_gate<true><<<dim3(value_heads, tokens), width, 0, state.stream>>>(
                values, gain, qkv + channels, state.batch_input.as<cuda_quant::InputGroup>(), packed_channels);
        check(cudaGetLastError(), "gate and pack verified recurrent outputs");
    } else if (output_weights.encoding == Encoding::bf16 || state.packed_tile(tokens)) {
        normalize_gate<false><<<dim3(value_heads, tokens), width, 0, state.stream>>>(
                values, gain, qkv + channels, nullptr, packed_channels);
        check(cudaGetLastError(), "normalize and gate CUDA recurrent tile outputs");
        state.enqueue_batch_input(values, value_channels, value_channels, tokens, output_weights.encoding == Encoding::bf16);
    } else {
        state.batch_input.reserve(std::size_t(value_channels) * tokens * sizeof(float));
        normalize_gate<false, true><<<dim3(value_heads, tokens), width, 0, state.stream>>>(
                values, gain, qkv + channels, nullptr, packed_channels, state.batch_input.as<__half>());
        check(cudaGetLastError(), "gate and split CUDA recurrent tile outputs");
    }
    state.tile_projection(output_weights, tokens, output, model_width);
    cuda_control::distribute<true><<<dim3((residual_width + threads - 1) / threads, tokens), threads, 0, state.stream>>>(
            residual, output, mixed + model_width, model_width, attention_count);
    check(cudaGetLastError(), "apply CUDA recurrent tile outputs to residual streams");
    auto * routes = state.layer_mixed.as<float>() + state.prompt_offset * ffn_count;
    state.enqueue_batch_mix(ffn, residual, routes, tokens, ffn_count, routers);
    auto result = state.finish_tile(residuals, tokens, ffn_count);
    return result;
}

void RtxDevice::cancel_recurrent() noexcept {
    auto & state = *state_;
    if (state.residual_state != State::Residual::host || state.prompt_tokens) {
        cudaStreamSynchronize(state.stream);
        state.prompt_tokens = state.prompt_offset = 0;
        state.chained_experts.clear();
        state.pending_expert_values = 0;
        state.residual_state = State::Residual::host;
    }
}

void RtxDevice::warm_recurrent_projection(const TensorView & weights) {
    auto & state = *state_;
    const auto bytes = weights.bytes.size();
    if ((weights.encoding != Encoding::q6_k && weights.encoding != Encoding::q8_0) ||
            bytes > state.warm_projection_limit || bytes % sizeof(uint4)) {
        return;
    }
    const auto resident = state.dense.find(weights.bytes.data());
    if (resident == state.dense.end()) {
        return;
    }
    const auto * data = reinterpret_cast<const uint4 *>(resident->second.data);
    warm_projection<<<state.cache_read_blocks, cache_read_threads, 0, state.stream>>>(
            data, bytes / sizeof(uint4), state.cache_read_checksum.as<unsigned>());
    check(cudaGetLastError(), "warm recurrent projection in RTX L2");
}

std::vector<float> RtxDevice::draft_projection(const TensorView & weights, std::span<const float> input) {
#ifdef QWEN35B_TENSOR_CORES
    if (weights.axes == std::vector<std::size_t>{4096, 2048} && weights.encoding == Encoding::q4_k && input.size() == 4096) {
        auto & state = *state_;
        if (state.draft_source != weights.bytes.data()) {
            std::vector<std::uint16_t> expanded(weights.columns() * weights.rows());
            std::vector<float> row(weights.columns());
            for (std::size_t i = 0; i < weights.rows(); ++i) {
                decode_row(weights.encoding, weights.row(i), row);
                std::transform(row.begin(), row.end(), expanded.begin() + i * row.size(), half_bits);
            }
            const auto bytes = expanded.size() * sizeof(std::uint16_t);
            state.draft_weights.reserve(bytes);
            check(cudaMemcpyAsync(state.draft_weights.as<void>(), expanded.data(), bytes, cudaMemcpyHostToDevice, state.stream),
                    "upload CUTLASS MTP weights");
            check(cudaStreamSynchronize(state.stream), "complete CUTLASS MTP weight upload");
            state.draft_source = weights.bytes.data();
        }
        std::vector<std::uint16_t> activations(input.size());
        std::transform(input.begin(), input.end(), activations.begin(), half_bits);
        std::vector<float> output(weights.rows());
        const auto bytes = activations.size() * sizeof(std::uint16_t);
        state.input.reserve(bytes);
        state.result.reserve(output.size() * sizeof(float));
        check(cudaMemcpyAsync(state.input.as<void>(), activations.data(), bytes, cudaMemcpyHostToDevice, state.stream),
                "upload CUTLASS MTP input");
        launch_draft_projection(state.draft_weights.as<void>(), state.input.as<void>(), state.result.as<float>(),
                weights.columns(), weights.rows(), state.stream);
        check(cudaMemcpyAsync(output.data(), state.result.as<float>(), output.size() * sizeof(float), cudaMemcpyDeviceToHost,
                state.stream), "download CUTLASS MTP output");
        check(cudaStreamSynchronize(state.stream), "complete CUTLASS MTP projection");
        return output;
    }
#endif
    return linear(weights, input);
}

std::vector<float> RtxDevice::execute(const Resident & expert, std::span<const float> input) {
    start_experts(std::span(&expert, 1), input);
    return finish_experts();
}

void RtxDevice::start_experts(std::span<const Resident> experts, std::span<const float> input, bool recurrent,
        std::span<const std::uint16_t> input_rows, bool append) {
    auto & state = *state_;
    const auto offset = state.pending_expert_values;
    if ((append ? !recurrent || !offset : offset != 0) || input.empty() || input.size() % 32 || experts.empty() ||
            std::ranges::any_of(experts, [](const Resident & expert) { return !expert; })) {
        throw std::logic_error("invalid CUDA expert batch state");
    }
    const auto expected = recurrent ? State::Residual::waiting_for_experts : State::Residual::host;
    const auto width = input_rows.empty() ? input.size() : experts.front()->matrices.front().columns;
    if (!width || width % 32 || input.size() % width ||
            (!input_rows.empty() && (input_rows.size() != experts.size() || recurrent ||
                    std::ranges::any_of(input_rows, [&](auto row) { return row >= input.size() / width; })))) {
        throw std::invalid_argument("invalid CUDA expert batch activation rows");
    }
    if (state.residual_state != expected || (recurrent && (width != state.layer_width ||
            offset + experts.size() * width > State::max_routes * width))) {
        throw std::logic_error("expert batch does not match the CUDA recurrent residual");
    }
    const CudaStreamGuard stream_guard(state.stream);
    std::size_t hidden = 0;
    state.host_expert_batch.clear();
    state.host_expert_batch.reserve(experts.size());
    const auto describe = [](const Projection & view) {
        switch (view.encoding) {
            case Encoding::q8_0: case Encoding::q4_k: case Encoding::iq3_xxs: case Encoding::iq3_s: case Encoding::iq4_xs:
                break;
            default: throw std::invalid_argument("unsupported CUDA routed expert weight encoding");
        }
        return cuda_experts::Projection{view.data, view.columns, view.rows, view.row_bytes, view.encoding};
    };
    for (std::size_t i = 0; i < experts.size(); ++i) {
        const auto & expert = experts[i];
        const auto & [gate, up, down] = expert->matrices;
        if (gate.columns != width || down.rows != width || !gate.rows || gate.rows % 32 ||
                gate.rows != up.rows || gate.columns != up.columns || down.columns != gate.rows) {
            throw std::invalid_argument("invalid CUDA expert batch dimensions");
        }
        hidden = std::max<std::size_t>(hidden, gate.rows);
        const auto group = input_rows.empty() ? 0u : unsigned(input_rows[i]) * gate.columns / 32;
        state.host_expert_batch.push_back({describe(gate), describe(up), describe(down), group});
        if (expert->ready) {
            check(cudaStreamWaitEvent(state.stream, expert->ready), "wait for CUDA expert cache upload");
            check(cudaEventDestroy(expert->ready), "release CUDA expert cache upload event");
            expert->ready = nullptr;
        }
    }
    const auto count = experts.size() * width;
    // Retained scalar inputs are in mix_packed, independent of the hidden
    // destination. Keep the small-batch path when a fused grid would be thin.
    const bool fuse_pack = recurrent && experts.size() * hidden >= 4096;
    if (!fuse_pack) state.gate.reserve(experts.size() * hidden * sizeof(float));
    state.quantized_input.reserve(std::max(input.size(), experts.size() * hidden) / 32 * sizeof(cuda_quant::InputGroup));
    // A second wave must never grow (and discard) the result holding ready hits.
    state.result.reserve((recurrent ? State::max_routes * width : count) * sizeof(float));
    const float * source = state.layer_mixed.as<float>();
    const bool verify = state.prompt_tokens && state.prompt_tokens <= max_agents && !input_rows.empty();
    if (recurrent || verify) {
        // LRU admission may evict a hit before the compute stream finishes using it.
        if (!append) state.chained_experts.clear();
        state.chained_experts.insert(state.chained_experts.end(), experts.begin(), experts.end());
    } else {
        state.input.reserve(input.size_bytes());
        state.host_input.reserve(input.size());
        state.host_result.reserve(count);
        std::ranges::copy(input, state.host_input.data());
        source = state.input.as<float>();
        check(cudaMemcpyAsync(state.input.as<float>(), state.host_input.data(), input.size_bytes(), cudaMemcpyHostToDevice,
                state.stream), "upload CUDA expert batch input");
    }
    cuda_experts::Batch layouts{};
    cuda_experts::VerificationBatch batch{};
    unsigned groups = 0;
    if (verify && experts.size() <= std::size(batch.groups)) {
        for (unsigned i = 0; i < experts.size(); ++i) {
            const auto & e = state.host_expert_batch[i];
            if (e.gate.encoding != e.up.encoding) {
                groups = 0;
                break;
            }
            if (!groups || experts[i-1] != experts[i] || batch.groups[groups-1].count == 3)
                batch.groups[groups++] = {e.gate, e.up, e.down, i, 0, {}};
            auto & group = batch.groups[groups-1];
            group.input[group.count++] = e.input_group;
        }
    }
    if (!groups && experts.size() <= cuda_experts::inline_experts) {
        std::ranges::copy(state.host_expert_batch, layouts.local);
    } else if (!groups) {
        const auto descriptor_bytes = experts.size() * sizeof(cuda_experts::Expert);
        state.expert_batch.reserve(descriptor_bytes);
        auto * storage = state.expert_batch.as<cuda_experts::Expert>();
        check(cudaMemcpyAsync(storage, state.host_expert_batch.data(), descriptor_bytes, cudaMemcpyHostToDevice,
                state.stream), "upload CUDA expert batch descriptors");
        layouts.overflow = storage;
    }
    constexpr auto rows = cuda_experts::rows_per_block;
    constexpr auto threads = rows * warp_width;
    const auto * tables = state.tables.as<WeightTables>();
    if (verify) {
        cuda_quant::pack_input<><<<dim3(16,state.prompt_tokens),128,0,state.stream>>>(
                source, state.quantized_input.as<cuda_quant::InputGroup>(), 64, state.prompt_stride);
    }
    auto * packed = recurrent ? state.mix_packed.as<cuda_quant::InputGroup>()
            : verify ? static_cast<const cuda_quant::InputGroup *>(state.quantized_input.as<cuda_quant::InputGroup>())
            : pack_input(source, input.size(), state.quantized_input, state.stream);
    if (fuse_pack) {
        auto * destination = state.quantized_input.as<cuda_quant::InputGroup>();
        cuda_experts::activate_packed<<<dim3(hidden / 32, experts.size()), 256, 0, state.stream>>>(
                layouts, tables, packed, hidden, destination);
        packed = destination;
    } else if (groups) {
        cuda_experts::verify_experts<true><<<dim3((hidden + rows - 1) / rows, groups), threads, 0, state.stream>>>(
                batch, tables, packed, hidden, state.gate.as<float>());
    } else {
        cuda_experts::activate<<<dim3((hidden + rows - 1) / rows, experts.size()), threads, 0, state.stream>>>(
                layouts, tables, packed, hidden, state.gate.as<float>());
    }
    check(cudaGetLastError(), "launch CUDA expert batch activation");
    if (!fuse_pack) packed = pack_input(state.gate.as<float>(), experts.size() * hidden, state.quantized_input, state.stream);
    if (groups) {
        cuda_experts::verify_experts<false><<<dim3((width + rows - 1) / rows, groups), threads, 0, state.stream>>>(
                batch, tables, packed, hidden, state.result.as<float>());
    } else {
        cuda_experts::down<<<dim3((width + rows - 1) / rows, experts.size()), threads, 0, state.stream>>>(
                layouts, tables, packed, hidden, state.result.as<float>() + offset);
    }
    check(cudaGetLastError(), "launch CUDA expert batch down projection");
    if (!recurrent && !verify) {
        check(cudaMemcpyAsync(state.host_result.data(), state.result.as<float>(), count * sizeof(float),
                cudaMemcpyDeviceToHost, state.stream), "download CUDA expert batch output");
    }
    state.pending_expert_values = offset + count;
}

void RtxDevice::merge_verification(std::span<const ExpertRoute> routes, std::span<const std::size_t> cached,
        std::span<const std::size_t> missed, std::span<const float> misses) {
    auto & state = *state_;
    const CudaStreamGuard guard(state.stream);
    constexpr unsigned width = 2048;
    constexpr unsigned capacity = State::max_routes * max_agents;
    const unsigned tokens = state.prompt_tokens;
    if (!tokens || tokens > max_agents || state.prompt_offset != tokens || routes.size() % tokens ||
            routes.size() > tokens * State::max_routes || cached.size() + missed.size() != routes.size() ||
            state.pending_expert_values != cached.size()*width || misses.size() != missed.size()*width)
        throw std::logic_error("invalid verification merge");
    cuda_control::ExpertReduction<capacity> reduction{};
    reduction.count = routes.size()/tokens;
    static_assert(capacity <= 64);
    std::uint64_t assigned = 0;
    const auto place = [&](std::span<const std::size_t> indices, bool resident) {
        for (unsigned i = 0; i < indices.size(); ++i) {
            const auto id = indices[i];
            if (id >= routes.size() || (assigned & (1ull << id)))
                throw std::logic_error("invalid verification expert index");
            assigned |= 1ull << id;
            reduction.routes[id] = {routes[id].coefficient, i, resident};
        }
    };
    place(cached, true);
    place(missed, false);
    state.host_misses.reserve(width*capacity, state.maps_host_memory);
    state.layer_misses.reserve(width*capacity*sizeof(float));
    auto * cpu = state.layer_misses.as<float>();
    if (!misses.empty()) {
        if (misses.data() != state.host_misses.data()) std::ranges::copy(misses, state.host_misses.data());
        if (missed.size() == 1 && state.host_misses.device_data()) cpu = state.host_misses.device_data();
        else check(cudaMemcpyAsync(cpu, state.host_misses.data(), misses.size_bytes(), cudaMemcpyHostToDevice,
                state.stream), "upload verification misses");
    }
    constexpr auto threads = cuda_control::threads;
    cuda_control::apply_experts<<<dim3(width/threads,tokens),threads,0,state.stream>>>(
            state.layer_residual.as<float>(), state.result.as<float>(), cpu, state.layer_mixed.as<float>() + width,
            width, reduction, nullptr, state.prompt_stride, state.prompt_invalid.as<unsigned>());
    check(cudaGetLastError(), "merge verified experts");
    state.pending_expert_values = 0;
    state.prompt_offset = 0;
}

std::vector<float> RtxDevice::finish_experts() {
    auto & state = *state_;
    if (state.residual_state != State::Residual::host) {
        throw std::logic_error("chained CUDA experts must update the device residual");
    }
    const auto count = std::exchange(state.pending_expert_values, 0);
    if (!count) {
        throw std::logic_error("no CUDA expert batch to finish");
    }
    check(cudaStreamSynchronize(state.stream), "complete CUDA expert batch");
    return {state.host_result.data(), state.host_result.data() + count};
}

std::span<float> RtxDevice::miss_output(std::size_t count) {
    if (state_->prompt_tokens) {
        constexpr unsigned width = 2048;
        constexpr unsigned capacity = State::max_routes * max_agents;
        if (state_->prompt_tokens > max_agents || state_->prompt_offset != state_->prompt_tokens ||
                count > State::max_routes * state_->prompt_tokens)
            throw std::logic_error("invalid verification miss destination");
        state_->host_misses.reserve(width * capacity, state_->maps_host_memory);
        return {state_->host_misses.data(), count * width};
    }
    if (count > State::max_routes || state_->residual_state != State::Residual::waiting_for_experts)
        throw std::logic_error("invalid CPU miss destination");
    return {state_->host_misses.data(), count * state_->layer_width};
}

void RtxDevice::apply_recurrent_experts(std::span<const float> coefficients, std::span<const std::size_t> cached,
        std::span<const std::size_t> missed, std::span<const float> cpu_output) {
    auto & state = *state_;
    const auto width = state.layer_width;
    if (state.residual_state != State::Residual::waiting_for_experts || coefficients.size() > State::max_routes ||
            coefficients.empty() || cached.size() + missed.size() != coefficients.size() ||
            state.pending_expert_values != cached.size() * width || cpu_output.size() != missed.size() * width) {
        throw std::logic_error("invalid recurrent expert reduction");
    }
    cuda_control::ExpertReduction<State::max_routes> reduction{};
    reduction.count = coefficients.size();
    unsigned assigned = 0;
    const auto place = [&](std::span<const std::size_t> indices, bool resident) {
        for (unsigned row = 0; row < indices.size(); ++row) {
            const auto index = indices[row];
            if (index >= coefficients.size() || (assigned & (1u << index))) {
                throw std::logic_error("invalid expert route index in CUDA reduction");
            }
            assigned |= 1u << index;
            reduction.routes[index] = {coefficients[index], row, resident};
        }
    };
    place(cached, true);
    place(missed, false);
    const CudaStreamGuard guard(state.stream);
    const float * misses = state.layer_misses.as<float>();
    if (!cpu_output.empty()) {
        if (cpu_output.data() != state.host_misses.data()) std::ranges::copy(cpu_output, state.host_misses.data());
        if (missed.size() == 1 && state.host_misses.device_data()) {
            // Adjacent layers synchronize for routing before this host page is reused.
            misses = state.host_misses.device_data();
        } else {
            check(cudaMemcpyAsync(state.layer_misses.as<float>(), state.host_misses.data(), cpu_output.size_bytes(),
                    cudaMemcpyHostToDevice, state.stream), "upload CPU expert activations for recurrent layer");
        }
    }
    constexpr auto threads = cuda_control::threads;
    cuda_control::apply_experts<<<(width + threads - 1) / threads, threads, 0, state.stream>>>(
            state.layer_residual.as<float>(), state.result.as<float>(), misses,
            state.layer_mixed.as<float>() + width, width, reduction, state.layer_validity.as<float>());
    check(cudaGetLastError(), "apply recurrent expert outputs to CUDA residual");
    state.pending_expert_values = 0;
    state.residual_state = State::Residual::ready_on_device;
}

std::vector<float> RtxDevice::gated_linear(const TensorView & gate, const TensorView & up,
        const TensorView & down, std::span<const float> input) {
    if (gate.axes.size() != 2 || gate.axes != up.axes || down.axes.size() != 2 ||
            gate.columns() != input.size() || down.columns() != gate.rows()) {
        throw std::invalid_argument("invalid CUDA shared expert projection shape");
    }
    auto & state = *state_;
    return state.gated(state.resident(gate), state.resident(up), state.resident(down), input);
}

std::vector<float> RtxDevice::State::gated(const Projection & gate_matrix, const Projection & up_matrix,
        const Projection & down_matrix, std::span<const float> values) {
    if (values.size() != gate_matrix.columns) {
        throw std::invalid_argument("CUDA expert input width mismatch");
    }
    input.reserve(values.size_bytes());
    gate.reserve(gate_matrix.rows * sizeof(float));
    up.reserve(up_matrix.rows * sizeof(float));
    result.reserve(down_matrix.rows * sizeof(float));
    check(cudaMemcpyAsync(input.as<float>(), values.data(), values.size_bytes(), cudaMemcpyHostToDevice, stream),
            "upload CUDA gated projection input");
    const auto * codebooks = tables.as<WeightTables>();
    project(gate_matrix, codebooks, input.as<float>(), gate.as<float>(), stream);
    project(up_matrix, codebooks, input.as<float>(), up.as<float>(), stream);
    check(launch_expert_activation(gate.as<float>(), up.as<float>(), gate_matrix.rows, stream),
            "launch CUDA expert activation");
    project(down_matrix, codebooks, gate.as<float>(), result.as<float>(), stream);
    std::vector<float> output(down_matrix.rows);
    check(cudaMemcpyAsync(output.data(), result.as<float>(), output.size() * sizeof(float), cudaMemcpyDeviceToHost,
            stream), "download CUDA gated projection result");
    check(cudaStreamSynchronize(stream), "complete CUDA gated projection");
    return output;
}

std::vector<float> RtxDevice::merge(std::span<const float> routes, std::span<const float> coefficients, std::size_t width) {
    if (!width || width > std::numeric_limits<unsigned>::max() - 255 || routes.size() % width ||
            routes.size() / width != coefficients.size()) {
        throw std::invalid_argument("invalid CUDA route shape");
    }
    auto & state = *state_;
    state.route_rows.reserve(routes.size_bytes());
    state.result.reserve(width * sizeof(float));
    check(cudaMemsetAsync(state.result.as<float>(), 0, width * sizeof(float), state.stream), "zero CUDA route sum");
    check(cudaMemcpyAsync(state.route_rows.as<float>(), routes.data(), routes.size_bytes(), cudaMemcpyHostToDevice,
            state.stream), "copy route outputs for CUDA merge");
    for (unsigned i = 0; i < coefficients.size(); ++i) {
        check(launch_route_merge(state.result.as<float>(), state.route_rows.as<float>() + i * width, width, coefficients[i],
                state.stream), "launch CUDA route merge");
    }
    std::vector<float> result(width);
    check(cudaMemcpyAsync(result.data(), state.result.as<float>(), result.size() * sizeof(float), cudaMemcpyDeviceToHost,
            state.stream), "copy merged CUDA output");
    check(cudaStreamSynchronize(state.stream), "complete CUDA route merge");
    return result;
}

}
