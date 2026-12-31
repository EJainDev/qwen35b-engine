#include "qwen35b/expert_executor.hpp"
#include "decode_profile.hpp"
#include "intel_quant_dot.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>

namespace qwen35b {
namespace {

sycl::device integrated_gpu() {
    for (const auto & device : sycl::device::get_devices(sycl::info::device_type::gpu)) {
        if (device.get_backend() == sycl::backend::ext_oneapi_level_zero &&
                device.get_info<sycl::info::device::vendor_id>() == 0x8086 &&
                device.has(sycl::aspect::ext_oneapi_is_integrated_gpu)) {
            return device;
        }
    }
    throw std::runtime_error("no Intel Level Zero integrated GPU is available");
}

sycl::queue integrated_queue() {
    const auto device = integrated_gpu();
    if (std::getenv("QWEN35B_DECODE_PROFILE")) {
        return sycl::queue(device, sycl::property_list{sycl::property::queue::in_order{},
                sycl::property::queue::enable_profiling{}});
    }
    return sycl::queue(device, sycl::property::queue::in_order{});
}

class Buffer {
public:
    explicit Buffer(sycl::queue & queue, sycl::usm::alloc domain = sycl::usm::alloc::device) :
        queue_(queue), domain_(domain) {}
    ~Buffer() {
        if (data_) {
            sycl::free(data_, queue_);
        }
    }
    Buffer(const Buffer &) = delete;
    Buffer & operator=(const Buffer &) = delete;

    void reserve(std::size_t bytes) {
        if (bytes <= bytes_) {
            return;
        }
        auto * memory = sycl::malloc(bytes, queue_, domain_);
        if (!memory) {
            throw std::runtime_error("Intel GPU staging allocation failed");
        }
        if (data_) {
            sycl::free(data_, queue_);
        }
        data_ = memory;
        bytes_ = bytes;
    }

    template<typename T> T * as() const { return static_cast<T *>(data_); }
private:
    sycl::queue & queue_;
    sycl::usm::alloc domain_;
    void * data_ = nullptr;
    std::size_t bytes_ = 0;
};

constexpr std::size_t lanes = 16;
constexpr std::size_t work_group = 64;

struct Matrix {
    const std::uint8_t * weights;
    Encoding encoding;
    std::size_t columns, row_bytes, block_values, block_bytes;

    Matrix(const TensorView & view, const std::uint8_t * data) :
        weights(data), encoding(view.encoding), columns(view.columns()), row_bytes(row_size(encoding, columns)) {
        const auto block = layout(encoding);
        block_values = block.values;
        block_bytes = block.bytes;
    }

    template<Encoding format>
    float specialized_dot(const std::uint8_t * row, const WeightTables & tables, const float * input,
            std::size_t lane) const {
        constexpr auto layout_info = layout(format);
        constexpr std::size_t group_width = 32;
        constexpr auto groups_per_block = layout_info.values / group_width;
        float sum = 0;
        for (auto group = static_cast<unsigned>(lane); group < columns / group_width; group += lanes) {
            const auto * block = row + group / groups_per_block * layout_info.bytes;
            sum += intel_quant::dot_group<format>(block, group % groups_per_block, tables, input + group * group_width);
        }
        return sum;
    }

    float dot(std::size_t row, const WeightTables & tables, const float * input, std::size_t lane) const {
        const auto * bytes = weights + row * row_bytes;
        switch (encoding) {
            case Encoding::iq3_xxs: return specialized_dot<Encoding::iq3_xxs>(bytes, tables, input, lane);
            case Encoding::iq3_s:   return specialized_dot<Encoding::iq3_s>(bytes, tables, input, lane);
            case Encoding::iq4_xs:  return specialized_dot<Encoding::iq4_xs>(bytes, tables, input, lane);
            case Encoding::q4_k:    return specialized_dot<Encoding::q4_k>(bytes, tables, input, lane);
            default: break;
        }
        float sum = 0;
        for (auto column = lane; column < columns; column += lanes) {
            const auto * block = bytes + column / block_values * block_bytes;
            sum = sycl::fma(packed_value(encoding, block, column % block_values, tables), input[column], sum);
        }
        return sum;
    }
};

struct ExpertMatrices {
    Matrix gate, up, down;
};

void profile_event(const sycl::event & event) {
    const auto phase = static_cast<std::size_t>(DecodePhase::intel_kernels);
    const auto started = event.get_profiling_info<sycl::info::event_profiling::command_start>();
    const auto finished = event.get_profiling_info<sycl::info::event_profiling::command_end>();
    active_decode_profile->seconds[phase] += double(finished - started) * 1.0e-9;
    ++active_decode_profile->calls[phase];
}

}

struct IntelDevice::State {
    State() :
        queue(integrated_queue()),
        system_memory(queue.get_device().has(sycl::aspect::usm_system_allocations)),
        tables(queue),
        staging(queue, std::getenv("QWEN35B_INTEL_SHARED") ? sycl::usm::alloc::shared : sycl::usm::alloc::host),
        matrices(queue, sycl::usm::alloc::host), input(queue, sycl::usm::alloc::host), hidden(queue),
        result(queue, sycl::usm::alloc::host), cached_weights(queue),
        copy_weights(std::getenv("QWEN35B_INTEL_LOCAL") != nullptr) {
        tables.reserve(sizeof(WeightTables));
        queue.memcpy(tables.as<WeightTables>(), &weight_tables(), sizeof(WeightTables)).wait_and_throw();
    }

    sycl::queue queue;
    bool system_memory;
    Buffer tables, staging, matrices, input, hidden, result;
    Buffer cached_weights;
    bool copy_weights;
};

IntelDevice::IntelDevice() : state_(std::make_unique<State>()) {}
IntelDevice::~IntelDevice() = default;

std::string IntelDevice::name() const {
    return state_->queue.get_device().get_info<sycl::info::device::name>();
}

std::vector<float> IntelDevice::execute(const ExpertWeights & expert, std::span<const float> input) {
    return execute_batch(std::span(&expert, 1), input);
}

std::vector<float> IntelDevice::execute_batch(std::span<const ExpertWeights> experts, std::span<const float> input) {
    if (experts.empty()) {
        return {};
    }
    auto & state = *state_;
    std::size_t max_hidden = 0, staging_bytes = 0;
    for (const auto & expert : experts) {
        const auto & [gate, up, down] = expert.projections;
        if (gate.columns() != input.size() || gate.axes != up.axes ||
                down.columns() != gate.rows() || down.rows() != input.size()) {
            throw std::invalid_argument("Intel expert projection dimensions do not match");
        }
        max_hidden = std::max(max_hidden, gate.rows());
        staging_bytes += expert.bytes();
    }
    const auto count = experts.size(), width = input.size();
    state.matrices.reserve(count * sizeof(ExpertMatrices));
    state.input.reserve(input.size_bytes());
    state.hidden.reserve(count * max_hidden * sizeof(float));
    state.result.reserve(count * width * sizeof(float));
    auto * matrices = state.matrices.as<ExpertMatrices>();
    auto * activations = state.input.as<float>();
    auto * hidden = state.hidden.as<float>();
    auto * result = state.result.as<float>();
    std::ranges::copy(input, activations);

    {
        const DecodeScope elapsed(DecodePhase::intel_staging);
        if (!state.system_memory) {
            state.staging.reserve(staging_bytes);
        }
        auto * destination = state.staging.as<std::uint8_t>();
        auto * gpu_source = destination;
        if (!state.system_memory && state.copy_weights) {
            state.cached_weights.reserve(staging_bytes);
            gpu_source = state.cached_weights.as<std::uint8_t>();
        }
        const auto stage = [&](const TensorView & view) {
            if (state.system_memory) {
                return Matrix(view, view.bytes.data());
            }
            std::memcpy(destination, view.bytes.data(), view.bytes.size());
            Matrix matrix(view, gpu_source);
            gpu_source += view.bytes.size();
            destination += view.bytes.size();
            return matrix;
        };
        for (std::size_t i = 0; i < count; ++i) {
            const auto & [gate, up, down] = experts[i].projections;
            new (matrices + i) ExpertMatrices{stage(gate), stage(up), stage(down)};
        }
        if (!state.system_memory && state.copy_weights) {
            state.queue.memcpy(state.cached_weights.as<std::uint8_t>(), state.staging.as<std::uint8_t>(), staging_bytes);
        }
    }

    auto & queue = state.queue;
    const auto * tables = state.tables.as<WeightTables>();
    const auto activation_threads = ((count * max_hidden * lanes + work_group - 1) / work_group) * work_group;
    const auto activation_event = queue.parallel_for(sycl::nd_range<1>{activation_threads, work_group},
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
        const auto index = item.get_global_linear_id() / lanes;
        if (index >= count * max_hidden) {
            return;
        }
        const auto group = item.get_sub_group();
        const auto & expert = matrices[index / max_hidden];
        const auto row = index % max_hidden;
        if (row < expert.down.columns) {
            const auto lane = group.get_local_linear_id();
            const float gate = sycl::reduce_over_group(group, expert.gate.dot(row, *tables, activations, lane),
                    sycl::plus<float>());
            const float up = sycl::reduce_over_group(group, expert.up.dot(row, *tables, activations, lane),
                    sycl::plus<float>());
            if (lane == 0) {
                hidden[index] = up * gate / (1.0f + sycl::exp(-gate));
            }
        }
    });
    const auto result_threads = ((count * width * lanes + work_group - 1) / work_group) * work_group;
    const auto result_event = queue.parallel_for(sycl::nd_range<1>{result_threads, work_group},
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
        const auto index = item.get_global_linear_id() / lanes;
        if (index >= count * width) {
            return;
        }
        const auto expert = index / width;
        const auto group = item.get_sub_group();
        const auto lane = group.get_local_linear_id();
        const float sum = matrices[expert].down.dot(index % width, *tables, hidden + expert * max_hidden, lane);
        const float total = sycl::reduce_over_group(group, sum, sycl::plus<float>());
        if (lane == 0) {
            result[index] = total;
        }
    });
    queue.wait_and_throw();
    if (active_decode_profile && queue.has_property<sycl::property::queue::enable_profiling>()) {
        for (const auto & event : {activation_event, result_event}) {
            profile_event(event);
        }
    }
    return {result, result + count * width};
}

}
