#include <cuda_runtime.h>

#include <cstddef>

namespace qwen35b {
namespace {

constexpr unsigned threads_per_block = 256;

__global__ void accumulate_route(float * total, const float * route, unsigned width, float coefficient) {
    const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < width) {
        total[i] += route[i] * coefficient;
    }
}

__global__ void activate_expert(float * gate, const float * up, unsigned width) {
    const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < width) {
        const auto value = gate[i];
        gate[i] = value * up[i] / (1.0f + expf(-value));
    }
}

}

cudaError_t launch_route_merge(float * output, const float * route, unsigned width, float coefficient, cudaStream_t stream) {
    const auto blocks = (std::size_t(width) + threads_per_block - 1) / threads_per_block;
    accumulate_route<<<blocks, threads_per_block, 0, stream>>>(output, route, width, coefficient);
    return cudaGetLastError();
}

cudaError_t launch_expert_activation(float * gate, const float * up, unsigned width, cudaStream_t stream) {
    const auto blocks = (std::size_t(width) + threads_per_block - 1) / threads_per_block;
    activate_expert<<<blocks, threads_per_block, 0, stream>>>(gate, up, width);
    return cudaGetLastError();
}

}
