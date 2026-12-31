#pragma once

#include <cuda_runtime_api.h>

#include <exception>

namespace qwen35b {

class CudaStreamGuard {
public:
    explicit CudaStreamGuard(cudaStream_t stream) : stream_(stream), exceptions_(std::uncaught_exceptions()) {}
    ~CudaStreamGuard() {
        if (std::uncaught_exceptions() > exceptions_) {
            cudaStreamSynchronize(stream_);
        }
    }

private:
    cudaStream_t stream_;
    int exceptions_;
};

}
