#include <cuda_runtime.h>

#include <cutlass/gemm/device/gemm.h>
#include <cute/layout.hpp>

#include <stdexcept>
#include <string>

namespace qwen35b {

void launch_draft_projection(const void * weights, const void * input, float * output, int width, int rows,
        cudaStream_t stream) {
    using Half = cutlass::half_t;
    using Gemm = cutlass::gemm::device::Gemm<
            Half, cutlass::layout::RowMajor, Half, cutlass::layout::ColumnMajor,
            float, cutlass::layout::RowMajor, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
            cutlass::gemm::GemmShape<32, 64, 32>, cutlass::gemm::GemmShape<16, 32, 32>,
            cutlass::gemm::GemmShape<16, 8, 16>,
            cutlass::epilogue::thread::LinearCombination<float, 4, float, float>,
            cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2>;
    const auto row_major = cute::make_layout(cute::make_shape(rows, width), cute::LayoutRight{});
    const auto stride = cute::stride<0>(row_major);
    typename Gemm::Arguments args(
            {1, rows, width}, {static_cast<const Half *>(input), width}, {static_cast<const Half *>(weights), stride},
            {output, rows}, {output, rows}, {1.0f, 0.0f});
    Gemm gemm;
    const auto status = gemm(args, nullptr, stream);
    if (status != cutlass::Status::kSuccess) {
        throw std::runtime_error(std::string("CUTLASS draft projection: ") + cutlassGetStatusString(status) +
                " (" + cudaGetErrorString(cudaPeekAtLastError()) + ")");
    }
}

}
