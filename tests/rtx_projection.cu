#include "../src/cuda_quant_dot.cuh"
#include "../src/cuda_control.cuh"
#include "../src/q8_planar.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>

namespace {
using namespace qwen35b;
constexpr unsigned threads = 128;
constexpr unsigned iterations = 32;
constexpr std::size_t allocation_limit = 160 * 1024 * 1024;

__device__ float q4_k_pair(float sum, unsigned codes, float delta, float minimum, const std::uint8_t * gains,
        unsigned group, unsigned chunk, const cuda_quant::InputGroup & input) {
    const unsigned index = group % 4;
    const unsigned gain = group < 4 ? gains[index] & 63 : (gains[8 + index] & 15) | ((gains[index] >> 6) << 4);
    const unsigned bias = group < 4 ? gains[4 + index] & 63 : (gains[8 + index] >> 4) | ((gains[4 + index] >> 6) << 4);
    const int primary = __dp4a(int(codes), input.primary[chunk], 0);
    const int residual = __dp4a(int(codes), input.residual[chunk], 0);
    sum = fmaf(-minimum * float(bias), input.eighth_sum, sum);
    return fmaf(delta * float(gain) * input.scale, fmaf(float(residual), 1.0f / 254, float(primary)), sum);
}

__global__ void project_q4_k(const std::uint8_t * weights, unsigned columns, unsigned rows, unsigned stride,
        const cuda_quant::InputGroup * input, float * output) {
    const unsigned row = blockIdx.x * (threads / 32) + threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32;
    if (row >= rows) {
        return;
    }
    float low = 0, high = 0;
    const auto * data = weights + std::size_t(row) * stride;
    const unsigned group = 2 * (lane / 8);
    const unsigned chunk = lane % 8;
    for (unsigned i = 0; i < columns / 256; ++i) {
        const auto * block = data + i * 144;
        const auto values = reinterpret_cast<const unsigned *>(block + 16)[lane];
        const auto delta = cuda_quant::half_scale(block);
        const auto minimum = cuda_quant::half_scale(block + 2);
        const auto * activation = input + 8 * i + group;
        low = q4_k_pair(low, values & 0x0f0f0f0f, delta, minimum, block + 4, group, chunk, activation[0]);
        high = q4_k_pair(high, (values >> 4) & 0x0f0f0f0f, delta, minimum, block + 4, group + 1, chunk, activation[1]);
    }
    auto sum = low + high;
    for (unsigned distance = 16; distance; distance /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, distance);
    }
    if (lane == 0) {
        output[row] = sum;
    }
}

void check(cudaError_t error) {
    if (error != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(error));
    }
}

struct Free { void operator()(void * pointer) const { cudaFree(pointer); } };
struct FreeHost { void operator()(void * pointer) const { cudaFreeHost(pointer); } };
template<class T> using Device = std::unique_ptr<T, Free>;

std::size_t allocated = 0;

template<class T>
Device<T> device(std::size_t count) {
    if (count > (allocation_limit - allocated) / sizeof(T)) {
        throw std::runtime_error("projection check exceeds its 160 MiB CUDA allocation cap");
    }
    T * pointer = nullptr;
    check(cudaMalloc(&pointer, count * sizeof(T)));
    allocated += count * sizeof(T);
    return Device<T>(pointer);
}

struct Matrix {
    const TensorView & source;
    unsigned columns, rows;
    std::vector<float> activations;
    Device<std::uint8_t> gguf, planar;
    Device<std::uint8_t> gguf_mirror, planar_mirror;
    Device<std::uint8_t> q4, q4_mirror;
    std::vector<std::uint8_t> q4_reference;
    Device<float> input, output;
    Device<cuda_quant::InputGroup> packed;

    explicit Matrix(const TensorView & view) : source(view), columns(view.columns()), rows(view.rows()),
            activations(columns), gguf(device<std::uint8_t>(view.bytes.size())),
            planar(device<std::uint8_t>(view.bytes.size())), gguf_mirror(device<std::uint8_t>(view.bytes.size())),
            planar_mirror(device<std::uint8_t>(view.bytes.size())), input(device<float>(columns)),
            output(device<float>(rows)), packed(device<cuda_quant::InputGroup>(columns / 32)) {
        if ((view.encoding != Encoding::q8_0 && view.encoding != Encoding::q6_k) || view.axes.size() != 2 ||
                columns % layout(view.encoding).values) {
            throw std::runtime_error("expected a Q8_0 or Q6_K projection with full blocks");
        }
        for (unsigned i = 0; i < columns; ++i) {
            activations[i] = 0.21f * std::sin(i * 0.017f) + 0.09f * std::cos(i * 0.113f);
        }
        const auto reordered = pack_planar_projection(view);
        check(cudaMemcpy(gguf.get(), view.bytes.data(), view.bytes.size(), cudaMemcpyHostToDevice));
        check(cudaMemcpy(planar.get(), reordered.data(), reordered.size(), cudaMemcpyHostToDevice));
        check(cudaMemcpy(gguf_mirror.get(), gguf.get(), view.bytes.size(), cudaMemcpyDeviceToDevice));
        check(cudaMemcpy(planar_mirror.get(), planar.get(), view.bytes.size(), cudaMemcpyDeviceToDevice));
        check(cudaMemcpy(input.get(), activations.data(), columns * sizeof(float), cudaMemcpyHostToDevice));
    }

    template<unsigned lanes, Encoding candidate = Encoding::f32, bool paired_q6 = false>
    void project(cudaStream_t stream, bool repack_input = true, bool mirror = false) const {
        if (repack_input) {
            cuda_quant::pack_input<candidate == Encoding::q4_k><<<(columns / 32 + 3) / 4, 128, 0, stream>>>(
                    input.get(), packed.get(), columns / 32);
        }
        if constexpr (candidate == Encoding::q4_k) {
            const auto stride = columns / 256 * 144;
            project_q4_k<<<(rows + threads / 32 - 1) / (threads / 32), threads, 0, stream>>>(
                    mirror ? q4_mirror.get() : q4.get(), columns, rows, stride, packed.get(), output.get());
        } else if constexpr (candidate == Encoding::q4_0) {
            constexpr auto block = layout(Encoding::q4_0);
            cuda_quant::project_rows<Encoding::q4_0, threads / 32, block.values, block.bytes>
                    <<<(rows + threads / 32 - 1) / (threads / 32), threads, 0, stream>>>(
                    mirror ? q4_mirror.get() : q4.get(), columns, rows, columns / block.values * block.bytes,
                    packed.get(), output.get());
        } else if (source.encoding == Encoding::q8_0) {
            launch<Encoding::q8_0, lanes>(stream, mirror);
        } else if constexpr (paired_q6) {
            constexpr auto packed_rows = cuda_quant::q6_threads / cuda_quant::q6_row_lanes;
            cuda_quant::project_q6_pairs<<<(rows + packed_rows - 1) / packed_rows, cuda_quant::q6_threads, 0, stream>>>(
                    mirror ? gguf_mirror.get() : gguf.get(), columns, rows, row_size(Encoding::q6_k, columns),
                    packed.get(), output.get());
        } else {
            launch<Encoding::q6_k, lanes>(stream, mirror);
        }
    }

    template<Encoding encoding, unsigned lanes>
    void launch(cudaStream_t stream, bool mirror) const {
        if constexpr (lanes == 0) {
            constexpr auto block = layout(encoding);
            cuda_quant::project_rows<encoding, threads / 32, block.values, block.bytes>
                    <<<(rows + threads / 32 - 1) / (threads / 32), threads, 0, stream>>>(
                    mirror ? gguf_mirror.get() : gguf.get(), columns, rows, columns / block.values * block.bytes,
                    packed.get(), output.get());
        } else {
            cuda_quant::project_planar<encoding, lanes, threads>
                    <<<(rows + threads / lanes - 1) / (threads / lanes), threads, 0, stream>>>(
                    mirror ? planar_mirror.get() : planar.get(), columns, rows, packed.get(), output.get());
        }
    }

    void prepare_four_bit(Encoding candidate, const char * path = nullptr) {
        const auto stride = row_size(candidate, columns);
        q4_reference.resize(stride * rows);
        if (candidate == Encoding::q4_k) {
            std::ifstream raw(path, std::ios::binary);
            if (!raw.read(reinterpret_cast<char *>(q4_reference.data()), q4_reference.size()) || raw.peek() != EOF) {
                throw std::runtime_error("Q4_K diagnostic tensor has the wrong byte count");
            }
        } else {
            std::vector<float> decoded(columns);
            for (unsigned row = 0; row < rows; ++row) {
                decode_row(source.encoding, source.row(row), decoded);
                encode_q4_0(decoded, std::span(q4_reference).subspan(row * stride, stride));
            }
        }
        q4 = device<std::uint8_t>(q4_reference.size());
        q4_mirror = device<std::uint8_t>(q4_reference.size());
        check(cudaMemcpy(q4.get(), q4_reference.data(), q4_reference.size(), cudaMemcpyHostToDevice));
        check(cudaMemcpy(q4_mirror.get(), q4.get(), q4_reference.size(), cudaMemcpyDeviceToDevice));
    }

    double error(Encoding candidate = Encoding::f32) const {
        std::vector<float> prediction(rows), weights(columns);
        check(cudaMemcpy(prediction.data(), output.get(), rows * sizeof(float), cudaMemcpyDeviceToHost));
        double diff = 0, base = 0;
        for (unsigned row = 0; row < rows; row += std::max(1u, rows / 128)) {
            if (candidate != Encoding::f32) {
                const auto stride = row_size(candidate, columns);
                decode_row(candidate, std::span(q4_reference).subspan(row * stride, stride), weights);
            } else {
                decode_row(source.encoding, source.row(row), weights);
            }
            double reference = 0;
            for (unsigned col = 0; col < columns; ++col) {
                reference += double(weights[col]) * activations[col];
            }
            diff += std::pow(reference - prediction[row], 2);
            base += reference * reference;
        }
        return std::sqrt(diff / base);
    }
};

template<unsigned lanes, Encoding candidate = Encoding::f32, bool paired_q6 = false>
void measure(const Matrix & first, const Matrix & second, cudaStream_t stream, cudaEvent_t begin, cudaEvent_t end) {
    constexpr bool four_bit = candidate != Encoding::f32;
    first.project<lanes, candidate, paired_q6>(stream);
    second.project<lanes, candidate, paired_q6>(stream);
    check(cudaStreamSynchronize(stream));
    const auto error = std::max(first.error(candidate), second.error(candidate));
    if (!(error < 2e-4)) {
        throw std::runtime_error("projection differs from decoded GGUF rows");
    }
    std::array<float, 5> times;
    for (auto & elapsed : times) {
        check(cudaEventRecord(begin, stream));
        for (unsigned i = 0; i < iterations; ++i) {
            first.project<lanes, candidate, paired_q6>(stream, false, i % 2);
            second.project<lanes, candidate, paired_q6>(stream, false, i % 2);
        }
        check(cudaGetLastError());
        check(cudaEventRecord(end, stream));
        check(cudaEventSynchronize(end));
        check(cudaEventElapsedTime(&elapsed, begin, end));
    }
    std::ranges::sort(times);
    const auto traffic = four_bit ? first.q4_reference.size() + second.q4_reference.size() :
            first.source.bytes.size() + second.source.bytes.size();
    const auto name = candidate == Encoding::q4_k ? "Q4_K" : "Q4_0";
    if constexpr (four_bit) {
        std::cout << name << " candidate, relative RMS vs original weights " << first.error() << " QKV, "
                  << second.error() << " SSM output\n";
    }
    std::cout << (paired_q6 ? "paired Q6_K" : four_bit ? name : lanes ? "planar " + std::to_string(lanes) + " lanes" : "GGUF")
              << ", pair median " << times[2] * 1000 / iterations
              << " us, minimum " << times[0] * 1000 / iterations << " us, logical "
              << double(traffic) * iterations / (times[2] * 1e6) << " GB/s, relative RMS " << error << '\n';
}

void transfer(const Matrix & matrix, cudaStream_t stream) {
    float * allocation = nullptr;
    const auto count = std::max(matrix.columns, matrix.rows);
    check(cudaMallocHost(&allocation, count * sizeof(float)));
    const std::unique_ptr<float, FreeHost> host(allocation);
    std::copy(matrix.activations.begin(), matrix.activations.end(), host.get());
    std::array<double, iterations> times;
    for (auto & elapsed : times) {
        const auto start = std::chrono::steady_clock::now();
        check(cudaMemcpyAsync(matrix.input.get(), host.get(), matrix.columns * sizeof(float), cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(host.get(), matrix.output.get(), matrix.rows * sizeof(float), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    }
    std::ranges::sort(times);
    std::cout << "Pinned " << matrix.columns * sizeof(float) << " B upload + " << matrix.rows * sizeof(float)
              << " B download + host wait median " << times[iterations / 2] << " us\n";
}

void check_greedy_reduction() {
    constexpr unsigned length = 248320;
    constexpr auto blocks = cuda_control::logit_blocks;
    std::vector<float> scores(length, -1000.0f);
    auto input = device<float>(length);
    auto partial = device<cuda_control::BestLogit>(blocks);
    auto output = device<unsigned>(1);
    const auto selected = [&] {
        check(cudaMemcpy(input.get(), scores.data(), length * sizeof(float), cudaMemcpyHostToDevice));
        cuda_control::best_logits<<<blocks, cuda_control::threads>>>(input.get(), length, partial.get());
        cuda_control::best_token<<<1, blocks>>>(partial.get(), output.get());
        check(cudaGetLastError());
        unsigned token;
        check(cudaMemcpy(&token, output.get(), sizeof(token), cudaMemcpyDeviceToHost));
        return token;
    };
    scores[199999] = -1.0f;
    scores[991] = -1.0f;
    if (selected() != 991) {
        throw std::runtime_error("greedy reduction did not keep the earlier tied token");
    }
    scores.back() = std::numeric_limits<float>::quiet_NaN();
    if (selected() != ~0u) {
        throw std::runtime_error("greedy reduction did not report a nonfinite score");
    }
    std::cout << "CUDA greedy reduction passed ties and nonfinite logits across " << length << " scores, "
              << allocated << " CUDA allocation bytes\n";
}
}

int main(int argc, char ** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--greedy-reduction") {
        check_greedy_reduction();
        return 0;
    }
    const bool q4_0 = argc == 3 && std::string_view(argv[2]) == "--q4";
    const bool q4_k = argc == 5 && std::string_view(argv[2]) == "--q4-k";
    if (argc != 2 && !q4_0 && !q4_k) {
        throw std::runtime_error("usage: qwen35b_rtx_projection {MODEL.gguf [--q4|--q4-k QKV.raw OUT.raw]|--greedy-reduction}");
    }
    const ModelArchive model(argv[1]);
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, 0));
    if (properties.major != 12 || properties.minor != 0) {
        throw std::runtime_error("the check requires the target RTX with SM 12.0");
    }
    Matrix qkv(model.tensor("blk.0.attn_qkv_gate.weight"));
    Matrix out(model.tensor("blk.0.ssm_out.weight"));
    std::cout << properties.name << ", L2 " << properties.l2CacheSize << " bytes, CUDA allocation " << allocated
              << " bytes, layer 0 pair " << qkv.columns << 'x' << qkv.rows << " and " << out.columns << 'x' << out.rows
              << ", alternating two GPU copies to exceed L2" << std::endl;
    cudaStream_t stream;
    cudaEvent_t start, end;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    measure<0>(qkv, out, stream, start, end);
    measure<0, Encoding::f32, true>(qkv, out, stream, start, end);
    measure<8>(qkv, out, stream, start, end);
    measure<16>(qkv, out, stream, start, end);
    measure<32>(qkv, out, stream, start, end);
    if (q4_0) {
        qkv.prepare_four_bit(Encoding::q4_0);
        out.prepare_four_bit(Encoding::q4_0);
        std::cout << "With Q4_0 candidate, CUDA allocation " << allocated << " bytes\n";
        measure<32, Encoding::q4_0>(qkv, out, stream, start, end);
    } else if (q4_k) {
        qkv.prepare_four_bit(Encoding::q4_k, argv[3]);
        out.prepare_four_bit(Encoding::q4_k, argv[4]);
        std::cout << "With Q4_K candidate, CUDA allocation " << allocated << " bytes\n";
        measure<32, Encoding::q4_k>(qkv, out, stream, start, end);
    }
    transfer(qkv, stream);
    check(cudaEventDestroy(end));
    check(cudaEventDestroy(start));
    check(cudaStreamDestroy(stream));
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
