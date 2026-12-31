cmake_minimum_required(VERSION 3.25)
set(CMAKE_CUDA_ARCHITECTURES 120-real CACHE STRING "RTX 5060 CUDA architecture")
project(qwen35b LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 23)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
find_package(CUDAToolkit 13.4 REQUIRED)
find_package(ICU REQUIRED COMPONENTS uc i18n)
find_package(Boost REQUIRED)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
find_package(PNG REQUIRED)
find_library(ZSTD_LIBRARY NAMES zstd REQUIRED)
find_package(Threads REQUIRED)
include(CTest)
include(FetchContent)
option(QWEN35B_TENSOR_CORES "Build the CUTLASS projection for the embedded drafter" ON)

add_library(qwen_cpu STATIC
    src/host_budget.cpp
    src/model_archive.cpp
    src/weight_codec.cpp
    src/attention_history.cpp
    src/recurrent_state.cpp
    src/cpu_workers.cpp
    src/cpu_experts.cpp
    src/expert_pack.cpp
    src/expert_weights.cpp)
target_include_directories(qwen_cpu PUBLIC include)
set_property(SOURCE src/attention_history.cpp APPEND PROPERTY INCLUDE_DIRECTORIES "${CUDAToolkit_INCLUDE_DIRS}")
target_link_libraries(qwen_cpu PRIVATE Threads::Threads)
target_compile_options(qwen_cpu PRIVATE -march=native -Wall -Wextra -Wpedantic)
set_source_files_properties(src/cpu_experts.cpp PROPERTIES COMPILE_OPTIONS "-fp-model=precise;-ffp-contract=off")

add_library(qwen_core STATIC
    src/text_layers.cpp
    src/text_inference.cpp
    src/prompt_cache.cpp
    src/agent_batch.cpp
    src/byte_pair_text.cpp
    src/expert_executor.cpp
    src/rtx_arena.cpp
    src/rtx_attention.cu
    src/rtx_device.cu
    src/route_merge.cu)
target_link_libraries(qwen_core PUBLIC qwen_cpu PRIVATE Boost::headers CUDA::cudart CUDA::cublas ICU::uc ICU::i18n ${ZSTD_LIBRARY})
target_compile_options(qwen_core PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-march=native;-Wall;-Wextra;-Wpedantic>")

if(QWEN35B_TENSOR_CORES)
    FetchContent_Declare(cutlass
        URL https://codeload.github.com/NVIDIA/cutlass/tar.gz/refs/tags/v4.5.3
        URL_HASH SHA256=9ab6927b4749e4243163cee2ade3fec34ef3c3b8ec740cf8878d7314795fab1c
        SOURCE_SUBDIR unused)
    FetchContent_MakeAvailable(cutlass)
    target_sources(qwen_core PRIVATE src/tensor_core.cu)
    target_include_directories(qwen_core SYSTEM PRIVATE "${cutlass_SOURCE_DIR}/include")
    target_compile_definitions(qwen_core PRIVATE QWEN35B_TENSOR_CORES=1)
    set_source_files_properties(src/tensor_core.cu PROPERTIES COMPILE_OPTIONS "--expt-relaxed-constexpr")
endif()

add_library(qwen_protocol STATIC src/chat_tools.cpp src/responses.cpp src/response_schema.cpp src/reasoning_state.cpp)
target_link_libraries(qwen_protocol PUBLIC Boost::headers Threads::Threads OpenSSL::Crypto)
add_executable(qwen35b src/main.cpp src/local_service.cpp src/image_projector.cpp src/image_pixels.cpp)
target_link_libraries(qwen35b PRIVATE qwen_core qwen_protocol PNG::PNG)

install(TARGETS qwen35b RUNTIME DESTINATION bin)

if(BUILD_TESTING)
    add_executable(qwen35b_host_hybrid tests/host_hybrid.cpp)
    target_link_libraries(qwen35b_host_hybrid PRIVATE qwen_cpu Threads::Threads)
    add_test(NAME qwen35b_host_hybrid COMMAND qwen35b_host_hybrid)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_executable(qwen35b_route_predictor tests/route_predictor.cpp)
    target_link_libraries(qwen35b_route_predictor PRIVATE qwen_cpu Threads::Threads)
    add_test(NAME qwen35b_route_fixture COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/host_vocab.py ${PROJECT_BINARY_DIR}/route-vocab.bin)
    set_tests_properties(qwen35b_route_fixture PROPERTIES FIXTURES_SETUP route_vocab)
    add_test(NAME qwen35b_route_predictor COMMAND qwen35b_route_predictor ${PROJECT_BINARY_DIR}/route-vocab.bin ${PROJECT_BINARY_DIR}/route-predictor-test)
    set_tests_properties(qwen35b_route_predictor PROPERTIES FIXTURES_REQUIRED route_vocab TIMEOUT 45)
    add_executable(qwen35b_tests tests/correctness.cpp)
    target_link_libraries(qwen35b_tests PRIVATE qwen_cpu)
    add_test(NAME qwen35b_host COMMAND qwen35b_tests)
    add_executable(qwen35b_cpu_decode tests/cpu_decode.cpp)
    target_link_libraries(qwen35b_cpu_decode PRIVATE qwen_cpu)
    add_test(NAME qwen35b_cpu_decode COMMAND qwen35b_cpu_decode)
    add_executable(qwen35b_chat_tools tests/chat_tools.cpp)
    target_link_libraries(qwen35b_chat_tools PRIVATE qwen_protocol)
    add_test(NAME qwen35b_chat_tools COMMAND qwen35b_chat_tools)
    add_executable(qwen35b_responses tests/responses.cpp)
    target_link_libraries(qwen35b_responses PRIVATE qwen_protocol)
    add_test(NAME qwen35b_responses COMMAND qwen35b_responses)

    add_executable(qwen35b_cpu_experts tests/cpu_experts.cpp)
    target_link_libraries(qwen35b_cpu_experts PRIVATE qwen_cpu)

    add_executable(qwen35b_rtx_projection tests/rtx_projection.cu)
    target_link_libraries(qwen35b_rtx_projection PRIVATE qwen_cpu CUDA::cudart)

    add_executable(qwen35b_rtx_layer tests/rtx_layer.cpp)
    target_link_libraries(qwen35b_rtx_layer PRIVATE qwen_core CUDA::cudart)

    add_executable(qwen35b_rtx_prefill tests/rtx_prefill.cpp)
    target_link_libraries(qwen35b_rtx_prefill PRIVATE qwen_core CUDA::cudart)

    add_executable(qwen35b_rtx_attention_tiles tests/rtx_attention_tiles.cpp)
    target_link_libraries(qwen35b_rtx_attention_tiles PRIVATE qwen_core CUDA::cudart)

    add_executable(qwen35b_intel_experts tests/intel_experts.cpp src/intel_device.cpp)
    target_compile_options(qwen35b_intel_experts PRIVATE -fsycl)
    target_link_options(qwen35b_intel_experts PRIVATE -fsycl)
    target_link_libraries(qwen35b_intel_experts PRIVATE qwen_cpu)
endif()
