#!/usr/bin/env bash
set -eo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
oneapi=${QWEN35B_ONEAPI:-/opt/intel/oneapi/setvars.sh}
cuda=${QWEN35B_NVCC:-/usr/local/cuda/bin/nvcc}
source "$oneapi"
cmake -S "$root" -B "$root/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx \
    -DCMAKE_CUDA_COMPILER="$cuda" -DCMAKE_CUDA_HOST_COMPILER=g++ "$@"
cmake --build "$root/build" --parallel "${QWEN35B_JOBS:-4}"
ctest --test-dir "$root/build" -R '^qwen35b_' --output-on-failure
