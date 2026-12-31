#!/usr/bin/env bash
set -eo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "${QWEN35B_ONEAPI:-/opt/intel/oneapi/setvars.sh}" >/dev/null
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
snapshot=${QWEN35B_SNAPSHOT:-"$HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c"}
model="$snapshot/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
engram="$snapshot/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
projector="$snapshot/mmproj-BF16.gguf"
command=${1:-serve}
if [[ $# -gt 0 ]]; then shift; fi
if [[ "$command" == pack-experts ]]; then
    QWEN35B_EXPERT_PACK=${QWEN35B_EXPERT_PACK-"$root/build/expert-pack.bin"}
    exec "$root/build/qwen35b" "$command" "$model" "${1:-$QWEN35B_EXPERT_PACK}"
fi
if [[ "$command" == check-cpu-experts ]]; then
    exec "$root/build/qwen35b_cpu_experts" "$model" "${1:-12}" "${@:2}"
fi
if [[ "$command" == check-intel-experts ]]; then
    exec "$root/build/qwen35b_intel_experts" "$model"
fi
if [[ "$command" == check-rtx-projection ]]; then
    exec "$root/build/qwen35b_rtx_projection" "$model" "$@"
fi
if [[ "$command" == check-rtx-layer ]]; then
    exec "$root/build/qwen35b_rtx_layer" "$model" "$@"
fi
if [[ "$command" == check-rtx-prefill ]]; then
    if [[ $# == 1 ]]; then
        exec "$root/build/qwen35b_rtx_prefill" "$model" "$engram" "$1"
    fi
    exec "$root/build/qwen35b_rtx_prefill" "$model"
fi
if [[ "$command" == check-rtx-attention-tiles ]]; then
    exec "$root/build/qwen35b_rtx_attention_tiles" "$@"
fi
if [[ "$command" == check-rtx-greedy-reduction ]]; then
    exec "$root/build/qwen35b_rtx_projection" --greedy-reduction
fi
if [[ "$command" == serve ]]; then
    export QWEN35B_PREDICTOR_DIR=${QWEN35B_PREDICTOR_DIR-"$root/build"}
fi
if [[ "$command" == serve && $# == 0 ]]; then set -- "${QWEN35B_PORT:-8080}"; fi
exec "${QWEN35B_BINARY:-$root/build/qwen35b}" "$command" "$model" "$engram" "$projector" "$@"
