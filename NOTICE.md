# Source and dependency notices

Original project material is covered by [Ekansh Jain’s MIT license](LICENSE). The upstream notice below remains separately applicable. Retain both when redistributing the combined source.

## File classification

These rules apply to the source files in this repository.

| File | Treatment | Basis |
| --- | --- | --- |
| `src/format_codebooks.inc` | ggml only, full upstream MIT | Three table bodies from [ggml-common.h](https://github.com/ggml-org/llama.cpp/blob/2bbde6cd123cb9e344cb7fe4f58746c7f28a204d/ggml/src/ggml-common.h#L1055-L1160) wrapped as a C++ aggregate. |
| `src/weight_codec.cpp` | Mixed, both full MIT notices | The engine wrapper directly includes the ggml data in weight_tables(). Attribution covers the included values. |
| `src/byte_pair_text.cpp` | Mixed as a precaution, both full MIT notices | [Qwen4 mapping](https://github.com/ggml-org/llama.cpp/blob/2bbde6cd123cb9e344cb7fe4f58746c7f28a204d/src/llama-vocab.cpp#L2915-L2919) selects [the same rule sequence](https://github.com/ggml-org/llama.cpp/blob/2bbde6cd123cb9e344cb7fe4f58746c7f28a204d/src/llama-vocab.cpp#L600-L614) for contractions, letters and marks, numbers, punctuation and whitespace. Local ICU regex and upstream combinator code differ. Shared model rules do not establish who wrote the local implementation. |
| `LICENSE` | Project MIT | Original project terms. |
| `NOTICE.md` | Combined documentation | Project commentary under the root license and exact upstream notice below. |
| All remaining inventory paths | Project MIT for original portions | No additional distinctive upstream source identified in this comparison. External names, formats and third-party rights remain with their holders. |

## Provenance and limits

Pinned llama.cpp revision `2bbde6cd123cb9e344cb7fe4f58746c7f28a204d`. The initializer comes directly from iq3xxs_grid (256), iq3s_grid (512) and kvalues_iq4nl (16), in that order. The SHA-256 of ggml-common.h is `3b434c853ae2eebaa437f0ca094fc78f863060b51b9684b41259579b90318674`. The earlier file described probing an unidentified decoder. All 784 ordered values matched before replacement. This establishes the source of the current initializer only.

The review compared overlapping sequences of 20 lexical tokens against selected source extensions under ggml, src and include at the pin. Other matches included standard loops, SIMD lane indices, API calls, test timing and exception handling. The [reference decoders](https://github.com/ggml-org/llama.cpp/blob/2bbde6cd123cb9e344cb7fe4f58746c7f28a204d/ggml/src/ggml-quants.c#L2690-L2877) expand blocks using grid and sign lookups. The local weight_codec.hpp reads individual packed values. CPU, CUDA and Intel consumers use supplied tables or unpack fields. Shared bit positions, encoding IDs and scale arithmetic alone were not treated as evidence of copied implementation. This review cannot establish authorship, detect every rewrite or clear prior versions, embedded test fixtures or unrelated third-party sources.

## [Upstream license](https://github.com/ggml-org/llama.cpp/blob/2bbde6cd123cb9e344cb7fe4f58746c7f28a204d/LICENSE)

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## External components

No dependencies, weights or executables are bundled. CMake optionally fetches [CUTLASS](https://github.com/NVIDIA/cutlass/tree/v4.5.3) under BSD-3-Clause. Retain the exact release's LICENSE.txt and applicable notices when distributing its code or resulting binaries.

Review installed versions and redistribution terms separately for CUDA, cuBLAS, oneAPI and compiler runtimes, Boost, OpenSSL, ICU, libpng, zlib and zstd. The Python examples use optional external packages including the OpenAI SDK. This inventory does not clear binary redistribution.

The [Unsloth model card](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) lists Apache-2.0. Verify the upstream terms for the actual weights, projector and Engram files separately. Model terms do not license this engine. Product names identify compatible components.
