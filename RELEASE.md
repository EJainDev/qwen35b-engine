# Source release and 32K benchmark

This distribution contains source only. Keep the [MIT license](LICENSE) and [ggml attribution](NOTICE.md) together. Weights, binaries, dependencies and local state are separate.

## Matched greedy comparison

The baseline ran first, then the release build. Each process handled two sequential requests on the same engine. Each request rebuilt attention history from 32,768 real prompt tokens drawn from repetitive numbered records. The second request could reuse resident weights and engine caches. The first request had no guaranteed cold OS cache.

**All four outputs matched token for token**, including all 64 generated IDs per request. This tests one greedy input. It establishes neither model quality nor equality of logits, routing decisions or sampled outputs.

| Binary | Request | Prefill (s) | Prefill (tokens/s) | TTFT (s) | Decode (s) | Decode (tokens/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 1 | 45.5812 | 718.893 | 46.1014 | 0.991678 | 63.5287 |
| Baseline | 2 | 36.2808 | 903.178 | 36.2820 | 0.895365 | 70.3624 |
| Release | 1 | 41.7438 | 784.980 | 42.2540 | 1.01305 | 62.1884 |
| Release | 2 | 36.5489 | 896.553 | 36.5502 | 0.960399 | 65.5977 |

TTFT measures engine time to first token. Decode covers the remaining 63 tokens. These are single-stream CLI measurements and exclude HTTP overhead. The release had lower first-request TTFT, slightly higher second-request TTFT and lower decode throughput on both requests.

### Memory and power

| Process | Peak RSS (GiB) | Peak VRAM (GiB) | Loaded samples | GPU draw (W) | Power limit (W) | SM clock (MHz) | GPU temp (°C) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 14.875 | 7.355 | 84 | 66.85 | 67.13 | 2,280 | 68 |
| Release | 15.068 | 7.355 | 89 | 64.31 | 65.00 | 2,220 | 71 |

Memory columns report the largest observed process values across both requests, from Linux VmHWM and NVIDIA per-process memory samples. VRAM includes the reserved arena. Sampling can miss peaks. Allow extra capacity for the OS, libraries and other workloads.

GPU readings are medians over samples with the process present and GPU utilization at least 50%. On the RTX 5060 Laptop GPU the dynamic power limit ranged from 60 to 80 W for both processes. Median draw was 2.54 W lower during the release run. Clocks and temperatures also differed. One ordered pair under varying power cannot isolate a software speedup or establish energy savings.

## Repeat the workload

Follow the [build and asset instructions](README.md#build-and-install). For the paired check, supply a compatible baseline executable in `OLD`, set `QWEN35B_SNAPSHOT` to the pinned snapshot root and use a fresh output directory. The historical baseline is external. Run from the source root with oneAPI initialized and exclusive, authorized GPU access.

```bash
s="${QWEN35B_SNAPSHOT:?set the snapshot root}"
python3 tests/release_benchmark.py \
  --old "${OLD:?set the baseline path}" --new build/qwen35b \
  --model "$s/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf" \
  --engram "$s/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file" \
  --projector "$s/mmproj-BF16.gguf" --output logs/matched-32k \
  --tokens 64 --repeats 2 --prompt-tokens 32768 --gpu-authorized
```

The runner generates the fixture, clears inherited QWEN35B settings and selects one agent, predictor off, draft depth 0, temperature 0, top-k 1, top-p 1 and seed 42. Check `exact_greedy_output_parity` in `logs/matched-32k/report.json` and verify two complete 64-ID arrays per binary. The sampled guards stop a process above 22 GB RSS or 8 GiB VRAM. They cannot enforce hard limits.

To run only the release workload without the old binary, generate the same fixture and invoke the launcher in a fresh shell with the snapshot configured.

```bash
python3 - <<'PY'
from pathlib import Path
with Path("records-32k.txt").open("x", encoding="utf-8") as f:
    for i in range(32768):
        f.write(f"Record {i:05d}. The scheduler reads the next task and records the result. Each worker checks its input before processing a batch.\n")
    f.write("List the steps clearly.\n1.")
PY
QWEN35B_AGENTS=1 QWEN35B_PREDICTOR=0 QWEN35B_BENCHMARK_MTP=0 \
  ./run.sh benchmark 64 2 --prompt-file records-32k.txt --prompt-tokens 32768 \
  --draft-depth 0 --temperature 0 --top-k 1 --top-p 1 --seed 42
```

Power telemetry was collected separately. Sample GPU utilization, draw, current power limit, SM clock and temperature alongside process IDs. For a performance study, repeat in both orders under comparable power and thermal conditions.

### SHA-256 identifiers

```text
5a0a1405dfc7715f03393837e9be4a7dd940fc7331db0287f45d5158ecd14c7a  baseline
a3f75eb5f07969adfe32a2253807d3b503cce1695c5c30e3954f482581a477f2  release
5cbe8dc96bb791e3687b20f799fe84fea7f747f8ba5626793e4c07f0cf537717  full prompt file
5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb  trunk
0d6fdae2bf06db3dc0275cc307f147b2b4f74d0c1406f22713a6ee45ce4e31ec  Engram
db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e  projector
```

## Verified gates

- [x] Linux Release compilation/link, oneAPI icpx 2026.2 and CUDA 13.4 targeting sm_120, using CUTLASS 4.5.3.
- [x] Seven host CTest gates: host correctness, CPU decoder, Chat and Responses, plus the hybrid-state fixture, predictor vocabulary fixture, and predictor worker persistence.
- [x] CPU hybrid checkpoint branch versus cold replay at seven lengths (3, 31, 32, 63, 1023, 1024, 1025). This exercises actual CPU SparseAttention, CausalFilter and DeltaMemory, including rotary-coordinate preservation and concurrent host ledger charges; it does not instantiate a full model or exercise the CUDA cache.
- [x] Predictor synthetic convergence, graceful-shutdown save, reload and invalid checkpoint reset at distances 1, 2 and 39 (skips 0, 1, 38). Synthetic labels do not establish real routing quality.
- [x] Host HTTP protocol socketpair fixture: dispatch, admission, error handling, Chat SSE, Responses replay, disconnect using a stub engine.
- [x] Model-free CUDA correctness on GeForce RTX 5060 Laptop GPU: greedy reduction preserves earlier tied token and rejects nonfinite scores across 248,320 logits; stable top-512 pool selection across 262,144 pools with score ties. The tests report 994,820 and 2,145,279 CUDA allocation bytes respectively, not total model VRAM.
- [x] Source-only archive explicit inventory, path/content checks and per-file checksum verification. The MIT notice, codebook attribution and tokenizer attribution are retained.

## Remaining full-model checks

- [ ] Compare expert IDs, coefficients and numerical drift across varied inputs and controlled cache states.
- [ ] Exercise actual page edges, branch forks, dropped requests and consecutive long requests. Use real 128K+ prompts before 1M. Record ledger peak, RSS, pinned bytes, device arena high water and capacity for 1–4 active leases.
- [ ] Exercise failed and late transfers under contention, real routing accuracy, idle saves and restored predictors.
- [ ] Measure inter-token latency and aggregate throughput under concurrent HTTP traffic. See `python3 tests/release_service.py --help` for the service checks.

## Source review

| Area | Invariant and changes | Remaining risk |
| --- | --- | --- |
| Managed host allocations | 22,000,000,000 bytes less 268,435,456 reserved leaves 21,731,564,544 chargeable. C++ allocation and pinning now reject oversized alignment or byte counts before rounding. Dense mapped reads are charged until successful discard. | The ledger excludes driver internals, allocator retention, stacks, foreign allocations and OS cache. The reserve is an allowance. Measure RSS separately. |
| History | One 1,024-page pool. A 1,024-position page costs 10 × 2 × 296 × 1,024 = 6,062,080 KV bytes. At 896 host and 128 device pages the respective payloads are 5,431,623,680 and 775,946,240 bytes. Pooled FP8 adds 335,544,320 device bytes, plus 10,240 raw ring bytes per slot. Added layout and sparse-layer guards. | Tables, hot cache, recurrent state, temporary buffers and optional draft storage are extra. Allocation pressure can reject requests. A storage limit says nothing about long-context quality. |
| Prefix eviction | Inactive unreserved owners are eligible. Skip optional snapshots that cannot fit beside the protected prefix. Account for the draft layer in future growth arithmetic, although normal draft mode bypasses snapshots. | Reservations protect logical length. They do not preallocate physical memory. Test pressure, branch replay, disconnects and stale idle pages. |
| Weights | Trunk expert buffers are owned and populated with pread. The draft block is skipped in serving. Dense tensors retain mappings. Random Engram rows use file reads. Check actual expert bytes via health. Zero axes now fail early. | File size of a diagnostic pack differs from serving bytes. Resident buffers are not a guarantee against OS swapping. Only trusted model files are supported. |
| Expert scheduling | The router supplies IDs and coefficients. Hints compete for transfers. Queue allocation failure now declines scheduling before publication. Six admission slots are reserved up front. Failed or late demand submission keeps the CPU route. | DMA already submitted cannot be cancelled. Device execution faults may still abort a request. Timing estimates and placement parity remain unverified. |
| Online predictor | Dirty heads get a timed save even after traffic stops. Existing step tags, validation, atomic rename and shutdown join remain. | Abrupt exits can lose recent updates. One writer per directory and model is assumed. Checkpoints are local learned state. No speed or accuracy claim. |
| API and CLI | Port range is checked before weight reads. Worker exceptions during setup, failure reporting or logging now release the client slot. A connection can close if a 503 cannot be serialized. | No authentication. Severe process-wide pressure, including listener allocation failure, may still interrupt service. |
