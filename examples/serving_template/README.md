# Porting a local serving engine

Start with `python3 examples/serving_template/mock.py` from the repository root (Python 3.10+, no dependencies). Copy the directory for a new port. Implement `Adapter` in place of `Fake` and keep the boundary, isolation and cleanup assertions with fixtures for your vocabulary. The example is a serial contract test. It has no network layer, weights or production scheduler. Its role strings and byte IDs are toy data.

## Establish a model contract

Record the following in a versioned manifest for each deployment.

| Setting | How to choose and verify it |
| --- | --- |
| Identity | Pin weight and projector hashes, shard order, tokenizer revision, chat template, runtime build and state format. Advertise the actual served alias. Change the cache revision on any incompatible change. |
| Positions | Derive the trained and runtime limits, position encoding, sliding windows, recurrent state and image expansion from the model. Require prompt positions plus reserved output to fit per slot. Reject overflow before projection or device allocation. The [Qwen server](../../README.md#parallel-qwen4-agents) divides 1,048,576 positions among active generations in whole 1,024-position pages. Four active generations get 262,144 positions each. These are storage limits. Validate quality separately. |
| Assets | List required and optional components, special IDs and stop conditions. Reject missing shards, inconsistent dimensions and unsupported quant blocks before accepting traffic. |
| Execution | Record CPU features, memory bandwidth, NUMA layout, device names and memory, supported kernels, driver versions, thread and slot counts, batch limits and fallback policy. |
| Capabilities | Enable text, images, reasoning, tools, logprobs and structured formats separately after reference checks. Reject unsupported options explicitly. |

## Replace the model-specific parts

1. Start around `src/model_archive.cpp` and `src/weight_codec.cpp`. For GGUF map metadata, tensor names, axes, aligned offsets, row strides, block sizes, scales and zero points. Validate arithmetic against file lengths and decode sample rows against an independent reference. Keep files read-only mapped for the lifetime of every span. For a different container supply its own checked loader. Qwen's Engram shard, sparse experts, recurrent layers and optional draft head are architecture choices.
2. Replace `src/byte_pair_text.cpp` and the prompt builder in `src/local_service.cpp` as needed. Freeze exact input IDs from the reference tokenizer for multilingual text, whitespace, empty history, BOS/EOS, multi-turn messages, tools and reasoning. Encode each control marker exactly once. For vision, implement pixel normalization, tiling, placeholder count and projector shape in the image adapter. Count positions without running projection. Reject images on a text-only backend.
3. Implement `open`, `step` and `close` behind the production equivalent of `TextInference::complete`. Restore only a verified checkpoint, prefill the suffix, then decode one row per ready sequence. Keep RNG, sampler settings, stop state, logits and position counters per request. Deliver scores before the corresponding token. Suppress EOS and count generated reasoning against the limit. Poll cancellation between tiles and decode steps. Release scratch, leases and invalid partial state on every exit. The mock saves only the original prompt. A real checkpoint needs KV, recurrent/filter state and any last hidden row required to resume.
4. Start with one correct backend. CPU paths need vectorized row decoding and a bounded worker pool. GPU paths need supported attention and quant kernels, explicit transfer dependencies and synchronized buffer lifetimes. For mixed devices measure transfer and synchronization cost before offloading. Budget resident weights, workspace, staging, vision, cache snapshots and per-slot state together. For ordinary uncompressed KV estimate bytes as layers × positions × KV heads × head width × 2 × element bytes per slot. Adjust per layer for grouped attention, compression, sliding windows or state-space layers. Reduce concurrency or tile size first when capacity is tight. Validate quantization and speculative decoding independently against the agreed reference.

## Preserve the serving contract

Reuse the HTTP flow in `src/local_service.cpp`, Responses store in `src/responses.cpp` and schema checks in `src/response_schema.cpp` after replacing model literals, vocabulary bounds, tool grammar, limits and sampling defaults. The Python example does not plug into these C++ classes automatically.

- Authenticate outside this single-user loopback design. Partition stored response IDs, replay, prompt encodings and checkpoints by authorized scope. Never treat a client-supplied cache key as authorization. Compare exact canonical IDs and image identity before restoring. Clear stale affinity after errors. Separate response retention from KV reuse.
- Bound clients, request bytes, queue age, replay readers, retained data and individual writes. Return structured errors before committing headers. Reserve capacity for cancellation and polling. Atomically lease a free slot, respect explicit pins and use prefix reuse only among eligible slots. Preserve order within a request. Rotate prefill shares and admit decode between tiles. Batch compatible shapes and sampling modes. Keep blocking network sends outside device locks.
- Buffer incomplete UTF-8 and possible stop suffixes. For Chat emit role, content or tool deltas, one finish reason, optional usage and one [DONE]. For Responses sequence named events, end with the matching terminal snapshot and resume strictly after a cursor. Distinguish client disconnect from explicit cancellation of a retained background job. Limit slow readers and expire invalid cursors. Never send a second HTTP response on an open stream.

## Validation gates

Run the mock first, then the included host-side CTest suite for the Qwen engine. Port the synthetic vocabulary and fake callbacks along with the real adapter. Test malformed requests, exact boundaries, lease cleanup, cancellation races, slow readers, stored continuation, tool deltas, Unicode and cross-scope cache misses.

Only on a separately authorized, idle deployment, compare reference logits and greedy IDs, seeded sampling, long-context retrieval, tool JSON and image fixtures. Exercise consecutive near-full requests, mixed short and long clients, disconnects, saturation and recovery. Compare identical prompts and revisions in both orders, with equal warmups and cache state. Track actual positions, prefill and decode tokens/s separately, queue and first-token latency, per-client p95, peak host/device memory, errors and quality. A faster run with lost outputs, reduced context or starved clients fails.

For this repository, save executables built from the exact initial working tree and candidate as absolute paths in BASE and CAND. Supply four fixed UTF-8 files. Run later from the repository root with the same snapshot, drivers and environment.

```sh
set -eu
: "${BASE:?}" "${CAND:?}"
d=$(mktemp -d logs/serving-ab-XXXXXX)
sha256sum "$BASE" "$CAND" a.txt b.txt c.txt d.txt > "$d/inputs"
i=0
for exe in "$BASE" "$CAND" "$CAND" "$BASE"; do
    i=$((i+1))
    QWEN35B_BINARY="$exe" QWEN35B_AGENTS=4 QWEN35B_ARENA_STATS=1 \
        python3 tests/parallel_agents.py --prompt-files a.txt b.txt c.txt d.txt \
        --decode 128 --repeat 3 > "$d/$i.log" 2>&1
done
```

Use the README's SDK and full-context checks separately. The parallel harness measures raw completions. It cannot establish a background SSE speedup. For that comparison repeat the same streamed background request and resume cursor on each build, verify equivalent events after normalizing IDs and timestamps, and capture client timing and server CPU time.
