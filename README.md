# Qwen4 35B-A3B local inference engine

Run Qwen4 35B-A3B locally on x86-64 Linux with an AVX-VNNI CPU, an NVIDIA GPU and SSD storage. This C++23 engine supports text, images, function calls and up to four concurrent generations. The reference target is an RTX 5060 Laptop GPU. Intel graphics support is diagnostic only.

[Build](#build-and-install) · [Get the weights and serve](#model-and-first-request) · [Size the context](#parallel-qwen4-agents) · [Use the API](#local-openai-client) · [Reproduce the benchmark](RELEASE.md)

**Measured at 32,768 prompt tokens.** The release build generated the same 64 greedy token IDs as the baseline on both requests. Prefill reached 784.980 and 896.553 tokens/s, with decode at 62.1884 and 65.5977 tokens/s. Sampled peaks were 15.068 GiB process RSS and 7.355 GiB process VRAM. These observations cover one repeated text workload with prediction off. Power varied between processes. See [timings, telemetry and limits](RELEASE.md) before sizing a deployment.

## License

Original engine material is available under the [MIT License](LICENSE), copyright © 2026 Ekansh Jain. Keep the [ggml MIT notice and file classifications](NOTICE.md) with the source. Model files and external dependencies have separate terms.

## How serving works

1. **Reserve context.** [Admission](src/local_service.cpp) checks the rendered prompt and output budget against a unified pool of 1,024 pages of 1,024 positions each. Slots share capacity and keep independent histories. The [prompt cache](src/prompt_cache.cpp) restores the longest matching checkpoint, including recurrent and filter state, then replays the suffix.
2. **Find attention history.** Each page spans ten sparse trunk layers. NVFP4 keys and values live in mapped pinned RAM or VRAM. The [sparse indexer](src/rtx_attention.cu) scores FP8 summaries of four-token pools. At long context it selects the top 512 pools for attention. The GPU can cache frequently read KV separately from the expert weights.
3. **Run the experts.** Prefill groups routes across tokens. During decode the router chooses eight experts and their coefficients. The [executor](src/expert_executor.cpp) runs cached experts on CUDA while CPU workers handle misses from packed host weights. A transfer worker can admit weights for later steps. Engram rows come from SSD on demand.
4. **Plan transfers.** The optional [online predictor](src/route_predictor.hpp) learns from observed routes and suggests weights to stage ahead of demand. The router retains control of selection and merge order. [Predictor checkpoints](src/route_checkpoint.hpp) store learned state separately from prompt history.

See [batch formation](src/agent_batch.cpp), the [generation loop](src/text_inference.cpp) and the [host memory ledger](src/host_budget.hpp) for implementation details.

## Build and install

Use x86-64 Linux, Bash, CMake (reference version 4.5.1), Ninja, oneAPI DPC++ 2026.2 (icpx), CUDA Toolkit 13.4 with a compatible C++23 g++ host compiler, Boost headers including Beast and JSON (reference 1.90), OpenSSL libcrypto, ICU uc and i18n, zstd, zlib and PNG development files. The host test build also requires Python 3. The CPU build uses the build machine's instruction set. Build on the target CPU. The CUDA target is sm_120. Running requires a compatible driver, adequate free VRAM and pinned memory, and RAM beyond the managed budget for the OS and libraries.

From the source root, use a fresh build directory. CMake downloads CUTLASS 4.5.3 with a pinned SHA-256. For offline configuration append `-DFETCHCONTENT_SOURCE_DIR_CUTLASS=/absolute/path/to/cutlass` to the configure command. To omit the CUTLASS draft projection use `-DQWEN35B_TENSOR_CORES=OFF`.

```bash
source "${QWEN35B_ONEAPI:-/opt/intel/oneapi/setvars.sh}"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
  -DCMAKE_CXX_COMPILER=icpx -DCMAKE_CUDA_HOST_COMPILER=g++ \
  -DCMAKE_CUDA_COMPILER="${QWEN35B_NVCC:-/usr/local/cuda/bin/nvcc}"
nice -n 12 ninja -C build -j2 qwen35b
cmake --install build --prefix "$PWD/build/install"
export QWEN35B_BINARY="$PWD/build/install/bin/qwen35b"
```

Installation copies the executable. Keep the source launcher and the toolchain runtime libraries available. Unset `QWEN35B_BINARY` to use `build/qwen35b`. For diagnostics use a separate clean checkout and `QWEN35B_JOBS=2 ./build.sh -DBUILD_TESTING=ON`. That path builds additional targets and runs host tests. The Intel diagnostic requires SYCL and Level Zero.

## Model and first request

Obtain the three files below from the [pinned Unsloth snapshot](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c) after reviewing its terms. Preserve relative paths. The Q8_0 Engram file replaces the second model split for this engine. Use trusted, immutable local files on SSD. No model data ships here.

| Path relative to the snapshot | Role | Bytes |
| --- | --- | ---: |
| `UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf` | Mixed-quantization trunk and experts | 17,214,963,808 |
| `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file` | Q8_0 Engram lookup table | 21,760,487,616 |
| `mmproj-BF16.gguf` | BF16 vision projector, also supplied for text runs | 902,822,144 |

Allow about 40 GB for these three files. Keep the literal `.gguf_file` suffix. The [CUDA expert kernels](src/cuda_expert_batch.cuh) handle IQ3_XXS, IQ3_S, IQ4_XS, Q4_K and Q8_0 blocks. This describes tensor encodings within the engine. Only the listed asset combination was benchmarked. Dense projections also use Q6_K and Q8_0.

The launcher defaults to the pinned revision in the standard Hugging Face cache. To use a local copy, point the variable below at its root. Start on an idle GPU. Even `inspect` loads weights. Serving reserves most free VRAM. The loopback API has no authentication or tenant isolation. Keep logs, response IDs, traces and learned checkpoints private. Use separate processes and predictor directories for separate trust domains.

```bash
export QWEN35B_SNAPSHOT=/absolute/path/to/snapshot
export QWEN35B_AGENTS=1 QWEN35B_PORT=8080
export QWEN35B_PREDICTOR_DIR=""  # keep online learning in memory
./run.sh inspect
./run.sh serve
```

In another terminal, expect a health object with status `ok`, then a completion. For the four-task example restart with `QWEN35B_AGENTS=4`. Python examples use Python 3.10+ and the OpenAI SDK with Responses support. The uv commands resolve the SDK at invocation time.

```sh
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/completion \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","temperature":0,"n_predict":4}'
```

## Parallel Qwen4 agents

Start one server with `./run.sh serve`. Set `QWEN35B_AGENTS` to 1–4 slots (default 4). The shared pool holds **1,048,576 positions** across all slots.

| Active generations after admission | Maximum prompt plus output per generation |
| ---: | ---: |
| 1 | 1,048,576 |
| 2 | 524,288 |
| 3 | 349,184 |
| 4 | 262,144 |

Shares round down to 1,024-token pages. Admission checks every running reservation and the new rendered prompt plus generation limit. A conflict returns HTTP 503 before streaming. A request larger than the whole pool returns HTTP 400. History is never shortened for admission. Set explicit output limits for concurrent calls. A request that reserves the remaining context needs the pool to itself.

Run this example from a second terminal. Each task gets its own conversation and the optional follow-up goes to all of them.

```sh
uv run --with openai examples/agents.py \
  "Explain queue fairness." "Explain cache locality." \
  "Explain continuous batching." "Explain backpressure." \
  --follow-up "Give a practical example."
```

Send `X-Qwen-Agent: 0` through `X-Qwen-Agent: 3` to pin a request to a configured slot. The Python SDK accepts `extra_headers={"X-Qwen-Agent": "2"}`. For unpinned text the server chooses the free agent with the longest matching checkpoint, breaking positive ties by lowest index. On misses, images and uncached requests it prefers an empty slot, then the least recently used cache. The response includes `x-qwen-agent`. For a follow-up, send the chat history or use `previous_response_id` on the Responses API. The index selects a cache and does not append previous turns automatically. Local clients share the server and can select any slot.

The scheduler groups ready rows from different agents at prompt and decode boundaries. Each agent owns its sparse KV history, index, recurrent state, Engram filter, prompt checkpoints and sampling stream. Projections and expert dispatch can run together while attention selection and recurrence advance only within each sequence. At decode, packed Q6 and Q8 projections reuse weights across up to four rows, including a shared full-vocabulary ranking pass. The first 31 positions of short scalar prefixes use the existing CPU attention path. Requests for full logits use individual decode steps. Server decoding uses the target model throughout.

During prefill up to 4,096 input tokens across agents share a batch. The tile limit falls as device history grows. The scheduler gives each prompt a share and lets slightly delayed requests catch up before decode. When decode rows are queued, grouped prefill uses up to 2,048 tokens by default. This lets more tokens share each expert transfer, but can increase the gap between streamed tokens. A lone prompt may use a slightly smaller batch to leave at least 192 tokens for its final tile. Set `QWEN35B_MIXED_PREFILL_TOKENS` to 512 (previous behavior), 1024, 2048 or 4096. CPU-only experts retain the 512-token limit. Changing batch shapes can change floating-point rounding and the resulting text, even at a fixed seed or temperature zero.

The engine allocates pages on demand. `GET /health` reports configured `agents`, the pool and current share in `context_pool` and `context_per_agent`, and device high water in `arena_peak_bytes`. Host counters include `host_limit_bytes`, `host_charged_bytes`, `host_peak_bytes`, `host_expert_bytes` and `host_pinned_bytes`. Experts and pinned allocations are already included in the charged total.

A lone prompt proceeds without a batching delay. The first tile can wait for requests already preparing input or running inference, up to 2 ms for short prompts and 25 ms for prompts with more than 4,096 tokens left in the current prefill segment. Later tiles consider only active engine callers.

## Local OpenAI client

Start with `./run.sh serve`. Use `./run.sh serve PORT` or `QWEN35B_PORT` to choose a port. The server binds to loopback and has no authentication. The SDK accepts any nonempty local placeholder key. Use it only in a trusted environment.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
request = dict(
    model="Qwen4-35B-A3B",
    messages=[{"role": "user", "content": "What is the capital of France?"}],
    reasoning_effort="none",
    max_completion_tokens=64,
    temperature=0,
)
answer = client.chat.completions.create(**request)
print(answer.choices[0].message.content)
for chunk in client.chat.completions.create(**request, stream=True, stream_options={"include_usage": True}):
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="", flush=True)
    elif chunk.usage:
        print("\nCached tokens", chunk.usage.prompt_tokens_details.cached_tokens)
```

- `GET /health`, `GET /v1/models` and `GET /v1/models/Qwen4-35B-A3B` are available during generation.
- `POST /v1/chat/completions` accepts system, developer (mapped to system), user and assistant messages. User content arrays support text and base64 PNG data URLs in `image_url` parts. The default reasoning effort is `high`. Reasoning appears in `reasoning_content` and counts toward the generation limit. With thinking enabled, omitting both limits allows generation to consume **all remaining context** (1,048,576 minus the rendered prompt size). For a direct answer use `none` or `off`, which defaults to at most 2,048 tokens. Set either `max_completion_tokens` or `max_tokens` to reserve space for later turns.
- `POST /v1/completions` takes one string `prompt` and `max_tokens` (default 32). The existing `POST /completion` uses `n_predict` and returns `content` and `tokens_predicted`.
- All three routes accept `stream: true` for server-sent events ending in `[DONE]`. On the v1 routes, set `stream_options.include_usage` for a final usage chunk with empty choices. Sampling defaults to temperature 1.0, top-p 0.95, top-k 20 and seed 0. Supply `stop` as one string or up to four nonempty strings (1,024 bytes each).
- An occupied pinned slot or a full server returns HTTP 503 with code `server_busy`. An invalid slot returns HTTP 400. The body limit is 16 MiB. The 30-second request read deadline begins at accept, including worker queue time. A request already expired at dispatch receives 408. A socket that times out during a read closes. Oversized headers return 431. Each write has its own 30-second deadline. For long prompts, set the client's read timeout to cover prefill. Validation failures use JSON errors before the stream opens. Later errors use an SSE error event.

Chat and text completions support one choice. They reject JSON mode, logprobs and nonzero frequency or presence penalties.

### Responses

Use the same OpenAI client with `POST /v1/responses`. This example continues a streamed response with a client-executed function result.

```python
import json

options = dict(model="Qwen4-35B-A3B", reasoning={"effort": "none"},
               max_output_tokens=128, temperature=0)
weather = dict(type="function", name="get_weather", description="Look up current weather in a city.",
               strict=True, parameters={"type": "object", "properties": {"city": {"type": "string"}},
                                         "required": ["city"], "additionalProperties": False})
with client.responses.stream(**options, input="Check the weather in Paris.", tools=[weather],
                             tool_choice="required", parallel_tool_calls=False) as stream:
    first = stream.get_final_response()
call, = [item for item in first.output if item.type == "function_call"]
assert call.name == "get_weather" and json.loads(call.arguments) == {"city": "Paris"}
result = {"temperature_c": 17}  # Example local function result
answer = client.responses.create(**options, previous_response_id=first.id, input=[
    {"type": "function_call_output", "call_id": call.call_id, "output": json.dumps(result)}
])
print(answer.output_text)
```

- Send a string or typed input items. Messages accept text, assistant output text and user PNG data URLs. Function results accept strings or text/image parts. Match results by `call_id`. Replay prior input and output explicitly with `store=False`, or use a stored `previous_response_id`. Supply fresh instructions each turn. Stored output items can also be addressed by `item_reference`.
- Function and plain-text custom tools support auto, none, required, named and allowed tool choices. Calls stream as one validated arguments or input delta per call. Incomplete markup is withheld. Always check the terminal status and validate calls before executing them. Structured text formats `json_object` and `json_schema` buffer the answer for validation. Invalid structured output produces a failed response. There is no constrained decoder.
- Supported schema keywords include object properties, required keys, boolean additionalProperties, arrays with items and size bounds, primitive types, nullable type arrays, enum, const, anyOf, numeric minimum/maximum and local `#/$defs/name` references. Unsupported validation keywords are rejected for strict tools and structured text. Set `strict=true` explicitly for recursive tool validation.
- Streaming uses named, sequenced SSE events. Consume through `response.completed`, `response.incomplete` or `response.failed`. An output limit includes reasoning. Without a limit the available context is the budget. Even with `truncation="auto"`, over-capacity requests fail without removing turns. Call `client.responses.input_tokens.count(...)` to render and count without generating.
- Use `include=["message.output_text.logprobs"]` and optionally `top_logprobs` from 0 to 20. This computes full scores on the host and disables speculative decoding for that request. Probabilities use the model logits before sampling filters. Streaming delta padding defaults on. Set `stream_options={"include_obfuscation": False}` to disable it.
- Reasoning defaults to high. Minimal maps to low and medium maps to high. Requesting a summary exposes the local model's reasoning text, which can contain sensitive input. Summary styles are not differentiated. Use `include=["reasoning.encrypted_content"]` to carry encrypted reasoning across stateless turns. Only the issuing server process can reopen it.
- Storage defaults on. The loopback server shares a volatile store across callers, capped at 256 responses and a 128 MiB serialized budget with oldest completed entries evicted first. Expanded conversation history is limited to 32 MiB. Restarting clears both storage and encryption keys. Use `responses.retrieve(id)`, `responses.input_items.list(id, order="asc")`, and `responses.delete(id)`. Deletion does not erase copies already included in later turns or the separate prompt cache.
- Use `background=True` with storage for polling and `responses.cancel(id)`. With streaming also enabled, reconnect using `responses.retrieve(id, stream=True, starting_after=sequence_number)`. Each streamed background response reserves an 8 MiB rolling event history. Old cursors expire. Up to two replay readers can follow jobs concurrently. Further readers get 503. Idle readers receive SSE comments every ten seconds. Explicit cancellation ends live and replay streams with the local extension `response.cancelled`. Clients that require a fixed event union can poll the stored status instead. Each running background response occupies one agent slot.
- For explicit compaction, call `client.responses.compact(model=..., input=...)` or end a Responses input array with `{"type": "compaction_trigger"}`. The model produces a lossy summary. Replay its encrypted compaction item before the next user message in the same server process. Earlier items are superseded. Resend instructions and tool definitions.

This is a local subset of the OpenAI API. Hosted tools, remote images, uploaded files, audio, custom grammars, Conversations, hosted prompts, automatic compaction, moderation, WebSockets, distributed cache controls and paid service tiers are unavailable. Safety/user identifiers are metadata only. The service has no tenant isolation, durable storage, authentication, TLS, rate limiter or generation queue. Keep it on a trusted machine.

### Function tools

Chat Completions accepts OpenAI function definitions, `tool_choice` (`auto`, `none`, `required` or a named function) and `parallel_tool_calls`. The model can propose multiple calls in one turn. In the two-city weather test, high reasoning produced both calls while disabling reasoning yielded one. Set `parallel_tool_calls=False` for at most one. The client executes functions and returns each result with its matching ID. The server orders parallel results by call ID before rendering the next prompt.

```python
import json

tools = [{"type": "function", "function": {
    "name": "get_weather",
    "description": "Look up current weather in a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"], "additionalProperties": False},
}}]
messages = [{"role": "user", "content": "Use get_weather to check the weather in Paris."}]
chat = client.chat.completions.create
options = dict(model="Qwen4-35B-A3B", reasoning_effort="none", tools=tools, temperature=0)
reply = chat(**options, messages=messages, tool_choice="required", parallel_tool_calls=False)
call, = reply.choices[0].message.tool_calls
args = json.loads(call.function.arguments)
if call.function.name == "get_weather" and args == {"city": "Paris"}:
    messages.append(reply.choices[0].message)
    # Example result from the client application's weather service.
    messages.append({"role": "tool", "tool_call_id": call.id,
                     "content": json.dumps({"temperature_c": 17, "condition": "sunny"})})
    print(chat(**options, messages=messages).choices[0].message.content)
```

Streaming emits one indexed delta per completed function call followed by `finish_reason="tool_calls"`. A token limit can interrupt a call. Incomplete arguments are withheld. Function selection is prompted and checked on output. Invalid calls produce an `invalid_tool_call` error. The server checks required keys and simple top-level types. With `strict: true` it also validates the schema subset described above. Validate arguments in your application before running a tool.

### Vision memory

Text rendering can proceed while another request uses the image projector. The server decodes and resizes PNGs before counting image tokens. It runs the projector only for images that pass the request size check. The input token count endpoint skips projection.

At startup the `vision_workspace` log event reports `reserved_bytes`. The supplied BF16 projector uses about 58.54 MiB including device buffers. The largest of the patch embedding, individual vision blocks and final merger determines the weight buffer size. After processing all patches in a block, the device overwrites its weights with the next block. The reservation remains live even for text-only requests. The full projector stays mapped read-only on the host. Image request logs report free arena bytes before and after encoding.

### Prompt cache and logs

For interactive tool use, `QWEN35B_FAST_PREFILL=1 ./run.sh serve` opts into grouped GPU experts from 128 tokens instead of 192. A live append fitting one 4,096-token tile also skips fine grid splits while preserving coarse checkpoints, chat boundaries and detected forks. This can reduce transfer time and CPU misses. Different batch shapes can change greedy output, and branches may replay more tokens. Leave it unset for the original execution path.

Reasoning effort is part of the initial system line. Switching from `xhigh` to `off` can require reprocessing the whole conversation even with the same cache key. Switching back can require another replay. The server cannot determine whether a client sent a retry or a separate task. JSON logs include message and tool counts, and warm candidates report `prior_effort` and `change` relative to the longest matching saved prefix. A message divergence can also reflect reformatting of generated output.

Set `QWEN35B_REQUEST_PROFILE=1 QWEN35B_LOG_FORMAT=json` for isolated diagnostics. The `phases` object reports rendering, slot selection, restoration, model prefill, checkpoint save attempts, first projection, actual tile sizes, scalar tokens and expert activity. Streamed bytes count mapped expert weights needed by grouped prefill. Decode hits include prefetched experts. Device counters can include concurrent work and `decode_ms` scopes can overlap or run on another scheduler thread. Use a single active request and disable profiling for comparisons.

Run `python3 tests/serial_prefill.py` for a short serial slot comparison or add `--document README.md` for varied text. Use `--agents 4 --start 106864 120000` for exact-length repeated-token prompts followed by five live appends. The approximate decode rate includes HTTP overhead. These are controlled workloads, not Hermes traces.

Each agent retains one text path with shared KV pages, pooled index rows and a single token ID vector. The engine restores the longest exact saved prefix. A fork invalidates later checkpoints before overwriting rows. Returning to a previous branch replays its suffix. Different slots own independent paths.

The default checkpoint grid starts at **16,384 tokens**. The engine considers the final three coarse intervals, finer positions near the end, chat and fork boundaries, and the full prompt. Optional saves stop at four existing checkpoints on the path. All saves depend on memory headroom.

A long cacheable response can save intermediate positions every eighth of the coarse interval, with a minimum spacing of 2,048 consumed output tokens. A zero interval disables periodic checkpoints.

A matching live endpoint continues directly with the existing recurrent state, KV and index. A generated endpoint saves token IDs, the filter and the residual, and expires when consumed or superseded. A sampled token still awaiting its forward pass is evaluated on the next turn if present.

For retries the server also considers boundaries before the latest user turn and the latest group of tool results. These require at least 128 tokens since the previous snapshot and 32 remaining prompt tokens. Pass the same nonempty `prompt_cache_key` (up to 1024 UTF-8 bytes) on each request for a conversation. Among free agents with equal reusable lengths, including zero, the last key on each slot breaks ties before the ordinary routing rules. A longer token hit wins. Explicit `X-Qwen-Agent` pinning takes precedence. The key neither grants access nor bypasses token comparison.

The aggregate engine host limit is **22,000,000,000 bytes**. The default **4 GiB** checkpoint setting is a secondary ceiling shared across agents. Actual checkpoint capacity can be much smaller. Configure the following settings at startup.

| Variable | Default | Behavior |
| --- | ---: | --- |
| `QWEN35B_PROMPT_CACHE_MIB` | 4096 | Shared budget in MiB. Zero disables caching. The minimum snapshot size depends on the model. |
| `QWEN35B_TOKENIZER_CACHE_MIB` | 8 | Secondary cap for repeated text and token IDs, capped at the prompt cache budget. Zero disables tokenizer reuse. |
| `QWEN35B_CHECKPOINT_TOKENS` | 16384 | Coarse grid spacing. Even intervals of at least 4,096 are halved near the end down to a minimum of 2,048. Zero disables periodic checkpoints. |

The allocator charges C++ allocations, including metadata, before allocation and releases the charge after free. This includes both copies during growth. CUDA host allocations and dense tensor read windows also acquire charges. A 256 MiB allowance covers untracked overhead. OS file cache, driver internals, allocator retention, stacks and C libraries prevent an exact process RSS guarantee. Cache admission leaves room for future host pages and 768 MiB for work buffers. Only idle slots are considered for pressure eviction. Optional snapshots can be skipped. Insufficient working memory can fail a request.

The tokenizer cache retains exact text segments and IDs in process memory across slots. It compares the full input to each tokenizer call, including whitespace. It holds up to 4,096 segments of 32 bytes through 512 KiB each, subject to its byte budget. The aggregate limit also covers C++ index and allocator charges. Token counting, Responses with `store: false` and completions with `cache_prompt: false` bypass this cache. Tokenizer reuse saves CPU work and contributes no tokens to the reported KV cache hit count.

Pin follow-ups to the same `X-Qwen-Agent` and check `usage.prompt_tokens_details.cached_tokens` on completions or `usage.input_tokens_details.cached_tokens` on Responses. Send `cache_prompt: false` (in SDK `extra_body`) to run fresh on completions or Responses. On Responses, `store: false` alone disables response storage and tokenizer reuse but does not opt out of KV reuse. Image and uncached generations invalidate only that agent's saved text prefixes. The caches disappear at restart.

Run `QWEN35B_PROMPT_CACHE_MIB=1536 QWEN35B_CHECKPOINT_TOKENS=64 python3 tests/parallel_agents.py --checkpoint-test --decode 8` for a short branch and routing check. Run `python3 tests/parallel_agents.py --agents 1 --checkpoint-test --prompt-tokens 131008 --decode 64` for the default interval at 128K. With the default budget, `build/qwen35b_rtx_prefill MODEL_GGUF ENGRAM_GGUF` checks generated-token restoration across short scalar and device branches.

Eviction favors keeping full and live endpoints. An idle path with many ancestors drops older checkpoints on reuse. A newly observed fork can get a checkpoint if it is at least 256 tokens beyond the preceding checkpoint (half the interval plus one for smaller grids).

In a terminal, `./run.sh serve` prints a cache decision before prefill and a summary when generation ends. Routine model discovery and unknown GET probes stay quiet. Set `QWEN35B_LOG_FORMAT=text` or `QWEN35B_LOG_FORMAT=json` to override automatic selection.

For example, `restored 67584/68396  prefill 812` means the server reused 67,584 tokens and processed 812. If a longer prefix matched, the line shows the best slot, how many matching tokens needed replay and where the match ended. Message indices start at zero. A busy slot cannot be inspected. Compare the reasoning and tool settings between requests. The summary shows the output limit and flags a limit reached during reasoning.

In JSON, `matching_tokens` is the longest identical prefix on the selected `agent` before eviction. Compare it with `cached_tokens` to measure replay on that slot. Check `agent_pinned` and `cache_candidates` for other slots considered, including busy slots. For warm candidates, compare `matching_tokens`, `restorable_tokens` and `next_region`. The region locates the end of a match against retained history and cannot establish why a prefix changed. Batch statistics include peak `prefill_batch` and `decode_batch` and the number of steps that shared projections in `shared_decode_steps`.

Redirect stderr with `./run.sh serve 2>>requests.log` to retain logs. Each request produces a JSON line with a Unix timestamp, route, status, streaming flag, token counts and timings in milliseconds. Match `request_id` to the `x-request-id` header. Engine times start after prompt rendering. Elapsed time includes request reading and response writes. Status 499 indicates a disconnected client or failed write. Logs omit prompts, answers and request headers. Other engine diagnostics can also appear on stderr.

For a generation, `worker_wait_ms` measures socket acceptance to worker start. `read_ms` covers reading the HTTP request. `dispatch_ms` measures the interval from the completed HTTP read to entering the engine, including parsing, rendering, routing and any initial stream writes. The text log shows this as `dispatch`. Add `dispatch_ms` to `first_token_ms` to estimate time from receipt of the full request to the first model token. Existing `elapsed_ms` starts on the worker.

With request profiling enabled, `phases.vision_wait_ms` and `image_projection_ms` are included in `render_ms`. `tokenizer_reused_ids` counts reused token IDs in the final rendering. Inside the engine, `compute_wait_ms` covers entry through acquisition of the compute lock, `kv_pin_ms` covers any first-use KV allocation and `first_batch_wait_ms` measures submission of the first uncached prefill step through acquisition of the batch workspace. The last interval is part of `model_ms` and is zero for serial execution and full cache hits.

## Decode

<details>
<summary>Expert placement, predictor settings and device memory</summary>

On a decode miss, twelve CPU threads read the original packed weights from resident buffers and use AVX-VNNI with the same pair of signed byte activation terms, FP32 reduction order and SiLU as CUDA. CUDA processes cache hits concurrently. A background worker stages eligible admissions and speculative transfers on a separate CUDA stream. When the RTX cache fills, the engine ranks eviction candidates by recency and an exponentially decayed count of selections.

At startup the engine reserves one CUDA allocation for its device buffers. It takes the free VRAM rounded down to whole MiB, leaving 320 MiB for CUDA and its libraries. Dense weights, the sparse index cache and workspaces allocate from the low end. MoE experts take the highest free range that fits, growing downward. The allocator aligns ranges to 256 bytes and merges adjacent free ranges. Increasing the expert budget uses space already reserved, so resident experts keep their addresses and need no copy. New admissions still upload weights from the resident CPU weights.

Released ranges remain available to the engine until the last arena owner exits. GPU monitoring tools count the whole reservation as used. Set `QWEN35B_ARENA_STATS=1` to log the reservation at startup and peak live usage, peak expert usage, expert allocation counts and remaining live bytes at shutdown. Allocation misses count failed requests for expert space, separate from expert cache misses during routing. Pinned host buffers and CUDA library allocations are outside the arena.

The engine budgets 4 GiB of initially available VRAM for dense weights, sparse indices, workspace and external headroom. It reserves another 256 MiB per extra configured slot. Device KV pages and pooled indices reduce the retention budget as they grow. The engine caps the expert cache at 3,584 MiB including the lookahead allowance. `QWEN35B_EXPERT_CACHE_MIB` can lower the cap. Setting the cap to zero selects CPU experts and disables grouped RTX expert prefill.

Grouped prefill starts with the default expert cache budget reduced by 1,152 MiB. When a warm cache exceeds that budget, the engine evicts experts in ascending device address order so adjacent ranges can merge at the edge of the prompt workspace. It then checks free space inside the arena. It can evict additional experts to make room for the prompt. After a complete 4,096-token batch, the engine can retain up to 640 MiB of additional hot experts for decode if 1,152 MiB of arena space would remain free. The configured decode cap still applies. The engine releases prompt buffers larger than 128 KiB before projecting vocabulary logits. It keeps smaller workspaces for decode and reuses recurrent state storage after resetting its position.

After a complete decode step, consecutive steps of the same width (one through four rows) can use up to 512 MiB of additional expert cache within the configured cap. The transfer worker preserves a contiguous 1,152 MiB workspace when allocating from this extra budget. Width changes and new prompts reclaim the extra space. Once the cache fills, four-row batches filter out infrequently used experts before scheduling uploads. CPU misses still compute every selected expert. When multiple rows miss on the same expert, pairs of rows share weight unpacking and keep independent accumulators.

Set `QWEN35B_AGENT_PROFILE=1` to write one `agent_decode` diagnostic line per shared decode step (two through four rows) to stderr. It reports route hits and CPU misses, hit rate, bytes added to the cache, evictions, CPU expert time in milliseconds and peak resident expert bytes. CPU work overlaps CUDA. `QWEN35B_AGENT_PROFILE=1 python3 tests/parallel_agents.py --decode 64` summarizes these counters by batch width. Leave profiling unset when comparing throughput.

Scalar trunk lookahead uses the host FFN input at layer L to predict membership in the eight routed experts at L + n + 1. The exact router alone chooses expert IDs, coefficients and merge order. The optional CPU learner and existing transfer worker run separately. Grouped prompt and multi-row decode keep history and the usual cache policy. They supply no predictor samples.

| Environment variable | Default | Meaning |
| --- | --- | --- |
| `QWEN35B_PREDICTOR_SKIP` | 1 | Skip 0–38 layers. The default predicts L+2. History uses the same offset. |
| `QWEN35B_PREDICTOR` | 1 | Set to 0 for history alone, disabling learning, loading and saving. |
| `QWEN35B_PREDICTOR_ACCURACY` | 60 | Required mean top-eight overlap percent, integer 1–100. |
| `QWEN35B_PREDICTOR_CONFIDENCE` | 55 | Minimum candidate probability percent, integer 1–100, including history. |
| `QWEN35B_PREDICTOR_DIR` | `build` | Existing trusted writable directory. The serve launcher resolves this under the repo. Empty means memory only. |

Invalid numeric settings use defaults. With an expert cache and enough host space, one low-priority worker trains a separate 2048 → 16 → 256 sigmoid classifier for every valid source layer. It RMS-normalizes the hidden vector and trains both matrices with online logistic loss. It pairs only observations from the same scalar step and target layer. Busy, late and demand-contended samples can be lost. No raw prompts, activations or route traces enter the checkpoint. Weights can still reflect private data. Use separate directories across trust boundaries and one writer per file.

Each head trains on 256 accepted pairs then scores 64 subsequent pairs with fixed weights. It freezes when the number of correct predictions across those 512 top-eight slots reaches the gate. Otherwise it resumes training and resets validation. Frozen confidence is capped at observed precision in one of eight probability bins with four extra negative observations. Until a usable prediction is ready, the scheduler uses token-conditioned history. Accuracy on that stream does not guarantee unseen-request quality. Monitor drift and restart with a fresh directory to retrain, or raise the gate to reopen heads below it.

Checkpoints named `route-v1-<device>-<inode>-d<distance>.bin` use a private temporary file, fsync and atomic rename on a roughly 30-second dirty timer, including idle periods, and on worker destruction. The loader checks version, model file identity (device, inode, size and timestamps), dimensions, offset, length, checksum, parameter ranges and validation counts. This identifies a local trunk archive, not a portable content digest. Missing or incompatible files start a new learning cycle. A failed write leaves the previous file intact. No trained weights ship with the engine.

The scheduler takes at most one new speculative copy per source on an idle transfer queue. It reserves 24 MiB for transfers and limits submissions per scalar step to 32 MiB overall, 16 MiB background and 8 MiB speculative. It compares confidence-weighted exposed miss savings with wasted staging and PCIe time per MB, requires estimated completion before the target, and protects imminent high-confidence residents in weighted eviction. Demand jumps the queue. Submitted DMA cannot be interrupted. Late predictions never delay the exact route for a predictor result. The existing demand path has its own bounded submission wait. All thresholds and timing priors need calibration.

`./run.sh pack-experts` is an optional diagnostic export to `build/expert-pack.bin`. Set `QWEN35B_EXPERT_PACK` to override the export path. Serving reads experts directly into resident storage from the GGUF.

Dense Q8_0 and Q6_K projections and cached experts use CUDA integer dot products with two signed-byte components per activation. The second component corrects rounding in the first. Dense Q6_K projections reuse packed weight loads across two groups of codes. The recurrent Q6_K input and Q8_0 output projections can rearrange eight rows at a time in place on first upload. Scalar decode, small batches and prefill use the same resident codes and scales. Hyperconnection bottlenecks, stream mixing and recurrent output gating pack their activations in the producing kernel when the following projection can use them. The GPU stores router weights in BF16 when all original values are exactly representable. Recurrent layers run both hyperconnections and the recurrent transform before waiting for CPU routing. The RTX merges cache hits with CPU expert outputs and passes the residual to the next recurrent block or attention hyperconnection. Greedy decode combines the output hyperconnection, vocabulary projection and token selection on the RTX.

The Engram table is SSD-backed in the Q8_0 shard. Decode hints the selected rows to the OS before processing the first layer and reads them at the Engram layer. The CPU worker pool processes batch lookups and the twelve independent convolution sequences across four streams and three dilation phases.

During decode, a single BF16 projection computes shared and routed expert scores when both weight matrices are exactly representable. On compatible devices retained recurrent and sparse layers write router scores, CPU expert inputs and validity flags directly to mapped pinned memory. The CPU submits cached experts before resolving misses. Cached gate and up matrices with matching encodings share activation loads. CPU workers read resident expert weights, compute SiLU in eight lanes and pack each 32-value hidden group before the down projection. Retained scalar and verification misses write directly into pinned staging.

At long context lengths, sparse attention selects the best 512 index pools and orders them by score and pool ID. Query heads that use the same K/V head share packed K/V loads within an attention tile. The RTX applies the attention gate, output projection, residual update and FFN projections on one stream before handing activations and scores to CPU expert routing.

For sampling with the Q6_K vocabulary head and top-k up to 512, the projection emits sortable keys containing the score and token ID. CUDA selects the candidates. The CPU applies temperature, top-p and seeded sampling to the sorted results. Higher top-k values use the full vocabulary path.

</details>

## Prefill

<details>
<summary>KV layout, sparse selection and batching</summary>

Prompt and output share the active-agent cap. NVFP4 keys and values store one FP32 multiplier per head and an E4M3 scale per 16 E2M1 elements. Both raw and pooled index keys use FP8 E4M3. The longer storage limit leaves the original rotary configuration unchanged. Quality at extended lengths and FP8 selection parity have not been verified.

Each 1,024-token page holds all ten sparse trunk layers. Up to 896 pages use mapped pinned host KV (5,180 MiB). At full occupancy at least 128 pages use device KV (740 MiB). All pooled indices reside on the GPU (320 MiB at full capacity), with an eight-row raw ring per layer and slot. The optional draft adds one layer outside serving.

Through 131,072 positions each sparse layer can lazily cache up to 16,384 tokens on the GPU. The ten trunk layers use up to 92.5 MiB of cached rows per slot plus metadata and gather buffers. Set `QWEN35B_KV_CACHE_TOKENS` to a multiple of four from 0 to 16384. Larger histories retire this cache and use page descriptors directly.

Each eight-way set ranks completed four-token pools by decayed selection frequency and recency. Scalar attention resolves packed K and V addresses in score order. Batched attention counts selections across the group and resolves addresses by original pool ID. The tile kernel loads hits directly into shared memory. While each pool has a unique slot, complete misses load straight into the cache. Otherwise the GPU stages misses and lists completed candidates by set. Once all tiles have read their rows, only sets with candidates compare them against resident pools. Winners move from staging without another host read. Incomplete tails come from their backing pages. Restoring a prompt or rejecting drafts discards cached pools crossing the retained prefix. New requests without a shared prefix clear the cache.

Within the short-context cache path, `--decode-profile` reports separate prefill and decode KV hits, misses, admissions, evictions and host bytes. Hits and misses count requested pools once per group, including partial tails as misses. Host bytes count packed K and V payload read on misses, excluding writes and bus overhead.

Longer histories use packed FP8 scoring without expanding the full index into FP32. Prefill reads selected rows via page tables. Scalar decode gathers the selected pools into one compact buffer per compute stream. Each query keeps its own causal tail.

Snapshots retain FP32 recurrence, raw index rings or short CPU seeds, filters and residuals. The prefix remains in place across restores without KV archive transfers.

Prefill works layer by layer in batches of up to 4,096 tokens, with up to 1,024 inputs per dense or Engram projection tile. Sparse attention scores up to 128 queries together using FP32 GEMM for shorter histories and the packed scorer for long histories. Each query selects its best 512 completed pools, breaking ties by pool ID. The attention kernel reuses the score workspace for up to eight queries at a time. Prefill and decode stage packed NVFP4 codes and combined scales in CUDA shared memory for up to eight query heads. On full 32-token tiles each warp reuses one query across four keys.

Batches of at least 192 tokens group the expert routes on the RTX when the cache is enabled. Missing experts cross PCIe once per batch through a ring of 16 pinned host and device buffers. The full residual returns to the CPU for Engram. Other layer boundaries transfer only the eight selected scores and IDs plus the shared score when present. Gate and up reuse the down projection's output buffer. Groups of at most 512 tokens can project both activation terms in one GEMM and add them in the consuming kernel. For more than 1,024 tokens the standard router accumulates FP32 results in expert group order, reusing one group output and one running sum per token. Smaller batches merge in route order.

The batched projections expand packed weights to FP16 or use native BF16, split activations into a primary and residual term, and accumulate in FP32. These operations can change rounding and token choices. The original GGUF files and FP32 recurrent state are unchanged. Batches of 32 through 191 tokens use the mixed CPU/RTX expert path. Shorter tails use scalar inference.

</details>

## Porting and host-only checks

The [serving template](examples/serving_template/README.md) covers model adapters, device selection, protocol invariants and matched validation. Run `python3 examples/serving_template/mock.py` for a dependency-free example.

The source release was also checked against a host HTTP protocol fixture using synthetic dispatch and socket pairs, without a listener or model weights. The included CTest targets cover the public host-side test suite.

## Benchmarks and checks

Start with the [matched 32K comparison](RELEASE.md). The diagnostics below use different workloads.

<details>
<summary>Additional workloads and kernel diagnostics</summary>

`build/qwen35b_cpu_decode` checks bitwise agreement between grouped and isolated CPU expert outputs for all five supported encodings. Add `--bench` for warm medians on synthetic 2,048 × 512 IQ3 experts with three misses per row. Run the same benchmark against both CPU libraries for a speed comparison. The isolated column runs each route separately as a correctness reference. These measurements exclude model loading, GPU work, request scheduling and sampling.

Run `python3 tests/parallel_agents.py --serial --repeat 3` and `python3 tests/parallel_agents.py --repeat 3` for the same four distinct repeated-word prompts on temporary loopback servers. Compare warm passes, output hashes and wall time. The script estimates aggregate phase throughput from the sum of serial durations or the longest parallel duration. Decode excludes first tokens and includes request overhead. Use `--ragged --sample --cache` to test different lengths and seeded sampling with cache restores. Run `python3 tests/parallel_agents.py --prompt-tokens 131008 --decode 64 --cache` to fill four real contexts and then restore all four. The second pass measures cache reuse.

To measure your own workload, pass `--prompt-files a.txt b.txt c.txt d.txt` to both parallel benchmark commands. Each UTF-8 file is one raw completion prompt. The log reports measured input and output lengths, hashes of the generated text, peak prefill and decode batch sizes, and the number of shared decode steps per request. Compare the lengths as well as the rates if a response ends early.

For sustained decode, use four independent documents and run the builds in both orders on the same idle GPU. Replace the two executable paths and the four prompt paths below. Exclude pass 1 of each server and average the remaining four decode rates per build. Check prefill rates and peak arena use separately. Leave `QWEN35B_AGENT_PROFILE` unset for timing.

```sh
for binary in baseline build/qwen35b build/qwen35b baseline; do
    echo "$binary"
    QWEN35B_BINARY="$PWD/$binary" QWEN35B_ARENA_STATS=1 python3 tests/parallel_agents.py \
        --prompt-files a.txt b.txt c.txt d.txt --decode 128 --repeat 3 || break
done
```

`uv run --with openai tests/serve_openai.py` starts a temporary loopback server on a free port and exercises Responses, Chat Completions and text completions with the Python SDK. It needs the built engine, weights and GPU. Set `QWEN35B_TEST_RESPONSES_ONLY=1` for the Responses checks alone, including typed events, tool replay, cache usage, vision and stream resumption. Set `QWEN35B_TEST_FULL_CONTEXT=1` for the full suite with two additional requests using a 131,008-token repeated text prompt and a 64-token generation budget.

`./run.sh benchmark LIMIT REPEATS PROMPT` runs greedy requests sequentially on one engine. Use `--prompt-file PATH` in place of `PROMPT` for a long prompt. It reports context occupancy, prefill, engine time to first token, generated IDs, and throughput for the tokens after the first. Later requests reuse the engine caches and rebuild their attention histories. Set `QWEN35B_DECODE_PROFILE=1` to include phase timers, expert hits and misses, and cache admission traffic. The phase timings include overlapping work. Set `QWEN35B_EXPERT_TRACE=PATH` to record the expert IDs selected by each layer during decode.

`QWEN35B_BENCHMARK_HISTORY` seeds a synthetic NVFP4 attention history with the specified number of positions before the supplied prompt. This exercises real decode kernels at long context occupancy while using the prompt to initialize recurrent and Engram state. A prompt file exercises model-generated history.

Serving and benchmarking default to target-only decode. The benchmark accepts `--draft-depth 0|1|2|auto`. The environment setting `QWEN35B_BENCHMARK_MTP=1` selects two drafts unless overridden. Each speculative round verifies the current input and up to two proposals together. Each recurrent layer retains three FP32 state planes and selects the committed prefix. Prompt initialization processes draft KV in 256-token tiles with a zero predecessor at position zero. The target always scores the entire vocabulary. Greedy proposals must equal the target maximum. Sampled proposals use rejection sampling after temperature, top-k and top-p, with target-only fallback above k=512.

Use the same frozen file across builds. The generator interleaves distinct UTF-8 inputs in 4096-byte chunks and writes SHA-256 hashes to stdout. The benchmark tokenizes once and selects the requested prefix. For example, run the following with your local sources.

```sh
mkdir -p logs
python3 tests/varied_fixture.py logs/varied.txt prose.txt technical.txt code.cpp conversation.txt > logs/varied.json
./run.sh benchmark 64 3 --prompt-file logs/varied.txt --prompt-tokens 131008 --draft-depth 0 --temperature 0 --top-k 1 --top-p 1 --seed 42 --arena-stats
./run.sh benchmark 64 3 --prompt-file logs/varied.txt --prompt-tokens 131008 --draft-depth 1 --temperature 1 --top-k 20 --top-p .95 --seed 42 --arena-stats
```

`occupied` includes the last generated token. `final_context` counts positions consumed by the forward pass. Throughput excludes the first token and includes all verification, sampling and rollback costs. Draft, verification and commit times are totals in ms. Head time overlaps draft and verification work. Second acceptance is conditional on reaching the second test. Use `--decode-profile` for diagnostic runs. Compare throughput without profiling.

`python3 tests/speculative_replay.py PROMPT` checks greedy parity across depths, all three prefix lengths, the last-token boundary and fixed-seed sampled replay within each mode. Use a prompt that permits 64 generated tokens and a mix of accepted and rejected proposals.

`./run.sh check-rtx-prefill` checks grouped expert output against decoded weights, scalar versus tiled sparse attention, retained residuals and top-k ranking. Pass a text file as the only argument to compare full next-token distributions after scalar and batched prefill. This comparison reports the best IDs, KL divergence and total variation. Each file tests one next-token distribution.

`python3 tests/context_benchmark.py` runs a 128K greedy request with 131,008 prompt tokens and 64 output tokens. Its repetitive numbered records favor expert reuse. Use `--short` for the 539-token comparison workload. For representative results run the benchmark on your own prompt files too.

`./run.sh check-rtx-projection` compares two layer-0 kernels while alternating copies of their weights to exceed the RTX L2 cache. Pass `--q4` to measure Q4_0 or `--q4-k QKV.raw OUT.raw` to measure prequantized layer-0 Q4_K tensors. The check caps CUDA allocations at 160 MiB. `./run.sh check-rtx-layer` compares the split and fused layer-0 paths with real weights and a 24 MiB expert cache. Pass `--sparse-tail` to check sparse gating, FFN routing and residual handoff with synthetic history and layer-0 weights. `./run.sh check-rtx-attention-tiles` runs the attention tile and reduction pair on a 128K NVFP4 history. Pass `--selection` to verify the pool selection pair separately. These checks run outside CTest.

</details>
