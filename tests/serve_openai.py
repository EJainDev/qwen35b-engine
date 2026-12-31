"""Local GPU integration test. Run with uv run --with openai tests/serve_openai.py."""
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import os
import socket
import subprocess
import tempfile
import time
from threading import Barrier
from pathlib import Path

from openai import OpenAI, BadRequestError, NotFoundError, APIStatusError
from serve_responses import exercise_responses

MODEL = "Qwen4-35B-A3B"
RED_IMAGE = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAb0lEQVR4nO3PAQkAAAyEwO9feoshgnABdLep8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3IPanc8OLDQitxAAAAAElFTkSuQmCC"


def exercise_tools(client):
    create = client.chat.completions.create
    tool = {"type": "function", "function": {
        "name": "get_weather", "description": "Look up current weather in a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                       "required": ["city"], "additionalProperties": False}}}
    args = dict(model=MODEL, temperature=0, reasoning_effort="none", max_tokens=128, tools=[tool],
                messages=[{"role": "user", "content": "Use get_weather to check the weather in Paris."}])
    choice = create(**args).choices[0]
    assert choice.finish_reason == "tool_calls", choice
    call, = choice.message.tool_calls
    assert call.function.name == "get_weather" and json.loads(call.function.arguments) == {"city": "Paris"}
    follow = args["messages"] + [choice.message, {"role": "tool", "tool_call_id": call.id,
                                                "content": '{"temperature_c": 17, "condition": "sunny"}'}]
    answer = create(**dict(args, messages=follow)).choices[0]
    assert answer.finish_reason == "stop" and "17" in answer.message.content, answer
    print("automatic tool call and result", flush=True)
    named = {"type": "function", "function": {"name": "get_weather"}}
    chunks = list(create(**args, stream=True, tool_choice=named, parallel_tool_calls=False,
                         stream_options={"include_usage": True}))
    deltas = [t for chunk in chunks if chunk.choices for t in chunk.choices[0].delta.tool_calls or []]
    assert chunks[-2].choices[0].finish_reason == "tool_calls" and chunks[-1].usage
    assert deltas[0].index == 0 and deltas[0].id and deltas[0].function.name == "get_weather"
    assert json.loads("".join(t.function.arguments for t in deltas)) == {"city": "Paris"}
    pair = create(**dict(args, tool_choice="required", parallel_tool_calls=True,
                         reasoning_effort="high", max_tokens=512,
                         messages=[{"role": "user", "content":
                         "Call get_weather twice, for Paris and Tokyo, in parallel."}])).choices[0]
    assert pair.finish_reason == "tool_calls" and len(pair.message.tool_calls) == 2, pair
    assert {json.loads(t.function.arguments)["city"] for t in pair.message.tool_calls} == {"Paris", "Tokyo"}
    assert len({t.id for t in pair.message.tool_calls}) == 2
    print("required parallel calls", flush=True)
    disabled = create(**args, tool_choice="none").choices[0]
    assert not disabled.message.tool_calls
    for bad in [dict(args, tool_choice={"type": "function", "function": {"name": "missing"}}),
                dict(args, messages=[{"role": "tool", "tool_call_id": "invalid", "content": "x"}]),
                dict(args, tools=[tool, tool])]:
        try:
            create(**bad)
        except BadRequestError:
            pass
        else:
            raise AssertionError("invalid tool request was accepted")
    print("named streaming, disabled and validation checks", flush=True)


def exercise_agents(client, root):
    import httpx
    health = httpx.get(root + "health").json()
    count = health["agents"]
    assert 1 <= count <= 4 and health["context_per_agent"] == 1048576
    complete = client.completions.create
    opts = dict(model=MODEL, temperature=0)
    try:
        complete(**opts, prompt="test", extra_headers={"X-Qwen-Agent": str(count)})
    except BadRequestError:
        pass
    else:
        raise AssertionError("invalid agent index accepted")

    def busy(headers):
        try:
            complete(**opts, prompt="test", extra_headers=headers)
        except APIStatusError as exc:
            assert exc.status_code == 503 and exc.code == "server_busy"
        else:
            raise AssertionError("expected busy response")

    # Automatic allocation, an occupied specific agent, and all slots full.
    with ExitStack() as stack:
        streams = []
        occupied = set()
        for i in range(count):
            stream = stack.enter_context(complete(**opts, stream=True, prompt=" hello" * 64, max_tokens=96))
            slot = int(stream.response.headers["x-qwen-agent"])
            assert 0 <= slot < count and slot not in occupied
            occupied.add(slot)
            streams.append(stream)
        assert occupied == set(range(count))
        busy({"X-Qwen-Agent": "0"})
        busy({})
        assert httpx.get(root + "health").status_code == 200
        for stream in streams:
            assert "".join(chunk.choices[0].text for chunk in stream)

    if count > 1:
        # A key breaks ties on unrelated prompts, but cannot authorize reuse.
        keyed = dict(**opts, max_tokens=1, extra_body={"prompt_cache_key": "routing-check"})
        complete(**keyed, prompt="First keyed request", extra_headers={"X-Qwen-Agent": "1"})
        reply = client.completions.with_raw_response.create(**keyed, prompt="Unrelated keyed request")
        assert reply.headers["x-qwen-agent"] == "1"
        assert reply.parse().usage.prompt_tokens_details.cached_tokens == 0

    # Use predictable continuations for exact comparisons. Open-ended prose
    # can diverge when matrix shapes change floating-point rounding.
    # Finishers leave the batch while the other sequences keep advancing.
    barrier = Barrier(count, timeout=30)
    names = ["Paris", "Rome", "Lima", "London"]

    def run(i, parallel, extend=False):
        city = names[i]
        prompt = f" {city}" * (72 + i * 9)
        if extend:
            prompt += f" {city} {city}"
        if parallel:
            barrier.wait()
        reply = complete(model=MODEL, temperature=0.7 if i % 2 else 0, seed=70+i, max_tokens=14+i*5,
                         prompt=prompt, extra_headers={"X-Qwen-Agent": str(i)},
                         extra_body={"top_k": 10+i, "cache_prompt": parallel})
        return reply.choices[0].text, reply.usage.prompt_tokens, reply.usage.prompt_tokens_details.cached_tokens

    reference = [run(i, False) for i in range(count)]
    for i, (answer, _, _) in enumerate(reference):
        assert answer.strip().startswith(names[i]), (i, answer)
    with ThreadPoolExecutor(count) as pool:
        actual = list(pool.map(lambda i: run(i, True), range(count)))
        assert actual == reference, (actual, reference)
        continued = list(pool.map(lambda i: run(i, True, True), range(count)))
        for i, (answer, _, cached) in enumerate(continued):
            assert cached == reference[i][1]
            assert answer == run(i, False, True)[0]
        # Each Responses chain must recall its own value even after another
        # request uses the same shared model and the turns change order.
        def recall(i):
            value = str(41 + 11 * i)
            options = dict(**opts, extra_headers={"X-Qwen-Agent": str(i)},
                           max_output_tokens=24, reasoning={"effort": "none"})
            barrier.wait()
            first = client.responses.create(input=f"Remember the number {value}. Reply with just the number.", **options)
            barrier.wait()
            second = client.responses.create(input="Which number did I give you? Reply only with the number.",
                                             previous_response_id=first.id, **options)
            assert first.output_text.strip() == second.output_text.strip() == value, (i, first, second)
        list(pool.map(recall, range(count)))
    print("agent allocation, isolated generation and prefix extension", count, flush=True)


def exercise(client):
    assert client.models.list().data[0].id == MODEL
    assert client.models.retrieve(MODEL).id == MODEL
    chat = client.chat.completions.create
    complete = client.completions.create
    opts = dict(model=MODEL, temperature=0)
    messages = [{"role": "user", "content": "Give the first ten positive integers in order."}]
    args = dict(**opts, messages=messages, reasoning_effort="off", max_completion_tokens=24)
    first = chat(**args)
    answer = first.choices[0].message.content
    assert answer and first.usage.prompt_tokens_details.cached_tokens == 0
    chunks = list(chat(**args, stream=True, stream_options={"include_usage": True}))
    assert chunks[0].choices[0].delta.role == "assistant"
    assert chunks[-2].choices[0].finish_reason == first.choices[0].finish_reason
    assert not chunks[-1].choices and chunks[-1].usage.prompt_tokens_details.cached_tokens == first.usage.prompt_tokens
    assert len({c.id for c in chunks}) == 1 and first.id != chunks[0].id
    assert "".join(c.choices[0].delta.content or "" for c in chunks[:-1]) == answer
    assert chunks[-1].usage.total_tokens == first.usage.total_tokens
    print("chat + stream", first.usage, flush=True)
    follow = dict(args, messages=messages + [
        {"role": "assistant", "content": answer},
        {"role": "user", "content": "What comes next?"}])
    continued = chat(**follow)
    # The rendered follow-up may also include the consumed generated prefix.
    assert 0 < continued.usage.prompt_tokens_details.cached_tokens < continued.usage.prompt_tokens
    fresh = chat(**follow, extra_body={"cache_prompt": False})
    assert fresh.choices[0].message.content == continued.choices[0].message.content
    print("multi-turn chat parity", flush=True)
    # Pin the bypass to the same slot so each longer case starts empty.
    pinned = dict(**opts, extra_headers={"X-Qwen-Agent": "0"})
    for count in (3, 35, 225):
        prompt = " hello" * count
        base = complete(**pinned, prompt=prompt, max_tokens=16)
        assert base.usage.prompt_tokens_details.cached_tokens == 0
        more = dict(**pinned, prompt=prompt + " Now count to ten.", max_tokens=8)
        extended = complete(**more)
        assert extended.usage.prompt_tokens_details.cached_tokens == base.usage.prompt_tokens
        cold = complete(**more, extra_body={"cache_prompt": False})
        assert cold.usage.prompt_tokens_details.cached_tokens == 0
        assert extended.choices[0].text == cold.choices[0].text
        print("prefix parity", count, flush=True)
    # This prompt is sensitive to tile shape. Compare restoration with an
    # independent live continuation at the same 35+5 split.
    prompt = " medium" * 35
    def split_answer(limit):
        complete(**pinned, prompt=prompt, max_tokens=limit)
        reply = complete(**pinned, prompt=prompt + " Now count to ten.", max_tokens=8)
        assert reply.usage.prompt_tokens_details.cached_tokens == 35
        return reply.choices[0].text
    restored = split_answer(16)
    complete(**pinned, prompt="reset", max_tokens=1, extra_body={"cache_prompt": False})
    assert split_answer(1) == restored
    prompt = "The capital of France is"
    result = complete(**opts, prompt=prompt, max_tokens=10)
    output = result.choices[0].text
    assert "Paris" in output
    stream = complete(**opts, prompt=prompt, max_tokens=10, stream=True)
    assert "".join(chunk.choices[0].text for chunk in stream) == output
    stopped = complete(**opts, prompt=prompt, max_tokens=10, stop=[output[:8]])
    assert stopped.choices[0].text == "" and stopped.choices[0].finish_reason == "stop"
    for data, expected in [
        (dict(args, stream=True, temperature=-1), BadRequestError),
        (dict(args, stream=True, max_completion_tokens=1048576), BadRequestError),
        (dict(args, model="unknown"), NotFoundError),
        (dict(args, n=2), BadRequestError),
    ]:
        try:
            chat(**data)
        except expected as exc:
            assert exc.request_id and exc.type == "invalid_request_error"
        else:
            raise AssertionError("expected request rejection")
    import httpx
    root = str(client.base_url).removesuffix("v1/")
    assert httpx.post(root + "unknown", json={"stream": True}).status_code == 404
    legacy = httpx.post(root + "completion", json={"prompt": prompt, "temperature": 0, "n_predict": 10})
    assert legacy.json()["content"] == output
    exercise_agents(client, root)
    print("stop, errors, legacy and busy checks passed", flush=True)
    default = chat(**opts, messages=[{"role": "user", "content": "What is 2 + 2? Answer with one digit."}])
    assert "4" in default.choices[0].message.content
    print("default reasoning chat", default.usage.completion_tokens, flush=True)
    # Effort changes invalidate the previous path, which must replay deterministically.
    simple = [{"role": "user", "content": "What is 2 + 2? Answer with one digit."}]
    chat(**pinned, messages=simple, extra_body={"enable_thinking": False, "cache_prompt": False})
    high = chat(**pinned, messages=simple, reasoning_effort="xhigh", max_tokens=1)
    assert high.choices[0].finish_reason == "length"
    off = chat(**pinned, messages=simple, reasoning_effort="none")
    assert off.usage.prompt_tokens_details.cached_tokens == 0
    medium = chat(**pinned, messages=simple, reasoning_effort="high", max_completion_tokens=1)
    assert medium.usage.prompt_tokens_details.cached_tokens == 0
    restored = chat(**pinned, messages=simple, reasoning_effort="xhigh", max_tokens=1)
    assert restored.usage.prompt_tokens_details.cached_tokens == 0
    assert restored.choices[0].message.reasoning_content == high.choices[0].message.reasoning_content
    print("effort branch parity", flush=True)
    # Solid red 64x64 RGB PNG, after text inference has warmed the expert cache.
    image = RED_IMAGE
    image_request = dict(**opts, reasoning_effort="none", max_tokens=12, messages=[{
        "role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image}},
            {"type": "text", "text": "What color is this image? Answer in one word."}]}])
    vision = chat(**image_request)
    assert "red" in vision.choices[0].message.content.lower(), vision.choices[0].message.content
    assert vision.usage.prompt_tokens_details.cached_tokens == 0
    print("vision after text", vision.choices[0].message.content, flush=True)
    exercise_tools(client)
    exercise_responses(client, MODEL, image)
    if os.getenv("QWEN35B_TEST_FULL_CONTEXT") == "1":
        long = dict(**opts, prompt=" hello" * 131008, max_tokens=64, timeout=600)
        first = complete(**long)
        repeat = complete(**long)
        assert first.usage.prompt_tokens == 131008
        assert repeat.usage.prompt_tokens_details.cached_tokens == 131008
        assert repeat.choices[0].text == first.choices[0].text
        print("full context parity", repeat.usage, flush=True)
        stream = chat(**image_request, stream=True)
        assert "red" in "".join(chunk.choices[0].delta.content or "" for chunk in stream).lower()
        print("streamed vision after full context", flush=True)


if __name__ == "__main__":
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with tempfile.NamedTemporaryFile(prefix="serve-", dir="logs", delete=False) as log:
        print(log.name, flush=True)
        server = subprocess.Popen(["./run.sh", "serve", str(port)], stdout=log, stderr=log)
        try:
            for _ in range(600):
                assert server.poll() is None, "server exited during startup"
                if "server listening" in Path(log.name).read_text():
                    break
                time.sleep(.1)
            else:
                raise TimeoutError("server startup")
            with OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="local",
                        max_retries=0, timeout=120) as client:
                if os.getenv("QWEN35B_TEST_RESPONSES_ONLY") == "1":
                    exercise_responses(client, MODEL, RED_IMAGE)
                else:
                    exercise(client)
        finally:
            server.terminate()
            server.wait(timeout=10)
        raw = Path(log.name).read_text()
        assert "capital of France" not in raw and "Paris" not in raw
        entries = [json.loads(line) for line in raw.splitlines() if line.startswith("{")]
        workspace, = [e for e in entries if e["event"] == "vision_workspace"]
        assert 0 < workspace["reserved_bytes"] < 64 * 1024**2
        entries = [e for e in entries if e["event"] == "request"]
        if os.getenv("QWEN35B_TEST_RESPONSES_ONLY") != "1" and int(os.getenv("QWEN35B_AGENTS", 4)) > 1:
            assert any(e.get("shared_decode_steps", 0) for e in entries)
            assert any(e.get("prefill_batch", 0) > 1 for e in entries)
        if os.getenv("QWEN35B_TEST_RESPONSES_ONLY") != "1":
            chats = [e for e in entries if e["route"] == "/v1/chat/completions" and e["status"] == 200]
            defaults = [e for e in chats if e["default_limit"]]
            assert {"off", "high"} <= {e["reasoning_effort"] for e in defaults}
            for e in defaults:
                remaining = 1048576 - e["prompt_tokens"]
                expected = min(2048, remaining) if e["reasoning_effort"] == "off" else remaining
                assert e["output_limit"] == expected, e
            assert any(e["reasoning_effort"] == "off" and any(
                c.get("prior_effort") == "xhigh" and c["change"] == "effort"
                for c in e["cache_candidates"]) for e in chats)
        images = [e for e in entries if "arena_free_before_vision_bytes" in e]
        assert images and all(e["arena_free_before_vision_bytes"] == e["arena_free_with_vision_bytes"] for e in images)
        assert any(e["cached_tokens"] > 0 for e in entries)
        assert len({e["request_id"] for e in entries}) == len(entries)
        print("verified request logs", len(entries))
