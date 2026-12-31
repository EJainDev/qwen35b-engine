"""Run matched Qwen4 requests against a fresh loopback server. Standard library only."""
import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import time


def request(port, path, body=None, agent=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2400)
    headers = {"Content-Type": "application/json"}
    if agent is not None:
        headers["X-Qwen-Agent"] = str(agent)
    try:
        conn.request("GET" if body is None else "POST", path,
                     json.dumps(body) if body is not None else None, headers)
        reply = conn.getresponse()
        data = json.loads(reply.read())
        assert reply.status == 200, (reply.status, data)
        if agent is not None:
            assert reply.getheader("x-qwen-agent") == str(agent)
        return data
    finally:
        conn.close()


def run(port, args):
    health = request(port, "/health")
    if not args.serial:
        assert health["agents"] >= args.agents and health["context_per_agent"] == 1048576
    if args.checkpoint_test:
        spacing = int(os.getenv("QWEN35B_CHECKPOINT_TOKENS", "16384"))
        count = args.prompt_tokens
        assert 3 * spacing < count and spacing > 0
        original = " hello" * count
        cut = (count // spacing - 1) * spacing
        split = cut + min(256, spacing // 2 + 1)
        edited = " hello" * split + " world" * (count - split)

        owner = 0 if args.serial else args.agents - 1

        def check(prompt, expected, cache=True, agent=owner):
            body = dict(prompt=prompt, n_predict=args.decode, temperature=0, cache_prompt=cache)
            reply = request(port, "/completion", body, agent)
            usage = reply["usage"]
            print(usage, flush=True)
            assert usage["prompt_tokens"] == count and reply["tokens_predicted"] > 0
            assert usage["prompt_tokens_details"]["cached_tokens"] == expected
            return reply["content"]

        first = check(original, 0)
        # A free lower-numbered slot must not steal a hit on the owner.
        assert check(original, count, agent=None) == first
        branch = check(edited, cut)
        # A fork invalidates the old suffix but retains its common prefix.
        assert check(original, split) == first
        assert check(edited, split, agent=None) == branch
        if count < 16384:
            # The first fork replays from the grid. The next one should
            # restore the exact shared prefix learned during that replay.
            if spacing > 2:
                check(" hello" * split + " blue" * (count - split), split)
            if owner:
                assert check(original, 0, agent=0) == first
                # A bypass should prefer an unused slot over agent zero.
                if args.agents > 2:
                    check(edited, 0, False, agent=None)
                    assert check(original, count, agent=0) == first
            assert check(edited, 0, False) == branch
            assert check(original, 0) == first
        print("checkpoint restore and branch parity passed", flush=True)
        return
    workers = 1 if args.serial else args.agents
    barrier = threading.Barrier(workers, timeout=30)
    words = [" hello", " world", " blue", " red"]
    counts = [args.prompt_tokens - (i * 17 if args.ragged else 0) for i in range(args.agents)]
    prompts = ([path.read_text(encoding="utf-8") for path in args.prompt_files] if args.prompt_files else
               [word * count for word, count in zip(words, counts)])

    def generate(i):
        body = dict(prompt=prompts[i], n_predict=args.decode, temperature=0,
                    cache_prompt=args.cache)
        if args.sample:
            body.update(temperature=0.7, seed=31 + i, top_k=8 * (i + 1), top_p=0.9)
        barrier.wait()
        reply = request(port, "/completion", body, None if args.serial else i)
        count = reply["usage"]["prompt_tokens"]
        if not args.prompt_files:
            assert count == counts[i], reply["usage"]
        assert reply["tokens_predicted"] > 0
        if not args.prompt_files and count + args.decode == 131072:
            assert reply["usage"]["total_tokens"] == 131072, reply["usage"]
        return (hashlib.sha256(reply["content"].encode()).hexdigest()[:16], count,
                reply["usage"]["prompt_tokens_details"]["cached_tokens"])

    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for rep in range(args.repeat):
            start = time.monotonic()
            hashes, actual, cached = zip(*pool.map(generate, range(args.agents)))
            elapsed = time.monotonic() - start
            if rep and (not args.prompt_files or args.cache):
                assert hashes == previous, (hashes, previous)
            previous = hashes
            if args.cache and not args.serial and rep:
                assert cached == actual, (cached, actual)
            print(f"pass={rep+1} wall_s={elapsed:.3f} hashes={hashes} prompts={actual} cached={cached}", flush=True)
    health = request(port, "/health")
    if "arena_peak_bytes" in health:
        print(f"arena_peak_MiB={health['arena_peak_bytes']/2**20:.1f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", type=int, default=4, choices=range(1, 5))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--prompt-tokens", type=int, default=256)
    source.add_argument("--prompt-files", nargs="+", type=Path, help="One UTF-8 completion prompt per agent")
    parser.add_argument("--decode", type=int, default=32)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--serial", action="store_true")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--ragged", action="store_true")
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--checkpoint-test", action="store_true", help="exercise branch restore and routing")
    args = parser.parse_args()
    if args.prompt_files and (len(args.prompt_files) != args.agents or args.ragged):
        parser.error("supply one prompt file per agent and omit --ragged")
    if args.repeat < 1 or args.decode < 1 or args.prompt_tokens <= (args.agents - 1) * (17 if args.ragged else 0):
        parser.error("repeat and all prompt and output lengths must be positive")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with tempfile.NamedTemporaryFile(prefix="agents-server-", dir="logs", delete=False) as log:
        print(log.name, flush=True)
        server = subprocess.Popen(["./run.sh", "serve", str(port)], stdout=log, stderr=log,
                                  env=dict(os.environ, QWEN35B_AGENTS=str(1 if args.serial else args.agents)))
        try:
            for _ in range(600):
                assert server.poll() is None, "server exited"
                try:
                    request(port, "/health")
                    break
                except ConnectionRefusedError:
                    time.sleep(.1)
            else:
                raise TimeoutError("server startup")
            run(port, args)
        finally:
            server.terminate()
            server.wait(timeout=15)
        lines = Path(log.name).read_text().splitlines()
        if args.checkpoint_test:
            return
        if "QWEN35B_AGENT_PROFILE" in os.environ:
            samples = [dict(field.split("=") for field in line.split()[1:])
                       for line in lines if line.startswith("agent_decode ")]
            for width in (2, 3, 4):
                steps = [row for row in samples if int(row["rows"]) == width]
                if not steps:
                    continue
                def average(key):
                    return sum(float(row[key]) for row in steps) / len(steps)
                hits, misses = average("hits"), average("cpu_misses")
                peak = max(int(row["peak_resident_bytes"]) for row in steps)
                print(f"decode_rows={width} steps={len(steps)} hit_rate={hits/(hits+misses):.2%} "
                      f"cpu_misses_per_step={misses:.1f} cpu_ms_per_step={average('cpu_ms'):.2f} "
                      f"admitted_MiB_per_step={average('admitted_bytes')/2**20:.1f} "
                      f"evictions_per_step={average('evictions'):.1f} peak_resident_MiB={peak/2**20:.1f}")
        records = [json.loads(line) for line in lines if line.startswith("{")]
        rows = [row for row in records if row.get("route") == "/completion"]
        assert len(rows) == args.repeat * args.agents
        for at in range(0, len(rows), args.agents):
            group = rows[at:at+args.agents]
            # Phase rates use server timings. The spans can overlap for ragged runs.
            span = sum if args.serial else max
            prefill = span(r["prefill_ms"] for r in group) / 1000
            decode = span(r["elapsed_ms"] - r["first_token_ms"] for r in group) / 1000
            inputs = sum(r["prompt_tokens"] - r["cached_tokens"] for r in group)
            outputs = sum(max(0, r["completion_tokens"] - 1) for r in group)
            shared = [r.get("shared_decode_steps", 0) for r in group]
            widths = [max(r.get(key, 1) for r in group) for key in ("prefill_batch", "decode_batch")]
            print(f"input={inputs} generated={[r['completion_tokens'] for r in group]} "
                  f"prefill_tps={inputs/prefill if inputs else 0:.2f} decode_tps={outputs/decode if outputs else 0:.2f} "
                  f"max_batch={widths} shared_steps={shared}")
        if not args.serial and not args.prompt_files and args.agents > 1 and args.prompt_tokens >= 96 and args.decode > 2:
            assert any(row["decode_batch"] >= 2 and row["shared_decode_steps"] for row in rows)


if __name__ == "__main__":
    main()
