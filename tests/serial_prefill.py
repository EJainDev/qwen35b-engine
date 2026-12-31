"""Serial exact-prefix appends on private servers. One sampled token leaves the prompt intact."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time

from parallel_agents import request


def screen(agents, start, decode, document, repeat):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with tempfile.NamedTemporaryFile(prefix="serial-server-", dir="logs", delete=False) as log:
        print(f"agents={agents} start={start} log={log.name}", flush=True)
        server = subprocess.Popen(["./run.sh", "serve", str(port)], stdout=log, stderr=log,
                                  env=dict(os.environ, QWEN35B_AGENTS=str(agents), QWEN35B_LOG_FORMAT="json"))
        try:
            for _ in range(600):
                assert server.poll() is None, "server exited"
                try:
                    assert request(port, "/health")["agents"] == agents
                    break
                except ConnectionRefusedError:
                    time.sleep(.1)
            else:
                raise TimeoutError("server startup")
            count = 0
            last = 0
            prompt = ""
            sizes = [start, 256, 512, 1024, 2048, 4096]
            for index, added in enumerate(sizes):
                previous = count
                count += added
                length = decode if index == len(sizes) - 1 else 1
                if document:
                    # End chunks at a line break and start the next one with text to keep BPE stable.
                    prompt += "Excerpt " + document[previous * 3:count * 3].strip() + "\n"
                else:
                    prompt = " hello" * count
                reply = request(port, "/completion", dict(prompt=prompt, n_predict=length, temperature=0))
                usage = reply["usage"]
                assert (document or usage["prompt_tokens"] == count) and reply["tokens_predicted"] > 0, usage
                assert usage["prompt_tokens_details"]["cached_tokens"] == last, usage
                last = usage["prompt_tokens"]
                print(last, hashlib.sha256(reply["content"].encode()).hexdigest()[:16], flush=True)
            if repeat:
                again = request(port, "/completion", dict(prompt=prompt, n_predict=decode, temperature=0))
                assert again["usage"]["prompt_tokens_details"]["cached_tokens"] == last
                assert again["content"] == reply["content"] and again["tokens_predicted"] == reply["tokens_predicted"]
                print("final repeat matched", last, flush=True)
            print(request(port, "/health"), flush=True)
        finally:
            server.terminate()
            server.wait(timeout=15)
    rows = [json.loads(line) for line in Path(log.name).read_text().splitlines() if line.startswith("{")]
    rows = [r for r in rows if r.get("route") == "/completion"]
    assert len(rows) == len(sizes) + int(repeat)
    for row in rows:
        n = row["completion_tokens"]
        rate = (n-1)*1000/(row["elapsed_ms"]-row["first_token_ms"]) if n > 1 else 0
        prefill = row["prefill_tokens"] * 1000 / row["prefill_ms"]
        print(f'{row["prefill_tokens"]} prefill_ms={row["prefill_ms"]:.1f} prefill_tps={prefill:.1f} '
              f'decode={n} approx_decode_tps={rate:.1f}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--agents", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--start", type=int, nargs="+", default=[4096])
    parser.add_argument("--decode", type=int, default=64)
    parser.add_argument("--document", type=Path, help="Use varied text with approximate chunk sizes")
    parser.add_argument("--repeat-final", action="store_true", help="Check exact replay after the last append")
    args = parser.parse_args()
    document = args.document.read_text() if args.document else ""
    if args.document:
        assert document
        document *= 1 + (max(args.start) + 7936) * 3 // len(document)
    for size in args.start:
        for slots in args.agents:
            screen(slots, size, args.decode, document, args.repeat_final)
