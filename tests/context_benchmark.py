"""Run reproducible, single-request Qwen4 benchmarks with actual prompt tokens."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short", action="store_true", help="run three 539-token requests")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    count, digits, limit, repeats = (20, 1, 48, 3) if args.short else (4517, 4, 64, 1)
    env = os.environ.copy()
    env.pop("QWEN35B_BENCHMARK_HISTORY", None)
    env.update(QWEN35B_BENCHMARK_MTP="0", QWEN35B_DECODE_PROFILE="1")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as prompt:
        for i in range(count):
            prompt.write(
                f"Record {i:0{digits}d}. The scheduler reads the next task and records the result. "
                "Each worker checks its input before processing the batch.\n"
            )
        prompt.write("List the steps in detail.\n1." if args.short else
                     f"Record {count}. The scheduler reads the next task and records")
        prompt.flush()
        subprocess.run(
            [root / "run.sh", "benchmark", str(limit), str(repeats), "--prompt-file", prompt.name],
            cwd=root, env=env, check=True,
        )


if __name__ == "__main__":
    main()
