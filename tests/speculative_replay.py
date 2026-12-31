"""Exercise real-model rollback and within-mode replay on an RTX host."""
import argparse
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def run(prompt, depth, sampled, limit, repeats=2):
    mode = ["1", "20", "0.95"] if sampled else ["0", "1", "1"]
    cmd = [str(ROOT / "run.sh"), "benchmark", str(limit), str(repeats),
           "--prompt-file", str(prompt), "--draft-depth", str(depth),
           "--seed", "42", "--temperature", mode[0], "--top-k", mode[1], "--top-p", mode[2]]
    proc = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, text=True, check=True)
    print(proc.stdout, flush=True)
    ids = re.findall(r"^result IDs(.*)$", proc.stdout, re.M)
    reports = re.findall(r"^request .*", proc.stdout, re.M)
    if len(ids) != repeats or len(reports) != repeats or len(set(ids)) != 1:
        raise RuntimeError(f"replay differs at depth {depth}, sampled={sampled}")
    initial = int(re.search(r"initial context (\d+)", proc.stdout)[1])
    tokens = ids[0].split()
    if len(tokens) != limit:
        raise RuntimeError("need a prompt that reaches the generation limit without EOS")
    for report in reports:
        values = report.split()
        fields = dict(zip(values[::2], values[1::2]))
        if int(fields["occupied"]) != initial + limit or int(fields["final_context"]) != initial + limit - 1:
            raise RuntimeError("invalid committed prefix length")
        first, trials = map(int, fields["first"].split("/"))
        second, conditional = map(int, fields["second_conditional"].split("/"))
        if (first + second != int(fields["mtp_matched"]) or conditional > first or
                first + second + int(fields["rounds"]) != limit - 1 or
                int(fields["mtp_proposed"]) > (2 if depth == "auto" else depth) * int(fields["rounds"])):
            raise RuntimeError("incorrect speculative accounting")
        if depth == 2 and limit >= 64 and not sampled and not (0 < first < trials and 0 < second < conditional):
            raise RuntimeError("fixture did not exercise all three commit lengths")
    return tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", type=Path, help="UTF-8 prompt allowing 64 tokens and all rejection cases")
    args = parser.parse_args()
    prompt = args.prompt.resolve()
    reference = run(prompt, 0, False, 64)
    for depth in (1, 2, "auto"):
        if run(prompt, depth, False, 64) != reference:
            raise RuntimeError(f"target greedy replay differs at depth {depth}")
    for depth in (0, 1, 2, "auto"):
        run(prompt, depth, True, 64)
    if run(prompt, 2, False, 2, 1) != reference[:2]:
        raise RuntimeError("one remaining output changed")
    print("PASS greedy prefix parity, all commit lengths, sampled replay, generation limit")


if __name__ == "__main__":
    main()
