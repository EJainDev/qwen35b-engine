"""Sequential, real-weight greedy old/new benchmark; NVIDIA execution is explicit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("old", "new", "model", "engram", "projector", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--prompt-tokens", type=int, default=512)
    p.add_argument("--gpu-authorized", action="store_true")
    a = p.parse_args()
    if not a.gpu_authorized: p.error("real NVIDIA inference requires authorization")
    a.output.mkdir(parents=True, exist_ok=False)
    prompt = a.output / "prompt.txt"
    prompt.write_text("".join(f"Record {i:05d}. The scheduler reads the next task and records the result. Each worker checks its input before processing a batch.\n" for i in range(max(100, a.prompt_tokens))) + "List the steps clearly.\n1.")
    env = {k:v for k,v in os.environ.items() if not k.startswith("QWEN35B_")}
    env.update(QWEN35B_PREDICTOR="0", QWEN35B_AGENTS="1", QWEN35B_BENCHMARK_MTP="0")
    report = {"prompt_sha256": digest(prompt), "prompt_tokens": a.prompt_tokens, "sampling": {"temperature":0,"seed":42,"top_k":1,"top_p":1,"draft_depth":0}, "model_files": [str(x.resolve()) for x in (a.model,a.engram,a.projector)], "runs": {}}
    for label, binary in (("old", a.old), ("new",a.new)):
        log = a.output / (label + ".log")
        cmd = [str(binary), "benchmark", str(a.model), str(a.engram), str(a.projector),str(a.tokens),str(a.repeats),"--prompt-file",str(prompt),"--prompt-tokens",str(a.prompt_tokens),"--draft-depth","0","--temperature","0","--top-k","1","--top-p","1","--seed","42"]
        rss, vram = 0, 0
        reason = None
        with log.open("w") as f:
            child = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
            while child.poll() is None:
                try:
                    status = Path(f"/proc/{child.pid}/status").read_text()
                    current = int(re.search(r"^VmHWM:\s+(\d+)", status, re.M)[1])*1024
                    rss = max(rss,current)
                except (FileNotFoundError, TypeError):
                    pass
                try:
                    rows = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_gpu_memory","--format=csv,noheader,nounits"],text=True,timeout=5)
                    for row in rows.splitlines():
                        pid, usage = [x.strip() for x in row.split(",",1)]
                        if int(pid)==child.pid: vram=max(vram,int(usage)*1048576)
                except (subprocess.SubprocessError, ValueError):
                    reason = "GPU memory monitor unavailable"
                if rss > 22_000_000_000: reason="RSS exceeded 22 GB"
                if vram > 8*1024**3: reason="VRAM exceeded 8 GiB"
                if reason:
                    child.terminate()
                    try: child.wait(timeout=10)
                    except subprocess.TimeoutExpired: child.kill(); child.wait()
                    break
                time.sleep(.2)
        data = log.read_text()
        metrics = []
        for line in data.splitlines():
            if line.startswith("request ") and "decode_tps " in line:
                pairs = line.split()[2:]
                metrics.append(dict(zip(pairs[::2], pairs[1::2])))
        ids = [line.removeprefix("result IDs ").split() for line in data.splitlines() if line.startswith("result IDs ")]
        report["runs"][label] = {"binary_sha256":digest(binary),"command":cmd,"returncode":child.returncode,"guard":reason,"peak_rss_sampled_bytes":rss,"peak_process_vram_sampled_bytes":vram,"metrics":metrics,"ids":ids}
        (a.output/"report.json").write_text(json.dumps(report,indent=2))
        if child.returncode or reason or not metrics or len(ids)!=a.repeats:
            raise RuntimeError(f"{label} failed; inspect {log}")
    report["exact_greedy_output_parity"] = report["runs"]["old"]["ids"] == report["runs"]["new"]["ids"]
    (a.output/"report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({k:{n:v[n] for n in ("peak_rss_sampled_bytes","peak_process_vram_sampled_bytes","metrics")} for k,v in report["runs"].items()}))
    print("exact greedy output parity:", report["exact_greedy_output_parity"])
if __name__=="__main__": main()
