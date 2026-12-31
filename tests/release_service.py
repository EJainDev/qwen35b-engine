"""Real-model loopback service checks; requires explicit GPU access."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import socket
import subprocess
import threading
import time
from parallel_agents import request

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("binary","model","engram","projector","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--gpu-authorized",action="store_true")
    a=p.parse_args()
    if not a.gpu_authorized: p.error("GPU authorization required")
    a.output.mkdir(parents=True,exist_ok=False)
    env={k:v for k,v in os.environ.items() if not k.startswith("QWEN35B_")}
    env.update(QWEN35B_AGENTS="4",QWEN35B_PREDICTOR="0",QWEN35B_CHECKPOINT_TOKENS="128",QWEN35B_PROMPT_CACHE_MIB="1024")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0)); port=sock.getsockname()[1]
    with (a.output/"server.log").open("w") as f:
        server=subprocess.Popen([str(a.binary),"serve",str(a.model),str(a.engram),str(a.projector),str(port)],env=env,stdout=f,stderr=f)
        peaks={"rss":0,"vram":0}; failure=[]; stopped=threading.Event()
        def monitor():
            while server.poll() is None and not stopped.is_set():
                try:
                    status=Path(f"/proc/{server.pid}/status").read_text()
                    rss=next(int(l.split()[1])*1024 for l in status.splitlines() if l.startswith("VmHWM:"))
                    peaks["rss"]=max(peaks["rss"],rss)
                    data=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_gpu_memory","--format=csv,noheader,nounits"],text=True,timeout=5)
                    for l in data.splitlines():
                        pid,vram=l.split(",")
                        if int(pid)==server.pid: peaks["vram"]=max(peaks["vram"],int(vram)*1048576)
                    if peaks["rss"]>22_000_000_000 or peaks["vram"]>8*1024**3:
                        raise RuntimeError("memory cap exceeded")
                except (FileNotFoundError, StopIteration):
                    if server.poll() is not None: return
                except Exception as exc:
                    failure.append(str(exc)); server.terminate(); return
                stopped.wait(.25)
        watcher=threading.Thread(target=monitor,daemon=True); watcher.start()
        result={}
        try:
            deadline=time.monotonic()+300
            while True:
                if server.poll() is not None: raise RuntimeError("server startup failed")
                try: result["initial_health"]=request(port,"/health"); break
                except ConnectionRefusedError:
                    if time.monotonic()>deadline: raise
                    time.sleep(.5)
            def ask(prompt,agent,cache=True,n=8):
                reply=request(port,"/completion",dict(prompt=prompt,n_predict=n,temperature=0,cache_prompt=cache),agent)
                assert reply["tokens_predicted"]>0, reply
                return {"content":reply["content"],"cached":reply["usage"]["prompt_tokens_details"]["cached_tokens"],"prompt":reply["usage"]["prompt_tokens"]}
            prefix=" hello"*384
            original=prefix+" earth"*128
            edited=prefix+" ocean"*128
            first=ask(original,0)
            warm=ask(original,0)
            branch=ask(edited,0)
            cold=ask(edited,0,False)
            assert first["cached"]==0 and warm["cached"]==first["prompt"], (first,warm)
            assert branch["cached"]>0 and branch["cached"]<branch["prompt"] and cold["cached"]==0, (branch,cold)
            assert first["content"]==warm["content"] and branch["content"]==cold["content"], (first,warm,branch,cold)
            prompts=[" hello"*256+" "+s for s in ["red","green","blue","yellow"]]
            barrier=threading.Barrier(4)
            def concurrent_request(i):
                barrier.wait(); return ask(prompts[i],i,False,16)
            with concurrent.futures.ThreadPoolExecutor(4) as pool:
                parallel=list(pool.map(concurrent_request,range(4)))
            serial=[ask(x,i,False,16) for i,x in enumerate(prompts)]
            result.update(cache={"first":first,"warm":warm,"branch":branch,"cold":cold},parallel=parallel,serial=serial,final_health=request(port,"/health"))
            assert [x["content"] for x in parallel]==[x["content"] for x in serial], "parallel vs serial output changed"
            assert result["final_health"]["host_peak_bytes"]<22_000_000_000
            result["passed"]=True
        finally:
            stopped.set()
            server.terminate()
            try: server.wait(timeout=30)
            except subprocess.TimeoutExpired: server.kill(); server.wait()
            watcher.join(5)
            result.update(sampled_peaks=peaks,monitor_errors=failure)
            (a.output/"report.json").write_text(json.dumps(result,indent=2))
        if failure: raise RuntimeError(failure)
        print("real-model cache fork, exact replay and four concurrent requests passed",peaks)
if __name__=="__main__":main()
