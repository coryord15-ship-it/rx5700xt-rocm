#!/usr/bin/env python3
import subprocess, os, time, json
HOME=os.path.expanduser("~")
def run(cmd, timeout=60):
    print(f"$ {cmd}", flush=True)
    try:
        p=subprocess.run(cmd, shell=True, timeout=timeout, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print((p.stdout or "")[-2500:], flush=True); print(f"rc={p.returncode}", flush=True); return p.returncode
    except subprocess.TimeoutExpired:
        print("TIMEOUT", flush=True); return -99
qj={"queue":[
 {"item":"Q1 step2h 35 GB Qwen4 Vulkan run (ngl 4 then 8, RAM guard)","status":"unknown","note":"job 20261210-133204 finished but output tail ends mid-ngl4-warmup, no RESULTS line - diag running"},
 {"item":"Q1 step2h-diag box state check","status":"running"},
 {"item":"Q1 step3 bench + server left running at the working split","status":"queued"},
 {"item":"Q2 stash pretest (5700 VRAM cache tier for 9070)","status":"queued"},
 {"item":"Q3 both cards together (HIP+RPC / Vulkan arms)","status":"queued"},
 {"item":"Q4 key register in 5700 VRAM","status":"queued"},
 {"item":"R1 build rocBLAS from source for gfx1010","status":"queued"},
],"updated":time.strftime("%Y-%m-%d %H:%M:%S EST")}
os.makedirs(os.path.join(HOME,"joe-link"), exist_ok=True)
with open(os.path.join(HOME,"joe-link/queue.json"),"w") as f: json.dump(qj,f,indent=1)
print("queue.json written: step2h-diag running", flush=True)
print("PROGRESS label=diag done=0 total=4 value=start", flush=True)
run("uname -r; python3 --version; cat /opt/rocm-7.2.4/.info/version 2>/dev/null; uptime; date")
run("ps aux | grep -E 'llama|joe-link' | grep -v grep | head -20; echo ---; free -m | head -3")
print("PROGRESS label=diag done=2 total=4 value=mem-ps-done", flush=True)
run("sudo -n dmesg 2>/dev/null | tail -40")
run("rocm-smi --showmeminfo vram 2>/dev/null | head -20; df -h ~ | tail -1")
print("PROGRESS label=diag done=4 total=4 value=complete", flush=True)
print("VERDICT Q1-STEP2H-DIAG: box state above decides whether llama survived the agent job end or died with it (OOM/dmesg lines are the evidence)", flush=True)
