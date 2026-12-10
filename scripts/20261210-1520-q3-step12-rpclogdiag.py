import subprocess, json, time, os

HOME = "/home/cory"
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "L0-L4", "label": "L0-L4 monitors/HIP-isolation/torch-partial/Tensile+custom GEMM capstone 5,963 GFLOPS", "state": "done"},
    {"id": "L5b", "label": "Watch page v1.4", "state": "done"},
    {"id": "F1-F19", "label": "F-series package refresh (MIT, 0.1.0-draft)", "state": "done"},
    {"id": "T1", "label": "Torch matmul via own GEMM - CLOSED SUCCESS (tests 223-227)", "state": "done"},
    {"id": "L2R", "label": "llama.cpp Linux retry - CLOSED SUCCESS (tests 228-230)", "state": "done"},
    {"id": "Q1", "label": "Q1 Qwen4-35B split-run - NVMe retry test 250: Vulkan ngl8 PASS (26.3/17.4 t/s), HIP blocked on rocBLAS wall", "state": "done"},
    {"id": "Q2", "label": "Q2 stash pretest - CLOSED SUCCESS (test 249, IPC stash 14.47 GB/s)", "state": "done"},
    {"id": "Q3", "label": "Q3 step11 done/test 261 (35B solo HIP 9070 9.2/12.8 t/s; RPC cross rc=1 model-load error); step12 running: RPC arm log diagnosis, NO model load, then Q3 verdict", "state": "running"},
    {"id": "Q4", "label": "Q4 key register in 5700 VRAM", "state": "queued"},
    {"id": "R1", "label": "R1 rocBLAS from source for gfx1010", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q3 step11 done/test 261, step12 running", flush=True)

def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

print("PROGRESS label=env done=0 total=4 value=header", flush=True)
rc, env = run("uname -r; python3 --version; date; cat /opt/rocm/.info/version 2>/dev/null; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -4", 60)
print("ENV: " + env.replace("\n", " | ")[:500], flush=True)

def logprobe(name):
    p = os.path.join(HOME, name)
    if not os.path.exists(p):
        print(f"LOG {name}: MISSING", flush=True)
        return
    txt = open(p, errors="ignore").read()
    clean = "".join(c if (c.isprintable() or c == "\n") else " " for c in txt)
    lines = [l for l in clean.splitlines() if l.strip()]
    err = [l.strip()[:200] for l in lines if any(k in l.lower() for k in ("error", "fail", "alloc", "memory", "rpc", "buffer", "tensor", "split"))]
    print(f"LOG {name}: bytes={len(txt)} lines={len(lines)}", flush=True)
    print(f"LOG {name} ERRKEYS " + json.dumps(err[-14:]), flush=True)
    print(f"LOG {name} TAIL " + " | ".join(l.strip()[:160] for l in lines[-10:]), flush=True)

print("PROGRESS label=logs done=1 total=4 value=reading-arm-logs", flush=True)
logprobe("q3-step11-rpc-cross-35b.log")
logprobe("q3-step11-rpcserver.log")
logprobe("q3-step11-solo-dual-hvd0-35b.log")

print("PROGRESS label=state done=2 total=4 value=box-state", flush=True)
rc, st = run("free -m | head -2; rocm-smi 2>/dev/null | grep -E 'VRAM Total Used' | head -4; ps -C llama-cli,ggml-rpc-server -o pid,stat,cmd 2>/dev/null | head -5; df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ci 'general protection'", 60)
print("STATE: " + st.replace("\n", " | ")[:700], flush=True)
print("PROGRESS label=done done=4 total=4 value=step12-complete", flush=True)
print("VERDICT Q3-STEP12: RPC 35B model-load error lines in LOG outputs above", flush=True)
