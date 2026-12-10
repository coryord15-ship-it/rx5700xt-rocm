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
    {"id": "Q3", "label": "Q3 step13 done/test 263 (35B RPC small-buffer arm rc=-6 in 12 s; server log shows rocBLAS TensileLibrary.dat missing for gfx1010); step14 running: read step13 server+client logs, NO model load", "state": "running"},
    {"id": "Q4", "label": "Q4 key register in 5700 VRAM", "state": "queued"},
    {"id": "R1", "label": "R1 rocBLAS from source for gfx1010", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q3 step13 done/test 263, step14 running", flush=True)

def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

print("PROGRESS label=env done=0 total=4 value=header", flush=True)
rc, env = run("uname -r; python3 --version; date; cat /opt/rocm/.info/version 2>/dev/null; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -4", 60)
print("ENV: " + env.replace("\n", " | ")[:500], flush=True)

def readlog(path, label):
    print("PROGRESS label=%s done=1 total=4 value=reading" % label, flush=True)
    if not os.path.exists(path):
        print("%s MISSING %s" % (label, path), flush=True)
        return
    data = open(path, errors="ignore").read()
    clean = "".join(c if (c.isprintable() or c == "\n") else " " for c in data)
    lines = clean.splitlines()
    print("%s SIZE=%d LINES=%d" % (label, len(data), len(lines)), flush=True)
    keys = [l.strip()[:170] for l in lines if any(k in l.lower() for k in ("error", "rocblas", "tensile", "abort", "alloc", "out of memory", "failed", "assert", "hip"))][:14]
    print("%s KEYS %s" % (label, json.dumps(keys)), flush=True)
    tail = " | ".join(l.strip()[:170] for l in lines[-8:])
    print("%s TAIL %s" % (label, tail[:1500]), flush=True)

readlog(os.path.join(HOME, "q3-step13-rpcserver.log"), "SRVLOG")
readlog(os.path.join(HOME, "q3-step13-rpc-cross-35b-smallbuf.log"), "CLILOG")

print("PROGRESS label=state done=3 total=4 value=box-state", flush=True)
rc, st = run("free -m | head -2; df -h / | tail -1; rocm-smi 2>/dev/null | grep -E 'VRAM Total Used' | head -4; ps -C llama-cli -o pid,stat 2>/dev/null | head -3; ps -C ggml-rpc-server -o pid,stat 2>/dev/null | head -3; sudo -n dmesg 2>/dev/null | grep -ci 'general protection'", 60)
print("STATE: " + st.replace("\n", " | ")[:700], flush=True)
print("Q3S14 RESULTS " + json.dumps({"diag": "step13-logs-read", "model_load": 0}), flush=True)
print("PROGRESS label=done done=4 total=4 value=step14-complete", flush=True)
print("VERDICT Q3-STEP14: step13 server+client logs in SRVLOG/CLILOG above", flush=True)
