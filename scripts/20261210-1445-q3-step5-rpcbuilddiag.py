import subprocess, json, time, os

HOME = "/home/cory"
SRC = os.path.join(HOME, "src/llama.cpp")
BLD = os.path.join(SRC, "build-hip-rpc")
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
    {"id": "Q3", "label": "Q3 step4 done/test 254 (RPC configure rc=0, build rc=2, no binaries); step5 running: read q3-step4-build.log, name the build failure. NO rebuild", "state": "running"},
    {"id": "Q4", "label": "Q4 key register in 5700 VRAM", "state": "queued"},
    {"id": "R1", "label": "R1 rocBLAS from source for gfx1010", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q3 step4 done/test 254, step5 running", flush=True)

def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

print("PROGRESS label=env done=0 total=4 value=header", flush=True)
rc, env = run("uname -r; python3 --version; date; cat /opt/rocm/.info/version 2>/dev/null; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -4", 60)
rc, smi0 = run("rocm-smi --showclocks --showpower 2>/dev/null | head -12", 60)

logp = os.path.join(HOME, "q3-step4-build.log")
diag = {}
try:
    lines = open(logp, errors="ignore").read().splitlines()
except Exception as e:
    lines = []
    diag["log_error"] = str(e)
diag["log_lines"] = len(lines)
diag["log_bytes"] = os.path.getsize(logp) if os.path.exists(logp) else 0
err_lines = [l for l in lines if ("FAILED" in l or "error:" in l.lower() or "Error" in l)]
diag["err_count"] = len(err_lines)
# first error block: 60 lines starting at first FAILED/error line
block = []
for i, l in enumerate(lines):
    if "FAILED" in l or "error:" in l.lower():
        block = lines[i:i+60]
        break
print("PROGRESS label=buildlog done=1 total=4 value=lines-" + str(len(lines)), flush=True)

rc, bins = run("ls -la " + BLD + "/bin 2>/dev/null; echo ---; cmake --build " + BLD + " --target help 2>/dev/null | grep -i rpc | head -10", 120)
print("PROGRESS label=bins done=2 total=4 value=checked", flush=True)

rc, smi = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[1\\]|Used' | head -4; sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true; df -h / | tail -1", 60)
print("PROGRESS label=done done=4 total=4 value=step5-complete", flush=True)

print("ENV: " + env.replace("\n", " | ")[:300], flush=True)
print("SMI_START: " + smi0.replace("\n", " | ")[:200], flush=True)
print("ERR_LINES: " + " || ".join(x[:180] for x in err_lines[:8]), flush=True)
print("FIRST_ERROR_BLOCK_BEGIN", flush=True)
for l in block:
    print(l[:300], flush=True)
print("FIRST_ERROR_BLOCK_END", flush=True)
print("BINS_TARGETS: " + bins.replace("\n", " | ")[:600], flush=True)
print("SMI_TAIL: " + smi.replace("\n", " | ")[:300], flush=True)
print("Q3S5 RESULTS " + json.dumps(diag), flush=True)
print("VERDICT Q3-STEP5: build failure named in FIRST_ERROR_BLOCK above", flush=True)
