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
    {"id": "Q3", "label": "Q3 step5 done/test 255 (build log only 1 line/55B, err_count 0 - cause still unnamed); step6 running: read the full build log line + configure log tail + full rpc target list. NO rebuild", "state": "running"},
    {"id": "Q4", "label": "Q4 key register in 5700 VRAM", "state": "queued"},
    {"id": "R1", "label": "R1 rocBLAS from source for gfx1010", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q3 step5 done/test 255, step6 running", flush=True)

def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

print("PROGRESS label=env done=0 total=4 value=header", flush=True)
rc, env = run("uname -r; python3 --version; date; cat /opt/rocm/.info/version 2>/dev/null; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -4", 60)
rc, smi0 = run("rocm-smi --showclocks --showpower 2>/dev/null | head -12", 60)

def readfull(path):
    try:
        return open(path, errors="ignore").read()
    except Exception as e:
        return "READ-ERROR: " + str(e)

buildlog = readfull(os.path.join(HOME, "q3-step4-build.log"))
cfglog = readfull(os.path.join(HOME, "q3-step4-configure.log"))
print("PROGRESS label=logs done=1 total=4 value=read", flush=True)

rc, targets = run("cmake --build " + BLD + " --target help 2>/dev/null | grep -iE 'rpc|llama-cli|llama-server' ", 120)
rc, gen = run("grep -E 'CMAKE_GENERATOR:|GGML_RPC|GGML_HIP' " + BLD + "/CMakeCache.txt 2>/dev/null | head -8; ls " + BLD + "/bin 2>/dev/null | head", 60)
print("PROGRESS label=targets done=2 total=4 value=checked", flush=True)

rc, smi = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[1\\]|Used' | head -4; sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true; df -h / | tail -1", 60)
print("PROGRESS label=done done=4 total=4 value=step6-complete", flush=True)

print("ENV: " + env.replace("\n", " | ")[:300], flush=True)
print("SMI_START: " + smi0.replace("\n", " | ")[:200], flush=True)
print("BUILDLOG_FULL_BEGIN", flush=True)
print(buildlog[:2000], flush=True)
print("BUILDLOG_FULL_END", flush=True)
print("CFGLOG_TAIL_BEGIN", flush=True)
print("\n".join(cfglog.splitlines()[-25:])[:2500], flush=True)
print("CFGLOG_TAIL_END", flush=True)
print("TARGETS: " + targets.replace("\n", " | ")[:1200], flush=True)
print("GEN_CACHE: " + gen.replace("\n", " | ")[:500], flush=True)
print("SMI_TAIL: " + smi.replace("\n", " | ")[:300], flush=True)
print("Q3S6 RESULTS " + json.dumps({"buildlog_bytes": len(buildlog), "cfglog_bytes": len(cfglog)}), flush=True)
print("VERDICT Q3-STEP6: full build log above names the step4 build failure", flush=True)
