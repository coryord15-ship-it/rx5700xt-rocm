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
    {"id": "Q1", "label": "Q1 Qwen4-35B split-run - NVMe retry test 250: Vulkan ngl8 PASS (26.3/17.4 t/s), HIP ngl8 blocked on rocBLAS wall", "state": "done"},
    {"id": "Q2", "label": "Q2 stash pretest - CLOSED SUCCESS (test 249, IPC stash 14.47 GB/s)", "state": "done"},
    {"id": "Q3", "label": "Q3 both cards together step1: RPC/Vulkan inventory + small-model dual-device Vulkan proof (running)", "state": "running"},
    {"id": "Q4", "label": "Q4 key register in 5700 VRAM", "state": "queued"},
    {"id": "R1", "label": "R1 rocBLAS from source for gfx1010", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q1 retry done/test 250, Q2 done/test 249, Q3 step1 running", flush=True)

def run(cmd, timeout=300):
    print("$ " + cmd, flush=True)
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        out = (p.stdout + p.stderr).strip()
        print(out[-3500:] if out else "(no output)", flush=True)
        print("rc=%d" % p.returncode, flush=True)
        return p.returncode, out
    except subprocess.TimeoutExpired:
        print("TIMEOUT after %ds" % timeout, flush=True)
        return -99, ""

print("PROGRESS label=env done=0 total=6 value=header", flush=True)
run("uname -r; python3 --version; /opt/rocm/bin/rocm-smi --version 2>/dev/null | head -1; date; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:|Marketing' | head -12", 120)
run("rocm-smi --showclocks --showpower 2>/dev/null | head -24; free -m | head -2; df -h ~ | tail -1", 60)

print("PROGRESS label=inventory done=1 total=6 value=builds-rpc-devices", flush=True)
run("for d in ~/src/llama.cpp/build-*; do echo \"== $d\"; ls \"$d/bin\" 2>/dev/null | grep -E 'llama|rpc' ; done", 60)
run("ls ~/src/llama.cpp/build-vulkan/bin/llama-cli ~/src/llama.cpp/build-hip-gfx1010/bin/llama-cli 2>&1; find ~/src/llama.cpp -maxdepth 3 -name 'rpc-server' 2>/dev/null; find ~ -maxdepth 4 -name '*rpc*server*' 2>/dev/null | head", 60)
run("~/src/llama.cpp/build-vulkan/bin/llama-cli --list-devices 2>&1 | head -20", 120)
run("~/src/llama.cpp/build-vulkan/bin/llama-cli --help 2>&1 | grep -iE 'rpc|tensor-split|split-mode|device|main-gpu' | head -30; echo ---HIPHELP---; ~/src/llama.cpp/build-hip-gfx1010/bin/llama-cli --help 2>&1 | grep -iE 'rpc|tensor-split|split-mode|device|main-gpu' | head -30", 120)
run("find ~ /mnt/win-c/Users/coryo/.lmstudio/models -iname '*0.5b*.gguf' 2>/dev/null | head -5; ls -la ~/q1 2>/dev/null | head; find ~/src/llama.cpp ~/models ~ -maxdepth 3 -iname '*.gguf' 2>/dev/null | head -10", 120)

print("PROGRESS label=small-find done=2 total=6 value=locate-small-model", flush=True)
# locate the small model used in earlier smokes
rc, out = run("find /home/cory -iname '*qwen2.5-0.5b*.gguf' -o -iname '*0.5B*.gguf' 2>/dev/null | head -5", 120)
small = ""
for line in out.splitlines():
    line = line.strip()
    if line.endswith(".gguf") and os.path.exists(line):
        small = line
        break
print("SMALL_MODEL=%s" % small, flush=True)

def streamed_arm(label, cmd, cap=300):
    print("ARM_START %s: %s" % (label, cmd), flush=True)
    logf = "/home/cory/q3-%s.log" % label
    t0 = time.time()
    with open(logf, "w") as lf:
        p = subprocess.Popen(cmd, shell=True, stdout=lf, stderr=subprocess.STDOUT)
        while p.poll() is None:
            if time.time() - t0 > cap:
                p.kill()
                print("ARM %s TIMEOUT cap=%ds" % (label, cap), flush=True)
                break
            if int(time.time() - t0) % 30 < 2:
                print("PROGRESS label=%s done=0 total=0 value=elapsed-%ds" % (label, int(time.time() - t0)), flush=True)
            time.sleep(2)
        rc = p.returncode
    secs = int(time.time() - t0)
    try:
        txt = open(logf, errors="ignore").read()
    except Exception:
        txt = ""
    paris = "Paris" in txt
    rates = [l for l in txt.splitlines() if "t/s" in l][-4:]
    for r in rates:
        print("RATE %s: %s" % (label, r.strip()[:300]), flush=True)
    print("ARM_RESULT %s rc=%s secs=%d paris=%s logtail:" % (label, rc, secs, paris), flush=True)
    print(txt[-1500:], flush=True)
    return rc, secs, paris

res = {}
if small:
    print("PROGRESS label=baseline done=3 total=6 value=small-vulkan0-solo", flush=True)
    res["vk0_solo"] = streamed_arm("vk0-solo", "'%s' -m '%s' --device Vulkan0 -ngl 99 -t 12 -n 16 --temp 0 -p 'The capital of France is' --no-display-prompt" % (os.path.join(HOME, "src/llama.cpp/build-vulkan/bin/llama-cli"), small), 300)
    print("PROGRESS label=dual done=4 total=6 value=small-vulkan-both-split", flush=True)
    res["vk_both"] = streamed_arm("vk-both", "'%s' -m '%s' --device Vulkan0,Vulkan1 -ngl 99 -t 12 -n 16 --temp 0 -p 'The capital of France is' --no-display-prompt" % (os.path.join(HOME, "src/llama.cpp/build-vulkan/bin/llama-cli"), small), 300)
else:
    print("SMALL MODEL NOT FOUND - dual proof skipped, inventory only", flush=True)

print("PROGRESS label=clocks done=5 total=6 value=rocm-smi-end", flush=True)
run("rocm-smi --showclocks --showpower 2>/dev/null | head -24; rocm-smi --showmeminfo vram 2>/dev/null | head -16", 60)
run("sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", 60)
print("PROGRESS label=done done=6 total=6 value=step1-complete", flush=True)
print("Q3S1 RESULTS " + json.dumps({k: list(v) for k, v in res.items()}), flush=True)
print("VERDICT Q3-STEP1: inventory + small-model dual-device Vulkan proof above; RPC binary presence in the inventory decides the Arm A build step", flush=True)
