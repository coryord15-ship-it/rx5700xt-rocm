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
    {"id": "Q3", "label": "Q3 step1 done/test 251 (small dual-Vulkan proof pass); step2 running: 35B Vulkan arms vk0-solo vs both vs vk1-solo at ngl16 + RPC inventory", "state": "running"},
    {"id": "Q4", "label": "Q4 key register in 5700 VRAM", "state": "queued"},
    {"id": "R1", "label": "R1 rocBLAS from source for gfx1010", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q3 step1 done/test 251, step2 running", flush=True)

def run(cmd, timeout=120):
    print("$ " + cmd, flush=True)
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        out = (p.stdout + p.stderr).strip()
        print(out[-2500:] if out else "(no output)", flush=True)
        print("rc=%d" % p.returncode, flush=True)
        return p.returncode, out
    except subprocess.TimeoutExpired:
        print("TIMEOUT after %ds" % timeout, flush=True)
        return -99, ""

print("PROGRESS label=env done=0 total=5 value=header", flush=True)
run("uname -r; python3 --version; date; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:|Marketing' | head -12", 120)
run("rocm-smi --showclocks --showpower 2>/dev/null | head -24; free -m | head -2; df -h ~ /mnt/win-c 2>/dev/null | tail -2", 60)

print("PROGRESS label=rpc-inventory done=1 total=5 value=rpc-listdevices-compact", flush=True)
run("find ~/src/llama.cpp -name 'rpc-server' -o -name '*rpc*' 2>/dev/null | grep -v '.o$' | head -20; ls ~/src/llama.cpp/build-vulkan/bin/ ~/src/llama.cpp/build-hip-gfx1010/bin/ 2>/dev/null", 60)
run("~/src/llama.cpp/build-vulkan/bin/llama-cli --list-devices 2>&1 | head -20", 120)

MODEL = "/mnt/win-c/Users/coryo/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
print("MODEL_EXISTS=%s" % os.path.exists(MODEL), flush=True)
run("ls -la '%s' 2>&1 | head -2; ps -C llama-cli -o pid,stat,rss 2>/dev/null | head; echo stray-check-done" % MODEL, 60)

CLI = os.path.join(HOME, "src/llama.cpp/build-vulkan/bin/llama-cli")

def streamed_arm(label, devarg, cap=600):
    cmd = "'%s' -m '%s' --device %s -ngl 16 -t 12 -n 16 --temp 0 -p 'The capital of France is' --no-display-prompt" % (CLI, MODEL, devarg)
    print("ARM_START %s: %s" % (label, cmd), flush=True)
    logf = "/home/cory/q3-step2-%s.log" % label
    t0 = time.time(); guard = 0; last_hb = 0
    with open(logf, "w") as lf:
        p = subprocess.Popen(cmd, shell=True, stdout=lf, stderr=subprocess.STDOUT)
        while p.poll() is None:
            el = time.time() - t0
            if el > cap:
                p.kill(); print("ARM %s TIMEOUT cap=%ds" % (label, cap), flush=True); break
            try:
                avail = int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) // 1024
            except Exception:
                avail = 99999
            if avail < 1500:
                guard = 1; p.kill(); print("ARM %s RAM_GUARD availMB=%d" % (label, avail), flush=True); break
            if el - last_hb >= 30:
                last_hb = el
                print("PROGRESS label=%s done=0 total=0 value=elapsed-%ds-availMB-%d" % (label, int(el), avail), flush=True)
            time.sleep(2)
        rc = p.returncode
    secs = int(time.time() - t0)
    try:
        txt = open(logf, errors="ignore").read()
    except Exception:
        txt = ""
    paris = "Paris" in txt
    rates = [l.strip()[:300] for l in txt.splitlines() if "t/s" in l][-4:]
    for r in rates:
        print("RATE %s: %s" % (label, r), flush=True)
    print("ARM_RESULT %s rc=%s secs=%d paris=%s guard=%d logtail:" % (label, rc, secs, paris, guard), flush=True)
    print(txt[-1200:], flush=True)
    run("pkill -f llama-cli 2>/dev/null; sleep 2; echo cleaned", 30)
    return [rc, secs, paris, guard, rates]

res = {}
if os.path.exists(MODEL):
    print("PROGRESS label=vk0-solo done=2 total=5 value=35b-9070-solo-ngl16", flush=True)
    res["vk0_solo16"] = streamed_arm("vk0-solo16", "Vulkan0")
    print("PROGRESS label=vk-both done=3 total=5 value=35b-both-ngl16", flush=True)
    res["vk_both16"] = streamed_arm("vk-both16", "Vulkan0,Vulkan1")
    print("PROGRESS label=vk1-solo done=4 total=5 value=35b-5700-solo-ngl16", flush=True)
    res["vk1_solo16"] = streamed_arm("vk1-solo16", "Vulkan1")
else:
    print("MODEL MISSING - arms skipped (mount gone?)", flush=True)

run("rocm-smi --showclocks --showpower 2>/dev/null | head -24; rocm-smi --showmeminfo vram 2>/dev/null | head -16", 60)
run("sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", 60)
print("PROGRESS label=done done=5 total=5 value=step2-complete", flush=True)
print("Q3S2 RESULTS " + json.dumps(res), flush=True)
print("VERDICT Q3-STEP2: 35B Vulkan ngl16 arms above (vk0-solo baseline vs both-cards vs vk1-solo); RPC inventory at head decides the RPC arm step", flush=True)
