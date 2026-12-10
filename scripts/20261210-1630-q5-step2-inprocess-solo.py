import subprocess, json, time, os

HOME = "/home/cory"
BLD = os.path.join(HOME, "src/llama.cpp/build-vulkan")
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1", "label": "R1 CLOSED SUCCESS (test 282): stock torch matmul on 5700 XT via from-source rocBLAS", "state": "done"},
    {"id": "Q1-HIP-retry", "label": "Q1 HIP retry DONE (test 283): HIP generates 27.3/16.8 t/s, Vulkan 17.4 still wins", "state": "done"},
    {"id": "Q3-RPC-HIP-retry", "label": "Q3 RPC-HIP retry DONE (test 284): RPC-over-HIP 35B works, Prompt 13.3 / Gen 19.2 t/s, ties Vulkan-RPC 19.4", "state": "done"},
    {"id": "Q5", "label": "Q5 step1 DONE (test 285): RPC-Vulkan all-VRAM 27B split, Prompt 38.7 / Gen 18.3 t/s, VRAM 7402+7750 MB, RAM delta 20 MB. Step2 running: in-process Vulkan split + 9070-alone overflow comparison", "state": "running"},
    {"id": "Q6-Q10", "label": "Q6-Q10 queued", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q5 step1 done/test 285, Q5 step2 running", flush=True)

def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

def mem_avail_mb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except Exception:
        pass
    return 999999

def vram_used():
    rc, out = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'VRAM Total Used'", 30)
    vals = []
    for l in out.splitlines():
        try:
            vals.append(int(l.rsplit(":", 1)[1].strip()) // 1048576)
        except Exception:
            pass
    return vals

print("PROGRESS label=env done=0 total=8 value=header", flush=True)
rc, env = run("uname -r; python3 --version; date; cat /opt/rocm/.info/version 2>/dev/null; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -4", 60)
print("ENV: " + env.replace("\n", " | ")[:500], flush=True)
rc, smi0 = run("rocm-smi --showclocks --showpower 2>/dev/null | head -12; free -m | head -2", 60)
print("SMI_START: " + smi0.replace("\n", " | ")[:600], flush=True)
print("VRAM_START_MB: " + json.dumps(vram_used()), flush=True)
run("pkill -9 -x llama-cli 2>/dev/null; sleep 1; echo stray-check-done", 30)

model = None
if not os.path.isdir("/mnt/win-c/Users"):
    run("sudo -n mkdir -p /mnt/win-c; sudo -n mount -t ntfs3 -o ro /dev/nvme0n1p3 /mnt/win-c", 120)
rc, found = run("find /mnt/win-c/Users -iname '*27B*Q4_K_M*.gguf' 2>/dev/null | head -5", 180)
for l in found.splitlines():
    if l.strip().endswith(".gguf"):
        model = l.strip(); break
print("MODEL27: " + str(model), flush=True)
msize = os.path.getsize(model) if model and os.path.exists(model) else 0
print("MODEL27_BYTES=%d" % msize, flush=True)
cli_bin = os.path.join(BLD, "bin/llama-cli")
print("CLI_EXISTS=%d SIZE=%d" % (int(os.path.exists(cli_bin)), os.path.getsize(cli_bin) if os.path.exists(cli_bin) else 0), flush=True)

def arm(label, devices, idx):
    a = {"label": label, "attempted": 0}
    if not (model and os.path.exists(cli_bin)):
        return a
    a["attempted"] = 1
    cmd = [cli_bin, "-m", model, "--device", devices, "-ngl", "99", "-t", "12", "-n", "32", "--temp", "0",
           "-c", "512", "--batch-size", "64", "--ubatch-size", "64",
           "-p", "The capital of France is", "--no-display-prompt"]
    logp = os.path.join(HOME, "q5-step2-%s.log" % label)
    cap = 600; guard = 0; t0 = time.time()
    avail0 = mem_avail_mb(); avail_min = avail0; vram_peak = vram_used()
    with open(logp, "w") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        while p.poll() is None:
            el = time.time() - t0
            if el > cap:
                p.kill(); guard = -99; break
            if mem_avail_mb() < 1536:
                p.kill(); guard = -98; break
            avail_min = min(avail_min, mem_avail_mb())
            vu = vram_used()
            if len(vu) == len(vram_peak):
                vram_peak = [max(x, y) for x, y in zip(vram_peak, vu)]
            print("PROGRESS label=%s done=%d total=%d value=running" % (label, idx, 8), flush=True)
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pass
    a["rc"] = p.returncode if guard == 0 else guard
    a["secs"] = int(time.time() - t0)
    a["mem_avail_start_mb"] = avail0
    a["mem_avail_min_mb"] = avail_min
    a["mem_used_delta_mb"] = avail0 - avail_min
    a["vram_peak_mb"] = vram_peak
    txt = ""
    try:
        txt = open(logp, errors="ignore").read()
    except Exception:
        pass
    clean = "".join(c if (c.isprintable() or c == "\n") else " " for c in txt)
    a["paris"] = ("Paris" in txt)
    a["rates"] = [l.strip()[:140] for l in clean.splitlines() if "t/s" in l][-2:]
    a["gen_ran"] = bool(a["rates"])
    a["offload_lines"] = [l.strip()[:180] for l in clean.splitlines() if ("offload" in l.lower() or "assigned to device" in l.lower())][:10]
    a["cpu_lines"] = [l.strip()[:180] for l in clean.splitlines() if ("CPU" in l and ("buffer" in l.lower() or "offload" in l.lower()))][:6]
    a["errkeys"] = [l.strip()[:160] for l in clean.splitlines() if ("error" in l.lower() or "out of memory" in l.lower() or "failed to allocate" in l.lower())][:6]
    a["tail"] = clean.replace("\n", " | ")[-300:]
    time.sleep(3)
    return a

arms = []
print("PROGRESS label=inprocess done=2 total=8 value=arm-a", flush=True)
arms.append(arm("q5-inprocess-vk01-27b-ngl99", "Vulkan0,Vulkan1", 3))
print("PROGRESS label=solo done=5 total=8 value=arm-b", flush=True)
arms.append(arm("q5-solo9070-vk0-27b-ngl99", "Vulkan0", 6))

print("PROGRESS label=state done=7 total=8 value=box-state", flush=True)
rc, smi1 = run("rocm-smi --showclocks --showpower 2>/dev/null | head -12; df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ci 'general protection'", 60)
print("SMI_TAIL: " + smi1.replace("\n", " | ")[:600], flush=True)
res = {"model": model, "model_bytes": msize, "arms": [{k: v for k, v in a.items() if k != "tail"} for a in arms]}
print("Q5_STEP2 RESULTS " + json.dumps(res), flush=True)
for a in arms:
    print("ARM_DETAIL " + json.dumps(a)[:900], flush=True)
print("PROGRESS label=done done=8 total=8 value=step2-complete", flush=True)
print("VERDICT Q5-STEP2: in-process arm rc=0 + gen_ran + VRAM up on BOTH cards + small RAM delta = all-VRAM proven in-process too; solo-9070 arm outcome (OOM / spill / RAM delta / rates) is the overflow comparison. Any other rc is the verdict instead.", flush=True)
