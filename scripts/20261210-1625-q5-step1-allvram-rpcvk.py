import subprocess, json, time, os

HOME = "/home/cory"
SRC = os.path.join(HOME, "src/llama.cpp")
BLD = os.path.join(SRC, "build-vulkan-rpc")
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1", "label": "R1 CLOSED SUCCESS (test 282): stock torch matmul on 5700 XT via from-source rocBLAS", "state": "done"},
    {"id": "Q1-HIP-retry", "label": "Q1 HIP retry DONE (test 283): HIP generates 27.3/16.8 t/s, Vulkan 17.4 still wins", "state": "done"},
    {"id": "Q3-RPC-HIP-retry", "label": "Q3 RPC-HIP retry DONE (test 284): RPC-over-HIP 35B works, Prompt 13.3 / Gen 19.2 t/s, ties Vulkan-RPC 19.4", "state": "done"},
    {"id": "Q5", "label": "Q5 step1 running: all-VRAM split - 27B (16.46 GB) across 9070+5700 via RPC-Vulkan, -ngl 99, VRAM/RSS sampling (zero-RAM-tier proof)", "state": "running"},
    {"id": "Q6-Q10", "label": "Q6-Q10 queued", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q3-RPC-HIP retry done/test 284, Q5 step1 running", flush=True)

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

print("PROGRESS label=env done=0 total=6 value=header", flush=True)
rc, env = run("uname -r; python3 --version; date; cat /opt/rocm/.info/version 2>/dev/null; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -4", 60)
print("ENV: " + env.replace("\n", " | ")[:500], flush=True)
rc, smi0 = run("rocm-smi --showclocks --showpower 2>/dev/null | head -12; free -m | head -2; df -h / | tail -1", 60)
print("SMI_START: " + smi0.replace("\n", " | ")[:600], flush=True)
print("VRAM_START_MB: " + json.dumps(vram_used()), flush=True)
run("pkill -9 -x ggml-rpc-server 2>/dev/null; pkill -9 -x llama-cli 2>/dev/null; sleep 1; echo stray-check-done", 30)

# Locate the 27B model in the LM Studio store
model = None
if not os.path.isdir("/mnt/win-c/Users"):
    run("sudo -n mkdir -p /mnt/win-c; sudo -n mount -t ntfs3 -o ro /dev/nvme0n1p3 /mnt/win-c", 120)
rc, found = run("find /mnt/win-c/Users -iname '*27B*Q4_K_M*.gguf' 2>/dev/null | head -5; find /mnt/win-c/Users -iname '*Qwen3*27B*.gguf' 2>/dev/null | head -5", 180)
for l in found.splitlines():
    if l.strip().endswith(".gguf"):
        model = l.strip(); break
print("MODEL27: " + str(model), flush=True)
msize = os.path.getsize(model) if model and os.path.exists(model) else 0
print("MODEL27_BYTES=%d" % msize, flush=True)

bins = {n: (os.path.getsize(os.path.join(BLD, "bin", n)) if os.path.exists(os.path.join(BLD, "bin", n)) else 0) for n in ["llama-cli", "ggml-rpc-server"]}
print("BINS: " + json.dumps(bins), flush=True)
rpc_bin = os.path.join(BLD, "bin/ggml-rpc-server")
cli_bin = os.path.join(BLD, "bin/llama-cli")
rc, helpout = run(rpc_bin + " --help 2>&1 | head -30", 30) if bins.get("ggml-rpc-server") else (0, "")
print("RPCHELP: " + helpout.replace("\n", " | ")[:500], flush=True)
srv_args = [rpc_bin, "-H", "127.0.0.1", "-p", "50052"]
if "--device" in helpout:
    srv_args += ["--device", "Vulkan1"]
print("SRV_ARGS: " + " ".join(srv_args), flush=True)

arm = {"label": "q5-allvram-rpcvk-27b-ngl99", "attempted": 0}
if model and bins.get("llama-cli") and bins.get("ggml-rpc-server"):
    srvlog_path = os.path.join(HOME, "q5-step1-rpcserver.log")
    srvlog = open(srvlog_path, "w")
    srv = subprocess.Popen(srv_args, stdout=srvlog, stderr=subprocess.STDOUT)
    time.sleep(8)
    arm["server_alive"] = int(srv.poll() is None)
    print("PROGRESS label=q5-arm done=1 total=6 value=server-alive-%s" % arm["server_alive"], flush=True)
    if srv.poll() is None:
        arm["attempted"] = 1
        cmd = [cli_bin, "-m", model, "-ngl", "99", "-t", "12", "-n", "32", "--temp", "0",
               "-c", "512", "--batch-size", "64", "--ubatch-size", "64",
               "-p", "The capital of France is", "--no-display-prompt", "--rpc", "127.0.0.1:50052"]
        logp = os.path.join(HOME, "q5-step1-client.log")
        cap = 1200; guard = 0; t0 = time.time()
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
                    vram_peak = [max(a, b) for a, b in zip(vram_peak, vu)]
                print("PROGRESS label=q5-arm done=%d total=%d value=running" % (int(el), cap), flush=True)
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    pass
        arm["rc"] = p.returncode if guard == 0 else guard
        arm["secs"] = int(time.time() - t0)
        arm["mem_avail_start_mb"] = avail0
        arm["mem_avail_min_mb"] = avail_min
        arm["mem_used_delta_mb"] = avail0 - avail_min
        arm["vram_peak_mb"] = vram_peak
        txt = ""
        try:
            txt = open(logp, errors="ignore").read()
        except Exception:
            pass
        clean = "".join(c if (c.isprintable() or c == "\n") else " " for c in txt)
        arm["paris"] = ("Paris" in txt)
        arm["rates"] = [l.strip()[:140] for l in clean.splitlines() if "t/s" in l][-2:]
        arm["gen_ran"] = bool(arm["rates"])
        arm["offload_lines"] = [l.strip()[:180] for l in clean.splitlines() if ("offload" in l.lower() or "assigned to device" in l.lower() or "RPC" in l)][:10]
        arm["cpu_lines"] = [l.strip()[:180] for l in clean.splitlines() if ("CPU" in l and ("buffer" in l.lower() or "offload" in l.lower()))][:6]
        arm["errkeys"] = [l.strip()[:160] for l in clean.splitlines() if ("error" in l.lower() or "out of memory" in l.lower() or "failed to allocate" in l.lower())][:6]
        arm["tail"] = clean.replace("\n", " | ")[-300:]
    try:
        srv.terminate(); srv.wait(timeout=10)
    except Exception:
        try:
            srv.kill()
        except Exception:
            pass
    try:
        stxt = open(srvlog_path, errors="ignore").read()
        sclean = "".join(c if (c.isprintable() or c == "\n") else " " for c in stxt)
        arm["server_head"] = sclean.replace("\n", " | ")[:400]
        arm["server_errkeys"] = [l.strip()[:160] for l in sclean.splitlines() if ("error" in l.lower() or "out of memory" in l.lower() or "alloc" in l.lower())][:6]
    except Exception:
        arm["server_errkeys"] = []
else:
    print("SKIPPED: model or binaries missing", flush=True)

print("PROGRESS label=state done=5 total=6 value=box-state", flush=True)
rc, smi1 = run("rocm-smi --showclocks --showpower 2>/dev/null | head -12; df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ci 'general protection'", 60)
print("SMI_TAIL: " + smi1.replace("\n", " | ")[:600], flush=True)
res = {"model": model, "model_bytes": msize, "bins": bins, "arm": {k: v for k, v in arm.items() if k not in ("tail", "server_head")}}
print("Q5_STEP1 RESULTS " + json.dumps(res), flush=True)
print("ARM_DETAIL " + json.dumps(arm)[:900], flush=True)
print("PROGRESS label=done done=6 total=6 value=step1-complete", flush=True)
print("VERDICT Q5-STEP1: rc=0 + gen_ran + VRAM up on BOTH cards + small RAM delta = all-VRAM split proven for the RPC-Vulkan route (27B, -ngl 99). Offload/CPU lines in ARM_DETAIL decide the no-CPU-layers claim. Any other rc is the verdict instead.", flush=True)
