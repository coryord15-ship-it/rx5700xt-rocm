import subprocess, json, time, os

HOME = "/home/cory"
SRC = os.path.join(HOME, "src/llama.cpp")
BLD_VK = os.path.join(SRC, "build-vulkan")
BLD_RPC = os.path.join(SRC, "build-vulkan-rpc")
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1", "label": "R1 CLOSED SUCCESS (test 282): stock torch matmul on 5700 XT via from-source rocBLAS", "state": "done"},
    {"id": "Q1-HIP-retry", "label": "Q1 HIP retry DONE (test 283): HIP 27.3/16.8 t/s, Vulkan 17.4 still wins", "state": "done"},
    {"id": "Q3-RPC-HIP-retry", "label": "Q3 RPC-HIP retry DONE (test 284): RPC-over-HIP 35B works, 13.3/19.2 t/s", "state": "done"},
    {"id": "Q5", "label": "Q5 DONE (tests 285-286): RPC-Vulkan all-VRAM 27B split PROVEN (38.7/18.3, VRAM 7402+7750 MB, RAM delta 20 MB)", "state": "done"},
    {"id": "Q6", "label": "Q6 DONE (test 289): speculative decoding speed-NEGATIVE with verified pairing - plain Gen 21.1 vs spec 9.6 t/s; no prompt-cache flag in this build, no acceptance stats printed", "state": "done"},
    {"id": "Q7", "label": "Q7 step1 running: 35B at fixed -ngl 16 on the 9070 - overflow tiers compared: (a) disk mmap, (b) system RAM (--no-mmap), (c) 5700 VRAM via RPC-Vulkan; Gen rate per tier is the verdict", "state": "running"},
    {"id": "Q8-Q10", "label": "Q8-Q10 queued", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q6 done/test 289, Q7 step1 running", flush=True)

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

print("PROGRESS label=env done=0 total=9 value=header", flush=True)
rc, env = run("uname -r; python3 --version; date; cat /opt/rocm/.info/version 2>/dev/null; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -4", 60)
print("ENV: " + env.replace("\n", " | ")[:500], flush=True)
rc, smi0 = run("rocm-smi --showclocks --showpower 2>/dev/null | head -12; free -m | head -2", 60)
print("SMI_START: " + smi0.replace("\n", " | ")[:600], flush=True)
print("VRAM_START_MB: " + json.dumps(vram_used()), flush=True)
run("pkill -9 -x ggml-rpc-server 2>/dev/null; pkill -9 -x llama-cli 2>/dev/null; sleep 1; echo stray-check-done", 30)

MODEL = "/mnt/win-c/Users/coryo/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
if not os.path.isdir("/mnt/win-c/Users"):
    run("sudo -n mkdir -p /mnt/win-c; sudo -n mount -t ntfs3 -o ro /dev/nvme0n1p3 /mnt/win-c", 120)
print("MODEL_EXISTS=%d" % int(os.path.exists(MODEL)), flush=True)
msize = os.path.getsize(MODEL) if os.path.exists(MODEL) else 0
print("MODEL_SHARD1_BYTES=%d" % msize, flush=True)

cli_vk = os.path.join(BLD_VK, "bin/llama-cli")
cli_rpc = os.path.join(BLD_RPC, "bin/llama-cli")
rpc_bin = os.path.join(BLD_RPC, "bin/ggml-rpc-server")
bins = {"vk_cli": int(os.path.exists(cli_vk)), "rpc_cli": int(os.path.exists(cli_rpc)), "rpc_srv": int(os.path.exists(rpc_bin))}
print("BINS: " + json.dumps(bins), flush=True)
rc, helpout = run(cli_vk + " --help 2>&1", 60) if bins["vk_cli"] else (0, "")
print("NO_MMAP_FLAG=%d USE_MMAP_LINES=%s" % (int("--no-mmap" in helpout), json.dumps([l.strip()[:120] for l in helpout.splitlines() if "mmap" in l.lower()][:4])), flush=True)
rc, srvhelp = run(rpc_bin + " --help 2>&1 | head -30", 30) if bins["rpc_srv"] else (0, "")
srv_args = [rpc_bin, "-H", "127.0.0.1", "-p", "50052"]
if "--device" in srvhelp:
    srv_args += ["--device", "Vulkan1"]
print("SRV_ARGS: " + " ".join(srv_args), flush=True)

BASE = ["-ngl", "16", "-t", "12", "-n", "32", "--temp", "0", "-c", "512",
        "--batch-size", "64", "--ubatch-size", "64",
        "-p", "The capital of France is", "--no-display-prompt"]

def run_arm(label, cmd, idx, server=False):
    a = {"label": label, "attempted": 0}
    srv = None; srvlog_path = os.path.join(HOME, "q7-step1-%s-server.log" % label)
    if server:
        srvlog = open(srvlog_path, "w")
        srv = subprocess.Popen(srv_args, stdout=srvlog, stderr=subprocess.STDOUT)
        time.sleep(8)
        a["server_alive"] = int(srv.poll() is None)
        if srv.poll() is not None:
            return a
    a["attempted"] = 1
    logp = os.path.join(HOME, "q7-step1-%s.log" % label)
    cap = 900; guard = 0; t0 = time.time()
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
            print("PROGRESS label=%s done=%d total=9 value=running-%ds" % (label, idx, int(el)), flush=True)
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
    a["rc"] = p.returncode if guard == 0 else guard
    a["secs"] = int(time.time() - t0)
    a["mem_used_delta_mb"] = avail0 - avail_min
    a["vram_peak_mb"] = vram_peak
    txt = ""
    try:
        txt = open(logp, errors="ignore").read()
    except Exception:
        pass
    clean = "".join(c if (c.isprintable() or c == "\n") else " " for c in txt)
    a["paris"] = ("Paris" in txt)
    a["rates"] = [l.strip()[:160] for l in clean.splitlines() if "t/s" in l][-3:]
    a["gen_ran"] = bool(a["rates"])
    a["offload_lines"] = [l.strip()[:180] for l in clean.splitlines() if ("offload" in l.lower() or "assigned to device" in l.lower() or "RPC" in l or "mmap" in l.lower())][:10]
    a["errkeys"] = [l.strip()[:160] for l in clean.splitlines() if ("error" in l.lower() or "out of memory" in l.lower() or "failed to allocate" in l.lower())][:6]
    a["tail"] = clean.replace("\n", " | ")[-300:]
    if srv is not None:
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
            a["server_errkeys"] = [l.strip()[:160] for l in sclean.splitlines() if ("error" in l.lower() or "out of memory" in l.lower() or "alloc" in l.lower())][:6]
        except Exception:
            a["server_errkeys"] = []
    time.sleep(3)
    return a

arms = []
if os.path.exists(MODEL) and bins["vk_cli"]:
    print("PROGRESS label=tier-a done=1 total=9 value=disk-mmap-arm", flush=True)
    arms.append(run_arm("q7-a-disk-mmap", [cli_vk, "-m", MODEL, "--device", "Vulkan0"] + BASE, 2))
    print("PROGRESS label=tier-b done=3 total=9 value=ram-arm", flush=True)
    arms.append(run_arm("q7-b-ram-nommap", [cli_vk, "-m", MODEL, "--device", "Vulkan0", "--no-mmap"] + BASE, 4))
else:
    print("SKIPPED a/b: model or vk cli missing", flush=True)
if os.path.exists(MODEL) and bins["rpc_cli"] and bins["rpc_srv"]:
    print("PROGRESS label=tier-c done=5 total=9 value=rpc-5700-vram-arm", flush=True)
    arms.append(run_arm("q7-c-rpc-5700vram", [cli_rpc, "-m", MODEL] + BASE + ["--rpc", "127.0.0.1:50052"], 6, server=True))
else:
    print("SKIPPED c: rpc bins missing", flush=True)

print("PROGRESS label=state done=8 total=9 value=box-state", flush=True)
rc, smi1 = run("rocm-smi --showclocks --showpower 2>/dev/null | head -12; df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ci 'general protection'", 60)
print("SMI_TAIL: " + smi1.replace("\n", " | ")[:600], flush=True)
res = {"model": MODEL, "ngl": 16, "arms": [{k: v for k, v in a.items() if k != "tail"} for a in arms]}
print("Q7_STEP1 RESULTS " + json.dumps(res)[:1800], flush=True)
for a in arms:
    print("ARM_DETAIL " + json.dumps(a)[:900], flush=True)
print("PROGRESS label=done done=9 total=9 value=step1-complete", flush=True)
print("VERDICT Q7-STEP1: the three arms' Generation t/s at identical settings (-ngl 16 on the 9070, overflow tier differs) is the verdict: tier (c) 5700-VRAM winning or tying tier (b) RAM while its RAM delta stays near zero = the stash tier proven in a real run; per-arm vram_peak shows which cards actually held layers.", flush=True)
