import subprocess, json, time, os

HOME = "/home/cory"
SRC = os.path.join(HOME, "src/llama.cpp")
BLD_VK = os.path.join(SRC, "build-vulkan")
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1", "label": "R1 CLOSED SUCCESS (test 282): stock torch matmul on 5700 XT via from-source rocBLAS", "state": "done"},
    {"id": "Q1-HIP-retry", "label": "Q1 HIP retry DONE (test 283): HIP 27.3/16.8 t/s, Vulkan 17.4 still wins", "state": "done"},
    {"id": "Q3-RPC-HIP-retry", "label": "Q3 RPC-HIP retry DONE (test 284): RPC-over-HIP 35B works, 13.3/19.2 t/s", "state": "done"},
    {"id": "Q5", "label": "Q5 DONE (tests 285-286): RPC-Vulkan all-VRAM 27B split PROVEN (38.7/18.3, VRAM 7402+7750 MB, RAM delta 20 MB)", "state": "done"},
    {"id": "Q6", "label": "Q6 DONE (test 289): speculative decoding speed-NEGATIVE with verified pairing - plain Gen 21.1 vs spec 9.6 t/s", "state": "done"},
    {"id": "Q7", "label": "Q7 step3 running: step1 (test 290) tier-a disk-mmap Gen 22.4, tier-c RPC 5700-VRAM Gen 20.1; step2 (test 291) all guessed mmap flags invalid, source grep found the real switch --load-mode (values auto/none/mmap/mmap+mlock) - step3 runs the RAM tier with --load-mode none at identical settings", "state": "running"},
    {"id": "Q8-Q10", "label": "Q8-Q10 queued", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q7 step2 done/test 291, Q7 step3 running", flush=True)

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

print("PROGRESS label=env done=0 total=5 value=header", flush=True)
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

cli_vk = os.path.join(BLD_VK, "bin/llama-cli")
BASE = ["-ngl", "16", "-t", "12", "-n", "32", "--temp", "0", "-c", "512",
        "--batch-size", "64", "--ubatch-size", "64",
        "-p", "The capital of France is", "--no-display-prompt"]

print("PROGRESS label=ram-tier done=1 total=5 value=load-mode-none", flush=True)
logp = os.path.join(HOME, "q7-step3-ramtier.log")
cap = 900; guard = 0; t0 = time.time()
avail0 = mem_avail_mb(); avail_min = avail0; vram_peak = vram_used()
cmd = [cli_vk, "-m", MODEL, "--device", "Vulkan0", "--load-mode", "none"] + BASE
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
            vram_peak = [max(x, y) for x, y in zip(vu, vram_peak)] if False else [max(x, y) for x, y in zip(vram_peak, vu)]
        print("PROGRESS label=ram-tier done=2 total=5 value=running-%ds" % int(el), flush=True)
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
res = {}
res["rc"] = p.returncode if guard == 0 else guard
res["secs"] = int(time.time() - t0)
res["mem_used_delta_mb"] = avail0 - avail_min
res["vram_peak_mb"] = vram_peak
txt = ""
try:
    txt = open(logp, errors="ignore").read()
except Exception:
    pass
clean = "".join(c if (c.isprintable() or c == "\n") else " " for c in txt)
res["paris"] = ("Paris" in txt)
res["rates"] = [l.strip()[:160] for l in clean.splitlines() if "t/s" in l][-3:]
res["gen_ran"] = bool(res["rates"])
res["errkeys"] = [l.strip()[:160] for l in clean.splitlines() if ("error" in l.lower() or "invalid" in l.lower() or "out of memory" in l.lower())][:6]
print("RAM_TIER " + json.dumps(res)[:900], flush=True)

print("PROGRESS label=state done=4 total=5 value=box-state", flush=True)
rc, smi1 = run("rocm-smi --showclocks --showpower 2>/dev/null | head -12; df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ci 'general protection'", 60)
print("SMI_TAIL: " + smi1.replace("\n", " | ")[:600], flush=True)
print("Q7_STEP3 RESULTS " + json.dumps(res)[:900], flush=True)
print("PROGRESS label=done done=5 total=5 value=step3-complete", flush=True)
print("VERDICT Q7-STEP3: RAM tier = --load-mode none at identical settings (-ngl 16, Vulkan0, -c 512 -b 64 -ub 64 -n 32, temp 0). Its Generation t/s + mem_used_delta vs tier-a disk-mmap 22.4 t/s / RAM delta 10 MB and tier-c RPC 5700-VRAM 20.1 t/s / RAM delta 187 MB (test 290) closes Q7's three-tier comparison.", flush=True)
