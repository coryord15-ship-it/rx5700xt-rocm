import subprocess, json, time, os

HOME = "/home/cory"
BLD = os.path.join(HOME, "src/llama.cpp/build-vulkan")
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1", "label": "R1 CLOSED SUCCESS (test 282): stock torch matmul on 5700 XT via from-source rocBLAS", "state": "done"},
    {"id": "Q1-HIP-retry", "label": "Q1 HIP retry DONE (test 283): HIP 27.3/16.8 t/s, Vulkan 17.4 still wins", "state": "done"},
    {"id": "Q3-RPC-HIP-retry", "label": "Q3 RPC-HIP retry DONE (test 284): RPC-over-HIP 35B works, 13.3/19.2 t/s", "state": "done"},
    {"id": "Q5", "label": "Q5 DONE (tests 285-286): RPC-Vulkan all-VRAM 27B split PROVEN (38.7/18.3, VRAM 7402+7750 MB, RAM delta 20 MB)", "state": "done"},
    {"id": "Q6", "label": "Q6 DONE (test 289): speculative decoding speed-NEGATIVE with verified pairing - plain Gen 21.1 vs spec 9.6 t/s", "state": "done"},
    {"id": "Q7", "label": "Q7 DONE (tests 290-292): three overflow tiers - disk-mmap Gen 22.4 (RAM delta 10 MB), system RAM --load-mode none Gen 22.3 (RAM delta 13,851 MB), 5700-VRAM RPC Gen 20.1 (RAM delta 187 MB, 5700 held 4,303 MB). Stash tier ~10% slower than RAM, frees ~13.7 GB system RAM", "state": "done"},
    {"id": "Q8", "label": "Q8 step1 DONE (test 293): VL scope - Qwen3-VL-8B-Instruct Q4_K_M (5,027,784,800 B) + matching mmproj-F16 (1,159,029,824 B) found (spec's Thinking UD-Q4_K_XL NOT in store); test image built (red circle on white, ~/q8/test-red-circle.png). Step2 running: vision run on the 5700 XT ALONE (Vulkan1, -ngl 99, --mmproj + --image); PASS = answer names a red circle + pp/tg recorded", "state": "running"},
    {"id": "Q9-Q10", "label": "Q9-Q10 queued", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q8 step1 done/test 293, Q8 step2 running", flush=True)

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
rc, smi0 = run("rocm-smi --showclocks --showpower 2>/dev/null | head -12; free -m | head -2", 60)
print("SMI_START: " + smi0.replace("\n", " | ")[:600], flush=True)
print("VRAM_START_MB: " + json.dumps(vram_used()), flush=True)
run("pkill -9 -x llama-cli 2>/dev/null; sleep 1; echo stray-check-done", 30)

if not os.path.isdir("/mnt/win-c/Users"):
    run("sudo -n mkdir -p /mnt/win-c; sudo -n mount -t ntfs3 -o ro /dev/nvme0n1p3 /mnt/win-c", 120)

MODEL = "/mnt/win-c/Users/coryo/.lmstudio/models/lmstudio-community/Qwen3-VL-8B-Instruct-GGUF/Qwen3-VL-8B-Instruct-Q4_K_M.gguf"
MMPROJ = "/mnt/win-c/Users/coryo/.lmstudio/models/lmstudio-community/Qwen3-VL-8B-Instruct-GGUF/mmproj-Qwen3-VL-8B-Instruct-F16.gguf"
IMAGE = os.path.join(HOME, "q8/test-red-circle.png")
for tag, p in [("MODEL", MODEL), ("MMPROJ", MMPROJ), ("IMAGE", IMAGE)]:
    print("%s_EXISTS=%d SIZE=%d PATH=%s" % (tag, int(os.path.exists(p)), os.path.getsize(p) if os.path.exists(p) else 0, p), flush=True)
cli_bin = os.path.join(BLD, "bin/llama-cli")
print("CLI_EXISTS=%d" % int(os.path.exists(cli_bin)), flush=True)

print("PROGRESS label=vision done=1 total=6 value=run-5700-alone-vulkan1", flush=True)
a = {"attempted": 0}
if os.path.exists(MODEL) and os.path.exists(MMPROJ) and os.path.exists(IMAGE) and os.path.exists(cli_bin):
    a["attempted"] = 1
    cmd = [cli_bin, "-m", MODEL, "--device", "Vulkan1", "-ngl", "99",
           "--mmproj", MMPROJ, "-t", "12", "-n", "64", "--temp", "0",
           "-c", "2048", "--batch-size", "64", "--ubatch-size", "64",
           "--image", IMAGE,
           "-p", "What shape and color is shown in this image? Answer in one short sentence.",
           "--no-display-prompt"]
    logp = os.path.join(HOME, "q8/q8-step2-vision-vk1.log")
    cap = 900; guard = 0; t0 = time.time()
    avail0 = mem_avail_mb(); avail_min = avail0; vram_peak = vram_used()
    with open(logp, "w") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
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
            print("PROGRESS label=vision done=3 total=6 value=running-%ds" % int(el), flush=True)
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pass
    a["rc"] = p.returncode if guard == 0 else guard
    a["secs"] = int(time.time() - t0)
    a["mem_avail_start_mb"] = avail0
    a["mem_used_delta_mb"] = avail0 - avail_min
    a["vram_peak_mb"] = vram_peak
    txt = ""
    try:
        txt = open(logp, errors="ignore").read()
    except Exception:
        pass
    clean = "".join(c if (c.isprintable() or c == "\n") else " " for c in txt)
    low = clean.lower()
    a["names_red"] = ("red" in low)
    a["names_circle"] = ("circle" in low)
    a["rates"] = [l.strip()[:160] for l in clean.splitlines() if "t/s" in l][-4:]
    a["gen_ran"] = bool(a["rates"])
    a["errkeys"] = [l.strip()[:160] for l in clean.splitlines() if ("error" in l.lower() or "out of memory" in l.lower() or "failed to allocate" in l.lower() or "failed to load" in l.lower())][:8]
    a["answer_tail"] = clean.replace("\n", " | ")[-700:]

print("PROGRESS label=state done=5 total=6 value=box-state", flush=True)
rc, smi1 = run("rocm-smi --showclocks --showpower 2>/dev/null | head -12; df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ci 'general protection'", 60)
print("SMI_TAIL: " + smi1.replace("\n", " | ")[:600], flush=True)
print("Q8_STEP2 RESULTS " + json.dumps(a), flush=True)
print("PROGRESS label=done done=6 total=6 value=step2-complete", flush=True)
print("VERDICT Q8-STEP2: rc=0 + names_red + names_circle + rates present = Q8 PASS (vision runs on the 5700 XT alone, Vulkan1, correct known-answer description, pp/tg in rates). Any other combination is the verdict instead - read rc/errkeys/answer_tail.", flush=True)
