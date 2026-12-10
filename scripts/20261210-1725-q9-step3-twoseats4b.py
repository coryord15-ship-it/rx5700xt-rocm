import subprocess, json, time, os, glob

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
    {"id": "Q7", "label": "Q7 DONE (tests 290-292): three overflow tiers - disk-mmap Gen 22.4, system RAM Gen 22.3 (RAM delta 13,851 MB), 5700-VRAM RPC Gen 20.1 (RAM delta 187 MB)", "state": "done"},
    {"id": "Q8", "label": "Q8 PASS (test 294): vision on the 5700 XT ALONE (Vulkan1) - Qwen3-VL-8B-Instruct answered 'A red circle.' Prompt 244.5 / Generation 60.8 t/s", "state": "done"},
    {"id": "Q9", "label": "Q9 step3 running: two seats at once - solo baselines (Seat A 9070/35B -ngl 16 test-252 config; Seat B 5700/Qwen3.5-4B-UD-Q4_K_XL -ngl 99, substitute for the nonexistent 9B per test 296), then BOTH generating simultaneously; contention cost per seat is the result", "state": "running"},
    {"id": "Q10", "label": "Q10 queued: expert watching on the 35B (research the profiling switch first)", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q9 step2 done/test 296, Q9 step3 running", flush=True)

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

if not os.path.isdir("/mnt/win-c/Users"):
    run("sudo -n mkdir -p /mnt/win-c; sudo -n mount -t ntfs3 -o ro /dev/nvme0n1p3 /mnt/win-c", 120)

MODEL_A = "/mnt/win-c/Users/coryo/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
MODEL_B = "/mnt/win-c/Users/coryo/.cache/huggingface/hub/models--unsloth--Qwen3.5-4B-MTP-GGUF/snapshots/86835bf9949e4d14d6860f7910b1340ad4f271a9/Qwen3.5-4B-UD-Q4_K_XL.gguf"
cands_b = [MODEL_B] if os.path.exists(MODEL_B) else []
print("MODELA_EXISTS=%d SIZE=%d" % (int(os.path.exists(MODEL_A)), os.path.getsize(MODEL_A) if os.path.exists(MODEL_A) else 0), flush=True)
print("MODELB_CANDS=" + json.dumps(cands_b)[:400], flush=True)
print("MODELB=%s SIZE=%d" % (MODEL_B, os.path.getsize(MODEL_B) if MODEL_B and os.path.exists(MODEL_B) else 0), flush=True)
cli_bin = os.path.join(BLD, "bin/llama-cli")
print("CLI_EXISTS=%d" % int(os.path.exists(cli_bin)), flush=True)

BASE = ["-t", "12", "-n", "64", "--temp", "0", "-c", "512", "-b", "64", "-ub", "64",
        "-p", "The capital of France is", "--no-display-prompt"]

def parse_log(path):
    txt = ""
    try:
        txt = open(path, errors="ignore").read()
    except Exception:
        pass
    clean = "".join(c if (c.isprintable() or c == "\n") else " " for c in txt)
    rates = [l.strip()[:160] for l in clean.splitlines() if "t/s" in l][-4:]
    errs = [l.strip()[:160] for l in clean.splitlines() if ("error" in l.lower() or "out of memory" in l.lower() or "failed to allocate" in l.lower())][:6]
    return {"rates": rates, "gen_ran": bool(rates), "paris": ("paris" in clean.lower()), "errkeys": errs, "tail": clean.replace("\n", " | ")[-300:]}

def run_one(tag, cmd, cap, done_n):
    print("PROGRESS label=%s done=%d total=8 value=start" % (tag, done_n), flush=True)
    logp = os.path.join(HOME, "q9s3-%s.log" % tag)
    os.makedirs(HOME, exist_ok=True)
    t0 = time.time(); guard = 0
    avail0 = mem_avail_mb(); avail_min = avail0; vpeak = vram_used()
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
            if len(vu) == len(vpeak):
                vpeak = [max(x, y) for x, y in zip(vpeak, vu)]
            print("PROGRESS label=%s done=%d total=8 value=running-%ds" % (tag, done_n, int(el)), flush=True)
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
    r = parse_log(logp)
    r.update({"rc": p.returncode if guard == 0 else guard, "secs": int(time.time() - t0),
              "ram_delta_mb": avail0 - avail_min, "vram_peak_mb": vpeak})
    print("%s RESULT " % tag.upper() + json.dumps(r), flush=True)
    return r

res = {}
ok = os.path.exists(MODEL_A) and MODEL_B and os.path.exists(cli_bin)
if ok:
    res["soloA"] = run_one("soloA-9070-35b", [cli_bin, "-m", MODEL_A, "--device", "Vulkan0", "-ngl", "16"] + BASE, 900, 2)
    run("pkill -9 -x llama-cli 2>/dev/null; sleep 2; echo cleared", 30)
    res["soloB"] = run_one("soloB-5700-4b", [cli_bin, "-m", MODEL_B, "--device", "Vulkan1", "-ngl", "99"] + BASE, 900, 4)
    run("pkill -9 -x llama-cli 2>/dev/null; sleep 2; echo cleared", 30)
    # simultaneous dual run
    print("PROGRESS label=dual done=5 total=8 value=start-both", flush=True)
    logA = os.path.join(HOME, "q9s3-dualA.log"); logB = os.path.join(HOME, "q9s3-dualB.log")
    t0 = time.time(); guard = 0; cap = 900
    avail0 = mem_avail_mb(); avail_min = avail0; vpeak = vram_used()
    with open(logA, "w") as fa, open(logB, "w") as fb:
        pa = subprocess.Popen([cli_bin, "-m", MODEL_A, "--device", "Vulkan0", "-ngl", "16"] + BASE, stdout=fa, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        pb = subprocess.Popen([cli_bin, "-m", MODEL_B, "--device", "Vulkan1", "-ngl", "99"] + BASE, stdout=fb, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        while pa.poll() is None or pb.poll() is None:
            el = time.time() - t0
            if el > cap:
                for p in (pa, pb):
                    if p.poll() is None: p.kill()
                guard = -99; break
            if mem_avail_mb() < 1536:
                for p in (pa, pb):
                    if p.poll() is None: p.kill()
                guard = -98; break
            avail_min = min(avail_min, mem_avail_mb())
            vu = vram_used()
            if len(vu) == len(vpeak):
                vpeak = [max(x, y) for x, y in zip(vpeak, vu)]
            print("PROGRESS label=dual done=6 total=8 value=running-%ds" % int(el), flush=True)
            try:
                pa.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            try:
                pb.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
    dual = {"guard": guard, "secs": int(time.time() - t0), "ram_delta_mb": avail0 - avail_min, "vram_peak_mb": vpeak,
            "A": parse_log(logA), "B": parse_log(logB), "rcA": pa.returncode, "rcB": pb.returncode}
    res["dual"] = dual
    print("DUAL RESULT " + json.dumps(dual), flush=True)

print("PROGRESS label=state done=7 total=8 value=box-state", flush=True)
rc, smi1 = run("rocm-smi --showclocks --showpower 2>/dev/null | head -12; df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ci 'general protection'", 60)
print("SMI_TAIL: " + smi1.replace("\n", " | ")[:600], flush=True)
print("Q9_STEP3 RESULTS " + json.dumps(res), flush=True)
print("PROGRESS label=done done=8 total=8 value=step1-complete", flush=True)
print("VERDICT Q9-STEP3: read soloA/soloB Gen rates vs dual A/B Gen rates - the per-seat drop under simultaneous generation is the contention cost. Seat B = Qwen3.5-4B-UD-Q4_K_XL (test 296 substitute; no 9B exists on the box). rc!=0 or missing rates in any arm = that arm's verdict instead.", flush=True)
