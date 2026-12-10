#!/usr/bin/env python3
# Q1 step2b: -ngl tuning smoke, corrected. Step2 (test 233) copied both shards
# exact-size, built llama-server, canary OK, but every -ngl arm died instantly:
# this llama.cpp build rejects --mmap ("error: invalid argument: --mmap").
# Step2b: read llama-cli --help for the mmap flag spelling, then run the arms
# with the correct form (mmap is llama.cpp's default; if only --no-mmap exists,
# run WITHOUT any mmap flag = mmap on). Timed subprocesses, HVD=1.
import subprocess, os, sys, time, json

HOME = os.path.expanduser("~")
DEST = os.path.join(HOME, "q1/models/qwen4-35b-a3b")
MODEL = os.path.join(DEST, "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
BIN = os.path.join(HOME, "src/llama.cpp/build-hip-gfx1010/bin")

def run(cmd, timeout=120, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    print(f"$ {cmd}", flush=True)
    try:
        p = subprocess.run(cmd, shell=True, timeout=timeout, env=e,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        out = p.stdout or ""
        print(out[-3000:], flush=True)
        print(f"rc={p.returncode}", flush=True)
        return p.returncode, out
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {timeout}s", flush=True)
        return -99, ""

def progress(label, done, total, value):
    print(f"PROGRESS label={label} done={done} total={total} value={value}", flush=True)

# step 0: queue.json
q = {"queue": [
    {"item": "Q1 step2 source + llama-server build + canary", "status": "done", "note": "test 233: shards copied exact, server built, canary OK; -ngl smoke failed on --mmap flag"},
    {"item": "Q1 step2b -ngl tuning smoke (corrected mmap flag)", "status": "running"},
    {"item": "Q1 step3 llama-bench + llama-server left running (split placement)", "status": "queued"},
    {"item": "Q2 stash-card pretest (5700 VRAM cache tier for 9070)", "status": "queued"},
    {"item": "Q3 both cards together (HIP+RPC / Vulkan arms)", "status": "queued"},
    {"item": "Q4 key register in 5700 VRAM", "status": "queued"},
    {"item": "F-series (F21+)", "status": "suspended", "note": "suspended until Q1 closes"},
], "updated": time.strftime("%Y-%m-%d %H:%M:%S EST")}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link/queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written: Q1 step2b running", flush=True)

progress("env", 0, 4, "header")
run("uname -r; python3 --version; cat /opt/rocm-7.2.4/.info/version 2>/dev/null; ls -la " + DEST, 60)
run("rocm-smi --showclocks --showpower 2>/dev/null | head -30", 60)

results = {"mmap_flag": "", "ngl_pick": 0, "ngl_results": {}}

# step 1: help check for the mmap flag spelling
progress("help", 1, 4, "llama-cli-help-mmap")
rc, helpout = run(f"\"{BIN}/llama-cli\" --help 2>&1 | grep -i -A1 -B1 mmap", 60)
mmap_flag = "--mmap" if "--mmap" in helpout else ""
results["mmap_flag"] = mmap_flag if mmap_flag else "(none; default mmap, no flag passed)"
print(f"MMAP_FLAG={results['mmap_flag']}", flush=True)

# step 2: -ngl tuning arms
progress("ngl-smoke", 2, 4, "tuning")
for ngl in (4, 8, 12, 16):
    run("rocm-smi --showmeminfo vram 2>/dev/null | head -12", 60)
    flag = f" {mmap_flag}" if mmap_flag else ""
    t0 = time.time()
    rc, out = run(f"\"{BIN}/llama-cli\" -m '{MODEL}'{flag} -ngl {ngl} -t 12 -n 16 --temp 0 -p 'The capital of France is' --no-display-prompt",
                  900, env={"HIP_VISIBLE_DEVICES": "1"})
    el = time.time() - t0
    ok = 1 if rc == 0 else 0
    results["ngl_results"][str(ngl)] = {"rc": rc, "secs": round(el)}
    print(f"NGL_ARM ngl={ngl} rc={rc} secs={el:.0f} ok={ok}", flush=True)
    if ok:
        results["ngl_pick"] = ngl
    else:
        break

run("rocm-smi --showclocks --showpower 2>/dev/null | head -30", 60)
run("df -h ~ | tail -1; sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", 60)
progress("done", 4, 4, "step2b-complete")
print("Q1S2B RESULTS " + json.dumps(results), flush=True)
print(f"VERDICT Q1-STEP2B: ngl_pick={results['ngl_pick']} mmap_flag={results['mmap_flag']} (per-arm detail in NGL_ARM lines; step3 = bench + server left running at the picked split)", flush=True)
