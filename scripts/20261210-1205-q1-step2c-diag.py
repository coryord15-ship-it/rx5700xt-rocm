#!/usr/bin/env python3
# Q1 step2c-diag: step2c (test 235) ended abruptly mid ngl=4 arm at elapsed-301s
# with no STREAM_END/RESULTS despite state=finished. Diagnose only: stray
# llama processes, RAM/VRAM, canary re-check. NO model load.
import subprocess, os, sys, time, json

HOME = os.path.expanduser("~")

def progress(label, done, total, value):
    print(f"PROGRESS label={label} done={done} total={total} value={value}", flush=True)

def run(cmd, timeout=120, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    print(f"$ {cmd}", flush=True)
    try:
        p = subprocess.run(cmd, shell=True, timeout=timeout, env=e,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        out = p.stdout or ""
        print(out[-2500:], flush=True)
        print(f"rc={p.returncode}", flush=True)
        return p.returncode, out
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {timeout}s", flush=True)
        return -99, ""

# step 0: queue.json
qj = {"queue": [
    {"item": "Q1 step2c -ngl tuning smoke (streaming, arms 4/8)", "status": "failed", "note": "test 235: ended abruptly mid ngl=4 arm at elapsed-301s, no RESULTS - inconclusive"},
    {"item": "Q1 step2c-diag stray-process / RAM / VRAM / canary check", "status": "running"},
    {"item": "Q1 step2d -ngl streamed retry (pending diag)", "status": "queued"},
    {"item": "Q1 step3 llama-bench + llama-server left running (split placement)", "status": "queued"},
    {"item": "Q2 stash-card pretest (5700 VRAM cache tier for 9070)", "status": "queued"},
    {"item": "Q3 both cards together (HIP+RPC / Vulkan arms)", "status": "queued"},
    {"item": "Q4 key register in 5700 VRAM", "status": "queued"},
    {"item": "F-series (F21+)", "status": "suspended", "note": "suspended until Q1 closes"},
], "updated": time.strftime("%Y-%m-%d %H:%M:%S EST")}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link/queue.json"), "w") as f:
    json.dump(qj, f, indent=1)
print("queue.json written: Q1 step2c-diag running", flush=True)

progress("env", 0, 4, "header")
run("uname -r; python3 --version; cat /opt/rocm-7.2.4/.info/version 2>/dev/null; ls -la ~/q1/models/qwen4-35b-a3b", 60)
run("rocm-smi --showclocks --showpower 2>/dev/null | head -30", 60)

progress("procs", 1, 4, "stray-llama-check")
rcp, outp = run("ps aux | grep -E 'llama|q1-step' | grep -v grep; echo ---; pgrep -a -f llama || echo NO_LLAMA_PROC", 60)
stray = 1 if ("llama-cli" in outp or "llama-server" in outp) else 0
print(f"STRAY_LLAMA={stray}", flush=True)
run("free -g; echo ---; free -m | head -2", 60)
run("rocm-smi --showmeminfo vram 2>/dev/null | head -14", 60)

progress("canary", 2, 4, "hip-vecadd-gfx1010")
run(f"hipcc --offload-arch=gfx1010 -o {HOME}/q1/canary/canary {HOME}/q1/canary/canary.cpp 2>&1 | tail -2", 300)
rc2, out2 = run(f"{HOME}/q1/canary/canary", 120, env={"HIP_VISIBLE_DEVICES": "1"})
canary_ok = 1 if ("CANARY OK" in out2 and rc2 == 0) else 0
print(f"CANARY_OK={canary_ok}", flush=True)

run("df -h ~ | tail -1; sudo -n dmesg 2>/dev/null | tail -5", 60)
progress("done", 4, 4, "diag-complete")
results = {"stray_llama": stray, "canary_ok": canary_ok}
print("Q1S2CDIAG RESULTS " + json.dumps(results), flush=True)
print(f"VERDICT Q1-STEP2C-DIAG: stray_llama={stray} canary_ok={canary_ok} (stray=1 means a leftover llama process was holding resources after step2c died; canary_ok=1 means the 5700 XT still launches clean under HVD=1)", flush=True)
