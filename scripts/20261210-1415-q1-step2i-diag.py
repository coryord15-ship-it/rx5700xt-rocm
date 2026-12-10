#!/usr/bin/env python3
# Q1 step2i-diag: NO model load. Step2i (job 20261210-135910) ended mid-arm at the
# ~607 s heartbeat with no VK_ARM/RESULTS/VERDICT in its output. Read the on-box arm
# log, check for stray llama processes (with state), RAM/VRAM, uptime, dmesg OOM/GP.
import subprocess, os, time, json

HOME = os.path.expanduser("~")

def run(cmd, timeout=60):
    print(f"$ {cmd}", flush=True)
    try:
        p = subprocess.run(cmd, shell=True, timeout=timeout, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print((p.stdout or "")[-1500:], flush=True); print(f"rc={p.returncode}", flush=True); return p.returncode
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {timeout}s", flush=True); return -99

qj = {"queue": [
    {"item": "Q1 step2i 35 GB Qwen4 Vulkan ngl=8 arm alone", "status": "inconclusive", "note": "test 245: job ended mid-arm at ~607 s heartbeat, no RESULTS; diag running"},
    {"item": "Q1 step2i-diag (arm log + stray/RAM/VRAM check)", "status": "running"},
    {"item": "Q1 step3 bench + server left running at the working split", "status": "queued"},
    {"item": "Q2 stash pretest (5700 VRAM cache tier for 9070)", "status": "queued"},
    {"item": "Q3 both cards together (HIP+RPC / Vulkan arms)", "status": "queued"},
    {"item": "Q4 key register in 5700 VRAM", "status": "queued"},
    {"item": "R1 build rocBLAS from source for gfx1010", "status": "queued"},
    {"item": "F-series (F21+)", "status": "suspended", "note": "suspended until Q1 closes"},
], "updated": time.strftime("%Y-%m-%d %H:%M:%S EST")}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link/queue.json"), "w") as f: json.dump(qj, f, indent=1)
print("queue.json written: Q1 step2i inconclusive, diag running", flush=True)

print("PROGRESS label=env done=0 total=4 value=header", flush=True)
run("uname -r; python3 --version; uptime; date")
run("rocm-smi --showclocks --showpower 2>/dev/null | head -12")
print("PROGRESS label=log done=1 total=4 value=arm-log", flush=True)
logf = os.path.join(HOME, "q1/step2i-ngl8.log")
try:
    sz = os.path.getsize(logf)
    print(f"ARM_LOG_SIZE={sz}", flush=True)
    with open(logf, errors="replace") as f: data = f.read()
    print("ARM_LOG_TAIL_BEGIN", flush=True)
    print(data[-2200:], flush=True)
    print("ARM_LOG_TAIL_END", flush=True)
    print(f"ARM_LOG_PARIS={'Paris' in data}", flush=True)
except Exception as ex:
    print(f"ARM_LOG_READ_FAIL {ex}", flush=True)
print("PROGRESS label=stray done=2 total=4 value=process-check", flush=True)
run("ps -C llama-cli,llama-server -o pid,stat,etime,rss,comm 2>/dev/null; echo STRAY_PS_DONE; free -m | head -2")
run("rocm-smi --showmeminfo vram 2>/dev/null | head -14")
print("PROGRESS label=dmesg done=3 total=4 value=dmesg-check", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -ci 'general protection'; sudo -n dmesg 2>/dev/null | grep -i 'oom\\|out of memory\\|killed process' | tail -5; df -h ~ | tail -1")
print("PROGRESS label=done done=4 total=4 value=diag-complete", flush=True)
print("VERDICT Q1 STEP2I-DIAG COMPLETE -- see ARM_LOG_TAIL + stray ps above", flush=True)
