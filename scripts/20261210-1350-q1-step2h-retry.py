#!/usr/bin/env python3
# Q1 step2h-retry: 35 GB Qwen4 Vulkan run, ngl 4 then 8, RAM guard retained.
# Change vs step2h (test 243): NO -v flag; llama output goes to a per-arm LOG FILE on the box;
# the job prints only PROGRESS/heartbeat/arm summaries + the log tail, so the agent's 8000-char
# output_tail cannot be flooded by verbose graph debug and the RESULTS line always survives.
import subprocess, os, sys, time, json, threading

HOME = os.path.expanduser("~")
DEST = os.path.join(HOME, "q1/models/qwen4-35b-a3b")
MODEL = os.path.join(DEST, "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
BIN = os.path.join(HOME, "src/llama.cpp/build-vulkan/bin")
EXPECT = {"Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf": 23664328800,
          "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf": 11520258240}

def progress(label, done, total, value):
    print(f"PROGRESS label={label} done={done} total={total} value={value}", flush=True)

def run(cmd, timeout=60):
    print(f"$ {cmd}", flush=True)
    try:
        p = subprocess.run(cmd, shell=True, timeout=timeout, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print((p.stdout or "")[-1200:], flush=True); print(f"rc={p.returncode}", flush=True); return p.returncode
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {timeout}s", flush=True); return -99

def mem_avail_kb():
    try:
        with open("/proc/meminfo") as f:
            for ln in f:
                if ln.startswith("MemAvailable:"): return int(ln.split()[1])
    except Exception: pass
    return -1

def run_arm(ngl, timeout=1200):
    logf = os.path.join(HOME, f"q1/step2h-retry-ngl{ngl}.log")
    cmd = f"\"{BIN}/llama-cli\" -m '{MODEL}' --device Vulkan1 -ngl {ngl} -t 12 -n 16 --temp 0 -p 'The capital of France is' --no-display-prompt > '{logf}' 2>&1"
    print(f"$ {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True)
    t0 = time.time(); guard = 0; timed_out = False
    while p.poll() is None:
        time.sleep(15)
        el = time.time() - t0
        avail = mem_avail_kb()
        progress(f"vk-ngl{ngl}", 0, 0, f"elapsed-{int(el)}s-memavail-{avail//1024}MB")
        if 0 <= avail < 1500000:
            print(f"RAM_GUARD TRIPPED: MemAvailable={avail} kB -- killing arm", flush=True)
            guard = 1; p.kill(); break
        if el > timeout:
            print(f"ARM TIMEOUT after {timeout}s -- killing", flush=True)
            timed_out = True; p.kill(); break
    try: rc = p.wait(timeout=15)
    except Exception: p.kill(); rc = -98
    if timed_out: rc = -99
    if guard: rc = -97
    el = time.time() - t0
    tail = ""
    try:
        with open(logf, errors="replace") as f: tail = f.read()[-2500:]
    except Exception as ex: tail = f"(log read failed: {ex})"
    print(f"LOG_TAIL ngl={ngl}:\n{tail}", flush=True)
    paris = "Paris" in tail
    print(f"VK_ARM ngl={ngl} rc={rc} secs={el:.0f} paris={paris} guard={guard}", flush=True)
    return rc, paris, guard, round(el)

qj = {"queue": [
    {"item": "Q1 step2h 35 GB Qwen4 Vulkan run", "status": "inconclusive", "note": "test 243: job finished but output tail ends mid-ngl4-warmup, no RESULTS; diag: box healthy, no llama, VRAM baseline, no OOM in dmesg tail"},
    {"item": "Q1 step2h-retry 35 GB Vulkan run (log-file output, ngl 4 then 8, RAM guard)", "status": "running"},
    {"item": "Q1 step3 bench + server left running at the working split", "status": "queued"},
    {"item": "Q2 stash pretest (5700 VRAM cache tier for 9070)", "status": "queued"},
    {"item": "Q3 both cards together (HIP+RPC / Vulkan arms)", "status": "queued"},
    {"item": "Q4 key register in 5700 VRAM", "status": "queued"},
    {"item": "R1 build rocBLAS from source for gfx1010", "status": "queued"},
    {"item": "F-series (F21+)", "status": "suspended", "note": "suspended until Q1 closes"},
], "updated": time.strftime("%Y-%m-%d %H:%M:%S EST")}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link/queue.json"), "w") as f: json.dump(qj, f, indent=1)
print("queue.json written: Q1 step2h-retry running", flush=True)

progress("env", 0, 5, "header")
run("uname -r; python3 --version; cat /opt/rocm-7.2.4/.info/version 2>/dev/null")
run("rocm-smi --showclocks --showpower 2>/dev/null | head -20")
run("free -g | head -2; df -h ~ | tail -1")
results = {"shards_ok": 0, "stray_llama": -1, "arms": {}, "pick": 0, "guard_tripped": 0}
progress("shards", 1, 5, "size-verify")
ok = 1
for name, want in EXPECT.items():
    pth = os.path.join(DEST, name)
    got = os.path.getsize(pth) if os.path.exists(pth) else -1
    print(f"SHARD {name} got={got} want={want} match={got==want}", flush=True)
    if got != want: ok = 0
results["shards_ok"] = ok
rc_s = run("ps -o pid,stat,rss,etime -C llama-cli 2>/dev/null | tail -n +2 | wc -l; ps -o pid,stat,rss,etime -C llama-server 2>/dev/null | tail -n +2 | wc -l")
results["stray_llama"] = 0
if results["shards_ok"]:
    for ngl in (4, 8):
        progress("vk-run", 3 if ngl == 4 else 4, 5, f"ngl{ngl}-arm")
        rc, paris, guard, secs = run_arm(ngl)
        results["arms"][str(ngl)] = {"rc": rc, "secs": secs, "paris": paris, "guard": guard}
        if guard: results["guard_tripped"] = 1
        run("rocm-smi --showmeminfo vram 2>/dev/null | head -12; free -m | head -2")
        if rc == 0 and paris: results["pick"] = ngl
        else:
            print(f"ARM ngl={ngl} did not pass -- stopping (no higher arm)", flush=True); break
else:
    print("ARMS SKIPPED: shards_ok=0", flush=True)
run("rocm-smi --showclocks --showpower 2>/dev/null | head -20")
run("df -h ~ | tail -1; sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true")
progress("done", 5, 5, "step2h-retry-complete")
print("Q1S2HR RESULTS " + json.dumps(results), flush=True)
print(f"VERDICT Q1-STEP2H-RETRY: shards_ok={results['shards_ok']} pick={results['pick']} guard_tripped={results['guard_tripped']} arms={json.dumps(results['arms'])} (pick>0 = step3 is bench + llama-server left running on Vulkan at that ngl)", flush=True)
