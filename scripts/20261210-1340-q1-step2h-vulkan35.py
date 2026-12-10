#!/usr/bin/env python3
# Q1 step2h: 35 GB Qwen4 Vulkan run at Cory's placement (5700 XT first, RAM second, disk underneath via mmap default).
# step2g-fix2 (test 242) proved the Vulkan build + small-model smoke on the 5700 XT (Vulkan1).
# Arms: -ngl 4 first, then -ngl 8 if 4 passes (test-first). Each arm streamed, 1200 s cap, -t 12, -n 16.
# RAM GUARD (lesson of the 12:35 freeze, tests 234-237): heartbeat reads MemAvailable; if it drops
# under 1.5 GB the arm is KILLED and marked thrash_guard=1 -- the box must never thrash to death again.
import subprocess, os, sys, time, json, threading, queue

HOME = os.path.expanduser("~")
DEST = os.path.join(HOME, "q1/models/qwen4-35b-a3b")
MODEL = os.path.join(DEST, "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
BIN = os.path.join(HOME, "src/llama.cpp/build-vulkan/bin")
EXPECT = {"Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf": 23664328800,
          "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf": 11520258240}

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
        print(out[-2000:], flush=True)
        print(f"rc={p.returncode}", flush=True)
        return p.returncode, out
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {timeout}s", flush=True)
        return -99, ""

def mem_avail_kb():
    try:
        with open("/proc/meminfo") as f:
            for ln in f:
                if ln.startswith("MemAvailable:"):
                    return int(ln.split()[1])
    except Exception:
        pass
    return -1

def run_stream_guard(cmd, timeout, label="stream"):
    print(f"$ {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    q = queue.Queue()
    def reader():
        try:
            for line in p.stdout:
                q.put(line)
        except Exception:
            pass
        q.put(None)
    threading.Thread(target=reader, daemon=True).start()
    t0 = time.time(); last_hb = t0; collected = []
    timed_out = False; guard = 0
    while True:
        try:
            line = q.get(timeout=5)
            if line is None: break
            collected.append(line)
            sys.stdout.write(line if line.endswith("\n") else line + "\n"); sys.stdout.flush()
        except queue.Empty:
            pass
        now = time.time()
        if now - last_hb >= 30:
            avail = mem_avail_kb()
            progress(label, 0, 0, f"elapsed-{int(now-t0)}s-memavail-{avail//1024}MB")
            try:
                snap = subprocess.run("ps -o pid,stat,rss,etime -C llama-cli 2>/dev/null | head -3; free -m | head -2",
                    shell=True, timeout=10, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                print("HEARTBEAT_SNAP " + (snap.stdout or "").replace("\n", " | ")[:600], flush=True)
            except Exception as ex:
                print(f"HEARTBEAT_SNAP failed: {ex}", flush=True)
            if 0 <= avail < 1500000:
                print(f"RAM_GUARD TRIPPED: MemAvailable={avail} kB < 1500000 kB -- killing arm to prevent thrash freeze", flush=True)
                guard = 1; p.kill(); break
            last_hb = now
        if now - t0 > timeout:
            timed_out = True; p.kill(); break
        if p.poll() is not None and q.empty(): break
    try: rc = p.wait(timeout=10)
    except Exception: p.kill(); rc = -98
    el = time.time() - t0
    if timed_out: rc = -99
    if guard: rc = -97
    print(f"STREAM_END label={label} rc={rc} secs={el:.0f} guard={guard}", flush=True)
    return rc, "".join(collected), el, guard

# step 0: queue.json
qj = {"queue": [
    {"item": "Q1 step2g-fix2 SPIRV/glslang deps + Vulkan build + small smoke", "status": "done", "note": "test 242: deps installed, configure+build rc=0, Vulkan1=5700 XT, small 0.5B smoke PASS (Paris, gen 127.4 t/s)"},
    {"item": "Q1 step2h 35 GB Qwen4 Vulkan run (ngl 4 then 8, RAM guard)", "status": "running"},
    {"item": "Q1 step3 bench + server left running at the working split", "status": "queued"},
    {"item": "Q2 stash pretest (5700 VRAM cache tier for 9070)", "status": "queued"},
    {"item": "Q3 both cards together (HIP+RPC / Vulkan arms)", "status": "queued"},
    {"item": "Q4 key register in 5700 VRAM", "status": "queued"},
    {"item": "R1 build rocBLAS from source for gfx1010", "status": "queued"},
    {"item": "F-series (F21+)", "status": "suspended", "note": "suspended until Q1 closes"},
], "updated": time.strftime("%Y-%m-%d %H:%M:%S EST")}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link/queue.json"), "w") as f:
    json.dump(qj, f, indent=1)
print("queue.json written: Q1 step2h running", flush=True)

progress("env", 0, 5, "header")
run("uname -r; python3 --version; cat /opt/rocm-7.2.4/.info/version 2>/dev/null", 60)
run("rocm-smi --showclocks --showpower 2>/dev/null | head -30", 60)
run("free -g | head -2; df -h ~ | tail -1", 60)

results = {"shards_ok": 0, "stray_llama": -1, "arms": {}, "pick": 0, "guard_tripped": 0}

progress("shards", 1, 5, "size-verify")
ok = 1
for name, want in EXPECT.items():
    pth = os.path.join(DEST, name)
    got = os.path.getsize(pth) if os.path.exists(pth) else -1
    print(f"SHARD {name} got={got} want={want} match={got==want}", flush=True)
    if got != want: ok = 0
results["shards_ok"] = ok

progress("stray-check", 2, 5, "ps-C-llama")
rc_s, out_s = run("ps -o pid,stat,rss,etime -C llama-cli 2>/dev/null; ps -o pid,stat,rss,etime -C llama-server 2>/dev/null; echo DONE_PS", 60)
body = [ln for ln in out_s.splitlines() if ln.strip() and not ln.strip().startswith("PID") and "DONE_PS" not in ln and not ln.startswith("ps -o")]
results["stray_llama"] = 1 if body else 0
print(f"STRAY_LLAMA={results['stray_llama']}", flush=True)
run("rocm-smi --showmeminfo vram 2>/dev/null | head -12", 60)

if results["shards_ok"] and not results["stray_llama"]:
    for ngl in (4, 8):
        progress("vk-run", 3 if ngl == 4 else 4, 5, f"ngl{ngl}-arm")
        rc, out, el, guard = run_stream_guard(
            f"\"{BIN}/llama-cli\" -m '{MODEL}' --device Vulkan1 -ngl {ngl} -t 12 -n 16 --temp 0 -v -p 'The capital of France is' --no-display-prompt 2>&1",
            1200, label=f"vk-ngl{ngl}")
        paris = "Paris" in out
        results["arms"][str(ngl)] = {"rc": rc, "secs": round(el), "paris": paris, "guard": guard}
        if guard: results["guard_tripped"] = 1
        print(f"VK_ARM ngl={ngl} rc={rc} secs={el:.0f} paris={paris} guard={guard}", flush=True)
        run("rocm-smi --showmeminfo vram 2>/dev/null | head -12; free -m | head -2", 60)
        if rc == 0 and paris:
            results["pick"] = ngl
        else:
            print(f"ARM ngl={ngl} did not pass -- stopping (no higher arm)", flush=True)
            break
else:
    print("ARMS SKIPPED: shards_ok=0 or stray llama present", flush=True)

run("rocm-smi --showclocks --showpower 2>/dev/null | head -30", 60)
run("df -h ~ | tail -1; sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", 60)
progress("done", 5, 5, "step2h-complete")
print("Q1S2H RESULTS " + json.dumps(results), flush=True)
print(f"VERDICT Q1-STEP2H: shards_ok={results['shards_ok']} pick={results['pick']} guard_tripped={results['guard_tripped']} arms={json.dumps(results['arms'])} (pick>0 = step3 is bench + llama-server left running on Vulkan at that ngl; guard=1 means the RAM guard saved the box from a thrash, record as-is)", flush=True)
