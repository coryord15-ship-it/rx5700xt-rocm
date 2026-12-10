#!/usr/bin/env python3
# Q1 step2g-fix: step2g (test 240) failed at CMake configure ONLY because glslc is missing ("Could NOT find Vulkan (missing: glslc)"). Vulkan/RADV itself enumerates the 5700 XT (deviceID 0x731f). Fix: install glslc via apt (timed; apt-get update fallback), verify, then re-run the step2g flow with the configure rc captured WITHOUT a pipe (step2g's pipe-through-tail masked the real rc): Vulkan configure + streamed build in build-vulkan + --list-devices + SMALL-model smoke (Qwen2.5-0.5B) on the 5700 XT Vulkan device. NO 35 GB attempt this step.
import subprocess, os, sys, time, json, threading, queue, re

HOME = os.path.expanduser("~")
SRC = os.path.join(HOME, "src/llama.cpp")
BUILD = os.path.join(SRC, "build-vulkan")
BIN = os.path.join(BUILD, "bin")
SMALL = os.path.join(HOME, "l2r/models/qwen2.5-0.5b-instruct-q4_k_m.gguf")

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

def run_stream(cmd, timeout, env=None, label="stream"):
    e = dict(os.environ)
    if env: e.update(env)
    print(f"$ {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, env=e, stdout=subprocess.PIPE,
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
    t0 = time.time(); last_hb = t0; collected = []; timed_out = False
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
            progress(label, 0, 0, f"elapsed-{int(now-t0)}s"); last_hb = now
        if now - t0 > timeout:
            timed_out = True; p.kill(); break
        if p.poll() is not None and q.empty(): break
    try: rc = p.wait(timeout=10)
    except Exception: p.kill(); rc = -98
    el = time.time() - t0
    if timed_out: rc = -99
    print(f"STREAM_END label={label} rc={rc} secs={el:.0f}", flush=True)
    return rc, "".join(collected), el

# step 0: queue.json
qj = {"queue": [
    {"item": "Q1 step2g Vulkan build + small-model smoke on 5700 XT (pivot, no rocBLAS)", "status": "failed", "note": "test 240: CMake configure failed - glslc missing; Vulkan/RADV sees the 5700 XT fine"},
    {"item": "Q1 step2g-fix install glslc + Vulkan build + small-model smoke", "status": "running"},
    {"item": "Q1 step2h 35 GB Qwen4 Vulkan run at the 5700/RAM/disk split (if small smoke passes)", "status": "queued"},
    {"item": "Q1 step3 bench + server left running at the working split", "status": "queued"},
    {"item": "Q2 stash-card pretest (5700 VRAM cache tier for 9070)", "status": "queued"},
    {"item": "Q3 both cards together (HIP+RPC / Vulkan arms)", "status": "queued"},
    {"item": "Q4 key register in 5700 VRAM", "status": "queued"},
    {"item": "R1 build rocBLAS from source for gfx1010", "status": "queued"},
    {"item": "F-series (F21+)", "status": "suspended", "note": "suspended until Q1 closes"},
], "updated": time.strftime("%Y-%m-%d %H:%M:%S EST")}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link/queue.json"), "w") as f:
    json.dump(qj, f, indent=1)
print("queue.json written: Q1 step2g-fix running", flush=True)

progress("env", 0, 6, "header")
run("uname -r; python3 --version; cat /opt/rocm-7.2.4/.info/version 2>/dev/null; ls -la " + SMALL, 60)
run("which vulkaninfo glslc glslangValidator cmake ninja; apt-cache policy glslc glslang-tools 2>/dev/null | head -20", 60)
run("rocm-smi --showclocks --showpower 2>/dev/null | head -30", 60)
run("free -g | head -2; df -h ~ | tail -1", 60)

results = {"install_rc": -1, "glslc_ok": 0, "configure_rc": -1, "build_rc": -1, "binaries_present": 0, "vk5700_device": "", "small_smoke_rc": -1, "small_ok": 0}

# step 1: install glslc (timed subprocesses; update fallback only if the first install fails)
progress("glslc-install", 1, 6, "apt-install-glslc")
rc_i, out_i = run("sudo -n apt-get install -y glslc 2>&1 | tail -8", 600)
if rc_i != 0:
    print("first install attempt failed; running apt-get update then retrying once", flush=True)
    run("sudo -n apt-get update 2>&1 | tail -4", 900)
    rc_i, out_i = run("sudo -n apt-get install -y glslc 2>&1 | tail -8", 600)
results["install_rc"] = rc_i
rc_v, out_v = run("which glslc; glslc --version 2>&1 | head -3", 60)
results["glslc_ok"] = 1 if (rc_v == 0 and "glslc" in out_v.lower()) else 0
print(f"GLSLC_OK={results['glslc_ok']}", flush=True)

# step 2: configure (rc captured directly, no pipe) + streamed build
if results["glslc_ok"]:
    progress("vk-build", 2, 6, "configure")
    p = subprocess.run(f"cmake -S {SRC} -B {BUILD} -DGGML_VULKAN=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release",
                       shell=True, timeout=600, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    cout = p.stdout or ""
    print("\n".join(cout.splitlines()[-15:]), flush=True)
    results["configure_rc"] = p.returncode
    print(f"CONFIGURE_RC={p.returncode}", flush=True)
    if p.returncode == 0:
        progress("vk-build", 3, 6, "compile-streamed")
        rc_b, out_b, el_b = run_stream(f"cmake --build {BUILD} -j 12 --target llama-cli llama-bench llama-server 2>&1", 2400, label="vk-build")
        results["build_rc"] = rc_b
        run(f"ls -la {BIN}/llama-cli {BIN}/llama-bench {BIN}/llama-server 2>&1", 60)
        results["binaries_present"] = 1 if os.path.exists(os.path.join(BIN, "llama-cli")) else 0
    else:
        print("BUILD SKIPPED: configure failed (real rc above)", flush=True)
else:
    print("CONFIGURE+BUILD SKIPPED: glslc still missing after install attempts", flush=True)

# step 3: device list + small smoke on the 5700 XT Vulkan device
progress("vk-smoke", 4, 6, "list-devices")
if results["binaries_present"]:
    rc_d, out_d = run(f"\"{BIN}/llama-cli\" --list-devices 2>&1 | head -20", 120)
    m = re.search(r"(Vulkan\d+)[^\n]*5700", out_d)
    if not m:
        m = re.search(r"(Vulkan\d+)[^\n]*gfx1010", out_d, re.IGNORECASE)
    dev = m.group(1) if m else ""
    results["vk5700_device"] = dev
    print(f"VK5700_DEVICE={dev}", flush=True)
    if dev:
        progress("vk-smoke", 5, 6, "small-model-0.5b")
        rc_s, out_s, el_s = run_stream(
            f"\"{BIN}/llama-cli\" -m '{SMALL}' --device {dev} -ngl 99 -t 12 -n 32 --temp 0 -p 'The capital of France is' --no-display-prompt 2>&1",
            900, label="vk-small-smoke")
        results["small_smoke_rc"] = rc_s
        results["small_ok"] = 1 if (rc_s == 0 and "Paris" in out_s) else 0
        print(f"SMALL_SMOKE rc={rc_s} secs={el_s:.0f} paris={'Paris' in out_s}", flush=True)
    else:
        print("SMALL SMOKE SKIPPED: no 5700 XT Vulkan device in --list-devices", flush=True)
else:
    print("SMOKE SKIPPED: no binaries", flush=True)

run("rocm-smi --showmeminfo vram 2>/dev/null | head -12", 60)
run("rocm-smi --showclocks --showpower 2>/dev/null | head -30", 60)
run("df -h ~ | tail -1; sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", 60)
progress("done", 6, 6, "step2gfix-complete")
print("Q1S2GFIX RESULTS " + json.dumps(results), flush=True)
print(f"VERDICT Q1-STEP2G-FIX: glslc_ok={results['glslc_ok']} configure_rc={results['configure_rc']} build_rc={results['build_rc']} vk5700_device={results['vk5700_device']} small_ok={results['small_ok']} (a passing small smoke = step2h is the 35 GB Qwen4 Vulkan run on the 5700 XT split; a failure is recorded as-is)", flush=True)
