#!/usr/bin/env python3
"""L1 probe 3 step7: test-first compile proof for the torch gfx1010 build.
Configure passed in step6 (HIPIFY_RC=0, HIP_FILE_PRESENT, CMAKE_RC=0,
'Building PyTorch for GPU arch: gfx1010'). This job compiles ONLY the
small core targets (c10 + c10_hip) in build-probe as a timed subprocess:
proof that gfx1010 compilation works before any full-build split is
planned. NO full build, NO GPU test.
"""
import json, subprocess, time

HOME = "/home/cory"
RESULTS = {}

def run(cmd, timeout=120):
    print("$ " + cmd, flush=True)
    try:
        p = subprocess.run(["bash", "-lc", cmd], capture_output=True,
                           text=True, timeout=timeout)
        out = (p.stdout + p.stderr).strip()
        print(out[-3000:] if out else "(no output)", flush=True)
        print("rc=%d" % p.returncode, flush=True)
        return p.returncode
    except subprocess.TimeoutExpired:
        print("TIMEOUT after %ds" % timeout, flush=True)
        return -99

# --- step 0: queue.json ---
print("PROGRESS label=queue done=0 total=6 value=writing-queue-json", flush=True)
q = [
    {"id": "L0", "name": "Resource monitors (nvtop/btop)", "status": "done"},
    {"id": "L0b", "name": "Mission Center install", "status": "done"},
    {"id": "L1", "name": "Torch probes gfx1010 — probe 3 step7: compile proof (c10/c10_hip)", "status": "running"},
    {"id": "L5", "name": "Watch page rebuild (Jobs/Monitor tabs)", "status": "done"},
    {"id": "L2", "name": "llama.cpp Linux build", "status": "blocked"},
    {"id": "L3", "name": "Library re-verification w/ clock+power logging", "status": "queued"},
    {"id": "L4", "name": "Tensile generation for gfx1010 (5700 XT only)", "status": "done"},
]
with open(HOME + "/joe-link/queue.json", "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

# --- env header ---
print("=== ENV HEADER ===", flush=True)
RESULTS["env_rc"] = run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; "
                        "~/venv-torch-build/bin/python --version; "
                        "/opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:|Marketing' | head -8")
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -14")

# --- step 1: build size survey ---
print("PROGRESS label=l1p3s7 done=1 total=6 value=build-size-survey", flush=True)
RESULTS["survey_rc"] = run(
    "cd ~/src/pytorch/build-probe && ~/venv-torch-build/bin/ninja -t targets all 2>/dev/null | wc -l; "
    "~/venv-torch-build/bin/ninja -n 2>/dev/null | wc -l; "
    "ls ~/src/pytorch/c10/hip/impl/hip_cmake_macros.h.in")

# --- step 2: compile proof c10 + c10_hip (timed) ---
print("PROGRESS label=l1p3s7 done=2 total=6 value=compiling-c10-c10hip", flush=True)
t0 = time.time()
RESULTS["compile_rc"] = run(
    "cd ~/src/pytorch && timeout 1200 ~/venv-torch-build/bin/cmake --build build-probe "
    "--target c10 c10_hip -j 12 > ~/torch-compile-proof.log 2>&1; echo COMPILE_RC=$?; "
    "tail -6 ~/torch-compile-proof.log; "
    "grep -cE 'error:' ~/torch-compile-proof.log; "
    "grep -m4 -E 'error:|FAILED' ~/torch-compile-proof.log",
    timeout=1400)
RESULTS["compile_secs"] = round(time.time() - t0, 1)

# --- step 3: artifacts + gfx1010 code objects ---
print("PROGRESS label=l1p3s7 done=4 total=6 value=artifact-check", flush=True)
RESULTS["artifact_rc"] = run(
    "find ~/src/pytorch/build-probe -name 'libc10*.so' -o -name 'libc10*.a' 2>/dev/null | head -6; "
    "find ~/src/pytorch/build-probe -name '*.o' | wc -l; "
    "SO=$(find ~/src/pytorch/build-probe -name 'libc10_hip.so' | head -1); echo SO=$SO; "
    "test -n \"$SO\" && /opt/rocm/bin/llvm-objdump --offloading $SO 2>/dev/null | grep -m3 -i gfx1010; "
    "grep -m2 'gfx1010' ~/torch-compile-proof.log")

# --- step 4: disk + dmesg ---
print("PROGRESS label=l1p3s7 done=5 total=6 value=disk-and-dmesg", flush=True)
RESULTS["disk_rc"] = run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -iE 'general protection' | tail -2")

print("L1P3S7 RESULTS " + json.dumps(RESULTS), flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -12")
print("VERDICT L1-P3-S7 compile proof - see COMPILE_RC / artifact lines above. "
      "No full build started, no GPU test run.", flush=True)
print("PROGRESS label=done done=6 total=6 value=l1p3s7-complete", flush=True)
