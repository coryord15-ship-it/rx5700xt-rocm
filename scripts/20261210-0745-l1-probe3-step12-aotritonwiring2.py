#!/usr/bin/env python3
"""L1 probe 3 step12: AOTriton wiring, round 2.
Step11 (test 188) read the TAIL of cmake/External/aotriton.cmake (the
source-build arm passes -DAOTRITON_TARGET_ARCH=${PYTORCH_ROCM_ARCH})
but the file's HEAD - the guard condition - fell outside the agent's
8000-char output tail, the tree-wide grep surfaced only the External
file itself, and the step10 error extraction again missed the
target_gpus lines. This job captures exactly those three things with
small outputs: (1) head -55 of aotriton.cmake; (2) who includes it and
under what condition (caffe2/CMakeLists.txt, cmake/Dependencies.cmake,
aten CMakeLists, FLASH/MEM_EFFICIENT attention options); (3) the
target_gpus lines in ~/torch-hipobj2.log + the aotriton_runtime
source's own CMakeLists. NO compile, NO GPU test.
"""
import json, os, subprocess

HOME = os.path.expanduser("~")
RESULTS = {}

def run(cmd, timeout=300, cap=2400):
    print("$ " + cmd[:200], flush=True)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        out = (r.stdout + r.stderr).strip()
        print(out[-cap:] if out else "(no output)", flush=True)
        print("rc=%d" % r.returncode, flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print("TIMEOUT after %ds" % timeout, flush=True)
        return -999, ""

print("PROGRESS label=queue done=0 total=6 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 07:45 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step11: AOTriton wiring diagnosis", "status": "done", "note": "test 188: External cmake tail read (source arm gets PYTORCH_ROCM_ARCH); guard condition + step10 target_gpus error still uncaptured"},
  {"name": "L1 probe 3 step12: AOTriton wiring round 2", "status": "running", "note": "head of aotriton.cmake, include site + condition, target_gpus error lines; NO compile, NO GPU test"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": "reshapes on L1 outcome"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; ~/venv-torch-build/bin/python --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:' | head -6", cap=900)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -10", cap=500)

print("PROGRESS label=l1p3s12 done=1 total=6 value=head-aotriton-cmake", flush=True)
rc, out = run("cd ~/src/pytorch && head -55 cmake/External/aotriton.cmake", cap=3000)
RESULTS["head_rc"] = rc

print("PROGRESS label=l1p3s12 done=2 total=6 value=include-site-and-condition", flush=True)
rc, out = run("cd ~/src/pytorch && grep -rn -i -C2 'aotriton' caffe2/CMakeLists.txt cmake/Dependencies.cmake aten/src/ATen/CMakeLists.txt CMakeLists.txt 2>/dev/null | head -60", cap=3000)
RESULTS["include_rc"] = rc

print("PROGRESS label=l1p3s12 done=3 total=6 value=attention-options", flush=True)
rc, out = run("cd ~/src/pytorch && grep -rn 'FLASH_ATTENTION\\|MEM_EFFICIENT' CMakeLists.txt cmake/ 2>/dev/null | grep -iv aotriton.cmake | head -20", cap=2000)
RESULTS["attn_rc"] = rc

print("PROGRESS label=l1p3s12 done=4 total=6 value=target-gpus-error-step10", flush=True)
rc, out = run("grep -n 'target_gpus' ~/torch-hipobj2.log 2>/dev/null | head -8; echo ---GENLOG---; grep -rn 'target_gpus' ~/src/pytorch/build-probe/aotriton/src/aotriton_runtime/v3src/CMakeLists.txt ~/src/pytorch/build-probe/aotriton/src/aotriton_runtime/CMakeLists.txt 2>/dev/null | head -10", cap=2400)
RESULTS["tg_rc"] = rc

print("PROGRESS label=l1p3s12 done=5 total=6 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -iE 'general protection' | tail -2; true", cap=500)

print("L1P3S12 RESULTS " + json.dumps(RESULTS), flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -10", cap=500)
print("VERDICT L1-P3-S12 AOTriton wiring round 2 - see head + include-site + target_gpus lines above. No compile started, no GPU test run.", flush=True)
print("PROGRESS label=done done=6 total=6 value=l1p3s12-complete", flush=True)
