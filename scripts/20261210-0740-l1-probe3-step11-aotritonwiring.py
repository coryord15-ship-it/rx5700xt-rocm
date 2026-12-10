#!/usr/bin/env python3
"""L1 probe 3 step11: AOTriton REAL wiring diagnosis.
Step10 (test 187) passed -DUSE_AOTRITON=OFF but pytorch listed it as an
UNUSED cmake variable - configure still said 'Build runtime from source'
and the object build failed AGAIN at aotriton_runtime-configure. This
job names the real switch: (1) read cmake/External/aotriton.cmake in
full; (2) grep the whole cmake tree + caffe2/CMakeLists for every
AOTRITON option/condition; (3) extract the actual aotriton configure
error from ~/torch-hipobj2.log (still empty --target_gpus?); (4) check
where generate.py gets target_gpus. NO compile, NO GPU test.
"""
import json, os, subprocess

HOME = os.path.expanduser("~")
RESULTS = {}

def run(cmd, timeout=300, cap=2600):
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
q = {"updated": "2026-12-10 07:40 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step10: AOTriton fix attempt", "status": "done", "note": "test 187: -DUSE_AOTRITON=OFF was an UNUSED variable; build failed again at aotriton_runtime-configure; HIP object never built"},
  {"name": "L1 probe 3 step11: AOTriton real wiring diagnosis", "status": "running", "note": "read cmake/External/aotriton.cmake, find the real enable switch, extract step10 aotriton error; NO compile, NO GPU test"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": "reshapes on L1 outcome"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; ~/venv-torch-build/bin/python --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:' | head -6", cap=900)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -10", cap=500)

print("PROGRESS label=l1p3s11 done=1 total=6 value=read-external-aotriton-cmake", flush=True)
rc, out = run("cd ~/src/pytorch && wc -l cmake/External/aotriton.cmake; cat cmake/External/aotriton.cmake", cap=3400)
RESULTS["external_rc"] = rc

print("PROGRESS label=l1p3s11 done=2 total=6 value=grep-aotriton-options", flush=True)
rc, out = run("cd ~/src/pytorch && grep -rn 'AOTRITON' --include='*.cmake' --include='CMakeLists.txt' cmake/ caffe2/ aten/ CMakeLists.txt 2>/dev/null | head -40", cap=3000)
RESULTS["grep_rc"] = rc

print("PROGRESS label=l1p3s11 done=3 total=6 value=step10-aotriton-error", flush=True)
rc, out = run("grep -n -B2 -A8 'aotriton' ~/torch-hipobj2.log 2>/dev/null | head -50; echo ---GEN---; find ~/src/pytorch/build-probe/aotriton -name '*.log' 2>/dev/null | head -5", cap=3000)
RESULTS["errlog_rc"] = rc

print("PROGRESS label=l1p3s11 done=4 total=6 value=target-gpus-source", flush=True)
rc, out = run("cd ~/src/pytorch && grep -rn 'target_gpus' --include='*.cmake' --include='CMakeLists.txt' --include='*.py' cmake/ third_party/ 2>/dev/null | grep -v build-probe | head -15; echo ---V3SRC---; find . -path ./build-probe -prune -o -name 'CMakeLists.txt' -path '*aotriton*' -print 2>/dev/null | head -5", cap=2600)
RESULTS["tg_rc"] = rc

print("PROGRESS label=l1p3s11 done=5 total=6 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -iE 'general protection' | tail -2; true", cap=500)

print("L1P3S11 RESULTS " + json.dumps(RESULTS), flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -10", cap=500)
print("VERDICT L1-P3-S11 AOTriton real wiring - see External cmake + grep + error lines above. No compile started, no GPU test run.", flush=True)
print("PROGRESS label=done done=6 total=6 value=l1p3s11-complete", flush=True)
