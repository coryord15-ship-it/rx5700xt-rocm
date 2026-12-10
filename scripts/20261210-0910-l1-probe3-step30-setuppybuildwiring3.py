#!/usr/bin/env python3
"""L1 probe 3 step30: setup.py build wiring round 3 (NO compile, NO import).
Step29 (test 206) missed the deciding ranges. This job reads exactly:
(1) setup.py :960-1092 (build_ext build_cmake / run block - the cmake call);
(2) setup.py :1460-1565 (main_sources appends + the torch._C Extension block);
(3) tools/setup_helpers/cmake.py in chunks (build dir selection: build_temp,
    CMAKE_BUILD_DIR, env vars, whether an existing build dir is reused);
(4) CMakeLists.txt :690-722 (the enclosing condition above the :728 block).
Summary last. That decides step31: timed setup.py build_ext trial vs
hand-rolled extension compile. NOTE: no %-formatting anywhere."""
import json, os, subprocess

HOME = os.path.expanduser("~")
R = {}

def run(cmd, timeout=300, cap=1600):
    print("$ " + cmd[:220], flush=True)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        out = (r.stdout + r.stderr).strip()
        print(out[-cap:] if out else "(no output)", flush=True)
        print("rc=" + str(r.returncode), flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print("TIMEOUT after " + str(timeout) + "s", flush=True)
        return -999, ""

print("PROGRESS label=queue done=0 total=8 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 09:10 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step29: setup.py build wiring survey", "status": "done", "note": "test 206 PARTIAL: :728 is a static/mobile block; cmake-call + main_sources appends missed"},
  {"name": "L1 probe 3 step30: setup.py build wiring round 3", "status": "running", "note": "setup.py :960-1092 + :1460-1565, cmake.py build-dir chunks; NO compile"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": "reshapes on L1 outcome"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; ~/venv-torch-build/bin/python --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:' | head -6", cap=900)

SRC = os.path.join(HOME, "src/pytorch")

print("PROGRESS label=l1p3s30 done=1 total=8 value=setuppy-cmake-call-block", flush=True)
rc, out = run("sed -n '960,1092p' " + SRC + "/setup.py", cap=3800)
R["cmakecall_rc"] = rc

print("PROGRESS label=l1p3s30 done=2 total=8 value=main-sources-appends", flush=True)
rc, out = run("sed -n '1460,1565p' " + SRC + "/setup.py", cap=3800)
R["mainsrc_rc"] = rc

print("PROGRESS label=l1p3s30 done=3 total=8 value=cmake-helper-head", flush=True)
rc, out = run("sed -n '1,180p' " + SRC + "/tools/setup_helpers/cmake.py", cap=3800)
R["helper1_rc"] = rc

print("PROGRESS label=l1p3s30 done=4 total=8 value=cmake-helper-builddir", flush=True)
rc, out = run("grep -n 'build_temp\\|CMAKE_BUILD_DIR\\|build_dir\\|os.environ' " + SRC + "/tools/setup_helpers/cmake.py | head -20 | cut -c1-170; sed -n '400,470p' " + SRC + "/tools/setup_helpers/cmake.py", cap=3000)
R["helper2_rc"] = rc

print("PROGRESS label=l1p3s30 done=5 total=8 value=cmakelists-enclosing-if", flush=True)
rc, out = run("sed -n '690,722p' " + SRC + "/CMakeLists.txt", cap=1400)
R["ctx690_rc"] = rc

print("PROGRESS label=l1p3s30 done=6 total=8 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ciE 'general protection'; true", cap=400)

print("PROGRESS label=l1p3s30 done=7 total=8 value=results", flush=True)
print("L1P3S30 RESULTS " + json.dumps(R), flush=True)
print("VERDICT L1-P3-S30 setup.py build wiring round 3 - see the cmake-call block, main_sources appends, cmake.py build-dir handling and the :728 enclosing condition above. No compile, no kernel launch.", flush=True)
print("PROGRESS label=done done=8 total=8 value=l1p3s30-complete", flush=True)
