#!/usr/bin/env python3
"""L1 probe 3 step31: setup.py build wiring round 4 (NO compile, NO import).
Step30 (test 207) again lost its first two sections to the 8000-char
output tail. This job keeps EVERY section under ~1500 chars so the
whole output fits the tail: grep line-indexes first, then tiny seds.
Targets: (1) setup.py build_ext cmake invocation (def build_cmake /
cmake.generate / cmake.build call sites, line numbers + the def block);
(2) every main_sources hit in setup.py (line numbers) + the first
append block; (3) cmake.py build_dir selection (grep indexes + the
CMake.__init__ block); (4) CMakeLists.txt :720-735 (close the :728
enclosing condition). Summary last. Decides step32: timed setup.py
build_ext trial vs hand-rolled extension compile.
NOTE: no %-formatting anywhere."""
import json, os, subprocess

HOME = os.path.expanduser("~")
R = {}

def run(cmd, timeout=300, cap=1500):
    print("$ " + cmd[:200], flush=True)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        out = (r.stdout + r.stderr).strip()
        print(out[-cap:] if out else "(no output)", flush=True)
        print("rc=" + str(r.returncode), flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print("TIMEOUT after " + str(timeout) + "s", flush=True)
        return -999, ""

print("PROGRESS label=queue done=0 total=7 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 09:15 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step30: setup.py build wiring round 3", "status": "done", "note": "test 207 PARTIAL: cmake.py generate/build mechanics captured; setup.py cmake-call + main_sources sections lost to tail again"},
  {"name": "L1 probe 3 step31: setup.py build wiring round 4", "status": "running", "note": "tail-safe small sections: build_cmake call sites, main_sources index, cmake.py build_dir, CMakeLists :720-735; NO compile"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": "reshapes on L1 outcome"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; ~/venv-torch-build/bin/python --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:' | head -6", cap=800)

SRC = os.path.join(HOME, "src/pytorch")

print("PROGRESS label=l1p3s31 done=1 total=7 value=buildcmake-index", flush=True)
rc, out = run("grep -n 'build_cmake\\|cmake\\.generate\\|cmake\\.build\\|def build_ext\\|class.*build_ext' " + SRC + "/setup.py | head -25 | cut -c1-150", cap=1400)
R["idx_rc"] = rc

print("PROGRESS label=l1p3s31 done=2 total=7 value=buildcmake-def-block", flush=True)
rc, out = run("awk 'NR>=960 && NR<=1030' " + SRC + "/setup.py | grep -n 'cmake\\|build_temp\\|def ' | head -30 | cut -c1-150", cap=1400)
R["defblock_rc"] = rc

print("PROGRESS label=l1p3s31 done=3 total=7 value=main-sources-index", flush=True)
rc, out = run("grep -n 'main_sources' " + SRC + "/setup.py | head -25 | cut -c1-150", cap=1400)
R["msidx_rc"] = rc

print("PROGRESS label=l1p3s31 done=4 total=7 value=cmake-builddir-index", flush=True)
rc, out = run("grep -n 'build_dir\\|CMAKE_BUILD_DIR\\|build_temp' " + SRC + "/tools/setup_helpers/cmake.py | head -20 | cut -c1-150", cap=1400)
R["bdir_rc"] = rc

print("PROGRESS label=l1p3s31 done=5 total=7 value=cmakelists-720-735", flush=True)
rc, out = run("sed -n '720,735p' " + SRC + "/CMakeLists.txt", cap=900)
R["ctx720_rc"] = rc

print("PROGRESS label=l1p3s31 done=6 total=7 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ciE 'general protection'; true", cap=300)

print("L1P3S31 RESULTS " + json.dumps(R), flush=True)
print("VERDICT L1-P3-S31 wiring round 4 - build_cmake call sites, main_sources index, cmake.py build_dir selection and the :728 enclosing condition are in the sections above. No compile, no kernel launch.", flush=True)
print("PROGRESS label=done done=7 total=7 value=l1p3s31-complete", flush=True)
