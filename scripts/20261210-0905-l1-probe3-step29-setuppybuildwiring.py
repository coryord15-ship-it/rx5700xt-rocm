#!/usr/bin/env python3
"""L1 probe 3 step29: setup.py build wiring survey (NO compile, NO import).
Step28 (test 205) closed the _C question: ninja has NO _C extension target;
torch._C is a setuptools Extension in setup.py built from main_sources.
This job answers what a setup.py build would actually do:
(1) CMakeLists.txt:720-735 context (the BUILD_PYTHON OFF at :728);
(2) setup.py build_ext middle block :1092-1240 (run_cmake / build logic);
(3) tools/setup_helpers/cmake.py: how cmake is invoked, its build dir,
    and whether an existing cmake build dir can be reused (env/args);
(4) main_sources / main_libraries origin in setup.py;
(5) setup.py --help / env flags for skipping cmake (grep REL_WITH_DEB,
    USE_SYSTEM, CMAKE_ in setup.py head). Summary last. That decides
step30: timed setup.py build_ext trial vs hand-rolled extension compile.
NOTE: no %-formatting anywhere - concatenation only (step27 defect class)."""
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
q = {"updated": "2026-12-10 09:05 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step28: _C wiring round 2", "status": "done", "note": "test 205: ninja has NO _C target (only .pyi stubs); setup.py Extension(torch._C) is the only route"},
  {"name": "L1 probe 3 step29: setup.py build wiring survey", "status": "running", "note": "cmake invocation + build dir reuse + main_sources origin; NO compile"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": "reshapes on L1 outcome"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; ~/venv-torch-build/bin/python --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:' | head -6", cap=900)

SRC = os.path.join(HOME, "src/pytorch")

print("PROGRESS label=l1p3s29 done=1 total=8 value=cmakelists-728-context", flush=True)
rc, out = run("sed -n '720,735p' " + SRC + "/CMakeLists.txt", cap=900)
R["ctx728_rc"] = rc

print("PROGRESS label=l1p3s29 done=2 total=8 value=setuppy-buildext-middle", flush=True)
rc, out = run("sed -n '1092,1180p' " + SRC + "/setup.py", cap=2600)
R["buildext_mid_rc"] = rc

print("PROGRESS label=l1p3s29 done=3 total=8 value=setuppy-buildext-cmake-call", flush=True)
rc, out = run("grep -n 'cmake' " + SRC + "/setup.py | head -20 | cut -c1-160", cap=1400)
R["cmake_grep_rc"] = rc

print("PROGRESS label=l1p3s29 done=4 total=8 value=cmake-helper-survey", flush=True)
rc, out = run("ls " + SRC + "/tools/setup_helpers/; grep -n 'build_temp\\|CMAKE_BUILD_DIR\\|def run\\|build_type' " + SRC + "/tools/setup_helpers/cmake.py 2>/dev/null | head -14 | cut -c1-160", cap=1400)
R["helper_rc"] = rc

print("PROGRESS label=l1p3s29 done=5 total=8 value=main-sources-origin", flush=True)
rc, out = run("grep -n 'main_sources\\s*=\\|main_libraries\\s*=\\|main_sources =\\|get_main_sources' " + SRC + "/setup.py | head -8 | cut -c1-160; grep -rn 'def get_main_sources' " + SRC + "/tools/setup_helpers/*.py 2>/dev/null | head -3", cap=1000)
R["mainsrc_rc"] = rc

print("PROGRESS label=l1p3s29 done=6 total=8 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ciE 'general protection'; true", cap=400)

print("PROGRESS label=l1p3s29 done=7 total=8 value=results", flush=True)
print("L1P3S29 RESULTS " + json.dumps(R), flush=True)
print("VERDICT L1-P3-S29 setup.py build wiring - see CMakeLists:728 context, build_ext middle block, cmake helper build-dir handling and main_sources origin above. No compile, no kernel launch.", flush=True)
print("PROGRESS label=done done=8 total=8 value=l1p3s29-complete", flush=True)
