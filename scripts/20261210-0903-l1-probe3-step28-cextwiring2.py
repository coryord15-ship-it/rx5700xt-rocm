#!/usr/bin/env python3
"""L1 probe 3 step28: finish step27's _C wiring survey (step27 job FAILED
on a feeder script defect: a %-format argument miscount in its step-4
command string crashed the job at PROGRESS done=4 - steps 1-3 completed).
Step27 partial results (test 204): CMakeCache BUILD_PYTHON:BOOL=ON;
setup.py declares C = Extension("torch._C", ...) at line 1540-1541 and a
custom build_ext class at line 1066, with get_ext_filename("_C") at 1242.
This job (NO compile, NO import): (1) clean ninja _C-target counts;
(2) caffe2/CMakeLists.txt torch_python target type (the crashed step);
(3) BUILD_PYTHON references in cmake; (4) setup.py Extension block
(lines 1535-1575); (5) setup.py build_ext blocks (1066-1090, 1235-1280);
(6) disk + dmesg. Summary last. That decides step29: setup.py build_ext
reusing build-probe vs another route. NOTE: no %-formatting anywhere in
this script - string concatenation only (step27's defect class)."""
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
q = {"updated": "2026-12-10 09:03 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step27: _C wiring diagnosis", "status": "failed", "note": "test 204: job FAILED on feeder script defect (%-format miscount at step 4); partial: BUILD_PYTHON=ON, setup.py declares torch._C Extension at :1540"},
  {"name": "L1 probe 3 step28: _C wiring round 2 (finish step27 survey)", "status": "running", "note": "ninja counts + caffe2 target + setup.py Extension/build_ext blocks; NO compile"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": "reshapes on L1 outcome"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; ~/venv-torch-build/bin/python --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:' | head -6", cap=900)

SRC = os.path.join(HOME, "src/pytorch")
BP = os.path.join(SRC, "build-probe")

print("PROGRESS label=l1p3s28 done=1 total=8 value=ninja-cext-counts", flush=True)
rc, out = run("echo CPYTHON_COUNT; grep -c '_C.cpython' " + BP + "/build.ninja; echo TORCH_C_COUNT; grep -c 'torch/_C' " + BP + "/build.ninja; echo TORCH_C_LINES; grep -m2 -n 'torch/_C' " + BP + "/build.ninja | cut -c1-160", cap=1000)
R["ninja_rc"] = rc

print("PROGRESS label=l1p3s28 done=2 total=8 value=caffe2-torchpython-target", flush=True)
rc, out = run("grep -nE 'add_library..torch_python|pybind11_add_module|add_library..torch_python' " + SRC + "/caffe2/CMakeLists.txt | head -8; echo ---ALLTP; grep -n 'torch_python' " + SRC + "/caffe2/CMakeLists.txt | head -10 | cut -c1-160", cap=1400)
R["caffe2_rc"] = rc

print("PROGRESS label=l1p3s28 done=3 total=8 value=build-python-refs", flush=True)
rc, out = run("grep -rn 'BUILD_PYTHON' " + SRC + "/cmake/ " + SRC + "/CMakeLists.txt 2>/dev/null | head -10 | cut -c1-180", cap=1400)
R["buildpy_rc"] = rc

print("PROGRESS label=l1p3s28 done=4 total=8 value=setuppy-extension-block", flush=True)
rc, out = run("sed -n '1535,1575p' " + SRC + "/setup.py", cap=1800)
R["extblock_rc"] = rc

print("PROGRESS label=l1p3s28 done=5 total=8 value=setuppy-buildext-blocks", flush=True)
rc, out = run("sed -n '1066,1092p' " + SRC + "/setup.py; echo ---1240; sed -n '1238,1272p' " + SRC + "/setup.py", cap=2000)
R["buildext_rc"] = rc

print("PROGRESS label=l1p3s28 done=6 total=8 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ciE 'general protection'; true", cap=400)

print("PROGRESS label=l1p3s28 done=7 total=8 value=results", flush=True)
print("L1P3S28 RESULTS " + json.dumps(R), flush=True)
print("VERDICT L1-P3-S28 _C wiring round 2 - see ninja counts, caffe2 target type and setup.py Extension/build_ext blocks above. No compile, no kernel launch.", flush=True)
print("PROGRESS label=done done=8 total=8 value=l1p3s28-complete", flush=True)
