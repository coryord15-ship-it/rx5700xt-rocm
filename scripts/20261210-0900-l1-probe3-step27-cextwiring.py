#!/usr/bin/env python3
"""L1 probe 3 step27: why no torch._C - BUILD_PYTHON cache + setup.py build_ext wiring.
Step26 (test 203): cmake_install.cmake:79 is a hardcoded absolute
pybind11 include install to /usr/local (ignores --prefix), and the
cmake install scripts contain NO python package / _C references at
all - a sudo cmake install would still not yield an importable
torch. The setup.py survey was inconclusive (grep head cut).
This job (NO compile, NO import): (1) CMakeCache survey:
BUILD_PYTHON / BUILD_PYTHON_MODULE / PYTHON_* / CMAKE_BUILD_TYPE;
(2) build.ninja grep for '_C.cpython' / 'torch/_C' targets;
(3) setup.py deep survey: class definitions for build_ext/develop,
Extension( occurrences, how torch._C is declared (grep -n
'torch._C' and 'Extension' in setup.py + tools/setup_helpers/
extension.py if present); (4) caffe2/CMakeLists.txt torch_python
target type (add_library vs pybind module); (5) disk + dmesg.
Summary last. That decides step28: reconfigure BUILD_PYTHON=ON
vs setup.py build_ext/develop reusing build-probe.
"""
import json, os, subprocess

HOME = os.path.expanduser("~")
R = {}

def run(cmd, timeout=300, cap=1800):
    print("$ " + cmd[:220], flush=True)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        out = (r.stdout + r.stderr).strip()
        print(out[-cap:] if out else "(no output)", flush=True)
        print("rc=%d" % r.returncode, flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print("TIMEOUT after %ds" % timeout, flush=True)
        return -999, ""

print("PROGRESS label=queue done=0 total=7 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 09:00 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step26: install-failure + setup.py route diagnosis", "status": "done", "note": "test 203: /usr/local = hardcoded pybind11 absolute install; cmake install tree has NO python package/_C at all"},
  {"name": "L1 probe 3 step27: _C wiring diagnosis (BUILD_PYTHON cache + setup.py build_ext)", "status": "running", "note": "cache + ninja + setup.py/caffe2 wiring survey; NO compile"},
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

print("PROGRESS label=l1p3s27 done=1 total=7 value=cmake-cache-python", flush=True)
rc, out = run("grep -E '^(BUILD_PYTHON|BUILD_PYTHON_MODULE|PYTHON_|USE_PYTHON|CMAKE_BUILD_TYPE)' %s/CMakeCache.txt | head -20; echo ---COUNT; grep -ciE 'python' %s/CMakeCache.txt" % (BP, BP), cap=1400)
R["cache_rc"] = rc

print("PROGRESS label=l1p3s27 done=2 total=7 value=ninja-cext-targets", flush=True)
rc, out = run("grep -c '_C.cpython' %s/build.ninja; grep -m3 -n '_C.cpython\\|torch/_C' %s/build.ninja; echo ---TORCHPYTHON; grep -m3 -n 'libtorch_python' %s/build.ninja" % (BP, BP, BP), cap=1400)
R["ninja_rc"] = rc

print("PROGRESS label=l1p3s27 done=3 total=7 value=setuppy-deep-survey", flush=True)
rc, out = run("grep -nE 'class .*\\(|Extension\\(' %s/setup.py | head -30; echo ---TORCH_C_REFS; grep -n 'torch._C\\|\"_C\"\\|name=.torch\\._C' %s/setup.py | head -10; echo ---EXTPY; ls %s/tools/setup_helpers/; grep -nE '_C|Extension' %s/tools/setup_helpers/extension.py 2>/dev/null | head -15" % (SRC, SRC, SRC, SRC), cap=2000)
R["setuppy_rc"] = rc

print("PROGRESS label=l1p3s27 done=4 total=7 value=caffe2-torchpython-target", flush=True)
rc, out = run("grep -nE 'add_library\\(torch_python|pybind11_add_module|torch_python' %s/caffe2/CMakeLists.txt | head -12; echo ---SRCFILES; grep -rn 'BUILD_PYTHON' %s/cmake/*.cmake %s/CMakeLists.txt 2>/dev/null | head -12" % (SRC, SRC), cap=1800)
R["caffe2_rc"] = rc

print("PROGRESS label=l1p3s27 done=5 total=7 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ciE 'general protection'; true", cap=400)

print("PROGRESS label=l1p3s27 done=6 total=7 value=results", flush=True)
print("L1P3S27 RESULTS " + json.dumps(R), flush=True)
print("VERDICT L1-P3-S27 _C wiring diagnosis - see BUILD_PYTHON cache + setup.py build_ext lines above. No compile, no kernel launch.", flush=True)
print("PROGRESS label=done done=7 total=7 value=l1p3s27-complete", flush=True)
