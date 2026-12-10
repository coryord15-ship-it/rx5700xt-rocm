#!/usr/bin/env python3
"""L1 probe 3 step32: hand-rolled torch._C extension compile trial.
Step31 (test 208) found main_sources = ["torch/csrc/stub.c"] at
setup.py:1466 (reset to [] at :1470 under some condition), no
build_cmake call sites in setup.py, cmake.py CMake(build_dir=BUILD_DIR).
So torch._C may be a single stub.c TU. This job: read stub.c + the
:1460-1475 condition + build_extensions block (small sections), then
TRY compiling stub.c into a test-dir _C.cpython-312 .so linking the
build-probe libs, and check for PyInit__C with nm -D. Trial output
goes to ~/torch-cext-test/ ONLY - nothing into the source package,
no import, no kernel launch. Timed compile (600 s cap).
NOTE: no %-formatting anywhere."""
import json, os, subprocess

HOME = os.path.expanduser("~")
R = {}

def run(cmd, timeout=300, cap=1400):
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
q = {"updated": "2026-12-10 09:18 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step31: setup.py build wiring round 4", "status": "done", "note": "test 208: main_sources=[stub.c] at :1466; no build_cmake in setup.py; cmake.py build_dir=BUILD_DIR"},
  {"name": "L1 probe 3 step32: hand-rolled _C compile trial", "status": "running", "note": "read stub.c + :1460-1475, compile stub.c to test-dir .so, nm PyInit__C check; NO import"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": "reshapes on L1 outcome"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; ~/venv-torch-build/bin/python --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:' | head -6", cap=800)

SRC = os.path.join(HOME, "src/pytorch")
PY = os.path.join(HOME, "venv-torch-build/bin/python")

print("PROGRESS label=l1p3s32 done=1 total=8 value=stub-head", flush=True)
rc, out = run("wc -c " + SRC + "/torch/csrc/stub.c; head -40 " + SRC + "/torch/csrc/stub.c | cut -c1-150", cap=1400)
R["stub_rc"] = rc

print("PROGRESS label=l1p3s32 done=2 total=8 value=mainsources-condition", flush=True)
rc, out = run("sed -n '1460,1478p' " + SRC + "/setup.py | cut -c1-150", cap=1200)
R["cond_rc"] = rc

print("PROGRESS label=l1p3s32 done=3 total=8 value=buildextensions-block", flush=True)
rc, out = run("awk 'NR>=1254 && NR<=1290' " + SRC + "/setup.py | grep -n 'cmake\\|build\\|copy\\|def ' | head -25 | cut -c1-150", cap=1200)
R["bext_rc"] = rc

print("PROGRESS label=l1p3s32 done=4 total=8 value=compile-trial", flush=True)
TESTDIR = os.path.join(HOME, "torch-cext-test")
run("mkdir -p " + TESTDIR, cap=200)
rc1, pyinc = run(PY + " -c \"import sysconfig; print(sysconfig.get_path('include'))\"", cap=300)
rc2, extsuf = run(PY + " -c \"import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))\"", cap=300)
pyinc = pyinc.strip().splitlines()[-1] if pyinc.strip() else ""
extsuf = extsuf.strip().splitlines()[-1] if extsuf.strip() else ".so"
outso = os.path.join(TESTDIR, "_C" + extsuf)
compile_cmd = (
    "timeout 600 g++ -O2 -shared -fPIC -std=c++17 "
    "-I" + pyinc + " "
    "-I" + SRC + " -I" + SRC + "/torch/csrc -I" + SRC + "/build-probe "
    "-I/opt/rocm/include "
    + SRC + "/torch/csrc/stub.c "
    "-o " + outso + " "
    "-L" + SRC + "/torch/lib -L" + SRC + "/build-probe/lib "
    "-ltorch_python -ltorch -ltorch_cpu -lc10 "
    "-Wl,-rpath," + SRC + "/torch/lib > " + TESTDIR + "/compile.log 2>&1; echo COMPILE_RC=$?; tail -25 " + TESTDIR + "/compile.log"
)
rc, out = run(compile_cmd, timeout=660, cap=1400)
R["compile_rc"] = rc
R["pyinit"] = -1

print("PROGRESS label=l1p3s32 done=5 total=8 value=pyinit-check", flush=True)
rc, out = run("ls -la " + TESTDIR + "/; nm -D " + outso + " 2>/dev/null | grep -i PyInit; echo PYINIT_GREP_RC=$?", cap=900)
R["nm_rc"] = rc
if "PyInit__C" in out:
    R["pyinit"] = 1
else:
    R["pyinit"] = 0

print("PROGRESS label=l1p3s32 done=6 total=8 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ciE 'general protection'; true", cap=300)

print("PROGRESS label=l1p3s32 done=7 total=8 value=wrap-up", flush=True)
print("L1P3S32 RESULTS " + json.dumps(R), flush=True)
print("VERDICT L1-P3-S32 hand-rolled _C trial - stub.c contents, the main_sources condition, and the compile/PyInit outcome are in the sections above. Trial .so is in ~/torch-cext-test only; no import, no kernel launch.", flush=True)
print("PROGRESS label=done done=8 total=8 value=l1p3s32-complete", flush=True)
