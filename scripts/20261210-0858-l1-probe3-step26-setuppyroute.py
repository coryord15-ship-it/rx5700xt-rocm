#!/usr/bin/env python3
"""L1 probe 3 step26: install-failure + setup.py route diagnosis.
Step25 (test 202): cmake --install --prefix ~/torch-install-probe
INSTALL_RC=1 - cmake_install.cmake:79 'file INSTALL cannot set
permissions on /usr/local/include: Operation not permitted';
staging got bin/include/lib/share dirs but 0 .so and no torch
package, import probe skipped. This job (NO compile, NO import):
(1) full install-log error census + cmake_install.cmake lines
60-95 (why /usr/local appears despite --prefix);
(2) whether the cmake install tree EVER installs a python
torch package / _C (grep cmake_install.cmake + subdir scripts
for 'torch/__init__' / '_C');
(3) setup.py route survey: grep setup.py + tools/setup_helpers
for _C / build_ext / libtorch_python copying, and
`setup.py --help-commands` head (timed, no build);
(4) disk + dmesg. Summary last.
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

print("PROGRESS label=queue done=0 total=6 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 08:58 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step25: cmake --install staging", "status": "done", "note": "test 202: INSTALL_RC=1 at cmake_install.cmake:79 (/usr/local/include perms); staging 0 .so, no torch package"},
  {"name": "L1 probe 3 step26: install-failure + setup.py route diagnosis", "status": "running", "note": "install log + cmake_install grep, setup.py _C/build_ext survey; NO compile"},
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

print("PROGRESS label=l1p3s26 done=1 total=6 value=install-log-census", flush=True)
rc, out = run("grep -nE 'Error|error' ~/torch-install.log | head -10; echo ---CMAKEINSTALL-60-95; sed -n '60,95p' %s/cmake_install.cmake" % BP, cap=2000)
R["log_rc"] = rc

print("PROGRESS label=l1p3s26 done=2 total=6 value=cmake-install-python-grep", flush=True)
rc, out = run("grep -rn 'torch/__init__\\|_C\\.cpython\\|site-packages' %s/cmake_install.cmake %s/torch/cmake_install.cmake %s/caffe2/cmake_install.cmake 2>/dev/null | head -15; echo ---SUBDIRS; grep -c 'cmake_install.cmake' %s/cmake_install.cmake" % (BP, BP, BP, BP), cap=1400)
R["grep_rc"] = rc

print("PROGRESS label=l1p3s26 done=3 total=6 value=setuppy-survey", flush=True)
rc, out = run("grep -nE '_C|build_ext|libtorch_python' %s/setup.py | head -25; echo ---HELPERS; grep -rnE 'torch_python|_C' %s/tools/setup_helpers/*.py 2>/dev/null | grep -iE 'copy|rename|_C' | head -15" % (SRC, SRC), cap=2000)
R["setuppy_rc"] = rc

print("PROGRESS label=l1p3s26 done=4 total=6 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ciE 'general protection'; true", cap=400)

print("PROGRESS label=l1p3s26 done=5 total=6 value=results", flush=True)
print("L1P3S26 RESULTS " + json.dumps(R), flush=True)
print("VERDICT L1-P3-S26 install/setup.py diagnosis - see /usr/local cause + setup.py _C lines above. No compile, no kernel launch.", flush=True)
print("PROGRESS label=done done=6 total=6 value=l1p3s26-complete", flush=True)
