#!/usr/bin/env python3
"""L1 probe 3 step36: recompile stub.c as C (not C++) + place + import probe.
Step35 (test 212) root cause: step32 used g++ -std=c++17 on stub.c, so its
extern initModule() declaration mangled to _Z10initModulev (undefined in _C),
while libtorch_python.so exports PLAIN initModule (T, unmangled; Module.cpp
:1971 extern "C" TORCH_PYTHON_API). The mangled reference also left _C with
NO DT_NEEDED entries. Fix: gcc (C mode) -shared -fPIC stub.c, link
-ltorch_python -ltorch -ltorch_cpu -lc10, verify nm -D -u shows plain
U initModule and readelf shows NEEDED libtorch_python.so, copy into
~/src/pytorch/torch/, then ONE timed (180 s) import probe under
HIP_VISIBLE_DEVICES=1 with PYTHONPATH=~/src/pytorch (version / HIP /
is_available / device name; NO kernel launch).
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
q = {"updated": "2026-12-10 09:38 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step35: initModule diagnosis", "status": "done", "note": "test 212: libtorch_python exports PLAIN initModule; step32 g++ mangled it to _Z10initModulev in _C"},
  {"name": "L1 probe 3 step36: C-mode stub recompile + import probe", "status": "running", "note": "gcc stub.c, verify plain U initModule + NEEDED, place _C, timed import probe HVD=1, NO kernel launch"},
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
TESTDIR = os.path.join(HOME, "torch-cext-test")

print("PROGRESS label=l1p3s36 done=1 total=8 value=libtorch-python-plain-symbol", flush=True)
rc, out = run("nm " + SRC + "/build-probe/lib/libtorch_python.so 2>/dev/null | grep -E ' T initModule$'; nm -D " + SRC + "/build-probe/lib/libtorch_python.so 2>/dev/null | grep -c initModule; true", cap=600)
R["libsym_rc"] = rc

print("PROGRESS label=l1p3s36 done=2 total=8 value=c-compile-trial", flush=True)
rc1, pyinc = run(PY + " -c \"import sysconfig; print(sysconfig.get_path('include'))\"", cap=300)
rc2, extsuf = run(PY + " -c \"import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))\"", cap=300)
pyinc = pyinc.strip().splitlines()[-1] if pyinc.strip() else ""
extsuf = extsuf.strip().splitlines()[-1] if extsuf.strip() else ".so"
outso = os.path.join(TESTDIR, "_C-c" + extsuf)
compile_cmd = (
    "timeout 600 gcc -O2 -shared -fPIC "
    "-I" + pyinc + " "
    + SRC + "/torch/csrc/stub.c "
    "-o " + outso + " "
    "-L" + SRC + "/torch/lib -L" + SRC + "/build-probe/lib "
    "-ltorch_python -ltorch -ltorch_cpu -lc10 "
    "-Wl,-rpath," + SRC + "/torch/lib > " + TESTDIR + "/compile-c.log 2>&1; echo COMPILE_RC=$?; tail -25 " + TESTDIR + "/compile-c.log"
)
rc, out = run(compile_cmd, timeout=660, cap=1200)
R["compile_rc"] = rc
R["compile_ok"] = 1 if "COMPILE_RC=0" in out else 0

print("PROGRESS label=l1p3s36 done=3 total=8 value=symbol-and-needed-check", flush=True)
rc, out = run("ls -la " + outso + "; echo ---UNDEF---; nm -D -u " + outso + " | grep -i initmodule; echo ---PYINIT---; nm -D " + outso + " | grep PyInit; echo ---NEEDED---; readelf -d " + outso + " | grep -E 'NEEDED|RUNPATH'", cap=1200)
R["check_rc"] = rc
R["plain_undef"] = 1 if (" U initModule" in out) else 0
R["mangled_undef"] = 1 if ("_Z10initModulev" in out) else 0
R["needed_torch_python"] = 1 if ("libtorch_python" in out) else 0

print("PROGRESS label=l1p3s36 done=4 total=8 value=place-cext", flush=True)
if R["compile_ok"] and R["plain_undef"] and not R["mangled_undef"]:
    rc, out = run("cp -v " + outso + " " + SRC + "/torch/_C" + extsuf + "; ls -la " + SRC + "/torch/_C" + extsuf, cap=600)
    R["place_rc"] = rc
    R["placed"] = 1
else:
    print("NOT PLACED: compile/symbol gate failed - see checks above", flush=True)
    R["place_rc"] = -1
    R["placed"] = 0

print("PROGRESS label=l1p3s36 done=5 total=8 value=import-probe", flush=True)
R["import_ok"] = 0
if R["placed"]:
    probe = os.path.join(HOME, "torch_import_probe.py")
    with open(probe, "w") as f:
        f.write("import sys\nprint('SYS_PATH_0_3', sys.path[:3])\nimport torch\nprint('TORCH_VERSION', torch.__version__)\nprint('HIP_VERSION', torch.version.hip)\nprint('CUDA_AVAILABLE', torch.cuda.is_available())\nprint('DEVICE_COUNT', torch.cuda.device_count())\nprint('DEVICE_NAME_0', torch.cuda.get_device_name(0))\nprint('IMPORT_PROBE_OK')\n")
    rc, out = run("cd " + SRC + " && HIP_VISIBLE_DEVICES=1 PYTHONPATH=" + SRC + " timeout 180 " + PY + " " + probe + " 2>&1 | tail -30; echo IMPORT_PIPE_DONE", timeout=240, cap=1600)
    R["import_rc"] = rc
    R["import_ok"] = 1 if "IMPORT_PROBE_OK" in out else 0
else:
    print("IMPORT PROBE SKIPPED: _C not placed", flush=True)
    R["import_rc"] = -1

print("PROGRESS label=l1p3s36 done=6 total=8 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ciE 'general protection'; true", cap=300)

print("PROGRESS label=l1p3s36 done=7 total=8 value=wrap-up", flush=True)
print("L1P3S36 RESULTS " + json.dumps(R), flush=True)
print("VERDICT L1-P3-S36 C-mode stub recompile - plain vs mangled undefined, NEEDED entries, place outcome and the import probe result are in the sections above. No kernel launch this job.", flush=True)
print("PROGRESS label=done done=8 total=8 value=l1p3s36-complete", flush=True)
