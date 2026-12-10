#!/usr/bin/env python3
"""L1 probe 3 step34: corrected import probe.
Step33 (test 210) placed the hand-rolled _C .so correctly (PyInit__C
present) but its import probe failed with ModuleNotFoundError: No
module named 'torch' - an invocation defect: the probe script lives
in ~/, so Python put ~/ (the script dir), not ~/src/pytorch, on
sys.path, and the cd to the source tree did not help. This job
re-runs the SAME probe with PYTHONPATH=/home/cory/src/pytorch set
explicitly, prints sys.path[0:3] for the record, and checks the _C
.so is still in place first. ONE timed (180 s) import probe under
HIP_VISIBLE_DEVICES=1: version / HIP / is_available / device
count+name. NO kernel launch.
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

print("PROGRESS label=queue done=0 total=6 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 09:26 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step33: place _C .so + import probe", "status": "done", "note": "test 210: .so placed OK; import probe failed ModuleNotFoundError = sys.path invocation defect, torch never loaded"},
  {"name": "L1 probe 3 step34: corrected import probe (PYTHONPATH)", "status": "running", "note": "same probe with PYTHONPATH=~/src/pytorch; timed HVD=1; NO kernel launch"},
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
DEST = os.path.join(SRC, "torch/_C.cpython-312-x86_64-linux-gnu.so")

print("PROGRESS label=l1p3s34 done=1 total=6 value=verify-cext-in-place", flush=True)
rc, out = run("ls -la " + DEST + "; nm -D " + DEST + " | grep -i PyInit; ls " + SRC + "/torch/lib/*.so | wc -l", cap=700)
R["place_rc"] = rc

print("PROGRESS label=l1p3s34 done=2 total=6 value=import-probe-pythonpath", flush=True)
probe = os.path.join(HOME, "torch_import_probe.py")
with open(probe, "w") as f:
    f.write("import sys\n")
    f.write("print('SYS_PATH_0_3', sys.path[0:3])\n")
    f.write("import torch\n")
    f.write("print('TORCH_FILE', torch.__file__)\n")
    f.write("print('TORCH_VERSION', torch.__version__)\n")
    f.write("print('HIP_VERSION', torch.version.hip)\n")
    f.write("print('CUDA_AVAIL', torch.cuda.is_available())\n")
    f.write("print('DEV_COUNT', torch.cuda.device_count())\n")
    f.write("print('DEV0_NAME', torch.cuda.get_device_name(0))\n")
    f.write("print('IMPORT_PROBE_OK')\n")
log = os.path.join(HOME, "torch-import-probe3.log")
rc, out = run("PYTHONPATH=" + SRC + " HIP_VISIBLE_DEVICES=1 timeout 180 " + PY + " " + probe + " > " + log + " 2>&1; echo IMPORT_RC=$?; tail -30 " + log, timeout=240, cap=2000)
R["import_rc"] = rc
R["import_ok"] = 1 if "IMPORT_PROBE_OK" in out else 0

print("PROGRESS label=l1p3s34 done=3 total=6 value=disk-and-dmesg", flush=True)
rc, out = run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ciE 'general protection'; true", cap=300)
R["disk_rc"] = rc

print("PROGRESS label=l1p3s34 done=4 total=6 value=wrap-up", flush=True)
print("L1P3S34 RESULTS " + json.dumps(R), flush=True)
print("VERDICT L1-P3-S34 corrected import - IMPORT_PROBE_OK = the source-built torch (with the hand-rolled _C) imports on gfx1010 under HVD=1; any ImportError/OSError in the log names the next missing piece. No kernel launch this job.", flush=True)
print("PROGRESS label=done done=6 total=6 value=l1p3s34-complete", flush=True)
