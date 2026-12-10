#!/usr/bin/env python3
"""L1 probe 3 step33: place the hand-rolled _C extension + import probe.
Step32 (test 209) compiled torch/csrc/stub.c into
~/torch-cext-test/_C.cpython-312-x86_64-linux-gnu.so (15,304 bytes,
COMPILE_RC=0) exporting PyInit__C. This job copies that .so into the
source package at ~/src/pytorch/torch/_C.cpython-312-x86_64-linux-gnu.so
(the location torch/__init__.py imports torch._C from), checks the
package prerequisites (torch/lib .so count from step23, version.py),
then runs ONE timed (180 s) import probe under HIP_VISIBLE_DEVICES=1:
import torch, print version / HIP version / is_available / device
count+name. NO kernel launch (no randn/matmul) - import only.
Probe output goes to a log file so its rc is captured directly.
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

print("PROGRESS label=queue done=0 total=7 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 09:22 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step32: hand-rolled _C compile trial", "status": "done", "note": "test 209: COMPILE_RC=0, trial .so exports PyInit__C"},
  {"name": "L1 probe 3 step33: place _C .so + import probe", "status": "running", "note": "copy trial .so into source torch package; timed HVD=1 import probe; NO kernel launch"},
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
TRIAL = os.path.join(HOME, "torch-cext-test/_C.cpython-312-x86_64-linux-gnu.so")
DEST = os.path.join(SRC, "torch/_C.cpython-312-x86_64-linux-gnu.so")

print("PROGRESS label=l1p3s33 done=1 total=7 value=place-so", flush=True)
rc, out = run("cp -v " + TRIAL + " " + DEST + "; ls -la " + DEST + "; nm -D " + DEST + " | grep -i PyInit", cap=900)
R["place_rc"] = rc

print("PROGRESS label=l1p3s33 done=2 total=7 value=package-prereqs", flush=True)
rc, out = run("ls " + SRC + "/torch/lib/*.so 2>/dev/null | wc -l; ls -la " + SRC + "/torch/version.py 2>/dev/null; ls " + SRC + "/torch/_C/ | head -5; ls " + SRC + "/functorch/_C*.so 2>/dev/null; find " + SRC + "/build-probe -name '_C*.so' 2>/dev/null | head -3", cap=900)
R["prereq_rc"] = rc

print("PROGRESS label=l1p3s33 done=3 total=7 value=import-probe", flush=True)
probe = os.path.join(HOME, "torch_import_probe.py")
with open(probe, "w") as f:
    f.write("import torch\n")
    f.write("print('TORCH_VERSION', torch.__version__)\n")
    f.write("print('HIP_VERSION', torch.version.hip)\n")
    f.write("print('CUDA_AVAIL', torch.cuda.is_available())\n")
    f.write("print('DEV_COUNT', torch.cuda.device_count())\n")
    f.write("print('DEV0_NAME', torch.cuda.get_device_name(0))\n")
    f.write("print('IMPORT_PROBE_OK')\n")
log = os.path.join(HOME, "torch-import-probe2.log")
rc, out = run("cd " + SRC + " && HIP_VISIBLE_DEVICES=1 timeout 180 " + PY + " " + probe + " > " + log + " 2>&1; echo IMPORT_RC=$?; tail -30 " + log, timeout=240, cap=1800)
R["import_rc"] = rc
R["import_ok"] = 1 if "IMPORT_PROBE_OK" in out else 0

print("PROGRESS label=l1p3s33 done=4 total=7 value=disk-and-dmesg", flush=True)
rc, out = run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ciE 'general protection'; true", cap=300)
R["disk_rc"] = rc

print("PROGRESS label=l1p3s33 done=5 total=7 value=wrap-up", flush=True)
print("L1P3S33 RESULTS " + json.dumps(R), flush=True)
print("VERDICT L1-P3-S33 place+import - IMPORT_PROBE_OK in the log tail = the hand-rolled _C extension makes the source-built torch importable; any ImportError/OSError names the next missing piece. No kernel launch this job.", flush=True)
print("PROGRESS label=done done=7 total=7 value=l1p3s33-complete", flush=True)
