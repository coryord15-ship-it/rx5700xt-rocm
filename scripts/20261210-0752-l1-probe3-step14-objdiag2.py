#!/usr/bin/env python3
"""L1 probe 3 step14: step13 object-build outcome diagnosis.
Step13 (test 190) PROVED the attention-OFF fix at configure level:
CMAKE_RC=0, grep -ci aotriton on the configure log = 0, and no
build-probe/aotriton dir exists - AOTriton is skipped entirely when
USE_FLASH_ATTENTION=OFF + USE_MEM_EFF_ATTENTION=OFF. But step13's
agent output ends at the step-4 PROGRESS line (the ninja run for
the single HIP object): no OBJBUILD_RC, no objdump, no RESULTS
line survived, state=finished with a 2,896-char tail. The object
build outcome is UNKNOWN, not failed. This job inspects the box:
(1) ~/torch-hipobj3.log size + tail + FAILED lines; (2) the exact
HIP object file's existence/size; (3) if it exists, the real
llvm-objdump offload check for gfx1010; (4) disk + dmesg.
NO compile, NO GPU test.
"""
import json, os, subprocess

HOME = os.path.expanduser("~")
PICK = "caffe2/CMakeFiles/torch_hip.dir/__/aten/src/ATen/native/hip/Activation.cpp.o"
OBJDUMP = "/opt/rocm-7.2.4/lib/llvm/bin/llvm-objdump"
RESULTS = {}

def run(cmd, timeout=300, cap=2400):
    print("$ " + cmd[:200], flush=True)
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
q = {"updated": "2026-12-10 07:52 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step13: attention OFF + HIP-object proof", "status": "done", "note": "test 190 PARTIAL: configure CMAKE_RC=0, aotriton count 0 - AOTriton SKIPPED; object-build outcome unknown (output ends at step 4)"},
  {"name": "L1 probe 3 step14: step13 object outcome diagnosis", "status": "running", "note": "inspect torch-hipobj3.log + object file + objdump gfx1010 check; NO compile, NO GPU test"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": "reshapes on L1 outcome"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; ~/venv-torch-build/bin/python --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:' | head -6", cap=900)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -10", cap=500)

print("PROGRESS label=l1p3s14 done=1 total=6 value=hipobj3-log", flush=True)
rc, out = run("ls -la ~/torch-hipobj3.log 2>&1 | head -2; wc -l ~/torch-hipobj3.log 2>/dev/null; grep -n 'FAILED:\\|error:' ~/torch-hipobj3.log 2>/dev/null | head -6; echo ---TAIL---; tail -6 ~/torch-hipobj3.log 2>/dev/null", cap=2600)
RESULTS["log_rc"] = rc

print("PROGRESS label=l1p3s14 done=2 total=6 value=object-existence", flush=True)
rc, out = run("ls -la ~/src/pytorch/build-probe/%s 2>&1 | head -2; ls ~/src/pytorch/build-probe/caffe2/CMakeFiles/torch_hip.dir/__/aten/src/ATen/native/hip/ 2>/dev/null | head -8" % PICK, cap=1400)
RESULTS["obj_rc"] = rc

print("PROGRESS label=l1p3s14 done=3 total=6 value=objdump-offload-check", flush=True)
rc, out = run("%s --offloading ~/src/pytorch/build-probe/%s 2>&1 | head -25; echo ---GFXCOUNT---; %s --offloading ~/src/pytorch/build-probe/%s 2>&1 | grep -c gfx1010; true" % (OBJDUMP, PICK, OBJDUMP, PICK), cap=2200)
RESULTS["objdump_rc"] = rc

print("PROGRESS label=l1p3s14 done=4 total=6 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -iE 'general protection' | tail -2; true", cap=500)

print("PROGRESS label=l1p3s14 done=5 total=6 value=wrap-up", flush=True)
print("L1P3S14 RESULTS " + json.dumps(RESULTS), flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -10", cap=500)
print("VERDICT L1-P3-S14 step13 object outcome - see hipobj3 log tail + object ls + GFXCOUNT above. No compile started, no GPU test run.", flush=True)
print("PROGRESS label=done done=6 total=6 value=l1p3s14-complete", flush=True)
