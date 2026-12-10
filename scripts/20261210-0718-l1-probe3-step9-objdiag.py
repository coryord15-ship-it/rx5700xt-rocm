#!/usr/bin/env python3
"""L1 probe 3 step9: diagnose step8's inconclusive HIP-object proof.
Step8 defects: (1) /opt/rocm/bin/llvm-objdump does not exist, so both
offload dumps were empty and GFXCOUNT=0 proves nothing; (2) the single
HIP object build returned OBJBUILD_RC=1 (ninja stopped on a failed
subcommand while building dependencies) but only the last 4 log lines
were captured, so the actual error is unknown; (3) the object check
find matched a torch_cpu object (BatchRulesActivation), not the HIP
target. This job: locate the real LLVM tools, extract the FAILED block
and first errors from ~/torch-hipobj.log, pull the target's compile
command (--offload-arch), and check the exact HIP object path.
NO compile, NO GPU test.
"""
import json, subprocess, time

HOME = "/home/cory"
RESULTS = {}
PICK = "caffe2/CMakeFiles/torch_hip.dir/__/aten/src/ATen/native/hip/Activation.cpp.o"

def run(cmd, timeout=120):
    print("$ " + cmd, flush=True)
    try:
        p = subprocess.run(["bash", "-lc", cmd], capture_output=True,
                           text=True, timeout=timeout)
        out = (p.stdout + p.stderr).strip()
        print(out[-3500:] if out else "(no output)", flush=True)
        print("rc=%d" % p.returncode, flush=True)
        return p.returncode
    except subprocess.TimeoutExpired:
        print("TIMEOUT after %ds" % timeout, flush=True)
        return -99

print("PROGRESS label=queue done=0 total=6 value=writing-queue-json", flush=True)
q = [
    {"id": "L0", "name": "Resource monitors (nvtop/btop)", "status": "done"},
    {"id": "L0b", "name": "Mission Center install", "status": "done"},
    {"id": "L1", "name": "Torch probes gfx1010 - probe 3 step9: step8 object-build failure diagnosis", "status": "running"},
    {"id": "L5", "name": "Watch page rebuild (Jobs/Monitor tabs)", "status": "done"},
    {"id": "L2", "name": "llama.cpp Linux build", "status": "blocked"},
    {"id": "L3", "name": "Library re-verification w/ clock+power logging", "status": "queued"},
    {"id": "L4", "name": "Tensile generation for gfx1010 (5700 XT only)", "status": "done"},
]
with open(HOME + "/joe-link/queue.json", "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
RESULTS["env_rc"] = run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; "
                        "~/venv-torch-build/bin/python --version; "
                        "/opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:|Marketing' | head -8")
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -14")

print("PROGRESS label=l1p3s9 done=1 total=6 value=locate-llvm-tools", flush=True)
RESULTS["tools_rc"] = run(
    "ls /opt/rocm/llvm/bin/ 2>/dev/null | grep -E 'objdump|offload|clang' | head -10; echo ---FIND---; "
    "find /opt/rocm* -maxdepth 4 -name 'llvm-objdump*' 2>/dev/null | head -3; "
    "find /opt/rocm* -maxdepth 4 -name 'clang-offload-bundler*' 2>/dev/null | head -3; "
    "ls /usr/lib/llvm*/bin/llvm-objdump 2>/dev/null | head -2; which llvm-objdump clang-offload-bundler 2>/dev/null; true")

print("PROGRESS label=l1p3s9 done=2 total=6 value=hipobj-log-failure", flush=True)
RESULTS["log_rc"] = run(
    "wc -l ~/torch-hipobj.log; echo ---FAILED---; grep -n 'FAILED:' ~/torch-hipobj.log | head -3; "
    "echo ---ERRBLOCK---; awk '/FAILED:/{f=1} f{print; c++} c>28{exit}' ~/torch-hipobj.log | head -30")

print("PROGRESS label=l1p3s9 done=3 total=6 value=first-errors", flush=True)
RESULTS["err_rc"] = run(
    "grep -n -m6 -E 'error:|Error|fatal' ~/torch-hipobj.log | head -8; echo ---LAST---; tail -3 ~/torch-hipobj.log")

print("PROGRESS label=l1p3s9 done=4 total=6 value=compile-command-arch", flush=True)
RESULTS["cmd_rc"] = run(
    "cd ~/src/pytorch/build-probe && ~/venv-torch-build/bin/ninja -t commands '%s' 2>/dev/null "
    "| tail -1 | tr ' ' '\\n' | grep -E 'offload-arch|amdgpu-target|gfx' | head -6; echo ---EXACTOBJ---; "
    "ls -la ~/src/pytorch/build-probe/%s 2>&1 | head -2" % (PICK, PICK))

print("PROGRESS label=l1p3s9 done=5 total=6 value=disk-and-dmesg", flush=True)
RESULTS["disk_rc"] = run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -iE 'general protection' | tail -2; true")

print("L1P3S9 RESULTS " + json.dumps(RESULTS), flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -12")
print("VERDICT L1-P3-S9 step8 failure diagnosis - see FAILED block / tool locations / offload-arch above. "
      "No compile started, no GPU test run.", flush=True)
print("PROGRESS label=done done=6 total=6 value=l1p3s9-complete", flush=True)
