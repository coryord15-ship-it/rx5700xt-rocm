#!/usr/bin/env python3
"""L1 probe 3 step10: AOTriton target fix + single HIP-object re-proof.
Step9 (test 186) named step8's rc=1: the aotriton_runtime external
project configure failed - generate.py got an EMPTY --target_gpus
(under PYTORCH_ROCM_ARCH=gfx1010 AOTriton receives no supported
target), CMake Error at v3src/CMakeLists.txt:71; ninja stopped long
before the HIP object. This job: (1) inspect how pytorch v2.9.1 wires
AOTriton (cmake options, where target_gpus comes from); (2) re-run
the configure probe in a FRESH build-probe with AOTriton disabled
via every switch the inspection finds (USE_AOTRITON=OFF et al.);
(3) re-run step8's single HIP-object build (timed subprocess, full
log on box) and check the EXACT object path; (4) dump its offload
table with the REAL llvm-objdump (/opt/rocm-7.2.4/lib/llvm/bin) and
count gfx1010 code objects. NO full build, NO GPU test.
"""
import json, os, subprocess

HOME = os.path.expanduser("~")
PICK = "caffe2/CMakeFiles/torch_hip.dir/__/aten/src/ATen/native/hip/Activation.cpp.o"
OBJDUMP = "/opt/rocm-7.2.4/lib/llvm/bin/llvm-objdump"
RESULTS = {}

def run(cmd, timeout=600, cap=2800, env_extra=None):
    print("$ " + cmd[:220], flush=True)
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout, env=env)
        out = (r.stdout + r.stderr).strip()
        print(out[-cap:] if out else "(no output)", flush=True)
        print("rc=%d" % r.returncode, flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print("TIMEOUT after %ds (HANG verdict for this step; job continues)" % timeout, flush=True)
        return -999, ""

print("PROGRESS label=queue done=0 total=7 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 07:35 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified Dec 10"},
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "deploy job 20261210-073000 finished; /ping reports 1.4-linux verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: HIP launch fault = gfx1201 co-visible poisons gfx1010 launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED Dec 10 test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step9: step8 object-build failure diagnosis", "status": "done", "note": "test 186: AOTriton generate.py empty --target_gpus; LLVM tools at /opt/rocm-7.2.4/lib/llvm/bin"},
  {"name": "L1 probe 3 step10: AOTriton fix + HIP-object re-proof", "status": "running", "note": "inspect AOTriton wiring, reconfigure with AOTriton disabled, rebuild ONE HIP object, objdump offload check for gfx1010; NO full build, NO GPU test"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": "reshapes on L1 outcome"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; ~/venv-torch-build/bin/python --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:|Marketing' | head -8", cap=1000)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -14", cap=600)

print("PROGRESS label=l1p3s10 done=1 total=7 value=inspect-aotriton-wiring", flush=True)
rc, out = run("cd ~/src/pytorch && grep -rn 'AOTRITON' cmake/*.cmake CMakeLists.txt 2>/dev/null | grep -viE '^\s*#' | head -25; echo ---TARGETGPUS---; grep -rn 'target_gpus|TARGET_GPUS|aotriton' cmake/public/*.cmake cmake/*.cmake 2>/dev/null | head -20", cap=2600)
RESULTS["inspect_rc"] = rc

print("PROGRESS label=l1p3s10 done=2 total=7 value=aotriton-cmake-detail", flush=True)
rc, out = run("cd ~/src/pytorch && find . -name 'aotriton*' -not -path './build-probe/*' 2>/dev/null | head -8; echo ---; sed -n '1,80p' cmake/public/aotriton.cmake 2>/dev/null || sed -n '1,80p' cmake/aotriton.cmake 2>/dev/null || echo NO_AOTRITON_CMAKE_FILE", cap=2600)
RESULTS["detail_rc"] = rc

print("PROGRESS label=l1p3s10 done=3 total=7 value=reconfigure-aotriton-off", flush=True)
env2 = {"PYTORCH_ROCM_ARCH": "gfx1010", "ROCM_PATH": "/opt/rocm", "HIP_PATH": "/opt/rocm",
        "USE_ROCM": "1", "USE_CUDA": "0",
        "PATH": HOME + "/venv-torch-build/bin:" + os.environ.get("PATH", "")}
rc, out = run("rm -rf ~/src/pytorch/build-probe; cd ~/src/pytorch && timeout 1500 ~/venv-torch-build/bin/cmake -S . -B build-probe -GNinja -DCMAKE_BUILD_TYPE=Release -DUSE_ROCM=ON -DUSE_CUDA=OFF -DPYTORCH_ROCM_ARCH=gfx1010 -DROCM_PATH=/opt/rocm -DBUILD_TEST=OFF -DUSE_DISTRIBUTED=OFF -DUSE_MKLDNN=OFF -DUSE_NNPACK=OFF -DUSE_QNNPACK=OFF -DUSE_XNNPACK=OFF -DUSE_FBGEMM=OFF -DUSE_KINETO=OFF -DUSE_AOTRITON=OFF -DCMAKE_PREFIX_PATH=$HOME/venv-torch-build > ~/torch-configure-probe3.log 2>&1; echo CMAKE_RC=$?; grep -nE 'gfx1010|AOTRITON|AOTriton|aotriton|Configuring done|Configuring incomplete|CMake Error' ~/torch-configure-probe3.log | head -18; tail -6 ~/torch-configure-probe3.log", timeout=1700, cap=2800, env_extra=env2)
RESULTS["configure_rc"] = rc
cfg_ok = "CMAKE_RC=0" in out

print("PROGRESS label=l1p3s10 done=4 total=7 value=build-one-hip-object", flush=True)
if cfg_ok:
    rc, out = run("cd ~/src/pytorch/build-probe && timeout 1500 ~/venv-torch-build/bin/ninja '%s' > ~/torch-hipobj2.log 2>&1; echo OBJBUILD_RC=$?; grep -n 'FAILED:' ~/torch-hipobj2.log | head -3; tail -4 ~/torch-hipobj2.log" % PICK, timeout=1700, cap=2200, env_extra=env2)
    RESULTS["objbuild_rc"] = rc
else:
    print("SKIPPED: configure did not pass - object build not attempted", flush=True)
    RESULTS["objbuild_rc"] = -1

print("PROGRESS label=l1p3s10 done=5 total=7 value=objdump-offload-check", flush=True)
rc, out = run("ls -la ~/src/pytorch/build-probe/%s 2>&1 | head -2; echo ---OFFLOAD---; %s --offloading ~/src/pytorch/build-probe/%s 2>&1 | head -30; echo ---GFXCOUNT---; %s --offloading ~/src/pytorch/build-probe/%s 2>&1 | grep -c gfx1010; true" % (PICK, OBJDUMP, PICK, OBJDUMP, PICK), cap=2600)
RESULTS["objdump_rc"] = rc

print("PROGRESS label=l1p3s10 done=6 total=7 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -iE 'general protection' | tail -2; true", cap=600)

print("L1P3S10 RESULTS " + json.dumps(RESULTS), flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -12", cap=600)
print("VERDICT L1-P3-S10 AOTriton fix + HIP-object re-proof - see CMAKE_RC / OBJBUILD_RC / GFXCOUNT lines above. No full build started, no GPU test run.", flush=True)
print("PROGRESS label=done done=7 total=7 value=l1p3s10-complete", flush=True)
