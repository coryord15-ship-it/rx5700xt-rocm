#!/usr/bin/env python3
"""L1 probe 3 step13: disable attention -> skip AOTriton -> HIP-object proof.
Step12 (test 189) found the guard: top-level CMakeLists.txt:910-914
includes cmake/External/aotriton.cmake ONLY when
  USE_ROCM AND UNIX AND (USE_FLASH_ATTENTION OR USE_MEM_EFF_ATTENTION)
and caffe2 links __caffe2_aotriton only under USE_FLASH_ATTENTION.
Step12 also confirmed step10's error verbatim: aotriton generate.py
got '--target_gpus' with NO argument, and its allowed list
{gfx90a,gfx942,gfx950,gfx1100,gfx1101,gfx1102,gfx1150,gfx1151,
gfx1200,gfx1201,gfx1250} contains NO gfx1010 - the AOTriton source
build CANNOT target gfx1010, so disabling attention is the only
route. This job: (1) grep the option definitions/defaults for
USE_FLASH_ATTENTION / USE_MEM_EFF_ATTENTION; (2) fresh configure
in build-probe, same flags as step10 minus the unused USE_AOTRITON,
plus -DUSE_FLASH_ATTENTION=OFF -DUSE_MEM_EFF_ATTENTION=OFF;
(3) verify NO aotriton in the configure log; (4) rebuild the ONE
HIP object (timed, log on box); (5) objdump offload check with the
real llvm-objdump for gfx1010 code objects. NO full build, NO GPU test.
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
q = {"updated": "2026-12-10 07:48 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step12: AOTriton wiring round 2", "status": "done", "note": "test 189: guard = USE_FLASH_ATTENTION OR USE_MEM_EFF_ATTENTION (CMakeLists 910-914); generate.py target list has NO gfx1010"},
  {"name": "L1 probe 3 step13: attention OFF + HIP-object proof", "status": "running", "note": "fresh configure with USE_FLASH_ATTENTION=OFF + USE_MEM_EFF_ATTENTION=OFF, rebuild ONE HIP object, objdump gfx1010 check; NO full build, NO GPU test"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": "reshapes on L1 outcome"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; ~/venv-torch-build/bin/python --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:|Marketing' | head -8", cap=1000)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -14", cap=600)

print("PROGRESS label=l1p3s13 done=1 total=7 value=option-definitions", flush=True)
rc, out = run("cd ~/src/pytorch && grep -rn 'USE_FLASH_ATTENTION\\|USE_MEM_EFF_ATTENTION' cmake/ CMakeLists.txt caffe2/CMakeLists.txt 2>/dev/null | grep -iE 'option|set\\(|cmake_dependent' | head -12", cap=2000)
RESULTS["optdef_rc"] = rc

print("PROGRESS label=l1p3s13 done=2 total=7 value=reconfigure-attention-off", flush=True)
env2 = {"PYTORCH_ROCM_ARCH": "gfx1010", "ROCM_PATH": "/opt/rocm", "HIP_PATH": "/opt/rocm",
        "USE_ROCM": "1", "USE_CUDA": "0",
        "PATH": HOME + "/venv-torch-build/bin:" + os.environ.get("PATH", "")}
rc, out = run("rm -rf ~/src/pytorch/build-probe; cd ~/src/pytorch && timeout 1500 ~/venv-torch-build/bin/cmake -S . -B build-probe -GNinja -DCMAKE_BUILD_TYPE=Release -DUSE_ROCM=ON -DUSE_CUDA=OFF -DPYTORCH_ROCM_ARCH=gfx1010 -DROCM_PATH=/opt/rocm -DBUILD_TEST=OFF -DUSE_DISTRIBUTED=OFF -DUSE_MKLDNN=OFF -DUSE_NNPACK=OFF -DUSE_QNNPACK=OFF -DUSE_XNNPACK=OFF -DUSE_FBGEMM=OFF -DUSE_KINETO=OFF -DUSE_FLASH_ATTENTION=OFF -DUSE_MEM_EFF_ATTENTION=OFF -DCMAKE_PREFIX_PATH=$HOME/venv-torch-build > ~/torch-configure-probe4.log 2>&1; echo CMAKE_RC=$?; grep -niE 'gfx1010|aotriton|Configuring done|Configuring incomplete|CMake Error' ~/torch-configure-probe4.log | head -18; tail -6 ~/torch-configure-probe4.log", timeout=1700, cap=2800, env_extra=env2)
RESULTS["configure_rc"] = rc
cfg_ok = "CMAKE_RC=0" in out
no_aot = "aotriton" not in out.lower().split("cmake_rc=")[-1]

print("PROGRESS label=l1p3s13 done=3 total=7 value=aotriton-absence-check", flush=True)
rc, out = run("grep -ci aotriton ~/torch-configure-probe4.log; ls ~/src/pytorch/build-probe/aotriton 2>&1 | head -3; true", cap=1200)
RESULTS["aotcheck_rc"] = rc

print("PROGRESS label=l1p3s13 done=4 total=7 value=build-one-hip-object", flush=True)
if cfg_ok:
    rc, out = run("cd ~/src/pytorch/build-probe && timeout 1500 ~/venv-torch-build/bin/ninja '%s' > ~/torch-hipobj3.log 2>&1; echo OBJBUILD_RC=$?; grep -n 'FAILED:' ~/torch-hipobj3.log | head -3; tail -4 ~/torch-hipobj3.log" % PICK, timeout=1700, cap=2200, env_extra=env2)
    RESULTS["objbuild_rc"] = rc
else:
    print("SKIPPED: configure did not pass - object build not attempted", flush=True)
    RESULTS["objbuild_rc"] = -1

print("PROGRESS label=l1p3s13 done=5 total=7 value=objdump-offload-check", flush=True)
rc, out = run("ls -la ~/src/pytorch/build-probe/%s 2>&1 | head -2; echo ---OFFLOAD---; %s --offloading ~/src/pytorch/build-probe/%s 2>&1 | head -30; echo ---GFXCOUNT---; %s --offloading ~/src/pytorch/build-probe/%s 2>&1 | grep -c gfx1010; true" % (PICK, OBJDUMP, PICK, OBJDUMP, PICK), cap=2600)
RESULTS["objdump_rc"] = rc

print("PROGRESS label=l1p3s13 done=6 total=7 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -iE 'general protection' | tail -2; true", cap=600)

print("L1P3S13 RESULTS " + json.dumps(RESULTS), flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -12", cap=600)
print("VERDICT L1-P3-S13 attention-OFF configure + HIP-object proof - see CMAKE_RC / aotriton count / OBJBUILD_RC / GFXCOUNT lines above. No full build started, no GPU test run.", flush=True)
print("PROGRESS label=done done=7 total=7 value=l1p3s13-complete", flush=True)
