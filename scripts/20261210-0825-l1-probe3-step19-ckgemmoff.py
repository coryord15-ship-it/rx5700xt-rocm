#!/usr/bin/env python3
"""L1 probe 3 step19: exclude bgemm via USE_ROCM_CK_GEMM=OFF, resume
the single-HIP-object build. Step18 (test 195) found the gate step17
missed: ATen/CMakeLists.txt ~506 - `if(NOT USE_ROCM_CK_GEMM)` globs
native/hip/bgemm_kernels/*.hip + native/hip/ck*.hip and EXCLUDES
them from ATen_HIP_SRCS. So the bgemm CK kernels (which fail on
gfx1010 because ck.hpp has no gfx1010 branch for
CK_BUFFER_RESOURCE_3RD_DWORD, tests 193/194) compile only because
USE_ROCM_CK_GEMM is ON in build-probe. This job: (1) read the
current cache value + where the option is set; (2) reconfigure
build-probe IN PLACE (no rm -rf - preserves step15's ~838 built
steps) with step13's flags plus -DUSE_ROCM_CK_GEMM=OFF, log to
~/torch-configure-probe5.log; (3) verify: bgemm steps in the
target's ninja -n plan (must be 0 to proceed); (4) resume the
single HIP object (Activation.cpp.o) with -j 8, PROGRESS streamed
every ~30 s, 3000 s cap, log ~/torch-hipobj5.log; (5) object ls +
real llvm-objdump gfx1010 offload check. NO full build, NO GPU
test.
"""
import json, os, re, subprocess, time

HOME = os.path.expanduser("~")
PICK = "caffe2/CMakeFiles/torch_hip.dir/__/aten/src/ATen/native/hip/Activation.cpp.o"
OBJDUMP = "/opt/rocm-7.2.4/lib/llvm/bin/llvm-objdump"
LOG = os.path.join(HOME, "torch-hipobj5.log")
R = {}

def run(cmd, timeout=300, cap=2400, env_extra=None):
    print("$ " + cmd[:200], flush=True)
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
        print("TIMEOUT after %ds" % timeout, flush=True)
        return -999, ""

print("PROGRESS label=queue done=0 total=8 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 08:25 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step18: bgemm exclude-vs-patch decision", "status": "done", "note": "test 195: ATen/CMakeLists ~506 excludes bgemm+ck files when USE_ROCM_CK_GEMM is OFF - exclusion gate exists; ROCm CK guard identical (no gfx1010)"},
  {"name": "L1 probe 3 step19: CK-GEMM OFF reconfigure + resume HIP-object build", "status": "running", "note": "in-place reconfigure with -DUSE_ROCM_CK_GEMM=OFF, verify bgemm out of ninja plan, resume Activation.cpp.o -j8, objdump gfx1010 check; NO full build, NO GPU test"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": "reshapes on L1 outcome"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; ~/venv-torch-build/bin/python --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:' | head -6", cap=900)

ENV2 = {"PYTORCH_ROCM_ARCH": "gfx1010", "ROCM_PATH": "/opt/rocm", "HIP_PATH": "/opt/rocm",
        "USE_ROCM": "1", "USE_CUDA": "0",
        "PATH": HOME + "/venv-torch-build/bin:" + os.environ.get("PATH", "")}

print("PROGRESS label=l1p3s19 done=1 total=8 value=ck-gemm-cache-and-option", flush=True)
rc, out = run("grep -i 'USE_ROCM_CK_GEMM' ~/src/pytorch/build-probe/CMakeCache.txt 2>/dev/null; echo ---SET-SITES---; grep -rn 'USE_ROCM_CK_GEMM' ~/src/pytorch/cmake/ ~/src/pytorch/CMakeLists.txt ~/src/pytorch/caffe2/CMakeLists.txt 2>/dev/null | cut -c1-150 | head -10; true", cap=1800)
R["cache_rc"] = rc

print("PROGRESS label=l1p3s19 done=2 total=8 value=reconfigure-ck-gemm-off", flush=True)
rc, out = run("cd ~/src/pytorch && timeout 1500 ~/venv-torch-build/bin/cmake -S . -B build-probe -GNinja -DCMAKE_BUILD_TYPE=Release -DUSE_ROCM=ON -DUSE_CUDA=OFF -DPYTORCH_ROCM_ARCH=gfx1010 -DROCM_PATH=/opt/rocm -DBUILD_TEST=OFF -DUSE_DISTRIBUTED=OFF -DUSE_MKLDNN=OFF -DUSE_NNPACK=OFF -DUSE_QNNPACK=OFF -DUSE_XNNPACK=OFF -DUSE_FBGEMM=OFF -DUSE_KINETO=OFF -DUSE_FLASH_ATTENTION=OFF -DUSE_MEM_EFF_ATTENTION=OFF -DUSE_ROCM_CK_GEMM=OFF -DCMAKE_PREFIX_PATH=$HOME/venv-torch-build > ~/torch-configure-probe5.log 2>&1; echo CMAKE_RC=$?; grep -i 'USE_ROCM_CK_GEMM' ~/src/pytorch/build-probe/CMakeCache.txt; grep -niE 'gfx1010|aotriton|Configuring done|Configuring incomplete|CMake Error' ~/torch-configure-probe5.log | head -14; tail -4 ~/torch-configure-probe5.log", timeout=1700, cap=2600, env_extra=ENV2)
R["configure_rc"] = rc

print("PROGRESS label=l1p3s19 done=3 total=8 value=verify-bgemm-excluded", flush=True)
rc, out = run("cd ~/src/pytorch/build-probe && ~/venv-torch-build/bin/ninja -n '%s' 2>/dev/null | grep -c bgemm; ~/venv-torch-build/bin/ninja -n '%s' 2>/dev/null | wc -l; true" % (PICK, PICK), cap=800, env_extra=ENV2)
bgemm_n = -1
for line in out.splitlines():
    line = line.strip()
    if line.isdigit():
        bgemm_n = int(line)
        break
R["bgemm_steps_in_plan"] = bgemm_n
print("BGEMM_STEPS_IN_PLAN=%d" % bgemm_n, flush=True)

build_rc = -2
if bgemm_n == 0:
    print("PROGRESS label=l1p3s19 done=4 total=8 value=resume-object-build-j8", flush=True)
    cmd = "cd ~/src/pytorch/build-probe && ~/venv-torch-build/bin/ninja -j 8 '%s' > %s 2>&1" % (PICK, LOG)
    env = dict(os.environ); env.update(ENV2)
    t0 = time.time()
    proc = subprocess.Popen(cmd, shell=True, env=env)
    while True:
        r = proc.poll()
        elapsed = time.time() - t0
        done_n, tot_n = 0, 0
        try:
            with open(LOG, "rb") as f:
                f.seek(0, 2); sz = f.tell(); f.seek(max(0, sz - 4000))
                tail = f.read().decode("utf-8", "replace")
            m = re.findall(r"\[(\d+)/(\d+)\]", tail)
            if m:
                done_n, tot_n = int(m[-1][0]), int(m[-1][1])
        except Exception:
            pass
        print("PROGRESS label=objbuild done=%d total=%d value=resume-j8-elapsed-%ds" % (done_n, tot_n if tot_n else 912, int(elapsed)), flush=True)
        if r is not None:
            build_rc = r
            break
        if elapsed > 3000:
            proc.kill()
            build_rc = -999
            print("BUILD TIMEOUT after 3000s - killed", flush=True)
            break
        time.sleep(30)
    print("OBJBUILD_RC=%s elapsed=%.0fs" % (build_rc, time.time() - t0), flush=True)
    rc, out = run("grep -n 'FAILED:' %s | head -4; grep -m3 -iE 'error:' %s | cut -c1-160; tail -4 %s" % (LOG, LOG, LOG), cap=1800)
else:
    print("PROGRESS label=l1p3s19 done=4 total=8 value=resume-SKIPPED-bgemm-still-in-plan", flush=True)
    print("OBJBUILD_RC=-2 SKIPPED: bgemm steps still in the target plan after USE_ROCM_CK_GEMM=OFF reconfigure - exclusion did not take, resume not attempted", flush=True)
R["objbuild_rc"] = build_rc

print("PROGRESS label=l1p3s19 done=5 total=8 value=object-and-objdump", flush=True)
rc, out = run("ls -la ~/src/pytorch/build-probe/%s 2>&1 | head -2; echo ---OFFLOAD---; %s --offloading ~/src/pytorch/build-probe/%s 2>&1 | head -30; echo ---GFXCOUNT---; %s --offloading ~/src/pytorch/build-probe/%s 2>&1 | grep -c gfx1010; true" % (PICK, OBJDUMP, PICK, OBJDUMP, PICK), cap=2600)
R["objdump_rc"] = rc

print("PROGRESS label=l1p3s19 done=6 total=8 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ciE 'general protection'; true", cap=400)

print("PROGRESS label=l1p3s19 done=7 total=8 value=summary", flush=True)
print("L1P3S19 RESULTS " + json.dumps(R), flush=True)
print("VERDICT L1-P3-S19 CK-GEMM-off reconfigure + HIP-object resume - see CMAKE_RC / BGEMM_STEPS_IN_PLAN / OBJBUILD_RC / GFXCOUNT above. No full build started, no GPU test run.", flush=True)
print("PROGRESS label=done done=8 total=8 value=l1p3s19-complete", flush=True)
