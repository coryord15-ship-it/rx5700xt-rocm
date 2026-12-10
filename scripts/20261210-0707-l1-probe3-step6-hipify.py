import json, os, subprocess

HOME = os.path.expanduser("~")

def run(cmd, timeout=600, cap=2500, env_extra=None):
    print("$", cmd[:200], flush=True)
    env = dict(os.environ)
    if env_extra: env.update(env_extra)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        out = (r.stdout + r.stderr).strip()
        print(out[:cap] if out else "(no output)", flush=True)
        print(f"rc={r.returncode}", flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {timeout}s (HANG verdict for this step; job continues)", flush=True)
        return -999, ""

print("PROGRESS label=queue done=0 total=7 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 07:07 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: HIP launch fault = gfx1201 co-visible poisons gfx1010 launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED Dec 10 test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step1: torch source-build scoping", "status": "done", "note": "test 178: box ready, 272G free, ROCm 7.2.4 headers present"},
  {"name": "L1 probe 3 step2: pytorch clone + build-config inspection", "status": "done", "note": "test 179: v2.9.1 present, PYTORCH_ROCM_ARCH via env, submodules uninitialized, no magma"},
  {"name": "L1 probe 3 step3: build prep (submodules + venv + deps)", "status": "done", "note": "test 180: submodules initialized (tree 6.3G), venv-torch-build created, build deps installed, all rc=0"},
  {"name": "L1 probe 3 step4: cmake configure probe gfx1010", "status": "done", "note": "test 181: arch ACCEPTED (gfx1010), configure CMAKE_RC=1 on missing c10/hip/impl/hip_cmake_macros.h.in; magma missing non-fatal"},
  {"name": "L1 probe 3 step5: missing hip_cmake_macros.h.in diagnosis", "status": "done", "note": "test 182: file NOT in git tree; c10/hip holds only CMakeLists.txt; header says files are copied by the HIPIFY script (tools/amd_build) - our raw cmake skipped hipify"},
  {"name": "L1 probe 3 step6: hipify (build_amd.py) + configure re-probe", "status": "running", "note": "run tools/amd_build/build_amd.py (timed), verify c10/hip/impl/hip_cmake_macros.h.in appears, then re-run the step4 configure probe; NO compile, NO GPU test"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": "reshapes on L1 outcome"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; ~/venv-torch-build/bin/python --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:|Marketing' | head -8", cap=1000)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -14", cap=600)

results = {}
print("PROGRESS label=l1p3s6 done=1 total=7 value=hipify-source-check", flush=True)
rc, out = run("ls -la ~/src/pytorch/c10/cuda/impl/cuda_cmake_macros.h.in 2>&1; ls ~/src/pytorch/tools/amd_build/ 2>&1 | head -12", cap=1200)
results["src_check_rc"] = rc

print("PROGRESS label=l1p3s6 done=2 total=7 value=running-hipify-build-amd", flush=True)
env = {"ROCM_PATH": "/opt/rocm", "HIP_PATH": "/opt/rocm", "PATH": HOME + "/venv-torch-build/bin:" + os.environ.get("PATH", "")}
rc, out = run("cd ~/src/pytorch && timeout 1500 ~/venv-torch-build/bin/python tools/amd_build/build_amd.py > ~/torch-hipify.log 2>&1; echo HIPIFY_RC=$?; tail -15 ~/torch-hipify.log", timeout=1700, cap=2200, env_extra=env)
results["hipify_rc"] = rc

print("PROGRESS label=l1p3s6 done=3 total=7 value=verify-hipified-file", flush=True)
rc, out = run("ls ~/src/pytorch/c10/hip/impl/ 2>&1 | head -15; test -f ~/src/pytorch/c10/hip/impl/hip_cmake_macros.h.in && echo HIP_FILE_PRESENT || echo HIP_FILE_MISSING", cap=1200)
results["verify_rc"] = rc
hip_ok = "HIP_FILE_PRESENT" in out

print("PROGRESS label=l1p3s6 done=4 total=7 value=configure-reprobe", flush=True)
if hip_ok:
    env2 = {"PYTORCH_ROCM_ARCH": "gfx1010", "ROCM_PATH": "/opt/rocm", "HIP_PATH": "/opt/rocm",
            "USE_ROCM": "1", "USE_CUDA": "0", "PATH": HOME + "/venv-torch-build/bin:" + os.environ.get("PATH", "")}
    rc, out = run("rm -rf ~/src/pytorch/build-probe; cd ~/src/pytorch && timeout 1500 ~/venv-torch-build/bin/cmake -S . -B build-probe -GNinja -DCMAKE_BUILD_TYPE=Release -DUSE_ROCM=ON -DUSE_CUDA=OFF -DPYTORCH_ROCM_ARCH=gfx1010 -DROCM_PATH=/opt/rocm -DBUILD_TEST=OFF -DUSE_DISTRIBUTED=OFF -DUSE_MKLDNN=OFF -DUSE_NNPACK=OFF -DUSE_QNNPACK=OFF -DUSE_XNNPACK=OFF -DUSE_FBGEMM=OFF -DUSE_KINETO=OFF -DCMAKE_PREFIX_PATH=$HOME/venv-torch-build > ~/torch-configure-probe2.log 2>&1; echo CMAKE_RC=$?; grep -nE 'gfx1010|Configuring done|Configuring incomplete|CMake Error' ~/torch-configure-probe2.log | head -15; tail -12 ~/torch-configure-probe2.log", timeout=1700, cap=2600, env_extra=env2)
    results["configure_rc"] = rc
else:
    print("SKIPPED: hipified file still missing after build_amd.py - configure re-probe not run", flush=True)
    results["configure_rc"] = -1

print("PROGRESS label=l1p3s6 done=5 total=7 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -iE 'general protection' | tail -2", cap=600)

print("L1P3S6 RESULTS", json.dumps(results), flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -12", cap=600)
print("VERDICT L1-P3-S6 hipify + configure re-probe - see HIPIFY_RC / HIP_FILE / CMAKE_RC lines above. No compile started, no GPU test run.", flush=True)
print("PROGRESS label=done done=7 total=7 value=l1p3s6-complete", flush=True)
