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

print("PROGRESS label=queue done=0 total=6 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 06:59 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: HIP launch fault = gfx1201 co-visible poisons gfx1010 launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED Dec 10 test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step1: torch source-build scoping", "status": "done", "note": "test 178: box ready, 272G free, ROCm 7.2.4 headers present"},
  {"name": "L1 probe 3 step2: pytorch clone + build-config inspection", "status": "done", "note": "test 179: v2.9.1 present, PYTORCH_ROCM_ARCH via env, submodules uninitialized, no magma"},
  {"name": "L1 probe 3 step3: build prep (submodules + venv + deps)", "status": "done", "note": "test 180: submodules initialized (tree 6.3G), venv-torch-build created, build deps installed, all rc=0"},
  {"name": "L1 probe 3 step4: cmake configure probe gfx1010", "status": "running", "note": "configure ONLY with PYTORCH_ROCM_ARCH=gfx1010 vs ROCm 7.2.4 (timed subprocess, log to file); NO compile, NO GPU test"},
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
print("PROGRESS label=l1p3s4 done=1 total=6 value=submodule-verify", flush=True)
rc, out = run("git -C ~/src/pytorch submodule status 2>/dev/null | grep -c '^-' ; echo UNINIT-COUNT-ABOVE; git -C ~/src/pytorch submodule status 2>/dev/null | wc -l; ls ~/src/pytorch/third_party/ | head -20", cap=1200)
results["submodule_check_rc"] = rc

print("PROGRESS label=l1p3s4 done=2 total=6 value=cmake-configure-probe", flush=True)
env = {"PYTORCH_ROCM_ARCH": "gfx1010", "ROCM_PATH": "/opt/rocm", "HIP_PATH": "/opt/rocm",
       "USE_ROCM": "1", "USE_CUDA": "0", "PATH": HOME + "/venv-torch-build/bin:" + os.environ.get("PATH", "")}
rc, out = run("rm -rf ~/src/pytorch/build-probe; ~/venv-torch-build/bin/python -c \"import torch\" 2>&1 | head -2; cd ~/src/pytorch && timeout 1500 ~/venv-torch-build/bin/cmake -S . -B build-probe -GNinja -DCMAKE_BUILD_TYPE=Release -DUSE_ROCM=ON -DUSE_CUDA=OFF -DPYTORCH_ROCM_ARCH=gfx1010 -DROCM_PATH=/opt/rocm -DBUILD_TEST=OFF -DUSE_DISTRIBUTED=OFF -DUSE_MKLDNN=OFF -DUSE_NNPACK=OFF -DUSE_QNNPACK=OFF -DUSE_XNNPACK=OFF -DUSE_FBGEMM=OFF -DUSE_KINETO=OFF -DCMAKE_PREFIX_PATH=$HOME/venv-torch-build > ~/torch-configure-probe.log 2>&1; echo CMAKE_RC=$?; tail -30 ~/torch-configure-probe.log", timeout=1700, cap=3000, env_extra=env)
results["configure_rc"] = rc

print("PROGRESS label=l1p3s4 done=3 total=6 value=configure-log-grep", flush=True)
rc, out = run("grep -iE 'gfx1010|rocm version|magma|error|fatal' ~/torch-configure-probe.log 2>/dev/null | head -30; echo ---; grep -c . ~/torch-configure-probe.log 2>/dev/null", cap=2500)
results["grep_rc"] = rc

print("PROGRESS label=l1p3s4 done=4 total=6 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -iE 'general protection' | tail -2", cap=600)

print(f"L1P3S4 RESULTS {json.dumps(results)[:600]}", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -12", cap=600)
print("VERDICT L1-P3-S4 configure probe only - see CMAKE_RC and log grep above for whether gfx1010 configure passes against ROCm 7.2.4. No compile started, no GPU test run.", flush=True)
print("PROGRESS label=done done=6 total=6 value=l1p3s4-complete", flush=True)
