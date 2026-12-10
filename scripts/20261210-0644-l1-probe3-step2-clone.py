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
q = {"updated": "2026-12-10 06:44 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: HIP launch fault = gfx1201 co-visible poisons gfx1010 launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED Dec 10 test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step1: torch source-build scoping", "status": "done", "note": "test 178: 272G free, 30G RAM, 24 cores, gcc 13.3/cmake 3.28/ninja, ROCm 7.2.4 headers present, NO pytorch clone yet"},
  {"name": "L1 probe 3 step2: pytorch clone + build-config inspection", "status": "running", "note": "shallow clone v2.9.1, grep ROCm arch/version handling, requirements survey; no compile, no GPU test"},
  {"name": "L1 probe 3: torch source build gfx1010", "status": "queued", "note": "split across jobs; all GPU tests as timed subprocesses under HVD=1"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": "reshapes on L1 outcome"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:|Marketing' | head -8", cap=1000)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -14", cap=600)

results = {}
print("PROGRESS label=l1p3s2 done=1 total=6 value=clone-pytorch-v2.9.1", flush=True)
rc, out = run("if [ -d ~/src/pytorch/.git ]; then echo ALREADY-PRESENT; git -C ~/src/pytorch describe --tags 2>/dev/null; else git clone --depth 1 --branch v2.9.1 https://github.com/pytorch/pytorch ~/src/pytorch 2>&1 | tail -3; fi; du -sh ~/src/pytorch 2>/dev/null; cat ~/src/pytorch/version.txt 2>/dev/null", timeout=900, cap=1200)
results["clone_rc"] = rc

print("PROGRESS label=l1p3s2 done=2 total=6 value=rocm-arch-handling", flush=True)
rc, out = run("grep -rn 'PYTORCH_ROCM_ARCH' ~/src/pytorch/cmake ~/src/pytorch/CMakeLists.txt 2>/dev/null | head -8; echo ---GFX---; grep -rln 'gfx1010' ~/src/pytorch/cmake ~/src/pytorch/aten/src/ATen/native/rocm* ~/src/pytorch/cmake/public 2>/dev/null | head -8; echo ---ROCMVER---; grep -rn 'ROCM_VERSION' ~/src/pytorch/cmake/public/LoadHIP.cmake 2>/dev/null | head -6", cap=2000)
results["arch_grep_rc"] = rc

print("PROGRESS label=l1p3s2 done=3 total=6 value=submodules-requirements", flush=True)
rc, out = run("git -C ~/src/pytorch submodule status 2>/dev/null | head -12; echo ---REQ---; head -30 ~/src/pytorch/requirements.txt 2>/dev/null; echo ---SETUP-ROCM---; grep -n 'USE_ROCM\\|ROCM_PATH' ~/src/pytorch/setup.py 2>/dev/null | head -8", cap=2200)
results["req_rc"] = rc

print("PROGRESS label=l1p3s2 done=4 total=6 value=magma-miopen-notes", flush=True)
rc, out = run("grep -rn 'build_magma\\|MAGMA' ~/src/pytorch/tools/setup_helpers/cmake.py 2>/dev/null | head -5; ls /opt/rocm/lib | grep -i magma; echo ---; ls ~/src/pytorch/third_party | head -20", cap=1500)
results["magma_rc"] = rc

print("PROGRESS label=l1p3s2 done=5 total=6 value=dmesg-check", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -iE 'general protection' | tail -2", cap=500)

print(f"L1P3S2 RESULTS {json.dumps(results)[:600]}", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -12", cap=600)
print("VERDICT L1-P3-S2 clone + build-config inspection only - pytorch v2.9.1 source present and its ROCm arch/version handling surveyed for a PYTORCH_ROCM_ARCH=gfx1010 build against ROCm 7.2.4. No compile started, no GPU test run. Next step planned from these findings.", flush=True)
print("PROGRESS label=done done=6 total=6 value=l1p3s2-complete", flush=True)
