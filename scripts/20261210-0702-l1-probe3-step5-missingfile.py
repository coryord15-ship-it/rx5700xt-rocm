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
q = {"updated": "2026-12-10 07:02 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: HIP launch fault = gfx1201 co-visible poisons gfx1010 launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED Dec 10 test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step1: torch source-build scoping", "status": "done", "note": "test 178: box ready, 272G free, ROCm 7.2.4 headers present"},
  {"name": "L1 probe 3 step2: pytorch clone + build-config inspection", "status": "done", "note": "test 179: v2.9.1 present, PYTORCH_ROCM_ARCH via env, submodules uninitialized, no magma"},
  {"name": "L1 probe 3 step3: build prep (submodules + venv + deps)", "status": "done", "note": "test 180: submodules initialized (tree 6.3G), venv-torch-build created, build deps installed, all rc=0"},
  {"name": "L1 probe 3 step4: cmake configure probe gfx1010", "status": "done", "note": "test 181: arch ACCEPTED (gfx1010), configure CMAKE_RC=1 on missing c10/hip/impl/hip_cmake_macros.h.in; magma missing non-fatal"},
  {"name": "L1 probe 3 step5: missing hip_cmake_macros.h.in diagnosis", "status": "running", "note": "git tree / find / grep / CMakeLists inspection ONLY; NO compile, NO GPU test"},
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
print("PROGRESS label=l1p3s5 done=1 total=6 value=impl-dir-listing", flush=True)
rc, out = run("ls -la ~/src/pytorch/c10/hip/ 2>&1 | head -20; echo ---IMPL---; ls -la ~/src/pytorch/c10/hip/impl/ 2>&1 | head -30", cap=1800)
results["impl_ls_rc"] = rc

print("PROGRESS label=l1p3s5 done=2 total=6 value=git-tree-check", flush=True)
rc, out = run("git -C ~/src/pytorch log --oneline -1; git -C ~/src/pytorch ls-files c10/hip/ | head -30; echo ---CATFILE---; git -C ~/src/pytorch cat-file -e HEAD:c10/hip/impl/hip_cmake_macros.h.in && echo IN-GIT-TREE || echo NOT-IN-GIT-TREE; echo ---STATUS---; git -C ~/src/pytorch status --porcelain | head -15", cap=2200)
results["git_rc"] = rc

print("PROGRESS label=l1p3s5 done=3 total=6 value=find-and-grep", flush=True)
rc, out = run("find ~/src/pytorch -name 'hip_cmake_macros*' 2>/dev/null; echo ---GREP---; grep -rn 'hip_cmake_macros' ~/src/pytorch/c10 ~/src/pytorch/cmake ~/src/pytorch/CMakeLists.txt 2>/dev/null | head -15", cap=2000)
results["find_rc"] = rc

print("PROGRESS label=l1p3s5 done=4 total=6 value=cmakelists-read", flush=True)
rc, out = run("sed -n '1,70p' ~/src/pytorch/c10/hip/CMakeLists.txt", cap=2800)
results["cmakelists_rc"] = rc

print("PROGRESS label=l1p3s5 done=5 total=6 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -iE 'general protection' | tail -2", cap=600)

print(f"L1P3S5 RESULTS {json.dumps(results)[:600]}", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -12", cap=600)
print("VERDICT L1-P3-S5 diagnosis only - see git-tree / find / CMakeLists results above for where hip_cmake_macros.h.in should come from. No compile started, no GPU test run.", flush=True)
print("PROGRESS label=done done=6 total=6 value=l1p3s5-complete", flush=True)
