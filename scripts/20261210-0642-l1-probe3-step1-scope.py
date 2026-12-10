import json, os, subprocess

HOME = os.path.expanduser("~")

def run(cmd, timeout=120, cap=2500, env_extra=None):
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
q = {"updated": "2026-12-10 06:42 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: HIP launch fault = gfx1201 co-visible poisons gfx1010 launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED Dec 10 test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144 vs 9070 XT rocBLAS reference, catalog 244 entries"},
  {"name": "L1 probe 3 step1: torch source-build scoping", "status": "running", "note": "inventory only: disk/tools/clones/venvs for a PYTORCH_ROCM_ARCH=gfx1010 source build against ROCm 7.2.4; no build, no GPU test"},
  {"name": "L1 probe 3: torch source build gfx1010", "status": "queued", "note": "split across jobs; all GPU tests as timed subprocesses under HVD=1"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": "reshapes on L1 outcome"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:|Marketing' | head -12", cap=1200)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=700)

results = {}
print("PROGRESS label=l1p3s1 done=1 total=6 value=disk-ram-cpu", flush=True)
rc, out = run("df -h ~ /tmp | head -5; echo ---; free -g | head -2; echo ---; nproc; echo ---; du -sh ~/src 2>/dev/null; ls ~/src 2>/dev/null", cap=1200)
results["disk_probe_rc"] = rc

print("PROGRESS label=l1p3s1 done=2 total=6 value=existing-clones-venvs", flush=True)
rc, out = run("ls -d ~/src/pytorch ~/pytorch ~/torch-src 2>/dev/null; echo ---VENVS---; ls -d ~/venv* ~/tensile-venv 2>/dev/null; echo ---HOME-DIRS---; ls ~ | head -30", cap=1500)
results["clone_probe_rc"] = rc

print("PROGRESS label=l1p3s1 done=3 total=6 value=build-tools", flush=True)
rc, out = run("which gcc g++ cmake ninja git hipcc 2>/dev/null; gcc --version 2>/dev/null | head -1; cmake --version 2>/dev/null | head -1; ninja --version 2>/dev/null; git --version 2>/dev/null; /opt/rocm/bin/hipcc --version 2>/dev/null | head -3", cap=1500)
results["tools_rc"] = rc

print("PROGRESS label=l1p3s1 done=4 total=6 value=rocm-libs-headers", flush=True)
rc, out = run("ls /opt/rocm/include | head -20; echo ---; ls /opt/rocm/lib | grep -iE 'rocblas|hipblas|miopen|rccl' | head -10; echo ---PY---; python3 -c 'import sys; print(sys.version)'; pip3 --version 2>/dev/null; which uv python3.11 python3.12 2>/dev/null", cap=1800)
results["rocm_probe_rc"] = rc

print("PROGRESS label=l1p3s1 done=5 total=6 value=dmesg-check", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -iE 'general protection' | tail -2", cap=500)

print(f"L1P3S1 RESULTS {json.dumps(results)[:600]}", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -12", cap=600)
print("VERDICT L1-P3-S1 scoping only - inventory for the torch gfx1010 source build (disk/tools/clones/venvs/ROCm headers). No build started, no GPU test run. Next step is planned from this inventory.", flush=True)
print("PROGRESS label=done done=6 total=6 value=l1p3s1-complete", flush=True)
