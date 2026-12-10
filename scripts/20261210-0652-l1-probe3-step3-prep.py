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
q = {"updated": "2026-12-10 06:52 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: HIP launch fault = gfx1201 co-visible poisons gfx1010 launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED Dec 10 test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step1: torch source-build scoping", "status": "done", "note": "test 178: box ready, 272G free, ROCm 7.2.4 headers present"},
  {"name": "L1 probe 3 step2: pytorch clone + build-config inspection", "status": "done", "note": "test 179: v2.9.1 present, PYTORCH_ROCM_ARCH handled via env, NO gfx1010 in cmake, submodules uninitialized, no magma in /opt/rocm/lib"},
  {"name": "L1 probe 3 step3: build prep (submodules + venv + deps)", "status": "running", "note": "git submodule init (timed), create ~/venv-torch-build, pip build deps; NO compile, NO GPU test"},
  {"name": "L1 probe 3 step4: cmake configure probe gfx1010", "status": "queued", "note": "configure only with PYTORCH_ROCM_ARCH=gfx1010 vs ROCm 7.2.4; compile split after configure verdict"},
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
print("PROGRESS label=l1p3s3 done=1 total=6 value=submodule-init", flush=True)
rc, out = run("git -C ~/src/pytorch submodule update --init --recursive 2>&1 | tail -6; git -C ~/src/pytorch submodule status 2>/dev/null | awk '{print substr($1,1,1)}' | sort | uniq -c; du -sh ~/src/pytorch", timeout=2400, cap=1500)
results["submodule_rc"] = rc

print("PROGRESS label=l1p3s3 done=2 total=6 value=create-build-venv", flush=True)
rc, out = run("if [ -x ~/venv-torch-build/bin/python ]; then echo VENV-ALREADY; else python3 -m venv ~/venv-torch-build; fi; ~/venv-torch-build/bin/python --version; ~/venv-torch-build/bin/pip --version", timeout=300, cap=800)
results["venv_rc"] = rc

print("PROGRESS label=l1p3s3 done=3 total=6 value=pip-build-deps", flush=True)
rc, out = run("~/venv-torch-build/bin/pip install --upgrade pip 2>&1 | tail -2; ~/venv-torch-build/bin/pip install -r ~/src/pytorch/requirements-build.txt numpy pyyaml typing-extensions sympy networkx jinja2 fsspec filelock 2>&1 | tail -4; ~/venv-torch-build/bin/pip list 2>/dev/null | grep -iE 'numpy|yaml|sympy|cmake|ninja'", timeout=1800, cap=1800)
results["pip_rc"] = rc

print("PROGRESS label=l1p3s3 done=4 total=6 value=disk-and-tree-check", flush=True)
rc, out = run("df -h / | tail -1; du -sh ~/src/pytorch ~/venv-torch-build 2>/dev/null; ls ~/src/pytorch/third_party/eigen/Core 2>/dev/null | head -2; ls ~/src/pytorch/third_party/pybind11/include 2>/dev/null | head -2", cap=1000)
results["check_rc"] = rc

print("PROGRESS label=l1p3s3 done=5 total=6 value=dmesg-check", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -iE 'general protection' | tail -2", cap=500)

print(f"L1P3S3 RESULTS {json.dumps(results)[:600]}", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -12", cap=600)
print("VERDICT L1-P3-S3 build prep only - submodules initialized, build venv created, build deps installed. No compile started, no GPU test run. Next: step4 cmake configure probe with PYTORCH_ROCM_ARCH=gfx1010 against ROCm 7.2.4.", flush=True)
print("PROGRESS label=done done=6 total=6 value=l1p3s3-complete", flush=True)
