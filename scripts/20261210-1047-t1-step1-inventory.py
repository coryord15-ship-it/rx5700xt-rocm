import json, os, subprocess

HOME = os.path.expanduser("~")
WORK = os.path.join(HOME, "t1-gemm")
os.makedirs(WORK, exist_ok=True)

def run(cmd, timeout=120, cap=2500, env_extra=None):
    print("$", cmd[:200], flush=True)
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        out = (r.stdout + r.stderr).strip()
        print(out[:cap] if out else "(no output)", flush=True)
        print("rc=%d" % r.returncode, flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print("TIMEOUT after %ds (HANG verdict for this step; job continues)" % timeout, flush=True)
        return -999, ""

print("PROGRESS label=queue done=0 total=5 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 10:47 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build", "status": "blocked", "note": "BLOCKED-WITH-REASON tests 91-92; retry as L2R queued (Cory go Dec 10 ~10:40)"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 torch probes for gfx1010 (probe 3 source build)", "status": "done", "note": "PARTIAL PASS test 217: import + non-BLAS compute verified; torch matmul BLOCKED-WITH-REASON (rocBLAS launch path)"},
  {"name": "L3 library re-verification on Linux", "status": "done", "note": "CLOSED tests 218-221: INT8/INT4/fused-attention re-verified hand-HIP exact under HVD=1; catalog #2 BF16 blocked-with-reason (test 217)"},
  {"name": "F1-F18 GitHub package refresh / audits", "status": "done", "note": "F1-F18 done; F-series loop SUSPENDED per Cory priority override Dec 10 ~10:40 (Torch and llama first); package v0.1.0-draft, scripts 250/250, nothing posted"},
  {"name": "T1 torch matmul via our own GEMM (custom op)", "status": "running", "note": "step1 inventory: locate w128k24padA kernel source on box + confirm torch import (probe3 step37 route); no extension build yet"},
  {"name": "L2R llama.cpp Linux build retry (HVD=1 isolation)", "status": "queued", "note": "after T1: canary under HVD=1, HIP build gfx1010, llama-bench proof with available GGUF"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written T1 running, L2R next, F-series suspended", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; ls /opt/rocm/bin/hipcc 2>/dev/null; /opt/rocm/bin/hipcc --version 2>/dev/null | head -3", cap=900)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -25", cap=900)

results = {}

print("PROGRESS label=inventory done=1 total=5 value=locate-kernel-source", flush=True)
# Where did the L4/F1 jobs leave kernel sources on this box?
run("ls -la ~ | head -40; echo ---; ls -la ~/f1verify 2>/dev/null | head -30; echo ---; ls -d ~/capstone* ~/gemm* ~/l4* 2>/dev/null", cap=2200)
rc, out = run("grep -rl 'sgemm_padA' ~/f1verify ~/capstone* ~/gemm* ~/l4* 2>/dev/null | head -20", timeout=120, cap=1500)
results["padA_files"] = out.count("\n") + 1 if out and out != "(no output)" else 0
rc, out = run("grep -rl 'w128k24padA' ~ --include='*.py' --include='*.cpp' --include='*.hip' --include='*.txt' --include='*.md' 2>/dev/null | head -20", timeout=240, cap=1500)
results["w128_files"] = out.count("\n") + 1 if out and out != "(no output)" else 0
# The catalog on the box (written by L4/F1 jobs)
run("find ~ -maxdepth 3 -name '*catalog*' 2>/dev/null | head -10; echo ---; ls ~/f1verify/*.cpp ~/f1verify/*.hip 2>/dev/null | head", cap=1200)

print("PROGRESS label=inventory done=2 total=5 value=torch-tree-and-venv", flush=True)
run("ls ~/src/pytorch/torch/_C*.so ~/src/pytorch/torch/bin/ 2>/dev/null; ls ~/venv-torch-build/bin/python* 2>/dev/null; ~/venv-torch-build/bin/python --version 2>&1; ls ~/src/pytorch/torch/lib/*.so 2>/dev/null | head -14", cap=1800)
run("ls ~/src/pytorch/torch/include/torch/extension.h 2>/dev/null; ls /opt/rocm/include/hip/hip_runtime.h 2>/dev/null; which g++ gcc; g++ --version | head -1", cap=900)

print("PROGRESS label=torchimport done=3 total=5 value=timed-import-probe-hvd1", flush=True)
probe = os.path.join(WORK, "import_probe.py")
with open(probe, "w") as f:
    f.write("import sys\nprint('SYS_PATH0', sys.path[0])\nimport torch\nprint('TORCH_VERSION', torch.__version__)\nprint('HIP_VERSION', torch.version.hip)\nprint('CUDA_AVAILABLE', torch.cuda.is_available())\nprint('DEVICE_COUNT', torch.cuda.device_count())\nif torch.cuda.device_count():\n    print('DEVICE_NAME_0', torch.cuda.get_device_name(0))\n    print('DEVICE_PROPS', torch.cuda.get_device_properties(0))\nprint('IMPORT_PROBE_OK')\n")
rc, out = run("timeout 180 ~/venv-torch-build/bin/python %s" % probe, timeout=200, cap=1800,
              env_extra={"PYTHONPATH": os.path.join(HOME, "src/pytorch"), "HIP_VISIBLE_DEVICES": "1"})
results["import_ok"] = 1 if "IMPORT_PROBE_OK" in out else 0

print("PROGRESS label=wrapup done=4 total=5 value=disk-dmesg", flush=True)
run("df -h ~ | tail -1; free -g | head -2; sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", cap=700)

print("PROGRESS label=done done=5 total=5 value=inventory-complete", flush=True)
print("T1S1 RESULTS " + json.dumps(results), flush=True)
print("VERDICT T1-STEP1 INVENTORY COMPLETE (kernel-source locations + torch import state above; no extension built, no GPU kernel launched beyond enumeration)", flush=True)
