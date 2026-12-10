#!/usr/bin/env python3
"""L1 probe 3 step38: FIRST GPU SMOKE for the from-source torch build.
Step37 (test 214): IMPORT_PROBE_OK - torch 2.9.1a0+gitd38164a,
HIP 7.2.53211, device_count 1 under HIP_VISIBLE_DEVICES=1,
device 0 = AMD Radeon RX 5700 XT. This job runs the first actual
GPU work: a probe script (written by this job to
~/torch_gpu_smoke.py) executed as a TIMED subprocess (timeout
300 s, hang-prevention rule: a hang is a HVD verdict, the job
continues). Probe steps, each printed unbuffered: import, device
props, randn 1024x1024 on cuda + sync + stats, 256x256 matmul
verified vs CPU (maxerr), 20x 1024^3 matmul timing (GFLOPS).
rocm-smi clock+power at start and end. NO other GPU work.
NOTE: no %-formatting anywhere."""
import json, os, subprocess

HOME = os.path.expanduser("~")
R = {}

def run(cmd, timeout=300, cap=1400):
    print("$ " + cmd[:220], flush=True)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        out = (r.stdout + r.stderr).strip()
        print(out[-cap:] if out else "(no output)", flush=True)
        print("rc=" + str(r.returncode), flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print("TIMEOUT after " + str(timeout) + "s", flush=True)
        return -999, ""

print("PROGRESS label=queue done=0 total=8 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 09:48 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step37: torch_shm_manager hunt + import re-probe", "status": "done", "note": "test 214: IMPORT_PROBE_OK - torch 2.9.1a0 sees the 5700 XT under HVD=1"},
  {"name": "L1 probe 3 step38: first GPU smoke (randn + matmul, timed subprocess)", "status": "running", "note": "first GPU kernels from the from-source torch build on gfx1010, HVD=1"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": "reshapes on L1 outcome"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; ~/venv-torch-build/bin/python --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:' | head -6", cap=800)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=600)

SRC = os.path.join(HOME, "src/pytorch")
PY = os.path.join(HOME, "venv-torch-build/bin/python")

print("PROGRESS label=l1p3s38 done=1 total=8 value=write-smoke-probe", flush=True)
probe_src = "\n".join([
 "import sys, time",
 "import torch",
 "print('STEP1 import ok version ' + str(torch.__version__) + ' hip ' + str(torch.version.hip), flush=True)",
 "print('STEP2 available ' + str(torch.cuda.is_available()) + ' count ' + str(torch.cuda.device_count()), flush=True)",
 "p = torch.cuda.get_device_properties(0)",
 "print('STEP2b device ' + str(p.name) + ' gcn ' + str(getattr(p, 'gcnArchName', 'n/a')), flush=True)",
 "a = torch.randn(1024, 1024, device='cuda')",
 "torch.cuda.synchronize()",
 "print('STEP3 randn ok mean ' + format(float(a.mean()), '.5f') + ' std ' + format(float(a.std()), '.5f'), flush=True)",
 "x = torch.randn(256, 256)",
 "y = torch.randn(256, 256)",
 "ref = x @ y",
 "xg = x.cuda(); yg = y.cuda()",
 "out = xg @ yg",
 "torch.cuda.synchronize()",
 "err = float((out.cpu() - ref).abs().max())",
 "print('STEP4 matmul256 maxerr ' + format(err, '.6f'), flush=True)",
 "big1 = torch.randn(1024, 1024, device='cuda')",
 "big2 = torch.randn(1024, 1024, device='cuda')",
 "for _ in range(3):",
 "    _ = big1 @ big2",
 "torch.cuda.synchronize()",
 "t0 = time.time()",
 "for _ in range(20):",
 "    _ = big1 @ big2",
 "torch.cuda.synchronize()",
 "dt = time.time() - t0",
 "gflops = 20 * 2 * 1024 ** 3 / dt / 1e9",
 "print('STEP5 matmul1024 x20 seconds ' + format(dt, '.3f') + ' gflops ' + format(gflops, '.1f'), flush=True)",
 "print('SMOKE_OK maxerr=' + format(err, '.6f'), flush=True)",
])
probe_path = os.path.join(HOME, "torch_gpu_smoke.py")
with open(probe_path, "w") as f:
    f.write(probe_src + "\n")
print("probe written: " + probe_path, flush=True)
R["probe_written"] = 1

print("PROGRESS label=l1p3s38 done=2 total=8 value=gpu-smoke-timed-subprocess", flush=True)
rc, out = run("cd " + SRC + " && HIP_VISIBLE_DEVICES=1 PYTHONPATH=" + SRC + " timeout 300 " + PY + " " + probe_path + " 2>&1 | tail -30; echo SMOKE_PIPE_DONE", timeout=360, cap=1800)
R["smoke_rc"] = rc
R["smoke_ok"] = 1 if "SMOKE_OK" in out else 0
R["smoke_timeout"] = 1 if rc == -999 else 0

print("PROGRESS label=l1p3s38 done=4 total=8 value=rocm-smi-end", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=600)

print("PROGRESS label=l1p3s38 done=5 total=8 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ciE 'general protection'; true", cap=300)

print("PROGRESS label=l1p3s38 done=6 total=8 value=wrap-up", flush=True)
print("L1P3S38 RESULTS " + json.dumps(R), flush=True)
print("VERDICT L1-P3-S38 first GPU smoke - randn/matmul outcomes, maxerr and GFLOPS are in the STEP lines above.", flush=True)
print("PROGRESS label=done done=8 total=8 value=l1p3s38-complete", flush=True)
