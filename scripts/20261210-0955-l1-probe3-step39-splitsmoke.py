#!/usr/bin/env python3
"""L1 probe 3 step39: SPLIT SMOKE after step38 (test 215).
Step38: randn on gfx1010 OK (mean 0.00160 std 1.00048), then the
256 matmul aborted on stock rocBLAS: 'Cannot read
/opt/rocm-7.2.4/lib/rocblas/library/TensileLibrary.dat: Illegal
seek for GPU arch : gfx1010' (core dump) - the known test-98 wall,
not a torch fault. This job splits the question:
 Arm A: non-BLAS GPU ops (add/mul/relu/sum/exp) verified vs CPU.
 Arm B: matmul 256 stock rocBLAS (control, expect abort).
 Arm C: matmul 256 with ROCBLAS_TENSILE_LIBPATH at our generated
        msgpack library (located first; skipped if no .dat).
Each arm is its OWN timed subprocess (300 s) under HVD=1, so an
abort in one arm cannot kill the others. rocm-smi start/end.
NOTE: no %-formatting anywhere."""
import json, os, subprocess

HOME = os.path.expanduser("~")
R = {}

def run(cmd, timeout=360, cap=1500):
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

print("PROGRESS label=queue done=0 total=9 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 09:55 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step38: first GPU smoke", "status": "done", "note": "test 215: randn OK on gfx1010; matmul aborted on stock rocBLAS missing gfx1010 TensileLibrary.dat"},
  {"name": "L1 probe 3 step39: split smoke (non-BLAS vs matmul arms)", "status": "running", "note": "arm A non-BLAS verify, arm B matmul stock control, arm C matmul with generated Tensile libpath"},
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

print("PROGRESS label=l1p3s39 done=1 total=9 value=locate-generated-tensile", flush=True)
rc, out = run("ls -la ~/tensile-gfx1010-trial/ 2>/dev/null | head -20; find ~/tensile-gfx1010-trial -name 'TensileLibrary.dat' 2>/dev/null | head -5; find ~/tensile-gfx1010-trial -name 'TensileLibrary.yaml' 2>/dev/null | head -5", cap=900)
R["locate_rc"] = rc

print("PROGRESS label=l1p3s39 done=2 total=9 value=write-probes", flush=True)
common = [
 "import sys, time",
 "import torch",
 "print('import ok ' + str(torch.__version__), flush=True)",
]
armA = common + [
 "x = torch.randn(1024, 1024)",
 "y = torch.randn(1024, 1024)",
 "xg = x.cuda(); yg = y.cuda()",
 "s = (xg + yg).cpu(); e1 = float((s - (x + y)).abs().max())",
 "m = (xg * yg).relu().cpu(); e2 = float((m - (x * y).relu()).abs().max())",
 "sm = float(xg.sum().cpu()); e3 = abs(sm - float(x.sum()))",
 "ex = xg.exp().cpu(); e4 = float((ex - x.exp()).abs().max())",
 "torch.cuda.synchronize()",
 "print('ARMA_OK add_err=' + format(e1, '.6f') + ' relu_mul_err=' + format(e2, '.6f') + ' sum_err=' + format(e3, '.4f') + ' exp_err=' + format(e4, '.6f'), flush=True)",
]
armB = common + [
 "x = torch.randn(256, 256); y = torch.randn(256, 256)",
 "ref = x @ y",
 "out = x.cuda() @ y.cuda()",
 "torch.cuda.synchronize()",
 "err = float((out.cpu() - ref).abs().max())",
 "print('ARMB_OK matmul256 maxerr=' + format(err, '.6f'), flush=True)",
]
for name, lines in [("armA", armA), ("armB", armB)]:
    p = os.path.join(HOME, "torch_smoke_" + name + ".py")
    with open(p, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("probe written: " + p, flush=True)
R["probes_written"] = 1

base = "cd " + SRC + " && HIP_VISIBLE_DEVICES=1 PYTHONPATH=" + SRC + " timeout 300 " + PY + " "
print("PROGRESS label=l1p3s39 done=3 total=9 value=armA-nonblas", flush=True)
rc, out = run(base + os.path.join(HOME, "torch_smoke_armA.py") + " 2>&1 | tail -20; echo ARMA_PIPE_DONE", cap=1200)
R["armA_ok"] = 1 if "ARMA_OK" in out else 0

print("PROGRESS label=l1p3s39 done=4 total=9 value=armB-matmul-stock", flush=True)
rc, out = run(base + os.path.join(HOME, "torch_smoke_armB.py") + " 2>&1 | tail -20; echo ARMB_PIPE_DONE", cap=1200)
R["armB_ok"] = 1 if "ARMB_OK" in out else 0
R["armB_rocblas_wall"] = 1 if "gfx1010" in out and "TensileLibrary" in out else 0

print("PROGRESS label=l1p3s39 done=5 total=9 value=armC-matmul-generated-lib", flush=True)
# find the .dat dir inside the job so the env var is exact
rc, out = run("find ~/tensile-gfx1010-trial -name 'TensileLibrary.dat' 2>/dev/null | head -1", cap=300)
datpath = out.strip().splitlines()[0].strip() if out.strip() else ""
R["dat_found"] = 1 if datpath else 0
if datpath:
    libdir = os.path.dirname(datpath)
    parent = os.path.dirname(libdir)
    for tag, lp in [("gfx1010dir", libdir), ("librarydir", parent)]:
        cmd = ("cd " + SRC + " && HIP_VISIBLE_DEVICES=1 PYTHONPATH=" + SRC +
               " ROCBLAS_TENSILE_LIBPATH=" + lp + " timeout 300 " + PY + " " +
               os.path.join(HOME, "torch_smoke_armB.py") + " 2>&1 | tail -20; echo ARMC_PIPE_DONE")
        print("armC variant " + tag + " libpath=" + lp, flush=True)
        rc2, out2 = run(cmd, cap=1200)
        if "ARMB_OK" in out2:
            R["armC_ok"] = 1
            break
    else:
        R["armC_ok"] = 0
else:
    print("armC SKIPPED: no TensileLibrary.dat found under ~/tensile-gfx1010-trial", flush=True)
    R["armC_ok"] = 0

print("PROGRESS label=l1p3s39 done=7 total=9 value=rocm-smi-end", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=600)
print("PROGRESS label=l1p3s39 done=8 total=9 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ciE 'general protection'; true", cap=300)
print("L1P3S39 RESULTS " + json.dumps(R), flush=True)
print("VERDICT L1-P3-S39 split smoke - ARMA_OK / ARMB / ARMC outcomes are in the arm lines above.", flush=True)
print("PROGRESS label=done done=9 total=9 value=l1p3s39-complete", flush=True)
