#!/usr/bin/env python3
"""L1 probe 3 step40: remaining matmul routes + broader non-BLAS.
Step39 (test 216): arm A non-BLAS verified (add/relu-mul err 0,
sum 0.0002, exp 8e-06); arm B stock matmul = rocBLAS gfx1010
Tensile wall abort; arm C V5 msgpack libpath (both dirs) =
segfault (rocBLAS launch path, tests 109-112 family).
Not yet tried in the torch context:
 Arm D: matmul with ROCBLAS_TENSILE_LIBPATH at the V4 msgpack
        library (out-msgpack-v4/library/gfx1010).
 Arm E: matmul with TORCH_BLAS_PREFER_HIPBLASLT=1 (hipBLASLt path).
 Arm F: broader non-BLAS verify: softmax + mean/var vs CPU.
Each arm its OWN timed subprocess (300 s) under HVD=1.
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

print("PROGRESS label=queue done=0 total=8 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 09:58 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step39: split smoke", "status": "done", "note": "test 216: armA non-BLAS verified; armB stock rocBLAS wall; armC V5 libpath segfault"},
  {"name": "L1 probe 3 step40: remaining matmul routes + broader non-BLAS", "status": "running", "note": "arm D V4 libpath, arm E hipBLASLt pref, arm F softmax/mean/var verify"},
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

print("PROGRESS label=l1p3s40 done=1 total=8 value=write-probes", flush=True)
mm = [
 "import torch",
 "print('import ok ' + str(torch.__version__), flush=True)",
 "x = torch.randn(256, 256); y = torch.randn(256, 256)",
 "ref = x @ y",
 "out = x.cuda() @ y.cuda()",
 "torch.cuda.synchronize()",
 "err = float((out.cpu() - ref).abs().max())",
 "print('MM_OK matmul256 maxerr=' + format(err, '.6f'), flush=True)",
]
nb = [
 "import torch",
 "print('import ok ' + str(torch.__version__), flush=True)",
 "x = torch.randn(512, 512)",
 "xg = x.cuda()",
 "s = torch.softmax(xg, dim=1).cpu(); e1 = float((s - torch.softmax(x, dim=1)).abs().max())",
 "m = float(xg.mean().cpu()); e2 = abs(m - float(x.mean()))",
 "v = float(xg.var().cpu()); e3 = abs(v - float(x.var()))",
 "torch.cuda.synchronize()",
 "print('NB_OK softmax_err=' + format(e1, '.6f') + ' mean_err=' + format(e2, '.6f') + ' var_err=' + format(e3, '.6f'), flush=True)",
]
for name, lines in [("mm", mm), ("nb", nb)]:
    p = os.path.join(HOME, "torch_smoke_" + name + ".py")
    with open(p, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("probe written: " + p, flush=True)
R["probes_written"] = 1

base = "cd " + SRC + " && HIP_VISIBLE_DEVICES=1 PYTHONPATH=" + SRC + " timeout 300 " + PY + " "
mmp = os.path.join(HOME, "torch_smoke_mm.py")

print("PROGRESS label=l1p3s40 done=2 total=8 value=armD-v4-libpath", flush=True)
v4 = os.path.join(HOME, "tensile-gfx1010-trial/out-msgpack-v4/library/gfx1010")
rc, out = run("ls " + v4 + "/TensileLibrary.dat 2>/dev/null; echo V4CHECK", cap=300)
R["v4_dat"] = 1 if "TensileLibrary.dat" in out else 0
if R["v4_dat"]:
    rc, out = run(base.replace("timeout 300", "ROCBLAS_TENSILE_LIBPATH=" + v4 + " timeout 300") + mmp + " 2>&1 | tail -20; echo ARMD_PIPE_DONE", cap=1200)
    R["armD_ok"] = 1 if "MM_OK" in out else 0
    R["armD_segv"] = 1 if "Segmentation fault" in out else 0
else:
    R["armD_ok"] = 0; R["armD_segv"] = 0
    print("armD SKIPPED: no V4 .dat", flush=True)

print("PROGRESS label=l1p3s40 done=3 total=8 value=armE-hipblaslt", flush=True)
rc, out = run(base.replace("timeout 300", "TORCH_BLAS_PREFER_HIPBLASLT=1 timeout 300") + mmp + " 2>&1 | tail -20; echo ARME_PIPE_DONE", cap=1200)
R["armE_ok"] = 1 if "MM_OK" in out else 0
R["armE_wall"] = 1 if "gfx1010" in out else 0

print("PROGRESS label=l1p3s40 done=4 total=8 value=armF-nonblas2", flush=True)
rc, out = run(base + os.path.join(HOME, "torch_smoke_nb.py") + " 2>&1 | tail -20; echo ARMF_PIPE_DONE", cap=1200)
R["armF_ok"] = 1 if "NB_OK" in out else 0

print("PROGRESS label=l1p3s40 done=5 total=8 value=rocm-smi-end", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=600)
print("PROGRESS label=l1p3s40 done=6 total=8 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ciE 'general protection'; true", cap=300)
print("L1P3S40 RESULTS " + json.dumps(R), flush=True)
print("VERDICT L1-P3-S40 matmul routes - ARMD/ARME/ARMF outcomes are in the arm lines above.", flush=True)
print("PROGRESS label=done done=8 total=8 value=l1p3s40-complete", flush=True)
