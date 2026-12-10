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
q = {"updated": "2026-12-10 10:58 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build", "status": "blocked", "note": "BLOCKED-WITH-REASON tests 91-92; retry as L2R queued (Cory go Dec 10 ~10:40)"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 torch probes for gfx1010 (probe 3 source build)", "status": "done", "note": "PARTIAL PASS test 217: import + non-BLAS compute verified; torch matmul BLOCKED-WITH-REASON (rocBLAS launch path)"},
  {"name": "L3 library re-verification on Linux", "status": "done", "note": "CLOSED tests 218-221: INT8/INT4/fused-attention re-verified hand-HIP exact under HVD=1; catalog #2 BF16 blocked-with-reason (test 217)"},
  {"name": "F1-F18 GitHub package refresh / audits", "status": "done", "note": "F1-F18 done; F-series loop SUSPENDED per Cory priority override Dec 10 ~10:40 (Torch and llama first); package v0.1.0-draft, scripts 250/250, nothing posted"},
  {"name": "T1 torch matmul via our own GEMM (custom op)", "status": "running", "note": "step3 DONE test 225: t1_matmul verified vs CPU bad=0 at 1024^3 (3,390.0 GFLOPS) and 4096^3 (5,721.2 GFLOPS); anchor512 invalid (feeder slicing defect); step4 running: nn.Linear end-to-end proof + corrected full-K float64 anchor"},
  {"name": "L2R llama.cpp Linux build retry (HVD=1 isolation)", "status": "queued", "note": "after T1: canary under HVD=1, HIP build gfx1010, llama-bench proof with available GGUF"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written T1 step4 running, L2R next", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/hipcc --version 2>/dev/null | head -3", cap=900)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -25", cap=900)
run("ls -la ~/t1-gemm/libt1gemm.so", cap=400)

results = {}
print("PROGRESS label=probe done=1 total=5 value=write-step4-probe", flush=True)
probe = os.path.join(WORK, "step4_probe.py")
with open(probe, "w") as f:
    f.write(
"import ctypes, json\n"
"import torch\n"
"import torch.nn as nn\n"
"print('TORCH_VERSION', torch.__version__)\n"
"print('DEVICE', torch.cuda.get_device_name(0))\n"
"lib = ctypes.CDLL('/home/cory/t1-gemm/libt1gemm.so')\n"
"lib.t1_gemm.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]\n"
"lib.t1_gemm.restype = ctypes.c_int\n"
"lib.t1_sync.restype = ctypes.c_int\n"
"def t1_matmul(a, b):\n"
"    M, K = a.shape; K2, N = b.shape\n"
"    assert K == K2 and a.is_cuda and b.is_cuda and a.dtype == torch.float32 and b.dtype == torch.float32\n"
"    c = torch.empty(M, N, device=a.device, dtype=torch.float32)\n"
"    rc = lib.t1_gemm(a.data_ptr(), b.data_ptr(), c.data_ptr(), M, N, K)\n"
"    if rc != 0: raise RuntimeError('t1_gemm rc=%d' % rc)\n"
"    return c\n"
"out = {}\n"
"# corrected float64 anchor at 1024: rows/cols sliced, K kept FULL\n"
"torch.manual_seed(3024)\n"
"a_cpu = torch.randn(1024, 1024); b_cpu = torch.randn(1024, 1024)\n"
"a = a_cpu.cuda(); b = b_cpu.cuda()\n"
"c = t1_matmul(a, b); src = lib.t1_sync()\n"
"anchor = a_cpu.double()[:512, :] @ b_cpu.double()[:, :512]\n"
"aerr = float((c.cpu()[:512, :512].double() - anchor).abs().max())\n"
"print('ANCHOR_CORRECTED 1024 SYNC_RC', src, 'OURS_MAXERR', aerr)\n"
"out['anchor1024'] = aerr; out['anchor_sync_rc'] = src\n"
"# nn.Linear end-to-end: forward computed with t1_matmul for the matmul\n"
"torch.manual_seed(4100)\n"
"lin = nn.Linear(1024, 1024, bias=True)\n"
"x_cpu = torch.randn(64, 1024)\n"
"ref = lin(x_cpu)\n"
"x = x_cpu.cuda(); w = lin.weight.detach().cuda(); bias = lin.bias.detach().cuda()\n"
"y = t1_matmul(x, w.t().contiguous()) + bias\n"
"src2 = lib.t1_sync()\n"
"err = (y.cpu() - ref).abs()\n"
"lmax = float(err.max()); lbad = int((err > 0.05).sum())\n"
"print('LINEAR 64x1024->1024 SYNC_RC', src2, 'MAXERR', lmax, 'BAD@0.05', lbad)\n"
"out['linear_maxerr'] = lmax; out['linear_bad'] = lbad; out['linear_sync_rc'] = src2\n"
"ok = 1 if (lbad == 0 and src2 == 0 and src == 0 and aerr < 0.05) else 0\n"
"out['ok'] = ok\n"
"print('T1S4PY RESULTS ' + json.dumps(out))\n"
"print('T1_LINEAR_OK' if ok else 'T1_LINEAR_NOT_OK')\n")

print("PROGRESS label=linear done=2 total=5 value=linear-proof-300s-subprocess", flush=True)
rc2, out2 = run("timeout 300 ~/venv-torch-build/bin/python %s" % probe, timeout=360, cap=3000,
                env_extra={"PYTHONPATH": os.path.join(HOME, "src/pytorch"), "HIP_VISIBLE_DEVICES": "1"})
results["linear_ok"] = 1 if "T1_LINEAR_OK" in out2 else 0
for line in out2.splitlines():
    if "T1S4PY RESULTS" in line:
        try:
            results.update(json.loads(line.split("T1S4PY RESULTS ", 1)[1]))
        except Exception:
            pass

print("PROGRESS label=wrapup done=4 total=5 value=disk-dmesg", flush=True)
run("df -h ~ | tail -1; free -g | head -2; sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", cap=700)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=700)

print("PROGRESS label=done done=5 total=5 value=step4-complete", flush=True)
print("T1S4 RESULTS " + json.dumps(results), flush=True)
print("VERDICT T1-STEP4 " + ("PASS: nn.Linear forward on the 5700 XT computed with t1_matmul verified vs CPU nn.Linear (bad=0 @0.05), corrected full-K float64 anchor within FP32 scale - T1 SUCCESS GATE MET" if results.get("linear_ok") else "DID NOT PASS - see LINEAR/ANCHOR lines above"), flush=True)
