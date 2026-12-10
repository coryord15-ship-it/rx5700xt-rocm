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
q = {"updated": "2026-12-10 10:57 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build", "status": "blocked", "note": "BLOCKED-WITH-REASON tests 91-92; retry as L2R queued (Cory go Dec 10 ~10:40)"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 torch probes for gfx1010 (probe 3 source build)", "status": "done", "note": "PARTIAL PASS test 217: import + non-BLAS compute verified; torch matmul BLOCKED-WITH-REASON (rocBLAS launch path)"},
  {"name": "L3 library re-verification on Linux", "status": "done", "note": "CLOSED tests 218-221: INT8/INT4/fused-attention re-verified hand-HIP exact under HVD=1; catalog #2 BF16 blocked-with-reason (test 217)"},
  {"name": "F1-F18 GitHub package refresh / audits", "status": "done", "note": "F1-F18 done; F-series loop SUSPENDED per Cory priority override Dec 10 ~10:40 (Torch and llama first); package v0.1.0-draft, scripts 250/250, nothing posted"},
  {"name": "T1 torch matmul via our own GEMM (custom op)", "status": "running", "note": "step4 DONE test 226: corrected anchor PASS (maxerr 0.000248); Linear failed rc=1001 - kernel needs M%128==0, batch was 64; step5 running: padded-M wrapper Linear proof (64 padded + 128 direct)"},
  {"name": "L2R llama.cpp Linux build retry (HVD=1 isolation)", "status": "queued", "note": "after T1: canary under HVD=1, HIP build gfx1010, llama-bench proof with available GGUF"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written T1 step5 running, L2R next", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/hipcc --version 2>/dev/null | head -3", cap=900)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -25", cap=900)
run("ls -la ~/t1-gemm/libt1gemm.so", cap=400)

results = {}
print("PROGRESS label=probe done=1 total=5 value=write-step5-probe", flush=True)
probe = os.path.join(WORK, "step5_probe.py")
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
"    assert N % 128 == 0, 'N must be a multiple of 128 for this kernel'\n"
"    Mp = ((M + 127) // 128) * 128\n"
"    if Mp != M:\n"
"        ap = torch.zeros(Mp, K, device=a.device, dtype=torch.float32)\n"
"        ap[:M, :] = a\n"
"        a = ap\n"
"    c = torch.empty(Mp, N, device=a.device, dtype=torch.float32)\n"
"    rc = lib.t1_gemm(a.data_ptr(), b.data_ptr(), c.data_ptr(), Mp, N, K)\n"
"    if rc != 0: raise RuntimeError('t1_gemm rc=%d' % rc)\n"
"    return c[:M, :]\n"
"out = {}\n"
"torch.manual_seed(4100)\n"
"lin = nn.Linear(1024, 1024, bias=True)\n"
"w = lin.weight.detach().cuda(); bias = lin.bias.detach().cuda()\n"
"wt = w.t().contiguous()\n"
"for batch in (64, 128):\n"
"    torch.manual_seed(5000 + batch)\n"
"    x_cpu = torch.randn(batch, 1024)\n"
"    ref = lin(x_cpu)\n"
"    x = x_cpu.cuda()\n"
"    y = t1_matmul(x, wt) + bias\n"
"    src = lib.t1_sync()\n"
"    err = (y.cpu() - ref).abs()\n"
"    lmax = float(err.max()); lbad = int((err > 0.05).sum())\n"
"    print('LINEAR batch=%d SYNC_RC' % batch, src, 'MAXERR', lmax, 'BAD@0.05', lbad)\n"
"    out['linear%d_maxerr' % batch] = lmax; out['linear%d_bad' % batch] = lbad; out['linear%d_sync_rc' % batch] = src\n"
"ok = 1 if (out.get('linear64_bad') == 0 and out.get('linear128_bad') == 0 and out.get('linear64_sync_rc') == 0 and out.get('linear128_sync_rc') == 0) else 0\n"
"out['ok'] = ok\n"
"print('T1S5PY RESULTS ' + json.dumps(out))\n"
"print('T1_LINEAR_OK' if ok else 'T1_LINEAR_NOT_OK')\n")

print("PROGRESS label=linear done=2 total=5 value=linear-padded-proof-300s-subprocess", flush=True)
rc2, out2 = run("timeout 300 ~/venv-torch-build/bin/python %s" % probe, timeout=360, cap=3000,
                env_extra={"PYTHONPATH": os.path.join(HOME, "src/pytorch"), "HIP_VISIBLE_DEVICES": "1"})
results["linear_ok"] = 1 if "T1_LINEAR_OK" in out2 else 0
for line in out2.splitlines():
    if "T1S5PY RESULTS" in line:
        try:
            results.update(json.loads(line.split("T1S5PY RESULTS ", 1)[1]))
        except Exception:
            pass

print("PROGRESS label=wrapup done=4 total=5 value=disk-dmesg", flush=True)
run("df -h ~ | tail -1; free -g | head -2; sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", cap=700)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=700)

print("PROGRESS label=done done=5 total=5 value=step5-complete", flush=True)
print("T1S5 RESULTS " + json.dumps(results), flush=True)
print("VERDICT T1-STEP5 " + ("PASS: nn.Linear forward on the 5700 XT computed with the padded-M t1_matmul verified vs CPU nn.Linear at batch 64 (padded) and 128 (direct), bad=0 @0.05 - T1 SUCCESS GATE MET" if results.get("linear_ok") else "DID NOT PASS - see LINEAR lines above"), flush=True)
