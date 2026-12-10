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

print("PROGRESS label=queue done=0 total=6 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 10:56 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build", "status": "blocked", "note": "BLOCKED-WITH-REASON tests 91-92; retry as L2R queued (Cory go Dec 10 ~10:40)"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 torch probes for gfx1010 (probe 3 source build)", "status": "done", "note": "PARTIAL PASS test 217: import + non-BLAS compute verified; torch matmul BLOCKED-WITH-REASON (rocBLAS launch path)"},
  {"name": "L3 library re-verification on Linux", "status": "done", "note": "CLOSED tests 218-221: INT8/INT4/fused-attention re-verified hand-HIP exact under HVD=1; catalog #2 BF16 blocked-with-reason (test 217)"},
  {"name": "F1-F18 GitHub package refresh / audits", "status": "done", "note": "F1-F18 done; F-series loop SUSPENDED per Cory priority override Dec 10 ~10:40 (Torch and llama first); package v0.1.0-draft, scripts 250/250, nothing posted"},
  {"name": "T1 torch matmul via our own GEMM (custom op)", "status": "running", "note": "step2 DONE test 224: libt1gemm.so built, torch ctypes 256^3 verify maxerr 0.0 bad=0; step3 running: Python-level t1_matmul substitution, verify+time 1024^3 and 4096^3 vs CPU + float64 anchor"},
  {"name": "L2R llama.cpp Linux build retry (HVD=1 isolation)", "status": "queued", "note": "after T1: canary under HVD=1, HIP build gfx1010, llama-bench proof with available GGUF"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written T1 step3 running, L2R next", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/hipcc --version 2>/dev/null | head -3", cap=900)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -25", cap=900)
run("ls -la ~/t1-gemm/libt1gemm.so", cap=400)

results = {}
print("PROGRESS label=probe done=1 total=6 value=write-step3-probe", flush=True)
probe = os.path.join(WORK, "step3_probe.py")
with open(probe, "w") as f:
    f.write(
"import ctypes, json, statistics, time\n"
"import torch\n"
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
"for SZ, REPS in ((1024, 20), (4096, 10)):\n"
"    torch.manual_seed(2000 + SZ)\n"
"    a_cpu = torch.randn(SZ, SZ); b_cpu = torch.randn(SZ, SZ)\n"
"    a = a_cpu.cuda(); b = b_cpu.cuda()\n"
"    c = t1_matmul(a, b); src = lib.t1_sync()\n"
"    ref = a_cpu @ b_cpu\n"
"    err = (c.cpu() - ref).abs()\n"
"    maxerr = float(err.max()); bad = int((err > 0.05).sum())\n"
"    print('VERIFY', SZ, 'SYNC_RC', src, 'MAXERR', maxerr, 'BAD@0.05', bad)\n"
"    anchor = (a_cpu.double()[:512, :512] @ b_cpu.double()[:512, :512])\n"
"    aerr = float((c.cpu()[:512, :512].double() - anchor).abs().max())\n"
"    print('ANCHOR512', SZ, 'OURS_MAXERR', aerr)\n"
"    times = []\n"
"    for i in range(REPS):\n"
"        t0 = time.perf_counter(); c2 = t1_matmul(a, b); lib.t1_sync(); times.append(time.perf_counter() - t0)\n"
"    med = statistics.median(times); gflops = 2.0 * SZ**3 / med / 1e9\n"
"    print('TIMING', SZ, 'MEDIAN_S', round(med, 5), 'GFLOPS', round(gflops, 1), 'REPS', REPS)\n"
"    out[str(SZ)] = {'maxerr': maxerr, 'bad': bad, 'sync_rc': src, 'anchor512': aerr, 'median_s': med, 'gflops': gflops}\n"
"ok = 1 if all(v['bad'] == 0 and v['sync_rc'] == 0 for v in out.values()) else 0\n"
"print('T1S3PY RESULTS ' + json.dumps({'sizes': out, 'ok': ok}))\n"
"print('T1_MATMUL_OK' if ok else 'T1_MATMUL_NOT_OK')\n")

print("PROGRESS label=verify1024 done=2 total=6 value=verify-time-1024", flush=True)
print("PROGRESS label=verify4096 done=3 total=6 value=verify-time-4096", flush=True)
rc2, out2 = run("timeout 600 ~/venv-torch-build/bin/python %s" % probe, timeout=660, cap=3000,
                env_extra={"PYTHONPATH": os.path.join(HOME, "src/pytorch"), "HIP_VISIBLE_DEVICES": "1"})
results["matmul_ok"] = 1 if "T1_MATMUL_OK" in out2 else 0
for line in out2.splitlines():
    if "T1S3PY RESULTS" in line:
        try:
            results.update(json.loads(line.split("T1S3PY RESULTS ", 1)[1]))
        except Exception:
            pass

print("PROGRESS label=wrapup done=5 total=6 value=disk-dmesg", flush=True)
run("df -h ~ | tail -1; free -g | head -2; sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", cap=700)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=700)

print("PROGRESS label=done done=6 total=6 value=step3-complete", flush=True)
print("T1S3 RESULTS " + json.dumps(results), flush=True)
print("VERDICT T1-STEP3 " + ("PASS: Python-level t1_matmul (substitution for torch.matmul) verified vs CPU at 1024^3 and 4096^3 (bad=0 @0.05) and timed, float64 anchor reported" if results.get("matmul_ok") else "DID NOT PASS - see VERIFY/TIMING lines above"), flush=True)
