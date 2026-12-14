#!/usr/bin/env python3
"""HIP B5 carrierprobe: can the FP16-carrier route run INSIDE the T1 torch
process if the process's rocBLAS is resolved to our from-source build?
B3's wall: torch loads the STOCK rocBLAS (no gfx1010 Tensile data) and the
first carrier GEMM aborts. Design under test: LD_PRELOAD the from-source
librocblas into the venv python so every rocBLAS call in the process --
torch's and the lib's -- is serviced by the from-source build.
Probe (venv python subprocess, HIP_VISIBLE_DEVICES=1 masked view):
- import torch, name-assert the 5700, print /proc/self/maps rocblas lines
  BEFORE any carrier call and AFTER
- ctypes-load libb8x2_b5.so; carrier_create; tiny carrier_linear
  (M=64,K=64,N=4) vs a numpy FP64 anchor; tiny b8x2_linear on a host-encoded
  packed tensor vs the FP64 kernel anchor; a torch elementwise op
- print PASS/FAIL per check. 5700 only."""
import os, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
RB = f"{HOME}/rocblas-gfx1010-install"
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=300, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
hb("B5-carrierprobe start: preamble")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
rc, o = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d dev=$dev control=$(cat $d/power/control)\"; fi; done")
out("PWR " + o.strip().replace("\n", " | ")[:300])
rc, o = run(f"ls -la {RB}/lib/librocblas.so*")
out("RB LIBS " + o.strip().replace("\n", " | ")[:300])

PROBE = r'''
import ctypes, os, sys
import numpy as np
import torch
def maps(tag):
    hits = sorted({ln.split()[-1] for ln in open("/proc/self/maps") if "rocblas" in ln or "hipblas" in ln})
    print(f"MAPS {tag}: " + " | ".join(hits)[:400], flush=True)
print("TORCH", torch.__version__, flush=True)
name = torch.cuda.get_device_name(0)
print("DEVICE", name, flush=True)
assert "5700" in name, "ABORT: not the 5700"
maps("after-import")
lib = ctypes.CDLL("/home/user/hip-kernel/b5/libb8x2_b5.so")
lib.carrier_create.restype = ctypes.c_void_p
lib.carrier_linear.restype = ctypes.c_int
lib.carrier_linear.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                               ctypes.c_int, ctypes.c_int, ctypes.c_int]
lib.b8x2_linear.restype = ctypes.c_int
lib.b8x2_linear.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                            ctypes.c_int, ctypes.c_int, ctypes.c_int]
rng = np.random.default_rng(99)
M, K, N = 64, 64, 4
# --- carrier check ---
W = rng.standard_normal((M, K), dtype=np.float32).astype(np.float16)
X = rng.standard_normal((N, K), dtype=np.float32)
dW = torch.from_numpy(W).cuda(); dX = torch.from_numpy(X).cuda()
dY = torch.zeros((N, M), dtype=torch.float32, device="cuda")
hh = lib.carrier_create()
print("HANDLE", bool(hh), flush=True)
rc = lib.carrier_linear(hh, dW.data_ptr(), dX.data_ptr(), dY.data_ptr(), N, K, M)
torch.cuda.synchronize()
Y = dY.cpu().numpy().astype(np.float64)
anch = X.astype(np.float64) @ W.astype(np.float64).T
rel = np.abs(Y - anch).max() / np.abs(anch).max()
print(f"CARRIER rc={rc} rel={rel:.3e} {'PASS' if rc == 0 and rel < 5e-3 else 'FAIL'}", flush=True)
maps("after-carrier")
# --- ours check: host-encode a packed tensor (authkit math) ---
Wf = rng.standard_normal((M, K), dtype=np.float32)
nb = K // 32
Wb = Wf.reshape(M, nb, 32)
sc = (np.abs(Wb).max(axis=2) / 127.0).astype(np.float16)
scd = np.where(sc == 0, np.float16(1.0), sc)
codes = np.clip(np.rint(Wb / scd.astype(np.float32)[:, :, None]), -127, 127).astype(np.int8)
packed = np.zeros((M, nb, 34), dtype=np.uint8)
packed[:, :, 0:2] = sc.view(np.uint8).reshape(M, nb, 2)
packed[:, :, 2:] = codes.view(np.uint8)
dWp = torch.from_numpy(packed.copy()).cuda()
dY2 = torch.zeros((N, M), dtype=torch.float32, device="cuda")
rc = lib.b8x2_linear(dX.data_ptr(), dWp.data_ptr(), dY2.data_ptr(), N, K, M)
torch.cuda.synchronize()
Y2 = dY2.cpu().numpy().astype(np.float64)
Wdeq = (codes.astype(np.float64) * sc.astype(np.float64)[:, :, None]).reshape(M, K)
def q81_deq(x):
    n, k = x.shape; nbb = k // 32
    xb = x.reshape(n, nbb, 32); mx = np.abs(xb).max(axis=2)
    d = (mx / 127.0).astype(np.float16).astype(np.float64)
    dd = np.where(d == 0, 1.0, d)
    cd = np.clip(np.rint(xb / dd[:, :, None]), -127, 127)
    return (cd * d[:, :, None]).reshape(n, k)
anch2 = q81_deq(X.astype(np.float64)) @ Wdeq.T
rel2 = np.abs(Y2 - anch2).max() / np.abs(anch2).max()
print(f"OURS rc={rc} rel={rel2:.3e} {'PASS' if rc == 0 and rel2 < 1e-3 else 'FAIL'}", flush=True)
# --- torch elementwise sanity (no BLAS) ---
t = torch.softmax(torch.randn(128, device="cuda") * 3, dim=0).sum().item()
print(f"TORCH ELEMENTWISE ok sum={t:.4f}", flush=True)
maps("end")
print("PROBE DONE", flush=True)
'''
open("/tmp/b5_probe.py", "w").write(PROBE)
env = {"PYTHONPATH": f"{HOME}/src/pytorch",
       "HIP_VISIBLE_DEVICES": "1",
       "LD_PRELOAD": f"{RB}/lib/librocblas.so"}
rc, o = run(f"{HOME}/venv-torch-build/bin/python /tmp/b5_probe.py 2>&1", timeout=600, env=env)
for ln in o.splitlines():
    if ln.startswith(("TORCH", "DEVICE", "MAPS", "HANDLE", "CARRIER", "OURS", "PROBE", "ABORT")) or "Error" in ln or "error" in ln:
        out(ln[:450])
out(f"PROBE rc={rc}")
hb("done")
