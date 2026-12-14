
import ctypes, json, time
import torch
import torch.nn as nn
import torch.nn.functional as F

D = "/home/user/hip-kernel/b3"
print("TORCH", torch.__version__, flush=True)
name = torch.cuda.get_device_name(0)
print("TORCHDEV", name, flush=True)
assert "5700" in name, "torch is not looking at the 5700"
import os as _os
lib = ctypes.CDLL(f"{D}/libb8x2.so", mode=ctypes.RTLD_LOCAL | _os.RTLD_DEEPBIND)
lib.b8x2_linear.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
lib.b8x2_linear.restype = ctypes.c_int
lib.b8x2_dequantize.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
lib.b8x2_dequantize.restype = ctypes.c_int
lib.carrier_linear.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
lib.carrier_linear.restype = ctypes.c_int
lib.carrier_create.restype = ctypes.c_void_p
lib.carrier_destroy.argtypes = [ctypes.c_void_p]
lib.b8x2_sync.restype = ctypes.c_int
lib.b8x2_device_name.argtypes = [ctypes.c_char_p, ctypes.c_int]
lib.b8x2_device_name.restype = ctypes.c_int
buf = ctypes.create_string_buffer(128)
rc = lib.b8x2_device_name(buf, 128)
print("LIBDEV", buf.value.decode(), "rc", rc, flush=True)
assert rc == 0
hh = lib.carrier_create()
assert hh, "carrier_create failed"

TAGS = {"q17": (2048, 2048), "k17": (256, 2048), "gate17": (11008, 2048), "down17": (2048, 11008)}
def load_packed(tag, M, K):
    raw = open(f"{D}/{tag}.b8x2.bin", "rb").read()
    t = torch.frombuffer(bytearray(raw), dtype=torch.uint8).cuda()
    assert t.numel() == M * (K // 32) * 34
    return t
def load_w(tag, dtype):
    import numpy as np
    a = np.load(f"{D}/{tag}.f32.npy")
    return torch.from_numpy(a).to(dtype)

def q81_dequant_t(x):
    """torch float64 mirror of quantize_q81+deq_a. x: [N,K] fp32 cpu."""
    N, K = x.shape
    xb = x.double().reshape(N, K // 32, 32)
    amax = xb.float().abs().amax(dim=2)
    d = ((amax / 127.0).half()).double()
    dd = torch.where(d > 0, d, torch.ones_like(d))
    codes = torch.round(xb / dd[:, :, None]).clamp(-127, 127)
    return (codes * d[:, :, None]).reshape(N, K)

g = torch.Generator().manual_seed(777)
res = {}
# ---- nn.Linear-equivalent proof on gate17 (bias-free in Qwen2.5 mlp) ----
M, K = TAGS["gate17"]
W = load_w("gate17", torch.float32)          # cpu fp32 [M,K]
Wp = load_packed("gate17", M, K)
lin = nn.Linear(K, M, bias=False)
with torch.no_grad():
    lin.weight.copy_(W)
x = torch.randn(64, K, generator=g)
ref64 = F.linear(x.double(), W.double())
xg = x.cuda(); yg = torch.empty(64, M, device="cuda", dtype=torch.float32)
rc = lib.b8x2_linear(xg.data_ptr(), Wp.data_ptr(), yg.data_ptr(), 64, K, M)
src = lib.b8x2_sync()
y = yg.cpu()
anch_k = q81_dequant_t(x) @ torch.from_numpy(__import__("numpy").load(f"{D}/gate17.deq.f32.npy")).double().T
err_k = (y.double() - anch_k).abs().max().item() / anch_k.abs().max().item()
err_t = float(torch.sqrt(torch.sum((y.double() - ref64) ** 2) / torch.sum(ref64 ** 2)))
print(f"LINEAR gate17 64x{K}->{M} rc={rc} sync={src} rel_vs_kernelanchor={err_k:.3e} rel_rms_vs_true={err_t:.3e} " +
      ("PASS" if (rc == 0 and err_k < 1e-3) else "FAIL"), flush=True)
res["linear"] = {"rc": rc, "rel_kernelanchor": err_k, "rel_rms_true": err_t}
del Wp, xg, yg, y

# ---- per-tensor: re-grade at N=64 through torch path + bench N=1/256 ----
def grade_torch(tag):
    M, K = TAGS[tag]
    import numpy as np
    Wdeq = torch.from_numpy(np.load(f"{D}/{tag}.deq.f32.npy"))
    Wp = load_packed(tag, M, K)
    x = torch.randn(64, K, generator=g)
    anch = q81_dequant_t(x) @ Wdeq.double().T
    xg = x.cuda(); yg = torch.empty(64, M, device="cuda", dtype=torch.float32)
    rc = lib.b8x2_linear(xg.data_ptr(), Wp.data_ptr(), yg.data_ptr(), 64, K, M)
    lib.b8x2_sync()
    rel = ((yg.cpu().double() - anch).abs().max() / anch.abs().max()).item()
    print(f"TGRADE {tag} N=64 rc={rc} rel_vs_kernelanchor={rel:.3e} " + ("PASS" if rc == 0 and rel < 1e-3 else "FAIL"), flush=True)
    del Wp, xg, yg
    return rc == 0 and rel < 1e-3

def bench(tag, N):
    M, K = TAGS[tag]
    Wp = load_packed(tag, M, K)
    Wf = load_w(tag, torch.float16).cuda()                    # original fp16 weights
    Wdeq = torch.empty(M, K, device="cuda", dtype=torch.float16)
    rc = lib.b8x2_dequantize(Wp.data_ptr(), Wdeq.data_ptr(), M, K); lib.b8x2_sync()
    assert rc == 0
    x = torch.randn(N, K, generator=g).cuda()
    y = torch.empty(N, M, device="cuda", dtype=torch.float32)
    def f_ours():  return lib.b8x2_linear(x.data_ptr(), Wp.data_ptr(), y.data_ptr(), N, K, M)
    def f_cdeq():  return lib.carrier_linear(hh, Wdeq.data_ptr(), x.data_ptr(), y.data_ptr(), N, K, M)
    def f_corig(): return lib.carrier_linear(hh, Wf.data_ptr(), x.data_ptr(), y.data_ptr(), N, K, M)
    for nm, f in (("ours", f_ours), ("cdeq", f_cdeq), ("corig", f_corig)):
        print(f"WARM {tag} N={N} {nm}", flush=True)
        r = f(); assert r == 0, f"bench warmup {nm} rc={r}"
    torch.cuda.synchronize()
    def timeit(f, reps):
        ts = []
        for _ in range(reps):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            f(); torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        ts.sort(); return ts[len(ts) // 2]
    med = {"ours": [], "cdeq": [], "corig": []}
    for _ in range(5):
        med["ours"].append(timeit(f_ours, 5))
        med["cdeq"].append(timeit(f_cdeq, 5))
        med["corig"].append(timeit(f_corig, 5))
    med = {k: sorted(v)[len(v) // 2] for k, v in med.items()}
    gf = 2.0 * M * N * K / 1e9
    wbytes = M * (K // 32) * 34
    print(f"BENCH {tag} N={N} ours_ms={med['ours']:.4f} carrier_deq_ms={med['cdeq']:.4f} carrier_orig_ms={med['corig']:.4f} " +
          f"GFLOPS_ours={gf / med['ours'] * 1000:.1f} ratio_vs_cdeq={med['cdeq'] / med['ours']:.3f} ratio_vs_corig={med['corig'] / med['ours']:.3f} " +
          (f"GBs_ours={wbytes / med['ours'] / 1e6:.1f}" if N == 1 else ""), flush=True)
    del Wp, Wf, Wdeq, x, y
    torch.cuda.empty_cache()
    return med

allok = True
for tag in TAGS:
    allok = grade_torch(tag) and allok
for tag in TAGS:
    bench(tag, 1)
    bench(tag, 256)
lib.carrier_destroy(hh)
print("ALLDONE", flush=True)
print("PROBE_OK" if allok else "PROBE_GRADE_FAIL", flush=True)
