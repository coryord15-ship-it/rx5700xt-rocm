
import numpy as np, subprocess, os, sys
D = "/home/user/hip-kernel/b3"
TAGS = {"q17": (2048, 2048), "k17": (256, 2048), "gate17": (11008, 2048), "down17": (2048, 11008)}
rng = np.random.default_rng(777)

def q81_dequant(x):
    """Mirror host quantize_q81 + deq_a in float64: per-32 blocks along K,
    d = fp16(fp32 amax/127), codes = rint(x/d) clip +-127 (round-half-even),
    dequantized value = fp16(d) * code. x: [N,K] float32 -> float64 image."""
    N, K = x.shape
    xb = x.astype(np.float64).reshape(N, K // 32, 32)
    amax = np.max(np.abs(xb.astype(np.float32)), axis=2).astype(np.float32)
    d32 = (amax / np.float32(127.0)).astype(np.float32)
    d = d32.astype(np.float16).astype(np.float64)
    dd = np.where(d > 0, d, 1.0)
    codes = np.rint(xb / dd[:, :, None])
    codes = np.clip(codes, -127, 127)
    return (codes * d[:, :, None]).reshape(N, K)

for tag, (M, K) in TAGS.items():
    W = np.load(f"{D}/{tag}.f32.npy")          # original fp32 [M,K]
    Wdeq = np.load(f"{D}/{tag}.deq.f32.npy")    # dequantized B8-X2 image [M,K]
    W.astype(np.float32).tofile(f"{D}/{tag}.w32.bin")
    W.astype(np.float16).tofile(f"{D}/{tag}.wf16.bin")
    for N in (1, 64, 256):
        x = rng.standard_normal((N, K), dtype=np.float32) if hasattr(rng, 'standard_normal') else rng.standard_normal((N, K)).astype(np.float32)
        xf = f"{D}/{tag}_x{N}.bin"
        x.tofile(xf)
        ypre = f"{D}/{tag}_y{N}"
        r = subprocess.run([f"{D}/b8x2_harness", f"{D}/{tag}.b8x2.bin", xf, ypre, str(M), str(K), str(N), f"{D}/{tag}.wf16.bin"],
                           capture_output=True, text=True, timeout=600)
        for ln in (r.stdout + r.stderr).splitlines():
            if ln.startswith(("RSLT", "DEVICE", "ALLDONE", "ABORT", "HIP ERR")):
                print(ln[:260], flush=True)
        # FP64 anchors
        x64 = x.astype(np.float64)
        anch_true = x64 @ W.astype(np.float64).T          # original weights x fp32 acts
        anch_kern = q81_dequant(x) @ Wdeq.astype(np.float64).T  # what the kernel should compute
        anch_cdeq = (x.astype(np.float16).astype(np.float64)) @ Wdeq.astype(np.float64).T
        cmax = np.max(np.abs(anch_kern)) if anch_kern.size else 1.0
        tmax = np.max(np.abs(anch_true)) if anch_true.size else 1.0
        def grade(fn, anch, ref, bar, kind):
            if not os.path.exists(fn):
                print(f"GRADE {tag} N={N} {kind} NOT_RUN (no output file)", flush=True); return
            y = np.fromfile(fn, dtype=np.float32).reshape(N, M).astype(np.float64)
            err = y - anch
            mx = np.max(np.abs(err)); rel = mx / (ref if ref > 0 else 1.0)
            rms = float(np.sqrt(np.sum(err ** 2) / np.sum(anch ** 2))) if np.sum(anch ** 2) > 0 else 0.0
            print(f"GRADE {tag} N={N} {kind} maxabs={mx:.3e} rel={rel:.3e} rel_rms={rms:.3e} {'PASS' if rel < bar else 'FAIL'}", flush=True)
        grade(f"{ypre}_ours.bin", anch_kern, cmax, 1e-3, "ours_vs_kernelanchor")
        # damage view: ours vs the true (unquantized) product, rel-RMS scale
        if os.path.exists(f"{ypre}_ours.bin"):
            y = np.fromfile(f"{ypre}_ours.bin", dtype=np.float32).reshape(N, M).astype(np.float64)
            err = y - anch_true
            rms = float(np.sqrt(np.sum(err ** 2) / np.sum(anch_true ** 2)))
            print(f"GRADE {tag} N={N} ours_vs_true rel_rms={rms:.3e} (B8-X2+q81 damage, informational)", flush=True)
        grade(f"{ypre}_cdeq.bin", anch_cdeq, np.max(np.abs(anch_cdeq)), 2e-3, "carrier_deq_vs_itsanchor")
        grade(f"{ypre}_corig.bin", anch_true, tmax, 2e-3, "carrier_orig_vs_true")
print("ALLDONE", flush=True)
