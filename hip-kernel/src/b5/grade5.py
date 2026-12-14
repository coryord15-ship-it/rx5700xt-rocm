
import numpy as np
B = "/home/user/hip-kernel/b3"; O5 = "/home/user/hip-kernel/b5"; O4 = "/home/user/hip-kernel/b4op"
TAGS = {"q17": (2048, 2048), "k17": (256, 2048), "gate17": (11008, 2048), "down17": (2048, 11008)}
def q81_deq(x):
    N, K = x.shape; nb = K // 32
    xb = x.reshape(N, nb, 32)
    mx = np.abs(xb).max(axis=2)
    d = (mx / 127.0).astype(np.float16).astype(np.float64)
    dd = np.where(d == 0, 1.0, d)
    codes = np.rint(xb / dd[:, :, None]); codes = np.clip(codes, -127, 127)
    return (codes * d[:, :, None]).reshape(N, K)
for tag, (M, K) in TAGS.items():
    Wdeq = np.load(f"{B}/{tag}.deq.f32.npy").astype(np.float64)
    for N in (1, 64, 256):
        X = np.fromfile(f"{B}/{tag}_x{N}.bin", dtype=np.float32).reshape(N, K).astype(np.float64)
        anch = (Wdeq @ q81_deq(X).T).T.copy()
        cmax = np.abs(anch).max()
        Y5 = np.fromfile(f"{O5}/{tag}_y{N}_b5.bin", dtype=np.float32).reshape(N, M).astype(np.float64)
        rel = np.abs(Y5 - anch).max() / cmax
        print(f"GRADE {tag} N={N} b5 rel={rel:.3e} {'PASS' if rel < 1e-3 else 'FAIL'}")
        Y4 = np.fromfile(f"{O4}/{tag}_y{N}_b4.bin", dtype=np.float32).reshape(N, M).astype(np.float64)
        print(f"DIFF {tag} N={N} b5-vs-b4 maxabs={np.abs(Y5-Y4).max():.3e}")
