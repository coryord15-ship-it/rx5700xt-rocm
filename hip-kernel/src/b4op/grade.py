
import numpy as np, sys
B = "/home/user/hip-kernel/b3"; O = "/home/user/hip-kernel/b4op"
TAGS = {"q17": (2048, 2048), "k17": (256, 2048), "gate17": (11008, 2048), "down17": (2048, 11008)}
def q81_deq(x):
    # mirror host quantize_q81: per 32-block along K; returns dequantized acts [N,K]
    N, K = x.shape; nb = K // 32
    xb = x.reshape(N, nb, 32)
    mx = np.abs(xb).max(axis=2)
    d = (mx / 127.0).astype(np.float16).astype(np.float64)
    dd = np.where(d == 0, 1.0, d)
    codes = np.rint(xb / dd[:, :, None])
    codes = np.clip(codes, -127, 127)
    return (codes * d[:, :, None]).reshape(N, K)
for tag, (M, K) in TAGS.items():
    Wdeq = np.load(f"{B}/{tag}.deq.f32.npy").astype(np.float64)  # [M,K]
    for N in (1, 64, 256):
        X = np.fromfile(f"{B}/{tag}_x{N}.bin", dtype=np.float32).reshape(N, K).astype(np.float64)
        anch = Wdeq @ q81_deq(X).T  # [M,N]
        cmax = np.abs(anch).max()
        anchT = anch.T.copy()  # [N,M] = Y layout
        for sfx in ("b4", "b3"):
            try:
                Y = np.fromfile(f"{O}/{tag}_y{N}_{sfx}.bin", dtype=np.float32).reshape(N, M).astype(np.float64)
            except Exception as ex:
                print(f"GRADE {tag} N={N} {sfx} MISSING {ex}"); continue
            rel = np.abs(Y - anchT).max() / cmax
            print(f"GRADE {tag} N={N} {sfx} rel={rel:.3e} {'PASS' if rel < 1e-3 else 'FAIL'}")
        y4 = np.fromfile(f"{O}/{tag}_y{N}_b4.bin", dtype=np.float32).astype(np.float64)
        y3 = np.fromfile(f"{O}/{tag}_y{N}_b3.bin", dtype=np.float32).astype(np.float64)
        print(f"DIFF {tag} N={N} b4-vs-b3 maxabs={np.abs(y4-y3).max():.3e}")
