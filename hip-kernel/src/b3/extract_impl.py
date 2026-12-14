import subprocess
def run(cmd, timeout=300, env=None):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout or '') + (r.stderr or '')
#!/usr/bin/env python3
import os, time, json, struct, hashlib
os.environ.setdefault("OMP_NUM_THREADS", "8")
HOME = "/home/user"
D = f"{HOME}/hip-kernel/b3"
MDIR = "/mnt/nvme-stage/auth-models/Qwen2.5-3B-Instruct"
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
import numpy as np

# ---- minimal safetensors reader (header JSON + raw buffer) ----
def st_load(path, ONLY=None):
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(hlen))
        base = 8 + hlen
        tensors = {}
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            if ONLY is not None and name != ONLY:
                continue
            b, e = meta["data_offsets"]
            f.seek(base + b)
            raw = f.read(e - b)
            if meta["dtype"] == "BF16":
                u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
                tensors[name] = (u << 16).view(np.float32).reshape(meta["shape"]).astype(np.float16)
            else:
                dt = {"F16": np.float16, "F32": np.float32}[meta["dtype"]]
                tensors[name] = np.frombuffer(raw, dtype=dt).reshape(meta["shape"])
        return tensors

shards = {}
rc, o = run(f"ls {MDIR}/*.safetensors 2>/dev/null")
files = [l.strip() for l in o.splitlines() if l.strip().endswith(".safetensors")]
out("SHARDS " + " | ".join(files)[:400])
index_path = os.path.join(MDIR, "model.safetensors.index.json")
want = {
    "q17":  "model.layers.17.self_attn.q_proj.weight",
    "k17":  "model.layers.17.self_attn.k_proj.weight",
    "gate17": "model.layers.17.mlp.gate_proj.weight",
    "down17": "model.layers.17.mlp.down_proj.weight",
}
name2file = {}
if os.path.exists(index_path):
    idx = json.load(open(index_path))
    name2file = idx["weight_map"]
    out("INDEX total_size=%s" % idx.get("total_size"))
for tag, tname in want.items():
    fn = name2file.get(tname)
    if fn is None and len(files) == 1:
        fn = os.path.basename(files[0])
    if fn is None:
        out(f"RSLT extract {tag} NOT_FOUND tensor={tname}")
        continue
    path = os.path.join(MDIR, fn)
    tensors = st_load(path, ONLY=tname)
    if tname not in tensors:
        out(f"RSLT extract {tag} NOT_IN_SHARD tensor={tname} shard={fn}")
        continue
    w16 = tensors[tname]
    w = w16.astype(np.float32)
    sha = hashlib.sha256(w16.tobytes()).hexdigest()[:16]
    np.save(f"{D}/{tag}.f32.npy", w)
    out(f"RSLT tensor {tag} name={tname} shard={fn} shape={list(w.shape)} dtype=F16 sha256={sha} saved={tag}.f32.npy bytes={w.nbytes}")

# ---- authkit B8-X2 encoder (verbatim math from amd-tools/authkit.py) ----
def _fp16_up(s):
    f = np.float16(s)
    if np.float64(f) < s:
        f = np.nextafter(f, np.float16(np.inf), dtype=np.float16)
    return np.float64(f)

def encode_b8x2(w):
    """w: float32 [M,K] -> (packed bytes, dequantized float64 [M,K]).
    Blocks of 32 along the row-major flattening (rows are K-multiples of 32
    for every tensor here, so blocks never cross rows)."""
    M, K = w.shape
    assert K % 32 == 0
    x = w.astype(np.float64)
    blocks = x.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    scales = np.array([_fp16_up(a / 127.0) if a > 0 else 1.0 for a in amax])
    codes = np.rint(blocks / scales[:, None])
    codes = np.clip(codes, -127, 127).astype(np.int8)
    deq = (codes.astype(np.float64) * scales[:, None]).reshape(M, K)
    nb = blocks.shape[0]
    packed = np.empty(nb * 34, dtype=np.uint8)
    packed_ = packed.reshape(nb, 34)
    packed_[:, 0:2] = np.frombuffer(scales.astype(np.float16).tobytes(), dtype=np.uint8).reshape(nb, 2)
    packed_[:, 2:34] = codes.view(np.uint8)
    return packed.tobytes(), deq

hb("encode B8-X2 (authkit math)")
for tag in want:
    p = f"{D}/{tag}.f32.npy"
    if not os.path.exists(p):
        continue
    w = np.load(p)
    packed, deq = encode_b8x2(w)
    open(f"{D}/{tag}.b8x2.bin", "wb").write(packed)
    np.save(f"{D}/{tag}.deq.f32.npy", deq.astype(np.float32))
    relrms = float(np.sqrt(np.sum((deq - w.astype(np.float64)) ** 2) / np.sum(w.astype(np.float64) ** 2)))
    out(f"RSLT encode {tag} shape={list(w.shape)} packed_bytes={len(packed)} rel_rms_vs_orig={relrms:.4e} saved={tag}.b8x2.bin,{tag}.deq.f32.npy")

rc, o = run(f"ls -la {D}/; sha256sum {D}/*.b8x2.bin | cut -c1-80")
out("B3DIR " + o.strip().replace("\n", " | ")[:800])
hb("B3-extract DONE")
out("[done] B3-extract")
