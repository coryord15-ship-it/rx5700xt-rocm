#!/usr/bin/env python3
"""HIP goal Phase B5, job extract (item 2 prep): extract the FULL pristine
small bed (Qwen2.5-3B-Instruct) into the two weight images the generation
loop needs -- ours: authkit B8-X2 packed bins; carrier: fp16 bins -- for
embed_tokens + all 36 layers x {q,k,v,o,gate,up,down}; norms and attn
biases to small.npz (fp32). Source dtype BF16, read exactly.
The agent's job interpreter has no numpy (B3 lesson), so this wrapper
writes the impl and runs it under /usr/bin/python3, streaming output."""
import os, subprocess, time
os.nice(10)
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
hb("B5-extract wrapper start")
IMPL = r'''
import hashlib, json, os, struct, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
HOME = "/home/user"
D = f"{HOME}/hip-kernel/b5/weights"
MDIR = "/mnt/nvme-stage/auth-models/Qwen2.5-3B-Instruct"
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
import numpy as np
os.makedirs(D, exist_ok=True)

class Shard:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            self.hdr = json.loads(f.read(hlen))
            self.base = 8 + hlen
    def read(self, name):
        meta = self.hdr[name]
        b, e = meta["data_offsets"]
        with open(self.path, "rb") as f:
            f.seek(self.base + b)
            raw = f.read(e - b)
        dt = meta["dtype"]
        if dt == "BF16":
            u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
            w = (u << 16).view(np.float32).reshape(meta["shape"])
        elif dt == "F16":
            w = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(meta["shape"])
        elif dt == "F32":
            w = np.frombuffer(raw, dtype=np.float32).reshape(meta["shape"])
        else:
            raise RuntimeError(f"dtype {dt} not handled: {name}")
        return w, hashlib.sha256(raw).hexdigest()[:16]

idx = json.load(open(os.path.join(MDIR, "model.safetensors.index.json")))
name2file = idx["weight_map"]
shards = {}
def get(name):
    fn = name2file[name]
    if fn not in shards:
        shards[fn] = Shard(os.path.join(MDIR, fn))
    return shards[fn].read(name)

def _fp16_up(s):
    f = np.float16(s)
    if np.float64(f) < s:
        f = np.nextafter(f, np.float16(np.inf), dtype=np.float16)
    return np.float64(f)

def encode_b8x2_rows(w64):
    R, K = w64.shape
    blocks = w64.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    scales = np.array([_fp16_up(a / 127.0) if a > 0 else 1.0 for a in amax])
    codes = np.clip(np.rint(blocks / scales[:, None]), -127, 127).astype(np.int8)
    nb = blocks.shape[0]
    packed = np.empty((nb, 34), dtype=np.uint8)
    packed[:, 0:2] = np.frombuffer(scales.astype(np.float16).tobytes(), dtype=np.uint8).reshape(nb, 2)
    packed[:, 2:34] = codes.view(np.uint8)
    deq = codes.astype(np.float64) * scales[:, None]
    return packed.tobytes(), deq.reshape(R, K)

manifest = {}
def process_linear(tag, name):
    w, sha = get(name)
    M, K = w.shape
    assert K % 32 == 0, (tag, w.shape)
    with open(f"{D}/{tag}.f16.bin", "wb") as f:
        f.write(w.astype(np.float16).tobytes())
    ss_err = 0.0; ss_ref = 0.0; nbytes = 0
    with open(f"{D}/{tag}.b8x2.bin", "wb") as f:
        for r0 in range(0, M, 4096):
            chunk = w[r0:r0 + 4096].astype(np.float64)
            packed, deq = encode_b8x2_rows(chunk)
            f.write(packed); nbytes += len(packed)
            ss_err += float(np.sum((deq - chunk) ** 2)); ss_ref += float(np.sum(chunk ** 2))
    relrms = (ss_err / ss_ref) ** 0.5 if ss_ref > 0 else 0.0
    manifest[tag] = {"name": name, "shape": [M, K], "packed_bytes": nbytes,
                     "src_sha256_16": sha, "encode_rel_rms": relrms}
    return M, K, nbytes, relrms

tot_packed = 0; worst = (0.0, "")
M, K, nb, rr = process_linear("embed", "model.embed_tokens.weight")
tot_packed += nb; worst = max(worst, (rr, "embed"))
out(f"RSLT embed shape={M}x{K} packed={nb} rel_rms={rr:.4e} (tied lm_head uses this tensor)")
small = {}
for i in range(36):
    lp = f"model.layers.{i}"
    for short, tname in [("q", "self_attn.q_proj.weight"), ("k", "self_attn.k_proj.weight"),
                         ("v", "self_attn.v_proj.weight"), ("o", "self_attn.o_proj.weight"),
                         ("gate", "mlp.gate_proj.weight"), ("up", "mlp.up_proj.weight"),
                         ("down", "mlp.down_proj.weight")]:
        M, K, nb, rr = process_linear(f"L{i}_{short}", f"{lp}.{tname}")
        tot_packed += nb
        if rr > worst[0]: worst = (rr, f"L{i}_{short}")
    for key, tname in [("in_ln", "input_layernorm.weight"), ("post_ln", "post_attention_layernorm.weight"),
                       ("q_b", "self_attn.q_proj.bias"), ("k_b", "self_attn.k_proj.bias"),
                       ("v_b", "self_attn.v_proj.bias")]:
        w, _ = get(f"{lp}.{tname}")
        small[f"L{i}_{key}"] = w.astype(np.float32)
    hb(f"layer {i} done")
w, _ = get("model.norm.weight")
small["final_norm"] = w.astype(np.float32)
np.savez(f"{D}/small.npz", **small)
manifest["_totals"] = {"packed_bytes_all": tot_packed, "worst_rel_rms": worst[0], "worst_tag": worst[1],
                       "n_linears": len([k for k in manifest if not k.startswith('_')])}
json.dump(manifest, open(f"{D}/manifest.json", "w"), indent=1)
out(f"RSLT totals packed_bytes={tot_packed} n_linears={manifest['_totals']['n_linears']} worst_rel_rms={worst[0]:.4e} at {worst[1]}")
out("WEIGHTSDIR " + subprocess.run(f"du -sb {D}", shell=True, capture_output=True, text=True).stdout.strip())
out("FILECOUNT " + subprocess.run(f"ls {D} | wc -l", shell=True, capture_output=True, text=True).stdout.strip())
hb("extract impl DONE")
'''
os.makedirs("/home/user/hip-kernel/b5", exist_ok=True)
open("/home/user/hip-kernel/b5/extract_impl.py", "w").write(IMPL)
p = subprocess.Popen("/usr/bin/python3 /home/user/hip-kernel/b5/extract_impl.py 2>&1",
                     shell=True, stdout=subprocess.PIPE, text=True)
for ln in p.stdout:
    out(ln.rstrip()[:300])
p.wait()
out(f"IMPL rc={p.returncode}")
hb("B5-extract DONE")
out("[done] B5-extract")
