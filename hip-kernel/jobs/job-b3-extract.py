#!/usr/bin/env python3
"""HIP goal Phase B3, job extract: pull REAL weight tensors from the kept
pristine small bed (Qwen2.5-3B-Instruct fp16, /mnt/nvme-stage/auth-models/)
and encode them as B8-X2 with authkit's exact encoder math (authkit.py
quantize_values for spec 'B8-X2': block 32 over the row-major flattening,
scale = fp16_up(amax/127), codes = rint(w/scale) clipped to +-127, packed
34-byte blocks scale-first {half d; int8 qs[32]} - the frozen ggml-identical
layout). CPU-only job: no GPU load, no model run, nothing network-facing.
Outputs in /home/user/hip-kernel/b3/: <tag>.f32.npy (original weights fp32),
<tag>.b8x2.bin (packed), <tag>.deq.f32.npy (dequantized image of the packed
bytes - the FP64 anchor's weight side), manifest printed as RSLT lines.
"""
import os, subprocess, time, json, struct, hashlib

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
D = f"{HOME}/hip-kernel/b3"
MDIR = "/mnt/nvme-stage/auth-models/Qwen2.5-3B-Instruct"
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

hb("B3-extract start: preamble")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
rc, o = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d dev=$dev control=$(cat $d/power/control)\"; fi; done")
out("PWR " + o.strip().replace("\n", " | ")[:300])
os.makedirs(D, exist_ok=True)

hb("B1 source head (struct + quantizer defs, for the record)")
rc, o = run(f"sed -n '1,66p' {HOME}/hip-kernel/v1/b8x2_v1.hip.cpp")
for ln in o.splitlines():
    out("B1SRC| " + ln[:200])

hb("model dir listing")
rc, o = run(f"ls -la {MDIR}/")
out("MDIR " + o.strip().replace("\n", " | ")[:800])

IMPL = '#!/usr/bin/env python3\nimport os, time, json, struct, hashlib\nos.environ.setdefault("OMP_NUM_THREADS", "8")\nHOME = "/home/user"\nD = f"{HOME}/hip-kernel/b3"\nMDIR = "/mnt/nvme-stage/auth-models/Qwen2.5-3B-Instruct"\ndef out(s=""): print(s, flush=True)\ndef hb(m=""): out(f"[hb] {time.strftime(\'%H:%M:%S\')} {m}")\nimport numpy as np\n\n# ---- minimal safetensors reader (header JSON + raw buffer) ----\ndef st_load(path, ONLY=None):\n    with open(path, "rb") as f:\n        (hlen,) = struct.unpack("<Q", f.read(8))\n        hdr = json.loads(f.read(hlen))\n        base = 8 + hlen\n        tensors = {}\n        for name, meta in hdr.items():\n            if name == "__metadata__":\n                continue\n            if ONLY is not None and name != ONLY:\n                continue\n            b, e = meta["data_offsets"]\n            f.seek(base + b)\n            raw = f.read(e - b)\n            if meta["dtype"] == "BF16":\n                u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)\n                tensors[name] = (u << 16).view(np.float32).reshape(meta["shape"]).astype(np.float16)\n            else:\n                dt = {"F16": np.float16, "F32": np.float32}[meta["dtype"]]\n                tensors[name] = np.frombuffer(raw, dtype=dt).reshape(meta["shape"])\n        return tensors\n\nshards = {}\nrc, o = run(f"ls {MDIR}/*.safetensors 2>/dev/null")\nfiles = [l.strip() for l in o.splitlines() if l.strip().endswith(".safetensors")]\nout("SHARDS " + " | ".join(files)[:400])\nindex_path = os.path.join(MDIR, "model.safetensors.index.json")\nwant = {\n    "q17":  "model.layers.17.self_attn.q_proj.weight",\n    "k17":  "model.layers.17.self_attn.k_proj.weight",\n    "gate17": "model.layers.17.mlp.gate_proj.weight",\n    "down17": "model.layers.17.mlp.down_proj.weight",\n}\nname2file = {}\nif os.path.exists(index_path):\n    idx = json.load(open(index_path))\n    name2file = idx["weight_map"]\n    out("INDEX total_size=%s" % idx.get("total_size"))\nfor tag, tname in want.items():\n    fn = name2file.get(tname)\n    if fn is None and len(files) == 1:\n        fn = os.path.basename(files[0])\n    if fn is None:\n        out(f"RSLT extract {tag} NOT_FOUND tensor={tname}")\n        continue\n    path = os.path.join(MDIR, fn)\n    tensors = st_load(path, ONLY=tname)\n    if tname not in tensors:\n        out(f"RSLT extract {tag} NOT_IN_SHARD tensor={tname} shard={fn}")\n        continue\n    w16 = tensors[tname]\n    w = w16.astype(np.float32)\n    sha = hashlib.sha256(w16.tobytes()).hexdigest()[:16]\n    np.save(f"{D}/{tag}.f32.npy", w)\n    out(f"RSLT tensor {tag} name={tname} shard={fn} shape={list(w.shape)} dtype=F16 sha256={sha} saved={tag}.f32.npy bytes={w.nbytes}")\n\n# ---- authkit B8-X2 encoder (verbatim math from amd-tools/authkit.py) ----\ndef _fp16_up(s):\n    f = np.float16(s)\n    if np.float64(f) < s:\n        f = np.nextafter(f, np.float16(np.inf), dtype=np.float16)\n    return np.float64(f)\n\ndef encode_b8x2(w):\n    """w: float32 [M,K] -> (packed bytes, dequantized float64 [M,K]).\n    Blocks of 32 along the row-major flattening (rows are K-multiples of 32\n    for every tensor here, so blocks never cross rows)."""\n    M, K = w.shape\n    assert K % 32 == 0\n    x = w.astype(np.float64)\n    blocks = x.reshape(-1, 32)\n    amax = np.max(np.abs(blocks), axis=1)\n    scales = np.array([_fp16_up(a / 127.0) if a > 0 else 1.0 for a in amax])\n    codes = np.rint(blocks / scales[:, None])\n    codes = np.clip(codes, -127, 127).astype(np.int8)\n    deq = (codes.astype(np.float64) * scales[:, None]).reshape(M, K)\n    nb = blocks.shape[0]\n    packed = np.empty(nb * 34, dtype=np.uint8)\n    packed_ = packed.reshape(nb, 34)\n    packed_[:, 0:2] = np.frombuffer(scales.astype(np.float16).tobytes(), dtype=np.uint8).reshape(nb, 2)\n    packed_[:, 2:34] = codes.view(np.uint8)\n    return packed.tobytes(), deq\n\nhb("encode B8-X2 (authkit math)")\nfor tag in want:\n    p = f"{D}/{tag}.f32.npy"\n    if not os.path.exists(p):\n        continue\n    w = np.load(p)\n    packed, deq = encode_b8x2(w)\n    open(f"{D}/{tag}.b8x2.bin", "wb").write(packed)\n    np.save(f"{D}/{tag}.deq.f32.npy", deq.astype(np.float32))\n    relrms = float(np.sqrt(np.sum((deq - w.astype(np.float64)) ** 2) / np.sum(w.astype(np.float64) ** 2)))\n    out(f"RSLT encode {tag} shape={list(w.shape)} packed_bytes={len(packed)} rel_rms_vs_orig={relrms:.4e} saved={tag}.b8x2.bin,{tag}.deq.f32.npy")\n\nrc, o = run(f"ls -la {D}/; sha256sum {D}/*.b8x2.bin | cut -c1-80")\nout("B3DIR " + o.strip().replace("\\n", " | ")[:800])\nhb("B3-extract DONE")\nout("[done] B3-extract")\n'

hb("run extract impl under /usr/bin/python3 (numpy 1.26.4)")
IMPL = ("import subprocess\n"
        "def run(cmd, timeout=300, env=None):\n"
        "    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)\n"
        "    return r.returncode, (r.stdout or '') + (r.stderr or '')\n") + IMPL
open(f"{D}/extract_impl.py", "w").write(IMPL)
rc, o = run(f"/usr/bin/python3 {D}/extract_impl.py 2>&1", timeout=1200)
for ln in o.splitlines():
    out(ln[:400])
out(f"IMPL rc={rc}")
hb("B3-extract DONE")
out("[done] B3-extract")
