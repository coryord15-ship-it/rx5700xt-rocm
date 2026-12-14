#!/usr/bin/env python3
"""HIP goal Phase B5, job e2e (item 2): end-to-end tokens/sec.
A real greedy generation loop for the pristine Qwen2.5-3B-Instruct bed,
implemented in the T1 torch (venv python, PYTHONPATH=~/src/pytorch,
HIP_VISIBLE_DEVICES=1 masked view, 5700 name-asserted), in two routes
that share every line of loop code except the linear backend:
  ours:    every linear (q,k,v,o,gate,up,down of all 36 layers AND the
           tied lm_head) through libb8x2_b5's b8x2_linear on the authkit
           B8-X2 packed weights extracted in job hip-b5-extract.
  carrier: the same loop with carrier_linear (hipblasGemmEx on the
           from-source rocBLAS) on fp16 weight images.
Process configuration (BOTH routes, identical): LD_PRELOAD resolves the
process's rocBLAS to our from-source build -- job hip-b5-carrierprobe
proved the maps contain only the from-source librocblas and the carrier
call passes in-process (B3's stock-rocBLAS wall was the stock library
being already loaded; the preload removes exactly that).
INSIDE THE MEASUREMENT (stated, per the brief): linears via the op /
carrier as above (ours internally q8_1-quantizes activations per call --
the format's specified compute, B3/B4-graded); attention scores + weighted
sums, RoPE, RMSNorms, SiLU, residuals, embedding lookup and argmax run in
torch fp32 on the GPU (elementwise/reduction ops only -- no torch BLAS
op is called anywhere in the loop); KV cache fp32 on GPU; attn biases
added in torch fp32 after the op; embedding lookup gathers from a
one-time b8x2_dequantize'd fp16 copy (ours) / the fp16 tensor (carrier);
lm_head runs through the linear backend on the (packed / fp16) tied
embedding. No BOS is prepended (Qwen2 tokenizer adds none). Generation is
fixed-length (64 tokens); EOS does not stop the clock.
Prompts are tokenized by a pure-python byte-level BPE built from the
model's own vocab.json + merges.txt (GPT-4-style pretokenizer; the two
prompts are plain ASCII prose with no contractions/unicode/newlines, and
encode->decode round-trip equality is asserted in-job).
Sanity anchor: a numpy FP64 reference forward (same math, weights read
from the original safetensors) runs prefill + 8 decode steps per prompt;
each GPU route's first-8 greedy argmaxes are compared against it.
Bench: 3 interleaved rounds x (ours, carrier) alternating order, fresh
process per run; prefill timed separately (3 repeats, median), decode =
64 tokens timed whole + per-token list. Network watch: ss sampling of
established connections through the job (model-running job rule).
Clocks: sysfs sampler thread. 5700 only."""
import json, os, re, statistics, subprocess, threading, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
D = f"{HOME}/hip-kernel/b5"
W = f"{D}/weights"
RB = f"{HOME}/rocblas-gfx1010-install"
MODEL = "/mnt/nvme-stage/auth-models/Qwen2.5-3B-Instruct"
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

hb("B5-e2e start: preamble")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
rc, o = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d dev=$dev control=$(cat $d/power/control)\"; fi; done")
out("PWR " + o.strip().replace("\n", " | ")[:300])
rc, o = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[[0-9]\\].*Used'")
out("VRAM " + " | ".join(l.strip() for l in o.splitlines() if "Used" in l)[:250])
rc, o = run(f"ls {W}/manifest.json {D}/libb8x2_b5.so && /usr/bin/python3 -c \"import json; m=json.load(open('{W}/manifest.json')); print('MANIFEST linears', m['_totals'])\"")
out("INPUTS " + o.strip().replace("\n", " | ")[:400])

CLK = []
CLK_STOP = threading.Event()
def sampler():
    path = "/sys/bus/pci/devices/0000:07:00.0/pp_dpm_sclk"
    while not CLK_STOP.is_set():
        try:
            txt = open(path).read()
            for ln in txt.splitlines():
                ln = ln.strip()
                if ln.endswith("*"):
                    m = re.search(r"(\d+)Mhz", ln)
                    if m: CLK.append(int(m.group(1)))
        except Exception:
            pass
        time.sleep(0.1)
th = threading.Thread(target=sampler, daemon=True); th.start()

NET = set()
NET_STOP = threading.Event()
def ss_peers():
    s = set()
    try:
        r = subprocess.run("ss -tp state established 2>/dev/null", shell=True,
                           capture_output=True, text=True, timeout=10)
        for ln in r.stdout.splitlines()[1:]:
            parts = ln.split()
            if len(parts) >= 5:
                peer = parts[4]
                if not (peer.startswith("127.") or peer.startswith("[::1]")):
                    s.add(peer + " " + (" ".join(parts[5:])[:70] if len(parts) > 5 else ""))
    except Exception:
        pass
    return s
NET_BASE = ss_peers()
def netwatch():
    while not NET_STOP.is_set():
        NET.update(ss_peers() - NET_BASE)
        time.sleep(5)
nth = threading.Thread(target=netwatch, daemon=True); nth.start()

# ---------------- tokenizer (pure python BPE from the model's files) ----------------
TOK = r'''
import json, re, sys
MDIR = "/mnt/nvme-stage/auth-models/Qwen2.5-3B-Instruct"
def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0x100))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, [chr(c) for c in cs]))
ENC = bytes_to_unicode()
DEC = {v: k for k, v in ENC.items()}
vocab = json.load(open(f"{MDIR}/vocab.json"))
ranks = {}
for i, ln in enumerate(open(f"{MDIR}/merges.txt", encoding="utf-8")):
    ln = ln.rstrip("\n")
    if not ln or ln.startswith("#version"):
        continue
    a, b = ln.split(" ")
    ranks[(a, b)] = i
PAT = re.compile(r" ?[A-Za-z]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")
def bpe(piece):
    word = [ENC[b] for b in piece.encode("utf-8")]
    while len(word) > 1:
        best, bi = None, -1
        for i in range(len(word) - 1):
            r = ranks.get((word[i], word[i + 1]))
            if r is not None and (best is None or r < best):
                best, bi = r, i
        if best is None:
            break
        nw = []
        i = 0
        while i < len(word):
            if i < len(word) - 1 and ranks.get((word[i], word[i + 1])) == best:
                nw.append(word[i] + word[i + 1]); i += 2
            else:
                nw.append(word[i]); i += 1
        word = nw
    return word
def encode(text):
    ids = []
    for piece in PAT.findall(text):
        for sym in bpe(piece):
            ids.append(vocab[sym])
    return ids
def decode(ids):
    inv = {i: s for s, i in vocab.items()}
    bs = bytearray()
    for i in ids:
        for ch in inv[i]:
            bs.append(DEC[ch])
    return bs.decode("utf-8", errors="replace")
PROMPTS = [
    "The capital of France is",
    "In a small village by the sea, an old lighthouse keeper named Tomas spent every morning checking the light, polishing the great lens, and writing the weather in a leather notebook that he kept beside the door.",
]
res = []
for t in PROMPTS:
    ids = encode(t)
    rt = decode(ids)
    assert rt == t, f"ROUNDTRIP FAIL: {rt!r} != {t!r}"
    res.append({"text": t, "ids": ids})
    print(f"TOK prompt ids={len(ids)} roundtrip=OK ids={ids}", flush=True)
json.dump({"prompts": res}, open("/home/user/hip-kernel/b5/prompts.json", "w"))
print("TOK DONE", flush=True)
'''
open(f"{D}/tokenizer.py", "w").write(TOK)
rc, o = run(f"/usr/bin/python3 {D}/tokenizer.py 2>&1", timeout=300)
for ln in o.splitlines():
    if ln.startswith(("TOK", "Traceback", "AssertionError")):
        out(ln[:500])
out(f"TOK rc={rc}")
if rc != 0:
    out("RSLT e2e NOT_RUN (tokenizer failed)")
    CLK_STOP.set(); NET_STOP.set(); raise SystemExit(0)

# ---------------- CPU FP64 reference ----------------
REF = r'''
import json, os, struct, sys
import numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "8")
MDIR = "/mnt/nvme-stage/auth-models/Qwen2.5-3B-Instruct"
D = "/home/user/hip-kernel/b5"
H, L, NH, NKV, HD, INTER, VOCAB = 2048, 36, 16, 2, 128, 11008, 151936
EPS = 1e-6; THETA = 1000000.0
class Shard:
    def __init__(self, path):
        with open(path, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            self.hdr = json.loads(f.read(hlen)); self.base = 8 + hlen
        self.path = path
    def read64(self, name):
        meta = self.hdr[name]; b, e = meta["data_offsets"]
        with open(self.path, "rb") as f:
            f.seek(self.base + b); raw = f.read(e - b)
        assert meta["dtype"] == "BF16", (name, meta["dtype"])
        u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
        return (u << 16).view(np.float32).reshape(meta["shape"]).astype(np.float64)
idx = json.load(open(f"{MDIR}/model.safetensors.index.json"))["weight_map"]
shards = {}
def get(name):
    fn = idx[name]
    if fn not in shards: shards[fn] = Shard(f"{MDIR}/{fn}")
    return shards[fn].read64(name)
small = {}
def rmsnorm(x, w):
    return x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)) * w
inv_freq = THETA ** (-np.arange(0, HD, 2, dtype=np.float64) / HD)
def rope(x, pos):
    # x [..., HD]; positions pos [...]
    ang = np.outer(pos, inv_freq)                     # [P, 64]
    emb = np.concatenate([ang, ang], axis=-1)          # [P, 128]
    cos = np.cos(emb)[..., None, :]; sin = np.sin(emb)[..., None, :]
    xh = x.reshape(*x.shape[:-1], 1, HD) if False else x
    xr = x.reshape(-1, x.shape[-2], HD)
    c = np.cos(emb)[:, None, :]; s = np.sin(emb)[:, None, :]
    rot = np.concatenate([-xr[..., HD//2:], xr[..., :HD//2]], axis=-1)
    out = xr * c + rot * s
    return out.reshape(x.shape)
def load_layer(i):
    # streamed per use and dropped by the caller: retaining all 36 layers
    # in fp64 is ~25 GB and systemd-oomd killed the first attempt at 47 s.
    lp = f"model.layers.{i}"
    return {"in_ln": get(f"{lp}.input_layernorm.weight"), "post_ln": get(f"{lp}.post_attention_layernorm.weight"),
            "q": get(f"{lp}.self_attn.q_proj.weight"), "k": get(f"{lp}.self_attn.k_proj.weight"),
            "v": get(f"{lp}.self_attn.v_proj.weight"), "o": get(f"{lp}.self_attn.o_proj.weight"),
            "q_b": get(f"{lp}.self_attn.q_proj.bias"), "k_b": get(f"{lp}.self_attn.k_proj.bias"),
            "v_b": get(f"{lp}.self_attn.v_proj.bias"),
            "gate": get(f"{lp}.mlp.gate_proj.weight"), "up": get(f"{lp}.mlp.up_proj.weight"),
            "down": get(f"{lp}.mlp.down_proj.weight")}
def forward(ids, gen_steps):
    P = len(ids)
    emb_w = get("model.embed_tokens.weight")
    x = emb_w[np.array(ids)]                            # [P, H] fp64
    Kc = [None] * L; Vc = [None] * L
    seq = list(ids)
    def layer_forward(xin, pos_offset, layer_w):
        q = xin @ layer_w["q"].T + layer_w["q_b"]
        k = xin @ layer_w["k"].T + layer_w["k_b"]
        v = xin @ layer_w["v"].T + layer_w["v_b"]
        P_ = xin.shape[0]
        pos = np.arange(pos_offset, pos_offset + P_)
        q = rope(q.reshape(P_, NH, HD), pos).reshape(P_, NH, HD)
        k = rope(k.reshape(P_, NKV, HD), pos).reshape(P_, NKV, HD)
        v = v.reshape(P_, NKV, HD)
        return q, k, v
    # prefill (batched, causal)
    h = x
    for i in range(L):
        lw = load_layer(i)
        xn = rmsnorm(h, lw["in_ln"])
        q, k, v = layer_forward(xn, 0, lw)
        Kc[i] = k.copy(); Vc[i] = v.copy()
        S = k.shape[0]
        qg = q.reshape(P, NKV, NH // NKV, HD)
        scores = np.einsum("pghd,sgd->pghs", qg, k) / np.sqrt(HD)
        mask = np.triu(np.ones((P, S), dtype=bool), k=1)
        scores = np.where(mask[:, None, None, :], -np.inf, scores)
        scores = scores - scores.max(axis=-1, keepdims=True)
        ex = np.exp(scores); attn = ex / ex.sum(axis=-1, keepdims=True)
        ao = np.einsum("pghs,sgd->pghd", attn, v).reshape(P, H)
        h = h + ao @ lw["o"].T
        xn2 = rmsnorm(h, lw["post_ln"])
        g = xn2 @ lw["gate"].T; u = xn2 @ lw["up"].T
        act = (g / (1.0 + np.exp(-g))) * u
        h = h + act @ lw["down"].T
        del lw
    logits = rmsnorm(h[-1:], get("model.norm.weight")) @ emb_w.T
    nxt = int(np.argmax(logits[0]))
    seq.append(nxt); argmaxes = [nxt]
    # decode steps (layer weights re-streamed per step -- see load_layer note)
    for step in range(gen_steps - 1):
        pos = len(seq) - 1
        h1 = emb_w[np.array([seq[-1]])]
        for i in range(L):
            lw = load_layer(i)
            xn = rmsnorm(h1, lw["in_ln"])
            q, k, v = layer_forward(xn, pos, lw)
            Kc[i] = np.concatenate([Kc[i], k], axis=0); Vc[i] = np.concatenate([Vc[i], v], axis=0)
            S = Kc[i].shape[0]
            qg = q.reshape(1, NKV, NH // NKV, HD)
            scores = np.einsum("pghd,sgd->pghs", qg, Kc[i]) / np.sqrt(HD)
            scores = scores - scores.max(axis=-1, keepdims=True)
            ex = np.exp(scores); attn = ex / ex.sum(axis=-1, keepdims=True)
            ao = np.einsum("pghs,sgd->pghd", attn, Vc[i]).reshape(1, H)
            h1 = h1 + ao @ lw["o"].T
            xn2 = rmsnorm(h1, lw["post_ln"])
            g = xn2 @ lw["gate"].T; u = xn2 @ lw["up"].T
            act = (g / (1.0 + np.exp(-g))) * u
            h1 = h1 + act @ lw["down"].T
            del lw
        logits = rmsnorm(h1, get("model.norm.weight")) @ emb_w.T
        nxt = int(np.argmax(logits[0]))
        seq.append(nxt); argmaxes.append(nxt)
    return seq, argmaxes
prompts = json.load(open(f"{D}/prompts.json"))["prompts"]
out = {}
for pi, pr in enumerate(prompts):
    seq, argmaxes = forward(pr["ids"], 8)
    out[f"p{pi}"] = {"prompt_len": len(pr["ids"]), "argmaxes": argmaxes, "seq": seq}
    print(f"REF p{pi} prompt_len={len(pr['ids'])} argmaxes={argmaxes}", flush=True)
json.dump(out, open(f"{D}/cpu_ref.json", "w"))
print("REF DONE", flush=True)
'''
open(f"{D}/cpu_ref.py", "w").write(REF)
hb("CPU FP64 reference running (background-parallel with nothing else on GPU)")
rc, o = run(f"/usr/bin/python3 {D}/cpu_ref.py 2>&1", timeout=3000)
for ln in o.splitlines():
    if ln.startswith(("REF", "Traceback")) or "Error" in ln:
        out(ln[:500])
out(f"REF rc={rc}")
if rc != 0:
    out("RSLT e2e PARTIAL (CPU ref failed; GPU bench still runs, sanity check downgraded)")

# ---------------- the torch generation loop ----------------
GEN = r'''
import ctypes, json, os, sys, time
import numpy as np
import torch
ROUTE = sys.argv[1]; MODE = sys.argv[2]
D = "/home/user/hip-kernel/b5"; W = f"{D}/weights"
H, L, NH, NKV, HD, INTER, VOCAB = 2048, 36, 16, 2, 128, 11008, 151936
EPS = 1e-6; THETA = 1000000.0
dev = "cuda"
name = torch.cuda.get_device_name(0)
assert "5700" in name, f"ABORT not the 5700: {name}"
lib = ctypes.CDLL(f"{D}/libb8x2_b5.so")
lib.b8x2_linear.restype = ctypes.c_int
lib.b8x2_linear.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3
lib.carrier_linear.restype = ctypes.c_int
lib.carrier_linear.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3
lib.carrier_create.restype = ctypes.c_void_p
lib.b8x2_dequantize.restype = ctypes.c_int
lib.b8x2_dequantize.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
lib.b8x2_sync.restype = ctypes.c_int
hh = lib.carrier_create() if ROUTE == "carrier" else None
man = json.load(open(f"{W}/manifest.json"))
tags = ["embed"] + [f"L{i}_{s}" for i in range(L) for s in ("q", "k", "v", "o", "gate", "up", "down")]
WDEV = {}
for tag in tags:
    M, K = man[tag]["shape"]
    if ROUTE == "ours":
        raw = np.fromfile(f"{W}/{tag}.b8x2.bin", dtype=np.uint8)
        assert raw.size == man[tag]["packed_bytes"], tag
        WDEV[tag] = torch.from_numpy(raw.copy()).to(dev)
    else:
        raw = np.fromfile(f"{W}/{tag}.f16.bin", dtype=np.float16).reshape(M, K)
        WDEV[tag] = torch.from_numpy(raw.copy()).to(dev)
small = np.load(f"{W}/small.npz")
SM = {k: torch.from_numpy(small[k].astype(np.float32)).to(dev) for k in small.files}
# embedding lookup image: ours -> one-time dequantize of the packed embed; carrier -> the fp16 tensor
if ROUTE == "ours":
    EMB = torch.empty((VOCAB, H), dtype=torch.float16, device=dev)
    rc = lib.b8x2_dequantize(WDEV["embed"].data_ptr(), EMB.data_ptr(), VOCAB, H)
    assert rc == 0, f"dequantize rc={rc}"
else:
    EMB = WDEV["embed"]
def lin(x, tag):
    M, K = man[tag]["shape"]
    N = x.shape[0]
    y = torch.empty((N, M), dtype=torch.float32, device=dev)
    if ROUTE == "ours":
        rc = lib.b8x2_linear(x.data_ptr(), WDEV[tag].data_ptr(), y.data_ptr(), N, K, M)
    else:
        rc = lib.carrier_linear(hh, WDEV[tag].data_ptr(), x.data_ptr(), y.data_ptr(), N, K, M)
    assert rc == 0, f"linear {tag} rc={rc}"
    return y
def rmsnorm(x, w):
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + EPS) * w
inv_freq = THETA ** (-torch.arange(0, HD, 2, dtype=torch.float32) / HD)
def rope(x, pos0):
    # x [P, heads, HD]; positions pos0..pos0+P-1
    P = x.shape[0]
    pos = torch.arange(pos0, pos0 + P, dtype=torch.float32, device=dev)
    ang = torch.outer(pos, inv_freq.to(dev))            # [P, 64]
    emb = torch.cat([ang, ang], dim=-1)                  # [P, 128]
    cos = emb.cos().view(P, 1, HD); sin = emb.sin().view(P, 1, HD)
    rot = torch.cat([-x[..., HD // 2:], x[..., :HD // 2]], dim=-1)
    return x * cos + rot * sin
def attend(q, k, v, Kc, Vc, causal):
    # q [P, NH, HD], k/v [P, NKV, HD]; Kc/Vc: cached [S, NKV, HD] incl. current
    P = q.shape[0]
    qg = q.view(P, NKV, NH // NKV, HD).permute(1, 2, 0, 3)      # [NKV,G,P,HD]
    Kp = Kc.permute(1, 0, 2).unsqueeze(1).unsqueeze(2)          # [NKV,1,1,S,HD]
    scores = (qg.unsqueeze(3) * Kp).sum(-1) / (HD ** 0.5)      # [NKV,G,P,S]
    if causal:
        S = Kc.shape[0]
        mask = torch.triu(torch.ones(P, S, dtype=torch.bool, device=dev), diagonal=S - P + 1)
        scores = scores.masked_fill(mask, float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    Vp = Vc.permute(1, 0, 2).unsqueeze(1).unsqueeze(2)          # [NKV,1,1,S,HD]
    ao = (attn.unsqueeze(-1) * Vp).sum(3)                       # [NKV,G,P,HD]
    return ao.permute(2, 0, 1, 3).reshape(P, H)
def layer(i, h, pos0, Kc, Vc):
    xn = rmsnorm(h, SM[f"L{i}_in_ln"])
    q = (lin(xn, f"L{i}_q") + SM[f"L{i}_q_b"]).view(-1, NH, HD)
    k = (lin(xn, f"L{i}_k") + SM[f"L{i}_k_b"]).view(-1, NKV, HD)
    v = (lin(xn, f"L{i}_v") + SM[f"L{i}_v_b"]).view(-1, NKV, HD)
    q = rope(q, pos0); k = rope(k, pos0)
    Kc = k if Kc is None else torch.cat([Kc, k], dim=0)
    Vc = v if Vc is None else torch.cat([Vc, v], dim=0)
    h = h + lin(attend(q, k, v, Kc, Vc, causal=(h.shape[0] > 1)), f"L{i}_o")
    xn2 = rmsnorm(h, SM[f"L{i}_post_ln"])
    g = lin(xn2, f"L{i}_gate"); u = lin(xn2, f"L{i}_up")
    h = h + lin(torch.nn.functional.silu(g) * u, f"L{i}_down")
    return h, Kc, Vc
def generate(ids, gen_tokens):
    Kc = [None] * L; Vc = [None] * L
    torch.cuda.synchronize(); t0 = time.perf_counter()
    h = EMB[torch.tensor(ids, device=dev)].float()
    for i in range(L):
        h, Kc[i], Vc[i] = layer(i, h, 0, Kc[i], Vc[i])
    logits = lin(rmsnorm(h[-1:], SM["final_norm"]), "embed")
    torch.cuda.synchronize(); t1 = time.perf_counter()
    nxt = int(torch.argmax(logits[0]).item())
    seq = list(ids) + [nxt]
    tok_times = []
    for step in range(gen_tokens - 1):
        torch.cuda.synchronize(); ts = time.perf_counter()
        h = EMB[torch.tensor([seq[-1]], device=dev)].float()
        for i in range(L):
            h, Kc[i], Vc[i] = layer(i, h, len(seq) - 1, Kc[i], Vc[i])
        logits = lin(rmsnorm(h, SM["final_norm"]), "embed")
        nxt = int(torch.argmax(logits[0]).item())
        torch.cuda.synchronize(); te = time.perf_counter()
        tok_times.append(te - ts)
        seq.append(nxt)
    return seq, (t1 - t0), tok_times
prompts = json.load(open(f"{D}/prompts.json"))["prompts"]
result = {"route": ROUTE, "device": name, "prompts": []}
for pi, pr in enumerate(prompts):
    ids = pr["ids"]
    if MODE == "check":
        seq, pre, tt = generate(ids, 8)
        result["prompts"].append({"prompt_len": len(ids), "seq": seq, "argmaxes": seq[len(ids):]})
    else:
        pres = []
        for _ in range(3):
            _, pre, _ = generate(ids, 1)
            pres.append(pre)
        seq, pre, tt = generate(ids, 64)
        seq2, pre2, tt2 = generate(ids, 64)
        assert seq == seq2, f"greedy repeat mismatch p{pi}"
        result["prompts"].append({
            "prompt_len": len(ids), "prefill_ms_median": sorted(pres)[1] * 1000,
            "decode_tok_s_run1": 63 / sum(tt), "decode_tok_s_run2": 63 / sum(tt2),
            "per_token_ms_median": sorted(tt)[len(tt) // 2] * 1000,
            "seq": seq, "eos_positions": [j for j, t in enumerate(seq[len(ids):]) if t == 151645]})
print("RESULT " + json.dumps(result), flush=True)
'''
open(f"{D}/gen_loop.py", "w").write(GEN)
GENENV = {"PYTHONPATH": f"{HOME}/src/pytorch", "HIP_VISIBLE_DEVICES": "1",
          "LD_PRELOAD": f"{RB}/lib/librocblas.so", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
PY = f"{HOME}/venv-torch-build/bin/python"

hb("sanity check runs (8 tokens, both routes)")
checks = {}
for route in ("ours", "carrier"):
    rc, o = run(f"{PY} {D}/gen_loop.py {route} check 2>&1", timeout=1800, env=GENENV)
    for ln in o.splitlines():
        if ln.startswith("RESULT "):
            checks[route] = json.loads(ln[7:])
        if "Error" in ln or "error" in ln or "ABORT" in ln:
            out(f"CHECKWARN {route} " + ln[:250])
    out(f"CHECK {route} rc={rc} got={route in checks}")
    if route in checks:
        for pi, pr in enumerate(checks[route]["prompts"]):
            out(f"CHECK {route} p{pi} argmaxes={pr['argmaxes']}")
try:
    ref = json.load(open(f"{D}/cpu_ref.json"))
    for route in ("ours", "carrier"):
        if route in checks:
            for pi in range(2):
                refa = ref[f"p{pi}"]["argmaxes"]
                mine = checks[route]["prompts"][pi]["argmaxes"]
                agree = sum(1 for a, b in zip(refa, mine) if a == b)
                first_diff = next((j for j, (a, b) in enumerate(zip(refa, mine)) if a != b), None)
                out(f"AGREE {route} p{pi}: {agree}/8 argmax match vs FP64 ref; first_diff_step={first_diff}")
except Exception as ex:
    out(f"AGREE NOT_RUN ({ex!r})")

hb("bench: 3 interleaved rounds x (ours, carrier), alternating order")
allres = {"ours": [], "carrier": []}
for rep in range(3):
    order = ("ours", "carrier") if rep % 2 == 0 else ("carrier", "ours")
    for route in order:
        rc, o = run(f"{PY} {D}/gen_loop.py {route} bench 2>&1", timeout=1800, env=GENENV)
        got = None
        for ln in o.splitlines():
            if ln.startswith("RESULT "):
                got = json.loads(ln[7:])
            if "Error" in ln or "ABORT" in ln or "AssertionError" in ln:
                out(f"BENCHWARN {route} rep{rep} " + ln[:250])
        out(f"BENCH {route} rep{rep} rc={rc} got={got is not None}")
        if got:
            allres[route].append(got)
            for pi, pr in enumerate(got["prompts"]):
                out(f"BENCH {route} rep{rep} p{pi} prompt_len={pr['prompt_len']} prefill_ms={pr['prefill_ms_median']:.2f} "
                    f"decode_tok_s={pr['decode_tok_s_run1']:.2f}/{pr['decode_tok_s_run2']:.2f} per_tok_ms_med={pr['per_token_ms_median']:.2f} eos={pr['eos_positions']}")
        hb(f"bench rep{rep} {route} done")
for route in ("ours", "carrier"):
    rs = allres[route]
    if rs:
        for pi in range(2):
            dt = [r["prompts"][pi]["decode_tok_s_run1"] for r in rs] + [r["prompts"][pi]["decode_tok_s_run2"] for r in rs]
            pf = [r["prompts"][pi]["prefill_ms_median"] for r in rs]
            plen = rs[0]["prompts"][pi]["prompt_len"]
            out(f"SUMMARY {route} p{pi} decode_tok_s_median={statistics.median(dt):.2f} runs={[round(x,2) for x in dt]} "
                f"prefill_ms_median={statistics.median(pf):.2f} prompt_tok_s={plen / (statistics.median(pf) / 1000):.1f}")
        s0 = rs[0]["prompts"][0]["seq"]
        out(f"GENSEQ {route} p0 first tokens after prompt: {s0[len(s0)-64:][:20]}")
if allres["ours"] and allres["carrier"]:
    for pi in range(2):
        o_dt = statistics.median([r["prompts"][pi]["decode_tok_s_run1"] for r in allres["ours"]] + [r["prompts"][pi]["decode_tok_s_run2"] for r in allres["ours"]])
        c_dt = statistics.median([r["prompts"][pi]["decode_tok_s_run1"] for r in allres["carrier"]] + [r["prompts"][pi]["decode_tok_s_run2"] for r in allres["carrier"]])
        o_pf = statistics.median([r["prompts"][pi]["prefill_ms_median"] for r in allres["ours"]])
        c_pf = statistics.median([r["prompts"][pi]["prefill_ms_median"] for r in allres["carrier"]])
        out(f"RATIO p{pi} decode ours/carrier = {o_dt/c_dt:.2f}x ; prefill_time carrier/ours = {c_pf/o_pf:.2f}x")

NET_STOP.set(); nth.join(timeout=5)
out(f"NETWATCH baseline peers at job start (infrastructure, excluded): {sorted(NET_BASE)}")
if NET:
    for d in sorted(NET):
        out("NETWATCH NEW non-loopback established during job: " + d)
else:
    out("NETWATCH: zero NEW non-loopback established connections appeared during the job (baseline set excluded)")
CLK_STOP.set(); th.join(timeout=5)
if CLK:
    cs = sorted(CLK)
    n2000 = sum(1 for v in CLK if v >= 2000)
    out(f"CLKLOAD 5700 sclk (sysfs active level) whole job: n={len(cs)} min={cs[0]} median={cs[len(cs)//2]} max={cs[-1]} MHz frac>=2000MHz={n2000/len(CLK):.2f}")
else:
    out("CLKLOAD NO SAMPLES CAPTURED")
hb("B5-e2e DONE")
out("[done] B5-e2e")
