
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
