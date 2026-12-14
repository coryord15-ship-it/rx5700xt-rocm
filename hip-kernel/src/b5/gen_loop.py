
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
