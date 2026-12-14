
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
