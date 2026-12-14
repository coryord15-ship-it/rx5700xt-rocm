#!/usr/bin/env python3
"""HIP B5 decode: turn the e2e job's reported p0 token ids into text with
the same pure-python BPE decoder (round-trip-verified in the e2e job)."""
import os, subprocess, time
os.nice(10)
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
hb("B5-decode start")
IMPL = r'''
import importlib.util
spec = importlib.util.spec_from_file_location("tok", "/home/user/hip-kernel/b5/tokenizer.py")
# tokenizer.py runs its prompt block at import; capture only the functions by exec of the top part
src = open("/home/user/hip-kernel/b5/tokenizer.py").read()
head = src.split("PROMPTS =")[0]
g = {}
exec(head, g)
decode = g["decode"]
prompt = [785, 6722, 315, 9625, 374]
gen = [12095, 13, 12095, 374, 7407, 304, 279, 10200, 315, 9625, 13, 576, 468, 3092, 301, 21938, 374, 7407, 304, 12095]
print("PROMPT TEXT: " + repr(decode(prompt)))
print("GEN TEXT (first 20 generated tokens): " + repr(decode(gen)))
print("FULL: " + repr(decode(prompt + gen)))
'''
open("/tmp/b5_dec.py", "w").write(IMPL)
r = subprocess.run("/usr/bin/python3 /tmp/b5_dec.py 2>&1", shell=True, capture_output=True, text=True, timeout=120)
for ln in (r.stdout + r.stderr).splitlines():
    out(ln[:600])
out(f"rc={r.returncode}")
hb("done")
