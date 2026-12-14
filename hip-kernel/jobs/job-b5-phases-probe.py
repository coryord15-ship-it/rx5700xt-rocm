#!/usr/bin/env python3
"""HIP goal Phase B5, job phases-probe (item 0, step 1): print the current
~/joe-link/hip-phases.json verbatim so the flip job can be written against
the real schema. Read-only; no GPU work."""
import os, time
os.nice(10)
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
hb("B5-phases-probe start")
p = "/home/user/joe-link/hip-phases.json"
try:
    txt = open(p).read()
    out(f"FILE {p} bytes={len(txt)}")
    out(txt)
except Exception as e:
    out(f"READ FAIL: {e!r}")
hb("done")
