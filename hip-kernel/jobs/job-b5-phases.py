#!/usr/bin/env python3
"""HIP goal Phase B5, job phases (item 0): flip the watch-page checklist in
~/joe-link/hip-phases.json -- B4 -> done (headline: SDWA exact, k17 cell
2.21x, GEMV stays 320 GB/s), B5 -> running. Then verify via the local /hip
endpoint. No GPU work."""
import json, os, subprocess, time
os.nice(10)
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
hb("B5-phases start")
p = "/home/user/joe-link/hip-phases.json"
d = json.load(open(p))
for it in d["items"]:
    if it["name"].startswith("B4"):
        it["state"] = "done"
        it["note"] = ("SDWA sign-correction proven EXACT on silicon (block probe bad=0 over 1M+ cases); "
                      "asm GEMM graded at kernel-error scale at all shapes. Op-level swap at the k17 cell: "
                      "2.21x faster (0.4705 -> 0.2130 ms), all other cells unchanged. GEMV stays ~320 GB/s "
                      "(v3+__ldg combo no gain).")
    if it["name"].startswith("B5"):
        it["state"] = "running"
        it["note"] = ("IN PROGRESS: lib thin-M routing fix, then a real greedy generation loop for the "
                      "pristine Qwen2.5-3B bed with every linear through the B8-X2 op vs the same loop on "
                      "FP16-carrier linears. No tok/s figure exists until this runs.")
d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
json.dump(d, open(p, "w"), indent=1)
out("WROTE " + p)
r = subprocess.run("curl -s http://127.0.0.1:8799/hip", shell=True, capture_output=True, text=True, timeout=30)
o = (r.stdout or "") + (r.stderr or "")
out("HIP ENDPOINT (first 1200 chars):")
out(o[:1200])
for probe in ["B4", "B5", "done", "running"]:
    out(f"contains {probe!r}: {probe in o}")
hb("done")
