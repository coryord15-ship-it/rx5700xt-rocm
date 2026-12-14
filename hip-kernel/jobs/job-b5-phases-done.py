#!/usr/bin/env python3
"""HIP B5 phases-done: flip the watch-page checklist B5 -> done with the
measured headline (the owner's standing rule: the page stays current as phases
flip). Verify via the local /hip endpoint. No GPU work."""
import json, os, subprocess, time
os.nice(10)
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
hb("B5-phases-done start")
p = "/home/user/joe-link/hip-phases.json"
d = json.load(open(p))
for it in d["items"]:
    if it["name"].startswith("B5"):
        it["state"] = "done"
        it["note"] = ("DONE: end-to-end greedy generation on the pristine Qwen2.5-3B bed, every linear "
                      "through the B8-X2 op vs the same loop on FP16-carrier linears -- decode 46.4 vs "
                      "4.0 tok/s (11.6x), both routes matching the FP64 reference argmax 8/8 on both "
                      "prompts. Prefill 4.9x / 1.9x faster (5 / 42-token prompts).")
d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
json.dump(d, open(p, "w"), indent=1)
out("WROTE " + p)
r = subprocess.run("curl -s http://127.0.0.1:8799/hip", shell=True, capture_output=True, text=True, timeout=30)
o = (r.stdout or "") + (r.stderr or "")
i = o.find('"name": "B5')
out("HIP B5 ENTRY: " + o[i:i + 430])
hb("done")
