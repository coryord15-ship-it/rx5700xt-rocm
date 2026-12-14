#!/usr/bin/env python3
import subprocess
def run(cmd, timeout=60):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout or "") + (r.stderr or "")
for t in ("A", "C"):
    o = run(f"head -c 900 /home/user/hip-kernel/b4sdwa/cc_probef{t}.log")
    print(f"FLAG{t}LOG-BEGIN\n{o}\nFLAG{t}LOG-END", flush=True)
print("[done] B4-flaglogs", flush=True)
