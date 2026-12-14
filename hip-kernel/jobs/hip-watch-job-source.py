#!/usr/bin/env python3
"""Read-only: dump the structure of joe-link-linux.py — route handlers,
data-file paths for /grid and /livetest, and where the watch HTML lives."""
import subprocess, time

def out(s=""): print(s, flush=True)
def run(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return f"ERR {e}"

SRC = "/home/user/joe-link/joe-link-linux.py"
out("SIZE " + run(f"wc -lc {SRC}").strip())
out("ROUTES " + run(f"grep -n 'def \\|path ==\\|path.startswith\\|/watch\\|/grid\\|/livetest\\|/hip' {SRC} | head -80").strip().replace("\n", " | ")[:3500])
out("FILES " + run(f"grep -n 'json.load\\|open(\\|\\.json' {SRC} | head -60").strip().replace("\n", " | ")[:3500])
print("[done] source", flush=True)
