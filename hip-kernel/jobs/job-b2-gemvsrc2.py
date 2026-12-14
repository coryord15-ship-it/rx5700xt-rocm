#!/usr/bin/env python3
import os, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
def out(s=""): print(s, flush=True)
def run(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
out(f"[hb] {time.strftime('%H:%M:%S')} gemvsrc2 start")
rc, o = run("sed -n '1,95p' /home/user/hip-kernel/v1/b8x2_v1.hip.cpp")
out("SRC-BEGIN\n" + o[:5500] + "\nSRC-END")
out("[done] B2-gemvsrc2")
