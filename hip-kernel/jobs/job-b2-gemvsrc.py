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
out(f"[hb] {time.strftime('%H:%M:%S')} gemvsrc start")
rc, o = run("grep -n '__global__\\|struct Block\\|using\\|#define\\|gemv\\|GEMV' /home/user/hip-kernel/v1/b8x2_v1.hip.cpp | head -40")
out("GREPS:\n" + o[:3000])
rc, o = run("awk '/gemv|GEMV/{print NR\": \"$0}' /home/user/hip-kernel/v1/b8x2_v1.hip.cpp | head; echo ===; grep -n 'int main' /home/user/hip-kernel/v1/b8x2_v1.hip.cpp")
out("MAINLINE:\n" + o[:800])
out("[done] B2-gemvsrc")
