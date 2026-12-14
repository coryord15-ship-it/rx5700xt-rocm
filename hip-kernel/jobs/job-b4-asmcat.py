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
out(f"[hb] {time.strftime('%H:%M:%S')} asmcat start")
rc, o = run("cat -A /home/user/hip-kernel/b2asmk/k_dot4.s | head -5; echo ===PLAIN===; cat /home/user/hip-kernel/b2asmk/k_dot4.s")
out("DOT4S-BEGIN\n" + o + "\nDOT4S-END")
rc, o = run("cat /home/user/hip-kernel/b2asmk/k_sdwa.s")
out("SDWAS-BEGIN\n" + o + "\nSDWAS-END")
out("[done] B4-asmcat")
