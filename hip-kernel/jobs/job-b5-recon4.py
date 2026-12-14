#!/usr/bin/env python3
"""HIP B5 recon4: B4 build commands + harness interfaces (bench4.cpp and
gradeop.cpp heads, grade.py head). Read-only."""
import os, subprocess, time
os.nice(10)
HOME = "/home/user"
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
hb("B5-recon4 start")
for f in ["cc_libb4.log", "cc_bb4.log", "cc_gb4.log"]:
    rc, o = run(f"head -c 900 {HOME}/hip-kernel/b4op/{f}")
    out(f"== {f} ==\n" + o)
rc, o = run(f"sed -n '1,60p' {HOME}/hip-kernel/b4op/bench4.cpp")
out("== bench4.cpp 1-60 ==\n" + o)
rc, o = run(f"sed -n '1,60p' {HOME}/hip-kernel/b4op/gradeop.cpp")
out("== gradeop.cpp 1-60 ==\n" + o)
rc, o = run(f"sed -n '1,50p' {HOME}/hip-kernel/b4op/grade.py")
out("== grade.py 1-50 ==\n" + o)
hb("done")
