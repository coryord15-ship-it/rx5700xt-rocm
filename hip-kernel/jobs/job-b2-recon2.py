#!/usr/bin/env python3
import os, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
D = "/home/user/hip-kernel/b2recon"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=300):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
out(f"[hb] {time.strftime('%H:%M:%S')} recon2 start")
LLVM = "/opt/rocm-7.2.4/llvm/bin"
rc, o = run(f"cd {D} && {LLVM}/clang++ -x hip --cuda-device-only --offload-arch=gfx1010 --rocm-path=/opt/rocm-7.2.4 -O3 -S add4.cpp -o add4.s 2>&1; ls -la add4.s 2>/dev/null")
out("EMIT-S rc=%d :: %s" % (rc, o.strip().replace("\n", " | ")[:400]))
if os.path.exists(f"{D}/add4.s"):
    txt = open(f"{D}/add4.s").read()
    out(f"ASMFILE chars={len(txt)}")
    out("===ADD4S-BEGIN===")
    out(txt[:6000])
    out("===ADD4S-END===")
out(f"[hb] {time.strftime('%H:%M:%S')} recon2 DONE")
out("[done] B2-recon2")
