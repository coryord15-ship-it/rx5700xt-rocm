#!/usr/bin/env python3
import os, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
D = f"{HOME}/hip-kernel/b2gemv"
A = f"{HOME}/hip-kernel/b2asmk"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=300, env=None):
    e = dict(os.environ)
    e.pop("HIP_VISIBLE_DEVICES", None)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
out(f"[hb] {time.strftime('%H:%M:%S')} bisect5 start")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
# 1. module-API launches still alive? (asmk host3, worked at 21:53)
rc, o = run(f"{A}/host3 {A} 2>&1", timeout=120)
out(f"MODULE-HOST3 rc={rc} :: " + " | ".join(l for l in o.splitlines() if l.startswith(('RSLT','DEVICE')))[:450])
# 2. multi-arch fatbin trivial kernel on device 1
rc, o = run(f"hipcc -O3 --offload-arch=gfx1010 --offload-arch=gfx1201 -o {D}/triv2 {D}/triv.cpp 2>&1 | grep -E 'error' | head -3; ls -la {D}/triv2 2>/dev/null", timeout=600)
out("BUILD2 " + o.strip().replace("\n", " | ")[:200])
if os.path.exists(f"{D}/triv2"):
    rc, o = run(f"{D}/triv2 2>&1", timeout=120)
    out(f"TRIV2 rc={rc} :: " + o.strip().replace("\n", " | ")[:450])
out("[done] B2-bisect5")
