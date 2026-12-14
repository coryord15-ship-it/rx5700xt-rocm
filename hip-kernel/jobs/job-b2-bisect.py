#!/usr/bin/env python3
import os, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
D = f"{HOME}/hip-kernel/b2gemv"
RB = f"{HOME}/rocblas-gfx1010-install"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=300, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
out(f"[hb] {time.strftime('%H:%M:%S')} bisect start")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
env = {"HIP_VISIBLE_DEVICES": "0,1,2"}
# 1. gemm job binary built 21:43 - does it still run NOW?
rc, o = run(f"{HOME}/hip-kernel/b2gemm/b8x2_b2 2>&1 | head -6", timeout=600, env=env)
out(f"OLD-GEMM-BINARY rc={rc} :: " + o.strip().replace("\n", " | ")[:400])
# 2. rebuild mini2 with the gemm job's link line (hipblas + from-source rocblas)
rc, o = run(f"hipcc -O3 --offload-arch=gfx1010 -o {D}/mini2l {D}/mini2.hip.cpp -I/opt/rocm-7.2.4/include -L/opt/rocm-7.2.4/lib -lhipblas -L{RB}/lib -lrocblas -Wl,-rpath,{RB}/lib -Wl,-rpath,/opt/rocm-7.2.4/lib 2>&1 | grep -E 'error' | head -5; ls -la {D}/mini2l 2>/dev/null", timeout=600)
out("BUILD-LINKED " + o.strip().replace("\n", " | ")[:250])
if os.path.exists(f"{D}/mini2l"):
    rc, o = run(f"{D}/mini2l 2 2>&1", timeout=300, env=env)
    out(f"MINI2L mode2 rc={rc} :: " + o.strip().replace("\n", " | ")[:450])
out("[done] B2-bisect")
