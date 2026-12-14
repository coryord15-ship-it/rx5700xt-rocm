#!/usr/bin/env python3
import os, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
D = f"{HOME}/hip-kernel/b2gemv"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=300, env=None, unset_env=False):
    e = dict(os.environ)
    if unset_env: e.pop("HIP_VISIBLE_DEVICES", None)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
out(f"[hb] {time.strftime('%H:%M:%S')} bisect2 start")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
out("ENV HIP_VISIBLE_DEVICES in job env: %r" % os.environ.get("HIP_VISIBLE_DEVICES"))
# A. old gemm binary, NO env var (native config as in its 21:43 run)
rc, o = run(f"{HOME}/hip-kernel/b2gemm/b8x2_b2 2>&1 | head -8", timeout=600, unset_env=True)
out(f"A OLD-GEMM noenv rc={rc} :: " + o.strip().replace("\n", " | ")[:450])
# B. mini2 mode 2, NO env var
rc, o = run(f"{D}/mini2 2 2>&1", timeout=300, unset_env=True)
out(f"B MINI2 noenv rc={rc} :: " + o.strip().replace("\n", " | ")[:450])
# C. mini2 mode 2, env explicitly set
rc, o = run(f"{D}/mini2 2 2>&1", timeout=300, env={"HIP_VISIBLE_DEVICES": "0,1,2"})
out(f"C MINI2 env012 rc={rc} :: " + o.strip().replace("\n", " | ")[:450])
out("[done] B2-bisect2")
