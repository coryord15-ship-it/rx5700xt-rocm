#!/usr/bin/env python3
import os, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=600, env=None):
    e = dict(os.environ)
    e.pop("HIP_VISIBLE_DEVICES", None)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
out(f"[hb] {time.strftime('%H:%M:%S')} bisect3 start")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
# GPU health first
rc, o = run("rocm-smi --showuse --showtemp 2>&1 | head -30")
out("SMI :: " + o.strip().replace("\n", " | ")[:600])
rc, o = run("sudo -n dmesg 2>/dev/null | grep -iE 'amdgpu|kfd|gpu.*(fault|reset|hang)|VM_L2|page fault' | tail -15; echo ---; ls /home/user/hip-kernel/v1/")
out("DMESG :: " + o.strip().replace("\n", " | ")[:900])
# B1 prebuilt binary full run (worked in the 21:24 canary)
rc, o = run(f"{HOME}/hip-kernel/v1/b8x2_v1 2>&1 | tail -12", timeout=900)
out(f"B1-PREBUILT rc={rc} :: " + o.strip().replace("\n", " | ")[:800])
out("[done] B2-bisect3")
