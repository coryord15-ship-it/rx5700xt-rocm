#!/usr/bin/env python3
"""HIP B5 recon2: compact re-fetch of what the recon tail truncated --
config.json, python-stack probes, b8x2_linear body (lines 340-425 of the
B4 lib source), b4op dir listing. Read-only, no GPU load."""
import os, subprocess, time
os.nice(10)
HOME = "/home/user"
MODEL = "/mnt/nvme-stage/auth-models/Qwen2.5-3B-Instruct"
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=180):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
hb("B5-recon2 start")
out("CONFIG: " + open(f"{MODEL}/config.json").read().replace("\n", " "))
venv = f"{HOME}/venv-torch-build/bin/python"
probe = ("import importlib.util as u;"
         "print(' '.join(m+('=OK' if u.find_spec(m) else '=NO') for m in "
         "['tokenizers','transformers','safetensors','numpy','accelerate']))")
for label, py in [("VENV", venv), ("SYS", "/usr/bin/python3")]:
    rc, o = run(f"{py} -c \"{probe}\"")
    out(f"{label} rc={rc}: " + o.strip()[:300])
rc, o = run(f"ls {HOME}/hip-kernel/b4op")
out("B4OP FILES: " + o.strip().replace("\n", " "))
rc, o = run(f"sed -n '340,425p' {HOME}/hip-kernel/b4op/b8x2_lib_b4.cpp")
out("LINEAR BODY:\n" + o)
hb("done")
