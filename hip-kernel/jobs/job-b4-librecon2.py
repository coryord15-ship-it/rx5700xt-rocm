#!/usr/bin/env python3
import subprocess
def run(cmd, timeout=60):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout or "") + (r.stderr or "")
p = "/home/user/hip-kernel/b3/b8x2_lib.cpp"
print(run(f"sed -n '249,360p' {p}"), flush=True)
print("[done] B4-librecon2", flush=True)
