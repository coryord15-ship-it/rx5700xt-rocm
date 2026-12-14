#!/usr/bin/env python3
import subprocess
def run(cmd, timeout=60):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout or "") + (r.stderr or "")
p = "/home/user/hip-kernel/b3/b8x2_lib.cpp"
o = run(f"wc -l {p}; grep -n '__global__\\|extern \"C\"\\|hipModule\\|#include\\|__device__' {p}")
print(o, flush=True)
o = run(f"grep -n 'b8x2_linear' {p} | head; grep -n 'quant' {p} | head -20")
print(o, flush=True)
print("[done] B4-librecon", flush=True)
