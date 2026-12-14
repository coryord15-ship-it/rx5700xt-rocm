#!/usr/bin/env python3
"""B1b probe: dot4 emission (fixed plumbing) + carrier API options (hipblas/rocblas + lt enums)."""
import os, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"; D = f"{HOME}/hip-kernel/v1"
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=300, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
def compile_(args, tag):
    rc, o = run(f"hipcc {args} > {D}/cc-{tag}.log 2>&1; echo rc=$?; grep -E 'error|Error' {D}/cc-{tag}.log | head -6", timeout=300)
    return o.strip()[:700]

hb("B1b start")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
out("ASM: " + compile_(f"-O2 --offload-arch=gfx1010 -DTRY_ASM -o {D}/dot4_asm {D}/dot4.hip.cpp", "asm"))
rc, o = run(f"{D}/dot4_asm", timeout=60, env={"HIP_VISIBLE_DEVICES": "1"})
out("ASM RUN " + o.strip().replace("\n", " | ")[:300])
out("BUILTIN: " + compile_(f"-O2 --offload-arch=gfx1010 -DTRY_BUILTIN_ATTR -Xclang -target-feature -Xclang +dot1-insts -o {D}/dot4_builtin {D}/dot4.hip.cpp", "builtin"))
rc, o = run(f"{D}/dot4_builtin", timeout=60, env={"HIP_VISIBLE_DEVICES": "1"})
out("BUILTIN RUN " + o.strip().replace("\n", " | ")[:300])

hb("carrier API options")
rc, o = run("ls /home/user/rocblas-gfx1010-install/lib/ | head; ls /home/user/rocblas-gfx1010-install/include/ 2>/dev/null | head")
out("ROCBLAS INSTALL " + o.strip().replace("\n", " | ")[:600])
rc, o = run("find /home/user/rocblas-gfx1010-install/include -name 'hipblas*.h' 2>/dev/null | head -5; find /opt/rocm-7.2.4/include -maxdepth 2 -name 'hipblas.h' 2>/dev/null")
out("HIPBLAS HDR " + o.strip().replace("\n", " | ")[:500])
rc, o = run("grep -rn 'PERF_MODEL\\|MatmulPreferenceCreate' /home/user/hipblaslt-gfx1010-install/include/hipblaslt/hipblaslt-types.h /home/user/hipblaslt-gfx1010-install/include/hipblaslt/hipblaslt.h 2>/dev/null | head -8; grep -rn 'HIPBLAS_COMPUTE_32F\\b' /home/user/hipblaslt-gfx1010-install/include/ 2>/dev/null | head -3")
out("LT TYPES " + o.strip().replace("\n", " | ")[:900])
hb("B1b DONE")
out("[done] B1b")
