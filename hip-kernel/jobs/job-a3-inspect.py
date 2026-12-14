#!/usr/bin/env python3
"""HIP goal Phase A, job A3: recover A2 head, catalog lessons, ggml struct, rocprofv3/v2 test."""
import os, subprocess, time

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=180, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

hb("A3 start")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")

hb("part 1: A2 report head (steps 1-3)")
try:
    lines = open(f"{HOME}/hip-inspect/a2-report.txt").read().splitlines()
    for ln in lines[:95]:
        out(ln[:200])
    out(f"  (a2-report total lines: {len(lines)})")
except Exception as e:
    out("  no a2 report: " + str(e))

hb("part 2: custom-gemm-catalog + lesson mining")
rc, o = run(f"find {HOME}/custom-gemm-catalog -type f | head -40; echo ---; ls {HOME}/capstone 2>/dev/null | head")
out(o.strip()[:2200])
rc, o = run(f"grep -rn 'w128k24\\|W128\\|TILE\\|tile' {HOME}/custom-gemm-catalog --include='*.md' 2>/dev/null | head -25")
out("  catalog tile notes:\n" + o.strip()[:2200])
rc, o = run(f"ls {HOME}/joe-link/jobs/ | grep -E '20261209|20261210' | head -50")
out("  Dec9-10 job dirs:\n" + o.strip()[:2200])

hb("part 3: ggml block_q8_0 struct + load path")
rc, o = run(f"grep -n -B2 -A6 'block_q8_0;' {HOME}/src/llama.cpp/ggml/src/ggml-common.h | head -30")
out(o.strip()[:1600])
rc, o = run(f"grep -n 'vec_dot_q8_0_q8_1(' {HOME}/src/llama.cpp/ggml/src/ggml-cuda/vecdotq.cuh | head -5; grep -n 'dp4a' {HOME}/src/llama.cpp/ggml/src/ggml-cuda/common.cuh | head -5")
out(o.strip()[:1200])

hb("part 4: rocprofv3 (correct syntax) + rocprofv2 pmc on canary")
D = f"{HOME}/hip-inspect"
env1 = {"HIP_VISIBLE_DEVICES": "1"}
rc, o = run(f"cd {D} && timeout 150 rocprofv3 --kernel-trace -d {D}/rp3 -f csv -- {D}/canary 2>&1 | tail -6", timeout=200, env=env1)
out(f"  rocprofv3 rc={rc}\n" + o.strip()[:1000])
rc, o = run(f"find {D}/rp3 -name '*.csv' 2>/dev/null | head -3; head -4 {D}/rp3/*/*.csv 2>/dev/null | head -8")
out("  rp3 csv:\n" + o.strip()[:1000])
rc, o = run(f"cd {D} && timeout 150 rocprofv2 --pmc --kernel k {D}/canary 2>&1 | tail -8", timeout=200, env=env1)
out(f"  rocprofv2 pmc rc={rc}\n" + o.strip()[:1200])
hb("A3 DONE")
out("[done] A3")
