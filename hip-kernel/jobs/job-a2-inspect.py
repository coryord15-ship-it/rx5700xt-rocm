#!/usr/bin/env python3
"""HIP goal Phase A, box inspection job A2 (fixes A1's misses).
- power/control + VRAM re-print (concise)
- back-catalog hunt excluding llama.cpp/rocm-libraries trees; grep w128k24padA
- ggml Q8_0 extraction direct from /home/user/src/llama.cpp
- rocprof canary with absolute paths
Writes full report to ~/hip-inspect/a2-report.txt and prints it.
"""
import os, subprocess, time, glob

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
LOG = []
def out(s=""):
    print(s, flush=True); LOG.append(str(s))
def hb(msg=""):
    out(f"[hb] {time.strftime('%H:%M:%S')} {msg}")
def run(cmd, timeout=120, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

hb("preamble")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")

hb("step 1: 5700 power/control (set on, verify)")
rc, o = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d dev=$dev control=$(cat $d/power/control)\"; fi; done")
out(o.strip()[:600])

hb("step 2: VRAM baseline")
rc, o = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[|Used' | head -12")
out(o.strip()[:700])

hb("step 3: catalog hunt (excl llama.cpp, rocm-libraries)")
SKIP = ("llama.cpp", "rocm-libraries", ".cache", ".git")
hits = []
for dirpath, dirs, names in os.walk(HOME):
    dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", "node_modules")
               and not any(s in os.path.join(dirpath, d) for s in SKIP)]
    rel = os.path.relpath(dirpath, HOME)
    if rel.count(os.sep) > 4: dirs[:] = []
    for n in names:
        low = n.lower()
        if low.endswith((".hip.cpp", ".cpp", ".cu", ".py")) and any(
            k in low for k in ("sgemm", "w128", "int4", "int8", "attn", "gemm")):
            p = os.path.join(dirpath, n)
            try: hits.append((os.path.getsize(p), p))
            except Exception: pass
for sz, p in sorted(hits, reverse=True)[:45]:
    out(f"  CAT {sz:>9} {p}")
out(f"  catalog hits: {len(hits)}")
rc, o = run(f"grep -rln 'w128k24padA' {HOME} --include='*.py' --include='*.cpp' --include='*.md' 2>/dev/null | grep -v llama.cpp | head -8", timeout=300)
out("  w128k24padA in:\n" + o.strip()[:800])
rc, o = run(f"ls -d {HOME}/*/ 2>/dev/null | head -40")
out("  home dirs:\n" + o.strip()[:1200])

hb("step 4: ggml Q8_0 extraction")
LL = f"{HOME}/src/llama.cpp"
rc, o = run(f"cd {LL} && git log --oneline -1")
out("  llama.cpp commit: " + o.strip()[:160])
def show(path, startpat, nlines, label):
    try:
        lines = open(path, errors="replace").read().splitlines()
    except Exception as e:
        out(f"  {label}: cannot open {path}: {e}"); return
    for i, ln in enumerate(lines):
        if startpat in ln:
            out(f"  --- {label} ({path}:{i+1})")
            for j in range(i, min(i + nlines, len(lines))):
                out("   | " + lines[j][:190])
            return
    out(f"  {label}: pattern '{startpat}' not found in {path}")
show(f"{LL}/ggml/src/ggml-common.h", "typedef struct {", 0, "placeholder")  # replaced below
# find block_q8_0 precisely
try:
    lines = open(f"{LL}/ggml/src/ggml-common.h", errors="replace").read().splitlines()
    for i, ln in enumerate(lines):
        if "block_q8_0" in ln and ("struct" in ln or "typedef" in ln):
            out(f"  --- block_q8_0 (ggml-common.h:{i+1})")
            for j in range(max(0, i-2), min(i+8, len(lines))):
                out("   | " + lines[j][:190])
            break
    for i, ln in enumerate(lines):
        if "#define QK8_0" in ln:
            out("   | " + ln.strip()); break
except Exception as e:
    out("  ggml-common.h read fail: " + str(e))
show(f"{LL}/ggml/src/ggml-cuda/vecdotq.cuh", "vec_dot_q8_0_q8_1", 30, "vec_dot_q8_0_q8_1")
show(f"{LL}/ggml/src/ggml-cuda/vecdotq.cuh", "vec_dot_q8_0_q8_0", 20, "vec_dot_q8_0_q8_0 (if any)")
rc, o = run(f"grep -n 'Q8_0' {LL}/ggml/src/ggml-cuda/mmvq.cuh | head -12; echo ---; grep -n 'Q8_0' {LL}/ggml/src/ggml-cuda/mmq.cuh | head -8")
out("  mmvq/mmq Q8_0 refs:\n" + o.strip()[:1200])

hb("step 5: rocprof canary (absolute paths)")
D = f"{HOME}/hip-inspect"; os.makedirs(D, exist_ok=True)
src = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
__global__ void k(float* x, int n){ int i = blockIdx.x*blockDim.x + threadIdx.x; if(i<n) x[i] = x[i]*1.0001f + 1.0f; }
int main(){
  int dev=-1; hipError_t e0 = hipGetDevice(&dev);
  hipDeviceProp_t p; hipError_t e1 = hipGetDeviceProperties(&p, dev);
  printf("DEVICE %d %s arch=%s\n", dev, p.name, p.gcnArchName);
  float* d = nullptr; hipError_t em = hipMalloc(&d, 1<<20);
  if(em != hipSuccess){ printf("MALLOC FAIL %s\n", hipGetErrorString(em)); return 1; }
  for(int i=0;i<3;i++) k<<<256,256>>>(d, 262144);
  hipError_t e = hipDeviceSynchronize();
  printf("SYNC %s\n", hipGetErrorString(e));
  return 0;
}
'''
open(f"{D}/canary.hip.cpp", "w").write(src)
rc, o = run(f"hipcc -O2 --offload-arch=gfx1010 -o {D}/canary {D}/canary.hip.cpp 2>&1 | grep -v nodiscard | head -6", timeout=300)
out(f"  hipcc rc={rc} " + o.strip()[:300])
rc, o = run(f"ls -la {D}/canary")
out("  " + o.strip()[:200])
target = None
for ordinal in range(4):
    rc, o = run(f"{D}/canary", timeout=60, env={"HIP_VISIBLE_DEVICES": str(ordinal)})
    out(f"  ordinal {ordinal}: " + o.strip().replace("\n", " | ")[:220])
    if "5700" in o: target = ordinal; break
if target is not None:
    out(f"  5700 HIP ordinal = {target}")
    rc, o = run(f"cd {D} && timeout 150 rocprof --stats {D}/canary 2>&1 | tail -18", timeout=200,
                env={"HIP_VISIBLE_DEVICES": str(target)})
    out(f"  rocprof(v1 --stats) rc={rc}\n" + o.strip()[:1400])
    rc, o = run(f"cd {D} && timeout 150 rocprofv3 --kernel-trace --output-directory {D}/rp3 --output-format csv {D}/canary 2>&1 | tail -10", timeout=200,
                env={"HIP_VISIBLE_DEVICES": str(target)})
    out(f"  rocprofv3 rc={rc}\n" + o.strip()[:900])
    rc, o = run(f"find {D} -name '*.csv' -newer {D}/canary.hip.cpp | head; echo ---; cat {D}/*.csv 2>/dev/null | head -8")
    out("  csv outputs:\n" + o.strip()[:900])
else:
    out("  5700 ordinal NOT found")

os.makedirs(D, exist_ok=True)
open(f"{D}/a2-report.txt", "w").write("\n".join(LOG))
hb("A2 DONE")
out("[done] A2")
