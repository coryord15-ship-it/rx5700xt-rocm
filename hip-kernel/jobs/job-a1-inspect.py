#!/usr/bin/env python3
"""HIP goal Phase A, box inspection job A1.
Covers: env/power/VRAM baseline, back-catalog map + excerpts (insp 1),
ggml Q8_0 source extraction (insp 2), rocprof canary on gfx1010 (insp 5).
No model binaries run. Trivial canary kernel only.
"""
import os, subprocess, sys, time, glob, re

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.nice(10)

def hb(msg=""):
    print(f"[hb] {time.strftime('%H:%M:%S')} {msg}", flush=True)

def run(cmd, timeout=120, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

def excerpt(path, patterns, ctx=0, maxlines=60):
    """Print lines of path matching any pattern (bounded)."""
    try:
        lines = open(path, errors="replace").read().splitlines()
    except Exception as e:
        print(f"  (cannot read {path}: {e})"); return
    hits = []
    for i, ln in enumerate(lines):
        if any(re.search(p, ln) for p in patterns):
            hits.append(ln.rstrip())
        if len(hits) >= maxlines: break
    for h in hits: print("   |", h[:200])

hb("step 0: preamble - kill orphans")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
print("[step] orphans cleared", flush=True)

hb("step 1: 5700 power/control")
rc, out = run("lspci -D | grep -i -E '5700|navi' ")
print(out.strip()[:500])
rc, out = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && [ \"$dev\" = \"0x731f\" ]; then echo \"$d class=$(cat $d/class) control=$(cat $d/power/control)\"; fi; done")
print(out.strip()[:800])
# set control=on for the VGA + audio functions of the 5700
rc, out = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d -> $(cat $d/power/control)\"; fi; done")
print(out.strip()[:800], flush=True)

hb("step 2: VRAM baseline + rocminfo agents")
rc, out = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU|Used' | head -20")
print(out.strip()[:900])
rc, out = run("rocminfo 2>/dev/null | grep -E 'Name:|Marketing' | head -20")
print(out.strip()[:900], flush=True)

hb("step 3: back catalog hunt (insp 1)")
home = os.path.expanduser("~")
roots = [home, os.path.join(home, "src")]
pats = ["sgemm", "gemm", "int4", "attention", "attn", "int8", "custom_op", "torch_op", "w128", "linear"]
found = {}
for root in roots:
    for dirpath, dirs, names in os.walk(root):
        # prune heavy/irrelevant trees
        dirs[:] = [d for d in dirs if d not in (".git", "build", "node_modules", "__pycache__", ".cache")]
        if dirpath.count("/") - root.count("/") > 5: dirs[:] = []
        for n in names:
            low = n.lower()
            if any(p in low for p in pats) and low.endswith((".cpp", ".cu", ".hip", ".py", ".md", ".txt")):
                p = os.path.join(dirpath, n)
                try: sz = os.path.getsize(p)
                except Exception: sz = -1
                found[p] = sz
for p in sorted(found)[:80]:
    print(f"  CAT {found[p]:>9} {p}")
print(f"  catalog candidates: {len(found)}", flush=True)

hb("step 4: llama.cpp clone + ggml Q8_0 (insp 2)")
cands = []
for root in roots:
    for dirpath, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in (".git", "build", "__pycache__", ".cache")]
        if "ggml-common.h" in names and "ggml-cuda" in dirpath:
            cands.append(dirpath)
        if dirpath.count("/") - root.count("/") > 4: dirs[:] = []
print("  ggml-cuda dirs:", cands[:4])
llama_root = None
for c in cands:
    llama_root = c.split("/ggml/")[0] if "/ggml/" in c else c
    break
if llama_root:
    rc, out = run(f"cd {llama_root} && git log --oneline -1 2>/dev/null; git describe --tags 2>/dev/null")
    print("  llama.cpp at", llama_root, "|", out.strip()[:200])
    src = os.path.join(llama_root, "ggml", "src")
    # block_q8_0 struct
    for f in glob.glob(src + "/**/ggml-common.h", recursive=True):
        print("  -- block_q8_0 in", f)
        excerpt(f, [r"block_q8_0", r"QK8_0"], maxlines=14)
    # vecdot q8_0
    for f in glob.glob(src + "/ggml-cuda/*.cuh") + glob.glob(src + "/ggml-cuda/*.cu"):
        base = os.path.basename(f)
        if base in ("vecdotq.cuh", "mmq.cuh", "mmvq.cuh"):
            print("  --", f)
            excerpt(f, [r"vec_dot_q8_0", r"Q8_0.*vecdot|vecdot.*q8_0"], maxlines=30)
else:
    print("  NO local llama.cpp clone found under home/src", flush=True)

hb("step 5: rocprof canary on gfx1010 (insp 5)")
rc, out = run("which rocprof rocprofv3 rocprofv2 hipcc; hipcc --version 2>/dev/null | head -3")
print(out.strip()[:400])
os.makedirs(os.path.expanduser("~/hip-inspect"), exist_ok=True)
canary = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
__global__ void k(float* x, int n){ int i = blockIdx.x*blockDim.x + threadIdx.x; if(i<n) x[i] = x[i]*1.0001f + 1.0f; }
int main(){
  int dev=-1; hipGetDevice(&dev);
  hipDeviceProp_t p; hipGetDeviceProperties(&p, dev);
  printf("DEVICE %d %s arch=%s\n", dev, p.name, p.gcnArchName);
  float* d; hipMalloc(&d, 1<<20);
  for(int i=0;i<3;i++) k<<<256,256>>>(d, 262144);
  auto e = hipDeviceSynchronize();
  printf("SYNC %s\n", hipGetErrorString(e));
  return 0;
}
'''
open(os.path.expanduser("~/hip-inspect/canary.hip.cpp"), "w").write(canary)
rc, out = run("cd ~/hip-inspect && hipcc -O2 --offload-arch=gfx1010 -o canary canary.hip.cpp 2>&1 | head -20", timeout=300)
print("  hipcc rc", rc, out.strip()[:400])
# find 5700 ordinal: try ordinals 0..3, canary prints its device name
target_env = None
for ordinal in range(4):
    rc, out = run(f"HIP_VISIBLE_DEVICES={ordinal} ~/hip-inspect/canary", timeout=60)
    print(f"  ordinal {ordinal}:", out.strip().replace("\n", " | ")[:220])
    if "5700" in out:
        target_env = str(ordinal); break
if target_env is not None:
    print("  5700 HIP ordinal =", target_env)
    rc, out = run(f"cd ~/hip-inspect && HIP_VISIBLE_DEVICES={target_env} timeout 120 rocprof --stats ./canary 2>&1 | tail -25", timeout=180)
    print("  rocprof --stats rc", rc); print(out.strip()[:1500])
    rc, out = run(f"ls ~/hip-inspect/*.csv 2>/dev/null; ls ~/hip-inspect/results* 2>/dev/null | head")
    print(out.strip()[:400])
else:
    print("  5700 ordinal NOT found in 0..3")
hb("A1 DONE")
print("[done] A1", flush=True)
