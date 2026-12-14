#!/usr/bin/env python3
"""B1e probe (final dot4 attempts): Xarch-scoped feature flag; separate amdgcn TU + RDC link."""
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

hb("B1e start")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; fi; done")

hb("variant 1: -Xarch_gfx1010 scoped -target-feature")
cmd = (f"hipcc -O2 --offload-arch=gfx1010 -DTRY_BUILTIN_ATTR "
       f"-Xarch_gfx1010 -Xclang -Xarch_gfx1010 -target-feature -Xarch_gfx1010 -Xclang -Xarch_gfx1010 +dot1-insts "
       f"-o {D}/dot4_xarch {D}/dot4.hip.cpp > {D}/cc-xarch.log 2>&1; echo rc=$?; grep -E 'error' {D}/cc-xarch.log | head -4")
rc, o = run(cmd, timeout=300)
out("XARCH CC " + o.strip()[:500])
rc, o = run(f"{D}/dot4_xarch", timeout=60, env={"HIP_VISIBLE_DEVICES": "1"})
out("XARCH RUN " + o.strip().replace("\n", " | ")[:300])

hb("variant 2: separate amdgcn TU with -mattr, RDC link")
DEV = r'''
#include <hip/hip_runtime.h>
__device__ int dot4_dev(int a, int b, int c){ return __builtin_amdgcn_sdot4(a, b, c, false); }
__global__ void t3(int* out){
  int a = (4<<24)|(3<<16)|(2<<8)|1;
  int b = (8<<24)|(7<<16)|(6<<8)|5;
  out[0] = dot4_dev(a, b, 100);
}
'''
HOST = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
__global__ void t3(int* out);
int main(){
  hipDeviceProp_t p; hipGetDeviceProperties(&p, 0);
  printf("DEV %s\n", p.name);
  int* d; if(hipMalloc(&d, 4)!=hipSuccess){ printf("MALLOC FAIL\n"); return 1; }
  t3<<<1,1>>>(d);
  auto e = hipDeviceSynchronize();
  if(e!=hipSuccess){ printf("SYNC FAIL %s\n", hipGetErrorString(e)); return 1; }
  int h=-1; hipMemcpy(&h, d, 4, hipMemcpyDeviceToHost);
  printf("TU-DOT4 %d (expect 170) %s\n", h, h==170?"PASS":"FAIL");
  return 0;
}
'''
open(f"{D}/dot4dev.hip.cpp", "w").write(DEV)
open(f"{D}/dot4host.hip.cpp", "w").write(HOST)
CLANGXX = "/opt/rocm-7.2.4/lib/llvm/bin/clang++"
rc, o = run(f"{CLANGXX} -target amdgcn-amd-amdhsa -mcpu=gfx1010 -mattr=+dot1-insts -O2 -x hip -fgpu-rdc -c {D}/dot4dev.hip.cpp -o {D}/dot4dev.o -I/opt/rocm-7.2.4/include > {D}/cc-tu.log 2>&1; echo rc=$?; grep -E 'error' {D}/cc-tu.log | head -4", timeout=300)
out("TU DEVICE CC " + o.strip()[:500])
rc, o = run(f"hipcc -fgpu-rdc -O2 --offload-arch=gfx1010 -c {D}/dot4host.hip.cpp -o {D}/dot4host.o > {D}/cc-tu2.log 2>&1; echo rc=$?; grep -E 'error' {D}/cc-tu2.log | head -4", timeout=300)
out("TU HOST CC " + o.strip()[:400])
rc, o = run(f"hipcc -fgpu-rdc {D}/dot4host.o {D}/dot4dev.o -o {D}/dot4_tu > {D}/cc-tu3.log 2>&1; echo rc=$?; grep -E 'error|undefined' {D}/cc-tu3.log | head -4", timeout=300)
out("TU LINK " + o.strip()[:500])
rc, o = run(f"{D}/dot4_tu", timeout=60, env={"HIP_VISIBLE_DEVICES": "1"})
out("TU RUN " + o.strip().replace("\n", " | ")[:300])
hb("B1e DONE")
out("[done] B1e")
