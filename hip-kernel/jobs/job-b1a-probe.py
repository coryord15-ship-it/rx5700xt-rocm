#!/usr/bin/env python3
"""B1a probe: (1) hipblasLt installed-header API names; (2) how to emit v_dot4 on gfx1010."""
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

hb("B1a start")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
rc, o = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; fi; done; echo pwr-set")

H = "/home/user/hipblaslt-gfx1010-install/include/hipblaslt"
rc, o = run(f"ls {H}/ 2>/dev/null; grep -rn 'HIPBLASLT_COMPUTE\\|hipblasComputeType\\|COMPUTE_32F' {H}/*.h 2>/dev/null | head -12")
out("LT-ENUMS " + o.strip().replace("\n", " | ")[:1200])
rc, o = run(f"grep -rn 'MatmulPreference\\|PERF_MODEL\\|AlgoGetHeuristic' {H}/*.h 2>/dev/null | head -10")
out("LT-PREF " + o.strip().replace("\n", " | ")[:1000])
rc, o = run(f"grep -rn 'hipblasLtMatmulDescCreate' {H}/*.h 2>/dev/null | head -4")
out("LT-DESC " + o.strip().replace("\n", " | ")[:700])

SRC = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#ifdef TRY_BUILTIN_ATTR
__device__ int dot4(int a, int b, int c){
  return __builtin_amdgcn_sdot4(a, b, c, false);
}
#endif
#ifdef TRY_ASM
__device__ __forceinline__ int dot4(int a, int b, int c){
  int r;
  asm("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
  return r;
}
#endif
__global__ void t(int* out){
  // a bytes (1,2,3,4), b bytes (5,6,7,8) little-endian packed -> 1*5+2*6+3*7+4*8 = 70
  int a = (4<<24)|(3<<16)|(2<<8)|1;
  int b = (8<<24)|(7<<16)|(6<<8)|5;
  out[0] = dot4(a, b, 100); // expect 170
}
int main(){
  int dev=-1; hipGetDevice(&dev); hipDeviceProp_t p; hipGetDeviceProperties(&p, dev);
  printf("DEV %s\n", p.name);
  int* d; if(hipMalloc(&d, 4)!=hipSuccess){ printf("MALLOC FAIL\n"); return 1; }
  t<<<1,1>>>(d);
  auto e = hipDeviceSynchronize();
  if(e!=hipSuccess){ printf("SYNC FAIL %s\n", hipGetErrorString(e)); return 1; }
  int h=-1; hipMemcpy(&h, d, 4, hipMemcpyDeviceToHost);
  printf("DOT4 RESULT %d (expect 170) %s\n", h, h==170?"PASS":"FAIL");
  return 0;
}
'''
open(f"{D}/dot4.hip.cpp", "w").write(SRC)
hb("try 1: inline asm v_dot4")
rc, o = run(f"bash -c 'set -o pipefail; hipcc -O2 --offload-arch=gfx1010 -DTRY_ASM -o {D}/dot4_asm {D}/dot4.hip.cpp 2>&1 | head -12'", timeout=300)
out(f"ASM COMPILE rc={rc} " + o.strip()[:600])
if rc == 0:
    rc, o = run(f"{D}/dot4_asm", timeout=60, env={"HIP_VISIBLE_DEVICES": "1"})
    out("ASM RUN " + o.strip().replace("\n", " | ")[:300])
hb("try 2: builtin + -target-feature +dot1-insts")
rc, o = run(f"bash -c 'set -o pipefail; hipcc -O2 --offload-arch=gfx1010 -DTRY_BUILTIN_ATTR -Xclang -target-feature -Xclang +dot1-insts -o {D}/dot4_builtin {D}/dot4.hip.cpp 2>&1 | head -12'", timeout=300)
out(f"BUILTIN COMPILE rc={rc} " + o.strip()[:600])
if rc == 0:
    rc, o = run(f"{D}/dot4_builtin", timeout=60, env={"HIP_VISIBLE_DEVICES": "1"})
    out("BUILTIN RUN " + o.strip().replace("\n", " | ")[:300])
hb("B1a DONE")
out("[done] B1a")
