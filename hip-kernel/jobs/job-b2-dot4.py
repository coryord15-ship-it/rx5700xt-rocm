#!/usr/bin/env python3
"""HIP goal Phase B2, job dot4: get v_dot4_i32_i8 executing on gfx1010 via the
Tensile route (llvm-mc standalone-assembled leaf).
Steps: (1) recon - find Tensile asm kernels using v_dot4_i32_i8, check llvm-mc;
(2) ABI probe - compile a hipcc caller with an extern device function, disassemble
the call site to MEASURE the device-function calling convention;
(3) build leaf.s to the measured convention, link, verify vs int64 CPU anchor
(signed-byte dot4 with int32 wrap) on fixed edge patterns + 1M random cases.
5700 only (HIP ordinal 1, name-asserted). No model binaries - network watch N/A.
"""
import os, subprocess, time

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
D = f"{HOME}/hip-kernel/b2dot4"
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

hb("B2-dot4 start: preamble")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
rc, o = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d dev=$dev control=$(cat $d/power/control)\"; fi; done")
out("PWR " + o.strip().replace("\n", " | ")[:400])
os.makedirs(D, exist_ok=True)

LLVM = "/opt/rocm-7.2.4/llvm/bin"
hb("recon: llvm tools + Tensile asm sources")
rc, o = run(f"ls {LLVM} | grep -E 'llvm-mc|llvm-objdump|llvm-dis|ld.lld' ; {LLVM}/llvm-mc --version 2>&1 | head -3")
out("LLVMTOOLS " + o.strip().replace("\n", " | ")[:500])
rc, o = run("for t in ~/src/rocm-libraries-1010lt ~/src/rocm-libraries ~/hipblaslt-gfx1010-install ~/rocblas-gfx1010-install ~/src/hipblaslt-gfx1010* ~/combo* ~/hip-kernel; do [ -d \"$t\" ] && echo \"TREE $t\"; done; "
            "grep -rl 'v_dot4_i32_i8' ~/src/rocm-libraries-1010lt ~/src/rocm-libraries ~/hipblaslt-gfx1010-install ~/rocblas-gfx1010-install 2>/dev/null | head -10")
out("DOT4SRC " + o.strip().replace("\n", " | ")[:900])
rc, o = run("f=$(grep -rl 'v_dot4_i32_i8' ~/src/rocm-libraries-1010lt ~/src/rocm-libraries ~/hipblaslt-gfx1010-install ~/rocblas-gfx1010-install 2>/dev/null | head -1); echo \"FILE=$f\"; [ -n \"$f\" ] && head -60 \"$f\"")
out("ASMHEAD " + o.strip().replace("\n", " | ")[:1500])

hb("llvm-mc encode test: single v_dot4_i32_i8 for gfx1010")
open(f"{D}/enc.s", "w").write("\t.text\n\tv_dot4_i32_i8 v0, v1, v2, v0\n")
rc, o = run(f"{LLVM}/llvm-mc -triple amdgcn-amd-amdhsa -mcpu=gfx1010 -filetype=obj {D}/enc.s -o {D}/enc.o 2>&1; echo rc=$?; {LLVM}/llvm-objdump -d {D}/enc.o 2>/dev/null | head -12")
out("ENCODE " + o.strip().replace("\n", " | ")[:700])

hb("extra probe: builtin via -Xclang target-feature (one shot, log only)")
open(f"{D}/feat.cpp", "w").write(
    "#include <hip/hip_runtime.h>\n"
    "__global__ void k(const int* a, const int* b, const int* c, int* o){ int i=threadIdx.x; o[i]=__builtin_amdgcn_sdot4(a[i],b[i],c[i],false); }\n")
rc, o = run(f"hipcc -O3 --offload-arch=gfx1010 -Xclang -target-feature -Xclang +dot1-insts -c {D}/feat.cpp -o {D}/feat.o 2>&1 | head -6; echo rc=$?")
out("FEATPROBE " + o.strip().replace("\n", " | ")[:600])

CALLER = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CK(x) do{ auto _e=(x); if(_e!=hipSuccess){ printf("HIP ERR %s @%d\n", hipGetErrorString(_e), __LINE__); exit(2);} }while(0)
extern "C" __device__ int dot4_leaf(int a, int b, int c);
__global__ void k_dot4(const int* A, const int* B, const int* C, int* O, int n){
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if(i < n) O[i] = dot4_leaf(A[i], B[i], C[i]);
}
static inline int32_t sext8(uint32_t v, int sh){ return (int32_t)((v << (24 - sh)) ) >> 24; }
static int32_t anchor(int32_t a, int32_t b, int32_t c){
  int64_t s = c;
  uint32_t ua = (uint32_t)a, ub = (uint32_t)b;
  for(int j = 0; j < 4; j++){
    int32_t x = (int32_t)((ua << (24 - 8*j)) & 0xffffffffu) >> 24;
    int32_t y = (int32_t)((ub << (24 - 8*j)) & 0xffffffffu) >> 24;
    s += (int64_t)x * (int64_t)y;
  }
  return (int32_t)(uint32_t)(s & 0xffffffffLL);
}
int main(){
  int dev = -1; CK(hipGetDevice(&dev));
  hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, dev));
  printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
  if(std::string(p.name).find("5700") == std::string::npos){ printf("ABORT: not the 5700\n"); return 3; }
  const int N = 1 << 20;
  std::vector<int32_t> A(N), B(N), C(N), O(N);
  std::mt19937 rng(777);
  for(int i = 0; i < N; i++){ A[i] = (int32_t)rng(); B[i] = (int32_t)rng(); C[i] = (int32_t)rng(); }
  // fixed edge patterns in the first slots
  A[0]=0x7f7f7f7f; B[0]=(int32_t)0x80808080; C[0]=INT32_MAX;
  A[1]=(int32_t)0x80808080; B[1]=(int32_t)0x80808080; C[1]=INT32_MIN;
  A[2]=0x01010101; B[2]=0x01010101; C[2]=0;
  A[3]=0x00000000; B[3]=0x7fffffff; C[3]=-1;
  A[4]=0x01020304; B[4]=0x05060708; C[4]=1000000;
  int32_t *dA,*dB,*dC,*dO;
  CK(hipMalloc(&dA, N*4)); CK(hipMalloc(&dB, N*4)); CK(hipMalloc(&dC, N*4)); CK(hipMalloc(&dO, N*4));
  CK(hipMemcpy(dA, A.data(), N*4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dB, B.data(), N*4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dC, C.data(), N*4, hipMemcpyHostToDevice));
  k_dot4<<<(N+255)/256, 256>>>(dA, dB, dC, dO, N);
  CK(hipDeviceSynchronize());
  CK(hipMemcpy(O.data(), dO, N*4, hipMemcpyDeviceToHost));
  long bad = 0; int firstbad = -1;
  for(int i = 0; i < N; i++){ if(O[i] != anchor(A[i], B[i], C[i])){ bad++; if(firstbad < 0) firstbad = i; } }
  printf("RSLT dot4_verify N=%d bad=%ld %s\n", N, bad, bad == 0 ? "PASS" : "FAIL");
  if(firstbad >= 0) printf("RSLT firstbad i=%d got=%d want=%d a=%08x b=%08x c=%d\n", firstbad, O[firstbad], anchor(A[firstbad], B[firstbad], C[firstbad]), (uint32_t)A[firstbad], (uint32_t)B[firstbad], C[firstbad]);
  printf("ALLDONE\n");
  return bad == 0 ? 0 : 1;
}
'''
open(f"{D}/caller.cpp", "w").write(CALLER)
hb("compile caller object + disassemble call site (ABI measurement)")
rc, o = run(f"hipcc -O3 --offload-arch=gfx1010 -c {D}/caller.cpp -o {D}/caller.o 2>&1 | head -5; echo rc=$?; "
            f"{LLVM}/llvm-objdump -d {D}/caller.o > {D}/caller.dis 2>&1; wc -l {D}/caller.dis; grep -n 'dot4_leaf' {D}/caller.dis | head -5")
out("CALLERBUILD " + o.strip().replace("\n", " | ")[:700])
rc, o = run(f"ln=$(grep -n 'dot4_leaf' {D}/caller.dis | head -1 | cut -d: -f1); echo \"call line=$ln\"; "
            f"if [ -n \"$ln\" ]; then s=$((ln-26)); [ $s -lt 1 ] && s=1; sed -n \"${{s}},$((ln+8))p\" {D}/caller.dis; fi")
out("CALLSITE >>>\n" + o[:2400])

hb("assemble leaf (convention: args v0,v1,v2; retaddr s[30:31]; result v0) and link")
LEAF = """\t.text
\t.globl\tdot4_leaf
\t.type\tdot4_leaf,@function
dot4_leaf:
\tv_dot4_i32_i8 v0, v0, v1, v0
\tv_mov_b32 v0, v0
\t/* placeholder replaced below */
.Lleaf_end:
\t.size\tdot4_leaf, .Lleaf_end-dot4_leaf
"""
# NOTE: the real leaf uses c in v2 as accumulator: v_dot4_i32_i8 v0, v0, v1, v2 ; return via s_setpc_b64 s[30:31]
LEAF = "\t.text\n\t.globl\tdot4_leaf\n\t.type\tdot4_leaf,@function\ndot4_leaf:\n\tv_dot4_i32_i8 v0, v0, v1, v2\n\ts_setpc_b64 s[30:31]\n.Lleaf_end:\n\t.size\tdot4_leaf, .Lleaf_end-dot4_leaf\n"
open(f"{D}/leaf.s", "w").write(LEAF)
rc, o = run(f"{LLVM}/llvm-mc -triple amdgcn-amd-amdhsa -mcpu=gfx1010 -filetype=obj {D}/leaf.s -o {D}/leaf.o 2>&1; echo mc_rc=$?; "
            f"{LLVM}/llvm-objdump -d {D}/leaf.o 2>/dev/null | head -10; "
            f"hipcc -O3 --offload-arch=gfx1010 {D}/caller.cpp {D}/leaf.o -o {D}/dot4test 2>&1 | head -8; echo link_done")
out("LEAF " + o.strip().replace("\n", " | ")[:1000])
import re as _re
if os.path.exists(f"{D}/dot4test"):
    env_run = {"HIP_VISIBLE_DEVICES": "1"}
    hb("run dot4 verification on the 5700")
    rc, o = run(f"{D}/dot4test 2>&1", timeout=600, env=env_run)
    for ln in o.splitlines():
        if ln.startswith(("RSLT", "DEVICE", "ALLDONE", "HIP ERR", "ABORT")):
            out(ln[:220])
    out(f"RUN rc={rc}")
else:
    out("RSLT dot4_verify NOT_RUN (link failed - see LEAF output)")
hb("B2-dot4 DONE")
out("[done] B2-dot4")
