#!/usr/bin/env python3
"""HIP goal Phase B2, job dot4b: find the dot instruction gfx1010 actually has.
(1) llvm-mc encode matrix: {v_dot4_i32_i8, v_dot4_u32_u8, v_dot2_i32_i16,
    v_dot2_u32_u16, v_pk_mad_i32} x {gfx1010, gfx1011, gfx1012, gfx1030, gfx906}
    + gfx1010 with -mattr=+dot1-insts.
(2) Disassemble a from-source rocBLAS gfx1010 int8 kernel (the measured
    5.18-5.30 TOPS path) and count its dot/mad instructions.
(3) ABI dump: hipcc -fgpu-rdc -c caller, objdump the call site.
(4) If v_dot2_i32_i16 encodes on gfx1010: assemble leaf dot2_leaf(a,b,c) =
    c + a.x*b.x + a.y*b.y (packed i16 pairs), link, verify vs int64 anchor.
5700 only for the run step (ordinal 1, name-asserted). No model binaries.
"""
import os, subprocess, time

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
D = f"{HOME}/hip-kernel/b2dot4b"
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

hb("B2-dot4b start: preamble")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
rc, o = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d dev=$dev control=$(cat $d/power/control)\"; fi; done")
out("PWR " + o.strip().replace("\n", " | ")[:300])
os.makedirs(D, exist_ok=True)
LLVM = "/opt/rocm-7.2.4/llvm/bin"

hb("encode matrix")
instrs = {
    "dot4_i32_i8": "v_dot4_i32_i8 v0, v1, v2, v0",
    "dot4_u32_u8": "v_dot4_u32_u8 v0, v1, v2, v0",
    "dot2_i32_i16": "v_dot2_i32_i16 v0, v1, v2, v0",
    "dot2_u32_u16": "v_dot2_u32_u16 v0, v1, v2, v0",
    "pk_mad_i32": "v_pk_mad_i32 v0, v1, v2, v0",
}
cpus = ["gfx1010", "gfx1011", "gfx1012", "gfx1030", "gfx906"]
for name, ins in instrs.items():
    open(f"{D}/enc.s", "w").write("\t.text\n\t" + ins + "\n")
    row = []
    for cpu in cpus:
        rc, o = run(f"{LLVM}/llvm-mc -triple amdgcn-amd-amdhsa -mcpu={cpu} -filetype=obj {D}/enc.s -o {D}/enc.o 2>&1")
        row.append(f"{cpu}={'OK' if rc == 0 else 'no'}")
    out(f"ENCODE {name}: " + " ".join(row))
open(f"{D}/enc.s", "w").write("\t.text\n\tv_dot4_i32_i8 v0, v1, v2, v0\n")
rc, o = run(f"{LLVM}/llvm-mc -triple amdgcn-amd-amdhsa -mcpu=gfx1010 -mattr=+dot1-insts -filetype=obj {D}/enc.s -o {D}/enc.o 2>&1 | head -3")
out(f"ENCODE gfx1010+mattr(dot1-insts): rc={rc} {o.strip()[:200]}")

hb("recon: what does the from-source rocBLAS gfx1010 int8 kernel use?")
rc, o = run("ls ~/rocblas-gfx1010-install/lib/rocblas/library/ 2>/dev/null | head -20; ls ~/rocblas-gfx1010-install/lib/ | head -10")
out("ROCLIB " + o.strip().replace("\n", " | ")[:600])
rc, o = run("f=$(ls ~/rocblas-gfx1010-install/lib/rocblas/library/*gfx1010*.hsaco 2>/dev/null | head -1); echo \"HSACO=$f\"; "
            "if [ -n \"$f\" ]; then " + f"{LLVM}/llvm-objdump -d \"$f\" 2>/dev/null | grep -oE 'v_(dot[0-9]|mad|mul|pk_)[a-z0-9_]*' | sort | uniq -c | sort -rn | head -14" + "; fi", timeout=600)
out("HSACO-DOTS " + o.strip().replace("\n", " | ")[:800])
rc, o = run("so=~/rocblas-gfx1010-install/lib/librocblas.so; ls -la $so 2>/dev/null | head -2; "
            f"{LLVM}/clang-offload-bundler -type=o -targets=hip-amdgcn-amd-amdhsa--gfx1010 -input $so -output {D}/rb-dev.o -unbundle 2>&1 | head -3; ls -la {D}/rb-dev.o 2>/dev/null", timeout=600)
out("UNBUNDLE " + o.strip().replace("\n", " | ")[:500])
rc, o = run(f"if [ -s {D}/rb-dev.o ]; then {LLVM}/llvm-objdump -d {D}/rb-dev.o 2>/dev/null | grep -oE 'v_(dot[0-9]|mad|mul|pk_)[a-z0-9_]*' | sort | uniq -c | sort -rn | head -14; fi", timeout=900)
out("RB-DOTS " + o.strip().replace("\n", " | ")[:800])

hb("ABI dump via -fgpu-rdc")
CALLER2 = r'''
#include <hip/hip_runtime.h>
extern "C" __device__ int dot2_leaf(int a, int b, int c);
__global__ void k_dot2(const int* A, const int* B, const int* C, int* O, int n){
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if(i < n) O[i] = dot2_leaf(A[i], B[i], C[i]);
}
'''
open(f"{D}/caller2.cpp", "w").write(CALLER2)
rc, o = run(f"hipcc -O3 --offload-arch=gfx1010 -fgpu-rdc -c {D}/caller2.cpp -o {D}/caller2.o 2>&1 | head -5; echo rc=$?; ls -la {D}/caller2.o 2>/dev/null; "
            f"{LLVM}/llvm-objdump -d {D}/caller2.o > {D}/caller2.dis 2>&1; grep -n 'dot2_leaf' {D}/caller2.dis | head -4")
out("RDCCALLER " + o.strip().replace("\n", " | ")[:700])
rc, o = run(f"ln=$(grep -n 'dot2_leaf' {D}/caller2.dis | head -1 | cut -d: -f1); echo \"line=$ln\"; if [ -n \"$ln\" ]; then s=$((ln-30)); [ $s -lt 1 ] && s=1; sed -n \"${{s}},$((ln+10))p\" {D}/caller2.dis; fi")
out("CALLSITE2 >>>\n" + o[:2600])

hb("leaf for v_dot2_i32_i16 + verify (if it encoded OK above)")
LEAF = "\t.text\n\t.globl\tdot2_leaf\n\t.type\tdot2_leaf,@function\ndot2_leaf:\n\tv_dot2_i32_i16 v0, v0, v1, v2\n\ts_setpc_b64 s[30:31]\n.Lleaf_end:\n\t.size\tdot2_leaf, .Lleaf_end-dot2_leaf\n"
open(f"{D}/leaf2.s", "w").write(LEAF)
MAIN2 = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
#define CK(x) do{ auto _e=(x); if(_e!=hipSuccess){ printf("HIP ERR %s @%d\n", hipGetErrorString(_e), __LINE__); exit(2);} }while(0)
extern "C" __device__ int dot2_leaf(int a, int b, int c);
__global__ void k_dot2(const int* A, const int* B, const int* C, int* O, int n){
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if(i < n) O[i] = dot2_leaf(A[i], B[i], C[i]);
}
static int32_t anchor2(int32_t a, int32_t b, int32_t c){
  int64_t s = c;
  int32_t ax = (int16_t)(a & 0xffff), ay = (int16_t)((a >> 16) & 0xffff);
  int32_t bx = (int16_t)(b & 0xffff), by = (int16_t)((b >> 16) & 0xffff);
  s += (int64_t)ax * bx + (int64_t)ay * by;
  return (int32_t)(uint32_t)(s & 0xffffffffLL);
}
int main(){
  int dev = -1; CK(hipGetDevice(&dev));
  hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, dev));
  printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
  if(std::string(p.name).find("5700") == std::string::npos){ printf("ABORT: not the 5700\n"); return 3; }
  const int N = 1 << 20;
  std::vector<int32_t> A(N), B(N), C(N), O(N);
  std::mt19937 rng(4242);
  for(int i = 0; i < N; i++){ A[i] = (int32_t)rng(); B[i] = (int32_t)rng(); C[i] = (int32_t)rng(); }
  A[0]=0x7fff8000; B[0]=0x7fff8000; C[0]=INT32_MAX;
  A[1]=0x80008000; B[1]=0x80008000; C[1]=INT32_MIN;
  A[2]=0x00010001; B[2]=0x00010001; C[2]=0;
  int32_t *dA,*dB,*dC,*dO;
  CK(hipMalloc(&dA, N*4)); CK(hipMalloc(&dB, N*4)); CK(hipMalloc(&dC, N*4)); CK(hipMalloc(&dO, N*4));
  CK(hipMemcpy(dA, A.data(), N*4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dB, B.data(), N*4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dC, C.data(), N*4, hipMemcpyHostToDevice));
  k_dot2<<<(N+255)/256, 256>>>(dA, dB, dC, dO, N);
  CK(hipDeviceSynchronize());
  CK(hipMemcpy(O.data(), dO, N*4, hipMemcpyDeviceToHost));
  long bad = 0; int fb = -1;
  for(int i = 0; i < N; i++){ if(O[i] != anchor2(A[i], B[i], C[i])){ bad++; if(fb < 0) fb = i; } }
  printf("RSLT dot2_verify N=%d bad=%ld %s\n", N, bad, bad == 0 ? "PASS" : "FAIL");
  if(fb >= 0) printf("RSLT firstbad i=%d got=%d want=%d\n", fb, O[fb], anchor2(A[fb], B[fb], C[fb]));
  printf("ALLDONE\n");
  return bad == 0 ? 0 : 1;
}
'''
open(f"{D}/main2.cpp", "w").write(MAIN2)
rc, o = run(f"{LLVM}/llvm-mc -triple amdgcn-amd-amdhsa -mcpu=gfx1010 -filetype=obj {D}/leaf2.s -o {D}/leaf2.o 2>&1; echo mc_rc=$?")
out("LEAF2-ASM " + o.strip().replace("\n", " | ")[:400])
if os.path.exists(f"{D}/leaf2.o"):
    rc, o = run(f"hipcc -O3 --offload-arch=gfx1010 -fgpu-rdc {D}/main2.cpp {D}/leaf2.o -o {D}/dot2test 2>&1 | head -8; echo built; ls -la {D}/dot2test 2>/dev/null", timeout=600)
    out("LEAF2-LINK " + o.strip().replace("\n", " | ")[:700])
    if os.path.exists(f"{D}/dot2test"):
        hb("run dot2 verification on the 5700")
        rc, o = run(f"{D}/dot2test 2>&1", timeout=600, env={"HIP_VISIBLE_DEVICES": "1"})
        for ln in o.splitlines():
            if ln.startswith(("RSLT", "DEVICE", "ALLDONE", "HIP ERR", "ABORT")):
                out(ln[:220])
        out(f"RUN rc={rc}")
    else:
        out("RSLT dot2_verify NOT_RUN (link failed)")
else:
    out("RSLT dot2_verify NOT_RUN (leaf did not assemble)")
hb("B2-dot4b DONE")
out("[done] B2-dot4b")
