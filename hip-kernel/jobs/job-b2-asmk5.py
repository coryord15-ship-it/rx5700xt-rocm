#!/usr/bin/env python3
"""HIP goal Phase B2, job asmk5: isolate the dot4-zeros fault.
Tests, all on the 5700 (ordinal 1, name-asserted):
  add4  - clang's OWN emitted .s (recon job), assembled+linked by the same
          llvm-mc/ld.lld path. If this also zeros, the link/load path is at
          fault, not the hand-written kernels.
  k_h1  - hello (out = 3*in via v_add3_u32), kernarg via s[4:5] (clang setup:
          private-segment buffer SGPRs first).
  k_h2  - same hello, kernarg via s[0:1] (descriptor without the private
          segment buffer user SGPR).
  k_dot4 / k_sdwa(mul form, add3 accumulation) rebuilt on the winning setup.
No model binaries - network watch N/A.
"""
import os, subprocess, time

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
D = f"{HOME}/hip-kernel/b2asmk"
RECON = f"{HOME}/hip-kernel/b2recon"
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

hb("B2-asmk5 start: preamble")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
rc, o = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d dev=$dev control=$(cat $d/power/control)\"; fi; done")
out("PWR " + o.strip().replace("\n", " | ")[:300])
LLVM = "/opt/rocm-7.2.4/llvm/bin"

# ---- build variant .s files from the existing k_hello.s / k_dot4.s templates
hello_s = open(f"{D}/k_hello.s").read()
# h1: kernarg s[4:5] (as-is), body add -> add3 x3 semantics
h1 = hello_s.replace("\tv_add_u32 v1, 3, v1\n", "\tv_add3_u32 v1, v1, v1, v1\n")
open(f"{D}/k_h1.s", "w").write(h1)
# h2: descriptor without private segment buffer; body loads kernarg from s[0:1]
h2 = h1.replace(".amdhsa_user_sgpr_count 6", ".amdhsa_user_sgpr_count 2")
h2 = h2.replace(".amdhsa_user_sgpr_private_segment_buffer 1", ".amdhsa_user_sgpr_private_segment_buffer 0")
h2 = h2.replace("s_load_dwordx4 s[8:11], s[4:5], 0x0", "s_load_dwordx4 s[8:11], s[0:1], 0x0")
h2 = h2.replace("k_hello", "k_h2").replace("k_h1", "k_h2")
h1 = h1.replace("k_hello", "k_h1")
open(f"{D}/k_h1.s", "w").write(h1)
open(f"{D}/k_h2.s", "w").write(h2)

# sdwa mul form with add3 accumulation tree, on the s[4:5] template (k_dot4.s)
dot_s = open(f"{D}/k_dot4.s").read()
LOAD4 = """\ts_load_dwordx8 s[8:15], s[4:5], 0x0
\tv_lshlrev_b32_e32 v0, 2, v0
\ts_waitcnt lgkmcnt(0)
\ts_clause 0x2
\tglobal_load_dword v1, v0, s[8:9]
\tglobal_load_dword v2, v0, s[10:11]
\tglobal_load_dword v3, v0, s[12:13]
\ts_waitcnt vmcnt(0)
"""
mul_body = LOAD4 + """\tv_mul_i32_i24_sdwa v5, v1, v2 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
\tv_mul_i32_i24_sdwa v6, v1, v2 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
\tv_mul_i32_i24_sdwa v7, v1, v2 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
\tv_mul_i32_i24_sdwa v8, v1, v2 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
\tv_add3_u32 v5, v5, v6, v7
\tv_add3_u32 v4, v5, v8, v3
\tglobal_store_dword v0, v4, s[14:15]
"""
import re
mul_s = re.sub(r"k_dot4", "k_sdwa", dot_s)
start = mul_s.index("\ts_load_dwordx8"); end = mul_s.index("\ts_endpgm")
mul_s = mul_s[:start] + mul_body + mul_s[end:]
mul_s = mul_s.replace(".set k_sdwa.num_vgpr, 5", ".set k_sdwa.num_vgpr, 9")
mul_s = mul_s.replace(".amdhsa_next_free_vgpr 5", ".amdhsa_next_free_vgpr 9")
mul_s = mul_s.replace(".vgpr_count:     5", ".vgpr_count:     9")
open(f"{D}/k_sdwa.s", "w").write(mul_s)

def assemble(srcpath, outname, mattr):
    rc, o = run(f"{LLVM}/llvm-mc -triple amdgcn-amd-amdhsa -mcpu=gfx1010 {mattr} -filetype=obj {srcpath} -o {D}/{outname}.o 2>&1; ls -la {D}/{outname}.o 2>/dev/null")
    ok = os.path.exists(f"{D}/{outname}.o")
    out(f"ASM {outname} ok={ok} :: " + o.strip().replace("\n", " | ")[:350])
    if not ok: return False
    rc, o = run(f"{LLVM}/ld.lld -shared -o {D}/{outname}.hsaco {D}/{outname}.o 2>&1; ls -la {D}/{outname}.hsaco 2>/dev/null")
    ok2 = os.path.exists(f"{D}/{outname}.hsaco")
    out(f"LINK {outname} ok={ok2} :: " + o.strip().replace("\n", " | ")[:250])
    return ok2

hb("assemble all")
assemble(f"{RECON}/add4.s", "add4", "-mattr=+wavefrontsize32")
assemble(f"{D}/k_h1.s", "k_h1", "-mattr=+wavefrontsize32")
assemble(f"{D}/k_h2.s", "k_h2", "-mattr=+wavefrontsize32")
assemble(f"{D}/k_dot4.s", "k_dot4", "-mattr=+wavefrontsize32,+dot1-insts")
assemble(f"{D}/k_sdwa.s", "k_sdwa", "-mattr=+wavefrontsize32")

HOST2 = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
static void chk(hipError_t e, const char* what){
  if(e != hipSuccess){ printf("HIPFAIL %s: %s\n", what, hipGetErrorString(e)); exit(2); }
}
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
static hipFunction_t load_fn(const std::string& path, const char* name, const char* tag){
  hipModule_t mod;
  hipError_t e = hipModuleLoad(&mod, path.c_str());
  if(e != hipSuccess){ printf("RSLT load %s FAIL %s\n", tag, hipGetErrorString(e)); return nullptr; }
  hipFunction_t fn;
  e = hipModuleGetFunction(&fn, mod, name);
  if(e != hipSuccess){ printf("RSLT getfn %s FAIL %s\n", tag, hipGetErrorString(e)); return nullptr; }
  printf("RSLT load %s OK\n", tag);
  return fn;
}
int main(int argc, char** argv){
  chk(hipInit(0), "init");
  chk(hipSetDevice(1), "setDevice(1)");
  hipDeviceProp_t p; chk(hipGetDeviceProperties(&p, 1), "props");
  printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
  if(std::string(p.name).find("5700") == std::string::npos){ printf("ABORT not the 5700\n"); return 3; }
  const int N = 256;
  std::string dir = argv[1];
  auto hello_test = [&](const char* file, const char* name, const char* tag){
    std::vector<int32_t> in(N), out(N, 0);
    for(int i = 0; i < N; i++) in[i] = i * 7 - 100;
    int32_t *din, *dout;
    chk(hipMalloc(&din, N * 4), "malloc"); chk(hipMalloc(&dout, N * 4), "malloc");
    chk(hipMemcpy(din, in.data(), N * 4, hipMemcpyHostToDevice), "memcpy");
    chk(hipMemset(dout, 0, N * 4), "memset");
    hipFunction_t fn = load_fn(dir + "/" + file, name, tag);
    if(fn){
      void* args[] = { &din, &dout };
      hipError_t e = hipModuleLaunchKernel(fn, 1, 1, 1, 256, 1, 1, 0, 0, args, nullptr);
      if(e != hipSuccess) printf("RSLT %s_launch FAIL %s\n", tag, hipGetErrorString(e));
      else {
        e = hipDeviceSynchronize();
        if(e != hipSuccess) printf("RSLT %s_sync FAIL %s\n", tag, hipGetErrorString(e));
        else {
          chk(hipMemcpy(out.data(), dout, N * 4, hipMemcpyDeviceToHost), "memcpy");
          long bad = 0; for(int i = 0; i < N; i++) if(out[i] != in[i] * 3) bad++;
          printf("RSLT %s N=%d bad=%ld %s (out0=%d want=%d)\n", tag, N, bad, bad == 0 ? "PASS" : "FAIL", out[0], in[0] * 3);
        }
      }
    } else printf("RSLT %s NOT_RUN\n", tag);
    hipFree(din); hipFree(dout);
  };
  auto dot_test = [&](const char* file, const char* name, const char* tag, bool addmode){
    std::vector<int32_t> A(N), B(N), C(N), O(N, 0);
    std::mt19937 rng(999);
    for(int i = 0; i < N; i++){ A[i] = (int32_t)rng(); B[i] = (int32_t)rng(); C[i] = (int32_t)rng(); }
    A[0]=0x7f7f7f7f; B[0]=(int32_t)0x80808080; C[0]=INT32_MAX;
    A[1]=(int32_t)0x80808080; B[1]=(int32_t)0x80808080; C[1]=INT32_MIN;
    A[2]=0x01020304; B[2]=0x05060708; C[2]=1000000;
    int32_t *dA,*dB,*dC,*dO;
    chk(hipMalloc(&dA, N*4), "malloc"); chk(hipMalloc(&dB, N*4), "malloc");
    chk(hipMalloc(&dC, N*4), "malloc"); chk(hipMalloc(&dO, N*4), "malloc");
    chk(hipMemcpy(dA, A.data(), N*4, hipMemcpyHostToDevice), "memcpy");
    chk(hipMemcpy(dB, B.data(), N*4, hipMemcpyHostToDevice), "memcpy");
    chk(hipMemcpy(dC, C.data(), N*4, hipMemcpyHostToDevice), "memcpy");
    chk(hipMemset(dO, 0, N*4), "memset");
    hipFunction_t fn = load_fn(dir + "/" + file, name, tag);
    if(fn){
      void* args[] = { &dA, &dB, &dC, &dO };
      hipError_t e = hipModuleLaunchKernel(fn, 1, 1, 1, 256, 1, 1, 0, 0, args, nullptr);
      if(e != hipSuccess) printf("RSLT %s_launch FAIL %s\n", tag, hipGetErrorString(e));
      else {
        e = hipDeviceSynchronize();
        if(e != hipSuccess) printf("RSLT %s_sync FAIL %s\n", tag, hipGetErrorString(e));
        else {
          chk(hipMemcpy(O.data(), dO, N*4, hipMemcpyDeviceToHost), "memcpy");
          long bad = 0; int fb = -1;
          for(int i = 0; i < N; i++){
            int32_t want = addmode ? (int32_t)((uint32_t)A[i] + (uint32_t)B[i] + (uint32_t)C[i]) : anchor(A[i], B[i], C[i]);
            if(O[i] != want){ bad++; if(fb < 0) fb = i; }
          }
          printf("RSLT %s N=%d bad=%ld %s\n", tag, N, bad, bad == 0 ? "PASS" : "FAIL");
          if(fb >= 0){
            int32_t want = addmode ? (int32_t)((uint32_t)A[fb] + (uint32_t)B[fb] + (uint32_t)C[fb]) : anchor(A[fb], B[fb], C[fb]);
            printf("RSLT %s_firstbad i=%d got=%d want=%d\n", tag, fb, O[fb], want);
          }
        }
      }
    } else printf("RSLT %s NOT_RUN\n", tag);
    hipFree(dA); hipFree(dB); hipFree(dC); hipFree(dO);
  };
  dot_test("add4.hsaco", "add4", "clang_add4", true);
  hello_test("k_h1.hsaco", "k_h1", "hello_s45");
  hello_test("k_h2.hsaco", "k_h2", "hello_s01");
  dot_test("k_dot4.hsaco", "k_dot4", "dot4", false);
  dot_test("k_sdwa.hsaco", "k_sdwa", "sdwa_mul", false);
  printf("ALLDONE\n");
  return 0;
}
'''
open(f"{D}/host2.cpp", "w").write(HOST2)
hb("build host2 + run")
rc, o = run(f"hipcc -O3 -o {D}/host2 {D}/host2.cpp 2>&1; ls -la {D}/host2 2>/dev/null", timeout=600)
out("HOST2-BUILD " + o.strip().replace("\n", " | ")[:300])
if os.path.exists(f"{D}/host2"):
    rc, o = run(f"{D}/host2 {D} 2>&1", timeout=300, env={"HIP_VISIBLE_DEVICES": "0,1,2"})
    for ln in o.splitlines():
        if ln.startswith(("RSLT", "DEVICE", "ALLDONE", "HIPFAIL", "ABORT")):
            out(ln[:230])
    out(f"HOST2-RUN rc={rc} tail={o.strip()[-200:]}")
else:
    out("RSLT tests NOT_RUN (host2 build failed)")
hb("B2-asmk5 DONE")
out("[done] B2-asmk5")
