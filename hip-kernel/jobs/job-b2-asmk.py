#!/usr/bin/env python3
"""HIP goal Phase B2, job asmk: whole-kernel assembly route (the Tensile
mechanism). Hand-written .amdhsa kernels assembled with llvm-mc and linked
with ld.lld into .hsaco code objects, loaded with hipModuleLoad:
  k_hello - out[i] = in[i] + 3 (validates descriptor/metadata/launch path)
  k_dot4  - out[i] = v_dot4_i32_i8(a[i], b[i], c[i])  (assembled +dot1-insts)
  k_sdwa  - out[i] = dot4 via 4x v_mad_i32_i24_sdwa
Each verified vs the int64 host anchor on the 5700 (ordinal 1). This settles
by execution whether the instructions run on gfx1010 silicon.
No model binaries - network watch N/A.
"""
import os, subprocess, time

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
D = f"{HOME}/hip-kernel/b2asmk"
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

hb("B2-asmk start: preamble")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
rc, o = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d dev=$dev control=$(cat $d/power/control)\"; fi; done")
out("PWR " + o.strip().replace("\n", " | ")[:300])
os.makedirs(D, exist_ok=True)
LLVM = "/opt/rocm-7.2.4/llvm/bin"

DESC = """\t.amdhsa_group_segment_fixed_size 0
\t.amdhsa_private_segment_fixed_size 0
\t.amdhsa_kernarg_size {karg}
\t.amdhsa_user_sgpr_count 2
\t.amdhsa_user_sgpr_kernarg_segment_ptr 1
\t.amdhsa_user_sgpr_dispatch_ptr 0
\t.amdhsa_user_sgpr_queue_ptr 0
\t.amdhsa_user_sgpr_dispatch_id 0
\t.amdhsa_user_sgpr_flat_scratch_init 0
\t.amdhsa_user_sgpr_private_segment_size 0
\t.amdhsa_wavefront_size32 1
\t.amdhsa_uses_dynamic_stack 0
\t.amdhsa_enable_private_segment 0
\t.amdhsa_system_sgpr_workgroup_id_x 0
\t.amdhsa_system_sgpr_workgroup_id_y 0
\t.amdhsa_system_sgpr_workgroup_id_z 0
\t.amdhsa_system_vgpr_workitem_id 0
\t.amdhsa_next_free_vgpr {nvgpr}
\t.amdhsa_next_free_sgpr {nsgpr}
\t.amdhsa_reserve_flat_scratch 0
\t.amdhsa_reserve_xnack_mask 0
\t.amdhsa_float_round_mode_32 0
\t.amdhsa_float_round_mode_16_64 0
\t.amdhsa_float_denorm_mode_32 3
\t.amdhsa_float_denorm_mode_16_64 3
\t.amdhsa_dx10_clamp 0
\t.amdhsa_ieee_mode 0
\t.amdhsa_fp16_overflow 0
\t.amdhsa_workgroup_processor_mode 0
\t.amdhsa_memory_ordered 0
\t.amdhsa_forward_progress 0
\t.amdhsa_exception_fp_ieee_invalid_op 0
\t.amdhsa_exception_fp_denorm_src 0
\t.amdhsa_exception_fp_ieee_div_zero 0
\t.amdhsa_exception_fp_ieee_overflow 0
\t.amdhsa_exception_fp_ieee_underflow 0
\t.amdhsa_exception_fp_ieee_inexact 0
\t.amdhsa_exception_int_div_zero 0
"""

META = """\t.amdgpu_metadata
---
amdhsa.version: [1, 2]
amdhsa.target: amdgcn-amd-amdhsa--gfx1010:xnack-
amdhsa.kernels:
  - .name: {name}
    .symbol: {name}.kd
    .language: OpenCL C
    .language_version: [2, 0]
    .args:
{args}    .kernarg_segment_size: {karg}
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .wavefront_size: 32
    .sgpr_count: {nsgpr}
    .vgpr_count: {nvgpr}
    .max_flat_workgroup_size: 256
    .sgpr_spill_count: 0
    .vgpr_spill_count: 0
...
\t.end_amdgpu_metadata
"""

def arg_yaml(names):
    s = ""
    for i, nm in enumerate(names):
        s += (f"      - .name: {nm}\n"
              f"        .size: 8\n"
              f"        .offset: {8*i}\n"
              f"        .value_kind: global_buffer\n"
              f"        .address_space: global\n"
              f"        .actual_memory_type: global\n")
    return s

def make_asm(name, body, argnames, nvgpr, nsgpr):
    karg = 8 * len(argnames)
    return ("\t.text\n"
            f"\t.globl\t{name}\n"
            "\t.p2align\t8\n"
            f"\t.type\t{name},@function\n"
            f"{name}:\n"
            + body +
            f".L{name}_end:\n"
            f"\t.size\t{name}, .L{name}_end-{name}\n"
            "\t.section\t.rodata\n"
            f"\t.globl\t{name}.kd\n"
            "\t.p2align\t6\n"
            f"\t.amdgpu_hsa_kernel {name}\n"
            f"{name}.kd:\n"
            + DESC.format(karg=karg, nvgpr=nvgpr, nsgpr=nsgpr)
            + META.format(name=name, args=arg_yaml(argnames), karg=karg, nvgpr=nvgpr, nsgpr=nsgpr))

ADDR3 = """\tv_lshlrev_b32 v3, 2, v0
\ts_waitcnt lgkmcnt(0)
"""
def load_to(ptr_s, dst_v):
    return (f"\tv_mov_b32 v1, s{ptr_s}\n"
            f"\tv_mov_b32 v2, s{ptr_s+1}\n"
            "\tv_add_co_u32 v1, vcc, v1, v3\n"
            "\tv_addc_co_u32 v2, vcc, v2, 0, vcc\n"
            f"\tglobal_load_dword v{dst_v}, v[1:2], off\n")

hello_body = ("\ts_load_dwordx2 s[2:3], s[0:1], 0x0\n"
              "\ts_load_dwordx2 s[4:5], s[0:1], 0x8\n"
              + ADDR3
              + load_to(2, 4)
              + "\tv_mov_b32 v1, s4\n\tv_mov_b32 v2, s5\n"
              "\tv_add_co_u32 v1, vcc, v1, v3\n"
              "\tv_addc_co_u32 v2, vcc, v2, 0, vcc\n"
              "\ts_waitcnt vmcnt(0)\n"
              "\tv_add_u32 v4, v4, 3\n"
              "\tglobal_store_dword v[1:2], v4, off\n"
              "\ts_endpgm\n")

dot_head = ("\ts_load_dwordx2 s[2:3], s[0:1], 0x0\n"
            "\ts_load_dwordx2 s[4:5], s[0:1], 0x8\n"
            "\ts_load_dwordx2 s[6:7], s[0:1], 0x10\n"
            "\ts_load_dwordx2 s[8:9], s[0:1], 0x18\n"
            + ADDR3
            + load_to(2, 4) + load_to(4, 5) + load_to(6, 6)
            + "\tv_mov_b32 v1, s8\n\tv_mov_b32 v2, s9\n"
            "\tv_add_co_u32 v1, vcc, v1, v3\n"
            "\tv_addc_co_u32 v2, vcc, v2, 0, vcc\n"
            "\ts_waitcnt vmcnt(0)\n")
dot4_body = dot_head + "\tv_dot4_i32_i8 v7, v4, v5, v6\n\tglobal_store_dword v[1:2], v7, off\n\ts_endpgm\n"
sdwa_body = dot_head + ("\tv_mov_b32 v7, v6\n"
    "\tv_mad_i32_i24_sdwa v7, v4, v5, v7 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0\n"
    "\tv_mad_i32_i24_sdwa v7, v4, v5, v7 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1\n"
    "\tv_mad_i32_i24_sdwa v7, v4, v5, v7 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2\n"
    "\tv_mad_i32_i24_sdwa v7, v4, v5, v7 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3\n"
    "\tglobal_store_dword v[1:2], v7, off\n\ts_endpgm\n")

open(f"{D}/k_hello.s", "w").write(make_asm("k_hello", hello_body, ["inp", "outp"], 8, 16))
open(f"{D}/k_dot4.s", "w").write(make_asm("k_dot4", dot4_body, ["a", "b", "c", "outp"], 8, 16))
open(f"{D}/k_sdwa.s", "w").write(make_asm("k_sdwa", sdwa_body, ["a", "b", "c", "outp"], 8, 16))

def assemble(name, mattr=""):
    rc, o = run(f"{LLVM}/llvm-mc -triple amdgcn-amd-amdhsa -mcpu=gfx1010 {mattr} -filetype=obj {D}/{name}.s -o {D}/{name}.o 2>&1; echo mc_rc=$?")
    ok = os.path.exists(f"{D}/{name}.o")
    out(f"ASM {name} mattr='{mattr}' ok={ok} :: " + o.strip().replace("\n", " | ")[:400])
    if not ok: return False
    rc, o = run(f"{LLVM}/ld.lld -shared -o {D}/{name}.hsaco {D}/{name}.o 2>&1; echo lld_rc=$?; ls -la {D}/{name}.hsaco 2>/dev/null")
    ok2 = os.path.exists(f"{D}/{name}.hsaco")
    out(f"LINK {name} ok={ok2} :: " + o.strip().replace("\n", " | ")[:400])
    return ok2

hb("assemble hello (plain), dot4 (+dot1-insts), sdwa (plain, then +sdwa)")
ok_hello = assemble("k_hello", "-mattr=+wavefrontsize32")
ok_dot4 = assemble("k_dot4", "-mattr=+wavefrontsize32,+dot1-insts")
ok_sdwa = assemble("k_sdwa", "-mattr=+wavefrontsize32") or assemble("k_sdwa", "-mattr=+wavefrontsize32,+sdwa")

HOST = r'''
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
static hipFunction_t load_fn(const char* path, const char* name){
  hipModule_t mod;
  hipError_t e = hipModuleLoad(&mod, path);
  if(e != hipSuccess){ printf("RSLT module_load %s FAIL %s\n", name, hipGetErrorString(e)); return nullptr; }
  hipFunction_t fn;
  e = hipModuleGetFunction(&fn, mod, name);
  if(e != hipSuccess){ printf("RSLT module_getfn %s FAIL %s\n", name, hipGetErrorString(e)); return nullptr; }
  printf("RSLT module_load %s OK\n", name);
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
  // ---- hello ----
  {
    std::vector<int32_t> in(N), out(N, 0);
    for(int i = 0; i < N; i++) in[i] = i * 7 - 100;
    int32_t *din, *dout;
    chk(hipMalloc(&din, N * 4), "malloc"); chk(hipMalloc(&dout, N * 4), "malloc");
    chk(hipMemcpy(din, in.data(), N * 4, hipMemcpyHostToDevice), "memcpy");
    hipFunction_t fn = load_fn((dir + "/k_hello.hsaco").c_str(), "k_hello");
    if(fn){
      void* args[] = { &din, &dout };
      hipError_t e = hipModuleLaunchKernel(fn, 1, 1, 1, 256, 1, 1, 0, 0, args, nullptr);
      if(e != hipSuccess) printf("RSLT hello_launch FAIL %s\n", hipGetErrorString(e));
      else {
        chk(hipDeviceSynchronize(), "sync");
        chk(hipMemcpy(out.data(), dout, N * 4, hipMemcpyDeviceToHost), "memcpy");
        long bad = 0; for(int i = 0; i < N; i++) if(out[i] != in[i] + 3) bad++;
        printf("RSLT asm_hello N=%d bad=%ld %s\n", N, bad, bad == 0 ? "PASS" : "FAIL");
      }
    } else printf("RSLT asm_hello NOT_RUN (module load failed)\n");
    hipFree(din); hipFree(dout);
  }
  // ---- dot4 / sdwa ----
  auto test_dot = [&](const char* file, const char* name, const char* tag){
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
    hipFunction_t fn = load_fn((dir + "/" + file).c_str(), name);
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
          for(int i = 0; i < N; i++) if(O[i] != anchor(A[i], B[i], C[i])){ bad++; if(fb < 0) fb = i; }
          printf("RSLT asm_%s N=%d bad=%ld %s\n", tag, N, bad, bad == 0 ? "PASS" : "FAIL");
          if(fb >= 0) printf("RSLT %s_firstbad i=%d got=%d want=%d\n", tag, fb, O[fb], anchor(A[fb], B[fb], C[fb]));
        }
      }
    } else printf("RSLT asm_%s NOT_RUN (module load failed)\n", tag);
    hipFree(dA); hipFree(dB); hipFree(dC); hipFree(dO);
  };
  test_dot("k_dot4.hsaco", "k_dot4", "dot4");
  test_dot("k_sdwa.hsaco", "k_sdwa", "sdwa");
  printf("ALLDONE\n");
  return 0;
}
'''
open(f"{D}/host.cpp", "w").write(HOST)
hb("build host harness + run")
rc, o = run(f"hipcc -O3 -o {D}/host {D}/host.cpp 2>&1; echo built; ls -la {D}/host 2>/dev/null", timeout=600)
out("HOST-BUILD " + o.strip().replace("\n", " | ")[:500])
if os.path.exists(f"{D}/host"):
    rc, o = run(f"{D}/host {D} 2>&1", timeout=300, env={"HIP_VISIBLE_DEVICES": "0,1,2"})
    for ln in o.splitlines():
        if ln.startswith(("RSLT", "DEVICE", "ALLDONE", "HIPFAIL", "ABORT")):
            out(ln[:230])
    out(f"HOST-RUN rc={rc} raw_tail={o.strip()[-300:]}")
else:
    out("RSLT asm_tests NOT_RUN (host build failed)")
hb("B2-asmk DONE")
out("[done] B2-asmk")
