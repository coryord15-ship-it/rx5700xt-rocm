#!/usr/bin/env python3
"""HIP goal Phase B4, job sdwa (item 2): SDWA sign-correction GEMM.

Scheme (designed Dec 13, B4): v_mul_i32_i24_sdwa byte-selects ZERO-EXTEND
(B2 verdict), so bias both operands +128 at LDS staging (byte = code XOR
0x80) making zero-extension exact, and correct the integer dot per block:
  D = P - 128*(Wsum + Xsum) - 32*16384
with Wsum/Xsum = per-block signed code sums computed in-kernel at staging.
All-integer correction is exact in int32; the float path (dw*da*D) is the
same as the byte-MAC kernel's, so the error scale must match (~1e-7 rel).

(0) Probe: hipcc inline-asm v_mul_i32_i24_sdwa, block-level (32-elem)
    exactness vs int64 anchor over 1M random blocks + edge patterns.
    FORM 2 = both operands SDWA-selected (both biased). If it fails to
    assemble, FORM 1 = src1-select only (biased acts), weights extracted
    signed in C++, correction D = P - 128*Wsum.
(1) Tiled GEMM with the winning form vs B2's tiled byte-MAC + carrier,
    graded vs the FP64 anchor at {256,1024,256} + benched interleaved at
    1024^3, 4096^3 and B3's weak batch-256 shapes k17 {256,2048,256},
    down17 {2048,11008,256}. SDWA benches only if its grades pass.
Clocks: sysfs pp_dpm_sclk sampler through the whole job. 5700 only.
"""
import os, subprocess, threading, time, re

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
D = f"{HOME}/hip-kernel/b4sdwa"
RB = f"{HOME}/rocblas-gfx1010-install"
LLVM = "/opt/rocm-7.2.4/llvm/bin"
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

hb("B4-sdwa start: preamble")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
rc, o = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d dev=$dev control=$(cat $d/power/control)\"; fi; done")
out("PWR " + o.strip().replace("\n", " | ")[:300])
rc, o = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[[0-9]\\].*Used'")
out("VRAM " + " | ".join(l.strip() for l in o.splitlines() if "Used" in l)[:250])
os.makedirs(D, exist_ok=True)

CLK = []
CLK_STOP = threading.Event()
def sampler():
    path = "/sys/bus/pci/devices/0000:07:00.0/pp_dpm_sclk"
    while not CLK_STOP.is_set():
        try:
            txt = open(path).read()
            for ln in txt.splitlines():
                ln = ln.strip()
                if ln.endswith("*"):
                    m = re.search(r"(\d+)Mhz", ln)
                    if m: CLK.append(int(m.group(1)))
        except Exception:
            pass
        CLK_STOP.wait(0.1)
th = threading.Thread(target=sampler, daemon=True); th.start()

# ---------------- (0) probe ----------------
PROBE = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
#define CK(x) do{ auto _e=(x); if(_e!=hipSuccess){ printf("HIP ERR %s @%d\n", hipGetErrorString(_e), __LINE__); exit(2);} }while(0)
#ifndef SDWA_FORM
#define SDWA_FORM 2
#endif
#if SDWA_FORM == 2
__device__ __forceinline__ int dot4_raw(int a, int b, int c){
  int r = c, p;
  asm volatile("v_mul_i32_i24_sdwa %0, %1, %2 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0" : "=v"(p) : "v"(a), "v"(b)); r += p;
  asm volatile("v_mul_i32_i24_sdwa %0, %1, %2 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1" : "=v"(p) : "v"(a), "v"(b)); r += p;
  asm volatile("v_mul_i32_i24_sdwa %0, %1, %2 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2" : "=v"(p) : "v"(a), "v"(b)); r += p;
  asm volatile("v_mul_i32_i24_sdwa %0, %1, %2 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3" : "=v"(p) : "v"(a), "v"(b)); r += p;
  return r;
}
__global__ void k_probe(const int* __restrict__ Wp, const int* __restrict__ Xp,
                        const int* __restrict__ Ws, const int* __restrict__ Xs,
                        int* __restrict__ Dout, int* __restrict__ Pout, int nblk){
  int blk = blockIdx.x * blockDim.x + threadIdx.x;
  if(blk >= nblk) return;
  int P = 0;
  #pragma unroll
  for(int i = 0; i < 8; i++){
    int wb = (int)((uint)Wp[blk*8+i] ^ 0x80808080u);
    int xb = (int)((uint)Xp[blk*8+i] ^ 0x80808080u);
    P = dot4_raw(wb, xb, P);
  }
  Pout[blk] = P;
  Dout[blk] = P - 128 * (Ws[blk] + Xs[blk]) - 32 * 16384;
}
#else
__device__ __forceinline__ int dot4_f1(int w, int x, int c){
  int r = c, p;
  int w0 = (int)(int8_t)(w);       asm volatile("v_mul_i32_i24_sdwa %0, %1, %2 dst_sel:DWORD src1_sel:BYTE_0" : "=v"(p) : "v"(w0), "v"(x)); r += p;
  int w1 = (int)(int8_t)(w >> 8);  asm volatile("v_mul_i32_i24_sdwa %0, %1, %2 dst_sel:DWORD src1_sel:BYTE_1" : "=v"(p) : "v"(w1), "v"(x)); r += p;
  int w2 = (int)(int8_t)(w >> 16); asm volatile("v_mul_i32_i24_sdwa %0, %1, %2 dst_sel:DWORD src1_sel:BYTE_2" : "=v"(p) : "v"(w2), "v"(x)); r += p;
  int w3 = (int)(int8_t)(w >> 24); asm volatile("v_mul_i32_i24_sdwa %0, %1, %2 dst_sel:DWORD src1_sel:BYTE_3" : "=v"(p) : "v"(w3), "v"(x)); r += p;
  return r;
}
__global__ void k_probe(const int* __restrict__ Wp, const int* __restrict__ Xp,
                        const int* __restrict__ Ws, const int* __restrict__ Xs,
                        int* __restrict__ Dout, int* __restrict__ Pout, int nblk){
  int blk = blockIdx.x * blockDim.x + threadIdx.x;
  if(blk >= nblk) return;
  int P = 0;
  #pragma unroll
  for(int i = 0; i < 8; i++){
    int xb = (int)((uint)Xp[blk*8+i] ^ 0x80808080u);
    P = dot4_f1(Wp[blk*8+i], xb, P);
  }
  Pout[blk] = P;
  Dout[blk] = P - 128 * Ws[blk];
}
#endif
int main(){
  int dev = -1; CK(hipGetDevice(&dev));
  hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, dev));
  printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
  if(std::string(p.name).find("5700") == std::string::npos){ printf("ABORT: not the 5700\n"); return 3; }
  printf("SDWA_FORM %d\n", SDWA_FORM);
  const int NB = 1 << 20;
  std::vector<int8_t> wc((size_t)NB * 32), xc((size_t)NB * 32);
  std::mt19937 rng(777);
  std::uniform_int_distribution<int> ui(-127, 127);
  for(auto& v : wc) v = (int8_t)ui(rng);
  for(auto& v : xc) v = (int8_t)ui(rng);
  auto setblk = [&](int blk, int8_t* src, int8_t val){ for(int j = 0; j < 32; j++) src[(size_t)blk*32+j] = val; };
  setblk(0, wc.data(), -128); setblk(0, xc.data(), -128);
  setblk(1, wc.data(), 127);  setblk(1, xc.data(), 127);
  setblk(2, wc.data(), -128); setblk(2, xc.data(), 127);
  setblk(3, wc.data(), 0);    setblk(3, xc.data(), -128);
  for(int j = 0; j < 32; j++){ wc[(size_t)4*32+j] = (j % 2 ? -128 : 127); xc[(size_t)4*32+j] = (j % 3 ? -100 : 100); }
  std::vector<int32_t> Wp((size_t)NB * 8), Xp((size_t)NB * 8), Ws(NB), Xs(NB);
  std::vector<int64_t> anch(NB), panch(NB);
  for(int blk = 0; blk < NB; blk++){
    int64_t d = 0, pp = 0; int ws = 0, xs = 0;
    for(int i = 0; i < 8; i++){
      uint32_t wu = 0, xu = 0;
      for(int j = 0; j < 4; j++){
        int wv = wc[(size_t)blk*32 + i*4 + j], xv = xc[(size_t)blk*32 + i*4 + j];
        wu |= (uint32_t)(uint8_t)wv << (8*j);
        xu |= (uint32_t)(uint8_t)xv << (8*j);
        d += (int64_t)wv * xv;
        pp += (int64_t)(wv + 128) * (xv + 128);
      }
      Wp[(size_t)blk*8+i] = (int32_t)wu; Xp[(size_t)blk*8+i] = (int32_t)xu;
    }
    for(int j = 0; j < 32; j++){ ws += wc[(size_t)blk*32+j]; xs += xc[(size_t)blk*32+j]; }
    Ws[blk] = ws; Xs[blk] = xs; anch[blk] = d; panch[blk] = pp;
  }
  int32_t *dWp, *dXp, *dWs, *dXs, *dD, *dP;
  CK(hipMalloc(&dWp, Wp.size()*4)); CK(hipMalloc(&dXp, Xp.size()*4));
  CK(hipMalloc(&dWs, NB*4)); CK(hipMalloc(&dXs, NB*4));
  CK(hipMalloc(&dD, NB*4)); CK(hipMalloc(&dP, NB*4));
  CK(hipMemcpy(dWp, Wp.data(), Wp.size()*4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dXp, Xp.data(), Xp.size()*4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dWs, Ws.data(), NB*4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dXs, Xs.data(), NB*4, hipMemcpyHostToDevice));
  k_probe<<<(NB + 255) / 256, 256>>>(dWp, dXp, dWs, dXs, dD, dP, NB);
  CK(hipDeviceSynchronize());
  std::vector<int32_t> Dout(NB), Pout(NB);
  CK(hipMemcpy(Dout.data(), dD, NB*4, hipMemcpyDeviceToHost));
  CK(hipMemcpy(Pout.data(), dP, NB*4, hipMemcpyDeviceToHost));
  long bad = 0, pbad = 0; int fb = -1, fpb = -1;
  for(int blk = 0; blk < NB; blk++){
    if(Dout[blk] != (int32_t)anch[blk]){ bad++; if(fb < 0) fb = blk; }
#if SDWA_FORM == 2
    if(Pout[blk] != (int32_t)panch[blk]){ pbad++; if(fpb < 0) fpb = blk; }
#endif
  }
  printf("RSLT sdwa_probe form=%d blocks=%d bad=%ld %s\n", SDWA_FORM, NB, bad, bad == 0 ? "PASS" : "FAIL");
  if(fb >= 0) printf("RSLT firstbad blk=%d got=%d want=%lld P=%d Ws=%d Xs=%d\n", fb, Dout[fb], (long long)anch[fb], Pout[fb], Ws[fb], Xs[fb]);
#if SDWA_FORM == 2
  printf("RSLT sdwa_probe_rawP bad=%ld %s\n", pbad, pbad == 0 ? "PASS (raw P == unsigned biased anchor: zero-extension mechanism as documented)" : "FAIL");
  if(fpb >= 0) printf("RSLT firstbadP blk=%d got=%d want=%lld\n", fpb, Pout[fpb], (long long)panch[fpb]);
#endif
  printf("ALLDONE\n");
  return bad == 0 ? 0 : 1;
}
'''
open(f"{D}/probe.cpp", "w").write(PROBE)
sdwa_form = 0
for form in (2, 1):
    hb(f"probe FORM {form}: compile")
    rc, o = run(f"hipcc -O3 -DSDWA_FORM={form} --offload-arch=gfx1010 --offload-arch=gfx1201 -o {D}/probe{form} {D}/probe.cpp > {D}/cc_probe{form}.log 2>&1; echo rc=$?; grep -E 'error' {D}/cc_probe{form}.log | head -6", timeout=600)
    out(f"PROBE{form}-BUILD " + o.strip().replace("\n", " | ")[:600])
    if not os.path.exists(f"{D}/probe{form}"):
        out(f"RSLT sdwa_probe form={form} NOT_RUN (assembler/build rejected; see cc_probe{form}.log)")
        rc2, o2 = run(f"grep -E 'error' {D}/cc_probe{form}.log | head -4")
        out(f"ASMERR{form} " + o2.strip().replace("\n", " | ")[:500])
        continue
    rc, o = run(f"{D}/probe{form} 2>&1", timeout=600, env={"HIP_VISIBLE_DEVICES": "1"})
    ok = False
    for ln in o.splitlines():
        if ln.startswith(("RSLT", "DEVICE", "SDWA_FORM", "ALLDONE", "HIP ERR", "ABORT")):
            out(ln[:240])
        if "sdwa_probe" in ln and "bad=0" in ln and "PASS" in ln: ok = True
    out(f"PROBE{form}-RUN rc={rc} exact={ok}")
    rc2, o2 = run(f"{LLVM}/clang-offload-bundler -type=o -targets=hip-amdgcn-amd-amdhsa--gfx1010:xnack- -input {D}/probe{form} -output {D}/probe{form}-dev.o -unbundle 2>&1 | head -2; if [ -s {D}/probe{form}-dev.o ]; then {LLVM}/llvm-objdump -d {D}/probe{form}-dev.o 2>/dev/null | grep -c 'v_mul_i32_i24_sdwa'; fi", timeout=300)
    out(f"PROBE{form}-SDWA-CENSUS " + o2.strip().replace("\n", " | ")[:200])
    if ok:
        sdwa_form = form
        break
out(f"SDWA_FORM_WINNER {sdwa_form}")
open(f"{D}/sdwa_form.txt", "w").write(str(sdwa_form))

# ---------------- (1) GEMM harness ----------------
if sdwa_form == 0:
    out("RSLT tiled_sdwa NOT_RUN (no SDWA form assembled+verified)")
else:
    hb("build main harness: B1 base + B2 tiled byte-MAC + B4 SDWA tiled")
    b1src = open(f"{HOME}/hip-kernel/v1/b8x2_v1.hip.cpp").read()
    cut = b1src.index("// ---------- main ----------")
    base = b1src[:cut]
    open(f"{D}/sdwa_ok.h", "w").write("#pragma once\n#define HAVE_SDWA 0\n")
    TILED = r'''
// ================= B2 tiled GEMM (byte-MAC, verbatim structure) =================
#include "sdwa_ok.h"
__device__ __forceinline__ int dot4_sdwa2(int a, int b, int c){
#if HAVE_SDWA
  return c;
#else
  return dp4a_(a, b, c);
#endif
}
template<int MODE>
__global__ void __launch_bounds__(256) gemm_tiled(const Block* __restrict__ W, const BlockA* __restrict__ X,
                           float* __restrict__ C, int M, int K, int N){
  extern __shared__ __align__(16) unsigned char lds_raw[];
  int*    lWq = (int*)lds_raw;
  __half* lWs = (__half*)(lds_raw + 8192);
  int*    lXq = (int*)(lds_raw + 8192 + 512);
  __half* lXd = (__half*)(lds_raw + 8192 + 512 + 8256);
  const int nb = K / 32;
  const int bm0 = blockIdx.y * 128, bn0 = blockIdx.x * 128;
  const int tid = threadIdx.y * 16 + threadIdx.x;
  const int tx = threadIdx.x, ty = threadIdx.y;
  float acc[8][8];
  #pragma unroll
  for(int r = 0; r < 8; r++) for(int j = 0; j < 8; j++) acc[r][j] = 0.f;
  const int stages = nb / 2;
  for(int s = 0; s < stages; s++){
    const int sb = s * 2;
    {
      const int row = tid / 2, b = tid % 2;
      const Block& g = W[(size_t)(bm0 + row) * nb + (sb + b)];
      int* dst = &lWq[(row * 2 + b) * 8];
      #pragma unroll
      for(int w = 0; w < 8; w++){ int v; memcpy(&v, g.qs + 4*w, 4); dst[w] = v; }
      lWs[row * 2 + b] = g.d;
    }
    {
      const int b = tid / 128, col = tid % 128;
      const BlockA& g = X[(size_t)(sb + b) * N + (bn0 + col)];
      #pragma unroll
      for(int w = 0; w < 8; w++){ int v; memcpy(&v, g.qs + 4*w, 4); lXq[(b * 8 + w) * 129 + col] = v; }
      lXd[b * 128 + col] = g.d;
    }
    __syncthreads();
    #pragma unroll
    for(int b = 0; b < 2; b++){
      float dxs[8];
      #pragma unroll
      for(int j = 0; j < 8; j++) dxs[j] = h2f(lXd[b * 128 + tx + 16 * j]);
      #pragma unroll
      for(int r = 0; r < 8; r++){
        const int grow = ty * 8 + r;
        const int* wq = &lWq[(grow * 2 + b) * 8];
        const float dw = h2f(lWs[grow * 2 + b]);
        #pragma unroll
        for(int j = 0; j < 8; j++){
          const int col = tx + 16 * j;
          int s_ = 0;
          #pragma unroll
          for(int w = 0; w < 8; w++){
            const int xv = lXq[(b * 8 + w) * 129 + col];
            s_ = (MODE == 1) ? dot4_sdwa2(wq[w], xv, s_) : dp4a_(wq[w], xv, s_);
          }
          acc[r][j] += dw * dxs[j] * (float)s_;
        }
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for(int r = 0; r < 8; r++)
    #pragma unroll
    for(int j = 0; j < 8; j++)
      C[(size_t)(bm0 + ty * 8 + r) * N + (bn0 + tx + 16 * j)] = acc[r][j];
}
// ================= B4 SDWA tiled GEMM =================
// LDS: Wq 8192B | Ws 512B | Xq 8256B | Xd 512B | Wsum 1024B | Xsum 1024B = 19520 B
__device__ __forceinline__ int dot4_raw_g(int a, int b, int c){
  int r = c, p;
  asm volatile("v_mul_i32_i24_sdwa %0, %1, %2 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0" : "=v"(p) : "v"(a), "v"(b)); r += p;
  asm volatile("v_mul_i32_i24_sdwa %0, %1, %2 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1" : "=v"(p) : "v"(a), "v"(b)); r += p;
  asm volatile("v_mul_i32_i24_sdwa %0, %1, %2 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2" : "=v"(p) : "v"(a), "v"(b)); r += p;
  asm volatile("v_mul_i32_i24_sdwa %0, %1, %2 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3" : "=v"(p) : "v"(a), "v"(b)); r += p;
  return r;
}
__device__ __forceinline__ int sbytesum(int v){
  return (int)(int8_t)v + (int)(int8_t)(v >> 8) + (int)(int8_t)(v >> 16) + (int)(int8_t)(v >> 24);
}
__global__ void __launch_bounds__(256) gemm_tiled_sdwa(const Block* __restrict__ W, const BlockA* __restrict__ X,
                           float* __restrict__ C, int M, int K, int N){
  extern __shared__ __align__(16) unsigned char lds_raw[];
  int*    lWq = (int*)lds_raw;                            // 2048 int
  __half* lWs = (__half*)(lds_raw + 8192);                // 256
  int*    lXq = (int*)(lds_raw + 8192 + 512);             // 2064 int
  __half* lXd = (__half*)(lds_raw + 8192 + 512 + 8256);   // 256
  int*    lWsum = (int*)(lds_raw + 8192 + 512 + 8256 + 512);        // 256 int
  int*    lXsum = (int*)(lds_raw + 8192 + 512 + 8256 + 512 + 1024); // 256 int
  const int nb = K / 32;
  const int bm0 = blockIdx.y * 128, bn0 = blockIdx.x * 128;
  const int tid = threadIdx.y * 16 + threadIdx.x;
  const int tx = threadIdx.x, ty = threadIdx.y;
  float acc[8][8];
  #pragma unroll
  for(int r = 0; r < 8; r++) for(int j = 0; j < 8; j++) acc[r][j] = 0.f;
  const int stages = nb / 2;
  for(int s = 0; s < stages; s++){
    const int sb = s * 2;
    {
      const int row = tid / 2, b = tid % 2;
      const Block& g = W[(size_t)(bm0 + row) * nb + (sb + b)];
      int* dst = &lWq[(row * 2 + b) * 8];
      int ws = 0;
      #pragma unroll
      for(int w = 0; w < 8; w++){ int v; memcpy(&v, g.qs + 4*w, 4); ws += sbytesum(v); dst[w] = (int)((uint)v ^ 0x80808080u); }
      lWs[row * 2 + b] = g.d;
      lWsum[row * 2 + b] = ws;
    }
    {
      const int b = tid / 128, col = tid % 128;
      const BlockA& g = X[(size_t)(sb + b) * N + (bn0 + col)];
      int xs = 0;
      #pragma unroll
      for(int w = 0; w < 8; w++){ int v; memcpy(&v, g.qs + 4*w, 4); xs += sbytesum(v); lXq[(b * 8 + w) * 129 + col] = (int)((uint)v ^ 0x80808080u); }
      lXd[b * 128 + col] = g.d;
      lXsum[b * 128 + col] = xs;
    }
    __syncthreads();
    #pragma unroll
    for(int b = 0; b < 2; b++){
      float dxs[8];
      #pragma unroll
      for(int j = 0; j < 8; j++) dxs[j] = h2f(lXd[b * 128 + tx + 16 * j]);
      #pragma unroll
      for(int r = 0; r < 8; r++){
        const int grow = ty * 8 + r;
        const int* wq = &lWq[(grow * 2 + b) * 8];
        const float dw = h2f(lWs[grow * 2 + b]);
        const int ws = lWsum[grow * 2 + b];
        #pragma unroll
        for(int j = 0; j < 8; j++){
          const int col = tx + 16 * j;
          int P = 0;
          #pragma unroll
          for(int w = 0; w < 8; w++){
            const int xv = lXq[(b * 8 + w) * 129 + col];
            P = dot4_raw_g(wq[w], xv, P);
          }
          int Dint = P - 128 * (ws + lXsum[b * 128 + col]) - 524288;
          acc[r][j] += dw * dxs[j] * (float)Dint;
        }
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for(int r = 0; r < 8; r++)
    #pragma unroll
    for(int j = 0; j < 8; j++)
      C[(size_t)(bm0 + ty * 8 + r) * N + (bn0 + tx + 16 * j)] = acc[r][j];
}
'''
    MAIN = r'''
// ---------- B4 main ----------
#include <hipblas/hipblas.h>
static double median(std::vector<double> v){ std::sort(v.begin(), v.end()); return v[v.size()/2]; }
int main(){
  int dev = -1; CK(hipGetDevice(&dev));
  hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, dev));
  printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
  if(std::string(p.name).find("5700") == std::string::npos){ printf("ABORT: not the 5700\n"); return 3; }
  struct Shape{int M,K,N; bool speed; const char* tag;};
  std::vector<Shape> shapes = {
    {256,1024,256,false,"corr"},
    {256,2048,256,true,"k17-weak"},
    {1024,1024,1024,true,"sq1024"},
    {4096,4096,4096,true,"sq4096"},
    {2048,11008,256,true,"down17-weak"},
  };
  std::mt19937 rng(12345);
  std::normal_distribution<float> dw_(0.f, 0.08f), dx_(0.f, 0.5f);
  const int LDSB = 17472, LDSB4 = 19520;
  for(auto S : shapes){
    int M = S.M, K = S.K, N = S.N; int nb = K / 32;
    printf("MARK shape %s M=%d K=%d N=%d\n", S.tag, M, K, N);
    size_t wnum = (size_t)M * K, xnum = (size_t)K * N;
    std::vector<float> W(wnum), X(xnum);
    for(auto& v : W) v = dw_(rng);
    for(auto& v : X) v = dx_(rng);
    std::vector<Block> Wq((size_t)M * nb);
    quantize_b8x2(W.data(), Wq.data(), (size_t)M * nb);
    std::vector<BlockA> Xq((size_t)nb * N);
    {
      std::vector<float> col(K);
      for(int n = 0; n < N; n++){
        for(int k = 0; k < K; k++) col[k] = X[(size_t)k * N + n];
        std::vector<BlockA> cq(nb);
        quantize_q81(col.data(), cq.data(), nb);
        for(int b = 0; b < nb; b++) Xq[(size_t)b * N + n] = cq[b];
      }
    }
    std::vector<__half> Xh(xnum);
    for(size_t i = 0; i < xnum; i++) Xh[i] = f2h(X[i]);
    Block *dW; BlockA *dXq; __half *dXh; float *dC;
    CK(hipMalloc(&dW, Wq.size() * sizeof(Block)));
    CK(hipMalloc(&dXq, Xq.size() * sizeof(BlockA)));
    CK(hipMalloc(&dXh, xnum * sizeof(__half)));
    CK(hipMalloc(&dC, (size_t)M * N * sizeof(float)));
    CK(hipMemcpy(dW, Wq.data(), Wq.size() * sizeof(Block), hipMemcpyHostToDevice));
    CK(hipMemcpy(dXq, Xq.data(), Xq.size() * sizeof(BlockA), hipMemcpyHostToDevice));
    CK(hipMemcpy(dXh, Xh.data(), xnum * sizeof(__half), hipMemcpyHostToDevice));
    double cmax = 0;
    std::vector<double> Cq((size_t)M * N);
    for(int m = 0; m < M; m++) for(int n = 0; n < N; n++){
      double sq = 0;
      for(int b = 0; b < nb; b++){
        const Block& wb = Wq[(size_t)m * nb + b];
        const BlockA& xb = Xq[(size_t)b * N + n];
        int sumi = 0;
        for(int j = 0; j < 32; j++) sumi += (int)wb.qs[j] * (int)xb.qs[j];
        sq += (double)h2f(wb.d) * (double)h2f(xb.d) * (double)sumi;
      }
      Cq[(size_t)m * N + n] = sq; cmax = fmax(cmax, fabs(sq));
    }
    printf("MARK anchor done %s\n", S.tag);
    auto grade = [&](const char* name){
      std::vector<float> C((size_t)M * N);
      CK(hipMemcpy(C.data(), dC, (size_t)M * N * sizeof(float), hipMemcpyDeviceToHost));
      double mx = 0; for(size_t i = 0; i < (size_t)M * N; i++) mx = fmax(mx, fabs((double)C[i] - Cq[i]));
      double rel = mx / (cmax > 0 ? cmax : 1);
      printf("RSLT grade %s M=%d K=%d N=%d maxabs=%.3e rel=%.3e %s\n", name, M, K, N, mx, rel, (rel < 1e-3 ? "PASS" : "FAIL"));
      fflush(stdout);
      return rel;
    };
    dim3 blkB1(16, 16), grdB1((N + 15) / 16, (M + 15) / 16);
    dim3 blkT(16, 16), grdT(N / 128, M / 128);
    gemm_b8x2_q81<<<grdB1, blkB1>>>(dW, dXq, dC, M, K, N); CK(hipDeviceSynchronize()); grade("b1_gemm");
    gemm_tiled<0><<<grdT, blkT, LDSB>>>(dW, dXq, dC, M, K, N); CK(hipDeviceSynchronize()); grade("tiled_bm");
    double rel_sdwa = 0;
    gemm_tiled_sdwa<<<grdT, blkT, LDSB4>>>(dW, dXq, dC, M, K, N); CK(hipDeviceSynchronize());
    {
      std::vector<float> C((size_t)M * N);
      CK(hipMemcpy(C.data(), dC, (size_t)M * N * sizeof(float), hipMemcpyDeviceToHost));
      double mx = 0; for(size_t i = 0; i < (size_t)M * N; i++) mx = fmax(mx, fabs((double)C[i] - Cq[i]));
      rel_sdwa = mx / (cmax > 0 ? cmax : 1);
      printf("RSLT grade tiled_sdwa M=%d K=%d N=%d maxabs=%.3e rel=%.3e %s\n", M, K, N, mx, rel_sdwa, (rel_sdwa < 1e-3 ? "PASS" : "FAIL"));
      fflush(stdout);
    }
    bool sdwa_ok = rel_sdwa < 1e-5;
    printf("MARK sdwa_gate %s rel=%.3e bench=%s\n", S.tag, rel_sdwa, sdwa_ok ? "yes" : "no");
    if(!S.speed){ CK(hipFree(dW)); CK(hipFree(dXq)); CK(hipFree(dXh)); CK(hipFree(dC)); continue; }
    __half *dWf = nullptr; CK(hipMalloc(&dWf, wnum * sizeof(__half)));
    { size_t total = wnum; int th2 = 256; size_t gr = (total + th2 - 1) / th2;
      deq_kernel<<<(unsigned)gr, th2>>>(dW, dWf, total); CK(hipDeviceSynchronize()); }
    hipblasHandle_t hb2; hipblasStatus_t hs = hipblasCreate(&hb2);
    float alpha = 1.f, beta = 0.f;
    auto carrier = [&](){
      hipblasGemmEx(hb2, HIPBLAS_OP_N, HIPBLAS_OP_N, N, M, K, &alpha,
                    dXh, HIP_R_16F, N, dWf, HIP_R_16F, K, &beta,
                    dC, HIP_R_32F, N, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    };
    bool cok = (hs == HIPBLAS_STATUS_SUCCESS);
    if(cok){ carrier(); if(hipDeviceSynchronize() != hipSuccess) cok = false; }
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    auto timeit = [&](auto&& fn, int reps){
      std::vector<double> ts;
      for(int r = 0; r < reps; r++){
        CK(hipEventRecord(e0)); fn(); CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
        float ms; CK(hipEventElapsedTime(&ms, e0, e1)); ts.push_back(ms);
      }
      return median(ts);
    };
    std::vector<double> t_car, t_b1, t_tbm, t_tsd;
    for(int r = 0; r < 5; r++){
      if(cok) t_car.push_back(timeit([&]{ carrier(); }, 3));
      t_b1.push_back(timeit([&]{ gemm_b8x2_q81<<<grdB1, blkB1>>>(dW, dXq, dC, M, K, N); }, 3));
      t_tbm.push_back(timeit([&]{ gemm_tiled<0><<<grdT, blkT, LDSB>>>(dW, dXq, dC, M, K, N); }, 3));
      if(sdwa_ok) t_tsd.push_back(timeit([&]{ gemm_tiled_sdwa<<<grdT, blkT, LDSB4>>>(dW, dXq, dC, M, K, N); }, 3));
    }
    double gf = 2.0 * M * N * K / 1e9;
    if(cok) printf("RSLT time carrier M=%d K=%d N=%d med_ms=%.3f GFLOPS=%.1f\n", M, K, N, median(t_car), gf / median(t_car) * 1000.0);
    printf("RSLT time b1_gemm M=%d K=%d N=%d med_ms=%.3f GFLOPS=%.1f\n", M, K, N, median(t_b1), gf / median(t_b1) * 1000.0);
    printf("RSLT time tiled_bm M=%d K=%d N=%d med_ms=%.3f GFLOPS=%.1f\n", M, K, N, median(t_tbm), gf / median(t_tbm) * 1000.0);
    if(sdwa_ok) printf("RSLT time tiled_sdwa M=%d K=%d N=%d med_ms=%.3f GFLOPS=%.1f\n", M, K, N, median(t_tsd), gf / median(t_tsd) * 1000.0);
    else printf("RSLT time tiled_sdwa M=%d K=%d N=%d NOT_RUN (grade gate)\n", M, K, N);
    fflush(stdout);
    hipblasDestroy(hb2);
    CK(hipFree(dW)); CK(hipFree(dXq)); CK(hipFree(dXh)); CK(hipFree(dC)); CK(hipFree(dWf));
  }
  printf("ALLDONE\n");
  return 0;
}
'''
    if sdwa_form == 1:
        out("NOTE: FORM 1 won the probe; this harness implements FORM 2 only -> tiled_sdwa NOT_RUN in this job (follow-up needed)")
        CLK_STOP.set()
        hb("B4-sdwa DONE (form1 follow-up)")
        out("[done] B4-sdwa")
        raise SystemExit(0)
    src = base + TILED + MAIN
    open(f"{D}/b8x2_b4.hip.cpp", "w").write(src)
    out(f"SRC written {len(src)} bytes (form={sdwa_form})")
    rc, o = run(f"hipcc -O3 --offload-arch=gfx1010 --offload-arch=gfx1201 -I{D} -o {D}/b8x2_b4 {D}/b8x2_b4.hip.cpp -I/opt/rocm-7.2.4/include -L/opt/rocm-7.2.4/lib -lhipblas -L{RB}/lib -lrocblas -Wl,-rpath,{RB}/lib -Wl,-rpath,/opt/rocm-7.2.4/lib > {D}/cc.log 2>&1; echo rc=$?; grep -E 'error' {D}/cc.log | head -8", timeout=900)
    out("COMPILE " + o.strip().replace("\n", " | ")[:700])
    if os.path.exists(f"{D}/b8x2_b4"):
        hb("run GEMM harness (sampler live)")
        rc, o = run(f"{D}/b8x2_b4 2>&1", timeout=3000, env={"HIP_VISIBLE_DEVICES": "1"})
        open(f"{D}/run.txt", "w").write(o)
        for ln in o.splitlines():
            if ln.startswith(("RSLT", "DEVICE", "ALLDONE", "HIP ERR", "ABORT", "MARK")):
                out(ln[:230])
        out(f"RUN rc={rc}")
    else:
        out("RSLT gemm_harness NOT_RUN (build failed)")
CLK_STOP.set(); th.join(timeout=5)
if CLK:
    cs = sorted(CLK)
    n2000 = sum(1 for v in CLK if v >= 2000)
    out(f"CLKLOAD 5700 sclk (sysfs active level) whole job: n={len(cs)} min={cs[0]} median={cs[len(cs)//2]} max={cs[-1]} MHz frac>=2000MHz={n2000/len(CLK):.2f}")
else:
    out("CLKLOAD NO SAMPLES CAPTURED")
hb("B4-sdwa DONE")
out("[done] B4-sdwa")
