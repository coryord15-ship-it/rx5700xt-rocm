#!/usr/bin/env python3
"""HIP goal Phase B2, job gemm: LDS-tiled GEMM + the i24/SDWA inner op.
(0) Census B1's compiled kernels (which VALU ops did byte-MAC codegen produce?).
(1) SDWA probe: dot4 via 4x v_mad_i32_i24_sdwa inline asm, verified vs the
    int64 anchor (1M random + signed-byte edge patterns). Gates the SDWA variant.
(2) Tiled GEMM (128x128 tile, BK=2 blocks, split-plane LDS tiles, thread tile
    8 rows x 8 strided cols) with two inner ops: B1 byte-MAC and SDWA.
    Correctness vs FP64 anchor; speed interleaved vs carrier + B1 gemm at
    1024^3 and 4096^3. Clock sampler (fixed regex) runs under load.
5700 only (ordinal 1, name-asserted). No model binaries - network watch N/A.
"""
import os, subprocess, time

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
D = f"{HOME}/hip-kernel/b2gemm"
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

hb("B2-gemm start: preamble")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
rc, o = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d dev=$dev control=$(cat $d/power/control)\"; fi; done")
out("PWR " + o.strip().replace("\n", " | ")[:300])
rc, o = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[1\\]|Used' | head -4")
out("VRAM " + o.strip().replace("\n", " | ")[:300])
os.makedirs(D, exist_ok=True)
LLVM = "/opt/rocm-7.2.4/llvm/bin"

hb("census: B1 binary instruction mix")
rc, o = run(f"{LLVM}/clang-offload-bundler -type=o -targets=hip-amdgcn-amd-amdhsa--gfx1010:xnack- -input {HOME}/hip-kernel/v1/b8x2_v1 -output {D}/b1-dev.o -unbundle 2>&1 | head -2; ls -la {D}/b1-dev.o 2>/dev/null; "
            f"if [ -s {D}/b1-dev.o ]; then {LLVM}/llvm-objdump -d {D}/b1-dev.o 2>/dev/null | grep -oE 'v_(dot[0-9]|mad|mul|pk_)[a-z0-9_]*' | sort | uniq -c | sort -rn | head -12; fi", timeout=600)
out("B1-CENSUS " + o.strip().replace("\n", " | ")[:800])

PROBE = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
#define CK(x) do{ auto _e=(x); if(_e!=hipSuccess){ printf("HIP ERR %s @%d\n", hipGetErrorString(_e), __LINE__); exit(2);} }while(0)
__device__ __forceinline__ int dot4_sdwa(int a, int b, int c){
  int r = c;
  asm volatile("v_mad_i32_i24_sdwa %0, %1, %2, %0 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0" : "+v"(r) : "v"(a), "v"(b));
  asm volatile("v_mad_i32_i24_sdwa %0, %1, %2, %0 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1" : "+v"(r) : "v"(a), "v"(b));
  asm volatile("v_mad_i32_i24_sdwa %0, %1, %2, %0 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2" : "+v"(r) : "v"(a), "v"(b));
  asm volatile("v_mad_i32_i24_sdwa %0, %1, %2, %0 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3" : "+v"(r) : "v"(a), "v"(b));
  return r;
}
__global__ void k_sdwa(const int* A, const int* B, const int* C, int* O, int n){
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if(i < n) O[i] = dot4_sdwa(A[i], B[i], C[i]);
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
int main(){
  int dev = -1; CK(hipGetDevice(&dev));
  hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, dev));
  printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
  if(std::string(p.name).find("5700") == std::string::npos){ printf("ABORT: not the 5700\n"); return 3; }
  const int N = 1 << 20;
  std::vector<int32_t> A(N), B(N), C(N), O(N);
  std::mt19937 rng(31337);
  for(int i = 0; i < N; i++){ A[i] = (int32_t)rng(); B[i] = (int32_t)rng(); C[i] = (int32_t)rng(); }
  A[0]=0x7f7f7f7f; B[0]=(int32_t)0x80808080; C[0]=INT32_MAX;
  A[1]=(int32_t)0x80808080; B[1]=(int32_t)0x80808080; C[1]=INT32_MIN;
  A[2]=0x01020304; B[2]=0x05060708; C[2]=1000000;
  A[3]=0x00000080; B[3]=0x00000080; C[3]=0;
  int32_t *dA,*dB,*dC,*dO;
  CK(hipMalloc(&dA, N*4)); CK(hipMalloc(&dB, N*4)); CK(hipMalloc(&dC, N*4)); CK(hipMalloc(&dO, N*4));
  CK(hipMemcpy(dA, A.data(), N*4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dB, B.data(), N*4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dC, C.data(), N*4, hipMemcpyHostToDevice));
  k_sdwa<<<(N+255)/256, 256>>>(dA, dB, dC, dO, N);
  CK(hipDeviceSynchronize());
  CK(hipMemcpy(O.data(), dO, N*4, hipMemcpyDeviceToHost));
  long bad = 0; int fb = -1;
  for(int i = 0; i < N; i++){ if(O[i] != anchor(A[i], B[i], C[i])){ bad++; if(fb < 0) fb = i; } }
  printf("RSLT sdwa_verify N=%d bad=%ld %s\n", N, bad, bad == 0 ? "PASS" : "FAIL");
  if(fb >= 0) printf("RSLT firstbad i=%d got=%d want=%d a=%08x b=%08x c=%d\n", fb, O[fb], anchor(A[fb], B[fb], C[fb]), (uint32_t)A[fb], (uint32_t)B[fb], C[fb]);
  printf("ALLDONE\n");
  return bad == 0 ? 0 : 1;
}
'''
open(f"{D}/probe.cpp", "w").write(PROBE)
hb("SDWA probe: compile + verify")
rc, o = run(f"hipcc -O3 --offload-arch=gfx1010 -o {D}/probe {D}/probe.cpp 2>&1 | head -8; echo built; ls -la {D}/probe 2>/dev/null", timeout=600)
out("PROBE-BUILD " + o.strip().replace("\n", " | ")[:600])
have_sdwa = False
if os.path.exists(f"{D}/probe"):
    rc, o = run(f"{D}/probe 2>&1", timeout=300, env={"HIP_VISIBLE_DEVICES": "1"})
    for ln in o.splitlines():
        if ln.startswith(("RSLT", "DEVICE", "ALLDONE", "HIP ERR", "ABORT")):
            out(ln[:220])
        if "sdwa_verify" in ln and "PASS" in ln: have_sdwa = True
    out(f"PROBE-RUN rc={rc} have_sdwa={have_sdwa}")
    rc, o = run(f"{LLVM}/clang-offload-bundler -type=o -targets=hip-amdgcn-amd-amdhsa--gfx1010:xnack- -input {D}/probe -output {D}/probe-dev.o -unbundle 2>&1 | head -2; "
                f"if [ -s {D}/probe-dev.o ]; then {LLVM}/llvm-objdump -d {D}/probe-dev.o 2>/dev/null | grep -c 'sdwa'; fi", timeout=300)
    out("PROBE-SDWA-COUNT " + o.strip().replace("\n", " | ")[:300])
else:
    out("RSLT sdwa_verify NOT_RUN (probe build failed)")

hb("build main harness: B1 source (cut at main) + tiled kernels + new main")
b1src = open(f"{HOME}/hip-kernel/v1/b8x2_v1.hip.cpp").read()
cut = b1src.index("// ---------- main ----------")
base = b1src[:cut]
open(f"{D}/sdwa_ok.h", "w").write(f"#pragma once\n#define HAVE_SDWA {1 if have_sdwa else 0}\n")

TILED = r'''
// ================= B2 tiled GEMM =================
#include "sdwa_ok.h"
__device__ __forceinline__ int dot4_sdwa2(int a, int b, int c){
#if HAVE_SDWA
  int r = c;
  asm volatile("v_mad_i32_i24_sdwa %0, %1, %2, %0 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0" : "+v"(r) : "v"(a), "v"(b));
  asm volatile("v_mad_i32_i24_sdwa %0, %1, %2, %0 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1" : "+v"(r) : "v"(a), "v"(b));
  asm volatile("v_mad_i32_i24_sdwa %0, %1, %2, %0 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2" : "+v"(r) : "v"(a), "v"(b));
  asm volatile("v_mad_i32_i24_sdwa %0, %1, %2, %0 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3" : "+v"(r) : "v"(a), "v"(b));
  return r;
#else
  return dp4a_(a, b, c);
#endif
}
// Tile: 128x128 out, BK = 2 blocks (64 K-elems), block 16x16 threads,
// thread tile: 8 rows (ty*8+r) x 8 cols (tx + 16*j, strided).
// LDS split-plane: Wq [128][2][8] int (8192B) | Ws [128][2] half (512B)
//                  Xq [2][8][129] int (8256B) | Xd [2][128] half (512B) = 17472 B
template<int MODE>  // 0 = byte-MAC (dp4a_), 1 = SDWA
__global__ void __launch_bounds__(256) gemm_tiled(const Block* __restrict__ W, const BlockA* __restrict__ X,
                           float* __restrict__ C, int M, int K, int N){
  extern __shared__ __align__(16) unsigned char lds_raw[];
  int*    lWq = (int*)lds_raw;                          // 2048 int
  __half* lWs = (__half*)(lds_raw + 8192);              // 256
  int*    lXq = (int*)(lds_raw + 8192 + 512);           // 2064 int
  __half* lXd = (__half*)(lds_raw + 8192 + 512 + 8256); // 256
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
    { // stage W: one (row,b) per thread
      const int row = tid / 2, b = tid % 2;
      const Block& g = W[(size_t)(bm0 + row) * nb + (sb + b)];
      int* dst = &lWq[(row * 2 + b) * 8];
      #pragma unroll
      for(int w = 0; w < 8; w++){ int v; memcpy(&v, g.qs + 4*w, 4); dst[w] = v; }
      lWs[row * 2 + b] = g.d;
    }
    { // stage X: one (b,col) per thread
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
'''
MAIN = r'''
// ---------- B2 main ----------
#include <hipblas/hipblas.h>
static double median(std::vector<double> v){ std::sort(v.begin(), v.end()); return v[v.size()/2]; }
int main(){
  int dev = -1; CK(hipGetDevice(&dev));
  hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, dev));
  printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
  if(std::string(p.name).find("5700") == std::string::npos){ printf("ABORT: not the 5700\n"); return 3; }
  printf("HAVE_SDWA %d\n", HAVE_SDWA);
  struct Shape{int M,K,N; bool speed;};
  std::vector<Shape> shapes = {
    {256,1024,256,false},
    {1024,1024,1024,true},
    {4096,4096,4096,true},
  };
  std::mt19937 rng(12345);
  std::normal_distribution<float> dw_(0.f, 0.08f), dx_(0.f, 0.5f);
  const int LDSB = 17472;
  for(auto S : shapes){
    int M = S.M, K = S.K, N = S.N; int nb = K / 32;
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
    // FP64 anchor (q8_1 path), same as B1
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
    auto grade = [&](const char* name){
      std::vector<float> C((size_t)M * N);
      CK(hipMemcpy(C.data(), dC, (size_t)M * N * sizeof(float), hipMemcpyDeviceToHost));
      double mx = 0; for(size_t i = 0; i < (size_t)M * N; i++) mx = fmax(mx, fabs((double)C[i] - Cq[i]));
      double rel = mx / (cmax > 0 ? cmax : 1);
      printf("RSLT grade %s M=%d K=%d N=%d maxabs=%.3e rel=%.3e %s\n", name, M, K, N, mx, rel, (rel < 1e-3 ? "PASS" : "FAIL"));
    };
    dim3 blkB1(16, 16), grdB1((N + 15) / 16, (M + 15) / 16);
    dim3 blkT(16, 16), grdT(N / 128, M / 128);
    gemm_b8x2_q81<<<grdB1, blkB1>>>(dW, dXq, dC, M, K, N); CK(hipDeviceSynchronize()); grade("b1_gemm");
    gemm_tiled<0><<<grdT, blkT, LDSB>>>(dW, dXq, dC, M, K, N); CK(hipDeviceSynchronize()); grade("tiled_bm");
#if HAVE_SDWA
    gemm_tiled<1><<<grdT, blkT, LDSB>>>(dW, dXq, dC, M, K, N); CK(hipDeviceSynchronize()); grade("tiled_sdwa");
#else
    printf("RSLT grade tiled_sdwa M=%d K=%d N=%d NOT_RUN (sdwa probe failed)\n", M, K, N);
#endif
    if(!S.speed){ CK(hipFree(dW)); CK(hipFree(dXq)); CK(hipFree(dXh)); CK(hipFree(dC)); continue; }
    // carrier setup
    __half *dWf = nullptr; CK(hipMalloc(&dWf, wnum * sizeof(__half)));
    { size_t total = wnum; int th = 256; size_t gr = (total + th - 1) / th;
      deq_kernel<<<(unsigned)gr, th>>>(dW, dWf, total); CK(hipDeviceSynchronize()); }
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
#if HAVE_SDWA
      t_tsd.push_back(timeit([&]{ gemm_tiled<1><<<grdT, blkT, LDSB>>>(dW, dXq, dC, M, K, N); }, 3));
#endif
    }
    double gf = 2.0 * M * N * K / 1e9;
    if(cok) printf("RSLT time carrier M=%d K=%d N=%d med_ms=%.3f GFLOPS=%.1f\n", M, K, N, median(t_car), gf / median(t_car) * 1000.0);
    printf("RSLT time b1_gemm M=%d K=%d N=%d med_ms=%.3f GFLOPS=%.1f\n", M, K, N, median(t_b1), gf / median(t_b1) * 1000.0);
    printf("RSLT time tiled_bm M=%d K=%d N=%d med_ms=%.3f GFLOPS=%.1f\n", M, K, N, median(t_tbm), gf / median(t_tbm) * 1000.0);
#if HAVE_SDWA
    printf("RSLT time tiled_sdwa M=%d K=%d N=%d med_ms=%.3f GFLOPS=%.1f\n", M, K, N, median(t_tsd), gf / median(t_tsd) * 1000.0);
#else
    printf("RSLT time tiled_sdwa M=%d K=%d N=%d NOT_RUN (sdwa probe failed)\n", M, K, N);
#endif
    hipblasDestroy(hb2);
    CK(hipFree(dW)); CK(hipFree(dXq)); CK(hipFree(dXh)); CK(hipFree(dC)); CK(hipFree(dWf));
  }
  printf("ALLDONE\n");
  return 0;
}
'''
src = base + TILED + MAIN
open(f"{D}/b8x2_b2.hip.cpp", "w").write(src)
out(f"SRC written {len(src)} bytes (sdwa={have_sdwa})")
RB = "/home/user/rocblas-gfx1010-install"
rc, o = run(f"hipcc -O3 --offload-arch=gfx1010 -I{D} -o {D}/b8x2_b2 {D}/b8x2_b2.hip.cpp -I/opt/rocm-7.2.4/include -L/opt/rocm-7.2.4/lib -lhipblas -L{RB}/lib -lrocblas -Wl,-rpath,{RB}/lib -Wl,-rpath,/opt/rocm-7.2.4/lib > {D}/cc.log 2>&1; echo rc=$?; grep -E 'error' {D}/cc.log | head -8", timeout=900)
out("COMPILE " + o.strip().replace("\n", " | ")[:700])
import re as _re3
_m = _re3.search(r"rc=(\d+)", o)
if not _m or _m.group(1) != "0":
    out("BUILD FAILED"); out("[done] B2-gemm"); raise SystemExit(1)

# clock sampler (fixed regex) under load
import threading, re as _reS
CLK_SAMPLES = []
CLK_STOP = threading.Event()
def _sampler():
    while not CLK_STOP.is_set():
        rc2, o2 = run("rocm-smi -d 1 --showclocks 2>/dev/null", timeout=25)
        _mm = _reS.search(r"sclk clock level: [0-9]+: \(([0-9]+)Mhz\)", o2)
        if _mm: CLK_SAMPLES.append(int(_mm.group(1)))
        CLK_STOP.wait(1.0)
_th = threading.Thread(target=_sampler, daemon=True); _th.start()
hb("run bench harness (sampler live)")
rc, o = run(f"{D}/b8x2_b2 2>&1", timeout=3000, env={"HIP_VISIBLE_DEVICES": "1"})
CLK_STOP.set(); _th.join(timeout=30)
open(f"{D}/run.txt", "w").write(o)
for ln in o.splitlines():
    if ln.startswith(("RSLT", "DEVICE", "HAVE_SDWA", "ALLDONE", "HIP ERR", "ABORT")):
        out(ln[:220])
out(f"RUN rc={rc}")
if CLK_SAMPLES:
    _s = sorted(CLK_SAMPLES)
    out(f"CLKLOAD 5700 sclk during bench: n={len(_s)} min={_s[0]} median={_s[len(_s)//2]} max={_s[-1]} MHz")
else:
    out("CLKLOAD NO SAMPLES CAPTURED")
hb("B2-gemm DONE")
out("[done] B2-gemm")
