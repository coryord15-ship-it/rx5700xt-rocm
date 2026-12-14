#!/usr/bin/env python3
"""HIP goal Phase B2, job CANARY: post-update environment verification +
B1 harness re-run verbatim (same source, same shapes) + clock-under-load sampler.
Writes harness to ~/hip-kernel/v1/, compiles for gfx1010, runs on the 5700
(HIP ordinal 1, name-asserted). FP64 CPU anchor grades. Interleaved A/B vs
hipBLASLt FP16 carrier from ~/hipblaslt-gfx1010-install.
No model binaries run (own harness only) - network watch N/A, stated in output.
"""
import os, subprocess, time

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
D = f"{HOME}/hip-kernel/b2canary"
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

HARNESS = r'''
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <random>
#include <string>
#define CK(x) do{ auto _e=(x); if(_e!=hipSuccess){ printf("HIP ERR %s @%d\n", hipGetErrorString(_e), __LINE__); exit(2);} }while(0)

// B8-X2 block: fp16 scale, then 32 int8. 34 bytes packed, scale-first (ggml-identical).
struct __attribute__((packed)) Block { __half d; int8_t qs[32]; };
static_assert(sizeof(Block)==34, "block must be 34B");
// Q8_1 activation block (ggml-faithful): half d, half s, 32 int8 = 36B.
struct __attribute__((packed)) BlockA { __half d; __half s; int8_t qs[32]; };
static_assert(sizeof(BlockA)==36, "q8_1 block must be 36B");

static __host__ __device__ inline float h2f(__half h){ return __half2float(h); }
static __host__ __device__ inline __half f2h(float f){ return __float2half(f); }

// ---------- host quantizers ----------
static void quantize_b8x2(const float* w, Block* out, size_t nblocks){
  for(size_t b=0;b<nblocks;b++){
    const float* s = w + b*32;
    float mx = 0.f; for(int i=0;i<32;i++) mx = fmaxf(mx, fabsf(s[i]));
    float d = mx/127.f; out[b].d = f2h(d);
    float dd = h2f(out[b].d);
    for(int i=0;i<32;i++){
      int q = (dd>0)? (int)lrintf(s[i]/dd) : 0;
      q = q>127?127:(q<-127?-127:q);
      out[b].qs[i] = (int8_t)q;
    }
  }
}
static void quantize_q81(const float* x, BlockA* out, size_t nblocks){
  for(size_t b=0;b<nblocks;b++){
    const float* s = x + b*32;
    float mx = 0.f, sum = 0.f; for(int i=0;i<32;i++){ mx = fmaxf(mx, fabsf(s[i])); sum += s[i]; }
    float d = mx/127.f; out[b].d = f2h(d); out[b].s = f2h(sum);
    float dd = h2f(out[b].d);
    for(int i=0;i<32;i++){
      int q = (dd>0)? (int)lrintf(s[i]/dd) : 0;
      q = q>127?127:(q<-127?-127:q);
      out[b].qs[i] = (int8_t)q;
    }
  }
}
static float deq_w(const Block& b, int i){ return h2f(b.d) * (float)b.qs[i]; }
static float deq_a(const BlockA& b, int i){ return h2f(b.d) * (float)b.qs[i]; }

// ---------- device kernels ----------
__device__ __forceinline__ int dp4a_(int a, int b, int c){
  // v1 byte-MAC path: v_dot4_i32_i8 is feature-gated off under hipcc for gfx1010
  // (probes B1a-B1e; Tensile ships it only via standalone-assembled kernels).
  // B2 item: llvm-mc assembled dot4. v1 uses signed-byte multiply-accumulate.
  int r = c;
  r += ((a<<24)>>24) * ((b<<24)>>24);
  r += (((a>>8)<<24)>>24) * (((b>>8)<<24)>>24);
  r += (((a>>16)<<24)>>24) * (((b>>16)<<24)>>24);
  r += (a>>24) * (b>>24);
  return r;
}
// GEMV: y[m] = W_b8x2[m,:] . x_q81 ; one warp per row.
__global__ void gemv_b8x2(const Block* __restrict__ W, const BlockA* __restrict__ X,
                          float* __restrict__ Y, int K){
  int row = blockIdx.x * (blockDim.x/32) + (threadIdx.x/32);
  int lane = threadIdx.x % 32;
  int nb = K/32;
  float acc = 0.f;
  const Block* wrow = W + (size_t)row * nb;
  for(int b = lane; b < nb; b += 32){
    const Block& wb = wrow[b];
    const BlockA& xb = X[b];
    int sumi = 0;
    #pragma unroll
    for(int j=0;j<8;j++){
      int wv, xv;
      memcpy(&wv, wb.qs + 4*j, 4);
      memcpy(&xv, xb.qs + 4*j, 4);
      sumi = dp4a_(wv, xv, sumi);
    }
    acc += h2f(wb.d) * h2f(xb.d) * (float)sumi;
  }
  #pragma unroll
  for(int off=16; off>0; off>>=1) acc += __shfl_xor(acc, off);
  if(lane==0) Y[row] = acc;
}
// GEMM q8_1 path: C[m][n] = W_b8x2[m,:] . Xq81[:,n]; one thread per output.
__global__ void gemm_b8x2_q81(const Block* __restrict__ W, const BlockA* __restrict__ X,
                              float* __restrict__ C, int M, int K, int N){
  int m = blockIdx.y * blockDim.y + threadIdx.y;
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if(m>=M || n>=N) return;
  int nb = K/32;
  const Block* wrow = W + (size_t)m * nb;
  float acc = 0.f;
  for(int b=0;b<nb;b++){
    const Block& wb = wrow[b];
    const BlockA& xb = X[(size_t)b * N + n];
    int sumi = 0;
    #pragma unroll
    for(int j=0;j<8;j++){
      int wv, xv;
      memcpy(&wv, wb.qs + 4*j, 4);
      memcpy(&xv, xb.qs + 4*j, 4);
      sumi = dp4a_(wv, xv, sumi);
    }
    acc += h2f(wb.d) * h2f(xb.d) * (float)sumi;
  }
  C[(size_t)m * N + n] = acc;
}
// GEMM fp16-activation path: dequant weights on the fly, FMA with fp16 x.
__global__ void gemm_b8x2_f16(const Block* __restrict__ W, const __half* __restrict__ X,
                              float* __restrict__ C, int M, int K, int N){
  int m = blockIdx.y * blockDim.y + threadIdx.y;
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if(m>=M || n>=N) return;
  int nb = K/32;
  const Block* wrow = W + (size_t)m * nb;
  float acc = 0.f;
  for(int b=0;b<nb;b++){
    const Block& wb = wrow[b];
    float dw = h2f(wb.d);
    const __half* xcol = X + (size_t)b*32*N + n;
    #pragma unroll 8
    for(int j=0;j<32;j++) acc += dw * (float)wb.qs[j] * h2f(xcol[(size_t)j*N]);
  }
  C[(size_t)m * N + n] = acc;
}
// dequantize W to fp16 (carrier step 1)
__global__ void deq_kernel(const Block* __restrict__ W, __half* __restrict__ Wf, size_t total){
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if(i>=total) return;
  size_t b = i/32; int j = i%32;
  Wf[i] = f2h(h2f(W[b].d) * (float)W[b].qs[j]);
}
'''
open("/dev/null","w")  # placeholder no-op
print("part1 loaded", flush=True)

HARNESS_MAIN = r'''
// ---------- main ----------
#include <hipblas/hipblas.h>
static double median(std::vector<double> v){ std::sort(v.begin(), v.end()); return v[v.size()/2]; }

int main(){
  int dev=-1; CK(hipGetDevice(&dev));
  hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, dev));
  printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
  if(std::string(p.name).find("5700")==std::string::npos){ printf("ABORT: not the 5700\n"); return 3; }

  struct Shape{int M,K,N; bool speed;};
  std::vector<Shape> shapes = {
    {64,128,64,false},{256,1024,256,false},          // correctness
    {1024,1024,1024,true},{4096,4096,4096,true},    // GEMM speed
    {4096,4096,1,true},                             // GEMV speed (N=1 via gemv kernel + carrier)
  };
  std::mt19937 rng(12345);
  std::normal_distribution<float> dw_(0.f, 0.08f), dx_(0.f, 0.5f);

  for(auto S : shapes){
    int M=S.M, K=S.K, N=S.N; int nb = K/32;
    size_t wnum = (size_t)M*K, xnum = (size_t)K*N;
    std::vector<float> W(wnum), X(xnum);
    for(auto& v : W) v = dw_(rng);
    for(auto& v : X) v = dx_(rng);
    std::vector<Block> Wq((size_t)M*nb);
    quantize_b8x2(W.data(), Wq.data(), (size_t)M*nb);
    // X -> Q8_1 per column: block index b*N+n covers X[(b*32+j)*N+n]
    std::vector<BlockA> Xq((size_t)nb*N);
    {
      std::vector<float> col(K);
      for(int n=0;n<N;n++){
        for(int k=0;k<K;k++) col[k] = X[(size_t)k*N+n];
        std::vector<BlockA> cq(nb);
        quantize_q81(col.data(), cq.data(), nb);
        for(int b=0;b<nb;b++) Xq[(size_t)b*N+n] = cq[b];
      }
    }
    std::vector<__half> Xh(xnum);
    for(size_t i=0;i<xnum;i++) Xh[i] = f2h(X[i]);

    Block *dW; BlockA *dXq; __half *dXh; float *dC;
    CK(hipMalloc(&dW, Wq.size()*sizeof(Block)));
    CK(hipMalloc(&dXq, Xq.size()*sizeof(BlockA)));
    CK(hipMalloc(&dXh, xnum*sizeof(__half)));
    CK(hipMalloc(&dC, (size_t)M*N*sizeof(float)));
    CK(hipMemcpy(dW, Wq.data(), Wq.size()*sizeof(Block), hipMemcpyHostToDevice));
    CK(hipMemcpy(dXq, Xq.data(), Xq.size()*sizeof(BlockA), hipMemcpyHostToDevice));
    CK(hipMemcpy(dXh, Xh.data(), xnum*sizeof(__half), hipMemcpyHostToDevice));

    // ---- FP64 anchors (CPU) ----
    double cmax = 0;
    std::vector<double> Cq((size_t)M*N), Cp((size_t)M*N);
    for(int m=0;m<M;m++) for(int n=0;n<N;n++){
      double sq=0, sp=0;
      for(int b=0;b<nb;b++){
        const Block& wb = Wq[(size_t)m*nb+b];
        const BlockA& xb = Xq[(size_t)b*N+n];
        int sumi = 0;
        for(int j=0;j<32;j++){ sumi += (int)wb.qs[j]*(int)xb.qs[j]; sp += (double)deq_w(wb,j) * (double)X[(size_t)(b*32+j)*N+n]; }
        sq += (double)h2f(wb.d) * (double)h2f(xb.d) * (double)sumi;
      }
      Cq[(size_t)m*N+n]=sq; Cp[(size_t)m*N+n]=sp; cmax = fmax(cmax, fabs(sp));
    }
    auto grade = [&](const char* name, double tol){
      std::vector<float> C((size_t)M*N);
      CK(hipMemcpy(C.data(), dC, (size_t)M*N*sizeof(float), hipMemcpyDeviceToHost));
      double mx=0; for(int i=0;i<M*N;i++){ double e = fabs((double)C[i]-Cq[i]); mx = fmax(mx,e); }
      double rel = mx / (cmax>0?cmax:1);
      printf("RSLT grade %s M=%d K=%d N=%d maxabs=%.3e rel=%.3e %s\n", name, M,K,N, mx, rel, (rel<tol?"PASS":"FAIL"));
      return rel;
    };
    // correctness runs
    if(N>1){
      dim3 blk(16,16), grd((N+15)/16,(M+15)/16);
      gemm_b8x2_q81<<<grd,blk>>>(dW,dXq,dC,M,K,N); CK(hipDeviceSynchronize());
      grade("gemm_q81", 1e-3);
      gemm_b8x2_f16<<<grd,blk>>>(dW,dXh,dC,M,K,N); CK(hipDeviceSynchronize());
      // grade f16 path against Cp (fp32 activations): recompute rel vs Cp
      {
        std::vector<float> C((size_t)M*N);
        CK(hipMemcpy(C.data(), dC, (size_t)M*N*sizeof(float), hipMemcpyDeviceToHost));
        double mx=0; for(int i=0;i<M*N;i++) mx = fmax(mx, fabs((double)C[i]-Cp[i]));
        printf("RSLT grade gemm_f16 M=%d K=%d N=%d maxabs=%.3e rel=%.3e %s\n", M,K,N, mx, mx/cmax, (mx/cmax<2e-3?"PASS":"FAIL"));
      }
    } else {
      // GEMV correctness vs Cq column 0
      float* dY; CK(hipMalloc(&dY, M*sizeof(float)));
      gemv_b8x2<<<M/ (256/32), 256>>>(dW, dXq, dY, K); CK(hipDeviceSynchronize());
      std::vector<float> Y(M); CK(hipMemcpy(Y.data(), dY, M*sizeof(float), hipMemcpyDeviceToHost));
      double mx=0; for(int m=0;m<M;m++) mx = fmax(mx, fabs((double)Y[m]-Cq[m]));
      printf("RSLT grade gemv_q81 M=%d K=%d maxabs=%.3e rel=%.3e %s\n", M,K, mx, mx/cmax, (mx/cmax<1e-3?"PASS":"FAIL"));
      CK(hipFree(dY));
    }
    if(!S.speed){ CK(hipFree(dW)); CK(hipFree(dXq)); CK(hipFree(dXh)); CK(hipFree(dC)); continue; }

    // ---- timing (interleaved) ----
    __half *dWf=nullptr; CK(hipMalloc(&dWf, wnum*sizeof(__half)));
    {
      size_t total = wnum; int th=256; size_t gr=(total+th-1)/th;
      deq_kernel<<<(unsigned)gr, th>>>(dW, dWf, total); CK(hipDeviceSynchronize());
    }
    // Carrier: hipblasGemmEx FP16 on our from-source rocBLAS (smoke-verified B1d).
    // C_rm[M][N] = W*X  ==  col-major GemmEx(OP_N,OP_N, m=N, n=M, k=K, A=X(lda=N), B=Wf(ldb=K), C(ldc=N))
    hipblasHandle_t hb;
    hipblasStatus_t hs = hipblasCreate(&hb);
    float alpha=1.f, beta=0.f;
    auto carrier = [&](){
      hipblasGemmEx(hb, HIPBLAS_OP_N, HIPBLAS_OP_N, N, M, K, &alpha,
                    dXh, HIP_R_16F, N, dWf, HIP_R_16F, K, &beta,
                    dC, HIP_R_32F, N, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    };
    bool lt_ok = (hs == HIPBLAS_STATUS_SUCCESS);
    if(lt_ok){ carrier(); auto _e = hipDeviceSynchronize(); if(_e!=hipSuccess){ printf("RSLT carrier sync fail %s\n", hipGetErrorString(_e)); lt_ok=false; } }
    hipEvent_t e0,e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    auto timeit = [&](auto&& fn, int reps){
      std::vector<double> ts;
      for(int r=0;r<reps;r++){
        CK(hipEventRecord(e0)); fn(); CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
        float ms; CK(hipEventElapsedTime(&ms, e0, e1)); ts.push_back(ms);
      }
      return median(ts);
    };
    const int ROUNDS=5;
    std::vector<double> t_car, t_q81, t_f16, t_gemv;
    for(int r=0;r<ROUNDS;r++){
      if(lt_ok){ double t = timeit([&]{ carrier(); }, 3); t_car.push_back(t); }
      if(N>1){
        dim3 blk(16,16), grd((N+15)/16,(M+15)/16);
        t_q81.push_back(timeit([&]{ gemm_b8x2_q81<<<grd,blk>>>(dW,dXq,dC,M,K,N); }, 3));
        t_f16.push_back(timeit([&]{ gemm_b8x2_f16<<<grd,blk>>>(dW,dXh,dC,M,K,N); }, 3));
      } else {
        t_gemv.push_back(timeit([&]{ gemv_b8x2<<<M/(256/32),256>>>(dW, dXq, (float*)dC, K); }, 5));
      }
    }
    double gf = 2.0*M*N*K/1e9;
    if(lt_ok) printf("RSLT time carrier_gemm M=%d K=%d N=%d med_ms=%.3f GFLOPS=%.1f\n", M,K,N, median(t_car), gf/median(t_car)*1000.0);
    else printf("RSLT time carrier_gemm M=%d K=%d N=%d NOT_RUN (hipblasLt unavailable/failed)\n", M,K,N);
    if(N>1){
      printf("RSLT time gemm_q81 M=%d K=%d N=%d med_ms=%.3f GFLOPS=%.1f\n", M,K,N, median(t_q81), gf/median(t_q81)*1000.0);
      printf("RSLT time gemm_f16 M=%d K=%d N=%d med_ms=%.3f GFLOPS=%.1f\n", M,K,N, median(t_f16), gf/median(t_f16)*1000.0);
    } else {
      double bytes = (double)M*K*(34.0/32.0) + (double)K*36.0/32.0 + (double)M*4;
      printf("RSLT time gemv_q81 M=%d K=%d med_ms=%.3f GBs=%.1f\n", M,K, median(t_gemv), bytes/median(t_gemv)/1e6);
    }
    hipblasDestroy(hb);
    CK(hipFree(dW)); CK(hipFree(dXq)); CK(hipFree(dXh)); CK(hipFree(dC)); CK(hipFree(dWf));
  }
  printf("ALLDONE\n");
  return 0;
}
'''
print("part2 loaded", flush=True)

# ---------------- python driver ----------------
hb("B2 CANARY start: env verify + preamble")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
rc, o = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d dev=$dev control=$(cat $d/power/control)\"; fi; done")
out("PWR " + o.strip().replace("\n", " | ")[:400])
rc, o = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[|Used' | head -12")
out("VRAM " + o.strip().replace("\n", " | ")[:500])
rc, o = run("hipcc --version 2>/dev/null | head -2; ls /home/user/hipblaslt-gfx1010-install/lib/ 2>/dev/null | head -6")
out("ENV " + o.strip().replace("\n", " | ")[:400])
rc, o = run("uname -r; lsb_release -d 2>/dev/null; cat /opt/rocm-7.2.4/.info/version 2>/dev/null; dpkg-query -W -f='${Package} ${Version}\n' rocm-core 2>/dev/null | head -3; ls /var/log/apt/history.log >/dev/null 2>&1 && grep -A1 'Start-Date' /var/log/apt/history.log | tail -4")
out("SYS " + o.strip().replace("\n", " | ")[:600])
rc, o = run("rocminfo 2>/dev/null | grep -E 'Name:|Marketing Name' | head -24")
out("AGENTS " + o.strip().replace("\n", " | ")[:800])
rc, o = run("echo 07:00.0=$(cat /sys/bus/pci/devices/0000:07:00.0/power/control 2>/dev/null) 07:00.1=$(cat /sys/bus/pci/devices/0000:07:00.1/power/control 2>/dev/null)")
out("PWRCTL " + o.strip()[:160])


os.makedirs(D, exist_ok=True)
src = HARNESS + HARNESS_MAIN
open(f"{D}/b8x2_v1.hip.cpp", "w").write(src)
out(f"SRC written {len(src)} bytes")

env_run = {"HIP_VISIBLE_DEVICES": "1", "TENSILE_AUTO_GSU_ALGO": "1"}
hb("compile: harness with hipblas carrier (our rocblas)")
RB = "/home/user/rocblas-gfx1010-install"
rc, o = run(f"hipcc -O3 --offload-arch=gfx1010 -o {D}/b8x2_v1 {D}/b8x2_v1.hip.cpp -I/opt/rocm-7.2.4/include -L/opt/rocm-7.2.4/lib -lhipblas -L{RB}/lib -lrocblas -Wl,-rpath,{RB}/lib -Wl,-rpath,/opt/rocm-7.2.4/lib > {D}/cc-v1.log 2>&1; echo rc=$?; grep -E 'error' {D}/cc-v1.log | head -8", timeout=600)
out(f"COMPILE {o.strip()[:900]}")
import re as _re
_m = _re.search(r"rc=(\d+)", o)
if not _m or _m.group(1) != "0":
    out("BUILD FAILED"); out("[done] B2-CANARY"); raise SystemExit(1)

rc, o = run("rocm-smi --showclocks 2>/dev/null | grep -A2 'GPU\\[1\\]' | head -6")
out("CLK pre " + o.strip().replace("\n", " | ")[:300])

import threading, re as _reS
rc, o = run("rocm-smi --showproductname 2>/dev/null")
out("SMI-PRODUCT " + o.strip().replace("\n", " | ")[:500])
CLK_IDX = None; _cur = None
for _ln in o.splitlines():
    _mm = _reS.search(r"GPU\[(\d+)\]", _ln)
    if _mm: _cur = _mm.group(1)
    if "5700" in _ln and _cur is not None: CLK_IDX = _cur
out(f"CLKIDX 5700 rocm-smi index = {CLK_IDX}")
CLK_SAMPLES = []
CLK_STOP = threading.Event()
def _sampler():
    while not CLK_STOP.is_set():
        rc2, o2 = run(f"rocm-smi -d {CLK_IDX} --showclocks 2>/dev/null", timeout=25)
        _mm = _reS.search(r"sclk clock level: \d+ \((\d+)Mhz\)", o2)
        if _mm: CLK_SAMPLES.append(int(_mm.group(1)))
        CLK_STOP.wait(1.0)
_th = threading.Thread(target=_sampler, daemon=True); _th.start()
hb("run harness")
rc, o = run(f"{D}/b8x2_v1 2>&1", timeout=1500, env=env_run)
open(f"{D}/run3.txt", "w").write(o)
for ln in o.splitlines():
    if ln.startswith(("RSLT", "DEVICE", "ALLDONE", "HIP ERR", "ABORT")):
        out(ln[:220])
out(f"RUN rc={rc} full log {len(o)} chars -> {D}/run1.txt")

CLK_STOP.set(); _th.join(timeout=30)
if CLK_SAMPLES:
    _s = sorted(CLK_SAMPLES)
    out(f"CLKLOAD 5700 sclk under load: n={len(_s)} min={_s[0]} median={_s[len(_s)//2]} max={_s[-1]} MHz")
else:
    out("CLKLOAD NO SAMPLES CAPTURED")
rc, o = run("rocm-smi --showclocks 2>/dev/null | grep -A2 'GPU\\[1\\]' | head -6")
out("CLK post " + o.strip().replace("\n", " | ")[:300])
hb("B2 CANARY DONE")
out("[done] B1")
