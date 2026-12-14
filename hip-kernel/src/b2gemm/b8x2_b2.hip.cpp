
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
