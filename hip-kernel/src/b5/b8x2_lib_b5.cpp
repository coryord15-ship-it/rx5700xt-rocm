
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
// V4: B1 shape, __ldg loads.
__global__ void gemv_v4_ldg(const Block* __restrict__ W, const BlockA* __restrict__ X,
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
    for(int j = 0; j < 8; j++){
      int wv = __ldg((const int*)(wb.qs + 4*j));
      int xv = __ldg((const int*)(xb.qs + 4*j));
      sumi = dp4a_(wv, xv, sumi);
    }
    acc += h2f(wb.d) * h2f(xb.d) * (float)sumi;
  }
  #pragma unroll
  for(int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
  if(lane == 0) Y[row] = acc;
}

#include <hipblas/hipblas.h>
// ================= B3 additions =================
// Device activation quantizer: mirrors host quantize_q81 exactly
// (d = f2h(amax/127), codes vs h2f(d), s = f2h(sum of original values)).
// One thread per (block b, token n); writes BlockA in [b][n] layout.
__global__ void quantize_act_kernel(const float* __restrict__ X, BlockA* __restrict__ Xq, int K, int N){
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int nb = K / 32;
  if(idx >= (size_t)nb * N) return;
  int b = (int)(idx / N), n = (int)(idx % N);
  const float* s = X + (size_t)n * K + b * 32;
  float mx = 0.f, sum = 0.f;
  for(int i = 0; i < 32; i++){ float v = s[i]; mx = fmaxf(mx, fabsf(v)); sum += v; }
  BlockA out;
  out.d = f2h(mx / 127.f);
  out.s = f2h(sum);
  float dd = h2f(out.d);
  for(int i = 0; i < 32; i++){
    int q = (dd > 0) ? (int)lrintf(s[i] / dd) : 0;
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    out.qs[i] = (int8_t)q;
  }
  Xq[idx] = out;
}

// ================= B4: SDWA asm GEMM path (k_sdwagemm.hsaco) =================
__global__ void quantize_act_kernel_xs(const float* __restrict__ X, BlockA* __restrict__ Xq, int32_t* __restrict__ Xs, int K, int N){
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int nb = K / 32;
  if(idx >= (size_t)nb * N) return;
  int b = (int)(idx / N), n = (int)(idx % N);
  const float* s = X + (size_t)n * K + b * 32;
  float mx = 0.f, sum = 0.f;
  for(int i = 0; i < 32; i++){ float v = s[i]; mx = fmaxf(mx, fabsf(v)); sum += v; }
  BlockA out;
  out.d = f2h(mx / 127.f);
  out.s = f2h(sum);
  float dd = h2f(out.d);
  int csum = 0;
  for(int i = 0; i < 32; i++){
    int q = (dd > 0) ? (int)lrintf(s[i] / dd) : 0;
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    out.qs[i] = (int8_t)q;
    csum += q;
  }
  Xq[idx] = out;
  Xs[idx] = csum;
}
__global__ void wsum_kernel(const uint8_t* __restrict__ Wb, int32_t* __restrict__ Ws, int nblocks){
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if(idx >= (size_t)nblocks) return;
  const uint8_t* base = Wb + idx * 34;
  int s2 = 0;
  for(int j = 0; j < 32; j++) s2 += (int)(int8_t)base[2 + j];
  Ws[idx] = s2;
}
static int32_t* g_scratchWs = nullptr; static size_t g_scratchWs_sz = 0;
static int32_t* g_scratchXs = nullptr; static size_t g_scratchXs_sz = 0;
static int ensure_scratch_sdwa(size_t wsnum, size_t xsnum){
  if(wsnum > g_scratchWs_sz){ if(g_scratchWs) hipFree(g_scratchWs); if(hipMalloc(&g_scratchWs, wsnum * 4) != hipSuccess) return 13; g_scratchWs_sz = wsnum; }
  if(xsnum > g_scratchXs_sz){ if(g_scratchXs) hipFree(g_scratchXs); if(hipMalloc(&g_scratchXs, xsnum * 4) != hipSuccess) return 14; g_scratchXs_sz = xsnum; }
  return 0;
}
static hipModule_t g_sdwa_mod = nullptr;
static hipFunction_t g_sdwa_fn = nullptr;
static int g_sdwa_state = 0;  // 0 untried, 1 ok, -1 failed
static int g_sdwa_hits = 0;
static int sdwa_ensure_module(){
  if(g_sdwa_state != 0) return g_sdwa_state == 1 ? 0 : -1;
  const char* path = getenv("B8X2_SDWA_HSACO");
  if(!path || !*path) path = "/home/user/hip-kernel/b4sdwa2/k_sdwagemm.hsaco";
  if(hipModuleLoad(&g_sdwa_mod, path) != hipSuccess){ g_sdwa_state = -1; return -1; }
  if(hipModuleGetFunction(&g_sdwa_fn, g_sdwa_mod, "k_sdwagemm") != hipSuccess){ g_sdwa_state = -1; return -1; }
  g_sdwa_state = 1;
  return 0;
}
extern "C" int b8x2_sdwa_hits(){ return g_sdwa_hits; }
static int g_b1_hits = 0;
extern "C" int b8x2_b1_hits(){ return g_b1_hits; }
// fp16 transpose+cast for the carrier: Xh[k*N+n] = f2h(X[n*K+k])
__global__ void xpose_cast_kernel(const float* __restrict__ X, __half* __restrict__ Xh, int K, int N){
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if(idx >= (size_t)K * N) return;
  int k = (int)(idx / N), n = (int)(idx % N);
  Xh[idx] = f2h(X[(size_t)n * K + k]);
}
// output transpose: Y[n*M+m] = C[m*N+n]
__global__ void xpose_out_kernel(const float* __restrict__ C, float* __restrict__ Y, int M, int N){
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if(idx >= (size_t)M * N) return;
  int m = (int)(idx / N), n = (int)(idx % N);
  Y[(size_t)n * M + m] = C[idx];
}
static float* g_scratchC = nullptr; static size_t g_scratchC_sz = 0;
static BlockA* g_scratchXq = nullptr; static size_t g_scratchXq_sz = 0;
static __half* g_scratchXh = nullptr; static size_t g_scratchXh_sz = 0;
static int ensure_scratch(size_t cnum, size_t xqnum, size_t xhnum){
  if(cnum > g_scratchC_sz){ if(g_scratchC) hipFree(g_scratchC); if(hipMalloc(&g_scratchC, cnum * 4) != hipSuccess) return 10; g_scratchC_sz = cnum; }
  if(xqnum > g_scratchXq_sz){ if(g_scratchXq) hipFree(g_scratchXq); if(hipMalloc(&g_scratchXq, xqnum * sizeof(BlockA)) != hipSuccess) return 11; g_scratchXq_sz = xqnum; }
  if(xhnum > g_scratchXh_sz){ if(g_scratchXh) hipFree(g_scratchXh); if(hipMalloc(&g_scratchXh, xhnum * 2) != hipSuccess) return 12; g_scratchXh_sz = xhnum; }
  return 0;
}
// B8-X2 linear: Y[N,M] = X[N,K] . W[M,K]^T, W packed 34B blocks.
// Path: N==1 -> v4_ldg GEMV; N%128==0 && M%128==0 && nb even -> tiled GEMM;
// else B1 GEMM. Returns 0 on success, nonzero on unsupported/error.
extern "C" int b8x2_linear(const float* X, const void* Wp, float* Y, int N, int K, int M){
  const Block* W = (const Block*)Wp;
  int nb = K / 32;
  if(K % 32 != 0) return 20;
  int rc = ensure_scratch((size_t)M * N, (size_t)nb * N, 0);
  if(rc) return rc;
  float* C = g_scratchC; BlockA* Xq = g_scratchXq;
  const bool sdwa_cell = (N == 256 && M == 256);
  const bool thin_m = (M <= 256) && (N > 1);  // B5: thin-M -> B1 GEMM (B4 finding: b1 2,566 vs tiled 704 GFLOPS at k17); supersedes the SDWA dispatch at (256,256), which b1 also beat kernel-side (2,566 vs 2,030)
  if(sdwa_cell && !thin_m){
    int rc2 = ensure_scratch_sdwa((size_t)M * nb, (size_t)nb * N);
    if(rc2) return rc2;
    { size_t tot = (size_t)nb * N; quantize_act_kernel_xs<<<(unsigned)((tot + 255) / 256), 256>>>(X, Xq, g_scratchXs, K, N); }
    { size_t tot = (size_t)M * nb; wsum_kernel<<<(unsigned)((tot + 255) / 256), 256>>>((const uint8_t*)W, g_scratchWs, (int)tot); }
  } else {
    { size_t tot = (size_t)nb * N; quantize_act_kernel<<<(unsigned)((tot + 255) / 256), 256>>>(X, Xq, K, N); }
  }
  if(hipGetLastError() != hipSuccess) return 21;
  if(sdwa_cell && !thin_m && sdwa_ensure_module() == 0){
    const void* Wv = (const void*)W; BlockA* Xv = Xq; int32_t* Wsv = g_scratchWs; int32_t* Xsv = g_scratchXs; float* Cv = C;
    int iM = M, iK = K, iN = N, inb = nb;
    void* kargs[] = { &Wv, &Xv, &Wsv, &Xsv, &Cv, &iM, &iK, &iN, &inb };
    if(hipModuleLaunchKernel(g_sdwa_fn, N / 16, M / 16, 1, 16, 16, 1, 0, 0, kargs, nullptr) != hipSuccess) return 26;
    g_sdwa_hits++;
  } else if(thin_m){
    dim3 blk(16, 16), grd((N + 15) / 16, (M + 15) / 16);
    gemm_b8x2_q81<<<grd, blk>>>(W, Xq, C, M, K, N);
    g_b1_hits++;
  } else if(N == 1){
    if(M % 8 != 0) return 22;
    gemv_v4_ldg<<<M / 8, 256>>>(W, Xq, C, K);
  } else if(N % 128 == 0 && M % 128 == 0 && (nb % 2) == 0){
    dim3 blk(16, 16), grd(N / 128, M / 128);
    gemm_tiled<0><<<grd, blk, 17472>>>(W, Xq, C, M, K, N);
  } else {
    dim3 blk(16, 16), grd((N + 15) / 16, (M + 15) / 16);
    gemm_b8x2_q81<<<grd, blk>>>(W, Xq, C, M, K, N);
  }
  if(hipGetLastError() != hipSuccess) return 23;
  if(N == 1){ if(hipMemcpy(Y, C, (size_t)M * 4, hipMemcpyDeviceToDevice) != hipSuccess) return 24; }
  else { size_t tot = (size_t)M * N; xpose_out_kernel<<<(unsigned)((tot + 255) / 256), 256>>>(C, Y, M, N); if(hipGetLastError() != hipSuccess) return 25; }
  return 0;
}
// Dequantize packed weights to fp16 [M,K] (B1 deq_kernel).
extern "C" int b8x2_dequantize(const void* Wp, __half* Wf, int M, int K){
  size_t total = (size_t)M * K;
  deq_kernel<<<(unsigned)((total + 255) / 256), 256>>>((const Block*)Wp, Wf, total);
  return hipGetLastError() == hipSuccess ? 0 : 30;
}
// FP16 carrier linear via hipblasGemmEx on the linked rocBLAS (B1/B2 route):
// Y[N,M] = X[N,K] . Wf[M,K]^T, Wf fp16 row-major. Handle passed as void*.
extern "C" int carrier_linear(void* hh, const __half* Wf, const float* X, float* Y, int N, int K, int M){
  hipblasHandle_t hb = (hipblasHandle_t)hh;
  int rc = ensure_scratch((size_t)M * N, 0, (size_t)K * N);
  if(rc) return rc;
  float* C = g_scratchC; __half* Xh = g_scratchXh;
  { size_t tot = (size_t)K * N; xpose_cast_kernel<<<(unsigned)((tot + 255) / 256), 256>>>(X, Xh, K, N); }
  if(hipGetLastError() != hipSuccess) return 40;
  float alpha = 1.f, beta = 0.f;
  hipblasStatus_t st = hipblasGemmEx(hb, HIPBLAS_OP_N, HIPBLAS_OP_N, N, M, K, &alpha,
                    Xh, HIP_R_16F, N, Wf, HIP_R_16F, K, &beta,
                    C, HIP_R_32F, N, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
  if(st != HIPBLAS_STATUS_SUCCESS) return 41;
  if(N == 1){ if(hipMemcpy(Y, C, (size_t)M * 4, hipMemcpyDeviceToDevice) != hipSuccess) return 42; }
  else { size_t tot = (size_t)M * N; xpose_out_kernel<<<(unsigned)((tot + 255) / 256), 256>>>(C, Y, M, N); if(hipGetLastError() != hipSuccess) return 43; }
  return 0;
}
extern "C" void* carrier_create(){ hipblasHandle_t h = nullptr; if(hipblasCreate(&h) != HIPBLAS_STATUS_SUCCESS) return nullptr; return (void*)h; }
extern "C" void carrier_destroy(void* h){ if(h) hipblasDestroy((hipblasHandle_t)h); }
extern "C" int b8x2_sync(){ return hipDeviceSynchronize() == hipSuccess ? 0 : 50; }
extern "C" int b8x2_device_name(char* buf, int len){
  int dev = -1; if(hipGetDevice(&dev) != hipSuccess) return 60;
  hipDeviceProp_t p; if(hipGetDeviceProperties(&p, dev) != hipSuccess) return 61;
  snprintf(buf, len, "%s", p.name);
  return std::string(p.name).find("5700") != std::string::npos ? 0 : 62;
}

#ifdef B3_HARNESS_MAIN
#include <fstream>
static bool readfile(const char* path, void* dst, size_t bytes){
  std::ifstream f(path, std::ios::binary); if(!f) return false;
  f.read((char*)dst, bytes); return (size_t)f.gcount() == bytes;
}
static bool writefile(const char* path, const void* src, size_t bytes){
  std::ofstream f(path, std::ios::binary); if(!f) return false;
  f.write((const char*)src, bytes); return f.good();
}
int main(int argc, char** argv){
  // args: packed x yprefix M K N wf16
  if(argc < 8){ printf("usage: harness packed x yprefix M K N wf16\n"); return 2; }
  const char* ppath = argv[1]; const char* xpath = argv[2]; const char* ypre = argv[3];
  int M = atoi(argv[4]), K = atoi(argv[5]), N = atoi(argv[6]);
  const char* wfpath = argv[7];
  int dev = -1; CK(hipGetDevice(&dev));
  hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, dev));
  printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
  if(std::string(p.name).find("5700") == std::string::npos){ printf("ABORT: not the 5700\n"); return 3; }
  int nb = K / 32;
  std::vector<uint8_t> Wp((size_t)M * nb * 34);
  std::vector<float> X((size_t)N * K), Y((size_t)N * M);
  std::vector<__half> Wf16((size_t)M * K);
  if(!readfile(ppath, Wp.data(), Wp.size())){ printf("READFAIL packed\n"); return 4; }
  if(!readfile(xpath, X.data(), X.size() * 4)){ printf("READFAIL x\n"); return 4; }
  if(!readfile(wfpath, Wf16.data(), Wf16.size() * 2)){ printf("READFAIL wf16\n"); return 4; }
  uint8_t* dWp; float *dX, *dY; __half *dWf, *dWdeq;
  CK(hipMalloc(&dWp, Wp.size())); CK(hipMalloc(&dX, X.size() * 4)); CK(hipMalloc(&dY, Y.size() * 4));
  CK(hipMalloc(&dWf, Wf16.size() * 2)); CK(hipMalloc(&dWdeq, Wf16.size() * 2));
  CK(hipMemcpy(dWp, Wp.data(), Wp.size(), hipMemcpyHostToDevice));
  CK(hipMemcpy(dX, X.data(), X.size() * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dWf, Wf16.data(), Wf16.size() * 2, hipMemcpyHostToDevice));
  int rc = b8x2_linear(dX, dWp, dY, N, K, M);
  CK(hipDeviceSynchronize());
  printf("RSLT api b8x2_linear rc=%d M=%d K=%d N=%d\n", rc, M, K, N);
  if(rc == 0){ CK(hipMemcpy(Y.data(), dY, Y.size() * 4, hipMemcpyDeviceToHost));
    char buf[512]; snprintf(buf, sizeof buf, "%s_ours.bin", ypre); writefile(buf, Y.data(), Y.size() * 4); }
  rc = b8x2_dequantize(dWp, dWdeq, M, K); CK(hipDeviceSynchronize());
  printf("RSLT api b8x2_dequantize rc=%d\n", rc);
  void* hh = carrier_create();
  if(!hh){ printf("RSLT carrier NOT_RUN (hipblasCreate failed)\n"); printf("ALLDONE\n"); return 0; }
  rc = carrier_linear(hh, dWdeq, dX, dY, N, K, M); CK(hipDeviceSynchronize());
  printf("RSLT api carrier_deq rc=%d M=%d K=%d N=%d\n", rc, M, K, N);
  if(rc == 0){ CK(hipMemcpy(Y.data(), dY, Y.size() * 4, hipMemcpyDeviceToHost));
    char buf[512]; snprintf(buf, sizeof buf, "%s_cdeq.bin", ypre); writefile(buf, Y.data(), Y.size() * 4); }
  rc = carrier_linear(hh, dWf, dX, dY, N, K, M); CK(hipDeviceSynchronize());
  printf("RSLT api carrier_orig rc=%d M=%d K=%d N=%d\n", rc, M, K, N);
  if(rc == 0){ CK(hipMemcpy(Y.data(), dY, Y.size() * 4, hipMemcpyDeviceToHost));
    char buf[512]; snprintf(buf, sizeof buf, "%s_corig.bin", ypre); writefile(buf, Y.data(), Y.size() * 4); }
  carrier_destroy(hh);
  printf("ALLDONE\n");
  return 0;
}
#endif
