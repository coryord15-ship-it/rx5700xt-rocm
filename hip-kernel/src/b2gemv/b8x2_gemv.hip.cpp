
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

// ---------- main ----------
#include <hipblas/hipblas.h>
static double median(std::vector<double> v){ std::sort(v.begin(), v.end()); return v[v.size()/2]; }


// ---------- B2 GEMV variants ----------
// V2: LDS-staged stream. Warp per row; row bytes loaded as uint4 (coalesced),
// compute from LDS. Template: warps per block.
template<int WPB>
__global__ void gemv_v2_lds(const Block* __restrict__ W, const BlockA* __restrict__ X,
                            float* __restrict__ Y, int K){
  extern __shared__ uint4 s_stream[];  // WPB * (nb*34/16) uint4
  int warp = threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  int row = blockIdx.x * WPB + warp;
  int nb = K / 32;
  int n4 = nb * 34 / 16;  // 272 for K=4096
  const uint4* src = (const uint4*)(W + (size_t)row * nb);
  uint4* dst = s_stream + warp * n4;
  for(int i = lane; i < n4; i += 32) dst[i] = src[i];
  __syncwarp();
  const Block* wrow = (const Block*)dst;
  float acc = 0.f;
  for(int b = lane; b < nb; b += 32){
    const Block& wb = wrow[b];
    const BlockA& xb = X[b];
    int sumi = 0;
    #pragma unroll
    for(int j = 0; j < 8; j++){
      int wv, xv;
      memcpy(&wv, wb.qs + 4*j, 4);
      memcpy(&xv, xb.qs + 4*j, 4);
      sumi = dp4a_(wv, xv, sumi);
    }
    acc += h2f(wb.d) * h2f(xb.d) * (float)sumi;
  }
  #pragma unroll
  for(int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
  if(lane == 0) Y[row] = acc;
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
// V3: register window. Lane owns 4 contiguous blocks (nb=128); loads its
// 144B window (9x uint4) at 16B alignment, extracts packs in-register.
__device__ __forceinline__ int win_rd32(const uint* wv, int o){
  int w = o >> 2, s = 8 * (o & 3);
  return s == 0 ? (int)wv[w] : (int)((wv[w] >> s) | (wv[w+1] << (32 - s)));
}
__device__ __forceinline__ float win_scale(const uint* wv, int o){
  int w = o >> 2, s = 8 * (o & 3);
  uint bits = (s == 0) ? (wv[w] & 0xffffu) : ((wv[w] >> s) | (wv[w+1] << (32 - s))) & 0xffffu;
  __half h = *(__half*)&bits;
  return __half2float(h);
}
template<int OFF>
__device__ __forceinline__ float v3_lane_compute(const uint* wv, const BlockA* X){
  float acc = 0.f;
  #pragma unroll
  for(int j = 0; j < 4; j++){
    int boff = OFF + 34*j;
    float wd = win_scale(wv, boff);
    const BlockA& xb = X[j];  // caller offsets X by lane*4
    int sumi = 0;
    #pragma unroll
    for(int w = 0; w < 8; w++){
      int wv32 = win_rd32(wv, boff + 2 + 4*w);
      int xv;
      memcpy(&xv, xb.qs + 4*w, 4);
      sumi = dp4a_(wv32, xv, sumi);
    }
    acc += wd * h2f(xb.d) * (float)sumi;
  }
  return acc;
}
__global__ void gemv_v3_win(const Block* __restrict__ W, const BlockA* __restrict__ X,
                            float* __restrict__ Y, int K){
  int row = blockIdx.x * (blockDim.x/32) + (threadIdx.x/32);
  int lane = threadIdx.x % 32;
  int nb = K/32;  // 128
  const uint4* stream = (const uint4*)(W + (size_t)row * nb);
  int base4 = (17*lane - (lane & 1)) / 2;  // uint4 index of window base in row
  uint4 win[9];
  #pragma unroll
  for(int i = 0; i < 9; i++) win[i] = stream[base4 + i];
  uint wv[36];
  memcpy(wv, win, sizeof(wv));
  float acc;
  if(lane & 1) acc = v3_lane_compute<8>(wv, X + lane*4);
  else         acc = v3_lane_compute<0>(wv, X + lane*4);
  #pragma unroll
  for(int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
  if(lane == 0) Y[row] = acc;
}

// median() comes from the B1 pre-main source
template<typename F>
static double timeit_f(F&& f, int reps){
  std::vector<double> ts;
  for(int i = 0; i < reps; i++){
    hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    CK(hipEventRecord(a)); f(); CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
    float ms; CK(hipEventElapsedTime(&ms, a, b)); ts.push_back(ms);
    hipEventDestroy(a); hipEventDestroy(b);
  }
  return median(ts);
}
int main(){
  setbuf(stdout, NULL);
  printf("MARK start\n");
  CK(hipSetDevice(1));
  hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, 1));
  printf("DEVICE %s arch=%s\n", prop.name, prop.gcnArchName);
  if(std::string(prop.name).find("5700") == std::string::npos){ printf("ABORT not the 5700\n"); return 3; }
  const int M = 4096, K = 4096;
  const int nb = K / 32;
  std::mt19937 rng(4242);
  std::uniform_real_distribution<float> uf(-2.f, 2.f);
  std::vector<float> Wf((size_t)M * K), xf(K);
  for(auto& v : Wf) v = uf(rng);
  for(auto& v : xf) v = uf(rng);
  std::vector<Block> Wh((size_t)M * nb);
  std::vector<BlockA> Xh(nb);
  quantize_b8x2(Wf.data(), Wh.data(), (size_t)M * nb);
  quantize_q81(xf.data(), Xh.data(), nb);
  // FP64 anchor
  std::vector<double> ref(M, 0.0);
  for(int m = 0; m < M; m++){
    double s = 0.0;
    for(int b = 0; b < nb; b++){
      const Block& wb = Wh[(size_t)m * nb + b];
      const BlockA& xb = Xh[b];
      for(int j = 0; j < 32; j++) s += (double)deq_w(wb, j) * (double)deq_a(xb, j);
    }
    ref[m] = s;
  }
  double cmax = 0.0; for(double v : ref) cmax = fmax(cmax, fabs(v));
  Block *dW; BlockA *dX; float *dY;
  CK(hipMalloc(&dW, Wh.size() * sizeof(Block)));
  CK(hipMalloc(&dX, Xh.size() * sizeof(BlockA)));
  CK(hipMalloc(&dY, M * sizeof(float)));
  CK(hipMemcpy(dW, Wh.data(), Wh.size() * sizeof(Block), hipMemcpyHostToDevice));
  CK(hipMemcpy(dX, Xh.data(), Xh.size() * sizeof(BlockA), hipMemcpyHostToDevice));
  printf("MARK data ready\n");
  auto grade = [&](const char* tag, auto&& launch){
    printf("MARK grade %s\n", tag);
    CK(hipMemset(dY, 0, M * sizeof(float)));
    launch(); CK(hipDeviceSynchronize());
    std::vector<float> Y(M);
    CK(hipMemcpy(Y.data(), dY, M * sizeof(float), hipMemcpyDeviceToHost));
    double mx = 0.0;
    for(int m = 0; m < M; m++) mx = fmax(mx, fabs((double)Y[m] - ref[m]));
    printf("RSLT grade %s M=%d K=%d maxabs=%.3e rel=%.3e %s\n", tag, M, K, mx, mx/cmax, (mx/cmax < 1e-3 ? "PASS" : "FAIL"));
    fflush(stdout);
  };
  const double bytes = (double)M * nb * sizeof(Block) + (double)nb * sizeof(BlockA);
  auto bench = [&](const char* tag, auto&& launch){
    std::vector<double> ts;
    for(int r = 0; r < 5; r++) ts.push_back(timeit_f(launch, 5));
    double med = median(ts);
    printf("RSLT time %s M=%d K=%d med_ms=%.4f GBs=%.1f\n", tag, M, K, med, bytes / med / 1e6);
    fflush(stdout);
  };
  auto L_b1   = [&]{ gemv_b8x2<<<M/8, 256>>>(dW, dX, dY, K); };
  auto L_b1c2 = [&]{ gemv_b8x2<<<M/2, 64>>>(dW, dX, dY, K); };
  auto L_v2   = [&]{ gemv_v2_lds<4><<<M/4, 128, 4 * (nb * 34 / 16) * sizeof(uint4)>>>(dW, dX, dY, K); };
  auto L_v3   = [&]{ gemv_v3_win<<<M/8, 256>>>(dW, dX, dY, K); };
  auto L_v4   = [&]{ gemv_v4_ldg<<<M/8, 256>>>(dW, dX, dY, K); };
  grade("b1", L_b1);
  grade("b1_cfg2", L_b1c2);
  grade("v2_lds", L_v2);
  grade("v3_win", L_v3);
  grade("v4_ldg", L_v4);
  // interleaved bench rounds
  for(int round = 0; round < 3; round++){
    bench("b1", L_b1);
    bench("v2_lds", L_v2);
    bench("v3_win", L_v3);
    bench("v4_ldg", L_v4);
    bench("b1_cfg2", L_b1c2);
  }
  printf("ALLDONE\n");
  return 0;
}
