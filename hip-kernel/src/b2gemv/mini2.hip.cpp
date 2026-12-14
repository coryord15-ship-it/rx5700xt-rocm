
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


int main(int argc, char** argv){
  setbuf(stdout, NULL);
  int mode = atoi(argv[1]);
  CK(hipSetDevice(1));
  hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, 1));
  printf("DEVICE %s mode=%d\n", prop.name, mode);
  const int M = 4096, K = 4096, nb = K/32;
  std::vector<Block> Wh((size_t)M * nb);
  std::vector<BlockA> Xh(nb);
  std::mt19937 rng(4242);
  std::uniform_real_distribution<float> uf(-2.f, 2.f);
  std::vector<float> Wf((size_t)M * K), xf(K);
  for(auto& v : Wf) v = uf(rng);
  for(auto& v : xf) v = uf(rng);
  quantize_b8x2(Wf.data(), Wh.data(), (size_t)M * nb);
  quantize_q81(xf.data(), Xh.data(), nb);
  Block *dW; BlockA *dX; float *dY;
  CK(hipMalloc(&dW, Wh.size() * sizeof(Block)));
  CK(hipMalloc(&dX, Xh.size() * sizeof(BlockA)));
  CK(hipMalloc(&dY, (size_t)M * M * sizeof(float)));
  CK(hipMemcpy(dW, Wh.data(), Wh.size() * sizeof(Block), hipMemcpyHostToDevice));
  CK(hipMemcpy(dX, Xh.data(), Xh.size() * sizeof(BlockA), hipMemcpyHostToDevice));
  if(mode == 0){
    printf("MARK launch gemm_q81 256x1024x256\n");
    gemm_b8x2_q81<<<dim3(256/16, 256/16), dim3(16,16)>>>(dW, dX, dY, 256, 1024, 256);
  } else if(mode == 1){
    printf("MARK launch gemv 256x1024\n");
    gemv_b8x2<<<256/8, 256>>>(dW, dX, dY, 1024);
  } else {
    printf("MARK launch gemv 4096x4096\n");
    gemv_b8x2<<<M/8, 256>>>(dW, dX, dY, K);
  }
  hipError_t le = hipGetLastError();
  printf("MARK launch returned err=%s\n", hipGetErrorString(le));
  CK(hipDeviceSynchronize());
  printf("RSLT mini2 mode=%d OK\n", mode);
  return 0;
}
