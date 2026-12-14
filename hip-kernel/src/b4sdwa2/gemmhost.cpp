
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <random>
#include <string>
#include <vector>
#include <algorithm>
static void chk(hipError_t e, const char* what){
  if(e != hipSuccess){ printf("HIPFAIL %s: %s\n", what, hipGetErrorString(e)); exit(2); }
}
#define CK(x) do{ auto _e=(x); if(_e!=hipSuccess){ printf("HIP ERR %s @%d\n", hipGetErrorString(_e), __LINE__); exit(2);} }while(0)
struct __attribute__((packed)) Block { __half d; int8_t qs[32]; };
struct __attribute__((packed)) BlockA { __half d; __half s; int8_t qs[32]; };
static float h2f(__half h){ return __half2float(h); }
static __half f2h(float f){ return __float2half(f); }
static void quantize_b8x2(const float* w, Block* out, size_t nblocks){
  for(size_t b = 0; b < nblocks; b++){
    const float* s = w + b*32;
    float mx = 0.f; for(int i = 0; i < 32; i++) mx = fmaxf(mx, fabsf(s[i]));
    float d = mx/127.f; out[b].d = f2h(d);
    float dd = h2f(out[b].d);
    for(int i = 0; i < 32; i++){
      int q = (dd > 0) ? (int)lrintf(s[i]/dd) : 0;
      q = q > 127 ? 127 : (q < -127 ? -127 : q);
      out[b].qs[i] = (int8_t)q;
    }
  }
}
static void quantize_q81(const float* x, BlockA* out, size_t nblocks){
  for(size_t b = 0; b < nblocks; b++){
    const float* s = x + b*32;
    float mx = 0.f, sum = 0.f; for(int i = 0; i < 32; i++){ mx = fmaxf(mx, fabsf(s[i])); sum += s[i]; }
    float d = mx/127.f; out[b].d = f2h(d); out[b].s = f2h(sum);
    float dd = h2f(out[b].d);
    for(int i = 0; i < 32; i++){
      int q = (dd > 0) ? (int)lrintf(s[i]/dd) : 0;
      q = q > 127 ? 127 : (q < -127 ? -127 : q);
      out[b].qs[i] = (int8_t)q;
    }
  }
}
static double median(std::vector<double> v){ std::sort(v.begin(), v.end()); return v[v.size()/2]; }
int main(int argc, char** argv){
  chk(hipInit(0), "init");
  chk(hipSetDevice(1), "setDevice(1)");
  hipDeviceProp_t p; chk(hipGetDeviceProperties(&p, 1), "props");
  printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
  if(std::string(p.name).find("5700") == std::string::npos){ printf("ABORT not the 5700\n"); return 3; }
  hipModule_t mod;
  hipError_t e = hipModuleLoad(&mod, argv[1]);
  if(e != hipSuccess){ printf("RSLT gemmmod load FAIL %s\n", hipGetErrorString(e)); return 2; }
  hipFunction_t fn;
  e = hipModuleGetFunction(&fn, mod, "k_sdwagemm");
  if(e != hipSuccess){ printf("RSLT gemmmod getfn FAIL %s\n", hipGetErrorString(e)); return 2; }
  hipblasHandle_t hb2; hipblasCreate(&hb2);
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
    std::vector<int32_t> Wsum((size_t)M * nb), Xsum((size_t)nb * N);
    for(size_t i = 0; i < (size_t)M * nb; i++){ int s2 = 0; for(int j = 0; j < 32; j++) s2 += Wq[i].qs[j]; Wsum[i] = s2; }
    for(size_t i = 0; i < (size_t)nb * N; i++){ int s2 = 0; for(int j = 0; j < 32; j++) s2 += Xq[i].qs[j]; Xsum[i] = s2; }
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
    void *dW, *dX, *dC; int32_t *dWs, *dXs;
    CK(hipMalloc(&dW, Wq.size() * sizeof(Block) + 64));  // tail pad: asm window load overreads <=3B past final block (unused bytes)
    CK(hipMalloc(&dX, Xq.size() * sizeof(BlockA) + 64));  // tail pad, same reason
    CK(hipMalloc(&dWs, Wsum.size() * 4));
    CK(hipMalloc(&dXs, Xsum.size() * 4));
    CK(hipMalloc(&dC, (size_t)M * N * sizeof(float)));
    CK(hipMemcpy(dW, Wq.data(), Wq.size() * sizeof(Block), hipMemcpyHostToDevice));
    CK(hipMemcpy(dX, Xq.data(), Xq.size() * sizeof(BlockA), hipMemcpyHostToDevice));
    CK(hipMemcpy(dWs, Wsum.data(), Wsum.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dXs, Xsum.data(), Xsum.size() * 4, hipMemcpyHostToDevice));
    int iM = M, iK = K, iN = N, inb = nb;
    void* args[] = { &dW, &dX, &dWs, &dXs, &dC, &iM, &iK, &iN, &inb };
    auto launch_asm = [&](){
      return hipModuleLaunchKernel(fn, N / 16, M / 16, 1, 16, 16, 1, 0, 0, args, nullptr);
    };
    e = launch_asm();
    if(e != hipSuccess){ printf("RSLT sdwagemm M=%d K=%d N=%d launch FAIL %s\n", M, K, N, hipGetErrorString(e)); }
    else {
      CK(hipDeviceSynchronize());
      std::vector<float> C((size_t)M * N);
      CK(hipMemcpy(C.data(), dC, (size_t)M * N * sizeof(float), hipMemcpyDeviceToHost));
      double mx = 0; size_t fbi = 0;
      for(size_t i = 0; i < (size_t)M * N; i++){ double d2 = fabs((double)C[i] - Cq[i]); if(d2 > mx){ mx = d2; fbi = i; } }
      double rel = mx / (cmax > 0 ? cmax : 1);
      printf("RSLT grade tiled_sdwa_asm M=%d K=%d N=%d maxabs=%.3e rel=%.3e %s\n", M, K, N, mx, rel, (rel < 1e-3 ? "PASS" : "FAIL"));
      if(rel >= 1e-3) printf("RSLT sdwa_firstbad m=%zu n=%zu got=%.6f want=%.6f\n", fbi / N, fbi % N, C[fbi], Cq[fbi]);
      fflush(stdout);
      bool gate = rel < 1e-5;
      if(S.speed && gate){
        // carrier on host-dequantized fp16 weights
        std::vector<__half> Wf(wnum), Xh(xnum);
        for(int m = 0; m < M; m++) for(int b = 0; b < nb; b++){
          const Block& wb = Wq[(size_t)m * nb + b];
          for(int j = 0; j < 32; j++) Wf[(size_t)m * K + b * 32 + j] = f2h(h2f(wb.d) * (float)wb.qs[j]);
        }
        for(size_t i = 0; i < xnum; i++) Xh[i] = f2h(X[i]);
        __half *dWf, *dXh;
        CK(hipMalloc(&dWf, wnum * sizeof(__half)));
        CK(hipMalloc(&dXh, xnum * sizeof(__half)));
        CK(hipMemcpy(dWf, Wf.data(), wnum * sizeof(__half), hipMemcpyHostToDevice));
        CK(hipMemcpy(dXh, Xh.data(), xnum * sizeof(__half), hipMemcpyHostToDevice));
        float alpha = 1.f, beta = 0.f;
        auto carrier = [&](){
          hipblasGemmEx(hb2, HIPBLAS_OP_N, HIPBLAS_OP_N, N, M, K, &alpha,
                        dXh, HIP_R_16F, N, dWf, HIP_R_16F, K, &beta,
                        (float*)dC, HIP_R_32F, N, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
        };
        carrier(); CK(hipDeviceSynchronize());
        hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
        auto timeit = [&](auto&& fn2, int reps){
          std::vector<double> ts;
          for(int r = 0; r < reps; r++){
            CK(hipEventRecord(e0)); fn2(); CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
            float ms; CK(hipEventElapsedTime(&ms, e0, e1)); ts.push_back(ms);
          }
          return median(ts);
        };
        std::vector<double> t_car, t_asm;
        for(int r = 0; r < 5; r++){
          t_car.push_back(timeit([&]{ carrier(); }, 3));
          t_asm.push_back(timeit([&]{ launch_asm(); }, 3));
        }
        double gf = 2.0 * M * N * K / 1e9;
        printf("RSLT time carrier M=%d K=%d N=%d med_ms=%.3f GFLOPS=%.1f\n", M, K, N, median(t_car), gf / median(t_car) * 1000.0);
        printf("RSLT time tiled_sdwa_asm M=%d K=%d N=%d med_ms=%.3f GFLOPS=%.1f\n", M, K, N, median(t_asm), gf / median(t_asm) * 1000.0);
        fflush(stdout);
        CK(hipFree(dWf)); CK(hipFree(dXh));
      } else if(S.speed){
        printf("RSLT time tiled_sdwa_asm M=%d K=%d N=%d NOT_RUN (grade gate rel=%.3e)\n", M, K, N, rel);
      }
    }
    CK(hipFree(dW)); CK(hipFree(dX)); CK(hipFree(dWs)); CK(hipFree(dXs)); CK(hipFree(dC));
  }
  printf("ALLDONE\n");
  return 0;
}
