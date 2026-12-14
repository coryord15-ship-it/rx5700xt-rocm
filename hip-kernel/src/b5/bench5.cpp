
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <fstream>
extern "C" int b8x2_linear(const float*, const void*, float*, int, int, int);
extern "C" int b8x2_sdwa_hits() __attribute__((weak));
extern "C" int b8x2_b1_hits() __attribute__((weak));
extern "C" int b8x2_dequantize(const void*, __half*, int, int);
extern "C" int carrier_linear(void*, const __half*, const float*, float*, int, int, int);
extern "C" void* carrier_create();
extern "C" void carrier_destroy(void*);
#define CK(x) do{ auto _e=(x); if(_e!=hipSuccess){ printf("HIP ERR %s @%d\n", hipGetErrorString(_e), __LINE__); exit(2);} }while(0)
static bool readfile(const char* path, void* dst, size_t bytes){
  std::ifstream f(path, std::ios::binary); if(!f) return false;
  f.read((char*)dst, bytes); return (size_t)f.gcount() == bytes;
}
static double median(std::vector<double> v){ std::sort(v.begin(), v.end()); return v[v.size()/2]; }
int main(int argc, char** argv){
  // args: packed wf16 x M K N
  if(argc < 7){ printf("usage: bench packed wf16 x M K N\n"); return 2; }
  int M = atoi(argv[4]), K = atoi(argv[5]), N = atoi(argv[6]);
  int dev = -1; CK(hipGetDevice(&dev));
  hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, dev));
  printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
  if(std::string(p.name).find("5700") == std::string::npos){ printf("ABORT: not the 5700\n"); return 3; }
  int nb = K / 32;
  std::vector<uint8_t> Wp((size_t)M * nb * 34 + 64, 0);  // +64B tail pad for the asm window load
  std::vector<__half> Wf16((size_t)M * K);
  std::vector<float> X((size_t)N * K), Y((size_t)N * M);
  if(!readfile(argv[1], Wp.data(), (size_t)M * nb * 34)){ printf("READFAIL packed\n"); return 4; }
  if(!readfile(argv[2], Wf16.data(), Wf16.size() * 2)){ printf("READFAIL wf16\n"); return 4; }
  if(!readfile(argv[3], X.data(), X.size() * 4)){ printf("READFAIL x\n"); return 4; }
  uint8_t* dWp; float *dX, *dY; __half *dWf, *dWdeq;
  CK(hipMalloc(&dWp, Wp.size())); CK(hipMalloc(&dX, X.size() * 4)); CK(hipMalloc(&dY, Y.size() * 4));
  CK(hipMalloc(&dWf, Wf16.size() * 2)); CK(hipMalloc(&dWdeq, Wf16.size() * 2));
  CK(hipMemcpy(dWp, Wp.data(), Wp.size(), hipMemcpyHostToDevice));
  CK(hipMemcpy(dX, X.data(), X.size() * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dWf, Wf16.data(), Wf16.size() * 2, hipMemcpyHostToDevice));
  int rc = b8x2_dequantize(dWp, dWdeq, M, K); CK(hipDeviceSynchronize());
  if(rc){ printf("RSLT bench NOT_RUN dequantize rc=%d\n", rc); return 0; }
  void* hh = carrier_create();
  if(!hh){ printf("RSLT bench NOT_RUN carrier_create failed\n"); return 0; }
  auto f_ours  = [&]{ return b8x2_linear(dX, dWp, dY, N, K, M); };
  auto f_cdeq  = [&]{ return carrier_linear(hh, dWdeq, dX, dY, N, K, M); };
  auto f_corig = [&]{ return carrier_linear(hh, dWf, dX, dY, N, K, M); };
  if(f_ours() || f_cdeq() || f_corig()){ CK(hipDeviceSynchronize()); printf("RSLT bench NOT_RUN warmup rc nonzero\n"); return 0; }
  CK(hipDeviceSynchronize());
  hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
  auto timeit = [&](auto&& fn, int reps){
    std::vector<double> ts;
    for(int r = 0; r < reps; r++){
      CK(hipEventRecord(e0)); int rrc = fn(); CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
      if(rrc){ printf("RSLT bench CALLFAIL rc=%d\n", rrc); exit(5); }
      float ms; CK(hipEventElapsedTime(&ms, e0, e1)); ts.push_back(ms);
    }
    return median(ts);
  };
  std::vector<double> t_o, t_d, t_c;
  for(int r = 0; r < 5; r++){
    t_o.push_back(timeit(f_ours, 5));
    t_d.push_back(timeit(f_cdeq, 5));
    t_c.push_back(timeit(f_corig, 5));
  }
  double mo = median(t_o), md = median(t_d), mc = median(t_c);
  double gf = 2.0 * M * N * K / 1e9;
  double wbytes = (double)M * nb * 34;
  printf("BENCH M=%d K=%d N=%d ours_ms=%.4f carrier_deq_ms=%.4f carrier_orig_ms=%.4f GFLOPS_ours=%.1f GFLOPS_cdeq=%.1f ratio_vs_cdeq=%.3f ratio_vs_corig=%.3f GBs_ours=%.1f\n",
         M, K, N, mo, md, mc, gf / mo * 1000.0, gf / md * 1000.0, md / mo, mc / mo, wbytes / mo / 1e6);
  carrier_destroy(hh);
  printf("SDWAHITS %d\n", b8x2_sdwa_hits ? b8x2_sdwa_hits() : -1);
  printf("B1HITS %d\n", b8x2_b1_hits ? b8x2_b1_hits() : -1);
  printf("ALLDONE\n");
  return 0;
}
