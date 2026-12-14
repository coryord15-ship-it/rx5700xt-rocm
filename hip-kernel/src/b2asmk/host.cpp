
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
