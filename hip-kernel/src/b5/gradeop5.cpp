
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
extern "C" int b8x2_linear(const float*, const void*, float*, int, int, int);
extern "C" int b8x2_sdwa_hits() __attribute__((weak));
extern "C" int b8x2_b1_hits() __attribute__((weak));
#define CK(x) do{ auto _e=(x); if(_e!=hipSuccess){ printf("HIP ERR %s @%d\n", hipGetErrorString(_e), __LINE__); exit(2);} }while(0)
static bool readfile(const char* path, void* dst, size_t bytes){
  std::ifstream f(path, std::ios::binary); if(!f) return false;
  f.read((char*)dst, bytes); return (size_t)f.gcount() == bytes;
}
static bool writefile(const char* path, const void* src, size_t bytes){
  std::ofstream f(path, std::ios::binary); if(!f) return false;
  f.write((const char*)src, bytes); return (bool)f;
}
int main(int argc, char** argv){
  // args: b3dir outdir suffix ; loops the 4 tensors x N in {1,64,256}
  const char* B = argv[1]; const char* O = argv[2]; const char* SFX = argv[3];
  int dev = -1; CK(hipGetDevice(&dev));
  hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, dev));
  printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
  if(std::string(p.name).find("5700") == std::string::npos){ printf("ABORT: not the 5700\n"); return 3; }
  struct T{const char* tag; int M, K;};
  std::vector<T> ts = {{"q17", 2048, 2048}, {"k17", 256, 2048}, {"gate17", 11008, 2048}, {"down17", 2048, 11008}};
  for(auto t : ts){
    int nb = t.K / 32;
    size_t truebytes = (size_t)t.M * nb * 34;
    std::vector<uint8_t> Wp(truebytes + 64, 0);
    char path[512];
    snprintf(path, sizeof path, "%s/%s.b8x2.bin", B, t.tag);
    if(!readfile(path, Wp.data(), truebytes)){ printf("READFAIL %s\n", path); return 4; }
    uint8_t* dWp; CK(hipMalloc(&dWp, truebytes + 64));
    CK(hipMemcpy(dWp, Wp.data(), truebytes, hipMemcpyHostToDevice));
    for(int N : {1, 64, 256}){
      std::vector<float> X((size_t)N * t.K), Y((size_t)N * t.M);
      snprintf(path, sizeof path, "%s/%s_x%d.bin", B, t.tag, N);
      if(!readfile(path, X.data(), X.size() * 4)){ printf("READFAIL %s\n", path); return 4; }
      float *dX, *dY;
      CK(hipMalloc(&dX, X.size() * 4)); CK(hipMalloc(&dY, Y.size() * 4));
      CK(hipMemcpy(dX, X.data(), X.size() * 4, hipMemcpyHostToDevice));
      int rc2 = b8x2_linear(dX, dWp, dY, N, t.K, t.M);
      CK(hipDeviceSynchronize());
      CK(hipMemcpy(Y.data(), dY, Y.size() * 4, hipMemcpyDeviceToHost));
      snprintf(path, sizeof path, "%s/%s_y%d_%s.bin", O, t.tag, N, SFX);
      writefile(path, Y.data(), Y.size() * 4);
      printf("GRADEOUT %s N=%d rc=%d hits=%d b1hits=%d\n", t.tag, N, rc2, b8x2_sdwa_hits ? b8x2_sdwa_hits() : -1, b8x2_b1_hits ? b8x2_b1_hits() : -1);
      fflush(stdout);
      CK(hipFree(dX)); CK(hipFree(dY));
    }
    CK(hipFree(dWp));
  }
  printf("ALLDONE\n");
  return 0;
}
