
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
static void chk(hipError_t e, const char* what){
  if(e != hipSuccess){ printf("HIPFAIL %s: %s\n", what, hipGetErrorString(e)); exit(2); }
}
int main(int argc, char** argv){
  chk(hipInit(0), "init");
  chk(hipSetDevice(1), "setDevice(1)");
  hipDeviceProp_t p; chk(hipGetDeviceProperties(&p, 1), "props");
  printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
  if(std::string(p.name).find("5700") == std::string::npos){ printf("ABORT not the 5700\n"); return 3; }
  const int N = 256;
  std::string dir = argv[1];
  auto test = [&](const char* name, int32_t expect, int32_t ctrl){
    int32_t *din, *dout;
    chk(hipMalloc(&din, N * 4), "malloc"); chk(hipMalloc(&dout, N * 4), "malloc");
    chk(hipMemset(din, 0, N * 4), "memset"); chk(hipMemset(dout, 0, N * 4), "memset");
    hipModule_t mod;
    hipError_t e = hipModuleLoad(&mod, (dir + "/" + name + ".hsaco").c_str());
    if(e != hipSuccess){ printf("RSLT %s load FAIL %s\n", name, hipGetErrorString(e)); return; }
    hipFunction_t fn;
    e = hipModuleGetFunction(&fn, mod, name);
    if(e != hipSuccess){ printf("RSLT %s getfn FAIL %s\n", name, hipGetErrorString(e)); return; }
    void* args[] = { &din, &dout };
    e = hipModuleLaunchKernel(fn, 1, 1, 1, 256, 1, 1, 0, 0, args, nullptr);
    if(e != hipSuccess){ printf("RSLT %s launch FAIL %s\n", name, hipGetErrorString(e)); return; }
    e = hipDeviceSynchronize();
    if(e != hipSuccess){ printf("RSLT %s sync FAIL %s\n", name, hipGetErrorString(e)); return; }
    std::vector<int32_t> hin(N), hout(N);
    chk(hipMemcpy(hin.data(), din, N * 4, hipMemcpyDeviceToHost), "memcpy");
    chk(hipMemcpy(hout.data(), dout, N * 4, hipMemcpyDeviceToHost), "memcpy");
    long bad = 0, cbad = 0;
    for(int i = 0; i < N; i++){ if(hout[i] != expect) bad++; if(hin[i] != ctrl) cbad++; }
    printf("RSLT %s expect=%d got0=%d bad=%ld ctrl_expect=%d ctrl_bad=%ld %s\n",
           name, expect, hout[0], bad, ctrl, cbad, (bad == 0 && cbad == 0) ? "PASS" : "FAIL");
    hipFree(din); hipFree(dout);
  };
  test("k_dotc", 15, 0x02020202);
  test("k_dotu", 112, 0x03030303);
  test("k_dotp", 12345, 0x05060708);
  printf("ALLDONE\n");
  return 0;
}
