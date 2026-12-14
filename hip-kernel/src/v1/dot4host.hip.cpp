
#include <hip/hip_runtime.h>
#include <cstdio>
__global__ void t3(int* out);
int main(){
  hipDeviceProp_t p; hipGetDeviceProperties(&p, 0);
  printf("DEV %s\n", p.name);
  int* d; if(hipMalloc(&d, 4)!=hipSuccess){ printf("MALLOC FAIL\n"); return 1; }
  t3<<<1,1>>>(d);
  auto e = hipDeviceSynchronize();
  if(e!=hipSuccess){ printf("SYNC FAIL %s\n", hipGetErrorString(e)); return 1; }
  int h=-1; hipMemcpy(&h, d, 4, hipMemcpyDeviceToHost);
  printf("TU-DOT4 %d (expect 170) %s\n", h, h==170?"PASS":"FAIL");
  return 0;
}
