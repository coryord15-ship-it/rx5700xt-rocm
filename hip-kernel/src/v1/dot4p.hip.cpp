
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#pragma clang attribute push (__attribute__((target("dot1-insts"))), apply_to=function)
__device__ int dot4b(int a, int b, int c){ return __builtin_amdgcn_sdot4(a, b, c, false); }
#pragma clang attribute pop
__global__ void t2(int* out){
  int a = (4<<24)|(3<<16)|(2<<8)|1;
  int b = (8<<24)|(7<<16)|(6<<8)|5;
  out[0] = dot4b(a, b, 100);
}
int main(){
  hipDeviceProp_t p; hipGetDeviceProperties(&p, 0);
  printf("DEV %s\n", p.name);
  int* d; if(hipMalloc(&d, 4)!=hipSuccess){ printf("MALLOC FAIL\n"); return 1; }
  t2<<<1,1>>>(d);
  auto e = hipDeviceSynchronize();
  if(e!=hipSuccess){ printf("SYNC FAIL %s\n", hipGetErrorString(e)); return 1; }
  int h=-1; hipMemcpy(&h, d, 4, hipMemcpyDeviceToHost);
  printf("PRAGMA-DOT4 %d (expect 170) %s\n", h, h==170?"PASS":"FAIL");
  return 0;
}
