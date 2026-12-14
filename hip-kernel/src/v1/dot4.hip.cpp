
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#ifdef TRY_BUILTIN_ATTR
__device__ int dot4(int a, int b, int c){
  return __builtin_amdgcn_sdot4(a, b, c, false);
}
#endif
#ifdef TRY_ASM
__device__ __forceinline__ int dot4(int a, int b, int c){
  int r;
  asm("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
  return r;
}
#endif
__global__ void t(int* out){
  // a bytes (1,2,3,4), b bytes (5,6,7,8) little-endian packed -> 1*5+2*6+3*7+4*8 = 70
  int a = (4<<24)|(3<<16)|(2<<8)|1;
  int b = (8<<24)|(7<<16)|(6<<8)|5;
  out[0] = dot4(a, b, 100); // expect 170
}
int main(){
  int dev=-1; hipGetDevice(&dev); hipDeviceProp_t p; hipGetDeviceProperties(&p, dev);
  printf("DEV %s\n", p.name);
  int* d; if(hipMalloc(&d, 4)!=hipSuccess){ printf("MALLOC FAIL\n"); return 1; }
  t<<<1,1>>>(d);
  auto e = hipDeviceSynchronize();
  if(e!=hipSuccess){ printf("SYNC FAIL %s\n", hipGetErrorString(e)); return 1; }
  int h=-1; hipMemcpy(&h, d, 4, hipMemcpyDeviceToHost);
  printf("DOT4 RESULT %d (expect 170) %s\n", h, h==170?"PASS":"FAIL");
  return 0;
}
