
#include <hip/hip_runtime.h>
__device__ int dot4_dev(int a, int b, int c){ return __builtin_amdgcn_sdot4(a, b, c, false); }
__global__ void t3(int* out){
  int a = (4<<24)|(3<<16)|(2<<8)|1;
  int b = (8<<24)|(7<<16)|(6<<8)|5;
  out[0] = dot4_dev(a, b, 100);
}
