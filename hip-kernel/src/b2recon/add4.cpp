
#include <hip/hip_runtime.h>
extern "C" __global__ void __launch_bounds__(256) add4(const int* __restrict__ a, const int* __restrict__ b, const int* __restrict__ c, int* __restrict__ o){
  int i = (int)threadIdx.x;
  o[i] = a[i] + b[i] + c[i];
}
