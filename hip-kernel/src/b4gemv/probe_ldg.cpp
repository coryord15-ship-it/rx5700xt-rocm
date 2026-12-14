
#include <hip/hip_runtime.h>
#include <cstdio>
__global__ void k(const uint4* __restrict__ s, uint4* __restrict__ o){ o[threadIdx.x] = __ldg(&s[threadIdx.x]); }
int main(){ printf("PROBEOK\n"); return 0; }
