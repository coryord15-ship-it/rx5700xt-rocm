#include <hip/hip_runtime.h>
__global__ void k(const int* a, const int* b, const int* c, int* o){ int i=threadIdx.x; o[i]=__builtin_amdgcn_sdot4(a[i],b[i],c[i],false); }
