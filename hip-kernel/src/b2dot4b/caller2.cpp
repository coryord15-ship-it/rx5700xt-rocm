
#include <hip/hip_runtime.h>
extern "C" __device__ int dot2_leaf(int a, int b, int c);
__global__ void k_dot2(const int* A, const int* B, const int* C, int* O, int n){
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if(i < n) O[i] = dot2_leaf(A[i], B[i], C[i]);
}
