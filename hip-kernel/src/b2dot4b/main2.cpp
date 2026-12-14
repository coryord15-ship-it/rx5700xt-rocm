
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
#define CK(x) do{ auto _e=(x); if(_e!=hipSuccess){ printf("HIP ERR %s @%d\n", hipGetErrorString(_e), __LINE__); exit(2);} }while(0)
extern "C" __device__ int dot2_leaf(int a, int b, int c);
__global__ void k_dot2(const int* A, const int* B, const int* C, int* O, int n){
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if(i < n) O[i] = dot2_leaf(A[i], B[i], C[i]);
}
static int32_t anchor2(int32_t a, int32_t b, int32_t c){
  int64_t s = c;
  int32_t ax = (int16_t)(a & 0xffff), ay = (int16_t)((a >> 16) & 0xffff);
  int32_t bx = (int16_t)(b & 0xffff), by = (int16_t)((b >> 16) & 0xffff);
  s += (int64_t)ax * bx + (int64_t)ay * by;
  return (int32_t)(uint32_t)(s & 0xffffffffLL);
}
int main(){
  int dev = -1; CK(hipGetDevice(&dev));
  hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, dev));
  printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
  if(std::string(p.name).find("5700") == std::string::npos){ printf("ABORT: not the 5700\n"); return 3; }
  const int N = 1 << 20;
  std::vector<int32_t> A(N), B(N), C(N), O(N);
  std::mt19937 rng(4242);
  for(int i = 0; i < N; i++){ A[i] = (int32_t)rng(); B[i] = (int32_t)rng(); C[i] = (int32_t)rng(); }
  A[0]=0x7fff8000; B[0]=0x7fff8000; C[0]=INT32_MAX;
  A[1]=0x80008000; B[1]=0x80008000; C[1]=INT32_MIN;
  A[2]=0x00010001; B[2]=0x00010001; C[2]=0;
  int32_t *dA,*dB,*dC,*dO;
  CK(hipMalloc(&dA, N*4)); CK(hipMalloc(&dB, N*4)); CK(hipMalloc(&dC, N*4)); CK(hipMalloc(&dO, N*4));
  CK(hipMemcpy(dA, A.data(), N*4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dB, B.data(), N*4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dC, C.data(), N*4, hipMemcpyHostToDevice));
  k_dot2<<<(N+255)/256, 256>>>(dA, dB, dC, dO, N);
  CK(hipDeviceSynchronize());
  CK(hipMemcpy(O.data(), dO, N*4, hipMemcpyDeviceToHost));
  long bad = 0; int fb = -1;
  for(int i = 0; i < N; i++){ if(O[i] != anchor2(A[i], B[i], C[i])){ bad++; if(fb < 0) fb = i; } }
  printf("RSLT dot2_verify N=%d bad=%ld %s\n", N, bad, bad == 0 ? "PASS" : "FAIL");
  if(fb >= 0) printf("RSLT firstbad i=%d got=%d want=%d\n", fb, O[fb], anchor2(A[fb], B[fb], C[fb]));
  printf("ALLDONE\n");
  return bad == 0 ? 0 : 1;
}
