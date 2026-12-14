
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CK(x) do{ auto _e=(x); if(_e!=hipSuccess){ printf("HIP ERR %s @%d\n", hipGetErrorString(_e), __LINE__); exit(2);} }while(0)
extern "C" __device__ __attribute__((visibility("default"))) int dot4_leaf(int a, int b, int c);
__global__ void k_dot4(const int* A, const int* B, const int* C, int* O, int n){
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if(i < n) O[i] = dot4_leaf(A[i], B[i], C[i]);
}
static inline int32_t sext8(uint32_t v, int sh){ return (int32_t)((v << (24 - sh)) ) >> 24; }
static int32_t anchor(int32_t a, int32_t b, int32_t c){
  int64_t s = c;
  uint32_t ua = (uint32_t)a, ub = (uint32_t)b;
  for(int j = 0; j < 4; j++){
    int32_t x = (int32_t)((ua << (24 - 8*j)) & 0xffffffffu) >> 24;
    int32_t y = (int32_t)((ub << (24 - 8*j)) & 0xffffffffu) >> 24;
    s += (int64_t)x * (int64_t)y;
  }
  return (int32_t)(uint32_t)(s & 0xffffffffLL);
}
int main(){
  int dev = -1; CK(hipGetDevice(&dev));
  hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, dev));
  printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
  if(std::string(p.name).find("5700") == std::string::npos){ printf("ABORT: not the 5700\n"); return 3; }
  const int N = 1 << 20;
  std::vector<int32_t> A(N), B(N), C(N), O(N);
  std::mt19937 rng(777);
  for(int i = 0; i < N; i++){ A[i] = (int32_t)rng(); B[i] = (int32_t)rng(); C[i] = (int32_t)rng(); }
  // fixed edge patterns in the first slots
  A[0]=0x7f7f7f7f; B[0]=(int32_t)0x80808080; C[0]=INT32_MAX;
  A[1]=(int32_t)0x80808080; B[1]=(int32_t)0x80808080; C[1]=INT32_MIN;
  A[2]=0x01010101; B[2]=0x01010101; C[2]=0;
  A[3]=0x00000000; B[3]=0x7fffffff; C[3]=-1;
  A[4]=0x01020304; B[4]=0x05060708; C[4]=1000000;
  int32_t *dA,*dB,*dC,*dO;
  CK(hipMalloc(&dA, N*4)); CK(hipMalloc(&dB, N*4)); CK(hipMalloc(&dC, N*4)); CK(hipMalloc(&dO, N*4));
  CK(hipMemcpy(dA, A.data(), N*4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dB, B.data(), N*4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dC, C.data(), N*4, hipMemcpyHostToDevice));
  k_dot4<<<(N+255)/256, 256>>>(dA, dB, dC, dO, N);
  CK(hipDeviceSynchronize());
  CK(hipMemcpy(O.data(), dO, N*4, hipMemcpyDeviceToHost));
  long bad = 0; int firstbad = -1;
  for(int i = 0; i < N; i++){ if(O[i] != anchor(A[i], B[i], C[i])){ bad++; if(firstbad < 0) firstbad = i; } }
  printf("RSLT dot4_verify N=%d bad=%ld %s\n", N, bad, bad == 0 ? "PASS" : "FAIL");
  if(firstbad >= 0) printf("RSLT firstbad i=%d got=%d want=%d a=%08x b=%08x c=%d\n", firstbad, O[firstbad], anchor(A[firstbad], B[firstbad], C[firstbad]), (uint32_t)A[firstbad], (uint32_t)B[firstbad], C[firstbad]);
  printf("ALLDONE\n");
  return bad == 0 ? 0 : 1;
}
