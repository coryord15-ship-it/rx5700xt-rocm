
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
#define CK(x) do{ auto _e=(x); if(_e!=hipSuccess){ printf("HIP ERR %s @%d\n", hipGetErrorString(_e), __LINE__); exit(2);} }while(0)
__device__ __forceinline__ int dot4_sdwa(int a, int b, int c){
  int r = c;
  asm volatile("v_mad_i32_i24_sdwa %0, %1, %2, %0 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0" : "+v"(r) : "v"(a), "v"(b));
  asm volatile("v_mad_i32_i24_sdwa %0, %1, %2, %0 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1" : "+v"(r) : "v"(a), "v"(b));
  asm volatile("v_mad_i32_i24_sdwa %0, %1, %2, %0 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2" : "+v"(r) : "v"(a), "v"(b));
  asm volatile("v_mad_i32_i24_sdwa %0, %1, %2, %0 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3" : "+v"(r) : "v"(a), "v"(b));
  return r;
}
__global__ void k_sdwa(const int* A, const int* B, const int* C, int* O, int n){
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if(i < n) O[i] = dot4_sdwa(A[i], B[i], C[i]);
}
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
  std::mt19937 rng(31337);
  for(int i = 0; i < N; i++){ A[i] = (int32_t)rng(); B[i] = (int32_t)rng(); C[i] = (int32_t)rng(); }
  A[0]=0x7f7f7f7f; B[0]=(int32_t)0x80808080; C[0]=INT32_MAX;
  A[1]=(int32_t)0x80808080; B[1]=(int32_t)0x80808080; C[1]=INT32_MIN;
  A[2]=0x01020304; B[2]=0x05060708; C[2]=1000000;
  A[3]=0x00000080; B[3]=0x00000080; C[3]=0;
  int32_t *dA,*dB,*dC,*dO;
  CK(hipMalloc(&dA, N*4)); CK(hipMalloc(&dB, N*4)); CK(hipMalloc(&dC, N*4)); CK(hipMalloc(&dO, N*4));
  CK(hipMemcpy(dA, A.data(), N*4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dB, B.data(), N*4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dC, C.data(), N*4, hipMemcpyHostToDevice));
  k_sdwa<<<(N+255)/256, 256>>>(dA, dB, dC, dO, N);
  CK(hipDeviceSynchronize());
  CK(hipMemcpy(O.data(), dO, N*4, hipMemcpyDeviceToHost));
  long bad = 0; int fb = -1;
  for(int i = 0; i < N; i++){ if(O[i] != anchor(A[i], B[i], C[i])){ bad++; if(fb < 0) fb = i; } }
  printf("RSLT sdwa_verify N=%d bad=%ld %s\n", N, bad, bad == 0 ? "PASS" : "FAIL");
  if(fb >= 0) printf("RSLT firstbad i=%d got=%d want=%d a=%08x b=%08x c=%d\n", fb, O[fb], anchor(A[fb], B[fb], C[fb]), (uint32_t)A[fb], (uint32_t)B[fb], C[fb]);
  printf("ALLDONE\n");
  return bad == 0 ? 0 : 1;
}
