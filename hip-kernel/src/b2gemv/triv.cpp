
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
__global__ void triv(float* p){ if(threadIdx.x < 64) p[threadIdx.x] = 1.0f; }
int main(){
  setbuf(stdout, NULL);
  int cnt = -1; hipGetDeviceCount(&cnt);
  printf("DEVCOUNT %d\n", cnt);
  for(int i = 0; i < cnt; i++){
    hipDeviceProp_t pr; hipGetDeviceProperties(&pr, i);
    printf("DEV %d %s %s\n", i, pr.name, pr.gcnArchName);
  }
  hipSetDevice(1);
  hipDeviceProp_t pr; hipGetDeviceProperties(&pr, 1);
  printf("USING %s\n", pr.name);
  float* dp; hipError_t e = hipMalloc(&dp, 256);
  printf("MALLOC %s\n", hipGetErrorString(e));
  printf("MARK launch triv\n");
  triv<<<1, 64>>>(dp);
  printf("MARK launch returned %s\n", hipGetErrorString(hipGetLastError()));
  e = hipDeviceSynchronize();
  printf("RSLT triv sync %s\n", hipGetErrorString(e));
  float h[64]; hipMemcpy(h, dp, sizeof(h), hipMemcpyDeviceToHost);
  printf("RSLT triv h0=%.1f h63=%.1f DONE\n", h[0], h[63]);
  return 0;
}
