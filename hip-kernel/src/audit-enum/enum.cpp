
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
int main(){
  setbuf(stdout, NULL);
  int cnt = -1; hipError_t e = hipGetDeviceCount(&cnt);
  printf("ENUM hipGetDeviceCount rc=%s count=%d\n", hipGetErrorString(e), cnt);
  for(int i = 0; i < cnt; i++){
    hipDeviceProp_t pr; hipGetDeviceProperties(&pr, i);
    char bus[64] = {0}; hipDeviceGetPCIBusId(bus, sizeof(bus), i);
    printf("ENUM DEV %d name=[%s] arch=[%s] pciBusId=[%s]\n", i, pr.name, pr.gcnArchName, bus);
  }
  return 0;
}
