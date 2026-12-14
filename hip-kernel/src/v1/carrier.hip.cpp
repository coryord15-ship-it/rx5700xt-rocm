
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <cstdio>
#include <vector>
#include <cmath>
int main(){
  hipDeviceProp_t p; hipGetDeviceProperties(&p, 0);
  printf("DEV %s\n", p.name);
  const int M=64,N=64,K=64;
  std::vector<__half> A(M*K), B(K*N); std::vector<float> C(M*N, -1);
  for(int i=0;i<M*K;i++) A[i]=__float2half(0.01f*(i%7));
  for(int i=0;i<K*N;i++) B[i]=__float2half(0.02f*(i%5));
  __half *dA,*dB; float *dC;
  hipMalloc(&dA, A.size()*2); hipMalloc(&dB, B.size()*2); hipMalloc(&dC, C.size()*4);
  hipMemcpy(dA, A.data(), A.size()*2, hipMemcpyHostToDevice);
  hipMemcpy(dB, B.data(), B.size()*2, hipMemcpyHostToDevice);
  hipblasHandle_t h; auto s = hipblasCreate(&h);
  if(s!=HIPBLAS_STATUS_SUCCESS){ printf("CREATE FAIL %d\n", (int)s); return 1; }
  float alpha=1.f, beta=0.f;
  // col-major: C_cm[N][M] = B_cm * A_cm (both no-trans) with row-major inputs swapped
  s = hipblasGemmEx(h, HIPBLAS_OP_N, HIPBLAS_OP_N, N, M, K, &alpha,
                    dB, HIP_R_16F, N, dA, HIP_R_16F, K, &beta,
                    dC, HIP_R_32F, N, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
  if(s!=HIPBLAS_STATUS_SUCCESS){ printf("GEMM FAIL %d\n", (int)s); return 1; }
  auto e = hipDeviceSynchronize();
  if(e!=hipSuccess){ printf("SYNC FAIL %s\n", hipGetErrorString(e)); return 1; }
  hipMemcpy(C.data(), dC, C.size()*4, hipMemcpyDeviceToHost);
  double ref = 0; for(int k=0;k<K;k++) ref += (double)__half2float(A[0*K+k]) * (double)__half2float(B[k*N+0]);
  printf("CARRIER C[0]=%.5f ref=%.5f %s\n", C[0], ref, fabs(C[0]-ref)<1e-3?"PASS":"FAIL");
  return 0;
}
