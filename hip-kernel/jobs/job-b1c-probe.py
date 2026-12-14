#!/usr/bin/env python3
"""B1c probe: what int-dot does gfx1010 actually run? Tensile asm grep + pragma-attribute
builtin + dot2_i32_i16 + hipblasGemmEx FP16 carrier smoke on the 5700."""
import os, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"; D = f"{HOME}/hip-kernel/v1"
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=300, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
def cc(args, tag):
    rc, o = run(f"hipcc {args} > {D}/cc-{tag}.log 2>&1; echo rc=$?; grep -E 'error' {D}/cc-{tag}.log | head -4", timeout=300)
    return o.strip()[:500]

hb("B1c start")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; fi; done")

hb("F: Tensile int8 gfx1010 inner-loop instruction")
rc, o = run("grep -rli 'dot4\\|dot2' /home/user/rocblas-combo-build --include='*.s' --include='*.asm' --include='*.h' --include='*.cpp' 2>/dev/null | head -5; echo ---; grep -rhoE 'v_dot[0-9]_[a-z0-9_]+|v_mad_i32[a-z0-9_]*|v_mul_i32[a-z0-9_]*' /home/user/rocblas-combo-build 2>/dev/null | sort | uniq -c | sort -rn | head -10", timeout=600)
out("TENSILE-INST " + o.strip().replace("\n", " | ")[:1200])
rc, o = run("grep -rhoE 'v_dot[0-9]_[a-z0-9_]+' /home/user/src/rocm-libraries-1010lt/projects/rocblas 2>/dev/null | sort | uniq -c | head; echo ---; ls /home/user/rocblas-combo-build 2>/dev/null | head -8", timeout=300)
out("SRC-DOT " + o.strip().replace("\n", " | ")[:800])

SRC2 = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#pragma clang attribute push (__attribute__((target("dot1-insts"))), apply_to=function)
__device__ int dot4b(int a, int b, int c){ return __builtin_amdgcn_sdot4(a, b, c, false); }
#pragma clang attribute pop
__global__ void t2(int* out){
  int a = (4<<24)|(3<<16)|(2<<8)|1;
  int b = (8<<24)|(7<<16)|(6<<8)|5;
  out[0] = dot4b(a, b, 100);
}
int main(){
  hipDeviceProp_t p; hipGetDeviceProperties(&p, 0);
  printf("DEV %s\n", p.name);
  int* d; if(hipMalloc(&d, 4)!=hipSuccess){ printf("MALLOC FAIL\n"); return 1; }
  t2<<<1,1>>>(d);
  auto e = hipDeviceSynchronize();
  if(e!=hipSuccess){ printf("SYNC FAIL %s\n", hipGetErrorString(e)); return 1; }
  int h=-1; hipMemcpy(&h, d, 4, hipMemcpyDeviceToHost);
  printf("PRAGMA-DOT4 %d (expect 170) %s\n", h, h==170?"PASS":"FAIL");
  return 0;
}
'''
open(f"{D}/dot4p.hip.cpp", "w").write(SRC2)
hb("D: pragma-attribute sdot4")
out("CC " + cc(f"-O2 --offload-arch=gfx1010 -o {D}/dot4p {D}/dot4p.hip.cpp", "pragma"))
rc, o = run(f"{D}/dot4p", timeout=60, env={"HIP_VISIBLE_DEVICES": "1"})
out("RUN " + o.strip().replace("\n", " | ")[:300])

hb("carrier smoke: hipblasGemmEx FP16 on our rocblas")
SRC3 = r'''
#include <hip/hip_runtime.h>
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
'''
open(f"{D}/carrier.hip.cpp", "w").write(SRC3)
RB = "/home/user/rocblas-gfx1010-install"
out("CC " + cc(f"-O2 --offload-arch=gfx1010 -o {D}/carrier {D}/carrier.hip.cpp -I/opt/rocm-7.2.4/include -L/opt/rocm-7.2.4/lib -lhipblas -L{RB}/lib -lrocblas -Wl,-rpath,{RB}/lib -Wl,-rpath,/opt/rocm-7.2.4/lib", "carrier"))
rc, o = run(f"{D}/carrier", timeout=120, env={"HIP_VISIBLE_DEVICES": "1"})
out("RUN " + o.strip().replace("\n", " | ")[:400])
hb("B1c DONE")
out("[done] B1c")
