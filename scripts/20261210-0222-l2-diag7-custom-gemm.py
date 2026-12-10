import json, os, subprocess

HOME = os.path.expanduser("~")
HIPCC = "/opt/rocm/bin/hipcc"

def run(cmd, timeout=120, env=None):
    print("$", cmd, flush=True)
    e = dict(os.environ); e.update(env or {})
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        out = (r.stdout + r.stderr).strip()
        print(out[-3500:] if out else "(no output)", flush=True)
        print(f"rc={r.returncode}", flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {timeout}s (HANG verdict for this step; job continues)", flush=True)
        return -999, ""

print("PROGRESS label=queue done=0 total=1 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 02:22 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: canary segfault x2 (tests 91/92); diagnosis chain 93-98 in progress"},
  {"name": "L2-diag6 rocBLAS smoke", "status": "done", "note": "test 98: isolated rocBLAS on gfx1010 ABORTS rc=134 - ROCm 7.2.4 rocBLAS ships NO gfx1010 Tensile library; control arm actually ran on the 9070 XT (script device-0 defect)"},
  {"name": "L2-diag7 rocBLAS inventory + hand-written HIP SGEMM", "status": "running", "note": "ls the rocBLAS Tensile library dir; hand-written SGEMM kernel on gfx1010 under HVD=1 verified vs CPU + timed; rocBLAS arm on gfx1036 (HVD=2)"},
  {"name": "L1 probe 3: torch source build gfx1010", "status": "queued", "note": "behind the HIP diagnosis"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": ""},
  {"name": "L4 Tensile generation gfx1010 only", "status": "queued", "note": "5700 XT only per Cory - now load-bearing: no gfx1010 Tensile files ship in ROCm 7.2.4 rocBLAS"},
  {"name": "L1 torch probes 1-2", "status": "done", "note": "both failed: wheel+override route dead on gfx1010"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -a; head -2 /etc/os-release; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:|Marketing Name' | head -20; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20")

results = {}

print("PROGRESS label=diag7 done=0 total=4 value=rocblas-library-inventory", flush=True)
rc, out = run("ls /opt/rocm/lib/rocblas/library/ | sort; echo ---; ls /opt/rocm/lib/rocblas/library/ | grep -c . ; echo ---; ls /opt/rocm/lib/rocblas/library/ | grep -i gfx1010 || echo NO-GFX1010-FILES; ls /opt/rocm/lib/rocblas/library/ | grep -i gfx103 || echo no-gfx103x")
results["rocblas-lib-gfx1010-files"] = "present" if "NO-GFX1010-FILES" not in out else "NONE"

work = os.path.join(HOME, "joe-link", "canary")
os.makedirs(work, exist_ok=True)

gemm_cpp = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <chrono>
#define CK(x) do{ auto e=(x); if(e!=hipSuccess){ printf("HIP FAIL %d at %d\n",(int)e,__LINE__); return 2; } }while(0)
__global__ void sgemm_naive(const float* A, const float* B, float* C, int M, int N, int K){
  int row = blockIdx.y*blockDim.y + threadIdx.y;
  int col = blockIdx.x*blockDim.x + threadIdx.x;
  if(row<M && col<N){
    float s=0.0f;
    for(int k=0;k<K;k++) s += A[row*K+k]*B[k*N+col];
    C[row*N+col]=s;
  }
}
int main(){
  int ndev=0; CK(hipGetDeviceCount(&ndev)); printf("ndev=%d\n", ndev);
  for(int i=0;i<ndev;i++){ hipDeviceProp_t p; hipGetDeviceProperties(&p,i); printf("dev %d: %s arch=%s\n", i, p.name, p.gcnArchName); }
  CK(hipSetDevice(0));
  const int M=256,N=256,K=256;
  std::vector<float> hA(M*K), hB(K*N), hC(M*N);
  for(int i=0;i<M*K;i++) hA[i]=((i%7)-3)*0.25f;
  for(int i=0;i<K*N;i++) hB[i]=((i%5)-2)*0.5f;
  float *dA,*dB,*dC;
  CK(hipMalloc(&dA,sizeof(float)*M*K)); CK(hipMalloc(&dB,sizeof(float)*K*N)); CK(hipMalloc(&dC,sizeof(float)*M*N));
  CK(hipMemcpy(dA,hA.data(),sizeof(float)*M*K,hipMemcpyHostToDevice));
  CK(hipMemcpy(dB,hB.data(),sizeof(float)*K*N,hipMemcpyHostToDevice));
  dim3 blk(16,16), grd((N+15)/16,(M+15)/16);
  sgemm_naive<<<grd,blk>>>(dA,dB,dC,M,N,K);
  CK(hipDeviceSynchronize()); printf("sync OK\n");
  CK(hipMemcpy(hC.data(),dC,sizeof(float)*M*N,hipMemcpyDeviceToHost));
  double maxerr=0; int bad=0;
  for(int col=0;col<N;col+=37) for(int row=0;row<M;row+=41){
    double s=0; for(int k=0;k<K;k++) s += (double)hA[row*K+k]*(double)hB[k*N+col];
    double e=fabs(s-hC[row*N+col]); if(e>maxerr) maxerr=e; if(e>1e-2) bad++;
  }
  printf("verify maxerr=%.6f bad=%d\n", maxerr, bad);
  if(bad) return 5;
  const int TM=512,TN=512,TK=512;
  float *tA,*tB,*tC; CK(hipMalloc(&tA,sizeof(float)*TM*TK)); CK(hipMalloc(&tB,sizeof(float)*TK*TN)); CK(hipMalloc(&tC,sizeof(float)*TM*TN));
  dim3 g2((TN+15)/16,(TM+15)/16);
  sgemm_naive<<<g2,blk>>>(tA,tB,tC,TM,TN,TK); CK(hipDeviceSynchronize());
  auto t0=std::chrono::steady_clock::now();
  for(int i=0;i<20;i++) sgemm_naive<<<g2,blk>>>(tA,tB,tC,TM,TN,TK);
  CK(hipDeviceSynchronize());
  auto t1=std::chrono::steady_clock::now();
  double sec=std::chrono::duration<double>(t1-t0).count();
  double gflops=20.0*2.0*TM*TN*TK/1e9/sec;
  printf("TIMING 20x naive SGEMM 512^3: %.3f s = %.1f GFLOPS\n", sec, gflops);
  printf("CUSTOM GEMM OK verified %.1f GFLOPS\n", gflops);
  return 0;
}
'''
src = os.path.join(work, "custom_gemm.cpp")
with open(src, "w") as f: f.write(gemm_cpp)
binp = os.path.join(work, "custom_gemm")

print("PROGRESS label=diag7 done=1 total=4 value=build-custom-gemm", flush=True)
rc, _ = run(f"{HIPCC} -O2 --offload-arch=gfx1010 {src} -o {binp} -lamdhip64", timeout=300)
results["custom-gemm-build"] = "ok" if rc == 0 else f"BUILD FAIL rc={rc}"
if rc == 0:
    print("PROGRESS label=diag7 done=2 total=4 value=custom-gemm-isolated", flush=True)
    prc, pout = run(binp, timeout=180, env={"HIP_VISIBLE_DEVICES": "1"})
    ok = "CUSTOM GEMM OK" in pout
    results["custom-gemm-gfx1010-HVD1"] = f"rc={prc} {'SGEMM OK + verified' if ok else 'FAIL'}"
    for line in pout.splitlines():
        if "GFLOPS" in line and "TIMING" in line: results["custom-gemm-timing"] = line.strip()
    print(f"ARM custom-gemm-isolated: {results['custom-gemm-gfx1010-HVD1']}", flush=True)

# rocBLAS on the iGPU: does the shipped gfx1030 lazy Tensile file serve gfx1036?
rb_src = os.path.join(work, "rocblas_smoke.cpp")
if os.path.exists(rb_src):
    print("PROGRESS label=diag7 done=3 total=4 value=rocblas-igpu-arm", flush=True)
    rbin = os.path.join(work, "rocblas_smoke_1036")
    rc, _ = run(f"{HIPCC} -O2 --offload-arch=gfx1036 {rb_src} -o {rbin} -lrocblas -lamdhip64", timeout=300)
    if rc == 0:
        prc, pout = run(rbin, timeout=180, env={"HIP_VISIBLE_DEVICES": "2"})
        ok = "ROCBLAS OK" in pout
        results["rocblas-gfx1036-HVD2"] = f"rc={prc} {'SGEMM OK + verified' if ok else 'FAIL'}"
        for line in pout.splitlines():
            if "GFLOPS" in line and "TIMING" in line: results["rocblas-1036-timing"] = line.strip()
        print(f"ARM rocblas-igpu: {results['rocblas-gfx1036-HVD2']}", flush=True)
    else:
        results["rocblas-gfx1036-HVD2"] = f"BUILD FAIL rc={rc}"
else:
    results["rocblas-gfx1036-HVD2"] = "SKIPPED - rocblas_smoke.cpp missing"

print("PROGRESS label=diag7 done=4 total=4 value=clocks-end", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20")
print("DIAG7 RESULTS:", json.dumps(results), flush=True)
print("VERDICT DIAG7 complete - see DIAG7 RESULTS: rocBLAS library inventory, hand-written HIP SGEMM on gfx1010 under HVD=1, rocBLAS on gfx1036 under HVD=2.", flush=True)
print("PROGRESS label=done done=4 total=4 value=diag7-complete", flush=True)
