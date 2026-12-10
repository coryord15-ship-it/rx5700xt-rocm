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
q = {"updated": "2026-12-10 02:21 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: canary segfault x2 (tests 91/92); workaround proof in progress"},
  {"name": "L2-diag5 visibility poison + OpenCL", "status": "done", "note": "test 97: 9070 XT co-visible poisons gfx1010 HIP launch (rc=139); gfx1010+iGPU pair OK; OpenCL launches on all 3"},
  {"name": "L2-diag6 rocBLAS smoke under isolation", "status": "running", "note": "real-library proof: rocBLAS SGEMM on gfx1010 with HIP_VISIBLE_DEVICES=1, plus non-isolated control arm"},
  {"name": "L1 probe 3: torch source build gfx1010", "status": "queued", "note": "behind the HIP diagnosis / workaround proof"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": ""},
  {"name": "L4 Tensile generation gfx1010 only", "status": "queued", "note": "5700 XT only per Cory"},
  {"name": "L1 torch probes 1-2", "status": "done", "note": "both failed: wheel+override route dead on gfx1010"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -a; head -2 /etc/os-release; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:|Marketing Name' | head -20; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20")

work = os.path.join(HOME, "joe-link", "canary")
os.makedirs(work, exist_ok=True)
results = {}

cpp = r'''
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <chrono>
#define CK(x) do{ auto e=(x); if(e!=hipSuccess){ printf("HIP FAIL %d at %d\n",(int)e,__LINE__); return 2; } }while(0)
int main(){
  int ndev=0; CK(hipGetDeviceCount(&ndev)); printf("ndev=%d\n", ndev);
  for(int i=0;i<ndev;i++){ hipDeviceProp_t p; hipGetDeviceProperties(&p,i); printf("dev %d: %s arch=%s\n", i, p.name, p.gcnArchName); }
  CK(hipSetDevice(0));
  const int M=512,N=512,K=512;
  std::vector<float> hA(M*K), hB(K*N), hC(M*N);
  for(int i=0;i<M*K;i++) hA[i]=((i%7)-3)*0.25f;
  for(int i=0;i<K*N;i++) hB[i]=((i%5)-2)*0.5f;
  float *dA,*dB,*dC;
  CK(hipMalloc(&dA,sizeof(float)*M*K)); CK(hipMalloc(&dB,sizeof(float)*K*N)); CK(hipMalloc(&dC,sizeof(float)*M*N));
  CK(hipMemcpy(dA,hA.data(),sizeof(float)*M*K,hipMemcpyHostToDevice));
  CK(hipMemcpy(dB,hB.data(),sizeof(float)*K*N,hipMemcpyHostToDevice));
  rocblas_handle h; auto st=rocblas_create_handle(&h); printf("rocblas_create rc=%d\n",(int)st); if(st!=rocblas_status_success) return 3;
  float alpha=1.0f, beta=0.0f;
  // rocBLAS is column-major: C(m x n) = A(m x k) * B(k x n), lda=M, ldb=K, ldc=M
  st=rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, M,N,K,&alpha,dA,M,dB,K,&beta,dC,M);
  printf("sgemm1 rc=%d\n",(int)st); if(st!=rocblas_status_success) return 4;
  CK(hipDeviceSynchronize()); printf("sync OK\n");
  CK(hipMemcpy(hC.data(),dC,sizeof(float)*M*N,hipMemcpyDeviceToHost));
  double maxerr=0; int bad=0;
  for(int col=0;col<N;col+=37) for(int row=0;row<M;row+=41){
    double s=0; for(int k=0;k<K;k++) s += (double)hA[k*M+row] * (double)hB[col*K+k];
    double e = fabs(s - hC[col*M+row]); if(e>maxerr) maxerr=e; if(e>1e-2) bad++;
  }
  printf("verify maxerr=%.6f bad=%d\n", maxerr, bad);
  if(bad) return 5;
  // timing: 50 x 1024^3 SGEMM
  const int TM=1024,TN=1024,TK=1024;
  float *tA,*tB,*tC; CK(hipMalloc(&tA,sizeof(float)*TM*TK)); CK(hipMalloc(&tB,sizeof(float)*TK*TN)); CK(hipMalloc(&tC,sizeof(float)*TM*TN));
  st=rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, TM,TN,TK,&alpha,tA,TM,tB,TK,&beta,tC,TM);
  CK(hipDeviceSynchronize());
  auto t0=std::chrono::steady_clock::now();
  for(int i=0;i<50;i++) rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, TM,TN,TK,&alpha,tA,TM,tB,TK,&beta,tC,TM);
  CK(hipDeviceSynchronize());
  auto t1=std::chrono::steady_clock::now();
  double sec=std::chrono::duration<double>(t1-t0).count();
  double gflops = 50.0*2.0*TM*TN*TK/1e9/sec;
  printf("TIMING 50x SGEMM 1024^3: %.3f s = %.1f GFLOPS\n", sec, gflops);
  printf("ROCBLAS OK gfx1010 sgemm verified %.1f GFLOPS\n", gflops);
  return 0;
}
'''
src = os.path.join(work, "rocblas_smoke.cpp")
with open(src, "w") as f: f.write(cpp)
binp = os.path.join(work, "rocblas_smoke")

print("PROGRESS label=diag6 done=0 total=3 value=build-rocblas-smoke", flush=True)
rc, _ = run(f"{HIPCC} -O2 --offload-arch=gfx1010 {src} -o {binp} -lrocblas -lamdhip64", timeout=300)
if rc != 0:
    results["build"] = f"BUILD FAIL rc={rc}"
else:
    results["build"] = "ok"
    print("PROGRESS label=diag6 done=1 total=3 value=isolated-rocblas", flush=True)
    prc, pout = run(binp, timeout=180, env={"HIP_VISIBLE_DEVICES": "1"})
    ok = "ROCBLAS OK" in pout
    results["rocblas-isolated-HVD1"] = f"rc={prc} {'SGEMM OK + verified' if ok else 'FAIL'}"
    if ok:
        for line in pout.splitlines():
            if "GFLOPS" in line: results["isolated-timing"] = line.strip()
    print(f"ARM rocblas-isolated: {results['rocblas-isolated-HVD1']}", flush=True)
    print("PROGRESS label=diag6 done=2 total=3 value=control-nonisolated", flush=True)
    prc, pout = run(binp, timeout=180)
    ok = "ROCBLAS OK" in pout
    results["rocblas-nonisolated-control"] = f"rc={prc} {'SGEMM OK + verified' if ok else 'FAIL'}"
    print(f"ARM rocblas-nonisolated: {results['rocblas-nonisolated-control']}", flush=True)

print("PROGRESS label=diag6 done=3 total=3 value=clocks-end", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20")
print("DIAG6 RESULTS:", json.dumps(results), flush=True)
print("VERDICT DIAG6 complete - see DIAG6 RESULTS: rocBLAS SGEMM on gfx1010 under HIP_VISIBLE_DEVICES=1 (real-library workaround proof) vs non-isolated control.", flush=True)
print("PROGRESS label=done done=3 total=3 value=diag6-complete", flush=True)
