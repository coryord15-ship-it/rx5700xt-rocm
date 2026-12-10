import subprocess, json, os, textwrap
def run(cmd, timeout=300, env_extra=None):
    print("$", cmd[:300], flush=True)
    env = dict(os.environ)
    if env_extra: env.update(env_extra)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        out = (r.stdout + r.stderr).strip()
        print(out[-2500:] if out else "(no output)", flush=True)
        print("rc=", r.returncode, flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print("TIMEOUT/HANG after", timeout, "s", flush=True)
        return -99, "timeout"

print("PROGRESS label=queue done=0 total=1 value=writing-queue-json", flush=True)
q = {"queue": [
 {"id":"L0b","title":"Mission Center install","state":"done"},
 {"id":"L5","title":"Linux watch page upgrade (Jobs/Monitor tabs)","state":"done"},
 {"id":"L2","title":"llama.cpp Linux build","state":"blocked - canary segfault; HIP launch fault isolated (diag7 custom GEMM OK)"},
 {"id":"L4","title":"Tensile generation for gfx1010","state":"running - step8: rocBLAS load test of the generated gfx1010 library"},
 {"id":"L1","title":"Torch probes for gfx1010","state":"probe1+2 failed; probe3 (source build) queued behind L4"},
 {"id":"L3","title":"Library re-verification on Linux","state":"queued"}],
 "current": "L4-step8 rocBLAS load test"}
open(os.path.expanduser("~/joe-link/queue.json"),"w").write(json.dumps(q, indent=1))
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; ls /home/cory/tensile-gfx1010-trial/out-V5/library/gfx1010/ | head -20; find /home/cory/tensile-gfx1010-trial/out-V5 -maxdepth 3 | head -25", timeout=60)

print("PROGRESS label=l4load done=0 total=4 value=build-smoke", flush=True)
src = r'''
#include <rocblas/rocblas.h>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#include <cmath>
int main(){
 int ndev=0; if(hipGetDeviceCount(&ndev)!=hipSuccess){printf("no hip\n");return 3;}
 printf("ndev=%d\n", ndev);
 hipDeviceProp_t p; hipGetDeviceProperties(&p,0); printf("dev0=%s\n", p.gcnArchName);
 rocblas_handle h; rocblas_status st = rocblas_create_handle(&h);
 printf("create rc=%d\n", (int)st); if(st!=rocblas_status_success) return 4;
 const int M=512,N=512,K=512; const float alpha=1.0f,beta=0.0f;
 std::vector<float> A(M*K,0.5f),B(K*N,0.25f),C(M*N,0.0f);
 float *dA,*dB,*dC; hipMalloc(&dA,A.size()*4); hipMalloc(&dB,B.size()*4); hipMalloc(&dC,C.size()*4);
 hipMemcpy(dA,A.data(),A.size()*4,hipMemcpyHostToDevice); hipMemcpy(dB,B.data(),B.size()*4,hipMemcpyHostToDevice);
 st = rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, M,N,K,&alpha,dA,M,dB,K,&beta,dC,M);
 printf("sgemm rc=%d\n", (int)st);
 hipError_t he = hipDeviceSynchronize(); printf("sync rc=%d\n", (int)he);
 hipMemcpy(C.data(),dC,C.size()*4,hipMemcpyDeviceToHost);
 float expect = K*0.5f*0.25f; float maxerr=0; for(float v: C) maxerr=fmaxf(maxerr, fabsf(v-expect));
 printf("expect=%.3f got=%.3f maxerr=%.6f %s\n", expect, C[0], maxerr, maxerr<0.01f?"VERIFIED":"MISMATCH");
 return (st==rocblas_status_success && maxerr<0.01f)?0:5;
}
'''
open("/tmp/rb_smoke.cpp","w").write(src)
rc,_ = run("/opt/rocm/bin/hipcc -O2 /tmp/rb_smoke.cpp -o /tmp/rb_smoke -L/opt/rocm/lib -lrocblas -I/opt/rocm/include 2>&1 | tail -3; ls -la /tmp/rb_smoke", timeout=240)
results = {}
if rc == 0:
    arms = {
      "A-libpath-gfx1010dir": {"HIP_VISIBLE_DEVICES":"1","ROCBLAS_TENSILE_LIBPATH":"/home/cory/tensile-gfx1010-trial/out-V5/library/gfx1010"},
      "B-libpath-librarydir": {"HIP_VISIBLE_DEVICES":"1","ROCBLAS_TENSILE_LIBPATH":"/home/cory/tensile-gfx1010-trial/out-V5/library"},
      "C-control-nolibpath": {"HIP_VISIBLE_DEVICES":"1"},
    }
    for i,(name,env) in enumerate(arms.items()):
        print(f"PROGRESS label=arm-{name} done={i} total=3 value=running", flush=True)
        rc2, out = run("timeout 120 /tmp/rb_smoke", timeout=150, env_extra=env)
        results[name] = {"rc": rc2, "verified": "VERIFIED" in out, "tail": out[-300:]}
    print("L4LOAD RESULTS", json.dumps(results), flush=True)
else:
    print("SMOKE BUILD FAILED - arms skipped", flush=True)
print("PROGRESS label=l4load done=4 total=4 value=inventory-done", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -8", timeout=60)
print("VERDICT L4-LOADTEST complete - rocBLAS arms with generated gfx1010 Tensile library inventoried (see L4LOAD RESULTS). Nothing installed into /opt/rocm.", flush=True)
print("PROGRESS label=done done=5 total=5 value=l4load-complete", flush=True)
