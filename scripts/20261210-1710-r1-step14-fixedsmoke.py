import subprocess, json, time, os

HOME = "/home/cory"
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1-step13", "label": "R1 step13 DONE (test 280): smoke defect NAMED - size_t fill underflow ((i%13)-6 wraps unsigned); probe copied it and reproduced maxerr 1.57371e32 with got~expect at 1e35 scale (GPU correct, inputs huge)", "state": "done"},
    {"id": "R1", "label": "R1 step14 running: fixed smoke (signed int fill) re-verify 512^3 + timing vs from-source rocBLAS under HVD=1", "state": "running"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: R1 step13 done/test 280, R1 step14 running", flush=True)

NEWLIB = HOME + "/rocblas-gfx1010-install/lib:/opt/rocm/lib"
ENV = {"HIP_VISIBLE_DEVICES": "1", "LD_LIBRARY_PATH": NEWLIB}

def run(cmd, timeout=300, tail=6000, env=None):
    print("$ " + cmd, flush=True)
    e = dict(os.environ)
    if env:
        e.update(env)
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        out = (p.stdout + p.stderr).strip()
        print(out[-tail:] if out else "(no output)", flush=True)
        print("rc=%d" % p.returncode, flush=True)
        return p.returncode, out
    except subprocess.TimeoutExpired:
        print("TIMEOUT after %ds" % timeout, flush=True)
        return -99, ""

print("PROGRESS label=env done=0 total=6 value=header", flush=True)
run("uname -r; python3 --version; cat /opt/rocm/.info/version 2>/dev/null; date; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -6", 120)

print("PROGRESS label=write done=1 total=6 value=fixed-smoke-source", flush=True)
fixed = r'''
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
int main(){
    setvbuf(stdout, NULL, _IONBF, 0);
    int ndev=0; hipError_t he = hipGetDeviceCount(&ndev);
    printf("STEP1 count rc=%d ndev=%d\n", (int)he, ndev);
    if(ndev<1) return 3;
    hipDeviceProp_t prop; hipGetDeviceProperties(&prop, 0);
    printf("STEP2 dev0=%s arch=%s\n", prop.name, prop.gcnArchName);
    rocblas_handle h; rocblas_status st = rocblas_create_handle(&h);
    printf("STEP3 create rc=%d\n", (int)st);
    if(st!=rocblas_status_success) return 4;
    const int M=512,N=512,K=512;
    float *hA=(float*)malloc((size_t)M*K*4), *hB=(float*)malloc((size_t)K*N*4), *hC=(float*)malloc((size_t)M*N*4);
    for(int i=0;i<M*K;i++) hA[i]=((i%13)-6)*0.05f;
    for(int i=0;i<K*N;i++) hB[i]=((i%7)-3)*0.07f;
    printf("FILL hA0=%.3f hA1=%.3f hA6=%.3f hB0=%.3f hB3=%.3f\n", hA[0], hA[1], hA[6], hB[0], hB[3]);
    float *dA,*dB,*dC;
    printf("STEP4 malloc rc=%d %d %d\n", (int)hipMalloc(&dA,(size_t)M*K*4), (int)hipMalloc(&dB,(size_t)K*N*4), (int)hipMalloc(&dC,(size_t)M*N*4));
    hipMemcpy(dA,hA,(size_t)M*K*4,hipMemcpyHostToDevice); hipMemcpy(dB,hB,(size_t)K*N*4,hipMemcpyHostToDevice);
    printf("STEP5 memcpy done\n");
    float alpha=1.0f, beta=0.0f;
    printf("STEP6 sgemm 512 launch\n");
    st = rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, M, N, K, &alpha, dA, M, dB, K, &beta, dC, M);
    printf("STEP7 sgemm rc=%d sync rc=%d\n", (int)st, (int)hipDeviceSynchronize());
    hipMemcpy(hC,dC,(size_t)M*N*4,hipMemcpyDeviceToHost);
    double maxerr=0; long bad=0;
    for(int j=0;j<N;j++) for(int i=0;i<M;i++){
        double s=0; for(int k=0;k<K;k++) s += (double)hA[i+k*M]*hB[k+j*K];
        double e = fabs(s - hC[i+j*M]); if(e>maxerr) maxerr=e; if(e>1e-2) bad++;
    }
    printf("VERIFY maxerr=%.6f bad=%ld\n", maxerr, bad);
    const int M2=1024,N2=1024,K2=1024, REPS=20;
    float *dA2,*dB2,*dC2;
    hipMalloc(&dA2,(size_t)M2*K2*4); hipMalloc(&dB2,(size_t)K2*N2*4); hipMalloc(&dC2,(size_t)M2*N2*4);
    rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, M2, N2, K2, &alpha, dA2, M2, dB2, K2, &beta, dC2, M2);
    hipDeviceSynchronize();
    hipEvent_t t0,t1; hipEventCreate(&t0); hipEventCreate(&t1);
    hipEventRecord(t0);
    for(int r=0;r<REPS;r++) rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, M2, N2, K2, &alpha, dA2, M2, dB2, K2, &beta, dC2, M2);
    hipEventRecord(t1); hipEventSynchronize(t1);
    float ms=0; hipEventElapsedTime(&ms,t0,t1);
    double gf = 2.0*M2*N2*K2*REPS/(ms/1000.0)/1e9;
    printf("TIMING 1024^3 x%d ms=%.1f GFLOPS=%.1f\n", REPS, ms, gf);
    printf("SMOKE_DONE maxerr=%.6f bad=%ld gflops=%.1f\n", maxerr, bad, gf);
    return bad==0 ? 0 : 5;
}
'''
run("cat > ~/r1_smoke_fixed.cpp << 'EOF'\n" + fixed + "\nEOF\nwc -l ~/r1_smoke_fixed.cpp; grep -n 'for(int i' ~/r1_smoke_fixed.cpp", 120)

print("PROGRESS label=build done=2 total=6 value=compile-fixed-smoke", flush=True)
run("cd ~ && /opt/rocm/bin/hipcc -O2 -I$HOME/rocblas-gfx1010-install/include -L$HOME/rocblas-gfx1010-install/lib -L/opt/rocm/lib -lrocblas -lamdhip64 -o ~/r1_smoke_fixed ~/r1_smoke_fixed.cpp > ~/s14-compile.log 2>&1; echo FIXED_COMPILE_RC=$?; ls -la ~/r1_smoke_fixed 2>/dev/null; ldd ~/r1_smoke_fixed 2>/dev/null | grep -i rocblas", 300)

print("PROGRESS label=run done=3 total=6 value=fixed-smoke-HVD1", flush=True)
run("timeout 300 ~/r1_smoke_fixed; echo FIXED_RC=$?", 330, env=ENV)

print("PROGRESS label=smi done=4 total=6 value=rocm-smi-end", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -6", 120)

print("PROGRESS label=dmesg done=5 total=6 value=dmesg-check", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", 120)

print("VERDICT R1-STEP14: fixed-smoke VERIFY + TIMING printed above; bad=0 = from-source rocBLAS SGEMM verified on gfx1010, next is stock torch matmul (R1 final test).", flush=True)
