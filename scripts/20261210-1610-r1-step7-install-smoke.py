import subprocess, json, time, os

HOME = "/home/cory"
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1-step6", "label": "R1 step6 DONE (test 273): rocBLAS build chunk 1 BUILD_RC=0 in 204 s, librocblas.so linked for gfx1010", "state": "done"},
    {"id": "R1", "label": "R1 step7 running: make install to side prefix + installed-tree inventory + rb_smoke SGEMM vs the NEW library under HVD=1 (stock control arm)", "state": "running"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: R1 step6 done/test 273, R1 step7 running", flush=True)

def run(cmd, timeout=300, tail=3000, env=None):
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
run("uname -r; python3 --version; cat /opt/rocm/.info/version 2>/dev/null; date; free -m | head -2; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -6", 120)

print("PROGRESS label=install done=1 total=6 value=make-install-side-prefix", flush=True)
irc, _ = run("cd ~/rocblas-gfx1010-build2 && timeout 1200 make install > ~/r1-install.log 2>&1; echo INSTALL_RC=$?; tail -5 ~/r1-install.log", 1300)

print("PROGRESS label=inventory done=2 total=6 value=installed-tree-inventory", flush=True)
run("ls ~/rocblas-gfx1010-install/ 2>/dev/null; ls ~/rocblas-gfx1010-install/lib/ 2>/dev/null | head -10; find ~/rocblas-gfx1010-install -name 'TensileLibrary*' 2>/dev/null | head -10; echo GFX1010_FILES=$(find ~/rocblas-gfx1010-install -name '*gfx1010*' 2>/dev/null | wc -l); find ~/rocblas-gfx1010-install -name '*gfx1010*' 2>/dev/null | head -8; du -sh ~/rocblas-gfx1010-install 2>/dev/null", 180)

SMOKE = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    for(size_t i=0;i<(size_t)M*K;i++) hA[i]=((i%13)-6)*0.05f;
    for(size_t i=0;i<(size_t)K*N;i++) hB[i]=((i%7)-3)*0.07f;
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
"""
with open(os.path.join(HOME, "r1_rb_smoke.cpp"), "w") as f:
    f.write(SMOKE)

print("PROGRESS label=compile done=3 total=6 value=smoke-compile-vs-new-lib", flush=True)
crc, _ = run("cd ~ && /opt/rocm/bin/hipcc -O2 -o ~/r1_rb_smoke ~/r1_rb_smoke.cpp -I$HOME/rocblas-gfx1010-install/include -L$HOME/rocblas-gfx1010-install/lib -L/opt/rocm/lib -lrocblas -lamdhip64 2>&1 | head -10; echo COMPILE_RC=${PIPESTATUS[0]}; ls -la ~/r1_rb_smoke 2>/dev/null", 600)

print("PROGRESS label=armA done=4 total=6 value=sgemm-new-lib-hvd1", flush=True)
arc, aout = run("timeout 300 ~/r1_rb_smoke 2>&1 | tail -20", 360, env={"HIP_VISIBLE_DEVICES": "1", "LD_LIBRARY_PATH": HOME + "/rocblas-gfx1010-install/lib:/opt/rocm/lib"})

print("PROGRESS label=armB done=5 total=6 value=sgemm-stock-control", flush=True)
brc, bout = run("timeout 300 ~/r1_rb_smoke 2>&1 | tail -8", 360, env={"HIP_VISIBLE_DEVICES": "1", "LD_LIBRARY_PATH": "/opt/rocm/lib"})

print("PROGRESS label=dmesg done=6 total=6 value=dmesg-and-smi-check", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -6", 120)

def grab(out, key):
    import re
    m = re.findall(key + r"=([0-9.]+)", out)
    return float(m[-1]) if m else -1

print("R1S7 RESULTS " + json.dumps({"install_rc": irc, "compile_rc": crc, "armA_rc": arc, "armA_maxerr": grab(aout, "maxerr"), "armA_gflops": grab(aout, "GFLOPS"), "armB_rc": brc}), flush=True)
print("VERDICT R1-STEP7: install + inventory + smoke arms printed above (armA = from-source rocBLAS on gfx1010 under HVD=1; armB = stock control, expected missing-.dat abort).", flush=True)
