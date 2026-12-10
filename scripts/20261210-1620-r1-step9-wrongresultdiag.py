import subprocess, json, time, os

HOME = "/home/cory"
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1-step8", "label": "R1 step8 DONE (test 275): from-source rocBLAS SGEMM launches on gfx1010 at 4597.7 GFLOPS but VERIFY all bad (maxerr 1.57e32); stock control rc=134 as expected", "state": "done"},
    {"id": "R1", "label": "R1 step9 running: wrong-result diagnosis - Tensile inventory, smoke source read, rocBLAS logging arm, identity/ones GEMM diag at 4/64/512, explicit ROCBLAS_TENSILE_LIBPATH arms", "state": "running"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: R1 step8 done/test 275, R1 step9 running", flush=True)

def run(cmd, timeout=300, tail=3500, env=None):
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

NEWLIB = HOME + "/rocblas-gfx1010-install/lib:/opt/rocm/lib"

print("PROGRESS label=env done=0 total=6 value=header", flush=True)
run("uname -r; python3 --version; cat /opt/rocm/.info/version 2>/dev/null; date; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -6", 120)

print("PROGRESS label=inventory done=1 total=6 value=tensile-files-and-smoke-source", flush=True)
run("ls ~/rocblas-gfx1010-install/lib/rocblas/library/ ; echo ---GFX1010---; ls ~/rocblas-gfx1010-install/lib/rocblas/library/gfx1010/ | head -40; ls ~/rocblas-gfx1010-install/lib/rocblas/library/gfx1010/ | wc -l; echo ---SMOKE-SRC---; cat ~/r1_rb_smoke.cpp", 120)

print("PROGRESS label=logarm done=2 total=6 value=rocblas-logging-rerun", flush=True)
run("timeout 300 ~/r1_rb_smoke > ~/r1-logarm.log 2>&1; echo LOGARM_RC=$?; head -c 2500 ~/r1-logarm.log; echo ...TAIL...; tail -c 1200 ~/r1-logarm.log", 360, env={"HIP_VISIBLE_DEVICES": "1", "LD_LIBRARY_PATH": NEWLIB, "ROCBLAS_LOG_TRACE": "1", "ROCBLAS_LOG_PROFILE": "1", "ROCBLAS_LOG_BENCH": "1"})

print("PROGRESS label=diag done=3 total=6 value=identity-ones-gemm-diag", flush=True)
diag = r'''
#include <rocblas/rocblas.h>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
int main(int argc, char** argv){
 int N = argc>1?atoi(argv[1]):64;
 rocblas_handle h; rocblas_create_handle(&h);
 std::vector<float> A(N*N,0), B(N*N), C(N*N,0), E(N*N);
 for(int i=0;i<N;i++) A[i*N+i]=1.0f;
 for(int i=0;i<N*N;i++){ B[i]= (i%7)*0.25f - 0.5f; }
 float *dA,*dB,*dC; hipMalloc(&dA,N*N*4); hipMalloc(&dB,N*N*4); hipMalloc(&dC,N*N*4);
 hipMemcpy(dA,A.data(),N*N*4,hipMemcpyHostToDevice); hipMemcpy(dB,B.data(),N*N*4,hipMemcpyHostToDevice);
 float alpha=1, beta=0;
 // column-major: A stored col-major; A=I symmetric, B col-major data = same buffer; C = A*B should equal B elementwise as buffers
 rocblas_status st = rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, N,N,N, &alpha, dA,N, dB,N, &beta, dC,N);
 printf("sgemm st=%d sync=%d\n",(int)st,(int)hipDeviceSynchronize());
 hipMemcpy(C.data(),dC,N*N*4,hipMemcpyDeviceToHost);
 double mx=0; int bad=0; for(int i=0;i<N*N;i++){ double d=fabs((double)C[i]-B[i]); if(d>mx)mx=d; if(d>1e-3)bad++; }
 printf("IDENT N=%d maxerr=%g bad=%d firstC=%g firstB=%g\n",N,mx,bad,C[0],B[0]);
 // ones: A all 1, B all 1, K=N => C all N
 for(int i=0;i<N*N;i++){ A[i]=1; B[i]=1; }
 hipMemcpy(dA,A.data(),N*N*4,hipMemcpyHostToDevice); hipMemcpy(dB,B.data(),N*N*4,hipMemcpyHostToDevice);
 st = rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, N,N,N, &alpha, dA,N, dB,N, &beta, dC,N);
 printf("sgemm2 st=%d sync=%d\n",(int)st,(int)hipDeviceSynchronize());
 hipMemcpy(C.data(),dC,N*N*4,hipMemcpyDeviceToHost);
 mx=0; bad=0; for(int i=0;i<N*N;i++){ double d=fabs((double)C[i]-N); if(d>mx)mx=d; if(d>1e-2)bad++; }
 printf("ONES N=%d maxerr=%g bad=%d firstC=%g expect=%d\n",N,mx,bad,C[0],N);
 return 0;
}
'''
with open(HOME + "/r1_diag.cpp", "w") as f:
    f.write(diag)
run("cd ~ && /opt/rocm/bin/hipcc -O2 -o ~/r1_diag ~/r1_diag.cpp -I$HOME/rocblas-gfx1010-install/include -L$HOME/rocblas-gfx1010-install/lib -L/opt/rocm/lib -lrocblas -lamdhip64 > ~/r1-diag-compile.log 2>&1; echo DIAG_COMPILE_RC=$?; tail -5 ~/r1-diag-compile.log; ls -la ~/r1_diag 2>/dev/null", 600)
for n in ("4", "64", "512"):
    run("timeout 120 ~/r1_diag %s; echo DIAG%s_RC=$?" % (n, n), 180, env={"HIP_VISIBLE_DEVICES": "1", "LD_LIBRARY_PATH": NEWLIB})

print("PROGRESS label=libpath done=4 total=6 value=explicit-tensile-libpath-arms", flush=True)
run("timeout 300 ~/r1_rb_smoke > ~/r1-lp1.log 2>&1; echo LP1_RC=$?; grep -E 'VERIFY|SMOKE_DONE|STEP6|STEP7' ~/r1-lp1.log", 360, env={"HIP_VISIBLE_DEVICES": "1", "LD_LIBRARY_PATH": NEWLIB, "ROCBLAS_TENSILE_LIBPATH": HOME + "/rocblas-gfx1010-install/lib/rocblas/library"})
run("timeout 300 ~/r1_rb_smoke > ~/r1-lp2.log 2>&1; echo LP2_RC=$?; grep -E 'VERIFY|SMOKE_DONE|STEP6|STEP7' ~/r1-lp2.log", 360, env={"HIP_VISIBLE_DEVICES": "1", "LD_LIBRARY_PATH": NEWLIB, "ROCBLAS_TENSILE_LIBPATH": HOME + "/rocblas-gfx1010-install/lib/rocblas/library/gfx1010"})

print("PROGRESS label=dmesg done=5 total=6 value=dmesg-and-smi-check", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -6", 120)
print("VERDICT R1-STEP9: diagnosis arms printed above (inventory/source, logging rerun, identity/ones diag at 4/64/512, explicit libpath arms).", flush=True)
