import subprocess, json, time, os

HOME = "/home/cory"
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1-step9", "label": "R1 step9 DONE (test 276): identity/ones GEMM diag EXACT at 4/64/512 on from-source rocBLAS; general-pattern smoke still all wrong; libpath arms no change", "state": "done"},
    {"id": "R1", "label": "R1 step10 running: fresh smoke recompile (diag compile line) + dense general-pattern diag at 4/64/512 with CPU reference", "state": "running"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: R1 step9 done/test 276, R1 step10 running", flush=True)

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
ENV = {"HIP_VISIBLE_DEVICES": "1", "LD_LIBRARY_PATH": NEWLIB}

print("PROGRESS label=env done=0 total=5 value=header", flush=True)
run("uname -r; python3 --version; cat /opt/rocm/.info/version 2>/dev/null; date; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -6", 120)

print("PROGRESS label=freshsmoke done=1 total=5 value=recompile-smoke-diag-style-and-run", flush=True)
run("cd ~ && /opt/rocm/bin/hipcc -O2 -o ~/r1_rb_smoke2 ~/r1_rb_smoke.cpp -I$HOME/rocblas-gfx1010-install/include -L$HOME/rocblas-gfx1010-install/lib -L/opt/rocm/lib -lrocblas -lamdhip64 > ~/r1-smoke2-compile.log 2>&1; echo SMOKE2_COMPILE_RC=$?; ls -la ~/r1_rb_smoke2 2>/dev/null; ldd ~/r1_rb_smoke2 2>/dev/null | grep -i rocblas", 600)
run("timeout 300 ~/r1_rb_smoke2 > ~/r1-smoke2.log 2>&1; echo SMOKE2_RC=$?; grep -E 'STEP|VERIFY|TIMING|SMOKE_DONE' ~/r1-smoke2.log", 360, env=ENV)
run("ldd ~/r1_rb_smoke 2>/dev/null | grep -i rocblas; echo ---diag---; ldd ~/r1_diag 2>/dev/null | grep -i rocblas", 120, env=ENV)

print("PROGRESS label=generaldiag done=2 total=5 value=dense-pattern-diag-build", flush=True)
gen = r'''
#include <rocblas/rocblas.h>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
int main(int argc, char** argv){
 int N = argc>1?atoi(argv[1]):64;
 rocblas_handle h; rocblas_create_handle(&h);
 std::vector<float> A(N*N), B(N*N), C(N*N,0);
 // smoke's exact patterns, buffer order (column-major storage)
 for(int i=0;i<N*N;i++) A[i]=((i%13)-6)*0.05f;
 for(int i=0;i<N*N;i++) B[i]=((i%7)-3)*0.07f;
 float *dA,*dB,*dC; hipMalloc(&dA,N*N*4); hipMalloc(&dB,N*N*4); hipMalloc(&dC,N*N*4);
 hipMemcpy(dA,A.data(),N*N*4,hipMemcpyHostToDevice); hipMemcpy(dB,B.data(),N*N*4,hipMemcpyHostToDevice);
 float alpha=1, beta=0;
 rocblas_status st = rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, N,N,N, &alpha, dA,N, dB,N, &beta, dC,N);
 printf("sgemm st=%d sync=%d\n",(int)st,(int)hipDeviceSynchronize());
 hipMemcpy(C.data(),dC,N*N*4,hipMemcpyDeviceToHost);
 double mx=0; long bad=0;
 for(int j=0;j<N;j++) for(int i=0;i<N;i++){
   double s=0; for(int k=0;k<N;k++) s += (double)A[i+k*N]*B[k+j*N];
   double d=fabs(s-C[i+j*N]); if(d>mx)mx=d; if(d>1e-2)bad++;
 }
 printf("GENERAL N=%d maxerr=%g bad=%ld firstC=%g expect0=%g\n",N,mx,bad,C[0], [&]{ double s=0; for(int k=0;k<N;k++) s+=(double)A[k*N]*B[k]; return s; }());
 return bad==0?0:5;
}
'''
with open(HOME + "/r1_general.cpp", "w") as f:
    f.write(gen)
run("cd ~ && /opt/rocm/bin/hipcc -O2 -o ~/r1_general ~/r1_general.cpp -I$HOME/rocblas-gfx1010-install/include -L$HOME/rocblas-gfx1010-install/lib -L/opt/rocm/lib -lrocblas -lamdhip64 > ~/r1-general-compile.log 2>&1; echo GEN_COMPILE_RC=$?; ls -la ~/r1_general 2>/dev/null", 600)

print("PROGRESS label=generalrun done=3 total=5 value=dense-pattern-diag-runs", flush=True)
for n in ("4", "64", "512"):
    run("timeout 120 ~/r1_general %s; echo GEN%s_RC=$?" % (n, n), 180, env=ENV)

print("PROGRESS label=dmesg done=4 total=5 value=dmesg-and-smi-check", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -6", 120)
print("VERDICT R1-STEP10: fresh-smoke and dense-general-diag results printed above.", flush=True)
