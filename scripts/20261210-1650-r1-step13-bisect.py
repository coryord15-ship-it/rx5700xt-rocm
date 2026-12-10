import subprocess, json, time, os

HOME = "/home/cory"
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1-step12", "label": "R1 step12 DONE (test 279): smoke head/setup/fill/call/reference identical to passing general; only diffs = pre-create HIP calls, malloc vs vector, post-verify timing section", "state": "done"},
    {"id": "R1", "label": "R1 step13 running: bisect pre-create HIP calls (smoke-minus-pre / general-plus-pre) + C-value probe", "state": "running"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: R1 step12 done/test 279, R1 step13 running", flush=True)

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
run("uname -r; python3 --version; cat /opt/rocm/.info/version 2>/dev/null; date; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -4", 120)

print("PROGRESS label=transform done=1 total=6 value=make-variants", flush=True)
transform = r'''
src = open("/home/cory/r1_rb_smoke.cpp").read().splitlines(True)
drop = ("hipGetDeviceCount", "hipGetDeviceProperties", "STEP1 count", "STEP2 dev0", "if(ndev<1)")
kept = [l for l in src if not any(d in l for d in drop)]
open("/home/cory/r1_smoke_nopre.cpp", "w").writelines(kept)
print("nopre lines:", len(kept))
g = open("/home/cory/r1_general.cpp").read()
pre = " hipGetDeviceCount(&nn); hipGetDeviceProperties(&pp, 0); printf(\"pre dev=%s\\n\", pp.gcnArchName);\n"
g = g.replace("int main(int argc, char** argv){\n", "int main(int argc, char** argv){\n int nn=0; hipDeviceProp_t pp;\n" + pre)
open("/home/cory/r1_general_pre.cpp", "w").write(g)
print("general_pre written:", len(g))
'''
run("python3 -c " + json.dumps(transform), 120)

print("PROGRESS label=probe done=2 total=6 value=write-c-probe", flush=True)
probe = r'''
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
int main(){
    setvbuf(stdout, NULL, _IONBF, 0);
    rocblas_handle h; rocblas_create_handle(&h);
    const int M=512,N=512,K=512;
    float *hA=(float*)malloc((size_t)M*K*4), *hB=(float*)malloc((size_t)K*N*4), *hC=(float*)malloc((size_t)M*N*4);
    for(size_t i=0;i<(size_t)M*K;i++) hA[i]=((i%13)-6)*0.05f;
    for(size_t i=0;i<(size_t)K*N;i++) hB[i]=((i%7)-3)*0.07f;
    float *dA,*dB,*dC;
    hipMalloc(&dA,(size_t)M*K*4); hipMalloc(&dB,(size_t)K*N*4); hipMalloc(&dC,(size_t)M*N*4);
    hipMemcpy(dA,hA,(size_t)M*K*4,hipMemcpyHostToDevice); hipMemcpy(dB,hB,(size_t)K*N*4,hipMemcpyHostToDevice);
    float alpha=1.0f, beta=0.0f;
    rocblas_status st = rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, M, N, K, &alpha, dA, M, dB, K, &beta, dC, M);
    printf("probe sgemm rc=%d sync=%d\n", (int)st, (int)hipDeviceSynchronize());
    hipMemcpy(hC,dC,(size_t)M*N*4,hipMemcpyDeviceToHost);
    int idx[6][2] = {{0,0},{1,0},{0,1},{2,3},{511,511},{100,200}};
    for(int t=0;t<6;t++){
        int i=idx[t][0], j=idx[t][1];
        double s=0; for(int k=0;k<K;k++) s += (double)hA[i+k*M]*hB[k+j*K];
        printf("C[%d,%d] got=%.6f expect=%.6f\n", i, j, hC[i+j*M], s);
    }
    double mx=0; long bad=0;
    for(int j=0;j<N;j++) for(int i=0;i<M;i++){
        double s=0; for(int k=0;k<K;k++) s += (double)hA[i+k*M]*hB[k+j*K];
        double e=fabs(s-hC[i+j*M]); if(e>mx)mx=e; if(e>1e-2)bad++;
    }
    printf("PROBE maxerr=%g bad=%ld\n", mx, bad);
    return bad==0?0:5;
}
'''
run("cat > ~/r1_probe.cpp << 'EOF'\n" + probe + "EOF\nwc -l ~/r1_probe.cpp", 120)

CC = "/opt/rocm/bin/hipcc -O2 -I$HOME/rocblas-gfx1010-install/include -L$HOME/rocblas-gfx1010-install/lib -L/opt/rocm/lib -lrocblas -lamdhip64"
print("PROGRESS label=build done=3 total=6 value=compile-variants", flush=True)
run("cd ~ && %s -o ~/r1_smoke_nopre ~/r1_smoke_nopre.cpp > ~/s13-nopre-compile.log 2>&1; echo NOPRE_COMPILE_RC=$?; %s -o ~/r1_general_pre ~/r1_general_pre.cpp > ~/s13-genpre-compile.log 2>&1; echo GENPRE_COMPILE_RC=$?; %s -o ~/r1_probe ~/r1_probe.cpp > ~/s13-probe-compile.log 2>&1; echo PROBE_COMPILE_RC=$?; ls -la ~/r1_smoke_nopre ~/r1_general_pre ~/r1_probe 2>/dev/null" % (CC, CC, CC), 600)

print("PROGRESS label=runs done=4 total=6 value=bisect-runs", flush=True)
run("timeout 300 ~/r1_smoke_nopre > ~/s13-nopre.log 2>&1; echo NOPRE_RC=$?; grep -E 'VERIFY|SMOKE_DONE|STEP' ~/s13-nopre.log", 360, env=ENV)
run("timeout 120 ~/r1_general_pre 512; echo GENPRE512_RC=$?", 180, env=ENV)
run("timeout 300 ~/r1_probe; echo PROBE_RC=$?", 360, env=ENV)

print("PROGRESS label=dmesg done=5 total=6 value=dmesg-check", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", 120)
print("VERDICT R1-STEP13: nopre-smoke / general+pre / probe results printed above; the arm that flips names the defect.", flush=True)
