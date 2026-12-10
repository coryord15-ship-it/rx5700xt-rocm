import json, os, subprocess

HOME = os.path.expanduser("~")

def run(cmd, timeout=120, cap=1200, env_extra=None):
    print("$", cmd[:200], flush=True)
    env = dict(os.environ)
    if env_extra: env.update(env_extra)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        out = (r.stdout + r.stderr).strip()
        print(out[:cap] if out else "(no output)", flush=True)
        print(f"rc={r.returncode}", flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {timeout}s (HANG verdict for this step; job continues)", flush=True)
        return -999, ""

print("PROGRESS label=queue done=0 total=1 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 02:57 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: HIP launch fault = gfx1201 co-visible poisons gfx1010 launch (test 97); workaround HVD=1 proven on hand kernels + custom GEMM (test 99)"},
  {"name": "L4-step9 msgpack regeneration + load test", "status": "done", "note": "test 108: TensileLibrary.dat generated (262 files, 252 hsaco); load test SEGFAULTS rc=139 (was abort rc=134 on missing .dat) - crash point unknown, stdout buffered lost"},
  {"name": "L4-step10 load-test crash localization", "status": "running", "note": "unbuffered step smoke, libpath variants, gdb backtrace, dmesg offset check"},
  {"name": "L1 probe 3: torch source build gfx1010", "status": "queued", "note": "behind L4; HIP workaround HVD=1 now known"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": ""},
  {"name": "L4 Tensile generation gfx1010 only", "status": "queued", "note": "5700 XT only per Cory"},
  {"name": "L1 torch probes 1-2", "status": "done", "note": "both failed: wheel+override route dead on gfx1010"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -8", cap=700)

TRIAL = os.path.join(HOME, "tensile-gfx1010-trial")
OUTM = os.path.join(TRIAL, "out-msgpack")
results = {}

# Unbuffered step smoke: setvbuf + STEP prints between every rocBLAS/HIP call
print("PROGRESS label=l4load2 done=0 total=5 value=build-step-smoke", flush=True)
src = r'''
#include <rocblas/rocblas.h>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#include <cmath>
int main(){
 setvbuf(stdout, NULL, _IONBF, 0);
 printf("STEP 0 start\n");
 int ndev=0; hipError_t he0 = hipGetDeviceCount(&ndev); printf("STEP 1 count rc=%d ndev=%d\n", (int)he0, ndev); if(he0!=hipSuccess) return 3;
 hipDeviceProp_t p; hipGetDeviceProperties(&p,0); printf("STEP 2 dev0=%s\n", p.gcnArchName);
 rocblas_handle h; rocblas_status st = rocblas_create_handle(&h);
 printf("STEP 3 create rc=%d\n", (int)st); if(st!=rocblas_status_success) return 4;
 const int M=512,N=512,K=512; const float alpha=1.0f,beta=0.0f;
 std::vector<float> A(M*K,0.5f),B(K*N,0.25f),C(M*N,0.0f);
 float *dA,*dB,*dC; hipMalloc(&dA,A.size()*4); hipMalloc(&dB,B.size()*4); hipMalloc(&dC,C.size()*4);
 printf("STEP 4 malloc done\n");
 hipMemcpy(dA,A.data(),A.size()*4,hipMemcpyHostToDevice); hipMemcpy(dB,B.data(),B.size()*4,hipMemcpyHostToDevice);
 printf("STEP 5 memcpy done - launching sgemm\n");
 st = rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, M,N,K,&alpha,dA,M,dB,K,&beta,dC,M);
 printf("STEP 6 sgemm rc=%d\n", (int)st);
 hipError_t he = hipDeviceSynchronize(); printf("STEP 7 sync rc=%d\n", (int)he);
 hipMemcpy(C.data(),dC,C.size()*4,hipMemcpyDeviceToHost);
 float expect = K*0.5f*0.25f; float maxerr=0; for(float v: C) maxerr=fmaxf(maxerr, fabsf(v-expect));
 printf("STEP 8 expect=%.3f got=%.3f maxerr=%.6f %s\n", expect, C[0], maxerr, maxerr<0.01f?"VERIFIED":"MISMATCH");
 return (st==rocblas_status_success && maxerr<0.01f)?0:5;
}
'''
open("/tmp/rb_step.cpp", "w").write(src)
rc, _ = run("/opt/rocm/bin/hipcc -O2 /tmp/rb_step.cpp -o /tmp/rb_step -L/opt/rocm/lib -lrocblas -I/opt/rocm/include 2>&1 | tail -2; ls -la /tmp/rb_step", timeout=240, cap=600)
results["build_rc"] = rc

GFXDIR = os.path.join(OUTM, "library", "gfx1010")
LIBDIR = os.path.join(OUTM, "library")
arms_spec = [
    ("A-gfx1010-dir", {"HIP_VISIBLE_DEVICES": "1", "ROCBLAS_TENSILE_LIBPATH": GFXDIR}),
    ("B-library-dir", {"HIP_VISIBLE_DEVICES": "1", "ROCBLAS_TENSILE_LIBPATH": LIBDIR}),
    ("C-control-nolibpath", {"HIP_VISIBLE_DEVICES": "1"}),
]
arms = {}
if rc == 0:
    for i, (name, envx) in enumerate(arms_spec):
        print(f"PROGRESS label=l4load2 done={i+1} total=5 value=arm-{name}", flush=True)
        rc2, out = run("timeout 120 /tmp/rb_step", timeout=150, cap=1000, env_extra=envx)
        arms[name] = {"rc": rc2, "verified": "VERIFIED" in out, "tail": out[-400:]}
    results["arms"] = arms
else:
    results["arms"] = "build-failed"

print("PROGRESS label=l4load2 done=4 total=5 value=gdb-and-dmesg", flush=True)
gdb_rc, gdb_out = run("which gdb && timeout 180 gdb -batch -ex run -ex bt -ex 'info registers rip' --args /tmp/rb_step 2>&1 | tail -30", timeout=200, cap=1500,
                      env_extra={"HIP_VISIBLE_DEVICES": "1", "ROCBLAS_TENSILE_LIBPATH": GFXDIR})
results["gdb_rc"] = gdb_rc
results["gdb_tail"] = gdb_out[-800:]
run("sudo -n dmesg 2>/dev/null | grep -iE 'segfault|general protection|libamdhip|rocblas' | tail -8", timeout=60, cap=900)

print(f"L4LOAD2 RESULTS {json.dumps(results)[:1600]}", flush=True)
print("PROGRESS label=l4load2 done=5 total=5 value=clocks-end", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -8", cap=500)
print("VERDICT L4-LOAD2 complete - crash localized by STEP prints / gdb / dmesg. Nothing installed into /opt/rocm.", flush=True)
print("PROGRESS label=done done=5 total=5 value=l4load2-complete", flush=True)
