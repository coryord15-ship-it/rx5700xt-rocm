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
q = {"updated": "2026-12-10 03:09 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: HIP launch fault = gfx1201 co-visible poisons gfx1010 launch (test 97); workaround HVD=1 proven on hand kernels + custom GEMM (test 99)"},
  {"name": "L4-step13 fatbin + generated GetFunction", "status": "done", "note": "test 112: rocBLAS HIP log again shows hipLaunchKernel -> hip_fatbin 'No compatible code objects found for gfx1010:xnack-' -> segfault (512, XNACK=1, 64 arms all rc=139, same dmesg offset in libamdhip64); generated .co module loads but GetFunction on the _preloaded symbol rc=500 not found"},
  {"name": "L4-step14 GetFunction both symbols + custom tiled SGEMM", "status": "running", "note": "try base + _preloaded Cijk symbols via hipModuleGetFunction; then pivot proof: hand tiled shared-memory SGEMM verified + timed on gfx1010 under HVD=1 (custom-kernel library path, test 99 follow-up)"},
  {"name": "L1 probe 3: torch source build gfx1010", "status": "queued", "note": "behind L4; HIP workaround HVD=1 now known"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": ""},
  {"name": "L4 Tensile generation gfx1010 only", "status": "queued", "note": "5700 XT only per Cory; rocBLAS route fatbin-walled (tests 110-112), custom-kernel route is the pivot"},
  {"name": "L1 torch probes 1-2", "status": "done", "note": "both failed: wheel+override route dead on gfx1010"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -8", cap=700)

TRIAL = os.path.join(HOME, "tensile-gfx1010-trial")
LIBPATH = os.path.join(TRIAL, "out-msgpack", "library", "gfx1010")
results = {}
HVD1 = {"HIP_VISIBLE_DEVICES": "1"}

# --- Arm A: GetFunction on BOTH symbol variants of a generated .co
print("PROGRESS label=l4s14 done=1 total=4 value=getfunction-both-symbols", flush=True)
loader = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
int main(int argc, char** argv){
 setvbuf(stdout, NULL, _IONBF, 0);
 printf("LSTEP 0 start func=%.60s...\n", argv[2]);
 int ndev=0; hipError_t e = hipGetDeviceCount(&ndev); printf("LSTEP 1 count rc=%d ndev=%d\n", (int)e, ndev);
 e = hipSetDevice(0); printf("LSTEP 2 setdevice rc=%d\n", (int)e);
 hipModule_t mod = nullptr;
 e = hipModuleLoad(&mod, argv[1]); printf("LSTEP 3 moduleload rc=%d err=%s\n", (int)e, hipGetErrorString(e));
 if(e != hipSuccess) return 5;
 hipFunction_t fn = nullptr;
 e = hipModuleGetFunction(&fn, mod, argv[2]); printf("LSTEP 4 getfunction rc=%d fn=%p err=%s\n", (int)e, (void*)fn, hipGetErrorString(e));
 if(e != hipSuccess){ printf("GETFUNCTION FAILED\n"); return 6; }
 printf("MODULE GETFUNCTION OK\n");
 return 0;
}
'''
open("/tmp/modload2.cpp", "w").write(loader)
rc_l, _ = run("/opt/rocm/bin/hipcc -O2 /tmp/modload2.cpp -o /tmp/modload2 2>&1 | tail -2; ls -la /tmp/modload2", timeout=240, cap=400)
results["loader_build_rc"] = rc_l
rc_ls, out_ls = run(f"ls '{LIBPATH}'/*.co 2>/dev/null | head -1", cap=300)
co = out_ls.splitlines()[0].strip() if out_ls.splitlines() else ""
results["generated_co"] = co.split("/")[-1][:80] if co else ""
gf = {}
if co and rc_l == 0:
    rc_s, out_s = run(f"strings '{co}' 2>/dev/null | grep -o 'Cijk_[A-Za-z0-9_]*' | sort -u", cap=1000)
    cands = []
    for tok in out_s.split():
        t = tok.strip()
        if t.startswith("Cijk") and t not in cands:
            cands.append(t)
    results["symbols_found"] = [c[:60] for c in cands][:6]
    # try the base symbol (no _preloaded) first, then the _preloaded variant
    ordered = sorted(cands, key=lambda s: (s.endswith("_preloaded"), len(s)))
    for sym in ordered[:2]:
        rc_g, out_g = run(f"timeout 120 /tmp/modload2 '{co}' '{sym}'", timeout=150, cap=600, env_extra=HVD1)
        gf[sym[-20:]] = {"rc": rc_g, "ok": "MODULE GETFUNCTION OK" in out_g}
results["getfunction"] = gf

# --- Arm B: custom TILED SGEMM (shared-memory 16x16 tile) on gfx1010 under HVD=1
print("PROGRESS label=l4s14 done=2 total=4 value=custom-tiled-sgemm", flush=True)
gemm = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#define TS 16
__global__ void sgemm_tiled(const float* A, const float* B, float* C, int N){
 __shared__ float As[TS][TS];
 __shared__ float Bs[TS][TS];
 int row = blockIdx.y*TS + threadIdx.y;
 int col = blockIdx.x*TS + threadIdx.x;
 float acc = 0.0f;
 for(int t=0; t<N/TS; t++){
   As[threadIdx.y][threadIdx.x] = A[row*N + t*TS + threadIdx.x];
   Bs[threadIdx.y][threadIdx.x] = B[(t*TS+threadIdx.y)*N + col];
   __syncthreads();
   for(int k=0;k<TS;k++) acc += As[threadIdx.y][k]*Bs[k][threadIdx.x];
   __syncthreads();
 }
 C[row*N+col] = acc;
}
int main(int argc, char** argv){
 setvbuf(stdout, NULL, _IONBF, 0);
 int N = argc>1?atoi(argv[1]):512;
 int REPS = argc>2?atoi(argv[2]):20;
 printf("GEMM start N=%d reps=%d\n", N, REPS);
 hipDeviceProp_t p; hipGetDeviceProperties(&p,0); printf("dev0=%s\n", p.gcnArchName);
 std::vector<float> ha((size_t)N*N), hb((size_t)N*N), hc((size_t)N*N);
 for(size_t i=0;i<ha.size();i++){ ha[i]= (float)((i*7)%13)*0.01f; hb[i]= (float)((i*5)%11)*0.02f; }
 float *da,*db,*dc;
 hipMalloc(&da, ha.size()*4); hipMalloc(&db, hb.size()*4); hipMalloc(&dc, hc.size()*4);
 hipMemcpy(da, ha.data(), ha.size()*4, hipMemcpyHostToDevice);
 hipMemcpy(db, hb.data(), hb.size()*4, hipMemcpyHostToDevice);
 dim3 grid(N/TS, N/TS), blk(TS, TS);
 sgemm_tiled<<<grid, blk>>>(da, db, dc, N);
 hipError_t e = hipDeviceSynchronize(); printf("launch+sync rc=%d\n", (int)e);
 hipMemcpy(hc.data(), dc, hc.size()*4, hipMemcpyDeviceToHost);
 double maxerr=0; long bad=0;
 for(int i=0;i<N;i++) for(int j=0;j<N;j++){
   double want=0; for(int k=0;k<N;k++) want += (double)ha[(size_t)i*N+k]*hb[(size_t)k*N+j];
   double err = fabs(want - hc[(size_t)i*N+j]); if(err>maxerr) maxerr=err; if(err>1e-2) bad++;
 }
 printf("verify maxerr=%f bad=%ld\n%s\n", maxerr, bad, bad==0?"VERIFIED":"WRONG");
 hipEvent_t s0,s1; hipEventCreate(&s0); hipEventCreate(&s1);
 hipEventRecord(s0);
 for(int r=0;r<REPS;r++) sgemm_tiled<<<grid, blk>>>(da, db, dc, N);
 hipEventRecord(s1); hipEventSynchronize(s1);
 float ms=0; hipEventElapsedTime(&ms, s0, s1);
 double gflops = 2.0*N*N*N*REPS/(ms/1000.0)/1e9;
 printf("timing %d x %d^3 in %.3f s = %.1f GFLOPS\n", REPS, N, ms/1000.0, gflops);
 return bad==0?0:7;
}
'''
open("/tmp/tiled_gemm.cpp", "w").write(gemm)
rc_b, _ = run("/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1010 /tmp/tiled_gemm.cpp -o /tmp/tiled_gemm 2>&1 | tail -2; ls -la /tmp/tiled_gemm", timeout=240, cap=400)
results["gemm_build_rc"] = rc_b
if rc_b == 0:
    rc_v, out_v = run("timeout 300 /tmp/tiled_gemm 256 5", timeout=330, cap=800, env_extra=HVD1)
    results["tiled_256"] = {"rc": rc_v, "verified": "VERIFIED" in out_v, "tail": out_v[-300:]}
    rc_t, out_t = run("timeout 300 /tmp/tiled_gemm 512 20", timeout=330, cap=800, env_extra=HVD1)
    results["tiled_512"] = {"rc": rc_t, "verified": "VERIFIED" in out_t, "tail": out_t[-300:]}

print("PROGRESS label=l4s14 done=3 total=4 value=dmesg-check", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -iE 'tiled_gemm|general protection' | tail -3", cap=600)
print(f"L4S14 RESULTS {json.dumps(results)[:1400]}", flush=True)
print("PROGRESS label=l4s14 done=4 total=4 value=clocks-end", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -8", cap=500)
print("VERDICT L4-S14 complete - GetFunction both-symbol arms + custom tiled SGEMM recorded. Nothing installed into /opt/rocm.", flush=True)
print("PROGRESS label=done done=4 total=4 value=l4s14-complete", flush=True)
