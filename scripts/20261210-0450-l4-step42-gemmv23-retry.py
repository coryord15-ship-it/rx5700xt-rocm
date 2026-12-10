import json, os, subprocess

HOME = os.path.expanduser("~")

def run(cmd, timeout=120, cap=3000, env_extra=None):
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

print("PROGRESS label=queue done=0 total=6 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 04:50 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: HIP launch fault = gfx1201 co-visible poisons gfx1010 launch (test 97); workaround HVD=1 proven on hand kernels + custom GEMM"},
  {"name": "L4-step41 GEMM v23 k24 at 6144", "status": "failed", "note": "test 140: KILLED-STALL - no output for 600s during the run phase; full O(N^3) CPU verify at 6144 + captured subprocess output starved the watchdog; NO results, catalog unchanged"},
  {"name": "L4-step42 GEMM v23 retry: canary + sampled verify + per-size subprocesses", "status": "running", "note": "canary first (hang-prevention after a stall-kill); sampled verification (256 elements, O(N) each) instead of full O(N^3); each size its own timed subprocess so output flows"},
  {"name": "L1 probe 3: torch source build gfx1010", "status": "queued", "note": "behind L4; HIP workaround HVD=1 now known"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": ""},
  {"name": "L4 Tensile generation gfx1010 only", "status": "queued", "note": "5700 XT only per Cory; rocBLAS route fatbin-walled (test 112), custom-kernel route is the live pivot"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=900)

results = {}
HVD1 = {"HIP_VISIBLE_DEVICES": "1"}

# --- CANARY (hang-prevention (d): first job after a stall-kill) ---
print("PROGRESS label=l4s42 done=1 total=6 value=canary", flush=True)
canary_src = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
__global__ void k(float* x){ x[threadIdx.x] += 1.0f; }
int main(){
 setvbuf(stdout, NULL, _IONBF, 0);
 float *d; hipMalloc(&d, 256*4);
 float h[256] = {0};
 hipMemcpy(d, h, 256*4, hipMemcpyHostToDevice);
 k<<<1,256>>>(d);
 hipError_t e = hipDeviceSynchronize();
 printf("canary launch rc=%d\n", (int)e);
 hipMemcpy(h, d, 256*4, hipMemcpyDeviceToHost);
 printf("canary verify h[7]=%.1f %s\n", h[7], (h[7]==1.0f && e==0) ? "CANARY PASS" : "CANARY FAIL");
 hipFree(d);
 return (h[7]==1.0f && e==0) ? 0 : 1;
}
'''
open("/tmp/canary42.cpp", "w").write(canary_src)
rc_c, out_c = run("/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1010 /tmp/canary42.cpp -o /tmp/canary42 2>&1 | tail -2; ls -la /tmp/canary42", timeout=180, cap=800)
results["canary_build_rc"] = rc_c
canary_ok = False
if os.path.exists("/tmp/canary42"):
    rc_r, out_r = run("timeout 60 /tmp/canary42", timeout=90, cap=800, env_extra=HVD1)
    results["canary_run_rc"] = rc_r
    canary_ok = ("CANARY PASS" in out_r)
results["canary_pass"] = canary_ok
print("CANARY:", "PASS" if canary_ok else "FAIL", flush=True)

if not canary_ok:
    print("VERDICT L4-S42 CANARY FAIL - stopped before any GEMM work (escalation ladder applies). Step41 (test 140) was killed-stall with no results.", flush=True)
    print("PROGRESS label=done done=6 total=6 value=canary-fail", flush=True)
else:
    print("PROGRESS label=l4s42 done=2 total=6 value=build-gemm-v23-retry", flush=True)
    src = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <vector>
template<int TK>
__global__ void sgemm_padA(const float* A, const float* B, float* C, int N){
 __shared__ float As[128][TK+1];
 __shared__ float Bs[TK][128];
 int tx = threadIdx.x, ty = threadIdx.y;
 int bx = blockIdx.x*128, by = blockIdx.y*128;
 int tid = ty*16 + tx;
 float acc[8][8];
 #pragma unroll
 for(int i=0;i<8;i++) for(int j=0;j<8;j++) acc[i][j]=0.0f;
 for(int t=0; t<N/TK; t++){
   for(int idx=tid*4; idx<128*TK; idx+=1024){
     int arow = idx / TK, acol = idx - arow*TK;
     float4 av = *reinterpret_cast<const float4*>(&A[(by+arow)*N + t*TK + acol]);
     As[arow][acol] = av.x; As[arow][acol+1] = av.y; As[arow][acol+2] = av.z; As[arow][acol+3] = av.w;
     int brow = idx >> 7, bcol = idx & 127;
     float4 bv = *reinterpret_cast<const float4*>(&B[(t*TK+brow)*N + bx + bcol]);
     Bs[brow][bcol] = bv.x; Bs[brow][bcol+1] = bv.y; Bs[brow][bcol+2] = bv.z; Bs[brow][bcol+3] = bv.w;
   }
   __syncthreads();
   #pragma unroll
   for(int k=0;k<TK;k++){
     float a[8], b[8];
     #pragma unroll
     for(int i=0;i<8;i++) a[i] = As[ty*8+i][k];
     #pragma unroll
     for(int j=0;j<8;j++) b[j] = Bs[k][tx*8+j];
     #pragma unroll
     for(int i=0;i<8;i++) for(int j=0;j<8;j++) acc[i][j] += a[i]*b[j];
   }
   __syncthreads();
 }
 #pragma unroll
 for(int dy=0;dy<8;dy++) for(int dx=0;dx<8;dx++)
   C[(by+ty*8+dy)*N + bx+tx*8+dx] = acc[dy][dx];
}
template<int TK>
static double bench(int which, int N, int REPS){
 std::vector<float> ha((size_t)N*N), hb((size_t)N*N), hc((size_t)N*N);
 for(size_t i=0;i<ha.size();i++){ ha[i]=(float)((i*7)%13)*0.01f; hb[i]=(float)((i*5)%11)*0.02f; }
 float *da,*db,*dc;
 hipMalloc(&da, ha.size()*4); hipMalloc(&db, hb.size()*4); hipMalloc(&dc, hc.size()*4);
 hipMemcpy(da, ha.data(), ha.size()*4, hipMemcpyHostToDevice);
 hipMemcpy(db, hb.data(), hb.size()*4, hipMemcpyHostToDevice);
 auto launch = [&](){
   dim3 g(N/128,N/128), b(16,16);
   sgemm_padA<TK><<<g,b>>>(da,db,dc,N);
 };
 launch();
 hipError_t e = hipDeviceSynchronize();
 printf("K%d N=%d launch rc=%d\n", which, N, (int)e);
 if(e!=0){ hipFree(da); hipFree(db); hipFree(dc); return -2; }
 hipMemcpy(hc.data(), dc, hc.size()*4, hipMemcpyDeviceToHost);
 // SAMPLED verification: 256 pseudo-random elements, each recomputed O(N) on CPU.
 // (Full O(N^3) CPU verify at N=6144 is what starved step41's watchdog.)
 double maxerr=0; long bad=0; const int SAMP=256;
 unsigned long long rng = 88172645463325252ULL + (unsigned long long)N;
 for(int s=0;s<SAMP;s++){
   rng ^= rng<<13; rng ^= rng>>7; rng ^= rng<<17;
   int i = (int)(rng % (unsigned)N);
   rng ^= rng<<13; rng ^= rng>>7; rng ^= rng<<17;
   int j = (int)(rng % (unsigned)N);
   double want=0; for(int k=0;k<N;k++) want += (double)ha[(size_t)i*N+k]*hb[(size_t)k*N+j];
   double err=fabs(want-hc[(size_t)i*N+j]); if(err>maxerr)maxerr=err; if(err>1e-2)bad++;
 }
 printf("K%d N=%d verify-sampled(%d) maxerr=%f bad=%ld %s\n", which, N, SAMP, maxerr, bad, bad==0?"VERIFIED":"WRONG");
 if(bad){ hipFree(da); hipFree(db); hipFree(dc); return -1; }
 for(int r=0;r<10;r++) launch();
 hipDeviceSynchronize();
 double gfs[3];
 for(int round=0; round<3; round++){
   hipEvent_t s0,s1; hipEventCreate(&s0); hipEventCreate(&s1);
   hipEventRecord(s0);
   for(int r=0;r<REPS;r++) launch();
   hipEventRecord(s1); hipEventSynchronize(s1);
   float ms=0; hipEventElapsedTime(&ms, s0, s1);
   gfs[round] = 2.0*(double)N*N*N*REPS/(ms/1000.0)/1e9;
   printf("K%d N=%d round%d %d reps %.3f s = %.1f GFLOPS\n", which, N, round, REPS, ms/1000.0, gfs[round]);
   hipEventDestroy(s0); hipEventDestroy(s1);
 }
 std::sort(gfs, gfs+3);
 printf("K%d N=%d MEDIAN %.1f GFLOPS\n", which, N, gfs[1]);
 hipFree(da); hipFree(db); hipFree(dc);
 return gfs[1];
}
int main(int argc, char** argv){
 setvbuf(stdout, NULL, _IONBF, 0);
 hipDeviceProp_t p; hipGetDeviceProperties(&p,0); printf("dev0=%s\n", p.gcnArchName);
 int which = atoi(argv[1]); int N = atoi(argv[2]); int REPS = atoi(argv[3]);
 double g = (which==16) ? bench<16>(0,N,REPS) : bench<24>(1,N,REPS);
 printf("RESULT w128k%dpadA_%d_long %.1f\n", which, N, g);
 return g > 0 ? 0 : 1;
}
'''
    open("/tmp/gemm_v27.cpp", "w").write(src)
    rc_b, out_b = run("/opt/rocm/bin/hipcc -O3 --offload-arch=gfx1010 /tmp/gemm_v27.cpp -o /tmp/gemm_v27 > ~/gemm_v27_build.log 2>&1; echo BUILD_RC=$?; grep -n 'error' ~/gemm_v27_build.log | head -10; ls -la /tmp/gemm_v27 2>&1", timeout=240, cap=1200)
    results["build_rc"] = rc_b
    results["build_ok"] = ("BUILD_RC=0" in out_b)

    all_out = ""
    if results["build_ok"]:
        arms = [("k16-4096", "timeout 300 /tmp/gemm_v27 16 4096 4"),
                ("k16-6144", "timeout 300 /tmp/gemm_v27 16 6144 2"),
                ("k24-6144", "timeout 300 /tmp/gemm_v27 24 6144 2")]
        step = 3
        for label, cmd in arms:
            print(f"PROGRESS label=l4s42 done={step} total=6 value=run-{label}", flush=True)
            rc_r, out_r = run(cmd, timeout=330, cap=1600, env_extra=HVD1)
            results[f"run_{label}_rc"] = rc_r
            all_out += out_r + "\n"
            step += 1
        cdir = os.path.join(HOME, "custom-gemm-catalog")
        os.makedirs(cdir, exist_ok=True)
        cpath = os.path.join(cdir, "sgemm-catalog.json")
        cat = {"arch": "gfx1010", "device": "RX 5700 XT", "env": "HIP_VISIBLE_DEVICES=1, ROCm 7.2.4", "entries": []}
        if os.path.exists(cpath):
            try:
                old = json.load(open(cpath))
                cat["entries"] = old.get("entries", [])
                cat.setdefault("verify", []).extend(old.get("verify", []))
            except Exception as ex:
                print("old catalog unreadable:", ex, flush=True)
        for line in all_out.splitlines():
            if line.startswith("RESULT"):
                parts = line.split()
                try: cat["entries"].append({"kernel": parts[1], "gflops": float(parts[2])})
                except Exception: pass
            if "VERIFIED" in line or "WRONG" in line:
                cat.setdefault("verify", []).append(line[:120])
        with open(cpath, "w") as f:
            json.dump(cat, f, indent=1)
        results["catalog_entries"] = len(cat["entries"])
        print("catalog written:", cpath, flush=True)

    print("PROGRESS label=l4s42 done=5 total=6 value=dmesg-check", flush=True)
    run("sudo -n dmesg 2>/dev/null | grep -iE 'gemm_v27|canary42|general protection' | tail -3", cap=600)
    print(f"L4S42 RESULTS {json.dumps(results)[:700]}", flush=True)
    run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=700)
    print("VERDICT L4-S42 complete - GEMM v23 retry: step41 (test 140) died to the stall watchdog because its captured-output run phase printed nothing for 600s (full O(N^3) CPU verify at 6144). v23-retry opens with the hang-prevention canary, verifies by 256-element sampling, and runs each size as its own timed subprocess: w128k16padA at 4096 (control) and 6144, w128k24padA at 6144, median of 3. Nothing installed into /opt/rocm.", flush=True)
    print("PROGRESS label=done done=6 total=6 value=l4s42-complete", flush=True)
