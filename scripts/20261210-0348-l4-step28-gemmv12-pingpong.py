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

print("PROGRESS label=queue done=0 total=1 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 03:48 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: HIP launch fault = gfx1201 co-visible poisons gfx1010 launch (test 97); workaround HVD=1 proven on hand kernels + custom GEMM"},
  {"name": "L4-step27 GEMM v11 DB-A race fix", "status": "done", "note": "test 126: race fix VERIFIED (bad=0 both sizes) but DB-A collapses to 201.0 @1024 / 211.6 @1536 vs padA 3839.4 / 4198.3 - the barrier + runtime-indexed As[cur] kills it; double-buffer does not pay as written"},
  {"name": "L4-step28 GEMM v12 ping-pong DB-A", "status": "running", "note": "same DB-A design but constant buffer indices per branch (As[0]/As[1] literal) vs padA control at 1024/1536, verified, median of 3 - tests whether dynamic shared indexing caused the step27 collapse"},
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

print("PROGRESS label=l4s28 done=1 total=4 value=build-gemm-v12", flush=True)
src = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <vector>
#define CT 64
__global__ void sgemm_padA(const float* A, const float* B, float* C, int N){
 __shared__ float As[CT][CT+1];
 __shared__ float Bs[CT][CT];
 int tx = threadIdx.x, ty = threadIdx.y;
 int bx = blockIdx.x*CT, by = blockIdx.y*CT;
 int tid = ty*16 + tx;
 float acc[4][4];
 #pragma unroll
 for(int i=0;i<4;i++) for(int j=0;j<4;j++) acc[i][j]=0.0f;
 for(int t=0; t<N/CT; t++){
   #pragma unroll
   for(int c=0;c<4;c++){
     int base = c*1024 + tid*4;
     int row = base >> 6, col = base & 63;
     float4 av = *reinterpret_cast<const float4*>(&A[(by+row)*N + t*CT + col]);
     As[row][col] = av.x; As[row][col+1] = av.y; As[row][col+2] = av.z; As[row][col+3] = av.w;
     float4 bv = *reinterpret_cast<const float4*>(&B[(t*CT+row)*N + bx + col]);
     Bs[row][col] = bv.x; Bs[row][col+1] = bv.y; Bs[row][col+2] = bv.z; Bs[row][col+3] = bv.w;
   }
   __syncthreads();
   #pragma unroll
   for(int k=0;k<CT;k++){
     float a[4], b[4];
     #pragma unroll
     for(int i=0;i<4;i++) a[i] = As[ty+16*i][k];
     #pragma unroll
     for(int j=0;j<4;j++) b[j] = Bs[k][tx+16*j];
     #pragma unroll
     for(int i=0;i<4;i++) for(int j=0;j<4;j++) acc[i][j] += a[i]*b[j];
   }
   __syncthreads();
 }
 #pragma unroll
 for(int dy=0;dy<4;dy++) for(int dx=0;dx<4;dx++)
   C[(by+ty+16*dy)*N + bx+tx+16*dx] = acc[dy][dx];
}
__global__ void sgemm_padA_pp(const float* A, const float* B, float* C, int N){
 __shared__ float As[2][CT][CT+1];
 __shared__ float Bs[CT][CT];
 int tx = threadIdx.x, ty = threadIdx.y;
 int bx = blockIdx.x*CT, by = blockIdx.y*CT;
 int tid = ty*16 + tx;
 float acc[4][4];
 #pragma unroll
 for(int i=0;i<4;i++) for(int j=0;j<4;j++) acc[i][j]=0.0f;
 #define LOAD_A(BUF, TT) do { \
   _Pragma("unroll") \
   for(int c=0;c<4;c++){ \
     int base = c*1024 + tid*4; \
     int row = base >> 6, col = base & 63; \
     float4 av = *reinterpret_cast<const float4*>(&A[(by+row)*N + (TT)*CT + col]); \
     As[BUF][row][col] = av.x; As[BUF][row][col+1] = av.y; As[BUF][row][col+2] = av.z; As[BUF][row][col+3] = av.w; \
   } } while(0)
 #define LOAD_B(TT) do { \
   _Pragma("unroll") \
   for(int c=0;c<4;c++){ \
     int base = c*1024 + tid*4; \
     int row = base >> 6, col = base & 63; \
     float4 bv = *reinterpret_cast<const float4*>(&B[((TT)*CT+row)*N + bx + col]); \
     Bs[row][col] = bv.x; Bs[row][col+1] = bv.y; Bs[row][col+2] = bv.z; Bs[row][col+3] = bv.w; \
   } } while(0)
 #define COMPUTE(BUF) do { \
   _Pragma("unroll") \
   for(int k=0;k<CT;k++){ \
     float a[4], b[4]; \
     _Pragma("unroll") \
     for(int i=0;i<4;i++) a[i] = As[BUF][ty+16*i][k]; \
     _Pragma("unroll") \
     for(int j=0;j<4;j++) b[j] = Bs[k][tx+16*j]; \
     _Pragma("unroll") \
     for(int i=0;i<4;i++) for(int j=0;j<4;j++) acc[i][j] += a[i]*b[j]; \
   } } while(0)
 int T = N/CT;
 LOAD_A(0, 0);
 LOAD_B(0);
 __syncthreads();
 for(int t=0; t<T; t++){
   bool has_next = (t+1 < T);
   if((t & 1) == 0){
     if(has_next) LOAD_A(1, t+1);
     COMPUTE(0);
   } else {
     if(has_next) LOAD_A(0, t+1);
     COMPUTE(1);
   }
   __syncthreads();
   if(has_next) LOAD_B(t+1);
   __syncthreads();
 }
 #undef LOAD_A
 #undef LOAD_B
 #undef COMPUTE
 #pragma unroll
 for(int dy=0;dy<4;dy++) for(int dx=0;dx<4;dx++)
   C[(by+ty+16*dy)*N + bx+tx+16*dx] = acc[dy][dx];
}
static double bench(int which, int N, int REPS){
 std::vector<float> ha((size_t)N*N), hb((size_t)N*N), hc((size_t)N*N);
 for(size_t i=0;i<ha.size();i++){ ha[i]=(float)((i*7)%13)*0.01f; hb[i]=(float)((i*5)%11)*0.02f; }
 float *da,*db,*dc;
 hipMalloc(&da, ha.size()*4); hipMalloc(&db, hb.size()*4); hipMalloc(&dc, hc.size()*4);
 hipMemcpy(da, ha.data(), ha.size()*4, hipMemcpyHostToDevice);
 hipMemcpy(db, hb.data(), hb.size()*4, hipMemcpyHostToDevice);
 auto launch = [&](){
   dim3 g(N/CT,N/CT), b(16,16);
   if(which==0) sgemm_padA<<<g,b>>>(da,db,dc,N);
   else sgemm_padA_pp<<<g,b>>>(da,db,dc,N);
 };
 launch();
 hipError_t e = hipDeviceSynchronize();
 printf("K%d N=%d launch rc=%d\n", which, N, (int)e);
 if(e!=0){ hipFree(da); hipFree(db); hipFree(dc); return -2; }
 hipMemcpy(hc.data(), dc, hc.size()*4, hipMemcpyDeviceToHost);
 double maxerr=0; long bad=0;
 for(int i=0;i<N;i++) for(int j=0;j<N;j++){
   double want=0; for(int k=0;k<N;k++) want += (double)ha[(size_t)i*N+k]*hb[(size_t)k*N+j];
   double err=fabs(want-hc[(size_t)i*N+j]); if(err>maxerr)maxerr=err; if(err>1e-2)bad++;
 }
 printf("K%d N=%d verify maxerr=%f bad=%ld %s\n", which, N, maxerr, bad, bad==0?"VERIFIED":"WRONG");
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
   gfs[round] = 2.0*N*N*N*REPS/(ms/1000.0)/1e9;
   printf("K%d N=%d round%d %d reps %.3f s = %.1f GFLOPS\n", which, N, round, REPS, ms/1000.0, gfs[round]);
   hipEventDestroy(s0); hipEventDestroy(s1);
 }
 std::sort(gfs, gfs+3);
 printf("K%d N=%d MEDIAN %.1f GFLOPS\n", which, N, gfs[1]);
 hipFree(da); hipFree(db); hipFree(dc);
 return gfs[1];
}
int main(){
 setvbuf(stdout, NULL, _IONBF, 0);
 hipDeviceProp_t p; hipGetDeviceProperties(&p,0); printf("dev0=%s\n", p.gcnArchName);
 printf("RESULT rb64f4padA_1024_long %.1f\n", bench(0,1024,50));
 printf("RESULT rb64f4padApp_1024_long %.1f\n", bench(1,1024,50));
 printf("RESULT rb64f4padA_1536_long %.1f\n", bench(0,1536,30));
 printf("RESULT rb64f4padApp_1536_long %.1f\n", bench(1,1536,30));
 return 0;
}
'''
open("/tmp/gemm_v13.cpp", "w").write(src)
# Build log to a file; print ONLY error lines so warnings cannot flood the record (lesson of tests 122/123).
rc_b, out_b = run("/opt/rocm/bin/hipcc -O3 --offload-arch=gfx1010 /tmp/gemm_v13.cpp -o /tmp/gemm_v13 > ~/gemm_v13_build.log 2>&1; echo BUILD_RC=$?; grep -n 'error' ~/gemm_v13_build.log | head -10; ls -la /tmp/gemm_v13 2>&1", timeout=240, cap=1200)
results["build_rc"] = rc_b
results["build_ok"] = ("BUILD_RC=0" in out_b)

print("PROGRESS label=l4s28 done=2 total=4 value=run-long-timing", flush=True)
if results["build_ok"]:
    rc_r, out_r = run("timeout 600 /tmp/gemm_v13", timeout=660, cap=2400, env_extra=HVD1)
    results["run_rc"] = rc_r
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
    for line in out_r.splitlines():
        if line.startswith("RESULT"):
            parts = line.split()
            cat["entries"].append({"kernel": parts[1], "gflops": float(parts[2])})
        if "VERIFIED" in line or "WRONG" in line:
            cat.setdefault("verify", []).append(line[:120])
    with open(cpath, "w") as f:
        json.dump(cat, f, indent=1)
    results["catalog_entries"] = len(cat["entries"])
    print("catalog written:", cpath, flush=True)

print("PROGRESS label=l4s28 done=3 total=4 value=dmesg-check", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -iE 'gemm_v13|general protection' | tail -3", cap=600)
print(f"L4S28 RESULTS {json.dumps(results)[:600]}", flush=True)
print("PROGRESS label=l4s28 done=4 total=4 value=clocks-end", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=700)
print("VERDICT L4-S28 complete - GEMM v12 ping-pong DB-A: step27 (test 126) fixed the DB-A race (verified) but speed collapsed to ~200 GFLOPS; prime suspect is the runtime-variable shared index As[cur] in the compute loop. v12 keeps the identical DB-A structure but branches on tile parity so each compute path uses a CONSTANT buffer index (As[0] or As[1] literal). padA control vs ping-pong DB-A at 1024/1536, verified, median of 3 long rounds + catalog updated if build passed. Nothing installed into /opt/rocm.", flush=True)
print("PROGRESS label=done done=4 total=4 value=l4s28-complete", flush=True)
