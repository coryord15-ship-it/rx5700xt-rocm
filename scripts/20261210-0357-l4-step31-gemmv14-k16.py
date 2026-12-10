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
q = {"updated": "2026-12-10 03:57 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: HIP launch fault = gfx1201 co-visible poisons gfx1010 launch (test 97); workaround HVD=1 proven on hand kernels + custom GEMM"},
  {"name": "L4-step30 GEMM v13 wide map", "status": "done", "note": "test 129: w128 VERIFIED WINS @512 2830.2 vs padA 2509.4, @768 4847.8 vs 3740.9, @2048 5572.9 vs 4050.2 - NEW CUSTOM PEAK; only @1024 does w128 lose (test 128); catalog 64"},
  {"name": "L4-step31 GEMM v14 w128 K-tile 16", "status": "running", "note": "w128k16 vs w128k32 control at 1024/1536/2048, verified, median of 3 - does a smaller K-tile fix the 1024 anomaly / pay anywhere?"},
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

print("PROGRESS label=l4s31 done=1 total=4 value=build-gemm-v14-k16", flush=True)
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
#define TK 32
__global__ void sgemm_w128(const float* A, const float* B, float* C, int N){
 __shared__ float As[128][TK+1];
 __shared__ float Bs[Tk_dummy_never][1];
 int tx = threadIdx.x, ty = threadIdx.y;
 int bx = blockIdx.x*128, by = blockIdx.y*128;
 int tid = ty*16 + tx;
 float acc[8][8];
 #pragma unroll
 for(int i=0;i<8;i++) for(int j=0;j<8;j++) acc[i][j]=0.0f;
 for(int t=0; t<N/TK; t++){
   #pragma unroll
   for(int c=0;c<4;c++){
     int base = c*1024 + tid*4;
     int arow = base >> 5, acol = base & 31;
     float4 av = *reinterpret_cast<const float4*>(&A[(by+arow)*N + t*TK + acol]);
     As[arow][acol] = av.x; As[arow][acol+1] = av.y; As[arow][acol+2] = av.z; As[arow][acol+3] = av.w;
     int brow = base >> 7, bcol = base & 127;
     float4 bv = *reinterpret_cast<const float4*>(&B[(t*TK+brow)*N + bx + bcol]);
     Bs2[brow][bcol] = bv.x; Bs2[brow][bcol+1] = bv.y; Bs2[brow][bcol+2] = bv.z; Bs2[brow][bcol+3] = bv.w;
   }
   __syncthreads();
   #pragma unroll
   for(int k=0;k<TK;k++){
     float a[8], b[8];
     #pragma unroll
     for(int i=0;i<8;i++) a[i] = As[ty*8+i][k];
     #pragma unroll
     for(int j=0;j<8;j++) b[j] = Bs2[k][tx*8+j];
     #pragma unroll
     for(int i=0;i<8;i++) for(int j=0;j<8;j++) acc[i][j] += a[i]*b[j];
   }
   __syncthreads();
 }
 #pragma unroll
 for(int dy=0;dy<8;dy++) for(int dx=0;dx<8;dx++)
   C[(by+ty*8+dy)*N + bx+tx*8+dx] = acc[dy][dx];
}

#define TK16 16
__global__ void sgemm_w128k16(const float* A, const float* B, float* C, int N){
 __shared__ float As16[128][TK16+1];
 __shared__ float Bs16[TK16][128];
 int tx = threadIdx.x, ty = threadIdx.y;
 int bx = blockIdx.x*128, by = blockIdx.y*128;
 int tid = ty*16 + tx;
 float acc[8][8];
 #pragma unroll
 for(int i=0;i<8;i++) for(int j=0;j<8;j++) acc[i][j]=0.0f;
 for(int t=0; t<N/TK16; t++){
   #pragma unroll
   for(int c=0;c<2;c++){
     int base = c*1024 + tid*4;
     int arow = base >> 4, acol = base & 15;
     float4 av = *reinterpret_cast<const float4*>(&A[(by+arow)*N + t*TK16 + acol]);
     As16[arow][acol] = av.x; As16[arow][acol+1] = av.y; As16[arow][acol+2] = av.z; As16[arow][acol+3] = av.w;
     int brow = base >> 7, bcol = base & 127;
     float4 bv = *reinterpret_cast<const float4*>(&B[(t*TK16+brow)*N + bx + bcol]);
     Bs16[brow][bcol] = bv.x; Bs16[brow][bcol+1] = bv.y; Bs16[brow][bcol+2] = bv.z; Bs16[brow][bcol+3] = bv.w;
   }
   __syncthreads();
   #pragma unroll
   for(int k=0;k<TK16;k++){
     float a[8], b[8];
     #pragma unroll
     for(int i=0;i<8;i++) a[i] = As16[ty*8+i][k];
     #pragma unroll
     for(int j=0;j<8;j++) b[j] = Bs16[k][tx*8+j];
     #pragma unroll
     for(int i=0;i<8;i++) for(int j=0;j<8;j++) acc[i][j] += a[i]*b[j];
   }
   __syncthreads();
 }
 #pragma unroll
 for(int dy=0;dy<8;dy++) for(int dx=0;dx<8;dx++)
   C[(by+ty*8+dy)*N + bx+tx*8+dx] = acc[dy][dx];
}
static double bench(int which, int N, int REPS){
 std::vector<float> ha((size_t)N*N), hb((size_t)N*N), hc((size_t)N*N);
 for(size_t i=0;i<ha.size();i++){ ha[i]=(float)((i*7)%13)*0.01f; hb[i]=(float)((i*5)%11)*0.02f; }
 float *da,*db,*dc;
 hipMalloc(&da, ha.size()*4); hipMalloc(&db, hb.size()*4); hipMalloc(&dc, hc.size()*4);
 hipMemcpy(da, ha.data(), ha.size()*4, hipMemcpyHostToDevice);
 hipMemcpy(db, hb.data(), hb.size()*4, hipMemcpyHostToDevice);
 auto launch = [&](){
   if(which==0){ dim3 g(N/128,N/128), b(16,16); sgemm_w128<<<g,b>>>(da,db,dc,N); }
   else { dim3 g(N/128,N/128), b(16,16); sgemm_w128k16<<<g,b>>>(da,db,dc,N); }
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
 printf("RESULT w128k32padA_1024_long %.1f\n", bench(0,1024,50));
 printf("RESULT w128k16padA_1024_long %.1f\n", bench(1,1024,50));
 printf("RESULT w128k32padA_1536_long %.1f\n", bench(0,1536,30));
 printf("RESULT w128k16padA_1536_long %.1f\n", bench(1,1536,30));
 printf("RESULT w128k32padA_2048_long %.1f\n", bench(0,2048,15));
 printf("RESULT w128k16padA_2048_long %.1f\n", bench(1,2048,15));
 return 0;
}
'''
# Fix the B-tile declaration: Bs2 is a proper [TK][128] shared array (declared here to keep the kernel body above readable).
src = src.replace(" __shared__ float Bs[Tk_dummy_never][1];\n", " __shared__ float Bs2[TK][128];\n")
open("/tmp/gemm_v16.cpp", "w").write(src)
rc_b, out_b = run("/opt/rocm/bin/hipcc -O3 --offload-arch=gfx1010 /tmp/gemm_v16.cpp -o /tmp/gemm_v16 > ~/gemm_v16_build.log 2>&1; echo BUILD_RC=$?; grep -n 'error' ~/gemm_v16_build.log | head -10; ls -la /tmp/gemm_v16 2>&1", timeout=240, cap=1200)
results["build_rc"] = rc_b
results["build_ok"] = ("BUILD_RC=0" in out_b)

print("PROGRESS label=l4s31 done=2 total=4 value=run-long-timing", flush=True)
if results["build_ok"]:
    rc_r, out_r = run("timeout 600 /tmp/gemm_v16", timeout=660, cap=2400, env_extra=HVD1)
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

print("PROGRESS label=l4s31 done=3 total=4 value=dmesg-check", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -iE 'gemm_v16|general protection' | tail -3", cap=600)
print(f"L4S31 RESULTS {json.dumps(results)[:600]}", flush=True)
print("PROGRESS label=l4s31 done=4 total=4 value=clocks-end", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=700)
print("VERDICT L4-S31 complete - GEMM v14 w128 K-tile 16: step30 (test 129) finished the wide map - w128 wins at 512/768/1536/2048 (new peak 5572.9 @2048) and loses only at 1024 (test 128). v14 keeps the 128x128 tile and 8x8 register blocking but halves the K-tile to 16 (shared ~25 KB vs ~33 KB): w128k32 control vs w128k16 at 1024/1536/2048, verified, median of 3 long rounds + catalog updated if build passed. Nothing installed into /opt/rocm.", flush=True)
print("PROGRESS label=done done=4 total=4 value=l4s31-complete", flush=True)
