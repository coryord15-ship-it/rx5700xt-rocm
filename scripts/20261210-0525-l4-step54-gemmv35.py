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
q = {"updated": "2026-12-10 05:25 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: HIP launch fault = gfx1201 co-visible poisons gfx1010 launch (test 97); workaround HVD=1 proven on hand kernels + custom GEMM"},
  {"name": "L4-step42 GEMM v23 retry", "status": "done", "note": "test 141: canary PASS; k24 wins @6144 5,993.1 NEW PEAK; k16 5,951.5 @6144 / 5,873.5 @4096; catalog 120"},
  {"name": "L4-step43 GEMM v24", "status": "done", "note": "test 142: k24 @6144 6,000.7 NEW PEAK; k16 @8192 5,947.6; catalog 122"},
  {"name": "L4-step44 GEMM v25: k32 at 8192 vs k16 control", "status": "done", "note": "test 143: k16 @8192 5,966.0 beats k32 5,951.3; catalog 124"},
  {"name": "L4-step45 GEMM v26: k32 at 6144/3072 vs k24 control", "status": "done", "note": "test 144: k24 @6144 6,001.5 peak; k32 loses @6144 5,962.2 and @3072 5,830.7; k32 line closed; catalog 127"},
  {"name": "L4-step46 GEMM v27: fill-in sizes 5120/7168 k16 vs k32", "status": "done", "note": "test 145: k16 @5120 5,924.1 ties k32 5,924.4; k16 @7168 5,967.3; catalog 130"},
  {"name": "L4-step47 GEMM v28: beyond-8192 map 9216 k16/k24, 10240 k16", "status": "done", "note": "test 146: k24 @9216 6,002.6 NEW PEAK; k16 @9216 5,955.6; k16 @10240 5,928.6; catalog 133"},
  {"name": "L4-step48 GEMM v29: 12288 map k16 vs k24 + k24 @9216 control", "status": "done", "note": "test 147: k24 @9216 6,007.0 NEW PEAK; k24 @12288 5,972.8 beats k16 5,917.8; catalog 136"},
  {"name": "L4-step49 GEMM v30: 16384 map k16 + k24 @12288 control", "status": "done", "note": "test 148: k24 @12288 5,974.2; k16 @16384 5,869.6 (plateau slips ~2%); catalog 138"},
  {"name": "L4-step50 GEMM v31: k32 @16384 + k16 @20480", "status": "done", "note": "test 149: k32 @16384 5,885.8 beats k16 5,869.6 (+0.3%); k16 @20480 5,817.2 (drop continues); catalog 140"},
  {"name": "L4-step51 GEMM v32: k32 @20480 + k24 @9216 peak control", "status": "done", "note": "test 150: k32 @20480 5,871.1 beats k16 5,817.2 (+0.9%); k24 @9216 control 5,962.7; catalog 142"},
  {"name": "L4-step52 GEMM v33: k32 @9216 + k32 @12288 + k24 @12288 control", "status": "done", "note": "test 151: k32 @9216 5,926.3 loses to k24 6,007.0; k32 @12288 5,906.8 loses to k24 control 5,928.0; catalog 145"},
  {"name": "L4-step53 GEMM v34: k32 @7168 + k32 @10240 + k16 @10240 control", "status": "done", "note": "test 152: k32 @7168 5,943.9 loses to k16 5,967.3; k32 @10240 5,936.8 beats k16 5,906.7; K32 MAP CLOSED; catalog 148"},
  {"name": "L4-step54 GEMM v35: winner re-confirmation k24 @6144 + k24 @9216 + k32 @20480", "status": "running", "note": "catalog winners re-run in one job; sampled verify (256 elements); median of 3"},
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

print("PROGRESS label=l4s54 done=1 total=6 value=build-gemm-v35", flush=True)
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
 double g = (which==16) ? bench<16>(0,N,REPS) : (which==32) ? bench<32>(2,N,REPS) : bench<24>(1,N,REPS);
 printf("RESULT w128k%dpadA_%d_long %.1f\n", which, N, g);
 return g > 0 ? 0 : 1;
}
'''
open("/tmp/gemm_v39.cpp", "w").write(src)
rc_b, out_b = run("/opt/rocm/bin/hipcc -O3 --offload-arch=gfx1010 /tmp/gemm_v39.cpp -o /tmp/gemm_v39 > ~/gemm_v39_build.log 2>&1; echo BUILD_RC=$?; grep -n 'error' ~/gemm_v39_build.log | head -10; ls -la /tmp/gemm_v39 2>&1", timeout=240, cap=1200)
results["build_rc"] = rc_b
results["build_ok"] = ("BUILD_RC=0" in out_b)

all_out = ""
if results["build_ok"]:
    arms = [("k24-6144", "timeout 420 /tmp/gemm_v39 24 6144 3", 450),
            ("k24-9216", "timeout 480 /tmp/gemm_v39 24 9216 2", 510),
            ("k32-20480", "timeout 600 /tmp/gemm_v39 32 20480 1", 630)]
    step = 2
    for label, cmd, tmo in arms:
        print(f"PROGRESS label=l4s54 done={step} total=5 value=run-{label}", flush=True)
        rc_r, out_r = run(cmd, timeout=tmo, cap=1600, env_extra=HVD1)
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

print("PROGRESS label=l4s54 done=5 total=6 value=dmesg-check", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -iE 'gemm_v39|general protection' | tail -3", cap=600)
print(f"L4S54 RESULTS {json.dumps(results)[:700]}", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=700)
print("VERDICT L4-S53 complete - GEMM v34: k32 at 7168 and 10240 (the last two sizes where 32 divides N and k32 is untested) plus k16 @10240 control, sampled verification (256 elements), median of 3. Nothing installed into /opt/rocm.", flush=True)
print("PROGRESS label=done done=6 total=6 value=l4s54-complete", flush=True)
