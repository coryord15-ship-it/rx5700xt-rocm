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
q = {"updated": "2026-12-10 06:33 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: HIP launch fault = gfx1201 co-visible poisons gfx1010 launch (test 97); workaround HVD=1 proven on hand kernels + custom GEMM"},
  {"name": "L4-step53 GEMM v34: k32 map closed", "status": "done", "note": "test 152: k32 wins only at 10240/16384/20480; catalog 148"},
  {"name": "L4-step54 GEMM v35: winner re-confirmation", "status": "done", "note": "test 153: k24 @6144 5,983.2; k24 @9216 5,991.2; k32 @20480 5,876.2 - all reproduce within ~0.3%; catalog 151"},
  {"name": "L4-step55 GEMM v37: rectangular shapes", "status": "done", "note": "test 154: sq4096 5,794.7; 2048x4096 5,715.2; 4096x2048 5,736.7; 1024x8192 5,695.6 - all SAMPLED-verified; catalog 155"},
  {"name": "L4-step56 GEMM v37: K-dimension variation (rect kernel)", "status": "done", "note": "test 155: K flat - 4096ctl 5,807.2; K2048 5,777.0; K8192 5,810.2; 2048x2048x8192 5,553.9 - all SAMPLED-verified; catalog 159"},
  {"name": "L4-step57 GEMM v38: small-K and small shapes (rect kernel)", "status": "done", "note": "test 156: K512 5,888.7; K1024 5,730.1; 1024x1024x4096 4,865.0; 2048x2048x2048 5,736.9 - all SAMPLED-verified; catalog 163"},
  {"name": "L4-step58 GEMM v40: small-shape floor (rect kernel)", "status": "done", "note": "test 157: 512cube 3,042.1; 1024cube 4,768.3; skinny512 5,344.1; tall512 5,039.9 - all SAMPLED-verified; catalog 167"},
  {"name": "L4-step59 GEMM v40: extreme skinny / token shapes (rect kernel)", "status": "done", "note": "test 158: row128 4,221.5; col128 2,643.6; row256 4,761.4; col256 4,117.4 - all SAMPLED-verified; catalog 171"},
  {"name": "L4-step60 GEMM v41: tile-floor cross shapes (rect kernel)", "status": "done", "note": "test 159: 128x128 181.9; 128x1024 1,388.4; 1024x128 743.5; 256x256 586.4 - all SAMPLED-verified; catalog 175"},
  {"name": "L4-step61 GEMM v42: tile-floor recovery curve (rect kernel)", "status": "done", "note": "test 160: 512x512 2,465.1; 512x128 461.7; 128x512 701.6; 768x768 4,650.2 - all SAMPLED-verified; catalog 179"},
  {"name": "L4-step62 GEMM v43: recovery fill-in (rect kernel)", "status": "done", "note": "test 161: 640 3,308.6; 896 4,681.7; 1024 4,772.8; 512x1024 4,253.3 - all SAMPLED-verified; catalog 183"},
  {"name": "L4-step63 GEMM v44: transpose pairs + 1280 fill (rect kernel)", "status": "done", "note": "test 162: 1024x512 4,087.9; 640x1024 5,427.5; 1024x640 4,448.8; 1280x1280 4,761.9 - all SAMPLED-verified; catalog 187"},
  {"name": "L4-step64 GEMM v45: large transpose pairs (rect kernel)", "status": "done", "note": "test 163: 768x1280 5,512.1; 1280x768 5,439.6; 1536x1024 4,600.6; 1024x1536 5,237.7 - all SAMPLED-verified; catalog 191"},
  {"name": "L4-step65 GEMM v46: 2048-scale transpose pairs (rect kernel)", "status": "done", "note": "test 164: 2048x1024 5,179.5; 1024x2048 5,188.2; 2048x512 4,745.3; 512x2048 4,765.7 - all SAMPLED-verified; pairs essentially tied at 2048 scale; catalog 195"},
  {"name": "L4-step66 GEMM v47: 3072/4096-width transpose pairs (rect kernel)", "status": "done", "note": "test 165: 4096x1024 5,533.2; 1024x4096 5,505.8; 3072x1024 5,323.8; 1024x3072 5,371.1 - all SAMPLED-verified; pairs essentially tied; catalog 199"},
  {"name": "L4-step67 GEMM v48: widest fill + skinny pair (rect kernel)", "status": "done", "note": "test 166: 4096x3072 5,776.6; 3072x4096 5,767.8 (tie); 4096x512 5,019.6; 512x4096 5,327.6 (wide-N +6%) - all SAMPLED-verified; catalog 203"},
  {"name": "L4-step68 GEMM v49: last large transpose pairs (rect kernel)", "status": "done", "note": "test 167: 4096x2048 5,727.2; 2048x4096 5,711.6 (tie); 3072x2048 5,551.3; 2048x3072 5,534.8 (tie) - all SAMPLED-verified; catalog 207"},
  {"name": "L4-step69 GEMM v50: K-variation on large rect pair (rect kernel)", "status": "done", "note": "test 168: 4096x2048 K2048 5,639.3 / K8192 5,750.8; 2048x4096 K2048 5,614.0 / K8192 5,753.8 - K essentially flat; catalog 211"},
  {"name": "L4-step70 GEMM v51: K-variation on widest skinny pair (rect kernel)", "status": "done", "note": "test 169: 4096x512 K2048 4,887.0 / K8192 4,867.4; 512x4096 K2048 5,366.3 / K8192 5,162.5 - K essentially flat, slight K8192 dip; catalog 215"},
  {"name": "L4-step71 GEMM v52: K-variation on 2048-scale tie pair (rect kernel)", "status": "done", "note": "test 170: 2048x1024 K2048 5,225.8 / K8192 5,003.3; 1024x2048 K2048 5,232.6 / K8192 4,991.4 - K8192 dips ~4-5%, K2048 ~flat vs K4096; catalog 219"},
  {"name": "L4-step72 GEMM v54: K-variation on 1024-scale pair (rect kernel)", "status": "done", "note": "test 171: 1024x512 K2048 4,061.6 / K8192 4,091.2; 512x1024 K2048 4,210.8 / K8192 4,187.8 - K flat at 1024 scale; catalog 223"},
  {"name": "L4-step73 GEMM v54: K-variation on mid-size asymmetric pair (rect kernel)", "status": "done", "note": "test 172: 640x1024 K2048 5,040.0 / K8192 5,086.6; 1024x640 K2048 4,107.3 / K8192 4,735.6 - K dips ~7% for 640x1024 both ways, mixed for 1024x640; catalog 227"},
  {"name": "L4-step74 GEMM v56: K-variation on 768/1280 pair (rect kernel)", "status": "done", "note": "test 173: 768x1280 K2048 5,660.3 / K8192 5,481.6; 1280x768 K2048 5,243.0 / K8192 5,321.9 - K mixed: 768x1280 gains at K2048, 1280x768 dips both; catalog 231"},
  {"name": "L4-step75 GEMM v56: K-variation on 1536/1024 pair (rect kernel)", "status": "done", "note": "test 174: 1536x1024 K2048 4,686.8 / K8192 4,361.6; 1024x1536 K2048 5,273.7 / K8192 5,007.9 - K2048 ~flat, K8192 dips ~5%; catalog 235"},
  {"name": "L4-step76 GEMM v57: K-variation on 3072/1024 pair (rect kernel)", "status": "done", "note": "test 175: 3072x1024 K2048 5,585.8 / K8192 5,413.6; 1024x3072 K2048 5,621.7 / K8192 5,468.1 - K2048 gains ~+5%, K8192 gains ~+2%; catalog 239"},
  {"name": "L4-step77 GEMM v58: K-variation on 4096/1024 pair (rect kernel)", "status": "running", "note": "4096x1024 K2048/K8192, 1024x4096 K2048/K8192; sampled verify; median of 3"},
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

print("PROGRESS label=l4s77 done=1 total=6 value=build-gemm-v58", flush=True)
src = r"""
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <vector>
// w128k16padA generalized to separate M,N,K. A is MxK, B is KxN, C is MxN.
__global__ void sgemm_padA_rect(const float* A, const float* B, float* C, int M, int N, int K){
 const int TK = 16;
 __shared__ float As[128][TK+1];
 __shared__ float Bs[TK][128];
 int tx = threadIdx.x, ty = threadIdx.y;
 int bx = blockIdx.x*128, by = blockIdx.y*128;
 int tid = ty*16 + tx;
 float acc[8][8];
 #pragma unroll
 for(int i=0;i<8;i++) for(int j=0;j<8;j++) acc[i][j]=0.0f;
 for(int t=0; t<K/TK; t++){
   for(int idx=tid*4; idx<128*TK; idx+=1024){
     int arow = idx / TK, acol = idx - arow*TK;
     float4 av = *reinterpret_cast<const float4*>(&A[(size_t)(by+arow)*K + t*TK + acol]);
     As[arow][acol] = av.x; As[arow][acol+1] = av.y; As[arow][acol+2] = av.z; As[arow][acol+3] = av.w;
     int brow = idx >> 7, bcol = idx & 127;
     float4 bv = *reinterpret_cast<const float4*>(&B[(size_t)(t*TK+brow)*N + bx + bcol]);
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
   C[(size_t)(by+ty*8+dy)*N + bx+tx*8+dx] = acc[dy][dx];
}
static double bench(int M, int N, int K, int REPS){
 std::vector<float> ha((size_t)M*K), hb((size_t)K*N), hc((size_t)M*N);
 for(size_t i=0;i<ha.size();i++) ha[i]=(float)((i*7)%13)*0.01f;
 for(size_t i=0;i<hb.size();i++) hb[i]=(float)((i*5)%11)*0.02f;
 float *da,*db,*dc;
 hipMalloc(&da, ha.size()*4); hipMalloc(&db, hb.size()*4); hipMalloc(&dc, hc.size()*4);
 hipMemcpy(da, ha.data(), ha.size()*4, hipMemcpyHostToDevice);
 hipMemcpy(db, hb.data(), hb.size()*4, hipMemcpyHostToDevice);
 auto launch = [&](){
   dim3 g(N/128, M/128), b(16,16);
   sgemm_padA_rect<<<g,b>>>(da,db,dc,M,N,K);
 };
 launch();
 hipError_t e = hipDeviceSynchronize();
 printf("RECT M=%d N=%d K=%d launch rc=%d\n", M, N, K, (int)e);
 if(e!=0){ hipFree(da); hipFree(db); hipFree(dc); return -2; }
 hipMemcpy(hc.data(), dc, hc.size()*4, hipMemcpyDeviceToHost);
 double maxerr=0; long bad=0; const int SAMP=256;
 unsigned long long rng = 88172645463325252ULL + (unsigned long long)M*1315423911ULL + (unsigned long long)N;
 for(int s=0;s<SAMP;s++){
   rng ^= rng<<13; rng ^= rng>>7; rng ^= rng<<17;
   int i = (int)(rng % (unsigned)M);
   rng ^= rng<<13; rng ^= rng>>7; rng ^= rng<<17;
   int j = (int)(rng % (unsigned)N);
   double want=0; for(int k=0;k<K;k++) want += (double)ha[(size_t)i*K+k]*hb[(size_t)k*N+j];
   double err=fabs(want-hc[(size_t)i*N+j]); if(err>maxerr)maxerr=err; if(err>1e-2)bad++;
 }
 printf("RECT M=%d N=%d K=%d verify-sampled(%d) maxerr=%f bad=%ld %s\n", M, N, K, SAMP, maxerr, bad, bad==0?"VERIFIED":"WRONG");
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
   gfs[round] = 2.0*(double)M*N*K*REPS/(ms/1000.0)/1e9;
   printf("RECT M=%d N=%d K=%d round%d %d reps %.3f s = %.1f GFLOPS\n", M, N, K, round, REPS, ms/1000.0, gfs[round]);
   hipEventDestroy(s0); hipEventDestroy(s1);
 }
 std::sort(gfs, gfs+3);
 printf("RECT M=%d N=%d K=%d MEDIAN %.1f GFLOPS\n", M, N, K, gfs[1]);
 hipFree(da); hipFree(db); hipFree(dc);
 return gfs[1];
}
int main(int argc, char** argv){
 setvbuf(stdout, NULL, _IONBF, 0);
 hipDeviceProp_t p; hipGetDeviceProperties(&p,0); printf("dev0=%s\n", p.gcnArchName);
 int M = atoi(argv[1]); int N = atoi(argv[2]); int K = atoi(argv[3]); int REPS = atoi(argv[4]);
 double g = bench(M,N,K,REPS);
 printf("RESULT w128k16padA_M%d_N%d_K%d %.1f\n", M, N, K, g);
 return g > 0 ? 0 : 1;
}
"""
open("/tmp/gemm_v62.cpp", "w").write(src)
rc_b, out_b = run("/opt/rocm/bin/hipcc -O3 --offload-arch=gfx1010 /tmp/gemm_v62.cpp -o /tmp/gemm_v62 > ~/gemm_v62_build.log 2>&1; echo BUILD_RC=$?; grep -n 'error' ~/gemm_v62_build.log | head -10; ls -la /tmp/gemm_v62 2>&1", timeout=240, cap=1200)
results["build_rc"] = rc_b
results["build_ok"] = ("BUILD_RC=0" in out_b)

all_out = ""
if results["build_ok"]:
    arms = [("rect4096x1024k2048", "timeout 420 /tmp/gemm_v62 4096 1024 2048 20", 450),
            ("rect4096x1024k8192", "timeout 420 /tmp/gemm_v62 4096 1024 8192 20", 450),
            ("rect1024x4096k2048", "timeout 420 /tmp/gemm_v62 1024 4096 2048 20", 450),
            ("rect1024x4096k8192", "timeout 420 /tmp/gemm_v62 1024 4096 8192 20", 450)]
    step = 2
    for label, cmd, tmo in arms:
        print(f"PROGRESS label=l4s77 done={step} total=6 value=run-{label}", flush=True)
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
            cat.setdefault("verify", []).append(line[:140])
    with open(cpath, "w") as f:
        json.dump(cat, f, indent=1)
    results["catalog_entries"] = len(cat["entries"])
    print("catalog written:", cpath, flush=True)

print("PROGRESS label=l4s77 done=5 total=6 value=dmesg-check", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -iE 'gemm_v62|general protection' | tail -3", cap=600)
print(f"L4S77 RESULTS {json.dumps(results)[:700]}", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=700)
print("VERDICT L4-S77 complete - GEMM v58: K-variation on the 4096/1024 pair on the generalized rectangular w128k16padA kernel - 4096x1024x2048, 4096x1024x8192, 1024x4096x2048, 1024x4096x8192, sampled verification (256 elements), median of 3. Nothing installed into /opt/rocm.", flush=True)
print("PROGRESS label=done done=6 total=6 value=l4s77-complete", flush=True)
