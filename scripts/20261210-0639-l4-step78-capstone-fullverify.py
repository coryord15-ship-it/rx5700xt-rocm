import json, os, subprocess

HOME = os.path.expanduser("~")
CAP = os.path.join(HOME, "capstone")
os.makedirs(CAP, exist_ok=True)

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

print("PROGRESS label=queue done=0 total=7 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 06:39 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: HIP launch fault = gfx1201 co-visible poisons gfx1010 launch (test 97); workaround HVD=1 proven on hand kernels + custom GEMM"},
  {"name": "L4-step76 GEMM v57: K-variation on 3072/1024 pair", "status": "done", "note": "test 175: 3072x1024 K2048 5,585.8 / K8192 5,413.6; 1024x3072 K2048 5,621.7 / K8192 5,468.1 - K2048 gains ~+5%; catalog 239"},
  {"name": "L4-step77 GEMM v58: K-variation on 4096/1024 pair", "status": "done", "note": "test 176: 4096x1024 K2048 5,745.8 / K8192 5,538.2; 1024x4096 K2048 5,701.3 / K8192 5,571.1 - K2048 gains ~+4%, K8192 ~flat vs K4096 baselines 5,533.2 / 5,505.8; catalog 243"},
  {"name": "L4-step78 CAPSTONE: full verification at 6144 (Cory-approved)", "status": "running", "note": "w128k24padA @6144 timed on 5700 XT (HVD=1); reference SGEMM by rocBLAS on 9070 XT (HVD=0); FULL 37.7M-element compare + float64 CPU anchor; closes L4"},
  {"name": "L1 probe 3: torch source build gfx1010", "status": "queued", "note": "behind L4 capstone; HIP workaround HVD=1 now known"},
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

# ---------- Phase 1: our kernel on the 5700 XT (HVD=1), timed, C written to file ----------
print("PROGRESS label=l4s78 done=1 total=7 value=build-5700-kernel", flush=True)
src5700 = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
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
     float4 av = *reinterpret_cast<const float4*>(&A[(size_t)(by+arow)*N + t*TK + acol]);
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
int main(int argc, char** argv){
 setvbuf(stdout, NULL, _IONBF, 0);
 const int N = 6144; const int REPS = 5;
 hipDeviceProp_t p; hipGetDeviceProperties(&p,0); printf("dev0=%s\n", p.gcnArchName);
 std::vector<float> ha((size_t)N*N), hb((size_t)N*N), hc((size_t)N*N);
 for(size_t i=0;i<ha.size();i++){ ha[i]=(float)((i*7)%13)*0.01f; hb[i]=(float)((i*5)%11)*0.02f; }
 float *da,*db,*dc;
 hipMalloc(&da, ha.size()*4); hipMalloc(&db, hb.size()*4); hipMalloc(&dc, hc.size()*4);
 hipMemcpy(da, ha.data(), ha.size()*4, hipMemcpyHostToDevice);
 hipMemcpy(db, hb.data(), hb.size()*4, hipMemcpyHostToDevice);
 auto launch = [&](){ dim3 g(N/128,N/128), b(16,16); sgemm_padA<24><<<g,b>>>(da,db,dc,N); };
 launch();
 hipError_t e = hipDeviceSynchronize();
 printf("K24 N=%d launch rc=%d\n", N, (int)e);
 if(e!=0) return 1;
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
   printf("K24 N=%d round%d %d reps %.3f s = %.1f GFLOPS\n", N, round, REPS, ms/1000.0, gfs[round]);
   hipEventDestroy(s0); hipEventDestroy(s1);
 }
 std::sort(gfs, gfs+3);
 printf("K24 N=%d MEDIAN %.1f GFLOPS\n", N, gfs[1]);
 launch(); hipDeviceSynchronize();
 hipMemcpy(hc.data(), dc, hc.size()*4, hipMemcpyDeviceToHost);
 FILE* f = fopen(argv[1], "wb");
 size_t w = fwrite(hc.data(), 4, hc.size(), f); fclose(f);
 printf("WROTE %s elements=%zu\n", argv[1], w);
 printf("RESULT w128k24padA_6144_long %.1f\n", gfs[1]);
 hipFree(da); hipFree(db); hipFree(dc);
 return w == hc.size() ? 0 : 1;
}
'''
open("/tmp/cap5700.cpp", "w").write(src5700)
rc_b, out_b = run("/opt/rocm/bin/hipcc -O3 --offload-arch=gfx1010 /tmp/cap5700.cpp -o /tmp/cap5700 > ~/cap5700_build.log 2>&1; echo BUILD_RC=$?; grep -n 'error' ~/cap5700_build.log | head -10; ls -la /tmp/cap5700 2>&1", timeout=240, cap=1200)
results["build5700_ok"] = ("BUILD_RC=0" in out_b)

print("PROGRESS label=l4s78 done=2 total=7 value=run-5700-timed", flush=True)
rc1, out1 = run(f"timeout 600 /tmp/cap5700 {CAP}/C5700.bin", timeout=630, cap=2000, env_extra={"HIP_VISIBLE_DEVICES": "1"})
results["phase1_rc"] = rc1
gflops = None
for line in out1.splitlines():
    if line.startswith("RESULT"):
        try: gflops = float(line.split()[2])
        except Exception: pass
results["gflops_6144"] = gflops

# ---------- Phase 2: reference SGEMM on the 9070 XT (HVD=0) via rocBLAS ----------
print("PROGRESS label=l4s78 done=3 total=7 value=build-9070-reference", flush=True)
srcref = r'''
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc, char** argv){
 setvbuf(stdout, NULL, _IONBF, 0);
 const int N = 6144;
 hipDeviceProp_t p; hipGetDeviceProperties(&p,0); printf("dev0=%s\n", p.gcnArchName);
 std::vector<float> ha((size_t)N*N), hb((size_t)N*N), hc((size_t)N*N);
 for(size_t i=0;i<ha.size();i++){ ha[i]=(float)((i*7)%13)*0.01f; hb[i]=(float)((i*5)%11)*0.02f; }
 float *da,*db,*dc;
 hipMalloc(&da, ha.size()*4); hipMalloc(&db, hb.size()*4); hipMalloc(&dc, hc.size()*4);
 hipMemcpy(da, ha.data(), ha.size()*4, hipMemcpyHostToDevice);
 hipMemcpy(db, hb.data(), hb.size()*4, hipMemcpyHostToDevice);
 rocblas_handle h; rocblas_status st = rocblas_create_handle(&h);
 printf("rocblas_create rc=%d\n", (int)st);
 if(st != rocblas_status_success) return 1;
 const float alpha = 1.0f, beta = 0.0f;
 // Row-major C = A*B computed via the column-major transpose trick:
 // rocBLAS sees the buffers as col-major, so sgemm(N,N, B,A) yields C in row-major.
 for(int r=0;r<3;r++){
   st = rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, N, N, N, &alpha, db, N, da, N, &beta, dc, N);
   if(st != rocblas_status_success){ printf("rocblas_sgemm rc=%d\n", (int)st); return 1; }
 }
 hipError_t e = hipDeviceSynchronize();
 printf("rocblas_sgemm done sync rc=%d\n", (int)e);
 if(e!=0) return 1;
 hipMemcpy(hc.data(), dc, hc.size()*4, hipMemcpyDeviceToHost);
 FILE* f = fopen(argv[1], "wb");
 size_t w = fwrite(hc.data(), 4, hc.size(), f); fclose(f);
 printf("WROTE %s elements=%zu\n", argv[1], w);
 rocblas_destroy_handle(h);
 hipFree(da); hipFree(db); hipFree(dc);
 return w == hc.size() ? 0 : 1;
}
'''
open("/tmp/capref.cpp", "w").write(srcref)
rc_b2, out_b2 = run("/opt/rocm/bin/hipcc -O3 --offload-arch=gfx1201 /tmp/capref.cpp -o /tmp/capref -L/opt/rocm/lib -lrocblas > ~/capref_build.log 2>&1; echo BUILD_RC=$?; grep -n 'error' ~/capref_build.log | head -10; ls -la /tmp/capref 2>&1", timeout=240, cap=1200)
results["buildref_ok"] = ("BUILD_RC=0" in out_b2)

print("PROGRESS label=l4s78 done=4 total=7 value=run-9070-reference", flush=True)
rc2, out2 = run(f"timeout 600 /tmp/capref {CAP}/Cref.bin", timeout=630, cap=2000, env_extra={"HIP_VISIBLE_DEVICES": "0"})
results["phase2_rc"] = rc2

# ---------- Phase 3: full compare + float64 CPU anchor (plain C++, no GPU) ----------
print("PROGRESS label=l4s78 done=5 total=7 value=build-compare", flush=True)
srccmp = r'''
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
int main(int argc, char** argv){
 setvbuf(stdout, NULL, _IONBF, 0);
 const int N = 6144; const int ROWS = 256;
 FILE* fa = fopen(argv[1], "rb"); FILE* fb = fopen(argv[2], "rb");
 if(!fa || !fb){ printf("COMPARE open FAILED\n"); return 1; }
 std::vector<float> a((size_t)ROWS*N), b((size_t)ROWS*N);
 double maxerr = 0; long bad = 0; long total = 0;
 int blocks = N / ROWS;
 for(int blk=0; blk<blocks; blk++){
   size_t ra = fread(a.data(), 4, a.size(), fa);
   size_t rb = fread(b.data(), 4, b.size(), fb);
   if(ra != a.size() || rb != b.size()){ printf("COMPARE short read block %d\n", blk); return 1; }
   for(size_t i=0;i<a.size();i++){
     double err = fabs((double)a[i] - (double)b[i]);
     if(err > maxerr) maxerr = err;
     if(err > 1e-2) bad++;
     total++;
   }
   printf("PROGRESS label=compare done=%d total=%d value=block-%d\n", blk+1, blocks, blk+1);
 }
 fclose(fa); fclose(fb);
 printf("FULLCOMPARE total=%ld maxerr=%f bad=%ld %s\n", total, maxerr, bad, bad==0?"FULL-VERIFIED":"WRONG");
 // float64 CPU anchor: 512 pseudo-random elements recomputed from the input formula.
 FILE* fc = fopen(argv[1], "rb"); FILE* fd = fopen(argv[2], "rb");
 double amax_ref = 0, amax_ours = 0;
 unsigned long long rng = 88172645463325252ULL + 6144ULL;
 for(int s=0;s<512;s++){
   rng ^= rng<<13; rng ^= rng>>7; rng ^= rng<<17;
   int i = (int)(rng % (unsigned)N);
   rng ^= rng<<13; rng ^= rng>>7; rng ^= rng<<17;
   int j = (int)(rng % (unsigned)N);
   double want = 0;
   for(int k=0;k<N;k++){
     double av = (double)(((size_t)i*N+k)*7 % 13) * 0.01;
     double bv = (double)(((size_t)k*N+j)*5 % 11) * 0.02;
     want += av * bv;
   }
   float vref = 0, vours = 0;
   fseek(fc, ((long)i*N+j)*4, SEEK_SET); if(fread(&vref,4,1,fc)!=1) return 1;
   fseek(fd, ((long)i*N+j)*4, SEEK_SET); if(fread(&vours,4,1,fd)!=1) return 1;
   double er = fabs(want - vref); if(er > amax_ref) amax_ref = er;
   double eo = fabs(want - vours); if(eo > amax_ours) amax_ours = eo;
 }
 fclose(fc); fclose(fd);
 printf("ANCHOR512 ref_maxerr=%f ours_maxerr=%f\n", amax_ref, amax_ours);
 return 0;
}
'''
open("/tmp/capcmp.cpp", "w").write(srccmp)
rc_b3, out_b3 = run("g++ -O2 /tmp/capcmp.cpp -o /tmp/capcmp > ~/capcmp_build.log 2>&1; echo BUILD_RC=$?; grep -n 'error' ~/capcmp_build.log | head -10; ls -la /tmp/capcmp 2>&1", timeout=180, cap=1200)
results["buildcmp_ok"] = ("BUILD_RC=0" in out_b3)

print("PROGRESS label=l4s78 done=6 total=7 value=full-compare-anchor", flush=True)
rc3, out3 = run(f"timeout 900 /tmp/capcmp {CAP}/Cref.bin {CAP}/C5700.bin", timeout=930, cap=4000)
results["phase3_rc"] = rc3
full_line = ""; anchor_line = ""
for line in out3.splitlines():
    if line.startswith("FULLCOMPARE"): full_line = line
    if line.startswith("ANCHOR512"): anchor_line = line
results["fullcompare"] = full_line
results["anchor"] = anchor_line
full_ok = ("FULL-VERIFIED" in full_line)
anchor_ok = False
try:
    parts = anchor_line.replace("=", " ").split()
    ref_err = float(parts[parts.index("ref_maxerr")+1])
    anchor_ok = ref_err <= 1e-2
except Exception:
    anchor_ok = False
results["anchor_ref_ok"] = anchor_ok

# ---------- Catalog update ----------
if gflops and full_ok and anchor_ok:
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
    cat["entries"].append({"kernel": "w128k24padA_6144_long_FULLVERIFIED", "gflops": gflops})
    cat.setdefault("verify", []).append(("FULL 6144x6144x6144 vs 9070XT rocBLAS reference: " + full_line + " | " + anchor_line)[:240])
    with open(cpath, "w") as f:
        json.dump(cat, f, indent=1)
    results["catalog_entries"] = len(cat["entries"])
    print("catalog written:", cpath, flush=True)

print("PROGRESS label=l4s78 done=6 total=7 value=dmesg-check", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -iE 'cap5700|capref|general protection' | tail -3", cap=600)
print(f"L4S78 RESULTS {json.dumps(results)[:900]}", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=700)
if full_ok and anchor_ok:
    verdict = "FULL-VERIFIED PASS"
elif full_ok and not anchor_ok:
    verdict = "REFERENCE-INVALID (anchor disagrees with the 9070 reference)"
else:
    verdict = "FULL VERIFY DID NOT PASS - see FULLCOMPARE line above"
print(f"VERDICT L4-S78 capstone - w128k24padA @6144x6144x6144 on gfx1010: timed median-of-3, FULL 37,748,736-element verification against a rocBLAS reference computed on the RX 9070 XT, float64 CPU anchor on 512 elements. {verdict}. Nothing installed into /opt/rocm.", flush=True)
print("PROGRESS label=done done=7 total=7 value=l4s78-complete", flush=True)
