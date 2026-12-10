import subprocess, json, time, os

HOME = "/home/cory"
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "L0-L4", "label": "L0-L4 monitors/HIP-isolation/torch-partial/Tensile+custom GEMM capstone 5,963 GFLOPS", "state": "done"},
    {"id": "L5b", "label": "Watch page v1.4", "state": "done"},
    {"id": "F1-F19", "label": "F-series package refresh (MIT, 0.1.0-draft)", "state": "done"},
    {"id": "T1", "label": "Torch matmul via own GEMM - CLOSED SUCCESS (tests 223-227)", "state": "done"},
    {"id": "L2R", "label": "llama.cpp Linux retry - CLOSED SUCCESS (tests 228-230)", "state": "done"},
    {"id": "Q1", "label": "Q1 Qwen4-35B split-run - BLOCKED-WITH-REASON (tests 237-246)", "state": "blocked"},
    {"id": "Q2", "label": "Q2 stash pretest step2: cross-device peer-copy proof (running)", "state": "running"},
    {"id": "Q3", "label": "Q3 both cards together (RPC + Vulkan arms)", "state": "queued"},
    {"id": "Q4", "label": "Q4 key register in 5700 VRAM", "state": "queued"},
    {"id": "R1", "label": "R1 rocBLAS from source for gfx1010", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q2 step1 done/test 247, step2 running", flush=True)

def run(cmd, timeout=300):
    print("$ " + cmd, flush=True)
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        out = (p.stdout + p.stderr).strip()
        print(out[-3500:] if out else "(no output)", flush=True)
        print("rc=%d" % p.returncode, flush=True)
        return p.returncode, out
    except subprocess.TimeoutExpired:
        print("TIMEOUT after %ds" % timeout, flush=True)
        return -99, ""

print("PROGRESS label=env done=0 total=5 value=header", flush=True)
run("uname -r; python3 --version; /opt/rocm/bin/rocm-smi --version 2>/dev/null | head -1; ls /opt/rocm/bin/hipcc; date", 60)
run("rocm-smi --showclocks --showpower 2>/dev/null | head -20", 60)
run("free -g | head -2; df -h ~ | tail -1", 60)
subprocess.run("mkdir -p /home/cory/q2", shell=True)

PEER_CPP = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <chrono>
static double now(){ return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(){
  int n=0; if(hipGetDeviceCount(&n)!=0||n<2){ printf("NEED2DEV n=%d\n",n); return 1; }
  const size_t MB=256, SZ=MB*1024*1024;
  unsigned char* h=(unsigned char*)malloc(SZ);
  for(size_t i=0;i<SZ;i++) h[i]=(unsigned char)((i*131u+7u)&0xffu);
  // dev1 = 5700 XT (stash), dev0 = 9070 XT (consumer)
  void *d1=nullptr,*d0=nullptr;
  hipSetDevice(1); if(hipMalloc(&d1,SZ)!=0){ printf("MALLOC1 FAIL\n"); return 2; }
  if(hipMemcpy(d1,h,SZ,hipMemcpyHostToDevice)!=0){ printf("H2D1 FAIL\n"); return 2; }
  hipSetDevice(0); if(hipMalloc(&d0,SZ)!=0){ printf("MALLOC0 FAIL\n"); return 2; }
  hipError_t e1=hipDeviceEnablePeerAccess(1,0); printf("enable 0->1 rc=%d\n",(int)e1);
  hipSetDevice(1); hipError_t e2=hipDeviceEnablePeerAccess(0,0); printf("enable 1->0 rc=%d\n",(int)e2);
  // PEER: 5700 -> 9070 (the fetch direction: consumer pulls from stash)
  hipSetDevice(0);
  hipMemcpyPeer(d0,0,d1,1,SZ); hipDeviceSynchronize();
  double best=1e18; for(int r=0;r<5;r++){ double t0=now(); hipMemcpyPeer(d0,0,d1,1,SZ); hipDeviceSynchronize(); double dt=now()-t0; if(dt<best)best=dt; }
  printf("PEERCOPY 5700to9070 best_s=%.4f GBs=%.2f\n", best, (SZ/1e9)/best);
  unsigned char* v=(unsigned char*)malloc(SZ);
  hipMemcpy(v,d0,SZ,hipMemcpyDeviceToHost);
  long bad=0; for(size_t i=0;i<SZ;i++) if(v[i]!=h[i]) bad++;
  printf("PEERCOPY 5700to9070 bad=%ld\n", bad);
  // PEER reverse: 9070 -> 5700
  hipSetDevice(1);
  hipMemcpyPeer(d1,1,d0,0,SZ); hipDeviceSynchronize();
  best=1e18; for(int r=0;r<5;r++){ double t0=now(); hipMemcpyPeer(d1,1,d0,0,SZ); hipDeviceSynchronize(); double dt=now()-t0; if(dt<best)best=dt; }
  printf("PEERCOPY 9070to5700 best_s=%.4f GBs=%.2f\n", best, (SZ/1e9)/best);
  // STAGED: 5700 -> host -> 9070
  double t0=now(); hipSetDevice(1); hipMemcpy(v,d1,SZ,hipMemcpyDeviceToHost); double td2h=now()-t0;
  t0=now(); hipSetDevice(0); hipMemcpy(d0,v,SZ,hipMemcpyHostToDevice); double th2d=now()-t0;
  printf("STAGED d2h_GBs=%.2f h2d_GBs=%.2f total_GBs=%.2f\n",(SZ/1e9)/td2h,(SZ/1e9)/th2d,(SZ/1e9)/(td2h+th2d));
  long bad2=0; hipMemcpy(v,d0,SZ,hipMemcpyDeviceToHost); for(size_t i=0;i<SZ;i++) if(v[i]!=h[i]) bad2++;
  printf("STAGED bad=%ld\n", bad2);
  printf("PEERCOPY_DONE peer_bad=%ld staged_bad=%ld\n", bad, bad2);
  return (bad||bad2)?3:0;
}
'''
with open("/home/cory/q2/peercopy.cpp", "w") as f:
    f.write(PEER_CPP)

print("PROGRESS label=build done=1 total=5 value=build-peercopy", flush=True)
brc, _ = run("cd /home/cory/q2 && /opt/rocm/bin/hipcc --offload-arch=gfx1010 --offload-arch=gfx1201 -o peercopy peercopy.cpp 2>&1 | tail -3", 300)
print("PROGRESS label=peer done=2 total=5 value=run-peercopy-all-visible-no-kernel-launch", flush=True)
prc, pout = run("cd /home/cory/q2 && timeout 300 ./peercopy", 330)
print("PROGRESS label=clocks done=4 total=5 value=rocm-smi-end", flush=True)
run("rocm-smi --showclocks --showpower 2>/dev/null | head -20", 60)
run("sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", 60)
print("PROGRESS label=done done=5 total=5 value=step2-complete", flush=True)
res = {"peer_build_rc": brc, "peercopy_rc": prc}
print("Q2S2 RESULTS " + json.dumps(res), flush=True)
print("VERDICT Q2-STEP2: build_rc=%d peercopy_rc=%d (see PEERCOPY/STAGED lines above)" % (brc, prc), flush=True)
