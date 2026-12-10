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
    {"id": "Q2", "label": "Q2 stash pretest step3: holder-process IPC stash + RAM/disk fetch comparison (running)", "state": "running"},
    {"id": "Q3", "label": "Q3 both cards together (RPC + Vulkan arms)", "state": "queued"},
    {"id": "Q4", "label": "Q4 key register in 5700 VRAM", "state": "queued"},
    {"id": "R1", "label": "R1 rocBLAS from source for gfx1010", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q2 step2 done/test 248, step3 running", flush=True)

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

print("PROGRESS label=env done=0 total=6 value=header", flush=True)
run("uname -r; python3 --version; /opt/rocm/bin/rocm-smi --version 2>/dev/null | head -1; ls /opt/rocm/bin/hipcc; date", 60)
run("rocm-smi --showclocks --showpower 2>/dev/null | head -20", 60)
run("free -g | head -2; df -h ~ | tail -1", 60)
subprocess.run("mkdir -p /home/cory/q2; rm -f /home/cory/q2/ipc_handle.bin /home/cory/q2/holder.ready /home/cory/q2/stash.bin", shell=True)

HOLDER_CPP = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <unistd.h>
int main(){
  const size_t MB=256, SZ=MB*1024*1024;
  hipSetDevice(1);
  void* d=nullptr;
  if(hipMalloc(&d,SZ)!=0){ printf("HOLDER MALLOC FAIL\n"); fflush(stdout); return 2; }
  unsigned char* h=(unsigned char*)malloc(SZ);
  for(size_t i=0;i<SZ;i++) h[i]=(unsigned char)((i*131u+7u)&0xffu);
  if(hipMemcpy(d,h,SZ,hipMemcpyHostToDevice)!=0){ printf("HOLDER H2D FAIL\n"); fflush(stdout); return 2; }
  hipDeviceSynchronize();
  hipIpcMemHandle_t handle;
  hipError_t e=hipIpcGetMemHandle(&handle,d);
  printf("HOLDER ipc_get rc=%d\n",(int)e); fflush(stdout);
  if(e!=0) return 3;
  FILE* f=fopen("/home/cory/q2/ipc_handle.bin","wb"); fwrite(&handle,1,sizeof(handle),f); fclose(f);
  FILE* r=fopen("/home/cory/q2/holder.ready","w"); fputs("ready\n",r); fclose(r);
  printf("HOLDER READY holding 256MB on dev1\n"); fflush(stdout);
  sleep(120);
  printf("HOLDER EXIT\n"); fflush(stdout);
  return 0;
}
'''
FETCH_CPP = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <chrono>
static double now(){ return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(){
  const size_t MB=256, SZ=MB*1024*1024;
  hipIpcMemHandle_t handle;
  FILE* f=fopen("/home/cory/q2/ipc_handle.bin","rb");
  if(!f){ printf("FETCH NO HANDLE FILE\n"); return 1; }
  size_t rd=fread(&handle,1,sizeof(handle),f); fclose(f);
  printf("FETCH handle_bytes=%zu of %zu\n", rd, sizeof(handle));
  hipSetDevice(1);
  void* p=nullptr;
  hipError_t e=hipIpcOpenMemHandle(&p,handle,hipIpcMemLazyEnablePeerAccess);
  printf("FETCH ipc_open rc=%d ptr=%p\n",(int)e,p); fflush(stdout);
  if(e!=0||!p) return 3;
  unsigned char* v=(unsigned char*)malloc(SZ);
  double t0=now(); hipError_t me=hipMemcpy(v,p,SZ,hipMemcpyDeviceToHost); hipDeviceSynchronize(); double dt=now()-t0;
  printf("FETCH d2h rc=%d s=%.4f GBs=%.2f\n",(int)me,dt,(SZ/1e9)/dt);
  long bad=0; for(size_t i=0;i<SZ;i++) if(v[i]!=(unsigned char)((i*131u+7u)&0xffu)) bad++;
  printf("FETCH bad=%ld\n",bad);
  // peer-fetch arm: copy the stash pointer into 9070 memory
  hipSetDevice(0); void* d0=nullptr; hipMalloc(&d0,SZ);
  hipDeviceEnablePeerAccess(1,0);
  double best=1e18; long pbad=-1;
  for(int r=0;r<3;r++){ double a=now(); hipError_t pe=hipMemcpyPeer(d0,0,p,1,SZ); hipDeviceSynchronize(); double d2=now()-a; if(pe!=0){ printf("FETCH peer rc=%d\n",(int)pe); break; } if(d2<best)best=d2; }
  if(best<1e17){ hipMemcpy(v,d0,SZ,hipMemcpyDeviceToHost); pbad=0; for(size_t i=0;i<SZ;i++) if(v[i]!=(unsigned char)((i*131u+7u)&0xffu)) pbad++; printf("FETCH peer_GBs=%.2f peer_bad=%ld\n",(SZ/1e9)/best,pbad); }
  printf("FETCH_DONE bad=%ld peer_bad=%ld\n",bad,pbad);
  return (bad||pbad>0)?4:0;
}
'''
COMPARE_CPP = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <chrono>
static double now(){ return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(){
  const size_t MB=256, SZ=MB*1024*1024;
  unsigned char* h=(unsigned char*)malloc(SZ);
  for(size_t i=0;i<SZ;i++) h[i]=(unsigned char)((i*131u+7u)&0xffu);
  FILE* f=fopen("/home/cory/q2/stash.bin","wb"); fwrite(h,1,SZ,f); fclose(f);
  hipSetDevice(0); void* d0=nullptr; hipMalloc(&d0,SZ);
  // RAM arm: host RAM -> 9070, best of 5
  double best=1e18; for(int r=0;r<5;r++){ double a=now(); hipMemcpy(d0,h,SZ,hipMemcpyHostToDevice); hipDeviceSynchronize(); double dt=now()-a; if(dt<best)best=dt; }
  printf("COMPARE ram_to_9070_GBs=%.2f\n",(SZ/1e9)/best);
  // DISK arm: read file (page cache may serve it; recorded as-is) -> 9070, best of 3
  best=1e18; double rd_best=1e18;
  for(int r=0;r<3;r++){ FILE* g=fopen("/home/cory/q2/stash.bin","rb"); double a=now(); size_t rd=fread(h,1,SZ,g); fclose(g); double rd_t=now()-a; if(rd_t<rd_best)rd_best=rd_t; a=now(); hipMemcpy(d0,h,SZ,hipMemcpyHostToDevice); hipDeviceSynchronize(); double dt=rd_t+(now()-a); if(dt<best)best=dt; (void)rd; }
  printf("COMPARE diskread_GBs=%.2f disk_to_9070_total_GBs=%.2f\n",(SZ/1e9)/rd_best,(SZ/1e9)/best);
  unsigned char* v=(unsigned char*)malloc(SZ); hipMemcpy(v,d0,SZ,hipMemcpyDeviceToHost);
  long bad=0; for(size_t i=0;i<SZ;i++) if(v[i]!=(unsigned char)((i*131u+7u)&0xffu)) bad++;
  printf("COMPARE bad=%ld\n",bad);
  return bad?3:0;
}
'''
with open("/home/cory/q2/holder.cpp", "w") as f: f.write(HOLDER_CPP)
with open("/home/cory/q2/fetcher.cpp", "w") as f: f.write(FETCH_CPP)
with open("/home/cory/q2/compare.cpp", "w") as f: f.write(COMPARE_CPP)

print("PROGRESS label=build done=1 total=6 value=build-holder-fetcher-compare", flush=True)
brc, _ = run("cd /home/cory/q2 && /opt/rocm/bin/hipcc --offload-arch=gfx1010 --offload-arch=gfx1201 -o holder holder.cpp 2>&1 | tail -2 && /opt/rocm/bin/hipcc --offload-arch=gfx1010 --offload-arch=gfx1201 -o fetcher fetcher.cpp 2>&1 | tail -2 && /opt/rocm/bin/hipcc --offload-arch=gfx1010 --offload-arch=gfx1201 -o compare compare.cpp 2>&1 | tail -2; ls -la holder fetcher compare", 300)

print("PROGRESS label=holder done=2 total=6 value=start-holder-wait-ready", flush=True)
holder = subprocess.Popen("cd /home/cory/q2 && ./holder > holder.log 2>&1", shell=True)
ready = 0
for i in range(60):
    time.sleep(1)
    if os.path.exists("/home/cory/q2/holder.ready"):
        ready = 1; break
print("HOLDER_READY=%d after %ds" % (ready, i + 1), flush=True)
run("cat /home/cory/q2/holder.log; rocm-smi --showmeminfo vram 2>/dev/null | head -12", 60)

frc = -1
if ready:
    print("PROGRESS label=fetch done=3 total=6 value=run-fetcher-ipc", flush=True)
    frc, _ = run("cd /home/cory/q2 && timeout 300 ./fetcher", 330)

print("PROGRESS label=compare done=4 total=6 value=ram-disk-arms", flush=True)
crc, _ = run("cd /home/cory/q2 && timeout 300 ./compare", 330)

run("pkill -f '/home/cory/q2/holder' || true; sleep 2; cat /home/cory/q2/holder.log", 60)
print("PROGRESS label=clocks done=5 total=6 value=rocm-smi-end", flush=True)
run("rocm-smi --showclocks --showpower 2>/dev/null | head -20", 60)
run("sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", 60)
print("PROGRESS label=done done=6 total=6 value=step3-complete", flush=True)
res = {"build_rc": brc, "holder_ready": ready, "fetch_rc": frc, "compare_rc": crc}
print("Q2S3 RESULTS " + json.dumps(res), flush=True)
print("VERDICT Q2-STEP3: build_rc=%d holder_ready=%d fetch_rc=%d compare_rc=%d (see HOLDER/FETCH/COMPARE lines above)" % (brc, ready, frc, crc), flush=True)
