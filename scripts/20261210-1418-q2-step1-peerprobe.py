#!/usr/bin/env python3
# Q2 step1: stash pretest scoping. NO model load, NO big allocation.
# (a) Peer-access matrix via hipDeviceCanAccessPeer (query only, no kernel launch,
#     so the gfx1201 co-visibility launch poison does not apply).
# (b) 5700-alone baseline under HIP_VISIBLE_DEVICES=1: allocate 256 MB on gfx1010,
#     H2D/D2H copy timing + pattern verify (the passive VRAM cache-tier baseline).
import subprocess, os, time, json

HOME = os.path.expanduser("~")
WORK = os.path.join(HOME, "q2")
os.makedirs(WORK, exist_ok=True)

def progress(label, done, total, value):
    print(f"PROGRESS label={label} done={done} total={total} value={value}", flush=True)

def run(cmd, timeout=120, env_extra=None):
    print(f"$ {cmd}", flush=True)
    env = dict(os.environ); env.update(env_extra or {})
    try:
        p = subprocess.run(cmd, shell=True, timeout=timeout, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        print((p.stdout or "")[-2500:], flush=True); print(f"rc={p.returncode}", flush=True); return p.returncode
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {timeout}s", flush=True); return -99

qj = {"queue": [
    {"item": "Q1 35 GB Qwen4 split-run (5700 first, RAM, disk)", "status": "blocked", "note": "tests 244-246: Vulkan ngl4 timed out 1200s, ngl8 spinner-only log, no generation; HIP route blocked tests 237-239"},
    {"item": "Q2 step1 stash pretest: peer matrix + 5700 VRAM baseline", "status": "running"},
    {"item": "Q3 both cards together (HIP+RPC / Vulkan arms)", "status": "queued"},
    {"item": "Q4 key register in 5700 VRAM", "status": "queued"},
    {"item": "R1 build rocBLAS from source for gfx1010", "status": "queued"},
    {"item": "F-series (F21+)", "status": "suspended", "note": "suspended until Q-series closes"},
], "updated": time.strftime("%Y-%m-%d %H:%M:%S EST")}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link/queue.json"), "w") as f: json.dump(qj, f, indent=1)
print("queue.json written: Q1 blocked-with-reason, Q2 step1 running", flush=True)

progress("env", 0, 5, "header")
run("uname -r; python3 --version; /opt/rocm/bin/rocm-smi --version 2>/dev/null | head -1; ls /opt/rocm/bin/hipcc; date")
run("rocm-smi --showclocks --showpower 2>/dev/null | head -20")
run("free -g | head -2; df -h ~ | tail -1")

peer_src = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
int main(){
  int n=0; hipError_t e=hipGetDeviceCount(&n); printf("count rc=%d n=%d\n",(int)e,n);
  for(int i=0;i<n;i++){ hipDeviceProp_t p; hipGetDeviceProperties(&p,i); printf("dev%d %s totalMemMB=%zu\n",i,p.name,p.totalGlobalMem/1048576); }
  for(int i=0;i<n;i++) for(int j=0;j<n;j++){ if(i==j) continue; int can=0; hipError_t r=hipDeviceCanAccessPeer(&can,i,j); printf("PEER from=%d to=%d can=%d rc=%d\n",i,j,can,(int)r); }
  printf("PEER_PROBE_DONE\n"); return 0;
}
'''
base_src = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <chrono>
int main(){
  int n=0; hipGetDeviceCount(&n); printf("count n=%d\n",n);
  hipDeviceProp_t p; hipGetDeviceProperties(&p,0); printf("dev0 %s totalMemMB=%zu\n",p.name,p.totalGlobalMem/1048576);
  hipSetDevice(0);
  const size_t SZ=256ull*1048576; void* d=nullptr;
  hipError_t e=hipMalloc(&d,SZ); printf("malloc256MB rc=%d\n",(int)e); if(e) return 1;
  unsigned char* h=new unsigned char[SZ]; for(size_t i=0;i<SZ;i++) h[i]=(unsigned char)(i%251);
  auto t0=std::chrono::steady_clock::now(); hipMemcpy(d,h,SZ,hipMemcpyHostToDevice); hipDeviceSynchronize();
  auto t1=std::chrono::steady_clock::now(); double h2d=std::chrono::duration<double>(t1-t0).count();
  unsigned char* h2=new unsigned char[SZ]; memset(h2,0,SZ);
  t0=std::chrono::steady_clock::now(); hipMemcpy(h2,d,SZ,hipMemcpyDeviceToHost); hipDeviceSynchronize();
  t1=std::chrono::steady_clock::now(); double d2h=std::chrono::duration<double>(t1-t0).count();
  long bad=0; for(size_t i=0;i<SZ;i++) if(h2[i]!=(unsigned char)(i%251)) bad++;
  printf("BASELINE h2d_s=%.3f h2d_GBs=%.2f d2h_s=%.3f d2h_GBs=%.2f bad=%ld\n",h2d,(SZ/1e9)/h2d,d2h,(SZ/1e9)/d2h,bad);
  hipFree(d); printf("BASELINE_DONE bad=%ld\n",bad); return bad?2:0;
}
'''
with open(os.path.join(WORK, "peer.cpp"), "w") as f: f.write(peer_src)
with open(os.path.join(WORK, "base.cpp"), "w") as f: f.write(base_src)

results = {"peer_build_rc": -1, "peer_rc": -1, "base_build_rc": -1, "base_rc": -1}
progress("peer", 1, 5, "build-peer-probe")
results["peer_build_rc"] = run(f"cd {WORK} && /opt/rocm/bin/hipcc --offload-arch=gfx1010 --offload-arch=gfx1201 --offload-arch=gfx1036 -o peer peer.cpp 2>&1 | tail -5", timeout=300)
if results["peer_build_rc"] == 0:
    progress("peer", 2, 5, "run-peer-query-no-launch")
    results["peer_rc"] = run(f"cd {WORK} && timeout 60 ./peer", timeout=90)
progress("baseline", 3, 5, "build-baseline-gfx1010")
results["base_build_rc"] = run(f"cd {WORK} && /opt/rocm/bin/hipcc --offload-arch=gfx1010 -o base base.cpp 2>&1 | tail -5", timeout=300)
if results["base_build_rc"] == 0:
    progress("baseline", 4, 5, "run-baseline-HVD1")
    results["base_rc"] = run(f"cd {WORK} && timeout 120 ./base", timeout=150, env_extra={"HIP_VISIBLE_DEVICES": "1"})
run("rocm-smi --showclocks --showpower 2>/dev/null | head -20")
run("sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true")
progress("done", 5, 5, "step1-complete")
print("Q2S1 RESULTS " + json.dumps(results), flush=True)
print(f"VERDICT Q2-STEP1: peer_rc={results['peer_rc']} base_rc={results['base_rc']} (see PEER lines + BASELINE line above)", flush=True)
