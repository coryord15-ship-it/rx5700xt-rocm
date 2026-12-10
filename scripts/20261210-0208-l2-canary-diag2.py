import json, os, subprocess, sys

HOME = os.path.expanduser("~")
HIPCC = "/opt/rocm/bin/hipcc"

def run(cmd, timeout=120, env=None):
    print("$", cmd, flush=True)
    e = dict(os.environ); e.update(env or {})
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        out = (r.stdout + r.stderr).strip()
        print(out[-3500:] if out else "(no output)", flush=True)
        print(f"rc={r.returncode}", flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {timeout}s (HANG verdict for this step; job continues)", flush=True)
        return -999, ""

# step 0: queue.json
print("PROGRESS label=queue done=0 total=1 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 02:08 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: canary segfault x2 (test 91/92). Diag 1 (test 93): ALL arches fail at the same offset in libamdhip64 - HIP runtime broken globally, not gfx1010."},
  {"name": "L2-diag2 crash localization", "status": "running", "note": "unbuffered step prints between HIP calls, addr2line on libamdhip64 offset 439634, gdb bt if present, /dev/kfd + groups + ldd/env checks"},
  {"name": "L1 probe 3: torch source build gfx1010", "status": "queued", "note": "behind the HIP diagnosis - pointless until HIP runs a trivial kernel"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": ""},
  {"name": "L4 Tensile generation gfx1010 only", "status": "queued", "note": "5700 XT only per Cory"},
  {"name": "L1 torch probes 1-2", "status": "done", "note": "both failed: wheel+override route dead on gfx1010"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -a; head -2 /etc/os-release; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/rocm-smi --showproductname 2>/dev/null | grep -E 'Card Series'; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20")

print("PROGRESS label=diag2 done=1 total=6 value=access-and-libs", flush=True)
run("id; groups; ls -l /dev/kfd /dev/dri/render* 2>&1 | head; echo ---; env | grep -iE '^(LD_|HIP|HSA|ROCM|CUDA)' ; echo ---; ls -l /opt/rocm/lib/libamdhip64.so* 2>/dev/null; md5sum /opt/rocm/lib/libamdhip64.so.7.2.70204 2>/dev/null")
run("/opt/rocm/bin/rocminfo > /tmp/rocminfo.txt 2>&1; echo rocminfo rc=$?; grep -cE 'gfx' /tmp/rocminfo.txt; grep -E 'Name:|Marketing' /tmp/rocminfo.txt | head -12", timeout=60)

print("PROGRESS label=diag2 done=2 total=6 value=addr2line-offset", flush=True)
# dmesg (test 93) showed GPF in libamdhip64.so.7.2.70204 at offset 439634 (hex 0x439634?) - try both readings
run("for off in 0x439634 439634; do echo == addr2line $off; addr2line -f -C -e /opt/rocm/lib/libamdhip64.so.7.2.70204 $off 2>&1 | head -4; done; echo ---; nm -D -C /opt/rocm/lib/libamdhip64.so.7.2.70204 2>/dev/null | sort | awk '$1 <= \"0000000000439634\"' | tail -3")

print("PROGRESS label=diag2 done=3 total=6 value=step-probe-build", flush=True)
probe_dir = os.path.join(HOME, "joe-link", "canary")
os.makedirs(probe_dir, exist_ok=True)
cpp = r"""
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
__global__ void addk(float* a, float* b, float* c, int n){int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) c[i]=a[i]+b[i];}
int main(){
  setvbuf(stdout, NULL, _IONBF, 0);
  printf("STEP 0 entered main\n");
  int ndev=0; hipError_t e=hipGetDeviceCount(&ndev);
  printf("STEP 1 hipGetDeviceCount rc=%d ndev=%d\n", (int)e, ndev);
  if(e!=hipSuccess) return 2;
  int target=-1;
  for(int i=0;i<ndev;i++){ hipDeviceProp_t p; hipGetDeviceProperties(&p,i);
    printf("STEP 2 device %d: %s arch=%s\n", i, p.name, p.gcnArchName);
    if(strncmp(p.gcnArchName,"gfx1010",7)==0) target=i; }
  if(target<0){ printf("STEP FAIL no gfx1010\n"); return 3; }
  printf("STEP 3 target=%d, hipSetDevice\n", target);
  e=hipSetDevice(target); printf("STEP 3b hipSetDevice rc=%d\n", (int)e);
  int n=1024; float *da,*db,*dc;
  e=hipMalloc(&da,n*4); printf("STEP 4 hipMalloc a rc=%d\n", (int)e);
  e=hipMalloc(&db,n*4); printf("STEP 4b hipMalloc b rc=%d\n", (int)e);
  e=hipMalloc(&dc,n*4); printf("STEP 4c hipMalloc c rc=%d\n", (int)e);
  float* h=new float[n]; for(int i=0;i<n;i++) h[i]=1.0f;
  e=hipMemcpy(da,h,n*4,hipMemcpyHostToDevice); printf("STEP 5 memcpy H2D rc=%d\n", (int)e);
  e=hipMemcpy(db,h,n*4,hipMemcpyHostToDevice); printf("STEP 5b memcpy H2D rc=%d\n", (int)e);
  printf("STEP 6 launching kernel\n");
  addk<<<4,256>>>(da,db,dc,n);
  e=hipGetLastError(); printf("STEP 6b launch lastError rc=%d\n", (int)e);
  e=hipDeviceSynchronize(); printf("STEP 7 sync rc=%d (%s)\n", (int)e, hipGetErrorString(e));
  if(e!=hipSuccess) return 4;
  e=hipMemcpy(h,dc,n*4,hipMemcpyDeviceToHost); printf("STEP 8 memcpy D2H rc=%d\n", (int)e);
  if(h[0]!=2.0f || h[n-1]!=2.0f){ printf("STEP FAIL wrong result %f\n", h[0]); return 5; }
  printf("PROBE OK gfx1010 device %d launched and verified\n", target);
  return 0;
}
"""
src = os.path.join(probe_dir, "probe.cpp")
with open(src, "w") as f: f.write(cpp)
binp = os.path.join(probe_dir, "probe-gfx1010")
rc, _ = run(f"{HIPCC} -O2 --offload-arch=gfx1010 {src} -o {binp}", timeout=300)
run(f"ldd {binp} 2>&1 | head -20", timeout=60)

print("PROGRESS label=diag2 done=4 total=6 value=step-probe-run", flush=True)
probe_rc, probe_out = (None, "")
if rc == 0:
    probe_rc, probe_out = run(binp, timeout=60)
print("PROBE rc:", probe_rc, flush=True)

print("PROGRESS label=diag2 done=5 total=6 value=gdb-and-variations", flush=True)
if rc == 0 and probe_rc not in (0,):
    run("which gdb; if which gdb >/dev/null; then gdb -batch -ex run -ex bt -ex 'info registers rip' --args " + binp + " 2>&1 | tail -30; else echo NO-GDB; fi", timeout=180)
    run(f"HIP_VISIBLE_DEVICES=0 {binp}; echo hvd0 rc=$?", timeout=60)
    run(f"LD_BIND_NOW=1 {binp}; echo bindnow rc=$?", timeout=60)

print("PROGRESS label=diag2 done=6 total=6 value=dmesg-after", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -iE 'traps|general protection' | tail -6; echo dmesg-done", timeout=60)
last_step = ""
for line in probe_out.splitlines():
    if line.startswith("STEP") or line.startswith("PROBE"):
        last_step = line
print("LAST STEP REACHED:", last_step if last_step else "(none - crashed before/at STEP 0 or output lost)", flush=True)
print(f"VERDICT DIAG2 probe_rc={probe_rc} last_step='{last_step}' - crash localized to the HIP call AFTER the last printed STEP; addr2line/gdb output above names the faulting function in libamdhip64 if resolvable.", flush=True)
print("PROGRESS label=done done=6 total=6 value=diag2-complete", flush=True)
