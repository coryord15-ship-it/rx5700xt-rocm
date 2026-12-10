import json, os, subprocess, sys

HOME = os.path.expanduser("~")
HIPCC = "/opt/rocm/bin/hipcc"

def run(cmd, timeout=120, env=None):
    print("$", cmd, flush=True)
    e = dict(os.environ); e.update(env or {})
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        out = (r.stdout + r.stderr).strip()
        print(out[-3000:] if out else "(no output)", flush=True)
        print(f"rc={r.returncode}", flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {timeout}s (HANG verdict for this step; job continues)", flush=True)
        return -999, ""

# step 0: queue.json
print("PROGRESS label=queue done=0 total=1 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 02:12 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: canary segfault x2 (tests 91/92). Diag: HIP launch crashes inside hipHccModuleLaunchKernel (test 94)."},
  {"name": "L2-diag3 per-device launch isolation", "status": "running", "note": "same probe launched on each GPU with its own arch binary (gfx1201/gfx1010/gfx1036) + xnack variants + HSA_ENABLE_SDMA=0 arm on gfx1010"},
  {"name": "L1 probe 3: torch source build gfx1010", "status": "queued", "note": "behind the HIP diagnosis - pointless until HIP launches a trivial kernel"},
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

probe_dir = os.path.join(HOME, "joe-link", "canary")
os.makedirs(probe_dir, exist_ok=True)
cpp = r"""
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
__global__ void addk(float* a, float* b, float* c, int n){int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) c[i]=a[i]+b[i];}
int main(int argc, char** argv){
  setvbuf(stdout, NULL, _IONBF, 0);
  const char* want = argc>1 ? argv[1] : "gfx1010";
  printf("STEP 0 entered main want=%s\n", want);
  int ndev=0; hipError_t e=hipGetDeviceCount(&ndev);
  printf("STEP 1 hipGetDeviceCount rc=%d ndev=%d\n", (int)e, ndev);
  if(e!=hipSuccess) return 2;
  int target=-1;
  for(int i=0;i<ndev;i++){ hipDeviceProp_t p; hipGetDeviceProperties(&p,i);
    printf("STEP 2 device %d: %s arch=%s\n", i, p.name, p.gcnArchName);
    if(strncmp(p.gcnArchName,want,strlen(want))==0) target=i; }
  if(target<0){ printf("STEP FAIL no device matching %s\n", want); return 3; }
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
  printf("PROBE OK %s device %d launched and verified\n", want, target);
  return 0;
}
"""
src = os.path.join(probe_dir, "probe2.cpp")
with open(src, "w") as f: f.write(cpp)

arms = [
    # (label, offload-arch, want-substr, extra env)
    ("gfx1201-9070xt", "gfx1201", "gfx1201", None),
    ("gfx1010-5700xt", "gfx1010", "gfx1010", None),
    ("gfx1036-igpu",   "gfx1036", "gfx1036", None),
    ("gfx1010-xnack-minus", "gfx1010:xnack-", "gfx1010", None),
    ("gfx1010-xnack-plus",  "gfx1010:xnack+", "gfx1010", None),
    ("gfx1010-sdma0", "gfx1010", "gfx1010", {"HSA_ENABLE_SDMA": "0"}),
]
results = {}
total = len(arms)
for idx, (label, arch, want, env) in enumerate(arms):
    print(f"PROGRESS label=diag3 done={idx} total={total} value={label}", flush=True)
    binp = os.path.join(probe_dir, f"probe2-{label}")
    rc, _ = run(f"{HIPCC} -O2 --offload-arch={arch} {src} -o {binp}", timeout=300)
    if rc != 0:
        results[label] = f"BUILD FAIL rc={rc}"
        continue
    prc, pout = run(binp + " " + want, timeout=60, env=env)
    ok = "PROBE OK" in pout
    results[label] = f"rc={prc} {'LAUNCH OK + verified' if ok else 'FAIL'}"
    print(f"ARM {label}: {results[label]}", flush=True)

print(f"PROGRESS label=diag3 done={total} total={total} value=dmesg-after", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -iE 'traps|general protection' | tail -8; echo dmesg-done", timeout=60)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20")
print("DIAG3 RESULTS:", json.dumps(results), flush=True)
print("VERDICT DIAG3 per-device launch isolation complete - see DIAG3 RESULTS above: which devices (if any) can launch a trivial HIP kernel on this ROCm 7.2.4 stack.", flush=True)
print("PROGRESS label=done done=6 total=6 value=diag3-complete", flush=True)
