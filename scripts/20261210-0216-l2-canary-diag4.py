import json, os, subprocess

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
q = {"updated": "2026-12-10 02:16 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: canary segfault x2 (tests 91/92)."},
  {"name": "L2-diag3 per-device launch isolation", "status": "done", "note": "test 95: gfx1201 LAUNCH OK; gfx1010 + gfx1036 segfault at launch, all variants"},
  {"name": "L2-diag4 launch split: code-object / visibility / OpenCL", "status": "running", "note": "gfx1010: -mcode-object-version variants, HIP_VISIBLE_DEVICES isolation, OpenCL launch test (HIP vs driver/HSA split)"},
  {"name": "L1 probe 3: torch source build gfx1010", "status": "queued", "note": "behind the HIP diagnosis"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": ""},
  {"name": "L4 Tensile generation gfx1010 only", "status": "queued", "note": "5700 XT only per Cory"},
  {"name": "L1 torch probes 1-2", "status": "done", "note": "both failed: wheel+override route dead on gfx1010"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -a; head -2 /etc/os-release; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:|Marketing Name' | head -20; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -12")

probe_dir = os.path.join(HOME, "joe-link", "canary")
os.makedirs(probe_dir, exist_ok=True)
src = os.path.join(probe_dir, "probe2.cpp")
if not os.path.exists(src):
    print("probe2.cpp MISSING - cannot continue HIP arms", flush=True)

results = {}
total = 6
idx = 0

def hip_arm(label, arch, want, extra_flags="", env=None):
    global idx
    print(f"PROGRESS label=diag4 done={idx} total={total} value={label}", flush=True)
    idx += 1
    binp = os.path.join(probe_dir, f"probe4-{label}")
    rc, _ = run(f"{HIPCC} -O2 --offload-arch={arch} {extra_flags} {src} -o {binp}", timeout=300)
    if rc != 0:
        results[label] = f"BUILD FAIL rc={rc}"
        print(f"ARM {label}: {results[label]}", flush=True)
        return
    prc, pout = run(binp + " " + want, timeout=60, env=env)
    ok = "PROBE OK" in pout
    results[label] = f"rc={prc} {'LAUNCH OK + verified' if ok else 'FAIL'}"
    print(f"ARM {label}: {results[label]}", flush=True)

# 1-2: single-device visibility isolation (failing device becomes device 0, alone)
hip_arm("gfx1010-only-visible", "gfx1010", "gfx1010", env={"HIP_VISIBLE_DEVICES": "1"})
hip_arm("gfx1036-only-visible", "gfx1036", "gfx1036", env={"HIP_VISIBLE_DEVICES": "2"})
# 3-4: code-object version variants on gfx1010
hip_arm("gfx1010-cov4", "gfx1010", "gfx1010", extra_flags="-mcode-object-version=4")
hip_arm("gfx1010-cov6", "gfx1010", "gfx1010", extra_flags="-mcode-object-version=6")

# 5-6: OpenCL launch on 5700 XT and iGPU (non-HIP route: splits HIP runtime vs driver/HSA)
print(f"PROGRESS label=diag4 done={idx} total={total} value=opencl-build", flush=True)
idx += 1
cl_src = os.path.join(probe_dir, "clprobe.c")
cl_code = r"""
#include <CL/cl.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
static const char* KSRC = "__kernel void addk(__global float* a, __global float* b, __global float* c){int i=get_global_id(0); c[i]=a[i]+b[i];}";
int main(int argc, char** argv){
  setvbuf(stdout, NULL, _IONBF, 0);
  const char* want = argc>1 ? argv[1] : "5700";
  cl_uint np=0; clGetPlatformIDs(0,NULL,&np);
  printf("CL platforms=%u\n", np);
  cl_platform_id plats[4]; clGetPlatformIDs(np>4?4:np, plats, NULL);
  cl_device_id found=NULL; cl_context ctx=NULL;
  for(cl_uint pi=0; pi<np && pi<4 && !found; pi++){
    cl_uint nd=0; clGetDeviceIDs(plats[pi], CL_DEVICE_TYPE_GPU, 0, NULL, &nd);
    cl_device_id devs[8]; if(nd>8) nd=8;
    clGetDeviceIDs(plats[pi], CL_DEVICE_TYPE_GPU, nd, devs, NULL);
    for(cl_uint di=0; di<nd; di++){
      char name[256]; clGetDeviceInfo(devs[di], CL_DEVICE_NAME, sizeof(name), name, NULL);
      printf("CL device: %s\n", name);
      if(strstr(name, want)){ found=devs[di]; cl_int e; ctx=clCreateContext(NULL,1,&found,NULL,NULL,&e); printf("CL ctx rc=%d\n",(int)e); }
    }
  }
  if(!found){ printf("CL FAIL no device matching %s\n", want); return 3; }
  cl_int e; cl_command_queue q=clCreateCommandQueueWithProperties(ctx, found, NULL, &e); printf("CL queue rc=%d\n",(int)e);
  int n=1024; float* h=(float*)malloc(n*4); for(int i=0;i<n;i++) h[i]=1.0f;
  cl_mem da=clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, n*4, h, &e);
  cl_mem db=clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, n*4, h, &e);
  cl_mem dc=clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, n*4, NULL, &e);
  printf("CL buffers rc=%d\n",(int)e);
  cl_program prog=clCreateProgramWithSource(ctx,1,&KSRC,NULL,&e);
  e=clBuildProgram(prog,1,&found,NULL,NULL,NULL); printf("CL build rc=%d\n",(int)e);
  if(e!=CL_SUCCESS){ char log[2048]; clGetProgramBuildInfo(prog,found,CL_PROGRAM_BUILD_LOG,sizeof(log),log,NULL); printf("CL build log: %s\n", log); return 4; }
  cl_kernel k=clCreateKernel(prog,"addk",&e); printf("CL kernel rc=%d\n",(int)e);
  clSetKernelArg(k,0,sizeof(cl_mem),&da); clSetKernelArg(k,1,sizeof(cl_mem),&db); clSetKernelArg(k,2,sizeof(cl_mem),&dc);
  size_t g=n; e=clEnqueueNDRangeKernel(q,k,1,NULL,&g,NULL,0,NULL,NULL); printf("CL enqueue rc=%d\n",(int)e);
  e=clFinish(q); printf("CL finish rc=%d\n",(int)e);
  if(e!=CL_SUCCESS) return 5;
  e=clEnqueueReadBuffer(q,dc,CL_TRUE,0,n*4,h,0,NULL,NULL); printf("CL readback rc=%d val0=%f valN=%f\n",(int)e,h[0],h[n-1]);
  if(h[0]!=2.0f || h[n-1]!=2.0f) return 6;
  printf("CLPROBE OK %s launched and verified\n", want);
  return 0;
}
"""
with open(cl_src, "w") as f: f.write(cl_code)
cl_bin = os.path.join(probe_dir, "clprobe")
rc, hdr = run("ls /opt/rocm/include/CL/cl.h /opt/rocm/lib/libOpenCL.so* 2>&1; which clinfo 2>&1", timeout=60)
if rc == 0 or "cl.h" in hdr:
    brc, _ = run(f"gcc -O2 -I/opt/rocm/include {cl_src} -o {cl_bin} -L/opt/rocm/lib -lOpenCL -Wl,-rpath,/opt/rocm/lib", timeout=120)
    if brc != 0:
        results["opencl-5700xt"] = f"BUILD FAIL rc={brc}"
        results["opencl-igpu"] = "not run (build failed)"
    else:
        for label, want in [("opencl-5700xt", "5700"), ("opencl-igpu", "Graphics")]:
            print(f"PROGRESS label=diag4 done={idx} total={total} value={label}", flush=True)
            prc, pout = run(cl_bin + " " + want, timeout=60)
            ok = "CLPROBE OK" in pout
            results[label] = f"rc={prc} {'LAUNCH OK + verified' if ok else 'FAIL'}"
            print(f"ARM {label}: {results[label]}", flush=True)
else:
    results["opencl-5700xt"] = "SKIP - no OpenCL headers/lib found in /opt/rocm"
    results["opencl-igpu"] = "SKIP - same"

print(f"PROGRESS label=diag4 done={total} total={total} value=dmesg-after", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -iE 'traps|general protection' | tail -6; echo dmesg-done", timeout=60)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -12")
print("DIAG4 RESULTS:", json.dumps(results), flush=True)
print("VERDICT DIAG4 split complete - see DIAG4 RESULTS: code-object/visibility arms say whether the HIP launch fault on gfx1010/gfx1036 is flag-fixable; the OpenCL arms say whether ANY kernel launch works on those devices (driver/HSA healthy vs broken below HIP).", flush=True)
print("PROGRESS label=done done=6 total=6 value=diag4-complete", flush=True)
