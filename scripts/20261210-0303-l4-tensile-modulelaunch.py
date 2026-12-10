import json, os, subprocess

HOME = os.path.expanduser("~")

def run(cmd, timeout=120, cap=1200, env_extra=None):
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
q = {"updated": "2026-12-10 03:03 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: HIP launch fault = gfx1201 co-visible poisons gfx1010 launch (test 97); workaround HVD=1 proven on hand kernels + custom GEMM (test 99)"},
  {"name": "L4-step11 V4 + module-load + logging", "status": "done", "note": "test 110: hsaco MODULE LOAD OK; V5 and V4 rocBLAS load tests both segfault at sgemm launch; V5 HIP log: 'No compatible code objects found for gfx1010:xnack-' on a fatbin launch inside the crash path"},
  {"name": "L4-step12 module-LAUNCH isolation", "status": "running", "note": "hand kernel via hipModuleLaunchKernel (verified) vs generated-kernel GetFunction vs rocBLAS arm + dmesg offset"},
  {"name": "L1 probe 3: torch source build gfx1010", "status": "queued", "note": "behind L4; HIP workaround HVD=1 now known"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": ""},
  {"name": "L4 Tensile generation gfx1010 only", "status": "queued", "note": "5700 XT only per Cory"},
  {"name": "L1 torch probes 1-2", "status": "done", "note": "both failed: wheel+override route dead on gfx1010"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -8", cap=700)

TRIAL = os.path.join(HOME, "tensile-gfx1010-trial")
OUTM = os.path.join(TRIAL, "out-msgpack")
results = {}
HVD1 = {"HIP_VISIBLE_DEVICES": "1"}

# --- Build 1: hand kernel as a standalone code object + module-launch loader (VERIFIED launch test)
print("PROGRESS label=l4ml done=1 total=5 value=hand-module-launch", flush=True)
kern = r'''
#include <hip/hip_runtime.h>
extern "C" __global__ void vecadd(const float* a, const float* b, float* c, int n){
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if(i < n) c[i] = a[i] + b[i];
}
'''
open("/tmp/vecadd.cpp", "w").write(kern)
rc_k, _ = run("/opt/rocm/bin/hipcc --cuda-device-only --offload-arch=gfx1010 -o /tmp/vecadd.hsaco /tmp/vecadd.cpp 2>&1 | tail -3; ls -la /tmp/vecadd.hsaco", timeout=240, cap=500)
results["hand_hsaco_build_rc"] = rc_k

loader = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
int main(int argc, char** argv){
 setvbuf(stdout, NULL, _IONBF, 0);
 printf("LSTEP 0 start file=%s func=%s\n", argv[1], argv[2]);
 int ndev=0; hipError_t e = hipGetDeviceCount(&ndev); printf("LSTEP 1 count rc=%d ndev=%d\n", (int)e, ndev);
 e = hipSetDevice(0); printf("LSTEP 2 setdevice rc=%d\n", (int)e);
 hipModule_t mod = nullptr;
 e = hipModuleLoad(&mod, argv[1]); printf("LSTEP 3 moduleload rc=%d err=%s\n", (int)e, hipGetErrorString(e));
 if(e != hipSuccess) return 5;
 hipFunction_t fn = nullptr;
 e = hipModuleGetFunction(&fn, mod, argv[2]); printf("LSTEP 4 getfunction rc=%d fn=%p err=%s\n", (int)e, (void*)fn, hipGetErrorString(e));
 if(e != hipSuccess){ printf("GETFUNCTION FAILED - load-only verdict\n"); return 6; }
 if(strcmp(argv[2], "vecadd") != 0){ printf("LSTEP 5 getfunction-only arm done\nMODULE GETFUNCTION OK\n"); return 0; }
 const int n = 256; float ha[256], hb[256], hc[256];
 for(int i=0;i<n;i++){ ha[i]=i*0.5f; hb[i]=100.0f-i; }
 float *da=nullptr,*db=nullptr,*dc=nullptr;
 hipMalloc(&da, sizeof(ha)); hipMalloc(&db, sizeof(hb)); hipMalloc(&dc, sizeof(hc));
 hipMemcpy(da, ha, sizeof(ha), hipMemcpyHostToDevice); hipMemcpy(db, hb, sizeof(hb), hipMemcpyHostToDevice);
 void* args[] = {&da, &db, &dc, (void*)&n};
 printf("LSTEP 5 launching via hipModuleLaunchKernel\n");
 e = hipModuleLaunchKernel(fn, 1,1,1, 256,1,1, 0, 0, args, nullptr);
 printf("LSTEP 6 launch rc=%d err=%s\n", (int)e, hipGetErrorString(e));
 e = hipDeviceSynchronize(); printf("LSTEP 7 sync rc=%d err=%s\n", (int)e, hipGetErrorString(e));
 hipMemcpy(hc, dc, sizeof(hc), hipMemcpyDeviceToHost);
 int bad=0; for(int i=0;i<n;i++){ float want=ha[i]+hb[i]; if(hc[i]!=want) bad++; }
 printf("LSTEP 8 verify bad=%d hc0=%f want=%f\n", bad, hc[0], ha[0]+hb[0]);
 printf(bad==0 ? "MODULE LAUNCH VERIFIED\n" : "MODULE LAUNCH WRONG RESULTS\n");
 return bad==0 ? 0 : 7;
}
'''
open("/tmp/modlaunch.cpp", "w").write(loader)
rc_l, _ = run("/opt/rocm/bin/hipcc -O2 /tmp/modlaunch.cpp -o /tmp/modlaunch 2>&1 | tail -2; ls -la /tmp/modlaunch", timeout=240, cap=500)
results["loader_build_rc"] = rc_l
if rc_k == 0 and rc_l == 0:
    rc_h, out_h = run("timeout 120 /tmp/modlaunch /tmp/vecadd.hsaco vecadd", timeout=150, cap=1000, env_extra=HVD1)
    results["hand_module_launch"] = {"rc": rc_h, "verified": "MODULE LAUNCH VERIFIED" in out_h, "tail": out_h[-450:]}

# --- Arm 2: generated .co — extract first kernel symbol, module-load + GetFunction (no launch: Tensile args are complex)
print("PROGRESS label=l4ml done=2 total=5 value=generated-getfunction", flush=True)
rc_ls, out_ls = run(f"ls {OUTM}/library/gfx1010/*.co 2>/dev/null | head -3; ls {OUTM}/library/gfx1010/*.co 2>/dev/null | wc -l", cap=500)
co_files = [l.strip() for l in out_ls.splitlines() if l.strip().endswith(".co")]
if co_files:
    co = co_files[0]
    results["generated_co"] = co.split("/")[-1][:120]
    rc_nm, out_nm = run(f"/opt/rocm/llvm/bin/llvm-objdump --syms {co} 2>/dev/null | grep -i func | head -5; /opt/rocm/llvm/bin/llvm-nm {co} 2>/dev/null | head -5", cap=700)
    # kernel names in Tensile .co are the long Cijk_... symbol; take the longest token from objdump output
    sym = ""
    for line in out_nm.splitlines():
        for tok in line.replace(",", " ").split():
            if tok.startswith("Cijk") and len(tok) > len(sym):
                sym = tok
    results["generated_symbol_found"] = bool(sym)
    if sym:
        rc_g, out_g = run(f"timeout 120 /tmp/modlaunch {co} {sym}", timeout=150, cap=900, env_extra=HVD1)
        results["generated_getfunction"] = {"rc": rc_g, "ok": "MODULE GETFUNCTION OK" in out_g, "tail": out_g[-400:]}
    else:
        print("no Cijk symbol parsed from objdump output", flush=True)
else:
    print("no .co files found", flush=True)

# --- Arm 3: rocBLAS SGEMM arm rebuilt in-job (step probe), V5 libpath, for the dmesg/fault comparison
print("PROGRESS label=l4ml done=3 total=5 value=rocblas-arm", flush=True)
rb = r'''
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cstdio>
#include <vector>
int main(){
 setvbuf(stdout, NULL, _IONBF, 0);
 printf("STEP 0 start\n");
 int ndev=0; hipError_t e = hipGetDeviceCount(&ndev); printf("STEP 1 count rc=%d ndev=%d\n", (int)e, ndev);
 hipDeviceProp_t p; hipGetDeviceProperties(&p, 0); printf("STEP 2 dev0=%s\n", p.gcnArchName);
 rocblas_handle h; rocblas_status s = rocblas_create_handle(&h); printf("STEP 3 create rc=%d\n", (int)s);
 const int M=512,N=512,K=512; float *da,*db,*dc;
 hipMalloc(&da, (size_t)M*K*4); hipMalloc(&db, (size_t)K*N*4); hipMalloc(&dc, (size_t)M*N*4);
 std::vector<float> ha((size_t)M*K, 0.5f), hb((size_t)K*N, 0.25f);
 hipMemcpy(da, ha.data(), ha.size()*4, hipMemcpyHostToDevice); hipMemcpy(db, hb.data(), hb.size()*4, hipMemcpyHostToDevice);
 printf("STEP 4 malloc done\nSTEP 5 memcpy done - launching sgemm\n");
 float alpha=1.0f, beta=0.0f;
 s = rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, M, N, K, &alpha, da, M, db, K, &beta, dc, M);
 printf("STEP 6 sgemm rc=%d\n", (int)s);
 e = hipDeviceSynchronize(); printf("STEP 7 sync rc=%d\n", (int)e);
 std::vector<float> hc((size_t)M*N); hipMemcpy(hc.data(), dc, hc.size()*4, hipMemcpyDeviceToHost);
 printf("STEP 8 c0=%f want=%f\n", hc[0], 0.5f*0.25f*K);
 printf(hc[0]==0.5f*0.25f*K ? "VERIFIED\n" : "WRONG\n");
 return 0;
}
'''
open("/tmp/rb_step.cpp", "w").write(rb)
rc_rb, _ = run("/opt/rocm/bin/hipcc -O2 /tmp/rb_step.cpp -o /tmp/rb_step -lrocblas 2>&1 | tail -2; ls -la /tmp/rb_step", timeout=240, cap=500)
results["rb_build_rc"] = rc_rb
if rc_rb == 0:
    rc_s, out_s = run("timeout 120 /tmp/rb_step", timeout=150, cap=900,
                      env_extra={"HIP_VISIBLE_DEVICES": "1", "ROCBLAS_TENSILE_LIBPATH": os.path.join(OUTM, "library", "gfx1010")})
    results["rocblas_v5"] = {"rc": rc_s, "verified": "VERIFIED" in out_s, "tail": out_s[-400:]}

print("PROGRESS label=l4ml done=4 total=5 value=dmesg-check", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -iE 'rb_step|modlaunch|segfault|general protection' | tail -6", cap=900)

print(f"L4ML RESULTS {json.dumps(results)[:1500]}", flush=True)
print("PROGRESS label=l4ml done=5 total=5 value=clocks-end", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -8", cap=500)
print("VERDICT L4-ML complete - hand module-launch / generated GetFunction / rocBLAS arm recorded. Nothing installed into /opt/rocm.", flush=True)
print("PROGRESS label=done done=5 total=5 value=l4ml-complete", flush=True)
