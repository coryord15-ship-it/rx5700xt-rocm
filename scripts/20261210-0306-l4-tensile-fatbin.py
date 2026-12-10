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
q = {"updated": "2026-12-10 03:06 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: HIP launch fault = gfx1201 co-visible poisons gfx1010 launch (test 97); workaround HVD=1 proven on hand kernels + custom GEMM (test 99)"},
  {"name": "L4-step12 module-LAUNCH isolation", "status": "done", "note": "test 111: hand kernel via hipModuleLaunchKernel VERIFIED rc=0 bad=0 under HVD=1; generated .co symbol parse FAILED (script defect, GetFunction not attempted); rocBLAS arm rc=139 at sgemm launch, same dmesg offset in libamdhip64"},
  {"name": "L4-step13 fatbin + generated GetFunction", "status": "running", "note": "fixed symbol extraction + GetFunction on generated .co; rocBLAS HIP-log kernel-name capture; HSA_XNACK=1 arm; small-size 64^3 sgemm arm"},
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
LIBPATH = os.path.join(OUTM, "library", "gfx1010")
results = {}
HVD1 = {"HIP_VISIBLE_DEVICES": "1"}

# --- Rebuild the module loader (same source as step12)
print("PROGRESS label=l4fb done=1 total=5 value=rebuild-loader", flush=True)
loader = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
int main(int argc, char** argv){
 setvbuf(stdout, NULL, _IONBF, 0);
 printf("LSTEP 0 start func=%s\n", argv[2]);
 int ndev=0; hipError_t e = hipGetDeviceCount(&ndev); printf("LSTEP 1 count rc=%d ndev=%d\n", (int)e, ndev);
 e = hipSetDevice(0); printf("LSTEP 2 setdevice rc=%d\n", (int)e);
 hipModule_t mod = nullptr;
 e = hipModuleLoad(&mod, argv[1]); printf("LSTEP 3 moduleload rc=%d err=%s\n", (int)e, hipGetErrorString(e));
 if(e != hipSuccess) return 5;
 hipFunction_t fn = nullptr;
 e = hipModuleGetFunction(&fn, mod, argv[2]); printf("LSTEP 4 getfunction rc=%d fn=%p err=%s\n", (int)e, (void*)fn, hipGetErrorString(e));
 if(e != hipSuccess){ printf("GETFUNCTION FAILED\n"); return 6; }
 printf("MODULE GETFUNCTION OK\n");
 return 0;
}
'''
open("/tmp/modload2.cpp", "w").write(loader)
rc_l, _ = run("/opt/rocm/bin/hipcc -O2 /tmp/modload2.cpp -o /tmp/modload2 2>&1 | tail -2; ls -la /tmp/modload2", timeout=240, cap=400)
results["loader_build_rc"] = rc_l

# --- Arm A: generated .co symbol extraction, FIXED (quoted path, multiple tools)
print("PROGRESS label=l4fb done=2 total=5 value=generated-symbol-fixed", flush=True)
rc_ls, out_ls = run(f"ls '{LIBPATH}'/*.co 2>/dev/null | head -1", cap=300)
co = out_ls.splitlines()[0].strip() if out_ls.splitlines() else ""
results["generated_co"] = co.split("/")[-1][:100] if co else ""
sym = ""
if co and rc_l == 0:
    rc_s1, out_s1 = run(f"/opt/rocm/llvm/bin/llvm-objdump --syms '{co}' 2>&1 | head -20", cap=900)
    rc_s2, out_s2 = run(f"/opt/rocm/llvm/bin/llvm-nm '{co}' 2>&1 | head -10; strings '{co}' 2>/dev/null | grep -o 'Cijk_[A-Za-z0-9_]*' | sort -u | head -5", cap=900)
    for src in (out_s1, out_s2):
        for tok in src.replace(",", " ").replace(":", " ").split():
            t = tok.strip()
            if t.startswith("Cijk") and len(t) > len(sym):
                sym = t
    results["generated_symbol"] = sym[:120]
    results["generated_symbol_found"] = bool(sym)
    if sym:
        rc_g, out_g = run(f"timeout 120 /tmp/modload2 '{co}' '{sym}'", timeout=150, cap=800, env_extra=HVD1)
        results["generated_getfunction"] = {"rc": rc_g, "ok": "MODULE GETFUNCTION OK" in out_g, "tail": out_g[-350:]}
    else:
        print("STILL no Cijk symbol parsed - recording raw tool output above as evidence", flush=True)
else:
    print("no .co or loader build failed", flush=True)

# --- rocBLAS STEP smoke with size argument, rebuilt in-job
print("PROGRESS label=l4fb done=3 total=5 value=rocblas-arms", flush=True)
rb = r'''
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc, char** argv){
 setvbuf(stdout, NULL, _IONBF, 0);
 int SZ = argc > 1 ? atoi(argv[1]) : 512;
 printf("STEP 0 start size=%d\n", SZ);
 int ndev=0; hipError_t e = hipGetDeviceCount(&ndev); printf("STEP 1 count rc=%d ndev=%d\n", (int)e, ndev);
 hipDeviceProp_t p; hipGetDeviceProperties(&p, 0); printf("STEP 2 dev0=%s\n", p.gcnArchName);
 rocblas_handle h; rocblas_status s = rocblas_create_handle(&h); printf("STEP 3 create rc=%d\n", (int)s);
 const int M=SZ,N=SZ,K=SZ; float *da,*db,*dc;
 hipMalloc(&da, (size_t)M*K*4); hipMalloc(&db, (size_t)K*N*4); hipMalloc(&dc, (size_t)M*N*4);
 std::vector<float> ha((size_t)M*K, 0.5f), hb((size_t)K*N, 0.25f);
 hipMemcpy(da, ha.data(), ha.size()*4, hipMemcpyHostToDevice); hipMemcpy(db, hb.data(), hb.size()*4, hipMemcpyHostToDevice);
 printf("STEP 4 malloc done\nSTEP 5 memcpy done - launching sgemm\n");
 float alpha=1.0f, beta=0.0f;
 s = rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, M, N, K, &alpha, da, M, db, K, &beta, dc, M);
 printf("STEP 6 sgemm rc=%d\n", (int)s);
 e = hipDeviceSynchronize(); printf("STEP 7 sync rc=%d\n", (int)e);
 std::vector<float> hc((size_t)M*N); hipMemcpy(hc.data(), dc, hc.size()*4, hipMemcpyDeviceToHost);
 float want = 0.5f*0.25f*K;
 printf("STEP 8 c0=%f want=%f\n", hc[0], want);
 printf(hc[0]==want ? "VERIFIED\n" : "WRONG\n");
 return 0;
}
'''
open("/tmp/rb_sz.cpp", "w").write(rb)
rc_rb, _ = run("/opt/rocm/bin/hipcc -O2 /tmp/rb_sz.cpp -o /tmp/rb_sz -lrocblas 2>&1 | tail -2; ls -la /tmp/rb_sz", timeout=240, cap=400)
results["rb_build_rc"] = rc_rb
if rc_rb == 0:
    base = {"HIP_VISIBLE_DEVICES": "1", "ROCBLAS_TENSILE_LIBPATH": LIBPATH}
    # Arm B: HIP/AMD logging at 512 - capture the kernel name / fatbin lines before the crash
    env_log = dict(base); env_log.update({"AMD_LOG_LEVEL": "3", "HIP_LOG_API": "1"})
    rc_b, out_b = run("timeout 120 /tmp/rb_sz 512 > /tmp/rb_log.txt 2>&1; echo EXIT=$?; grep -iE 'fatbin|kernel|Cijk|launch' /tmp/rb_log.txt | tail -8; tail -4 /tmp/rb_log.txt", timeout=150, cap=1100, env_extra=env_log)
    results["rocblas_log_arm_rc"] = rc_b
    # Arm C: HSA_XNACK=1
    env_x = dict(base); env_x.update({"HSA_XNACK": "1"})
    rc_c, out_c = run("timeout 120 /tmp/rb_sz 512", timeout=150, cap=700, env_extra=env_x)
    results["rocblas_xnack1"] = {"rc": rc_c, "verified": "VERIFIED" in out_c, "tail": out_c[-300:]}
    # Arm D: small size 64 (may select a different solution path)
    rc_d, out_d = run("timeout 120 /tmp/rb_sz 64", timeout=150, cap=700, env_extra=base)
    results["rocblas_64"] = {"rc": rc_d, "verified": "VERIFIED" in out_d, "tail": out_d[-300:]}

print("PROGRESS label=l4fb done=4 total=5 value=dmesg-check", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -iE 'rb_sz|general protection' | tail -4", cap=700)

print(f"L4FB RESULTS {json.dumps(results)[:1500]}", flush=True)
print("PROGRESS label=l4fb done=5 total=5 value=clocks-end", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -8", cap=500)
print("VERDICT L4-FB complete - generated GetFunction / rocBLAS log / xnack / small-size arms recorded. Nothing installed into /opt/rocm.", flush=True)
print("PROGRESS label=done done=5 total=5 value=l4fb-complete", flush=True)
