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
q = {"updated": "2026-12-10 03:00 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: HIP launch fault = gfx1201 co-visible poisons gfx1010 launch (test 97); workaround HVD=1 proven on hand kernels + custom GEMM (test 99)"},
  {"name": "L4-step10 load-test crash localization", "status": "done", "note": "test 109: crash AT sgemm launch (STEP 6), gdb bt in libamdhip64 from rocblas_internal_gemm, both libpath arms rc=139, control rc=134"},
  {"name": "L4-step11 V4 msgpack + module-load + rocBLAS logging", "status": "running", "note": "is the V5 code object / generated kernel at fault, or the rocBLAS launch path?"},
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
OUTV4 = os.path.join(TRIAL, "out-msgpack-v4")
results = {}

# --- Arm 1: rocBLAS logging on the existing V5 library: which solution/kernel is selected before the crash?
print("PROGRESS label=l4v4 done=1 total=5 value=rocblas-logging-v5", flush=True)
logenv = {"HIP_VISIBLE_DEVICES": "1", "ROCBLAS_TENSILE_LIBPATH": os.path.join(OUTM, "library", "gfx1010"),
          "ROCBLAS_LAYER": "7", "ROCBLAS_LOG_LEVEL": "3", "ROCBLAS_LOG_TRACE_LEVEL": "3", "AMD_LOG_LEVEL": "3"}
rc_log, out_log = run("timeout 120 /tmp/rb_step", timeout=150, cap=1400, env_extra=logenv)
results["logging_v5"] = {"rc": rc_log, "tail": out_log[-700:]}

# --- Arm 2: direct HIP module load of a generated hsaco (load only, no launch)
print("PROGRESS label=l4v4 done=2 total=5 value=module-load-test", flush=True)
src = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
int main(int argc, char** argv){
 setvbuf(stdout, NULL, _IONBF, 0);
 printf("MSTEP 0 start file=%s\n", argv[1]);
 int ndev=0; hipError_t e = hipGetDeviceCount(&ndev); printf("MSTEP 1 count rc=%d ndev=%d\n", (int)e, ndev);
 e = hipSetDevice(0); printf("MSTEP 2 setdevice rc=%d\n", (int)e);
 hipModule_t mod = nullptr;
 e = hipModuleLoad(&mod, argv[1]); printf("MSTEP 3 moduleload rc=%d mod=%p err=%s\n", (int)e, (void*)mod, hipGetErrorString(e));
 if(e == hipSuccess && mod){
   unsigned int nfunc = 0;
   // enumerate is not in the runtime API; just report load success and unload
   e = hipModuleUnload(mod); printf("MSTEP 4 unload rc=%d\n", (int)e);
   printf("MODULE LOAD OK\n");
   return 0;
 }
 printf("MODULE LOAD FAILED\n");
 return 5;
}
'''
open("/tmp/modload.cpp", "w").write(src)
rcb, _ = run("/opt/rocm/bin/hipcc -O2 /tmp/modload.cpp -o /tmp/modload 2>&1 | tail -2; ls -la /tmp/modload", timeout=240, cap=500)
results["modload_build_rc"] = rcb
if rcb == 0:
    rc_ls, out_ls = run(f"ls {OUTM}/library/gfx1010/ | head -20; ls {OUTM}/library/gfx1010/*.hsaco 2>/dev/null | head -5", cap=800)
    # the big bundled hsaco from generation
    rc_ml, out_ml = run(f"timeout 120 /tmp/modload {OUTM}/library/gfx1010/Cijk_S.so-000-gfx1010.hsaco", timeout=150, cap=900, env_extra={"HIP_VISIBLE_DEVICES": "1"})
    results["module_load"] = {"rc": rc_ml, "tail": out_ml[-500:]}

# --- Arm 3: regenerate msgpack with --code-object-version=V4 and load-test it
print("PROGRESS label=l4v4 done=3 total=5 value=gen-v4-msgpack", flush=True)
venv_py = os.path.join(HOME, "tensile-venv", "bin", "python3")
tensile_bin = os.path.join(HOME, "src/rocm-libraries/shared/tensile/Tensile/bin/TensileCreateLibrary")
logic = os.path.join(TRIAL, "logic2")
gen_cmd = (f"cd {TRIAL} && timeout 900 {venv_py} {tensile_bin} --architecture=gfx1010 "
           f"--library-format=msgpack --code-object-version=V4 --no-enumerate "
           f"{logic} {OUTV4} HIP 2>&1 | tail -6; ls {OUTV4}/library/gfx1010/TensileLibrary.dat 2>/dev/null; "
           f"find {OUTV4} -type f | wc -l")
rc_gen, out_gen = run(gen_cmd, timeout=1000, cap=900)
results["gen_v4_rc"] = rc_gen
results["gen_v4_tail"] = out_gen[-400:]

print("PROGRESS label=l4v4 done=4 total=5 value=loadtest-v4", flush=True)
if os.path.exists(os.path.join(OUTV4, "library", "gfx1010", "TensileLibrary.dat")):
    rc_v4, out_v4 = run("timeout 120 /tmp/rb_step", timeout=150, cap=1000,
                        env_extra={"HIP_VISIBLE_DEVICES": "1", "ROCBLAS_TENSILE_LIBPATH": os.path.join(OUTV4, "library", "gfx1010")})
    results["loadtest_v4"] = {"rc": rc_v4, "verified": "VERIFIED" in out_v4, "tail": out_v4[-500:]}
else:
    results["loadtest_v4"] = "no-dat-generated"
    print("no V4 TensileLibrary.dat - load test skipped", flush=True)

print(f"L4V4 RESULTS {json.dumps(results)[:1500]}", flush=True)
print("PROGRESS label=l4v4 done=5 total=5 value=clocks-end", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -8", cap=500)
print("VERDICT L4-V4 complete - logging / module-load / V4 generation+loadtest recorded. Nothing installed into /opt/rocm.", flush=True)
print("PROGRESS label=done done=5 total=5 value=l4v4-complete", flush=True)
