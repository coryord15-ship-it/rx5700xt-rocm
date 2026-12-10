import json, os, re, subprocess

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
q = {"updated": "2026-12-10 02:55 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: HIP launch fault = gfx1201 co-visible poisons gfx1010 launch (test 97); workaround HVD=1 proven on hand kernels + custom GEMM (test 99)"},
  {"name": "L4-step8 rocBLAS load test of generated YAML library", "status": "done", "note": "test 107: all arms abort rc=134 - rocBLAS wants TensileLibrary.dat, generated library is YAML-only"},
  {"name": "L4-step9 msgpack regeneration + load test", "status": "running", "note": "regenerate with --library-format=msgpack (venv has msgpack), inventory for TensileLibrary.dat, then rocBLAS SGEMM load test under HVD=1 if a .dat exists"},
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
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; ~/tensile-venv/bin/python -c \"import msgpack; print('msgpack', msgpack.version)\"; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -8", cap=700)

TRIAL = os.path.join(HOME, "tensile-gfx1010-trial")
VENVPY = os.path.join(HOME, "tensile-venv", "bin", "python")
LOGIC = os.path.join(TRIAL, "logic2")
results = {}

print("PROGRESS label=l4msgpack done=0 total=5 value=help-check", flush=True)
rc, helpout = run(f"cd ~/src/rocm-libraries/shared/tensile && {VENVPY} Tensile/bin/TensileCreateLibrary --help 2>&1 | grep -A3 -i 'library-format'", timeout=120, cap=800)
results["help_library_format_seen"] = "library-format" in helpout

print("PROGRESS label=l4msgpack done=1 total=5 value=generate-msgpack", flush=True)
out_dir = os.path.join(TRIAL, "out-msgpack")
logf = os.path.join(TRIAL, "gen-msgpack.log")
import shutil
shutil.rmtree(out_dir, ignore_errors=True)
cmd = (f"cd ~/src/rocm-libraries/shared/tensile && timeout 600 {VENVPY} Tensile/bin/TensileCreateLibrary "
       f"--architecture=gfx1010 --library-format=msgpack --code-object-version=V5 "
       f"--no-enumerate {LOGIC} {out_dir} HIP > {logf} 2>&1; echo GENRC=$?")
try:
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=700)
    print((r.stdout + r.stderr).strip()[:300], flush=True)
except subprocess.TimeoutExpired:
    print("TIMEOUT gen-msgpack after 700s (HANG verdict; job continues)", flush=True)
logtxt = ""
if os.path.exists(logf):
    with open(logf, errors="ignore") as f:
        logtxt = f.read()
tail = [ln for ln in logtxt.splitlines() if ln.strip()][-4:]
errs = [ln.strip()[:140] for ln in logtxt.splitlines() if re.search(r"(?i)error|unknown|fail|exception|traceback", ln)][:4]
print(f"GEN log tail={tail} errs={errs}", flush=True)
results["gen_tail"] = tail; results["gen_errs"] = errs

print("PROGRESS label=l4msgpack done=2 total=5 value=inventory", flush=True)
nfiles = nhsaco = 0; dats = []; libs = []
for root, _dirs, files in os.walk(out_dir):
    nfiles += len(files)
    nhsaco += sum(1 for x in files if x.endswith((".hsaco", ".co")))
    for x in files:
        if x.endswith(".dat"): dats.append(os.path.join(root, x).replace(out_dir, ""))
        if "TensileLibrary" in x: libs.append(os.path.join(root, x).replace(out_dir, ""))
print(f"INVENTORY files={nfiles} hsaco/co={nhsaco} dats={dats[:8]} tensilelibrary={libs[:8]}", flush=True)
results["inventory"] = {"files": nfiles, "hsaco_co": nhsaco, "dats": dats[:8], "tensilelibrary": libs[:8]}
run(f"du -sh {out_dir} 2>/dev/null; find {out_dir} -name '*.dat' -o -name 'TensileLibrary*' 2>/dev/null | head -10", timeout=60, cap=800)

# Build the rocBLAS smoke (same source as step8) only if a .dat exists somewhere under out-msgpack
print("PROGRESS label=l4msgpack done=3 total=5 value=load-test", flush=True)
if dats:
    src = r'''
#include <rocblas/rocblas.h>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#include <cmath>
int main(){
 int ndev=0; if(hipGetDeviceCount(&ndev)!=hipSuccess){printf("no hip\n");return 3;}
 printf("ndev=%d\n", ndev);
 hipDeviceProp_t p; hipGetDeviceProperties(&p,0); printf("dev0=%s\n", p.gcnArchName);
 rocblas_handle h; rocblas_status st = rocblas_create_handle(&h);
 printf("create rc=%d\n", (int)st); if(st!=rocblas_status_success) return 4;
 const int M=512,N=512,K=512; const float alpha=1.0f,beta=0.0f;
 std::vector<float> A(M*K,0.5f),B(K*N,0.25f),C(M*N,0.0f);
 float *dA,*dB,*dC; hipMalloc(&dA,A.size()*4); hipMalloc(&dB,B.size()*4); hipMalloc(&dC,C.size()*4);
 hipMemcpy(dA,A.data(),A.size()*4,hipMemcpyHostToDevice); hipMemcpy(dB,B.data(),B.size()*4,hipMemcpyHostToDevice);
 st = rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, M,N,K,&alpha,dA,M,dB,K,&beta,dC,M);
 printf("sgemm rc=%d\n", (int)st);
 hipError_t he = hipDeviceSynchronize(); printf("sync rc=%d\n", (int)he);
 hipMemcpy(C.data(),dC,C.size()*4,hipMemcpyDeviceToHost);
 float expect = K*0.5f*0.25f; float maxerr=0; for(float v: C) maxerr=fmaxf(maxerr, fabsf(v-expect));
 printf("expect=%.3f got=%.3f maxerr=%.6f %s\n", expect, C[0], maxerr, maxerr<0.01f?"VERIFIED":"MISMATCH");
 return (st==rocblas_status_success && maxerr<0.01f)?0:5;
}
'''
    open("/tmp/rb_smoke.cpp", "w").write(src)
    rc, _ = run("/opt/rocm/bin/hipcc -O2 /tmp/rb_smoke.cpp -o /tmp/rb_smoke -L/opt/rocm/lib -lrocblas -I/opt/rocm/include 2>&1 | tail -2; ls -la /tmp/rb_smoke", timeout=240, cap=600)
    if rc == 0:
        # Point ROCBLAS_TENSILE_LIBPATH at the directory that actually holds the .dat / TensileLibrary file
        cand_dirs = []
        for root, _dirs, files in os.walk(out_dir):
            if any(x.endswith(".dat") or "TensileLibrary" in x for x in files):
                cand_dirs.append(root)
        print(f"LIBPATH candidates: {cand_dirs}", flush=True)
        results["libpath_candidates"] = cand_dirs
        arms = {}
        for i, d in enumerate(cand_dirs[:2]):
            print(f"PROGRESS label=arm-{i} done={i} total={len(cand_dirs[:2])} value=running", flush=True)
            rc2, out = run("timeout 120 /tmp/rb_smoke", timeout=150, cap=900,
                           env_extra={"HIP_VISIBLE_DEVICES": "1", "ROCBLAS_TENSILE_LIBPATH": d})
            arms[d] = {"rc": rc2, "verified": "VERIFIED" in out, "tail": out[-300:]}
        results["arms"] = arms
    else:
        print("SMOKE BUILD FAILED - load arms skipped", flush=True)
        results["arms"] = "build-failed"
else:
    print("NO .dat PRODUCED - load test skipped; msgpack generation did not yield a rocBLAS-loadable file", flush=True)
    results["arms"] = "skipped-no-dat"

print(f"L4MSGPACK RESULTS {json.dumps(results)[:1500]}", flush=True)
print("PROGRESS label=l4msgpack done=4 total=5 value=clocks-end", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -8", cap=500)
print("VERDICT L4-MSGPACK complete - msgpack generation + inventory + (if .dat) rocBLAS load test done. Nothing installed into /opt/rocm.", flush=True)
print("PROGRESS label=done done=5 total=5 value=l4msgpack-complete", flush=True)
