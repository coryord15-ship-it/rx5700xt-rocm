import json, os, subprocess

HOME = os.path.expanduser("~")
WORK = os.path.join(HOME, "l2r")
os.makedirs(WORK, exist_ok=True)

def run(cmd, timeout=120, cap=2500, env_extra=None):
    print("$", cmd[:200], flush=True)
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        out = (r.stdout + r.stderr).strip()
        print(out[:cap] if out else "(no output)", flush=True)
        print("rc=%d" % r.returncode, flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print("TIMEOUT after %ds (HANG verdict for this step; job continues)" % timeout, flush=True)
        return -999, ""

print("PROGRESS label=queue done=0 total=6 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 11:00 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build", "status": "blocked", "note": "BLOCKED-WITH-REASON tests 91-92; retry as L2R (Cory go Dec 10 ~10:40)"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 torch probes for gfx1010 (probe 3 source build)", "status": "done", "note": "PARTIAL PASS test 217: import + non-BLAS compute verified; torch matmul BLOCKED-WITH-REASON (rocBLAS launch path)"},
  {"name": "L3 library re-verification on Linux", "status": "done", "note": "CLOSED tests 218-221"},
  {"name": "F1-F18 GitHub package refresh / audits", "status": "done", "note": "F-series SUSPENDED per Cory priority override Dec 10 ~10:40; package v0.1.0-draft, nothing posted"},
  {"name": "T1 torch matmul via our own GEMM (custom op)", "status": "done", "note": "SUCCESS test 227: nn.Linear verified vs CPU at batch 64 (padded, maxerr 3.34e-06) and 128 (direct, maxerr 4.29e-06), bad=0 - torch matmul on gfx1010 through our kernel"},
  {"name": "L2R llama.cpp Linux build retry (HVD=1 isolation)", "status": "running", "note": "step1 running: canary under HVD=1 + GGUF / llama.cpp source inventory; no build yet"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written T1 done/SUCCESS, L2R step1 running", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/hipcc --version 2>/dev/null | head -3; cmake --version | head -1; git --version", cap=900)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -25", cap=900)

results = {}
print("PROGRESS label=canary-src done=1 total=6 value=write-canary", flush=True)
src = os.path.join(WORK, "canary.cpp")
with open(src, "w") as f:
    f.write(
"#include <hip/hip_runtime.h>\n"
"#include <cstdio>\n"
"#include <vector>\n"
"__global__ void vadd(const float* a, const float* b, float* c, int n){int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) c[i]=a[i]+b[i];}\n"
"int main(){\n"
" int ndev=0; hipError_t e=hipGetDeviceCount(&ndev); printf(\"COUNT rc=%d ndev=%d\\n\", (int)e, ndev); if(e||ndev<1) return 2;\n"
" hipDeviceProp_t p; e=hipGetDeviceProperties(&p,0); printf(\"DEV0 %s arch=%d%d%d\\n\", p.name, p.major, p.minor, 0);\n"
" const int N=1024; std::vector<float> ha(N,1.5f), hb(N,2.25f), hc(N,0.0f);\n"
" float *da,*db,*dc; if(hipMalloc(&da,N*4)||hipMalloc(&db,N*4)||hipMalloc(&dc,N*4)){printf(\"MALLOC FAIL\\n\"); return 3;}\n"
" hipMemcpy(da,ha.data(),N*4,hipMemcpyHostToDevice); hipMemcpy(db,hb.data(),N*4,hipMemcpyHostToDevice);\n"
" vadd<<<4,256>>>(da,db,dc,N); e=hipDeviceSynchronize(); printf(\"LAUNCH_SYNC rc=%d\\n\", (int)e); if(e) return 4;\n"
" hipMemcpy(hc.data(),dc,N*4,hipMemcpyDeviceToHost); int bad=0; for(int i=0;i<N;i++) if(hc[i]!=3.75f) bad++;\n"
" printf(\"CANARY %s bad=%d\\n\", bad==0?\"OK\":\"FAIL\", bad); return bad==0?0:5;}\n")

print("PROGRESS label=canary-build done=2 total=6 value=hipcc-gfx1010", flush=True)
binp = os.path.join(WORK, "canary")
rcb, _ = run("/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1010 %s -o %s" % (src, binp), timeout=300, cap=1200)
results["canary_build_rc"] = rcb

print("PROGRESS label=canary-run done=3 total=6 value=canary-under-HVD1-timed-60s", flush=True)
if rcb == 0:
    rcr, outr = run("timeout 60 %s" % binp, timeout=90, cap=1200, env_extra={"HIP_VISIBLE_DEVICES": "1"})
    results["canary_run_rc"] = rcr
    results["canary_ok"] = 1 if "CANARY OK" in outr else 0
else:
    results["canary_run_rc"] = -1
    results["canary_ok"] = 0

print("PROGRESS label=inventory done=4 total=6 value=gguf-and-llamacpp-inventory", flush=True)
run("ls -d ~/src/llama.cpp ~/llama.cpp 2>/dev/null; ls ~/src 2>/dev/null | head -20", cap=800)
run("find ~ -maxdepth 4 -iname '*.gguf' 2>/dev/null | head -20; echo ---MNT---; ls /mnt/windows 2>/dev/null | head -5; find /mnt/windows -maxdepth 6 -iname '*.gguf' 2>/dev/null | head -20", timeout=180, cap=1800)
run("df -h ~ | tail -1; ls /opt/rocm/lib/cmake 2>/dev/null | head; which vulkaninfo glslc 2>/dev/null; ls /usr/share/vulkan/icd.d 2>/dev/null", cap=900)

print("PROGRESS label=wrapup done=5 total=6 value=disk-dmesg", flush=True)
run("df -h ~ | tail -1; free -g | head -2; sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", cap=700)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=700)

print("PROGRESS label=done done=6 total=6 value=step1-complete", flush=True)
print("L2RS1 RESULTS " + json.dumps(results), flush=True)
print("VERDICT L2R-STEP1 " + ("PASS: trivial HIP kernel launches and verifies on gfx1010 under HIP_VISIBLE_DEVICES=1 - the L2 build retry may proceed; GGUF/source inventory above decides step2" if results.get("canary_ok") else "CANARY DID NOT PASS under HVD=1 - see canary lines above; no reboot loop, record and rethink"), flush=True)
