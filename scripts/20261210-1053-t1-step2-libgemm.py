import json, os, subprocess

HOME = os.path.expanduser("~")
WORK = os.path.join(HOME, "t1-gemm")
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

print("PROGRESS label=queue done=0 total=5 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 10:53 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build", "status": "blocked", "note": "BLOCKED-WITH-REASON tests 91-92; retry as L2R queued (Cory go Dec 10 ~10:40)"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 torch probes for gfx1010 (probe 3 source build)", "status": "done", "note": "PARTIAL PASS test 217: import + non-BLAS compute verified; torch matmul BLOCKED-WITH-REASON (rocBLAS launch path)"},
  {"name": "L3 library re-verification on Linux", "status": "done", "note": "CLOSED tests 218-221: INT8/INT4/fused-attention re-verified hand-HIP exact under HVD=1; catalog #2 BF16 blocked-with-reason (test 217)"},
  {"name": "F1-F18 GitHub package refresh / audits", "status": "done", "note": "F1-F18 done; F-series loop SUSPENDED per Cory priority override Dec 10 ~10:40 (Torch and llama first); package v0.1.0-draft, scripts 250/250, nothing posted"},
  {"name": "T1 torch matmul via our own GEMM (custom op)", "status": "running", "note": "step1 DONE test 223: kernel source inline in F1 job script, torch import OK under HVD=1; step2 running: HIP shared lib (generalized sgemm_padA) + ctypes call from torch, 256^3 verify vs CPU"},
  {"name": "L2R llama.cpp Linux build retry (HVD=1 isolation)", "status": "queued", "note": "after T1: canary under HVD=1, HIP build gfx1010, llama-bench proof with available GGUF"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written T1 step2 running, L2R next", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/hipcc --version 2>/dev/null | head -3", cap=900)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -25", cap=900)

results = {}

print("PROGRESS label=build done=1 total=5 value=build-libt1gemm-so", flush=True)
src = r'''
#include <hip/hip_runtime.h>
// Catalog #7 kernel (w128k24padA family), generalized from the square F1 form
// to independent M/N/K strides. Tile 128x128, block 16x16, TK templated.
template<int TK>
__global__ void sgemm_padA_g(const float* A, const float* B, float* C, int M, int N, int K){
 __shared__ float As[128][TK+1];
 __shared__ float Bs[TK][128];
 int tx = threadIdx.x, ty = threadIdx.y;
 int bx = blockIdx.x*128, by = blockIdx.y*128;
 int tid = ty*16 + tx;
 float acc[8][8];
 #pragma unroll
 for(int i=0;i<8;i++) for(int j=0;j<8;j++) acc[i][j]=0.0f;
 for(int t=0; t<K/TK; t++){
   for(int idx=tid*4; idx<128*TK; idx+=1024){
     int arow = idx / TK, acol = idx - arow*TK;
     float4 av = *reinterpret_cast<const float4*>(&A[(size_t)(by+arow)*K + t*TK + acol]);
     As[arow][acol] = av.x; As[arow][acol+1] = av.y; As[arow][acol+2] = av.z; As[arow][acol+3] = av.w;
     int brow = idx >> 7, bcol = idx & 127;
     float4 bv = *reinterpret_cast<const float4*>(&B[(size_t)(t*TK+brow)*N + bx + bcol]);
     Bs[brow][bcol] = bv.x; Bs[brow][bcol+1] = bv.y; Bs[brow][bcol+2] = bv.z; Bs[brow][bcol+3] = bv.w;
   }
   __syncthreads();
   #pragma unroll
   for(int k=0;k<TK;k++){
     float a[8], b[8];
     #pragma unroll
     for(int i=0;i<8;i++) a[i] = As[ty*8+i][k];
     #pragma unroll
     for(int j=0;j<8;j++) b[j] = Bs[k][tx*8+j];
     #pragma unroll
     for(int i=0;i<8;i++) for(int j=0;j<8;j++) acc[i][j] += a[i]*b[j];
   }
   __syncthreads();
 }
 #pragma unroll
 for(int dy=0;dy<8;dy++) for(int dx=0;dx<8;dx++)
   C[(size_t)(by+ty*8+dy)*N + bx+tx*8+dx] = acc[dy][dx];
}
extern "C" int t1_gemm(const float* A, const float* B, float* C, int M, int N, int K){
 if(M % 128 != 0 || N % 128 != 0) return 1001;
 dim3 g(N/128, M/128), b(16,16);
 if(K % 24 == 0) sgemm_padA_g<24><<<g,b>>>(A,B,C,M,N,K);
 else if(K % 32 == 0) sgemm_padA_g<32><<<g,b>>>(A,B,C,M,N,K);
 else if(K % 16 == 0) sgemm_padA_g<16><<<g,b>>>(A,B,C,M,N,K);
 else return 1002;
 return (int)hipGetLastError();
}
extern "C" int t1_sync(){ return (int)hipDeviceSynchronize(); }
'''
srcpath = os.path.join(WORK, "t1_gemm.hip.cpp")
with open(srcpath, "w") as f:
    f.write(src)
rc, out = run("/opt/rocm/bin/hipcc -O3 --offload-arch=gfx1010 -shared -fPIC %s -o %s/libt1gemm.so > ~/t1-gemm/build.log 2>&1; echo BUILD_RC=$?; grep -n 'error' ~/t1-gemm/build.log | head -10; ls -la ~/t1-gemm/libt1gemm.so 2>&1" % (srcpath, WORK), timeout=300, cap=1200)
results["build_rc"] = 0 if "BUILD_RC=0" in out else 1
results["built"] = 1 if "libt1gemm.so" in out and "BUILD_RC=0" in out else 0

print("PROGRESS label=verify done=2 total=5 value=torch-ctypes-256-verify", flush=True)
probe = os.path.join(WORK, "step2_probe.py")
with open(probe, "w") as f:
    f.write(
"import ctypes, json, sys\n"
"import torch\n"
"print('TORCH_VERSION', torch.__version__)\n"
"print('DEVICE', torch.cuda.get_device_name(0))\n"
"lib = ctypes.CDLL('/home/cory/t1-gemm/libt1gemm.so')\n"
"lib.t1_gemm.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]\n"
"lib.t1_gemm.restype = ctypes.c_int\n"
"lib.t1_sync.restype = ctypes.c_int\n"
"torch.manual_seed(1234)\n"
"N = 256\n"
"a_cpu = torch.randn(N, N)\n"
"b_cpu = torch.randn(N, N)\n"
"a = a_cpu.cuda(); b = b_cpu.cuda()\n"
"c = torch.empty(N, N, device='cuda')\n"
"rc = lib.t1_gemm(a.data_ptr(), b.data_ptr(), c.data_ptr(), N, N, N)\n"
"print('T1_GEMM_RC', rc)\n"
"src = lib.t1_sync()\n"
"print('T1_SYNC_RC', src)\n"
"ref = a_cpu @ b_cpu\n"
"err = (c.cpu() - ref).abs()\n"
"maxerr = float(err.max()); bad = int((err > 1e-2).sum())\n"
"print('MAXERR', maxerr, 'BAD', bad)\n"
"ok = 1 if (rc == 0 and src == 0 and bad == 0) else 0\n"
"print('T1S2PY RESULTS ' + json.dumps({'gemm_rc': rc, 'sync_rc': src, 'maxerr': maxerr, 'bad': bad, 'ok': ok}))\n"
"print('T1_GEMM_OK' if ok else 'T1_GEMM_NOT_OK')\n")
rc2, out2 = run("timeout 300 ~/venv-torch-build/bin/python %s" % probe, timeout=330, cap=2200,
                env_extra={"PYTHONPATH": os.path.join(HOME, "src/pytorch"), "HIP_VISIBLE_DEVICES": "1"})
results["gemm_ok"] = 1 if "T1_GEMM_OK" in out2 else 0
for line in out2.splitlines():
    if "T1S2PY RESULTS" in line:
        try:
            results.update(json.loads(line.split("T1S2PY RESULTS ", 1)[1]))
        except Exception:
            pass

print("PROGRESS label=wrapup done=4 total=5 value=disk-dmesg", flush=True)
run("df -h ~ | tail -1; free -g | head -2; sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", cap=700)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=700)

print("PROGRESS label=done done=5 total=5 value=step2-complete", flush=True)
print("T1S2 RESULTS " + json.dumps(results), flush=True)
print("VERDICT T1-STEP2 " + ("PASS: torch-level matmul at 256^3 on gfx1010 verified vs CPU through libt1gemm (our sgemm_padA kernel) under HVD=1" if results.get("gemm_ok") else "DID NOT PASS - see T1_GEMM_RC / MAXERR / BAD lines above"), flush=True)
