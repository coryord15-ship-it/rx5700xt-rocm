#!/usr/bin/env python3
"""L3 step2: hand-written HIP INT8 GEMM proof for catalog #1.
Step1 (test 218): rocBLAS gemm_ex INT8 aborted on the stock TensileLibrary.dat
wall for gfx1010 (same as FP32, test 98) and no catalog sources were found.
Pivot per charter: our own kernel. Naive INT8 (i8 x i8 -> i32) HIP kernel
under HVD=1, exact vs int64 CPU ref at 256^3, timed at 1024^3.
No rocBLAS, no installs, nothing into /opt/rocm. No %-formatting anywhere."""
import json, os, subprocess

HOME = os.path.expanduser("~")
R = {}

def run(cmd, timeout=360, cap=1500):
    print("$ " + cmd[:220], flush=True)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        out = (r.stdout + r.stderr).strip()
        print(out[-cap:] if out else "(no output)", flush=True)
        print("rc=" + str(r.returncode), flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print("TIMEOUT after " + str(timeout) + "s", flush=True)
        return -999, ""

print("PROGRESS label=queue done=0 total=8 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 10:12 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 torch probes for gfx1010 (probe 3 source build)", "status": "done", "note": "PARTIAL PASS test 217: import + non-BLAS compute verified; torch matmul BLOCKED-WITH-REASON (rocBLAS launch path)"},
  {"name": "L3 step1: catalog inventory + INT8 gemm_ex proof", "status": "done", "note": "test 218: no catalog sources found; rocBLAS INT8 hit the TensileLibrary.dat wall (int8_wall=1)"},
  {"name": "L3 step2: hand-HIP INT8 GEMM proof", "status": "running", "note": "naive i8xi8->i32 kernel, exact 256^3 verify + 1024^3 timing under HVD=1; deeper catalog/gemm inventory"},
  {"name": "F1-F4 follow-on (9216 full-verify, GitHub refresh, release prep, docs)", "status": "queued", "note": "after L3, before 21:30 EST window close"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:' | head -6", cap=800)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=600)

print("PROGRESS label=l3s2 done=1 total=8 value=deeper-inventory", flush=True)
rc, out = run("find " + HOME + " -maxdepth 6 \\( -iname '*catalog*' -o -iname '*gemm*' \\) 2>/dev/null | head -40; echo INV_DONE", timeout=120, cap=1600)
R["inv_hits"] = out.count("INV_DONE") and max(0, len([l for l in out.splitlines() if l.strip() and "INV_DONE" not in l and not l.startswith("$") and l != "rc=0"]))

print("PROGRESS label=l3s2 done=2 total=8 value=write-hand-int8", flush=True)
src = r"""
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <chrono>
#include <hip/hip_runtime.h>
__global__ void int8_gemm(const signed char* A, const signed char* B, int* C, int M, int N, int K) {
  int i = blockIdx.y * blockDim.y + threadIdx.y;
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= M || j >= N) return;
  int s = 0;
  for (int k = 0; k < K; k++) s += (int)A[i * K + k] * (int)B[k * N + j];
  C[i * N + j] = s;
}
static int check(int SZ) {
  int M = SZ, N = SZ, K = SZ;
  std::vector<signed char> A((size_t)M * K), B((size_t)K * N);
  srand(42);
  for (auto &v : A) v = (signed char)(rand() % 7 - 3);
  for (auto &v : B) v = (signed char)(rand() % 7 - 3);
  std::vector<int> Cref((size_t)M * N, 0);
  for (int i = 0; i < M; i++) for (int j = 0; j < N; j++) { long s = 0; for (int k = 0; k < K; k++) s += (int)A[(size_t)i * K + k] * (int)B[(size_t)k * N + j]; Cref[(size_t)i * N + j] = (int)s; }
  signed char *dA, *dB; int *dC;
  hipMalloc(&dA, A.size()); hipMalloc(&dB, B.size()); hipMalloc(&dC, (size_t)M * N * sizeof(int));
  hipMemcpy(dA, A.data(), A.size(), hipMemcpyHostToDevice);
  hipMemcpy(dB, B.data(), B.size(), hipMemcpyHostToDevice);
  dim3 blk(16, 16), grd((N + 15) / 16, (M + 15) / 16);
  int8_gemm<<<grd, blk>>>(dA, dB, dC, M, N, K);
  hipError_t e = hipDeviceSynchronize();
  printf("launch SZ=%d sync rc=%d\n", SZ, (int)e); fflush(stdout);
  std::vector<int> C((size_t)M * N, 0);
  hipMemcpy(C.data(), dC, (size_t)M * N * sizeof(int), hipMemcpyDeviceToHost);
  long bad = 0; int maxd = 0;
  for (size_t t = 0; t < C.size(); t++) { int d = abs(C[t] - Cref[t]); if (d) bad++; if (d > maxd) maxd = d; }
  printf("VERIFY SZ=%d bad=%ld maxdiff=%d\n", SZ, bad, maxd); fflush(stdout);
  hipFree(dA); hipFree(dB); hipFree(dC);
  return bad == 0 ? 0 : 1;
}
int main() {
  int ndev = 0; hipError_t e = hipGetDeviceCount(&ndev);
  printf("count rc=%d ndev=%d\n", (int)e, ndev); fflush(stdout);
  hipDeviceProp_t p; hipGetDeviceProperties(&p, 0);
  printf("dev0=%s arch=%s\n", p.name, p.gcnArchName); fflush(stdout);
  int rc256 = check(256);
  printf(rc256 == 0 ? "INT8_HAND_OK\n" : "INT8_HAND_MISMATCH\n"); fflush(stdout);
  // timing at 1024
  int SZ = 1024, M = SZ, N = SZ, K = SZ;
  std::vector<signed char> A((size_t)M * K, 1), B((size_t)K * N, 2);
  signed char *dA, *dB; int *dC;
  hipMalloc(&dA, A.size()); hipMalloc(&dB, B.size()); hipMalloc(&dC, (size_t)M * N * sizeof(int));
  hipMemcpy(dA, A.data(), A.size(), hipMemcpyHostToDevice);
  hipMemcpy(dB, B.data(), B.size(), hipMemcpyHostToDevice);
  dim3 blk(16, 16), grd((N + 15) / 16, (M + 15) / 16);
  int8_gemm<<<grd, blk>>>(dA, dB, dC, M, N, K); hipDeviceSynchronize();
  auto t0 = std::chrono::high_resolution_clock::now();
  int REPS = 20;
  for (int r = 0; r < REPS; r++) int8_gemm<<<grd, blk>>>(dA, dB, dC, M, N, K);
  hipDeviceSynchronize();
  auto t1 = std::chrono::high_resolution_clock::now();
  double sec = std::chrono::duration<double>(t1 - t0).count();
  double gops = 2.0 * M * N * K * REPS / sec / 1e9;
  printf("TIMING 1024 reps=%d sec=%.3f GOPS=%.1f TOPS=%.3f\n", REPS, sec, gops, gops / 1000.0); fflush(stdout);
  return rc256;
}
"""
sp = os.path.join(HOME, "l3_int8_hand.cpp")
with open(sp, "w") as f:
    f.write(src)
print("written: " + sp, flush=True)
R["proof_written"] = 1

print("PROGRESS label=l3s2 done=3 total=8 value=build-hand-int8", flush=True)
binp = os.path.join(HOME, "l3_int8_hand")
rc, out = run("/opt/rocm/bin/hipcc --offload-arch=gfx1010 -O2 " + sp + " -o " + binp + " -lamdhip64 2>&1 | tail -5; echo BUILD_DONE", timeout=300, cap=800)
R["build_rc"] = rc
R["built"] = 1 if os.path.exists(binp) else 0

print("PROGRESS label=l3s2 done=4 total=8 value=run-hand-int8", flush=True)
if R["built"]:
    rc, out = run("HIP_VISIBLE_DEVICES=1 timeout 300 " + binp + " 2>&1 | tail -25; echo RUN_PIPE_DONE", timeout=330, cap=1600)
    R["int8_hand_ok"] = 1 if "INT8_HAND_OK" in out else 0
    R["int8_hand_segv"] = 1 if "Segmentation fault" in out else 0
else:
    R["int8_hand_ok"] = 0; R["int8_hand_segv"] = 0
    print("run SKIPPED: no binary", flush=True)

print("PROGRESS label=l3s2 done=6 total=8 value=rocm-smi-end-disk-dmesg", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=600)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ciE 'general protection'; true", cap=300)
print("L3S2 RESULTS " + json.dumps(R), flush=True)
print("VERDICT L3-S2 hand-HIP INT8 GEMM - outcomes are in the lines above.", flush=True)
print("PROGRESS label=done done=8 total=8 value=l3s2-complete", flush=True)
