#!/usr/bin/env python3
"""L3 step4: hand-written HIP fused-attention proof for catalog #3/#5 family.
Step3 (test 220): hand-HIP INT4 exact-verified on Linux. Catalog #3/#5 are
fused attention kernels (Windows). Sources not found on Linux, so re-verify
the route with our own kernel: single-pass fused attention (scores computed
on the fly per output element, online max/sum softmax, no materialized
NxN attention matrix), float32. Verify N=64 D=32 vs float64 CPU reference
(tol 1e-3), timed at N=512 D=64, under HVD=1.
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

print("PROGRESS label=queue done=0 total=7 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 09:47 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 torch probes for gfx1010 (probe 3 source build)", "status": "done", "note": "PARTIAL PASS test 217: import + non-BLAS compute verified; torch matmul BLOCKED-WITH-REASON (rocBLAS launch path)"},
  {"name": "L3 step1: catalog inventory + INT8 gemm_ex proof", "status": "done", "note": "test 218: no catalog sources found; rocBLAS INT8 hit the TensileLibrary.dat wall"},
  {"name": "L3 step2: hand-HIP INT8 GEMM proof", "status": "done", "note": "test 219: EXACT 256^3 bad=0 maxdiff=0; naive 0.571 TOPS @1024^3 under HVD=1"},
  {"name": "L3 step3: hand-HIP INT4 GEMM proof", "status": "done", "note": "test 220: EXACT 256^3 bad=0 maxdiff=0; naive 0.479 TOPS @1024^3 under HVD=1"},
  {"name": "L3 step4: hand-HIP fused attention proof", "status": "running", "note": "fused single-pass attention, verify N=64 D=32 vs float64 CPU ref + timing N=512 D=64 under HVD=1 (catalog #3/#5 family)"},
  {"name": "F1-F4 follow-on (9216 full-verify, GitHub refresh, release prep, docs)", "status": "queued", "note": "after L3, before 21:30 EST window close"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:' | head -6", cap=800)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=600)

print("PROGRESS label=l3s4 done=1 total=7 value=write-hand-attn", flush=True)
src = r"""
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <chrono>
#include <hip/hip_runtime.h>
// Fused attention: one thread per (row i, dim d). Scores Q_i.K_j computed
// on the fly twice (pass1: online max+sumexp; pass2: weighted V sum).
// No NxN attention matrix is ever materialized.
__global__ void fused_attn(const float* Q, const float* K, const float* V, float* O, int N, int D) {
  int i = blockIdx.y * blockDim.y + threadIdx.y;
  int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N || d >= D) return;
  float scale = 1.0f / sqrtf((float)D);
  float mx = -1e30f, sum = 0.0f;
  for (int j = 0; j < N; j++) {
    float s = 0.0f;
    for (int t = 0; t < D; t++) s += Q[(size_t)i * D + t] * K[(size_t)j * D + t];
    s *= scale;
    if (s > mx) { sum = sum * expf(mx - s) + 1.0f; mx = s; } else { sum += expf(s - mx); }
  }
  float acc = 0.0f;
  for (int j = 0; j < N; j++) {
    float s = 0.0f;
    for (int t = 0; t < D; t++) s += Q[(size_t)i * D + t] * K[(size_t)j * D + t];
    s *= scale;
    acc += expf(s - mx) / sum * V[(size_t)j * D + d];
  }
  O[(size_t)i * D + d] = acc;
}
static void fill(std::vector<float>& x, int seed) {
  srand(seed);
  for (auto &v : x) v = (float)(rand() % 2000 - 1000) / 1000.0f;
}
static int check(int N, int D) {
  std::vector<float> Q((size_t)N * D), K((size_t)N * D), V((size_t)N * D);
  fill(Q, 11); fill(K, 22); fill(V, 33);
  std::vector<double> Oref((size_t)N * D, 0.0);
  double scale = 1.0 / sqrt((double)D);
  std::vector<double> sc(N);
  for (int i = 0; i < N; i++) {
    double mx = -1e30;
    for (int j = 0; j < N; j++) { double s = 0; for (int t = 0; t < D; t++) s += (double)Q[(size_t)i*D+t] * K[(size_t)j*D+t]; sc[j] = s * scale; if (sc[j] > mx) mx = sc[j]; }
    double sum = 0; for (int j = 0; j < N; j++) { sc[j] = exp(sc[j] - mx); sum += sc[j]; }
    for (int d = 0; d < D; d++) { double a = 0; for (int j = 0; j < N; j++) a += sc[j] / sum * (double)V[(size_t)j*D+d]; Oref[(size_t)i*D+d] = a; }
  }
  float *dQ, *dK, *dV, *dO;
  hipMalloc(&dQ, Q.size()*4); hipMalloc(&dK, K.size()*4); hipMalloc(&dV, V.size()*4); hipMalloc(&dO, Oref.size()*4);
  hipMemcpy(dQ, Q.data(), Q.size()*4, hipMemcpyHostToDevice);
  hipMemcpy(dK, K.data(), K.size()*4, hipMemcpyHostToDevice);
  hipMemcpy(dV, V.data(), V.size()*4, hipMemcpyHostToDevice);
  dim3 blk(16, 16), grd((D + 15) / 16, (N + 15) / 16);
  fused_attn<<<grd, blk>>>(dQ, dK, dV, dO, N, D);
  hipError_t e = hipDeviceSynchronize();
  printf("launch N=%d D=%d sync rc=%d\n", N, D, (int)e); fflush(stdout);
  std::vector<float> O(Oref.size(), 0);
  hipMemcpy(O.data(), dO, O.size()*4, hipMemcpyDeviceToHost);
  long bad = 0; double maxd = 0;
  for (size_t t = 0; t < O.size(); t++) { double dd = fabs((double)O[t] - Oref[t]); if (dd > 1e-3) bad++; if (dd > maxd) maxd = dd; }
  printf("VERIFY N=%d D=%d bad=%ld maxdiff=%.6f tol=0.001\n", N, D, bad, maxd); fflush(stdout);
  hipFree(dQ); hipFree(dK); hipFree(dV); hipFree(dO);
  return bad == 0 ? 0 : 1;
}
int main() {
  int ndev = 0; hipError_t e = hipGetDeviceCount(&ndev);
  printf("count rc=%d ndev=%d\n", (int)e, ndev); fflush(stdout);
  hipDeviceProp_t p; hipGetDeviceProperties(&p, 0);
  printf("dev0=%s arch=%s\n", p.name, p.gcnArchName); fflush(stdout);
  int rcv = check(64, 32);
  printf(rcv == 0 ? "ATTN_HAND_OK\n" : "ATTN_HAND_MISMATCH\n"); fflush(stdout);
  int N = 512, D = 64;
  std::vector<float> Q((size_t)N * D), K((size_t)N * D), V((size_t)N * D);
  fill(Q, 44); fill(K, 55); fill(V, 66);
  float *dQ, *dK, *dV, *dO;
  hipMalloc(&dQ, Q.size()*4); hipMalloc(&dK, K.size()*4); hipMalloc(&dV, V.size()*4); hipMalloc(&dO, Q.size()*4);
  hipMemcpy(dQ, Q.data(), Q.size()*4, hipMemcpyHostToDevice);
  hipMemcpy(dK, K.data(), K.size()*4, hipMemcpyHostToDevice);
  hipMemcpy(dV, V.data(), V.size()*4, hipMemcpyHostToDevice);
  dim3 blk(16, 16), grd((D + 15) / 16, (N + 15) / 16);
  fused_attn<<<grd, blk>>>(dQ, dK, dV, dO, N, D); hipDeviceSynchronize();
  auto t0 = std::chrono::high_resolution_clock::now();
  int REPS = 20;
  for (int r = 0; r < REPS; r++) fused_attn<<<grd, blk>>>(dQ, dK, dV, dO, N, D);
  hipDeviceSynchronize();
  auto t1 = std::chrono::high_resolution_clock::now();
  double sec = std::chrono::duration<double>(t1 - t0).count();
  double gflops = 4.0 * N * N * D * REPS / sec / 1e9;
  printf("TIMING N=%d D=%d reps=%d sec=%.3f GFLOPS=%.1f\n", N, D, REPS, sec, gflops); fflush(stdout);
  return rcv;
}
"""
sp = os.path.join(HOME, "l3_attn_hand.cpp")
with open(sp, "w") as f:
    f.write(src)
print("written: " + sp, flush=True)
R["proof_written"] = 1

print("PROGRESS label=l3s4 done=2 total=7 value=build-hand-attn", flush=True)
binp = os.path.join(HOME, "l3_attn_hand")
rc, out = run("/opt/rocm/bin/hipcc --offload-arch=gfx1010 -O2 " + sp + " -o " + binp + " -lamdhip64 2>&1 | tail -5; echo BUILD_DONE", timeout=300, cap=800)
R["build_rc"] = rc
R["built"] = 1 if os.path.exists(binp) else 0

print("PROGRESS label=l3s4 done=3 total=7 value=run-hand-attn", flush=True)
if R["built"]:
    rc, out = run("HIP_VISIBLE_DEVICES=1 timeout 300 " + binp + " 2>&1 | tail -25; echo RUN_PIPE_DONE", timeout=330, cap=1600)
    R["attn_hand_ok"] = 1 if "ATTN_HAND_OK" in out else 0
    R["attn_hand_segv"] = 1 if "Segmentation fault" in out else 0
else:
    R["attn_hand_ok"] = 0; R["attn_hand_segv"] = 0
    print("run SKIPPED: no binary", flush=True)

print("PROGRESS label=l3s4 done=5 total=7 value=rocm-smi-end-disk-dmesg", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=600)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ciE 'general protection'; true", cap=300)
print("L3S4 RESULTS " + json.dumps(R), flush=True)
print("VERDICT L3-S4 hand-HIP fused attention - outcomes are in the lines above.", flush=True)
print("PROGRESS label=done done=7 total=7 value=l3s4-complete", flush=True)
