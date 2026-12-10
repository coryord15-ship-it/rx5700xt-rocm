#!/usr/bin/env python3
"""L3 step1: library re-verification on Linux — inventory + catalog #1 proof.
L1 closed as a partial pass (test 217): torch imports + non-BLAS compute
verified on gfx1010; torch matmul blocked-with-reason at the rocBLAS
launch path. Per the L3 spec, re-verification runs at HIP/rocBLAS level.
Step1 (test-first):
 (a) inventory: locate catalog #1-#6 module files / kernel sources
     reachable from Linux ($HOME, ~/src, the read-only Windows mount).
 (b) catalog #1 small proof: rocblas_gemm_ex INT8 (R_8I x R_8I -> R_32I)
     at 256^3 under HVD=1, exact vs int64 CPU reference, timed subprocess.
No installs, nothing into /opt/rocm. NOTE: no %-formatting anywhere."""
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
q = {"updated": "2026-12-10 10:05 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 torch probes for gfx1010 (probe 3 source build)", "status": "done", "note": "PARTIAL PASS test 217: import + non-BLAS compute verified; torch matmul BLOCKED-WITH-REASON (rocBLAS launch path, tests 98/109-112)"},
  {"name": "L3 step1: catalog inventory + INT8 gemm_ex proof", "status": "running", "note": "locate #1-#6 sources from Linux; rocBLAS INT8 gemm_ex 256^3 exact proof under HVD=1"},
  {"name": "F1-F4 follow-on (9216 full-verify, GitHub refresh, release prep, docs)", "status": "queued", "note": "after L3, before 21:30 EST window close"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:' | head -6", cap=800)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=600)

print("PROGRESS label=l3s1 done=1 total=7 value=inventory-home", flush=True)
rc, out = run("find " + HOME + " -maxdepth 4 -name 'gfx1010_*' 2>/dev/null | head -30; echo HOME_FIND_DONE", timeout=120, cap=1200)
R["home_hits"] = out.count("gfx1010_")
rc, out = run("ls /mnt 2>/dev/null; ls /mnt/windows 2>/dev/null | head -10; echo MNT_DONE", cap=600)
R["mnt_windows"] = 1 if "MNT_DONE" in out else 0

print("PROGRESS label=l3s1 done=2 total=7 value=inventory-windows-mount", flush=True)
rc, out = run("timeout 90 find /mnt/windows -maxdepth 6 -name 'gfx1010_*' 2>/dev/null | head -40; echo WIN_FIND_DONE", timeout=150, cap=1600)
R["win_hits"] = out.count("gfx1010_")

print("PROGRESS label=l3s1 done=3 total=7 value=write-int8-proof", flush=True)
src = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <rocblas/rocblas.h>
#include <hip/hip_runtime.h>
int main() {
  printf("STEP1 count\n", 0); fflush(stdout);
  int ndev = 0; hipError_t e = hipGetDeviceCount(&ndev);
  printf("count rc=%d ndev=%d\n", (int)e, ndev); fflush(stdout);
  hipDeviceProp_t p; hipGetDeviceProperties(&p, 0);
  printf("dev0=%s arch=%s\n", p.name, p.gcnArchName); fflush(stdout);
  const int M = 256, N = 256, K = 256;
  std::vector<signed char> A(M * K), B(K * N);
  srand(42);
  for (auto &v : A) v = (signed char)(rand() % 7 - 3);
  for (auto &v : B) v = (signed char)(rand() % 7 - 3);
  std::vector<int> Cref(M * N, 0);
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++) {
      long s = 0;
      for (int k = 0; k < K; k++) s += (int)A[i * K + k] * (int)B[k * N + j];
      Cref[i * N + j] = (int)s;
    }
  printf("STEP2 ref done\n"); fflush(stdout);
  signed char *dA, *dB; int *dC;
  hipMalloc(&dA, A.size()); hipMalloc(&dB, B.size()); hipMalloc(&dC, (size_t)M * N * sizeof(int));
  hipMemcpy(dA, A.data(), A.size(), hipMemcpyHostToDevice);
  hipMemcpy(dB, B.data(), B.size(), hipMemcpyHostToDevice);
  printf("STEP3 copies done\n"); fflush(stdout);
  rocblas_handle h; rocblas_status st = rocblas_create_handle(&h);
  printf("create rc=%d\n", (int)st); fflush(stdout);
  int alpha = 1, beta = 0;
  printf("STEP4 gemm_ex launch\n"); fflush(stdout);
  st = rocblas_gemm_ex(h, rocblas_operation_none, rocblas_operation_transpose,
      M, N, K, &alpha, dB, rocblas_datatype_i8_r, N, dA, rocblas_datatype_i8_r, K,
      &beta, dC, rocblas_datatype_i32_r, M, dC, rocblas_datatype_i32_r, M,
      rocblas_datatype_i32_r, rocblas_gemm_algo_standard, 0, 0);
  printf("gemm_ex rc=%d\n", (int)st); fflush(stdout);
  hipError_t se = hipDeviceSynchronize();
  printf("sync rc=%d\n", (int)se); fflush(stdout);
  std::vector<int> C(M * N, 0);
  hipMemcpy(C.data(), dC, (size_t)M * N * sizeof(int), hipMemcpyDeviceToHost);
  long bad = 0; int maxd = 0;
  for (int i = 0; i < M * N; i++) { int d = abs(C[i] - Cref[i]); if (d) bad++; if (d > maxd) maxd = d; }
  printf("INT8_GEMM_EX bad=%ld maxdiff=%d\n", bad, maxd); fflush(stdout);
  printf(bad == 0 ? "INT8_OK\n" : "INT8_MISMATCH\n"); fflush(stdout);
  return 0;
}
"""
sp = os.path.join(HOME, "l3_int8_proof.cpp")
with open(sp, "w") as f:
    f.write(src)
print("proof written: " + sp, flush=True)
R["proof_written"] = 1

print("PROGRESS label=l3s1 done=4 total=7 value=build-int8-proof", flush=True)
binp = os.path.join(HOME, "l3_int8_proof")
rc, out = run("/opt/rocm/bin/hipcc --offload-arch=gfx1010 -O2 " + sp + " -o " + binp + " -lrocblas -lamdhip64 2>&1 | tail -5; echo BUILD_DONE", timeout=300, cap=800)
R["build_rc"] = rc
R["built"] = 1 if os.path.exists(binp) else 0

print("PROGRESS label=l3s1 done=5 total=7 value=run-int8-proof", flush=True)
if R["built"]:
    rc, out = run("HIP_VISIBLE_DEVICES=1 timeout 300 " + binp + " 2>&1 | tail -25; echo RUN_PIPE_DONE", timeout=330, cap=1400)
    R["int8_ok"] = 1 if "INT8_OK" in out else 0
    R["int8_segv"] = 1 if "Segmentation fault" in out else 0
    R["int8_wall"] = 1 if "TensileLibrary" in out else 0
else:
    R["int8_ok"] = 0; R["int8_segv"] = 0; R["int8_wall"] = 0
    print("run SKIPPED: build produced no binary", flush=True)

print("PROGRESS label=l3s1 done=6 total=7 value=rocm-smi-end-disk-dmesg", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=600)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ciE 'general protection'; true", cap=300)
print("L3S1 RESULTS " + json.dumps(R), flush=True)
print("VERDICT L3-S1 inventory + catalog-1 INT8 proof - outcomes are in the lines above.", flush=True)
print("PROGRESS label=done done=7 total=7 value=l3s1-complete", flush=True)
