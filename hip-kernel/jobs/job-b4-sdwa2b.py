#!/usr/bin/env python3
"""HIP goal Phase B4, job sdwa2b (item 2, round 3): the assembly route.
Round 1: hipcc inline asm rejects v_mul_i32_i24_sdwa (both forms).
Round 2: -mattr=+sdwa flag variants rejected too. Remaining route =
whole-kernel .s via llvm-mc + hipModuleLoad (B2-proven mechanism).

Part A: C++ harness (no SDWA): b1_gemm + B2 tiled byte-MAC + carrier,
  graded vs FP64 anchor, interleaved benches at 1024^3, 4096^3 and the
  weak shapes k17 {256,2048,256}, down17 {2048,11008,256} - the GEMM
  landscape at the shapes where the carrier won in B3.
Part B: asm block probe k_sdwablk: both-biased SDWA dot over a full
  32-elem block with the correction D = P - 128*(Wsum+Xsum) - 32*16384,
  exactness vs int64 anchor, 1M random blocks + edges (round-1 vectors).
Part C (if B passes): asm GEMM k_sdwagemm, thread-per-output (B1-class
  structure, no LDS tiling - stated plainly), host-precomputed block code
  sums, graded vs FP64 anchor at all 5 shapes, benched interleaved vs
  the carrier in the same host process.
Clocks: sysfs sampler through the whole job. 5700 only, name-asserted.
"""
import os, subprocess, threading, time, re

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
D = f"{HOME}/hip-kernel/b4sdwa2"
RB = f"{HOME}/rocblas-gfx1010-install"
LLVM = "/opt/rocm-7.2.4/llvm/bin"
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=300, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

hb("B4-sdwa2b start: preamble")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
rc, o = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d dev=$dev control=$(cat $d/power/control)\"; fi; done")
out("PWR " + o.strip().replace("\n", " | ")[:300])
os.makedirs(D, exist_ok=True)

CLK = []
CLK_STOP = threading.Event()
def sampler():
    path = "/sys/bus/pci/devices/0000:07:00.0/pp_dpm_sclk"
    while not CLK_STOP.is_set():
        try:
            txt = open(path).read()
            for ln in txt.splitlines():
                ln = ln.strip()
                if ln.endswith("*"):
                    m = re.search(r"(\d+)Mhz", ln)
                    if m: CLK.append(int(m.group(1)))
        except Exception:
            pass
        CLK_STOP.wait(0.1)
th = threading.Thread(target=sampler, daemon=True); th.start()

# ---------------- Part A: landscape harness ----------------
hb("Part A: build landscape harness")
import importlib.util
spec = importlib.util.spec_from_file_location("b4src", f"{D}/b8x2_b4_src.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
TILED_A = mod.TILED.split("// ================= B4 SDWA tiled GEMM =================")[0]
b1src = open(f"{HOME}/hip-kernel/v1/b8x2_v1.hip.cpp").read()
base = b1src[:b1src.index("// ---------- main ----------")]
open(f"{D}/sdwa_ok.h", "w").write("#pragma once\n#define HAVE_SDWA 0\n")
MAIN_A = r'''
// ---------- B4 Part A main (no SDWA) ----------
#include <hipblas/hipblas.h>
static double median(std::vector<double> v){ std::sort(v.begin(), v.end()); return v[v.size()/2]; }
int main(){
  int dev = -1; CK(hipGetDevice(&dev));
  hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, dev));
  printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
  if(std::string(p.name).find("5700") == std::string::npos){ printf("ABORT: not the 5700\n"); return 3; }
  struct Shape{int M,K,N; bool speed; const char* tag;};
  std::vector<Shape> shapes = {
    {256,1024,256,false,"corr"},
    {256,2048,256,true,"k17-weak"},
    {1024,1024,1024,true,"sq1024"},
    {4096,4096,4096,true,"sq4096"},
    {2048,11008,256,true,"down17-weak"},
  };
  std::mt19937 rng(12345);
  std::normal_distribution<float> dw_(0.f, 0.08f), dx_(0.f, 0.5f);
  const int LDSB = 17472;
  for(auto S : shapes){
    int M = S.M, K = S.K, N = S.N; int nb = K / 32;
    printf("MARK shape %s M=%d K=%d N=%d\n", S.tag, M, K, N);
    size_t wnum = (size_t)M * K, xnum = (size_t)K * N;
    std::vector<float> W(wnum), X(xnum);
    for(auto& v : W) v = dw_(rng);
    for(auto& v : X) v = dx_(rng);
    std::vector<Block> Wq((size_t)M * nb);
    quantize_b8x2(W.data(), Wq.data(), (size_t)M * nb);
    std::vector<BlockA> Xq((size_t)nb * N);
    {
      std::vector<float> col(K);
      for(int n = 0; n < N; n++){
        for(int k = 0; k < K; k++) col[k] = X[(size_t)k * N + n];
        std::vector<BlockA> cq(nb);
        quantize_q81(col.data(), cq.data(), nb);
        for(int b = 0; b < nb; b++) Xq[(size_t)b * N + n] = cq[b];
      }
    }
    std::vector<__half> Xh(xnum);
    for(size_t i = 0; i < xnum; i++) Xh[i] = f2h(X[i]);
    Block *dW; BlockA *dXq; __half *dXh; float *dC;
    CK(hipMalloc(&dW, Wq.size() * sizeof(Block)));
    CK(hipMalloc(&dXq, Xq.size() * sizeof(BlockA)));
    CK(hipMalloc(&dXh, xnum * sizeof(__half)));
    CK(hipMalloc(&dC, (size_t)M * N * sizeof(float)));
    CK(hipMemcpy(dW, Wq.data(), Wq.size() * sizeof(Block), hipMemcpyHostToDevice));
    CK(hipMemcpy(dXq, Xq.data(), Xq.size() * sizeof(BlockA), hipMemcpyHostToDevice));
    CK(hipMemcpy(dXh, Xh.data(), xnum * sizeof(__half), hipMemcpyHostToDevice));
    double cmax = 0;
    std::vector<double> Cq((size_t)M * N);
    for(int m = 0; m < M; m++) for(int n = 0; n < N; n++){
      double sq = 0;
      for(int b = 0; b < nb; b++){
        const Block& wb = Wq[(size_t)m * nb + b];
        const BlockA& xb = Xq[(size_t)b * N + n];
        int sumi = 0;
        for(int j = 0; j < 32; j++) sumi += (int)wb.qs[j] * (int)xb.qs[j];
        sq += (double)h2f(wb.d) * (double)h2f(xb.d) * (double)sumi;
      }
      Cq[(size_t)m * N + n] = sq; cmax = fmax(cmax, fabs(sq));
    }
    printf("MARK anchor done %s\n", S.tag);
    auto grade = [&](const char* name){
      std::vector<float> C((size_t)M * N);
      CK(hipMemcpy(C.data(), dC, (size_t)M * N * sizeof(float), hipMemcpyDeviceToHost));
      double mx = 0; for(size_t i = 0; i < (size_t)M * N; i++) mx = fmax(mx, fabs((double)C[i] - Cq[i]));
      double rel = mx / (cmax > 0 ? cmax : 1);
      printf("RSLT grade %s M=%d K=%d N=%d maxabs=%.3e rel=%.3e %s\n", name, M, K, N, mx, rel, (rel < 1e-3 ? "PASS" : "FAIL"));
      fflush(stdout);
    };
    dim3 blkB1(16, 16), grdB1((N + 15) / 16, (M + 15) / 16);
    dim3 blkT(16, 16), grdT(N / 128, M / 128);
    gemm_b8x2_q81<<<grdB1, blkB1>>>(dW, dXq, dC, M, K, N); CK(hipDeviceSynchronize()); grade("b1_gemm");
    gemm_tiled<0><<<grdT, blkT, LDSB>>>(dW, dXq, dC, M, K, N); CK(hipDeviceSynchronize()); grade("tiled_bm");
    if(!S.speed){ CK(hipFree(dW)); CK(hipFree(dXq)); CK(hipFree(dXh)); CK(hipFree(dC)); continue; }
    __half *dWf = nullptr; CK(hipMalloc(&dWf, wnum * sizeof(__half)));
    { size_t total = wnum; int th2 = 256; size_t gr = (total + th2 - 1) / th2;
      deq_kernel<<<(unsigned)gr, th2>>>(dW, dWf, total); CK(hipDeviceSynchronize()); }
    hipblasHandle_t hb2; hipblasStatus_t hs = hipblasCreate(&hb2);
    float alpha = 1.f, beta = 0.f;
    auto carrier = [&](){
      hipblasGemmEx(hb2, HIPBLAS_OP_N, HIPBLAS_OP_N, N, M, K, &alpha,
                    dXh, HIP_R_16F, N, dWf, HIP_R_16F, K, &beta,
                    dC, HIP_R_32F, N, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    };
    bool cok = (hs == HIPBLAS_STATUS_SUCCESS);
    if(cok){ carrier(); if(hipDeviceSynchronize() != hipSuccess) cok = false; }
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    auto timeit = [&](auto&& fn, int reps){
      std::vector<double> ts;
      for(int r = 0; r < reps; r++){
        CK(hipEventRecord(e0)); fn(); CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
        float ms; CK(hipEventElapsedTime(&ms, e0, e1)); ts.push_back(ms);
      }
      return median(ts);
    };
    std::vector<double> t_car, t_b1, t_tbm;
    for(int r = 0; r < 5; r++){
      if(cok) t_car.push_back(timeit([&]{ carrier(); }, 3));
      t_b1.push_back(timeit([&]{ gemm_b8x2_q81<<<grdB1, blkB1>>>(dW, dXq, dC, M, K, N); }, 3));
      t_tbm.push_back(timeit([&]{ gemm_tiled<0><<<grdT, blkT, LDSB>>>(dW, dXq, dC, M, K, N); }, 3));
    }
    double gf = 2.0 * M * N * K / 1e9;
    if(cok) printf("RSLT time carrier M=%d K=%d N=%d med_ms=%.3f GFLOPS=%.1f\n", M, K, N, median(t_car), gf / median(t_car) * 1000.0);
    printf("RSLT time b1_gemm M=%d K=%d N=%d med_ms=%.3f GFLOPS=%.1f\n", M, K, N, median(t_b1), gf / median(t_b1) * 1000.0);
    printf("RSLT time tiled_bm M=%d K=%d N=%d med_ms=%.3f GFLOPS=%.1f\n", M, K, N, median(t_tbm), gf / median(t_tbm) * 1000.0);
    fflush(stdout);
    hipblasDestroy(hb2);
    CK(hipFree(dW)); CK(hipFree(dXq)); CK(hipFree(dXh)); CK(hipFree(dC)); CK(hipFree(dWf));
  }
  printf("ALLDONE\n");
  return 0;
}
'''
srcA = base + TILED_A + MAIN_A
open(f"{D}/harnessA.cpp", "w").write(srcA)
rc, o = run(f"hipcc -O3 --offload-arch=gfx1010 --offload-arch=gfx1201 -I{D} -o {D}/harnessA {D}/harnessA.cpp -I/opt/rocm-7.2.4/include -L/opt/rocm-7.2.4/lib -lhipblas -L{RB}/lib -lrocblas -Wl,-rpath,{RB}/lib -Wl,-rpath,/opt/rocm-7.2.4/lib > {D}/ccA.log 2>&1; echo rc=$?; grep -E 'error' {D}/ccA.log | head -6", timeout=900)
out("A-COMPILE " + o.strip().replace("\n", " | ")[:500])
if os.path.exists(f"{D}/harnessA"):
    hb("run Part A harness")
    rc, o = run(f"{D}/harnessA 2>&1", timeout=3000, env={"HIP_VISIBLE_DEVICES": "1"})
    open(f"{D}/runA.txt", "w").write(o)
    for ln in o.splitlines():
        if ln.startswith(("RSLT", "DEVICE", "ALLDONE", "HIP ERR", "ABORT", "MARK")):
            out("A " + ln[:225])
    out(f"A-RUN rc={rc}")
else:
    out("RSLT partA NOT_RUN (build failed)")

# ---------------- Part B: asm block probe ----------------
hb("Part B: asm block probe")
tmpl = open(f"{HOME}/hip-kernel/b2asmk/k_sdwa.s").read()
# split template: header up to the label, descriptor from .section .rodata
hdr_end = tmpl.index("k_sdwa:") + len("k_sdwa:")
body_end = tmpl.index("\ts_endpgm") + len("\ts_endpgm")
desc = tmpl[body_end:]
def make_kernel(name, body, kernarg_size, nvgpr, nsgpr, extra_desc_repl=None):
    d = desc
    d = d.replace("k_sdwa", name)
    d = d.replace(".amdhsa_kernarg_size 32", f".amdhsa_kernarg_size {kernarg_size}")
    d = re.sub(r"\.set " + name + r"\.num_vgpr, \d+", f".set {name}.num_vgpr, {nvgpr}", d)
    d = re.sub(r"\.set " + name + r"\.numbered_sgpr, \d+", f".set {name}.numbered_sgpr, {nsgpr}", d)
    d = d.replace(".amdhsa_next_free_vgpr 9", f".amdhsa_next_free_vgpr {nvgpr}")
    d = d.replace(".amdhsa_next_free_sgpr 16", f".amdhsa_next_free_sgpr {nsgpr}")
    d = d.replace(".vgpr_count:     9", f".vgpr_count:     {nvgpr}")
    d = d.replace(".sgpr_count:     16", f".sgpr_count:     {nsgpr}")
    if extra_desc_repl:
        for a, b in extra_desc_repl: d = d.replace(a, b)
    hdr = (f'\t.amdgcn_target "amdgcn-amd-amdhsa--gfx1010"\n'
           f'\t.amdhsa_code_object_version 6\n\t.text\n'
           f'\t.protected\t{name}\n\t.globl\t{name}\n\t.p2align\t8\n'
           f'\t.type\t{name},@function\n{name}:\n')
    return hdr + body + "\n" + d

BLK_BODY = r'''	s_load_dwordx16 s[8:23], s[4:5], 0x0
	v_mov_b32 v1, s6
	v_mad_u32_u24 v1, v1, 256, v0
	v_lshlrev_b32_e32 v2, 5, v1
	v_lshlrev_b32_e32 v3, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dwordx4 v[10:13], v2, s[8:9] offset:0
	global_load_dwordx4 v[14:17], v2, s[8:9] offset:16
	global_load_dwordx4 v[18:21], v2, s[10:11] offset:0
	global_load_dwordx4 v[22:25], v2, s[10:11] offset:16
	global_load_dword v26, v3, s[12:13]
	global_load_dword v27, v3, s[14:15]
	s_waitcnt vmcnt(0)
	v_xor_b32_e32 v10, v10, 0x80808080
	v_xor_b32_e32 v11, v11, 0x80808080
	v_xor_b32_e32 v12, v12, 0x80808080
	v_xor_b32_e32 v13, v13, 0x80808080
	v_xor_b32_e32 v14, v14, 0x80808080
	v_xor_b32_e32 v15, v15, 0x80808080
	v_xor_b32_e32 v16, v16, 0x80808080
	v_xor_b32_e32 v17, v17, 0x80808080
	v_xor_b32_e32 v18, v18, 0x80808080
	v_xor_b32_e32 v19, v19, 0x80808080
	v_xor_b32_e32 v20, v20, 0x80808080
	v_xor_b32_e32 v21, v21, 0x80808080
	v_xor_b32_e32 v22, v22, 0x80808080
	v_xor_b32_e32 v23, v23, 0x80808080
	v_xor_b32_e32 v24, v24, 0x80808080
	v_xor_b32_e32 v25, v25, 0x80808080
	v_mov_b32 v28, 0
	v_mul_i32_i24_sdwa v29, v10, v18 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v30, v10, v18 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v31, v10, v18 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v32, v10, v18 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v29, v29, v30, v31
	v_add3_u32 v28, v28, v29, v32
	v_mul_i32_i24_sdwa v29, v11, v19 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v30, v11, v19 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v31, v11, v19 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v32, v11, v19 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v29, v29, v30, v31
	v_add3_u32 v28, v28, v29, v32
	v_mul_i32_i24_sdwa v29, v12, v20 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v30, v12, v20 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v31, v12, v20 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v32, v12, v20 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v29, v29, v30, v31
	v_add3_u32 v28, v28, v29, v32
	v_mul_i32_i24_sdwa v29, v13, v21 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v30, v13, v21 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v31, v13, v21 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v32, v13, v21 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v29, v29, v30, v31
	v_add3_u32 v28, v28, v29, v32
	v_mul_i32_i24_sdwa v29, v14, v22 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v30, v14, v22 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v31, v14, v22 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v32, v14, v22 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v29, v29, v30, v31
	v_add3_u32 v28, v28, v29, v32
	v_mul_i32_i24_sdwa v29, v15, v23 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v30, v15, v23 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v31, v15, v23 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v32, v15, v23 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v29, v29, v30, v31
	v_add3_u32 v28, v28, v29, v32
	v_mul_i32_i24_sdwa v29, v16, v24 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v30, v16, v24 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v31, v16, v24 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v32, v16, v24 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v29, v29, v30, v31
	v_add3_u32 v28, v28, v29, v32
	v_mul_i32_i24_sdwa v29, v17, v25 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v30, v17, v25 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v31, v17, v25 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v32, v17, v25 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v29, v29, v30, v31
	v_add3_u32 v28, v28, v29, v32
	v_mad_u32_u24 v33, v26, 1, v27
	v_lshlrev_b32_e32 v33, 7, v33
	v_mad_u32_u24 v34, v33, -1, v28
	v_mad_u32_u24 v34, v34, 1, -524288
	global_store_dword v3, v34, s[16:17]
	global_store_dword v3, v28, s[18:19]
	s_endpgm'''
blk_s = make_kernel("k_sdwablk", BLK_BODY, 48, 35, 24)
# fix the metadata block: 6 args, kernarg_segment_size 48
blk_s = blk_s.replace(".kernarg_segment_size: 32", ".kernarg_segment_size: 48")
extra_args = '''      - .actual_access:  read_only
        .address_space:  global
        .offset:         32
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  write_only
        .address_space:  global
        .offset:         40
        .size:           8
        .value_kind:     global_buffer
'''
blk_s = blk_s.replace("    .group_segment_fixed_size: 0", extra_args + "    .group_segment_fixed_size: 0")
open(f"{D}/k_sdwablk.s", "w").write(blk_s)

def assemble(name):
    rc, o = run(f"{LLVM}/llvm-mc -triple amdgcn-amd-amdhsa -mcpu=gfx1010 -mattr=+wavefrontsize32 -filetype=obj {D}/{name}.s -o {D}/{name}.o 2>&1 | head -6; ls {D}/{name}.o 2>/dev/null")
    ok = os.path.exists(f"{D}/{name}.o")
    out(f"ASM {name} ok={ok} :: " + o.strip().replace("\n", " | ")[:400])
    if not ok: return False
    rc, o = run(f"{LLVM}/ld.lld -shared -o {D}/{name}.hsaco {D}/{name}.o 2>&1 | head -4; ls -la {D}/{name}.hsaco 2>/dev/null")
    ok2 = os.path.exists(f"{D}/{name}.hsaco")
    out(f"LINK {name} ok={ok2} :: " + o.strip().replace("\n", " | ")[:250])
    return ok2

blk_ok = assemble("k_sdwablk")
blk_pass = False
if blk_ok:
    BLKHOST = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
static void chk(hipError_t e, const char* what){
  if(e != hipSuccess){ printf("HIPFAIL %s: %s\n", what, hipGetErrorString(e)); exit(2); }
}
int main(int argc, char** argv){
  chk(hipInit(0), "init");
  chk(hipSetDevice(1), "setDevice(1)");
  hipDeviceProp_t p; chk(hipGetDeviceProperties(&p, 1), "props");
  printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
  if(std::string(p.name).find("5700") == std::string::npos){ printf("ABORT not the 5700\n"); return 3; }
  const int NB = 1 << 20;
  std::vector<int8_t> wc((size_t)NB * 32), xc((size_t)NB * 32);
  std::mt19937 rng(777);
  std::uniform_int_distribution<int> ui(-127, 127);
  for(auto& v : wc) v = (int8_t)ui(rng);
  for(auto& v : xc) v = (int8_t)ui(rng);
  auto setblk = [&](int blk, int8_t* s2, int8_t val){ for(int j = 0; j < 32; j++) s2[(size_t)blk*32+j] = val; };
  setblk(0, wc.data(), -128); setblk(0, xc.data(), -128);
  setblk(1, wc.data(), 127);  setblk(1, xc.data(), 127);
  setblk(2, wc.data(), -128); setblk(2, xc.data(), 127);
  setblk(3, wc.data(), 0);    setblk(3, xc.data(), -128);
  for(int j = 0; j < 32; j++){ wc[(size_t)4*32+j] = (j % 2 ? -128 : 127); xc[(size_t)4*32+j] = (j % 3 ? -100 : 100); }
  std::vector<int32_t> Wp((size_t)NB * 8), Xp((size_t)NB * 8), Ws(NB), Xs(NB);
  std::vector<int64_t> anch(NB), panch(NB);
  for(int blk = 0; blk < NB; blk++){
    int64_t d = 0, pp = 0; int ws = 0, xs = 0;
    for(int i = 0; i < 8; i++){
      uint32_t wu = 0, xu = 0;
      for(int j = 0; j < 4; j++){
        int wv = wc[(size_t)blk*32 + i*4 + j], xv = xc[(size_t)blk*32 + i*4 + j];
        wu |= (uint32_t)(uint8_t)wv << (8*j);
        xu |= (uint32_t)(uint8_t)xv << (8*j);
        d += (int64_t)wv * xv;
        pp += (int64_t)(wv + 128) * (xv + 128);
      }
      Wp[(size_t)blk*8+i] = (int32_t)wu; Xp[(size_t)blk*8+i] = (int32_t)xu;
    }
    for(int j = 0; j < 32; j++){ ws += wc[(size_t)blk*32+j]; xs += xc[(size_t)blk*32+j]; }
    Ws[blk] = ws; Xs[blk] = xs; anch[blk] = d; panch[blk] = pp;
  }
  int32_t *dWp, *dXp, *dWs, *dXs, *dD, *dP;
  chk(hipMalloc(&dWp, Wp.size()*4), "malloc"); chk(hipMalloc(&dXp, Xp.size()*4), "malloc");
  chk(hipMalloc(&dWs, NB*4), "malloc"); chk(hipMalloc(&dXs, NB*4), "malloc");
  chk(hipMalloc(&dD, NB*4), "malloc"); chk(hipMalloc(&dP, NB*4), "malloc");
  chk(hipMemcpy(dWp, Wp.data(), Wp.size()*4, hipMemcpyHostToDevice), "memcpy");
  chk(hipMemcpy(dXp, Xp.data(), Xp.size()*4, hipMemcpyHostToDevice), "memcpy");
  chk(hipMemcpy(dWs, Ws.data(), NB*4, hipMemcpyHostToDevice), "memcpy");
  chk(hipMemcpy(dXs, Xs.data(), NB*4, hipMemcpyHostToDevice), "memcpy");
  hipModule_t mod;
  hipError_t e = hipModuleLoad(&mod, argv[1]);
  if(e != hipSuccess){ printf("RSLT blkmod load FAIL %s\n", hipGetErrorString(e)); return 2; }
  hipFunction_t fn;
  e = hipModuleGetFunction(&fn, mod, "k_sdwablk");
  if(e != hipSuccess){ printf("RSLT blkmod getfn FAIL %s\n", hipGetErrorString(e)); return 2; }
  void* args[] = { &dWp, &dXp, &dWs, &dXs, &dD, &dP };
  e = hipModuleLaunchKernel(fn, NB / 256, 1, 1, 256, 1, 1, 0, 0, args, nullptr);
  if(e != hipSuccess){ printf("RSLT blkmod launch FAIL %s\n", hipGetErrorString(e)); return 2; }
  chk(hipDeviceSynchronize(), "sync");
  std::vector<int32_t> Dout(NB), Pout(NB);
  chk(hipMemcpy(Dout.data(), dD, NB*4, hipMemcpyDeviceToHost), "memcpy");
  chk(hipMemcpy(Pout.data(), dP, NB*4, hipMemcpyDeviceToHost), "memcpy");
  long bad = 0, pbad = 0; int fb = -1, fpb = -1;
  for(int blk = 0; blk < NB; blk++){
    if(Dout[blk] != (int32_t)anch[blk]){ bad++; if(fb < 0) fb = blk; }
    if(Pout[blk] != (int32_t)panch[blk]){ pbad++; if(fpb < 0) fpb = blk; }
  }
  printf("RSLT sdwa_blkprobe blocks=%d bad=%ld %s\n", NB, bad, bad == 0 ? "PASS" : "FAIL");
  if(fb >= 0) printf("RSLT blk_firstbad blk=%d got=%d want=%lld P=%d Ws=%d Xs=%d\n", fb, Dout[fb], (long long)anch[fb], Pout[fb], Ws[fb], Xs[fb]);
  printf("RSLT sdwa_blkprobe_rawP bad=%ld %s\n", pbad, pbad == 0 ? "PASS" : "FAIL");
  if(fpb >= 0) printf("RSLT blk_firstbadP blk=%d got=%d want=%lld\n", fpb, Pout[fpb], (long long)panch[fpb]);
  printf("ALLDONE\n");
  return bad == 0 ? 0 : 1;
}
'''
    open(f"{D}/blkhost.cpp", "w").write(BLKHOST)
    rc, o = run(f"hipcc -O3 -o {D}/blkhost {D}/blkhost.cpp 2>&1 | head -4; ls {D}/blkhost 2>/dev/null", timeout=600)
    out("BLKHOST-BUILD " + o.strip().replace("\n", " | ")[:250])
    if os.path.exists(f"{D}/blkhost"):
        rc, o = run(f"{D}/blkhost {D}/k_sdwablk.hsaco 2>&1", timeout=600, env={"HIP_VISIBLE_DEVICES": "0,1,2"})
        for ln in o.splitlines():
            if ln.startswith(("RSLT", "DEVICE", "ALLDONE", "HIPFAIL", "ABORT")):
                out("B " + ln[:230])
            if "sdwa_blkprobe" in ln and "bad=0" in ln and "PASS" in ln: blk_pass = True
        out(f"BLK-RUN rc={rc} pass={blk_pass}")
    else:
        out("RSLT blkprobe NOT_RUN (host build failed)")
else:
    out("RSLT blkprobe NOT_RUN (assembly failed)")
out(f"BLK_RESULT pass={blk_pass}")
CLK_STOP.set(); th.join(timeout=5)
if CLK:
    cs = sorted(CLK)
    n2000 = sum(1 for v in CLK if v >= 2000)
    out(f"CLKLOAD 5700 sclk (sysfs active level) whole job: n={len(cs)} min={cs[0]} median={cs[len(cs)//2]} max={cs[-1]} MHz frac>=2000MHz={n2000/len(CLK):.2f}")
else:
    out("CLKLOAD NO SAMPLES CAPTURED")
hb("B4-sdwa2b DONE (Part C asm GEMM is a separate follow-up job)")
out("[done] B4-sdwa2b")
