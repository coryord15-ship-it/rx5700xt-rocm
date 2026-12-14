#!/usr/bin/env python3
"""HIP goal Phase B4, job opbench (item 3): op-level A/B of the B4 SDWA
swap. libb8x2_b4 = B3's lib + the asm SDWA GEMM (k_sdwagemm.hsaco via
hipModuleLoad) dispatched ONLY at the measured cell (M=256, N=256 -
the k17 N=256 route, where B4's GEMM harness measured asm 2,030 vs
tiled_bm 704 GFLOPS). Additions: quantize_act_kernel_xs (also emits
per-block activation code sums), wsum_kernel (per-block weight code
sums, run inside the call = inside the timed region), lazy module init,
b8x2_sdwa_hits() counter to prove dispatch. Everything else identical.

Protocol (B3's, exactly): real layer-17 tensors, per-call work included
(act quantize + matmul + output transpose; one-time weight prep excluded),
hipEvent, 5 rounds x median-of-5 inside each bench process; A/B by
alternating bench processes (old lib / new lib x3 each) in one session,
median of process medians. Grade: FP64 kernel anchor in numpy (system
python3) from the packed bytes' dequantized image + host q8_1 mirror;
new lib graded at all 12 cells, old lib at the swapped cell + a control.
Clocks: sysfs sampler through the job. 5700 only, name-asserted.
"""
import os, subprocess, threading, time, re

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
B3 = f"{HOME}/hip-kernel/b3"
D = f"{HOME}/hip-kernel/b4op"
RB = f"{HOME}/rocblas-gfx1010-install"
HSACO = f"{HOME}/hip-kernel/b4sdwa2/k_sdwagemm.hsaco"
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

hb("B4-opbench start: preamble")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
rc, o = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d dev=$dev control=$(cat $d/power/control)\"; fi; done")
out("PWR " + o.strip().replace("\n", " | ")[:300])
rc, o = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[[0-9]\\].*Used'")
out("VRAM " + " | ".join(l.strip() for l in o.splitlines() if "Used" in l)[:250])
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

# ---------------- patch the lib ----------------
hb("patch lib -> libb8x2_b4")
src = open(f"{B3}/b8x2_lib.cpp").read()
open(f"{D}/sdwa_ok.h", "w").write("#pragma once\n#define HAVE_SDWA 0\n")
SDWA_BLOCK = r'''
// ================= B4: SDWA asm GEMM path (k_sdwagemm.hsaco) =================
__global__ void quantize_act_kernel_xs(const float* __restrict__ X, BlockA* __restrict__ Xq, int32_t* __restrict__ Xs, int K, int N){
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int nb = K / 32;
  if(idx >= (size_t)nb * N) return;
  int b = (int)(idx / N), n = (int)(idx % N);
  const float* s = X + (size_t)n * K + b * 32;
  float mx = 0.f, sum = 0.f;
  for(int i = 0; i < 32; i++){ float v = s[i]; mx = fmaxf(mx, fabsf(v)); sum += v; }
  BlockA out;
  out.d = f2h(mx / 127.f);
  out.s = f2h(sum);
  float dd = h2f(out.d);
  int csum = 0;
  for(int i = 0; i < 32; i++){
    int q = (dd > 0) ? (int)lrintf(s[i] / dd) : 0;
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    out.qs[i] = (int8_t)q;
    csum += q;
  }
  Xq[idx] = out;
  Xs[idx] = csum;
}
__global__ void wsum_kernel(const uint8_t* __restrict__ Wb, int32_t* __restrict__ Ws, int nblocks){
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if(idx >= (size_t)nblocks) return;
  const uint8_t* base = Wb + idx * 34;
  int s2 = 0;
  for(int j = 0; j < 32; j++) s2 += (int)(int8_t)base[2 + j];
  Ws[idx] = s2;
}
static int32_t* g_scratchWs = nullptr; static size_t g_scratchWs_sz = 0;
static int32_t* g_scratchXs = nullptr; static size_t g_scratchXs_sz = 0;
static int ensure_scratch_sdwa(size_t wsnum, size_t xsnum){
  if(wsnum > g_scratchWs_sz){ if(g_scratchWs) hipFree(g_scratchWs); if(hipMalloc(&g_scratchWs, wsnum * 4) != hipSuccess) return 13; g_scratchWs_sz = wsnum; }
  if(xsnum > g_scratchXs_sz){ if(g_scratchXs) hipFree(g_scratchXs); if(hipMalloc(&g_scratchXs, xsnum * 4) != hipSuccess) return 14; g_scratchXs_sz = xsnum; }
  return 0;
}
static hipModule_t g_sdwa_mod = nullptr;
static hipFunction_t g_sdwa_fn = nullptr;
static int g_sdwa_state = 0;  // 0 untried, 1 ok, -1 failed
static int g_sdwa_hits = 0;
static int sdwa_ensure_module(){
  if(g_sdwa_state != 0) return g_sdwa_state == 1 ? 0 : -1;
  const char* path = getenv("B8X2_SDWA_HSACO");
  if(!path || !*path) path = "/home/user/hip-kernel/b4sdwa2/k_sdwagemm.hsaco";
  if(hipModuleLoad(&g_sdwa_mod, path) != hipSuccess){ g_sdwa_state = -1; return -1; }
  if(hipModuleGetFunction(&g_sdwa_fn, g_sdwa_mod, "k_sdwagemm") != hipSuccess){ g_sdwa_state = -1; return -1; }
  g_sdwa_state = 1;
  return 0;
}
extern "C" int b8x2_sdwa_hits(){ return g_sdwa_hits; }
'''
anchor1 = "// fp16 transpose+cast for the carrier"
assert src.count(anchor1) == 1, "anchor1 count"
src = src.replace(anchor1, SDWA_BLOCK + anchor1)
old_branch = """  { size_t tot = (size_t)nb * N; quantize_act_kernel<<<(unsigned)((tot + 255) / 256), 256>>>(X, Xq, K, N); }
  if(hipGetLastError() != hipSuccess) return 21;
  if(N == 1){"""
new_branch = """  const bool sdwa_cell = (N == 256 && M == 256);
  if(sdwa_cell){
    int rc2 = ensure_scratch_sdwa((size_t)M * nb, (size_t)nb * N);
    if(rc2) return rc2;
    { size_t tot = (size_t)nb * N; quantize_act_kernel_xs<<<(unsigned)((tot + 255) / 256), 256>>>(X, Xq, g_scratchXs, K, N); }
    { size_t tot = (size_t)M * nb; wsum_kernel<<<(unsigned)((tot + 255) / 256), 256>>>((const uint8_t*)W, g_scratchWs, (int)tot); }
  } else {
    { size_t tot = (size_t)nb * N; quantize_act_kernel<<<(unsigned)((tot + 255) / 256), 256>>>(X, Xq, K, N); }
  }
  if(hipGetLastError() != hipSuccess) return 21;
  if(sdwa_cell && sdwa_ensure_module() == 0){
    const void* Wv = (const void*)W; BlockA* Xv = Xq; int32_t* Wsv = g_scratchWs; int32_t* Xsv = g_scratchXs; float* Cv = C;
    int iM = M, iK = K, iN = N, inb = nb;
    void* kargs[] = { &Wv, &Xv, &Wsv, &Xsv, &Cv, &iM, &iK, &iN, &inb };
    if(hipModuleLaunchKernel(g_sdwa_fn, N / 16, M / 16, 1, 16, 16, 1, 0, 0, kargs, nullptr) != hipSuccess) return 26;
    g_sdwa_hits++;
  } else if(N == 1){"""
assert src.count(old_branch) == 1, "old_branch count"
src = src.replace(old_branch, new_branch)
open(f"{D}/b8x2_lib_b4.cpp", "w").write(src)
out(f"PATCH ok (lib {len(src)} bytes)")

LIBFLAGS = f"-I{D} -I/opt/rocm-7.2.4/include -L/opt/rocm-7.2.4/lib -lhipblas -L{RB}/lib -lrocblas -Wl,-rpath,{RB}/lib -Wl,-rpath,/opt/rocm-7.2.4/lib"
rc, o = run(f"hipcc -O3 -shared -fPIC --offload-arch=gfx1010 --offload-arch=gfx1201 -o {D}/libb8x2_b3.so {B3}/b8x2_lib.cpp {LIBFLAGS} > {D}/cc_libb3.log 2>&1; echo rc=$?; grep -E 'error' {D}/cc_libb3.log | head -5; ls -la {D}/libb8x2_b3.so 2>/dev/null", timeout=900)
out("LIBB3-BUILD " + o.strip().replace("\n", " | ")[:400])
rc, o = run(f"hipcc -O3 -shared -fPIC --offload-arch=gfx1010 --offload-arch=gfx1201 -o {D}/libb8x2_b4.so {D}/b8x2_lib_b4.cpp {LIBFLAGS} > {D}/cc_libb4.log 2>&1; echo rc=$?; grep -E 'error' {D}/cc_libb4.log | head -5; ls -la {D}/libb8x2_b4.so 2>/dev/null", timeout=900)
out("LIBB4-BUILD " + o.strip().replace("\n", " | ")[:400])
libs_ok = os.path.exists(f"{D}/libb8x2_b3.so") and os.path.exists(f"{D}/libb8x2_b4.so")

if libs_ok:
    # ---------------- grade runner ----------------
    hb("build grade runner + grade both libs")
    GRADE = r'''
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
extern "C" int b8x2_linear(const float*, const void*, float*, int, int, int);
extern "C" int b8x2_sdwa_hits() __attribute__((weak));
#define CK(x) do{ auto _e=(x); if(_e!=hipSuccess){ printf("HIP ERR %s @%d\n", hipGetErrorString(_e), __LINE__); exit(2);} }while(0)
static bool readfile(const char* path, void* dst, size_t bytes){
  std::ifstream f(path, std::ios::binary); if(!f) return false;
  f.read((char*)dst, bytes); return (size_t)f.gcount() == bytes;
}
static bool writefile(const char* path, const void* src, size_t bytes){
  std::ofstream f(path, std::ios::binary); if(!f) return false;
  f.write((const char*)src, bytes); return (bool)f;
}
int main(int argc, char** argv){
  // args: b3dir outdir suffix ; loops the 4 tensors x N in {1,64,256}
  const char* B = argv[1]; const char* O = argv[2]; const char* SFX = argv[3];
  int dev = -1; CK(hipGetDevice(&dev));
  hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, dev));
  printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
  if(std::string(p.name).find("5700") == std::string::npos){ printf("ABORT: not the 5700\n"); return 3; }
  struct T{const char* tag; int M, K;};
  std::vector<T> ts = {{"q17", 2048, 2048}, {"k17", 256, 2048}, {"gate17", 11008, 2048}, {"down17", 2048, 11008}};
  for(auto t : ts){
    int nb = t.K / 32;
    size_t truebytes = (size_t)t.M * nb * 34;
    std::vector<uint8_t> Wp(truebytes + 64, 0);
    char path[512];
    snprintf(path, sizeof path, "%s/%s.b8x2.bin", B, t.tag);
    if(!readfile(path, Wp.data(), truebytes)){ printf("READFAIL %s\n", path); return 4; }
    uint8_t* dWp; CK(hipMalloc(&dWp, truebytes + 64));
    CK(hipMemcpy(dWp, Wp.data(), truebytes, hipMemcpyHostToDevice));
    for(int N : {1, 64, 256}){
      std::vector<float> X((size_t)N * t.K), Y((size_t)N * t.M);
      snprintf(path, sizeof path, "%s/%s_x%d.bin", B, t.tag, N);
      if(!readfile(path, X.data(), X.size() * 4)){ printf("READFAIL %s\n", path); return 4; }
      float *dX, *dY;
      CK(hipMalloc(&dX, X.size() * 4)); CK(hipMalloc(&dY, Y.size() * 4));
      CK(hipMemcpy(dX, X.data(), X.size() * 4, hipMemcpyHostToDevice));
      int rc2 = b8x2_linear(dX, dWp, dY, N, t.K, t.M);
      CK(hipDeviceSynchronize());
      CK(hipMemcpy(Y.data(), dY, Y.size() * 4, hipMemcpyDeviceToHost));
      snprintf(path, sizeof path, "%s/%s_y%d_%s.bin", O, t.tag, N, SFX);
      writefile(path, Y.data(), Y.size() * 4);
      printf("GRADEOUT %s N=%d rc=%d hits=%d\n", t.tag, N, rc2, b8x2_sdwa_hits ? b8x2_sdwa_hits() : -1);
      fflush(stdout);
      CK(hipFree(dX)); CK(hipFree(dY));
    }
    CK(hipFree(dWp));
  }
  printf("ALLDONE\n");
  return 0;
}
'''
    open(f"{D}/gradeop.cpp", "w").write(GRADE)
    for sfx, lib in (("b3", "libb8x2_b3.so"), ("b4", "libb8x2_b4.so")):
        rc, o = run(f"hipcc -O3 --offload-arch=gfx1010 --offload-arch=gfx1201 -o {D}/gradeop_{sfx} {D}/gradeop.cpp -L{D} -l{lib[3:-3]} -Wl,-rpath,{D} -Wl,-rpath,{RB}/lib -Wl,-rpath,/opt/rocm-7.2.4/lib > {D}/cc_g{sfx}.log 2>&1; echo rc=$?; grep -E 'error' {D}/cc_g{sfx}.log | head -4; ls {D}/gradeop_{sfx} 2>/dev/null", timeout=900)
        out(f"GRADEOP-{sfx} " + o.strip().replace("\n", " | ")[:350])
    for sfx in ("b4", "b3"):
        if os.path.exists(f"{D}/gradeop_{sfx}"):
            rc, o = run(f"{D}/gradeop_{sfx} {B3} {D} {sfx} 2>&1", timeout=1200, env={"HIP_VISIBLE_DEVICES": "1", "B8X2_SDWA_HSACO": HSACO})
            for ln in o.splitlines():
                if ln.startswith(("GRADEOUT", "DEVICE", "ALLDONE", "HIP ERR", "ABORT", "READFAIL")):
                    out(f"G-{sfx} " + ln[:220])
            out(f"GRADE-{sfx} rc={rc}")
    # numpy FP64 kernel-anchor grade
    NPY = r'''
import numpy as np, sys
B = "/home/user/hip-kernel/b3"; O = "/home/user/hip-kernel/b4op"
TAGS = {"q17": (2048, 2048), "k17": (256, 2048), "gate17": (11008, 2048), "down17": (2048, 11008)}
def q81_deq(x):
    # mirror host quantize_q81: per 32-block along K; returns dequantized acts [N,K]
    N, K = x.shape; nb = K // 32
    xb = x.reshape(N, nb, 32)
    mx = np.abs(xb).max(axis=2)
    d = (mx / 127.0).astype(np.float16).astype(np.float64)
    dd = np.where(d == 0, 1.0, d)
    codes = np.rint(xb / dd[:, :, None])
    codes = np.clip(codes, -127, 127)
    return (codes * d[:, :, None]).reshape(N, K)
for tag, (M, K) in TAGS.items():
    Wdeq = np.load(f"{B}/{tag}.deq.f32.npy").astype(np.float64)  # [M,K]
    for N in (1, 64, 256):
        X = np.fromfile(f"{B}/{tag}_x{N}.bin", dtype=np.float32).reshape(N, K).astype(np.float64)
        anch = Wdeq @ q81_deq(X).T  # [M,N]
        cmax = np.abs(anch).max()
        anchT = anch.T.copy()  # [N,M] = Y layout
        for sfx in ("b4", "b3"):
            try:
                Y = np.fromfile(f"{O}/{tag}_y{N}_{sfx}.bin", dtype=np.float32).reshape(N, M).astype(np.float64)
            except Exception as ex:
                print(f"GRADE {tag} N={N} {sfx} MISSING {ex}"); continue
            rel = np.abs(Y - anchT).max() / cmax
            print(f"GRADE {tag} N={N} {sfx} rel={rel:.3e} {'PASS' if rel < 1e-3 else 'FAIL'}")
        y4 = np.fromfile(f"{O}/{tag}_y{N}_b4.bin", dtype=np.float32).astype(np.float64)
        y3 = np.fromfile(f"{O}/{tag}_y{N}_b3.bin", dtype=np.float32).astype(np.float64)
        print(f"DIFF {tag} N={N} b4-vs-b3 maxabs={np.abs(y4-y3).max():.3e}")
'''
    open(f"{D}/grade.py", "w").write(NPY)
    rc, o = run(f"/usr/bin/python3 {D}/grade.py 2>&1", timeout=1200)
    for ln in o.splitlines():
        if ln.startswith(("GRADE", "DIFF")):
            out(ln[:230])
    out(f"NPYGRADE rc={rc} tail={o.strip()[-200:]}")

    # ---------------- bench A/B ----------------
    hb("build bench binaries (B3 protocol, +64B pad, weak hits print)")
    bench_src = open(f"{B3}/bench.cpp").read()
    bench_src = bench_src.replace("std::vector<uint8_t> Wp((size_t)M * nb * 34);",
                                  "std::vector<uint8_t> Wp((size_t)M * nb * 34 + 64, 0);  // +64B tail pad for the asm window load")
    bench_src = bench_src.replace("if(!readfile(argv[1], Wp.data(), Wp.size())){ printf(\"READFAIL packed\\n\"); return 4; }",
                                  "if(!readfile(argv[1], Wp.data(), (size_t)M * nb * 34)){ printf(\"READFAIL packed\\n\"); return 4; }")
    bench_src = bench_src.replace('extern "C" int b8x2_linear(const float*, const void*, float*, int, int, int);',
                                  'extern "C" int b8x2_linear(const float*, const void*, float*, int, int, int);\nextern "C" int b8x2_sdwa_hits() __attribute__((weak));')
    bench_src = bench_src.replace('  carrier_destroy(hh);\n  printf("ALLDONE\\n");',
                                  '  carrier_destroy(hh);\n  printf("SDWAHITS %d\\n", b8x2_sdwa_hits ? b8x2_sdwa_hits() : -1);\n  printf("ALLDONE\\n");')
    open(f"{D}/bench4.cpp", "w").write(bench_src)
    out(f"BENCHSRC patched ({len(bench_src)} bytes)")
    for sfx, lib in (("b3", "libb8x2_b3.so"), ("b4", "libb8x2_b4.so")):
        rc, o = run(f"hipcc -O3 --offload-arch=gfx1010 --offload-arch=gfx1201 -o {D}/bench_{sfx} {D}/bench4.cpp -L{D} -l{lib[3:-3]} -Wl,-rpath,{D} -Wl,-rpath,{RB}/lib -Wl,-rpath,/opt/rocm-7.2.4/lib > {D}/cc_b{sfx}.log 2>&1; echo rc=$?; grep -E 'error' {D}/cc_b{sfx}.log | head -4; ls {D}/bench_{sfx} 2>/dev/null", timeout=900)
        out(f"BENCH-{sfx} " + o.strip().replace("\n", " | ")[:350])
    import statistics
    TAGS = {"q17": (2048, 2048), "k17": (256, 2048), "gate17": (11008, 2048), "down17": (2048, 11008)}
    for tag, (M, K) in TAGS.items():
        for N in (1, 64, 256):
            res = {}
            hits = {}
            for rep in range(3):
                for sfx in ("b3", "b4"):
                    if not os.path.exists(f"{D}/bench_{sfx}"): continue
                    rc, o = run(f"{D}/bench_{sfx} {B3}/{tag}.b8x2.bin {B3}/{tag}.wf16.bin {B3}/{tag}_x{N}.bin {M} {K} {N} 2>&1",
                                timeout=900, env={"HIP_VISIBLE_DEVICES": "1", "B8X2_SDWA_HSACO": HSACO})
                    for ln in o.splitlines():
                        if ln.startswith("BENCH"):
                            mm = re.search(r"ours_ms=([0-9.]+)", ln)
                            if mm: res.setdefault(sfx, []).append(float(mm.group(1)))
                        if ln.startswith("SDWAHITS"):
                            hits[sfx] = ln.strip()
                        if ln.startswith(("RSLT", "HIP ERR", "ABORT")):
                            out(f"BENCHWARN {tag} N={N} {sfx} " + ln[:180])
            if "b3" in res and "b4" in res:
                m3, m4 = statistics.median(res["b3"]), statistics.median(res["b4"])
                out(f"AB {tag} N={N} ours_b3_ms={m3:.4f} ours_b4_ms={m4:.4f} delta_pct={(m3-m4)/m3*100:+.1f} ratio_b4_vs_b3={m3/m4:.3f} hits_b4={hits.get('b4','?')} hits_b3={hits.get('b3','?')}")
            else:
                out(f"AB {tag} N={N} INCOMPLETE res={ {k: len(v) for k, v in res.items()} }")
            hb(f"bench {tag} N={N} done")
else:
    out("RSLT opbench NOT_RUN (lib build failed)")
CLK_STOP.set(); th.join(timeout=5)
if CLK:
    cs = sorted(CLK)
    n2000 = sum(1 for v in CLK if v >= 2000)
    out(f"CLKLOAD 5700 sclk (sysfs active level) whole job: n={len(cs)} min={cs[0]} median={cs[len(cs)//2]} max={cs[-1]} MHz frac>=2000MHz={n2000/len(CLK):.2f}")
else:
    out("CLKLOAD NO SAMPLES CAPTURED")
hb("B4-opbench DONE")
out("[done] B4-opbench")
