#!/usr/bin/env python3
"""HIP goal Phase B3, job bench: (A) diagnose the torch-process carrier
abort (maps + isolated tiny carrier call, output to file, unfiltered);
(B) interleaved op-vs-carrier bench in the standalone harness (B1/B2
pattern: hipEvent medians, 5 rounds x median-of-5, same session) at
N=1/64/256 for all four real tensors, with rocm-smi clock sampling.
"""
import os, subprocess, time, threading, re

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
D = f"{HOME}/hip-kernel/b3"
RB = f"{HOME}/rocblas-gfx1010-install"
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

hb("B3-bench start: preamble")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
rc, o = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d dev=$dev control=$(cat $d/power/control)\"; fi; done")
out("PWR " + o.strip().replace("\n", " | ")[:300])

hb("A: torch-process carrier diagnosis")
DIAG = r'''
import ctypes, os
import torch
print("DEV", torch.cuda.get_device_name(0), flush=True)
x = torch.zeros(8, 8, device="cuda")  # force torch CUDA/rocBLAS init paths
maps = open("/proc/self/maps").read()
libs = sorted({ln.split()[-1] for ln in maps.splitlines() if "rocblas" in ln or "hipblas" in ln})
for l in libs: print("LOADED", l, flush=True)
lib = ctypes.CDLL("/home/user/hip-kernel/b3/libb8x2.so")
lib.carrier_create.restype = ctypes.c_void_p
lib.carrier_linear.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3
lib.carrier_linear.restype = ctypes.c_int
lib.b8x2_sync.restype = ctypes.c_int
hh = lib.carrier_create()
print("HANDLE", bool(hh), flush=True)
Wf = torch.randn(64, 64, device="cuda", dtype=torch.float16)
X = torch.randn(4, 64, device="cuda", dtype=torch.float32)
Y = torch.empty(4, 64, device="cuda", dtype=torch.float32)
print("CALLING carrier_linear tiny", flush=True)
rc = lib.carrier_linear(hh, Wf.data_ptr(), X.data_ptr(), Y.data_ptr(), 4, 64, 64)
print("CARRIER_TINY rc", rc, "sync", lib.b8x2_sync(), flush=True)
print("DIAGDONE", flush=True)
'''
open(f"{D}/diag_probe.py", "w").write(DIAG)
rc, o = run(f"timeout 300 {HOME}/venv-torch-build/bin/python {D}/diag_probe.py > {D}/diag_out.txt 2>&1; echo rc=$?",
            timeout=330, env={"HIP_VISIBLE_DEVICES": "1", "PYTHONPATH": f"{HOME}/src/pytorch"})
out("DIAG-SHELL " + o.strip().replace("\n", " | ")[:200])
rc, o = run(f"cat {D}/diag_out.txt")
for ln in o.splitlines():
    out("DIAG| " + ln[:280])

hb("B: harness bench build")
BENCH = r'''
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <fstream>
extern "C" int b8x2_linear(const float*, const void*, float*, int, int, int);
extern "C" int b8x2_dequantize(const void*, __half*, int, int);
extern "C" int carrier_linear(void*, const __half*, const float*, float*, int, int, int);
extern "C" void* carrier_create();
extern "C" void carrier_destroy(void*);
#define CK(x) do{ auto _e=(x); if(_e!=hipSuccess){ printf("HIP ERR %s @%d\n", hipGetErrorString(_e), __LINE__); exit(2);} }while(0)
static bool readfile(const char* path, void* dst, size_t bytes){
  std::ifstream f(path, std::ios::binary); if(!f) return false;
  f.read((char*)dst, bytes); return (size_t)f.gcount() == bytes;
}
static double median(std::vector<double> v){ std::sort(v.begin(), v.end()); return v[v.size()/2]; }
int main(int argc, char** argv){
  // args: packed wf16 x M K N
  if(argc < 7){ printf("usage: bench packed wf16 x M K N\n"); return 2; }
  int M = atoi(argv[4]), K = atoi(argv[5]), N = atoi(argv[6]);
  int dev = -1; CK(hipGetDevice(&dev));
  hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, dev));
  printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
  if(std::string(p.name).find("5700") == std::string::npos){ printf("ABORT: not the 5700\n"); return 3; }
  int nb = K / 32;
  std::vector<uint8_t> Wp((size_t)M * nb * 34);
  std::vector<__half> Wf16((size_t)M * K);
  std::vector<float> X((size_t)N * K), Y((size_t)N * M);
  if(!readfile(argv[1], Wp.data(), Wp.size())){ printf("READFAIL packed\n"); return 4; }
  if(!readfile(argv[2], Wf16.data(), Wf16.size() * 2)){ printf("READFAIL wf16\n"); return 4; }
  if(!readfile(argv[3], X.data(), X.size() * 4)){ printf("READFAIL x\n"); return 4; }
  uint8_t* dWp; float *dX, *dY; __half *dWf, *dWdeq;
  CK(hipMalloc(&dWp, Wp.size())); CK(hipMalloc(&dX, X.size() * 4)); CK(hipMalloc(&dY, Y.size() * 4));
  CK(hipMalloc(&dWf, Wf16.size() * 2)); CK(hipMalloc(&dWdeq, Wf16.size() * 2));
  CK(hipMemcpy(dWp, Wp.data(), Wp.size(), hipMemcpyHostToDevice));
  CK(hipMemcpy(dX, X.data(), X.size() * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dWf, Wf16.data(), Wf16.size() * 2, hipMemcpyHostToDevice));
  int rc = b8x2_dequantize(dWp, dWdeq, M, K); CK(hipDeviceSynchronize());
  if(rc){ printf("RSLT bench NOT_RUN dequantize rc=%d\n", rc); return 0; }
  void* hh = carrier_create();
  if(!hh){ printf("RSLT bench NOT_RUN carrier_create failed\n"); return 0; }
  auto f_ours  = [&]{ return b8x2_linear(dX, dWp, dY, N, K, M); };
  auto f_cdeq  = [&]{ return carrier_linear(hh, dWdeq, dX, dY, N, K, M); };
  auto f_corig = [&]{ return carrier_linear(hh, dWf, dX, dY, N, K, M); };
  if(f_ours() || f_cdeq() || f_corig()){ CK(hipDeviceSynchronize()); printf("RSLT bench NOT_RUN warmup rc nonzero\n"); return 0; }
  CK(hipDeviceSynchronize());
  hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
  auto timeit = [&](auto&& fn, int reps){
    std::vector<double> ts;
    for(int r = 0; r < reps; r++){
      CK(hipEventRecord(e0)); int rrc = fn(); CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
      if(rrc){ printf("RSLT bench CALLFAIL rc=%d\n", rrc); exit(5); }
      float ms; CK(hipEventElapsedTime(&ms, e0, e1)); ts.push_back(ms);
    }
    return median(ts);
  };
  std::vector<double> t_o, t_d, t_c;
  for(int r = 0; r < 5; r++){
    t_o.push_back(timeit(f_ours, 5));
    t_d.push_back(timeit(f_cdeq, 5));
    t_c.push_back(timeit(f_corig, 5));
  }
  double mo = median(t_o), md = median(t_d), mc = median(t_c);
  double gf = 2.0 * M * N * K / 1e9;
  double wbytes = (double)M * nb * 34;
  printf("BENCH M=%d K=%d N=%d ours_ms=%.4f carrier_deq_ms=%.4f carrier_orig_ms=%.4f GFLOPS_ours=%.1f GFLOPS_cdeq=%.1f ratio_vs_cdeq=%.3f ratio_vs_corig=%.3f GBs_ours=%.1f\n",
         M, K, N, mo, md, mc, gf / mo * 1000.0, gf / md * 1000.0, md / mo, mc / mo, wbytes / mo / 1e6);
  carrier_destroy(hh);
  printf("ALLDONE\n");
  return 0;
}
'''
open(f"{D}/bench.cpp", "w").write(BENCH)
rc, o = run(f"hipcc -O3 --offload-arch=gfx1010 --offload-arch=gfx1201 -o {D}/b8x2_bench {D}/bench.cpp -L{D} -lb8x2 -Wl,-rpath,{D} -Wl,-rpath,{RB}/lib -Wl,-rpath,/opt/rocm-7.2.4/lib > {D}/cc_bench.log 2>&1; echo rc=$?; grep -E 'error' {D}/cc_bench.log | head -5; ls -la {D}/b8x2_bench 2>/dev/null", timeout=600)
out("COMPILE-BENCH " + o.strip().replace("\n", " | ")[:400])
if not os.path.exists(f"{D}/b8x2_bench"):
    out("BENCH BUILD FAILED"); out("[done] B3-bench"); raise SystemExit(1)

clocks = []
stop_clk = threading.Event()
def sampler():
    while not stop_clk.is_set():
        try:
            r = subprocess.run("rocm-smi -d 1 --showclocks 2>/dev/null", shell=True, capture_output=True, text=True, timeout=10)
            m = re.findall(r"sclk clock level: [0-9]+: \(([0-9]+)Mhz\)", r.stdout or "")
            if m: clocks.append(int(m[0]))
        except Exception:
            pass
        stop_clk.wait(0.7)
th = threading.Thread(target=sampler, daemon=True); th.start()
TAGS = {"q17": (2048, 2048), "k17": (256, 2048), "gate17": (11008, 2048), "down17": (2048, 11008)}
for tag, (M, K) in TAGS.items():
    for N in (1, 64, 256):
        hb(f"bench {tag} N={N}")
        rc, o = run(f"{D}/b8x2_bench {D}/{tag}.b8x2.bin {D}/{tag}.wf16.bin {D}/{tag}_x{N}.bin {M} {K} {N} 2>&1",
                    timeout=900, env={"HIP_VISIBLE_DEVICES": "1"})
        for ln in o.splitlines():
            if ln.startswith(("BENCH", "DEVICE", "RSLT", "ALLDONE", "HIP ERR", "ABORT")):
                out(f"{tag} " + ln[:280])
        out(f"BENCHRUN {tag} N={N} rc={rc}")
stop_clk.set()
if clocks:
    cs = sorted(clocks)
    out(f"CLKLOAD 5700 sclk during bench: n={len(cs)} min={cs[0]} median={cs[len(cs)//2]} max={cs[-1]} MHz")
else:
    out("CLKLOAD none captured")
hb("B3-bench DONE")
out("[done] B3-bench")
