#!/usr/bin/env python3
import os, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
D = "/home/user/hip-kernel/b2recon"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=300):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
out(f"[hb] {time.strftime('%H:%M:%S')} recon start")
os.makedirs(D, exist_ok=True)
open(f"{D}/add4.cpp", "w").write(r'''
#include <hip/hip_runtime.h>
extern "C" __global__ void __launch_bounds__(256) add4(const int* __restrict__ a, const int* __restrict__ b, const int* __restrict__ c, int* __restrict__ o){
  int i = (int)threadIdx.x;
  o[i] = a[i] + b[i] + c[i];
}
''')
LLVM = "/opt/rocm-7.2.4/llvm/bin"
rc, o = run(f"cd {D} && hipcc -O3 --offload-arch=gfx1010 -c add4.cpp -o add4.o 2>&1; ls -la add4.o")
out("COMPILE " + o.strip().replace("\n", " | ")[:300])
rc, o = run(f"{LLVM}/clang-offload-bundler -list -type=o -input {D}/add4.o 2>&1")
out("BUNDLES " + o.strip().replace("\n", " | ")[:500])
# try unbundling with each listed target
for tgt in [l.strip() for l in o.splitlines() if "gfx1010" in l]:
    rc2, o2 = run(f"{LLVM}/clang-offload-bundler -unbundle -type=o -input {D}/add4.o -targets={tgt} -output {D}/dev.o 2>&1; ls -la {D}/dev.o 2>/dev/null")
    out(f"UNBUNDLE tgt={tgt} :: " + o2.strip().replace("\n", " | ")[:200])
    if os.path.exists(f"{D}/dev.o"):
        rc3, o3 = run(f"{LLVM}/llvm-objdump -d --no-show-raw-insn {D}/dev.o 2>&1 | head -80")
        out("DISASM-BEGIN")
        out(o3[:3500])
        out("DISASM-END")
        break
out(f"[hb] {time.strftime('%H:%M:%S')} recon DONE")
out("[done] B2-recon")
