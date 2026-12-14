#!/usr/bin/env python3
import os, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
D = f"{HOME}/hip-kernel/b2gemv"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=300, env=None):
    e = dict(os.environ)
    e.pop("HIP_VISIBLE_DEVICES", None)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
out(f"[hb] {time.strftime('%H:%M:%S')} bisect4 start")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
rc, o = run("for n in /sys/class/kfd/kfd/topology/nodes/*/; do echo \"node $(basename $n): $(grep -m1 'drm_render_minor' $n/properties 2>/dev/null) $(cat $n/gpu_id 2>/dev/null)\"; grep -m1 'name' $n/properties 2>/dev/null; done; echo ---; ls -la /sys/bus/pci/devices/0000:07:00.0/power/control && cat /sys/bus/pci/devices/0000:07:00.0/power/control; rocm-smi --showproductname 2>/dev/null | grep -A1 'GPU\\[' | head -12")
out("TOPO :: " + o.strip().replace("\n", " | ")[:700])
TRIV = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
__global__ void triv(float* p){ if(threadIdx.x < 64) p[threadIdx.x] = 1.0f; }
int main(){
  setbuf(stdout, NULL);
  int cnt = -1; hipGetDeviceCount(&cnt);
  printf("DEVCOUNT %d\n", cnt);
  for(int i = 0; i < cnt; i++){
    hipDeviceProp_t pr; hipGetDeviceProperties(&pr, i);
    printf("DEV %d %s %s\n", i, pr.name, pr.gcnArchName);
  }
  hipSetDevice(1);
  hipDeviceProp_t pr; hipGetDeviceProperties(&pr, 1);
  printf("USING %s\n", pr.name);
  float* dp; hipError_t e = hipMalloc(&dp, 256);
  printf("MALLOC %s\n", hipGetErrorString(e));
  printf("MARK launch triv\n");
  triv<<<1, 64>>>(dp);
  printf("MARK launch returned %s\n", hipGetErrorString(hipGetLastError()));
  e = hipDeviceSynchronize();
  printf("RSLT triv sync %s\n", hipGetErrorString(e));
  float h[64]; hipMemcpy(h, dp, sizeof(h), hipMemcpyDeviceToHost);
  printf("RSLT triv h0=%.1f h63=%.1f DONE\n", h[0], h[63]);
  return 0;
}
'''
open(f"{D}/triv.cpp", "w").write(TRIV)
rc, o = run(f"hipcc -O3 --offload-arch=gfx1010 -o {D}/triv {D}/triv.cpp 2>&1 | grep -E 'error' | head; ls -la {D}/triv 2>/dev/null", timeout=600)
out("BUILD " + o.strip().replace("\n", " | ")[:250])
if os.path.exists(f"{D}/triv"):
    rc, o = run(f"{D}/triv 2>&1", timeout=120)
    out(f"TRIV rc={rc} :: " + o.strip().replace("\n", " | ")[:600])
out("[done] B2-bisect4")
