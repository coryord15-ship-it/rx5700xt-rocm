#!/usr/bin/env python3
import os, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
D = f"{HOME}/hip-kernel/b2gemv"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=300, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
out(f"[hb] {time.strftime('%H:%M:%S')} gemvmini start")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
b1src = open(f"{HOME}/hip-kernel/v1/b8x2_v1.hip.cpp").read()
pre = b1src[:b1src.index("int main")]
MINI = r'''
int main(){
  setbuf(stdout, NULL);
  CK(hipSetDevice(1));
  hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, 1));
  printf("DEVICE %s\n", prop.name);
  const int M = 4096, K = 4096, nb = K/32;
  std::vector<Block> Wh((size_t)M * nb);
  std::vector<BlockA> Xh(nb);
  std::mt19937 rng(4242);
  std::uniform_real_distribution<float> uf(-2.f, 2.f);
  std::vector<float> Wf((size_t)M * K), xf(K);
  for(auto& v : Wf) v = uf(rng);
  for(auto& v : xf) v = uf(rng);
  quantize_b8x2(Wf.data(), Wh.data(), (size_t)M * nb);
  quantize_q81(xf.data(), Xh.data(), nb);
  Block *dW; BlockA *dX; float *dY;
  CK(hipMalloc(&dW, Wh.size() * sizeof(Block)));
  CK(hipMalloc(&dX, Xh.size() * sizeof(BlockA)));
  CK(hipMalloc(&dY, M * sizeof(float)));
  CK(hipMemcpy(dW, Wh.data(), Wh.size() * sizeof(Block), hipMemcpyHostToDevice));
  CK(hipMemcpy(dX, Xh.data(), Xh.size() * sizeof(BlockA), hipMemcpyHostToDevice));
  printf("MARK launching gemv_b8x2 grid=%d block=256\n", M/8);
  gemv_b8x2<<<M/8, 256>>>(dW, dX, dY, K);
  printf("MARK launched, syncing\n");
  CK(hipDeviceSynchronize());
  printf("MARK sync ok\n");
  std::vector<float> Y(M);
  CK(hipMemcpy(Y.data(), dY, M * sizeof(float), hipMemcpyDeviceToHost));
  printf("RSLT mini_gemv y0=%.4f y1=%.4f ALLDONE\n", Y[0], Y[1]);
  return 0;
}
'''
open(f"{D}/mini.hip.cpp", "w").write(pre + MINI)
rc, o = run(f"hipcc -O3 --offload-arch=gfx1010 -o {D}/mini {D}/mini.hip.cpp 2>&1 | grep -E 'error' | head -5; ls -la {D}/mini 2>/dev/null", timeout=600)
out("BUILD " + o.strip().replace("\n", " | ")[:300])
if os.path.exists(f"{D}/mini"):
    rc, o = run(f"{D}/mini 2>&1", timeout=300, env={"HIP_VISIBLE_DEVICES": "0,1,2"})
    out("RUN rc=%d :: %s" % (rc, o.strip().replace("\n", " | ")[:600]))
out("[done] B2-gemvmini")
