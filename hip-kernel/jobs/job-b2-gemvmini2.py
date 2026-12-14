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
out(f"[hb] {time.strftime('%H:%M:%S')} gemvmini2 start")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
b1src = open(f"{HOME}/hip-kernel/v1/b8x2_v1.hip.cpp").read()
pre = b1src[:b1src.index("int main")]
MINI = r'''
int main(int argc, char** argv){
  setbuf(stdout, NULL);
  int mode = atoi(argv[1]);
  CK(hipSetDevice(1));
  hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, 1));
  printf("DEVICE %s mode=%d\n", prop.name, mode);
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
  CK(hipMalloc(&dY, (size_t)M * M * sizeof(float)));
  CK(hipMemcpy(dW, Wh.data(), Wh.size() * sizeof(Block), hipMemcpyHostToDevice));
  CK(hipMemcpy(dX, Xh.data(), Xh.size() * sizeof(BlockA), hipMemcpyHostToDevice));
  if(mode == 0){
    printf("MARK launch gemm_q81 256x1024x256\n");
    gemm_b8x2_q81<<<dim3(256/16, 256/16), dim3(16,16)>>>(dW, dX, dY, 256, 1024, 256);
  } else if(mode == 1){
    printf("MARK launch gemv 256x1024\n");
    gemv_b8x2<<<256/8, 256>>>(dW, dX, dY, 1024);
  } else {
    printf("MARK launch gemv 4096x4096\n");
    gemv_b8x2<<<M/8, 256>>>(dW, dX, dY, K);
  }
  hipError_t le = hipGetLastError();
  printf("MARK launch returned err=%s\n", hipGetErrorString(le));
  CK(hipDeviceSynchronize());
  printf("RSLT mini2 mode=%d OK\n", mode);
  return 0;
}
'''
open(f"{D}/mini2.hip.cpp", "w").write(pre + MINI)
rc, o = run(f"hipcc -O3 --offload-arch=gfx1010 -o {D}/mini2 {D}/mini2.hip.cpp 2>&1 | grep -E 'error' | head -5; ls -la {D}/mini2 2>/dev/null", timeout=600)
out("BUILD " + o.strip().replace("\n", " | ")[:250])
for mode in [0, 1, 2]:
    rc, o = run(f"{D}/mini2 {mode} 2>&1", timeout=300, env={"HIP_VISIBLE_DEVICES": "0,1,2"})
    out(f"MODE {mode} rc={rc} :: " + o.strip().replace("\n", " | ")[:450])
out("[done] B2-gemvmini2")
