#!/usr/bin/env python3
"""HIP goal Phase B2, job gemv: GEMV improvements at 4096x4096, interleaved
against the B1 kernel in-session, all graded vs the FP64 host anchor.
Variants:
  b1        - B1's gemv_b8x2 verbatim (warp/row, strided 4B loads)
  b1_cfg2   - same kernel, 64-thread blocks
  v2_lds    - warp/row; row byte-stream staged via coalesced uint4 loads
              into LDS, compute reads from LDS (4 warps/block)
  v3_win    - warp/row; each lane owns 4 contiguous blocks, loads its 144B
              window as 9x uint4 into registers, extracts packs in-register
  v4_ldg    - B1 shape with __ldg loads
Clocks sampled under load (fixed rocm-smi regex). 5700 only (ordinal 1,
name-asserted by the harness DEVICE line). No models - network watch N/A.
"""
import os, subprocess, threading, time, re

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
D = f"{HOME}/hip-kernel/b2gemv"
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

hb("B2-gemv start: preamble")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
rc, o = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d dev=$dev control=$(cat $d/power/control)\"; fi; done")
out("PWR " + o.strip().replace("\n", " | ")[:300])
rc, o = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[[0-9]\\].*Used'")
out("VRAM " + " | ".join(l.strip() for l in o.splitlines() if "Used" in l)[:250])
os.makedirs(D, exist_ok=True)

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

b1src = open(f"{HOME}/hip-kernel/v1/b8x2_v1.hip.cpp").read()
cut = b1src.index("int main")
pre = b1src[:cut]

VARIANTS = r'''
// ---------- B2 GEMV variants ----------
// V2: LDS-staged stream. Warp per row; row bytes loaded as uint4 (coalesced),
// compute from LDS. Template: warps per block.
template<int WPB>
__global__ void gemv_v2_lds(const Block* __restrict__ W, const BlockA* __restrict__ X,
                            float* __restrict__ Y, int K){
  extern __shared__ uint4 s_stream[];  // WPB * (nb*34/16) uint4
  int warp = threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  int row = blockIdx.x * WPB + warp;
  int nb = K / 32;
  int n4 = nb * 34 / 16;  // 272 for K=4096
  const uint4* src = (const uint4*)(W + (size_t)row * nb);
  uint4* dst = s_stream + warp * n4;
  for(int i = lane; i < n4; i += 32) dst[i] = src[i];
  __syncwarp();
  const Block* wrow = (const Block*)dst;
  float acc = 0.f;
  for(int b = lane; b < nb; b += 32){
    const Block& wb = wrow[b];
    const BlockA& xb = X[b];
    int sumi = 0;
    #pragma unroll
    for(int j = 0; j < 8; j++){
      int wv, xv;
      memcpy(&wv, wb.qs + 4*j, 4);
      memcpy(&xv, xb.qs + 4*j, 4);
      sumi = dp4a_(wv, xv, sumi);
    }
    acc += h2f(wb.d) * h2f(xb.d) * (float)sumi;
  }
  #pragma unroll
  for(int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
  if(lane == 0) Y[row] = acc;
}
// V4: B1 shape, __ldg loads.
__global__ void gemv_v4_ldg(const Block* __restrict__ W, const BlockA* __restrict__ X,
                            float* __restrict__ Y, int K){
  int row = blockIdx.x * (blockDim.x/32) + (threadIdx.x/32);
  int lane = threadIdx.x % 32;
  int nb = K/32;
  float acc = 0.f;
  const Block* wrow = W + (size_t)row * nb;
  for(int b = lane; b < nb; b += 32){
    const Block& wb = wrow[b];
    const BlockA& xb = X[b];
    int sumi = 0;
    #pragma unroll
    for(int j = 0; j < 8; j++){
      int wv = __ldg((const int*)(wb.qs + 4*j));
      int xv = __ldg((const int*)(xb.qs + 4*j));
      sumi = dp4a_(wv, xv, sumi);
    }
    acc += h2f(wb.d) * h2f(xb.d) * (float)sumi;
  }
  #pragma unroll
  for(int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
  if(lane == 0) Y[row] = acc;
}
// V3: register window. Lane owns 4 contiguous blocks (nb=128); loads its
// 144B window (9x uint4) at 16B alignment, extracts packs in-register.
__device__ __forceinline__ int win_rd32(const uint* wv, int o){
  int w = o >> 2, s = 8 * (o & 3);
  return s == 0 ? (int)wv[w] : (int)((wv[w] >> s) | (wv[w+1] << (32 - s)));
}
__device__ __forceinline__ float win_scale(const uint* wv, int o){
  int w = o >> 2, s = 8 * (o & 3);
  uint bits = (s == 0) ? (wv[w] & 0xffffu) : ((wv[w] >> s) | (wv[w+1] << (32 - s))) & 0xffffu;
  __half h = *(__half*)&bits;
  return __half2float(h);
}
template<int OFF>
__device__ __forceinline__ float v3_lane_compute(const uint* wv, const BlockA* X){
  float acc = 0.f;
  #pragma unroll
  for(int j = 0; j < 4; j++){
    int boff = OFF + 34*j;
    float wd = win_scale(wv, boff);
    const BlockA& xb = X[j];  // caller offsets X by lane*4
    int sumi = 0;
    #pragma unroll
    for(int w = 0; w < 8; w++){
      int wv32 = win_rd32(wv, boff + 2 + 4*w);
      int xv;
      memcpy(&xv, xb.qs + 4*w, 4);
      sumi = dp4a_(wv32, xv, sumi);
    }
    acc += wd * h2f(xb.d) * (float)sumi;
  }
  return acc;
}
__global__ void gemv_v3_win(const Block* __restrict__ W, const BlockA* __restrict__ X,
                            float* __restrict__ Y, int K){
  int row = blockIdx.x * (blockDim.x/32) + (threadIdx.x/32);
  int lane = threadIdx.x % 32;
  int nb = K/32;  // 128
  const uint4* stream = (const uint4*)(W + (size_t)row * nb);
  int base4 = (17*lane - (lane & 1)) / 2;  // uint4 index of window base in row
  uint4 win[9];
  #pragma unroll
  for(int i = 0; i < 9; i++) win[i] = stream[base4 + i];
  uint wv[36];
  memcpy(wv, win, sizeof(wv));
  float acc;
  if(lane & 1) acc = v3_lane_compute<8>(wv, X + lane*4);
  else         acc = v3_lane_compute<0>(wv, X + lane*4);
  #pragma unroll
  for(int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
  if(lane == 0) Y[row] = acc;
}
'''

MAIN = r'''
// median() comes from the B1 pre-main source
template<typename F>
static double timeit_f(F&& f, int reps){
  std::vector<double> ts;
  for(int i = 0; i < reps; i++){
    hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    CK(hipEventRecord(a)); f(); CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
    float ms; CK(hipEventElapsedTime(&ms, a, b)); ts.push_back(ms);
    hipEventDestroy(a); hipEventDestroy(b);
  }
  return median(ts);
}
int main(){
  setbuf(stdout, NULL);
  printf("MARK start\n");
  CK(hipSetDevice(1));
  hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, 1));
  printf("DEVICE %s arch=%s\n", prop.name, prop.gcnArchName);
  if(std::string(prop.name).find("5700") == std::string::npos){ printf("ABORT not the 5700\n"); return 3; }
  const int M = 4096, K = 4096;
  const int nb = K / 32;
  std::mt19937 rng(4242);
  std::uniform_real_distribution<float> uf(-2.f, 2.f);
  std::vector<float> Wf((size_t)M * K), xf(K);
  for(auto& v : Wf) v = uf(rng);
  for(auto& v : xf) v = uf(rng);
  std::vector<Block> Wh((size_t)M * nb);
  std::vector<BlockA> Xh(nb);
  quantize_b8x2(Wf.data(), Wh.data(), (size_t)M * nb);
  quantize_q81(xf.data(), Xh.data(), nb);
  // FP64 anchor
  std::vector<double> ref(M, 0.0);
  for(int m = 0; m < M; m++){
    double s = 0.0;
    for(int b = 0; b < nb; b++){
      const Block& wb = Wh[(size_t)m * nb + b];
      const BlockA& xb = Xh[b];
      for(int j = 0; j < 32; j++) s += (double)deq_w(wb, j) * (double)deq_a(xb, j);
    }
    ref[m] = s;
  }
  double cmax = 0.0; for(double v : ref) cmax = fmax(cmax, fabs(v));
  Block *dW; BlockA *dX; float *dY;
  CK(hipMalloc(&dW, Wh.size() * sizeof(Block)));
  CK(hipMalloc(&dX, Xh.size() * sizeof(BlockA)));
  CK(hipMalloc(&dY, M * sizeof(float)));
  CK(hipMemcpy(dW, Wh.data(), Wh.size() * sizeof(Block), hipMemcpyHostToDevice));
  CK(hipMemcpy(dX, Xh.data(), Xh.size() * sizeof(BlockA), hipMemcpyHostToDevice));
  printf("MARK data ready\n");
  auto grade = [&](const char* tag, auto&& launch){
    printf("MARK grade %s\n", tag);
    CK(hipMemset(dY, 0, M * sizeof(float)));
    launch(); CK(hipDeviceSynchronize());
    std::vector<float> Y(M);
    CK(hipMemcpy(Y.data(), dY, M * sizeof(float), hipMemcpyDeviceToHost));
    double mx = 0.0;
    for(int m = 0; m < M; m++) mx = fmax(mx, fabs((double)Y[m] - ref[m]));
    printf("RSLT grade %s M=%d K=%d maxabs=%.3e rel=%.3e %s\n", tag, M, K, mx, mx/cmax, (mx/cmax < 1e-3 ? "PASS" : "FAIL"));
    fflush(stdout);
  };
  const double bytes = (double)M * nb * sizeof(Block) + (double)nb * sizeof(BlockA);
  auto bench = [&](const char* tag, auto&& launch){
    std::vector<double> ts;
    for(int r = 0; r < 5; r++) ts.push_back(timeit_f(launch, 5));
    double med = median(ts);
    printf("RSLT time %s M=%d K=%d med_ms=%.4f GBs=%.1f\n", tag, M, K, med, bytes / med / 1e6);
    fflush(stdout);
  };
  auto L_b1   = [&]{ gemv_b8x2<<<M/8, 256>>>(dW, dX, dY, K); };
  auto L_b1c2 = [&]{ gemv_b8x2<<<M/2, 64>>>(dW, dX, dY, K); };
  auto L_v2   = [&]{ gemv_v2_lds<4><<<M/4, 128, 4 * (nb * 34 / 16) * sizeof(uint4)>>>(dW, dX, dY, K); };
  auto L_v3   = [&]{ gemv_v3_win<<<M/8, 256>>>(dW, dX, dY, K); };
  auto L_v4   = [&]{ gemv_v4_ldg<<<M/8, 256>>>(dW, dX, dY, K); };
  grade("b1", L_b1);
  grade("b1_cfg2", L_b1c2);
  grade("v2_lds", L_v2);
  grade("v3_win", L_v3);
  grade("v4_ldg", L_v4);
  // interleaved bench rounds
  for(int round = 0; round < 3; round++){
    bench("b1", L_b1);
    bench("v2_lds", L_v2);
    bench("v3_win", L_v3);
    bench("v4_ldg", L_v4);
    bench("b1_cfg2", L_b1c2);
  }
  printf("ALLDONE\n");
  return 0;
}
'''
src = pre + VARIANTS + MAIN
open(f"{D}/b8x2_gemv.hip.cpp", "w").write(src)
hb(f"build GEMV harness ({len(src)} bytes)")
rc, o = run(f"hipcc -O3 --offload-arch=gfx1010 --offload-arch=gfx1201 -o {D}/b8x2_gemv {D}/b8x2_gemv.hip.cpp > {D}/cc.log 2>&1; echo rc=$?; grep -E 'error' {D}/cc.log | head -8; ls -la {D}/b8x2_gemv 2>/dev/null", timeout=900)
out("COMPILE " + o.strip().replace("\n", " | ")[:500])
if os.path.exists(f"{D}/b8x2_gemv"):
    th = threading.Thread(target=sampler, daemon=True); th.start()
    rc, o = run(f"{D}/b8x2_gemv 2>&1", timeout=1200, env={"HIP_VISIBLE_DEVICES": "0,1,2"})
    stop_clk.set()
    for ln in o.splitlines():
        if ln.startswith(("RSLT", "DEVICE", "ALLDONE", "HIP ERR", "ABORT", "MARK")):
            out(ln[:230])
    out(f"RUN rc={rc} raw_tail={o.strip()[-400:]}")
    if clocks:
        cs = sorted(clocks)
        out(f"CLKLOAD 5700 sclk during bench: n={len(cs)} min={cs[0]} median={cs[len(cs)//2]} max={cs[-1]} MHz")
    else:
        out("CLKLOAD none captured")
else:
    out("RSLT gemv NOT_RUN (build failed)")
hb("B2-gemv DONE")
out("[done] B2-gemv")
