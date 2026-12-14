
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
