
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
#define CK(x) do{ auto _e=(x); if(_e!=hipSuccess){ printf("HIP ERR %s @%d\n", hipGetErrorString(_e), __LINE__); exit(2);} }while(0)
#ifndef SDWA_FORM
#define SDWA_FORM 2
#endif
#if SDWA_FORM == 2
__device__ __forceinline__ int dot4_raw(int a, int b, int c){
  int r = c, p;
  asm volatile("v_mul_i32_i24_sdwa %0, %1, %2 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0" : "=v"(p) : "v"(a), "v"(b)); r += p;
  asm volatile("v_mul_i32_i24_sdwa %0, %1, %2 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1" : "=v"(p) : "v"(a), "v"(b)); r += p;
  asm volatile("v_mul_i32_i24_sdwa %0, %1, %2 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2" : "=v"(p) : "v"(a), "v"(b)); r += p;
  asm volatile("v_mul_i32_i24_sdwa %0, %1, %2 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3" : "=v"(p) : "v"(a), "v"(b)); r += p;
  return r;
}
__global__ void k_probe(const int* __restrict__ Wp, const int* __restrict__ Xp,
                        const int* __restrict__ Ws, const int* __restrict__ Xs,
                        int* __restrict__ Dout, int* __restrict__ Pout, int nblk){
  int blk = blockIdx.x * blockDim.x + threadIdx.x;
  if(blk >= nblk) return;
  int P = 0;
  #pragma unroll
  for(int i = 0; i < 8; i++){
    int wb = (int)((uint)Wp[blk*8+i] ^ 0x80808080u);
    int xb = (int)((uint)Xp[blk*8+i] ^ 0x80808080u);
    P = dot4_raw(wb, xb, P);
  }
  Pout[blk] = P;
  Dout[blk] = P - 128 * (Ws[blk] + Xs[blk]) - 32 * 16384;
}
#else
__device__ __forceinline__ int dot4_f1(int w, int x, int c){
  int r = c, p;
  int w0 = (int)(int8_t)(w);       asm volatile("v_mul_i32_i24_sdwa %0, %1, %2 dst_sel:DWORD src1_sel:BYTE_0" : "=v"(p) : "v"(w0), "v"(x)); r += p;
  int w1 = (int)(int8_t)(w >> 8);  asm volatile("v_mul_i32_i24_sdwa %0, %1, %2 dst_sel:DWORD src1_sel:BYTE_1" : "=v"(p) : "v"(w1), "v"(x)); r += p;
  int w2 = (int)(int8_t)(w >> 16); asm volatile("v_mul_i32_i24_sdwa %0, %1, %2 dst_sel:DWORD src1_sel:BYTE_2" : "=v"(p) : "v"(w2), "v"(x)); r += p;
  int w3 = (int)(int8_t)(w >> 24); asm volatile("v_mul_i32_i24_sdwa %0, %1, %2 dst_sel:DWORD src1_sel:BYTE_3" : "=v"(p) : "v"(w3), "v"(x)); r += p;
  return r;
}
__global__ void k_probe(const int* __restrict__ Wp, const int* __restrict__ Xp,
                        const int* __restrict__ Ws, const int* __restrict__ Xs,
                        int* __restrict__ Dout, int* __restrict__ Pout, int nblk){
  int blk = blockIdx.x * blockDim.x + threadIdx.x;
  if(blk >= nblk) return;
  int P = 0;
  #pragma unroll
  for(int i = 0; i < 8; i++){
    int xb = (int)((uint)Xp[blk*8+i] ^ 0x80808080u);
    P = dot4_f1(Wp[blk*8+i], xb, P);
  }
  Pout[blk] = P;
  Dout[blk] = P - 128 * Ws[blk];
}
#endif
int main(){
  int dev = -1; CK(hipGetDevice(&dev));
  hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, dev));
  printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
  if(std::string(p.name).find("5700") == std::string::npos){ printf("ABORT: not the 5700\n"); return 3; }
  printf("SDWA_FORM %d\n", SDWA_FORM);
  const int NB = 1 << 20;
  std::vector<int8_t> wc((size_t)NB * 32), xc((size_t)NB * 32);
  std::mt19937 rng(777);
  std::uniform_int_distribution<int> ui(-127, 127);
  for(auto& v : wc) v = (int8_t)ui(rng);
  for(auto& v : xc) v = (int8_t)ui(rng);
  auto setblk = [&](int blk, int8_t* src, int8_t val){ for(int j = 0; j < 32; j++) src[(size_t)blk*32+j] = val; };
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
  CK(hipMalloc(&dWp, Wp.size()*4)); CK(hipMalloc(&dXp, Xp.size()*4));
  CK(hipMalloc(&dWs, NB*4)); CK(hipMalloc(&dXs, NB*4));
  CK(hipMalloc(&dD, NB*4)); CK(hipMalloc(&dP, NB*4));
  CK(hipMemcpy(dWp, Wp.data(), Wp.size()*4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dXp, Xp.data(), Xp.size()*4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dWs, Ws.data(), NB*4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dXs, Xs.data(), NB*4, hipMemcpyHostToDevice));
  k_probe<<<(NB + 255) / 256, 256>>>(dWp, dXp, dWs, dXs, dD, dP, NB);
  CK(hipDeviceSynchronize());
  std::vector<int32_t> Dout(NB), Pout(NB);
  CK(hipMemcpy(Dout.data(), dD, NB*4, hipMemcpyDeviceToHost));
  CK(hipMemcpy(Pout.data(), dP, NB*4, hipMemcpyDeviceToHost));
  long bad = 0, pbad = 0; int fb = -1, fpb = -1;
  for(int blk = 0; blk < NB; blk++){
    if(Dout[blk] != (int32_t)anch[blk]){ bad++; if(fb < 0) fb = blk; }
#if SDWA_FORM == 2
    if(Pout[blk] != (int32_t)panch[blk]){ pbad++; if(fpb < 0) fpb = blk; }
#endif
  }
  printf("RSLT sdwa_probe form=%d blocks=%d bad=%ld %s\n", SDWA_FORM, NB, bad, bad == 0 ? "PASS" : "FAIL");
  if(fb >= 0) printf("RSLT firstbad blk=%d got=%d want=%lld P=%d Ws=%d Xs=%d\n", fb, Dout[fb], (long long)anch[fb], Pout[fb], Ws[fb], Xs[fb]);
#if SDWA_FORM == 2
  printf("RSLT sdwa_probe_rawP bad=%ld %s\n", pbad, pbad == 0 ? "PASS (raw P == unsigned biased anchor: zero-extension mechanism as documented)" : "FAIL");
  if(fpb >= 0) printf("RSLT firstbadP blk=%d got=%d want=%lld\n", fpb, Pout[fpb], (long long)panch[fpb]);
#endif
  printf("ALLDONE\n");
  return bad == 0 ? 0 : 1;
}
