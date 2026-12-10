
// gfx1010_attn.hip.cpp -- fused attention forward
// for the RX 5700 XT (gfx1010, RDNA1), v1:
// correctness-first. Project library candidate #3
// (rolling queue item 8).
//
// Design (deliberately simple; speed is measured,
// not promised):
//   - One thread block per (row, query position);
//     grid = (sq, rows), block = 64 threads. Rows
//     are batch*heads flattened by the caller.
//   - Each thread owns a strided subset of the
//     head_dim (dims tid, tid+64, ...) and keeps
//     its own FP32 online-softmax state for those
//     dims: running max m, running sum l, and FP32
//     accumulators acc[]. The attention SCORE for
//     each key is a full head_dim dot product, so
//     every thread computes it redundantly -- no
//     shared memory, no wave intrinsics, no cross-
//     thread reduction, nothing to get subtly
//     wrong. v2 can add shared-memory score
//     broadcast; v1's job is to be CORRECT.
//   - Online softmax (Milakov & Gimelshein): for
//     each visible key j with score s:
//       mn = max(m, s); corr = exp(m - mn);
//       w = exp(s - mn); l = l*corr + w;
//       acc[d] = acc[d]*corr + w * V[j][d]; m = mn.
//     Output = acc[d] / l. All accumulation FP32;
//     Q/K/V are FP16; output is FP16 (or FP32 in
//     the templated variant).
//   - Causal masking: key j is visible to query
//     position p iff j <= p, with
//     p = qpos_offset + query index. Prefill
//     passes qpos_offset = 0; a decode step passes
//     sq = 1 and qpos_offset = kv_len - 1 (or runs
//     non-causal, which admits the same set). The
//     loop breaks at the first invisible key, so
//     causal cost is exact, never masked-after.
//   - head_dim support: any d with
//     ceil(d / 64) <= ATTN_MAX_D_PER_THREAD (16),
//     i.e. d <= 1024; the tests use 64 and 128.
//     The launcher rejects d outside 1..1024.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <math.h>

#define ATTN_BLOCK 64
#define ATTN_MAX_D_PER_THREAD 16

#ifdef _WIN32
#define ATTN_EXPORT __declspec(dllexport)
#else
#define ATTN_EXPORT
#endif

template <typename T>
__device__ __forceinline__ T attn_from_float(float x);
template <>
__device__ __forceinline__ float
attn_from_float<float>(float x) { return x; }
template <>
__device__ __forceinline__ __half
attn_from_float<__half>(float x) {
    return __float2half(x);
}

template <typename OUT_T>
__global__ void gfx1010_attn_kernel(
        const __half* __restrict__ Q,
        const __half* __restrict__ K,
        const __half* __restrict__ V,
        OUT_T* __restrict__ Out,
        int sq, int skv, int d,
        float scale, int causal, int qpos_offset) {
    const int iq = (int)blockIdx.x;
    const int r = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int nt = (int)blockDim.x;
    const __half* q = Q + ((size_t)r * (size_t)sq
                           + (size_t)iq) * (size_t)d;
    const __half* kk = K + (size_t)r * (size_t)skv
                           * (size_t)d;
    const __half* vv = V + (size_t)r * (size_t)skv
                           * (size_t)d;
    OUT_T* o = Out + ((size_t)r * (size_t)sq
                      + (size_t)iq) * (size_t)d;
    const int qpos = qpos_offset + iq;
    float acc[ATTN_MAX_D_PER_THREAD];
    for (int i = 0; i < ATTN_MAX_D_PER_THREAD; i++)
        acc[i] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    for (int j = 0; j < skv; j++) {
        if (causal && j > qpos) break;
        const __half* kj = kk + (size_t)j * (size_t)d;
        float s = 0.0f;
        for (int dd = 0; dd < d; dd++)
            s += __half2float(q[dd])
                 * __half2float(kj[dd]);
        s *= scale;
        const float mn = fmaxf(m, s);
        const float corr = expf(m - mn);
        const float w = expf(s - mn);
        l = l * corr + w;
        const __half* vj = vv + (size_t)j * (size_t)d;
        int idx = 0;
        for (int dd = tid; dd < d; dd += nt, idx++)
            acc[idx] = acc[idx] * corr
                       + w * __half2float(vj[dd]);
        m = mn;
    }
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    int idx = 0;
    for (int dd = tid; dd < d; dd += nt, idx++)
        o[dd] = attn_from_float<OUT_T>(acc[idx] * inv);
}

extern "C" ATTN_EXPORT int gfx1010_attn_abi(void) {
    return 1;
}

extern "C" ATTN_EXPORT const char*
gfx1010_attn_error_string(int code) {
    return hipGetErrorString((hipError_t)code);
}

// Host launcher. All pointers are HIP device
// pointers owned by the caller (torch tensors).
// stream is the caller's HIP stream handle (the
// loader passes torch's current stream), so kernel
// ordering composes with torch work. Returns 0 on
// success, else the hipError_t code.
extern "C" ATTN_EXPORT int gfx1010_attn_launch(
        int device,
        const void* q, const void* k, const void* v,
        void* out, int out_fp32,
        int rows, int sq, int skv, int d,
        float scale, int causal, int qpos_offset,
        void* stream) {
    if (d < 1 || d > ATTN_BLOCK
                              * ATTN_MAX_D_PER_THREAD)
        return (int)hipErrorInvalidValue;
    if (rows < 1 || sq < 1 || skv < 1)
        return (int)hipErrorInvalidValue;
    hipError_t e = hipSetDevice(device);
    if (e != hipSuccess) return (int)e;
    dim3 grid((unsigned)sq, (unsigned)rows);
    dim3 block(ATTN_BLOCK);
    hipStream_t st = (hipStream_t)stream;
    if (out_fp32) {
        gfx1010_attn_kernel<float><<<grid, block, 0,
            st>>>((const __half*)q, (const __half*)k,
                  (const __half*)v, (float*)out,
                  sq, skv, d, scale, causal,
                  qpos_offset);
    } else {
        gfx1010_attn_kernel<__half><<<grid, block, 0,
            st>>>((const __half*)q, (const __half*)k,
                  (const __half*)v, (__half*)out,
                  sq, skv, d, scale, causal,
                  qpos_offset);
    }
    return (int)hipGetLastError();
}
