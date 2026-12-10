
// gfx1010_attn2.hip.cpp -- fused attention forward
// for the RX 5700 XT (gfx1010, RDNA1), v2 (SPEED
// SET item S1): the shared-memory / flash-style
// redesign of item 8's v1 kernel (library #3).
//
// What v1 did wrong for decode speed: one 64-thread
// block per (row, query); EVERY thread redundantly
// computed the full head_dim score for every key
// (64x redundant dot products), all loads went
// straight to global memory, no shared memory, no
// cooperation. Measured: 16-50x slower than the
// unfused torch path at decode.
//
// v2 design (the redesign is the deliverable):
//   - One workgroup of ATTN2_BLOCK (256) threads
//     per (row, query position); grid = (sq, rows).
//     Rows are batch*heads flattened by the caller.
//   - head_dim d <= ATTN2_MAX_D (256): thread t
//     OWNS dimension t (threads t >= d idle in the
//     dim-parallel steps and contribute 0.0f to
//     reductions). Each thread keeps exactly ONE
//     FP32 accumulator for its own dim -- the
//     output row is distributed across the block.
//   - Q row is loaded cooperatively into shared
//     memory (s_q) once per block.
//   - K and V are processed in tiles of ATTN2_TK
//     (16) keys. Each tile is loaded cooperatively
//     into shared memory (s_tile, FP16): every
//     thread loads a strided share of the tile's
//     TK*d elements, so each global element is
//     read exactly once per block (v1 re-read K
//     and V once per THREAD). The same LDS buffer
//     is reused for the V tile after the scores
//     for the tile are final.
//   - COOPERATIVE SCORES: for each key in the
//     tile, all 256 threads form the partial
//     product s_q[t] * K[j][t] for their own dim
//     simultaneously and a shared-memory tree
//     reduction (s_part) sums them -- the dot
//     product is computed ONCE, cooperatively,
//     instead of 64x redundantly as in v1.
//     Thread 0 scales and stores the score.
//   - FLASH-STYLE ONLINE SOFTMAX across tiles:
//     thread 0 maintains the FP32 running max m
//     and running sum l. Per tile: tile max ->
//     m_new = max(m, tile_max); correction
//     corr = exp(m - m_new) rescales l AND every
//     thread's accumulator; per-key weights
//     w_j = exp(s_j - m_new) are kept in shared
//     memory (s_score) for the V step. m/l/corr
//     are broadcast through shared scalars. This
//     is exactly v1's online-softmax math, lifted
//     from per-thread state to block state -- the
//     numerics (FP32 throughout, FP16 in/out) and
//     the correctness rulers are unchanged.
//   - V step: each thread accumulates its own
//     dim over the tile's keys from LDS:
//     acc = acc*corr + sum_j w_j * V[j][t].
//   - Causal masking is exact via position, as
//     v1: key j is visible to query position
//     p = qpos_offset + iq iff j <= p. Tiles past
//     the visible range are never entered and
//     keys past p inside the last tile are
//     excluded from the score/weight/V steps, so
//     causal cost is exact, never masked-after.
//   - head_dim support: 1..ATTN2_MAX_D (256). The
//     launcher rejects d outside that range. (v1
//     accepted up to 1024 via per-thread dim
//     subsets; v2 trades that range for the
//     dim-per-thread LDS design -- the tested and
//     catalogued shapes are d = 64 and 128, and
//     v1's module remains shipped for larger d.)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <math.h>

#define ATTN2_BLOCK 256
#define ATTN2_TK 16
#define ATTN2_MAX_D 256

#ifdef _WIN32
#define ATTN_EXPORT __declspec(dllexport)
#else
#define ATTN_EXPORT
#endif

template <typename T>
__device__ __forceinline__ T attn2_from_float(float x);
template <>
__device__ __forceinline__ float
attn2_from_float<float>(float x) { return x; }
template <>
__device__ __forceinline__ __half
attn2_from_float<__half>(float x) {
    return __float2half(x);
}

template <typename OUT_T>
__global__ void gfx1010_attn2_kernel(
        const __half* __restrict__ Q,
        const __half* __restrict__ K,
        const __half* __restrict__ V,
        OUT_T* __restrict__ Out,
        int sq, int skv, int d,
        float scale, int causal, int qpos_offset) {
    const int iq = (int)blockIdx.x;
    const int r = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const __half* q = Q + ((size_t)r * (size_t)sq
                           + (size_t)iq) * (size_t)d;
    const __half* kk = K + (size_t)r * (size_t)skv
                           * (size_t)d;
    const __half* vv = V + (size_t)r * (size_t)skv
                           * (size_t)d;
    OUT_T* o = Out + ((size_t)r * (size_t)sq
                      + (size_t)iq) * (size_t)d;
    const int qpos = qpos_offset + iq;
    const int nvis_total = causal
        ? min(skv, qpos + 1) : skv;

    __shared__ float s_q[ATTN2_MAX_D];
    __shared__ __half s_tile[ATTN2_TK][ATTN2_MAX_D];
    __shared__ float s_part[ATTN2_BLOCK];
    __shared__ float s_score[ATTN2_TK];
    __shared__ float s_m;
    __shared__ float s_l;
    __shared__ float s_corr;

    // Cooperative Q load: one element per thread.
    s_q[tid] = (tid < d) ? __half2float(q[tid]) : 0.0f;
    if (tid == 0) {
        s_m = -INFINITY;
        s_l = 0.0f;
        s_corr = 1.0f;
    }
    float acc = 0.0f;
    __syncthreads();

    for (int t0 = 0; t0 < nvis_total; t0 += ATTN2_TK) {
        const int tk = min(ATTN2_TK, nvis_total - t0);
        const int elems = tk * d;
        // Cooperative K tile load into LDS: each
        // global element read once per block.
        for (int e = tid; e < elems; e += ATTN2_BLOCK)
            s_tile[e / d][e % d] =
                kk[(size_t)(t0 + e / d) * (size_t)d
                   + (size_t)(e % d)];
        __syncthreads();
        // Cooperative scores: one LDS tree
        // reduction per key; the dot product is
        // computed once, by all threads together.
        for (int j = 0; j < tk; j++) {
            s_part[tid] = (tid < d)
                ? s_q[tid]
                  * __half2float(s_tile[j][tid])
                : 0.0f;
            __syncthreads();
            for (int stride = ATTN2_BLOCK / 2;
                 stride > 0; stride >>= 1) {
                if (tid < stride)
                    s_part[tid] += s_part[tid + stride];
                __syncthreads();
            }
            if (tid == 0)
                s_score[j] = s_part[0] * scale;
            __syncthreads();
        }
        // Flash-style online-softmax tile update
        // (thread 0 owns m/l; broadcast via LDS).
        if (tid == 0) {
            float tmax = s_score[0];
            for (int j = 1; j < tk; j++)
                tmax = fmaxf(tmax, s_score[j]);
            const float mn = fmaxf(s_m, tmax);
            const float corr = expf(s_m - mn);
            float sum = 0.0f;
            for (int j = 0; j < tk; j++) {
                s_score[j] = expf(s_score[j] - mn);
                sum += s_score[j];
            }
            s_l = s_l * corr + sum;
            s_m = mn;
            s_corr = corr;
        }
        __syncthreads();
        // Cooperative V tile load into the SAME
        // LDS buffer (scores are final in s_score).
        for (int e = tid; e < elems; e += ATTN2_BLOCK)
            s_tile[e / d][e % d] =
                vv[(size_t)(t0 + e / d) * (size_t)d
                   + (size_t)(e % d)];
        __syncthreads();
        // Each thread accumulates its own dim.
        if (tid < d) {
            float a = acc * s_corr;
            for (int j = 0; j < tk; j++)
                a += s_score[j]
                     * __half2float(s_tile[j][tid]);
            acc = a;
        }
        __syncthreads();
    }
    if (tid < d) {
        const float inv = (s_l > 0.0f)
            ? (1.0f / s_l) : 0.0f;
        o[tid] = attn2_from_float<OUT_T>(acc * inv);
    }
}

extern "C" ATTN_EXPORT int gfx1010_attn2_abi(void) {
    return 1;
}

extern "C" ATTN_EXPORT const char*
gfx1010_attn2_error_string(int code) {
    return hipGetErrorString((hipError_t)code);
}

// Host launcher. All pointers are HIP device
// pointers owned by the caller (torch tensors).
// stream is the caller's HIP stream handle (the
// loader passes torch's current stream), so kernel
// ordering composes with torch work. Returns 0 on
// success, else the hipError_t code.
extern "C" ATTN_EXPORT int gfx1010_attn2_launch(
        int device,
        const void* q, const void* k, const void* v,
        void* out, int out_fp32,
        int rows, int sq, int skv, int d,
        float scale, int causal, int qpos_offset,
        void* stream) {
    if (d < 1 || d > ATTN2_MAX_D)
        return (int)hipErrorInvalidValue;
    if (rows < 1 || sq < 1 || skv < 1)
        return (int)hipErrorInvalidValue;
    if (causal && qpos_offset < 0)
        return (int)hipErrorInvalidValue;
    hipError_t e = hipSetDevice(device);
    if (e != hipSuccess) return (int)e;
    dim3 grid((unsigned)sq, (unsigned)rows);
    dim3 block(ATTN2_BLOCK);
    hipStream_t st = (hipStream_t)stream;
    if (out_fp32) {
        gfx1010_attn2_kernel<float><<<grid, block, 0,
            st>>>((const __half*)q, (const __half*)k,
                  (const __half*)v, (float*)out,
                  sq, skv, d, scale, causal,
                  qpos_offset);
    } else {
        gfx1010_attn2_kernel<__half><<<grid, block, 0,
            st>>>((const __half*)q, (const __half*)k,
                  (const __half*)v, (__half*)out,
                  sq, skv, d, scale, causal,
                  qpos_offset);
    }
    return (int)hipGetLastError();
}
