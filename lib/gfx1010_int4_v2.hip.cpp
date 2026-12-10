
// gfx1010_int4_v2.hip.cpp -- TILED fused INT4-packed
// GEMM with IN-KERNEL unpack for the RX 5700 XT
// (gfx1010, RDNA1), v2 (SPEED SET item S2).
// Project library candidate #6 (rolling queue).
//
// PACKING (items 4e/9 convention, matched exactly):
// values are integers in [-8, 7]; BOTH operands
// are packed 2-per-byte along their LAST axis.
// A is M x K, packed along K: A_packed is
// M x (K/2) bytes; byte A_packed[m][k>>1] holds
// A[m][k] with k even in its LOW nibble and A[m][k]
// with k odd in its HIGH nibble. B is K x N, packed
// along N: B_packed is K x (N/2) bytes; byte
// B_packed[k][n>>1] holds B[k][n] with n even in
// its LOW nibble and B[k][n] with n odd in its
// HIGH nibble. Each nibble is the two's-complement
// low 4 bits of the value (v & 0xF); unpacking
// sign-extends from 4 bits (nibble >= 8 means
// value = nibble - 16).
//
// TILE GEOMETRY (the v2 redesign; v1 was one
// thread per output element, no shared memory):
//   - Workgroup tile of C: TILE_M x TILE_N
//     = 64 x 64.
//   - K step: TILE_K = 32 values. Per K step, the
//     A tile (64 x 32 values, from 64 x 16 packed
//     bytes) and the B tile (32 x 64 values, from
//     32 x 32 packed bytes) are staged through
//     shared memory (LDS); the nibble unpack
//     happens DURING the staging load, so global
//     memory only ever holds / moves packed bytes
//     and LDS holds unpacked INT8 values.
//   - Workgroup: 256 threads as a 16 x 16 thread
//     tile; each thread computes a MICRO_M x
//     MICRO_N = 4 x 4 micro-tile of C with INT32
//     accumulators in registers (16 per thread).
//   - Staging loads: 1024 packed bytes per operand
//     tile / 256 threads = 4 consecutive packed
//     bytes per thread. When the thread's global
//     address is 4-byte aligned AND all 4 bytes
//     are in bounds, the 4 bytes are fetched with
//     ONE uint32 load (8 INT4 values); otherwise
//     guarded scalar byte loads are used and
//     out-of-range bytes stage as 0 (a zero value
//     contributes 0 to the sum, so partial edge
//     tiles -- M, N or K not a multiple of the
//     tile geometry -- stay exact). The 4 bytes a
//     thread loads never cross a packed-row
//     boundary: A's packed segment per K step is
//     16 bytes (16 % 4 == 0) and B's packed row
//     segment per tile is 32 bytes (32 % 4 == 0),
//     and each thread's start offset is a multiple
//     of 4 within its row segment.
//   - LDS layout: sA is [TILE_M][TILE_K + 1] and
//     sB is [TILE_K][TILE_N + 1] signed char; the
//     +1 padding breaks the stride pattern that
//     would otherwise make the compute phase's
//     column reads (sA[row][kk] across the 16
//     thread rows, sB[kk][col] across a row) hit
//     the same LDS banks in lockstep.
//   - Sync discipline: exactly two __syncthreads()
//     per K step -- one after staging (no thread
//     computes from LDS until every staged value
//     is visible) and one after compute (no thread
//     overwrites LDS for the next K step until
//     every thread has finished reading it). All
//     256 threads reach both barriers on every K
//     step: the staging and compute loops have no
//     data-dependent early exit, and the only
//     bounds guards are INSIDE the loads/stores,
//     never around a barrier.
//   - INT32 accumulate: |term| <= 64 and the
//     launcher rejects any K with 64 * K near
//     INT32 limits, so the sum cannot overflow
//     for any accepted shape (K = 4096 bounds
//     |sum| <= 262144).
//   - C is INT32 out, row-major M x N, matching
//     items 4e/9's INT32-out GEMM contract.
#include <hip/hip_runtime.h>
#include <stdint.h>

#define I42_TILE_M 64
#define I42_TILE_N 64
#define I42_TILE_K 32
#define I42_MICRO_M 4
#define I42_MICRO_N 4
#define I42_THREADS 256
#define I42_SA_STRIDE (I42_TILE_K + 1)
#define I42_SB_STRIDE (I42_TILE_N + 1)
#define I42_A_BYTES_PER_ROW (I42_TILE_K / 2)
#define I42_B_BYTES_PER_ROW (I42_TILE_N / 2)

#ifdef _WIN32
#define I42_EXPORT __declspec(dllexport)
#else
#define I42_EXPORT
#endif

__device__ __forceinline__ int i42_unpack(
        unsigned char byte, int odd) {
    int nib = odd ? (int)(byte >> 4) : (int)(byte & 0x0F);
    return (nib >= 8) ? (nib - 16) : nib;
}

__global__ void gfx1010_int42_gemm_kernel(
        const unsigned char* __restrict__ A,
        const unsigned char* __restrict__ B,
        int* __restrict__ C,
        int M, int N, int K) {
    __shared__ signed char sA[I42_TILE_M * I42_SA_STRIDE];
    __shared__ signed char sB[I42_TILE_K * I42_SB_STRIDE];
    const int tid = (int)threadIdx.x;
    const int m0 = (int)blockIdx.y * I42_TILE_M;
    const int n0 = (int)blockIdx.x * I42_TILE_N;
    // Thread tile: 16 x 16 threads, 4 x 4 each.
    const int tm = tid >> 4;
    const int tn = tid & 15;
    const int khalf = K >> 1;
    const int nhalf = N >> 1;
    int acc[I42_MICRO_M][I42_MICRO_N];
    #pragma unroll
    for (int r = 0; r < I42_MICRO_M; r++)
        #pragma unroll
        for (int c = 0; c < I42_MICRO_N; c++)
            acc[r][c] = 0;
    for (int kt = 0; kt < K; kt += I42_TILE_K) {
        // ---- stage A tile: 64 rows x 16 packed
        // bytes; thread loads bytes [p0, p0+4) of
        // the 1024-byte tile, p0 = tid * 4.
        {
            const int p0 = tid * 4;
            const int r = p0 / I42_A_BYTES_PER_ROW;
            const int cb = p0 % I42_A_BYTES_PER_ROW;
            const int gm = m0 + r;
            const int gkb = (kt >> 1) + cb;
            unsigned char bytes[4];
            const unsigned char* src =
                A + (size_t)gm * (size_t)khalf
                  + (size_t)gkb;
            if (gm < M && gkb + 3 < khalf
                    && (((uintptr_t)src) & 3u) == 0u) {
                const unsigned int w =
                    *(const unsigned int*)src;
                bytes[0] = (unsigned char)(w & 0xFFu);
                bytes[1] = (unsigned char)(
                    (w >> 8) & 0xFFu);
                bytes[2] = (unsigned char)(
                    (w >> 16) & 0xFFu);
                bytes[3] = (unsigned char)(
                    (w >> 24) & 0xFFu);
            } else {
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    bytes[j] = (gm < M
                                && gkb + j < khalf)
                        ? src[j] : (unsigned char)0;
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const int kk = (cb + j) * 2;
                sA[r * I42_SA_STRIDE + kk] =
                    (signed char)i42_unpack(bytes[j], 0);
                sA[r * I42_SA_STRIDE + kk + 1] =
                    (signed char)i42_unpack(bytes[j], 1);
            }
        }
        // ---- stage B tile: 32 rows (k) x 32 packed
        // bytes (n); thread loads bytes [p0, p0+4)
        // of the 1024-byte tile, p0 = tid * 4.
        {
            const int p0 = tid * 4;
            const int kr = p0 / I42_B_BYTES_PER_ROW;
            const int cb = p0 % I42_B_BYTES_PER_ROW;
            const int gk = kt + kr;
            const int gnb = (n0 >> 1) + cb;
            unsigned char bytes[4];
            const unsigned char* src =
                B + (size_t)gk * (size_t)nhalf
                  + (size_t)gnb;
            if (gk < K && gnb + 3 < nhalf
                    && (((uintptr_t)src) & 3u) == 0u) {
                const unsigned int w =
                    *(const unsigned int*)src;
                bytes[0] = (unsigned char)(w & 0xFFu);
                bytes[1] = (unsigned char)(
                    (w >> 8) & 0xFFu);
                bytes[2] = (unsigned char)(
                    (w >> 16) & 0xFFu);
                bytes[3] = (unsigned char)(
                    (w >> 24) & 0xFFu);
            } else {
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    bytes[j] = (gk < K
                                && gnb + j < nhalf)
                        ? src[j] : (unsigned char)0;
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const int nn = (cb + j) * 2;
                sB[kr * I42_SB_STRIDE + nn] =
                    (signed char)i42_unpack(bytes[j], 0);
                sB[kr * I42_SB_STRIDE + nn + 1] =
                    (signed char)i42_unpack(bytes[j], 1);
            }
        }
        __syncthreads();
        // ---- compute: 4 x 4 register micro-tile.
        #pragma unroll
        for (int kk = 0; kk < I42_TILE_K; kk++) {
            int av[I42_MICRO_M];
            int bv[I42_MICRO_N];
            #pragma unroll
            for (int r = 0; r < I42_MICRO_M; r++)
                av[r] = (int)sA[(tm * I42_MICRO_M + r)
                                * I42_SA_STRIDE + kk];
            #pragma unroll
            for (int c = 0; c < I42_MICRO_N; c++)
                bv[c] = (int)sB[kk * I42_SB_STRIDE
                                + tn * I42_MICRO_N + c];
            #pragma unroll
            for (int r = 0; r < I42_MICRO_M; r++)
                #pragma unroll
                for (int c = 0; c < I42_MICRO_N; c++)
                    acc[r][c] += av[r] * bv[c];
        }
        __syncthreads();
    }
    // ---- store the micro-tile (bounds-guarded;
    // no barrier in this phase).
    #pragma unroll
    for (int r = 0; r < I42_MICRO_M; r++) {
        const int gm = m0 + tm * I42_MICRO_M + r;
        if (gm >= M) continue;
        #pragma unroll
        for (int c = 0; c < I42_MICRO_N; c++) {
            const int gn = n0 + tn * I42_MICRO_N + c;
            if (gn < N)
                C[(size_t)gm * (size_t)N
                  + (size_t)gn] = acc[r][c];
        }
    }
}

extern "C" I42_EXPORT int gfx1010_int42_abi(void) {
    return 1;
}

extern "C" I42_EXPORT const char*
gfx1010_int42_error_string(int code) {
    return hipGetErrorString((hipError_t)code);
}

// Host launcher. All pointers are HIP device
// pointers owned by the caller (torch tensors):
// A is the PACKED A (M x K/2 uint8), B is the
// PACKED B (K x N/2 uint8), C is INT32 M x N.
// stream is the caller's HIP stream handle (the
// loader passes torch's current stream), so kernel
// ordering composes with torch work. Returns 0 on
// success, else the hipError_t code. K and N must
// be even (the packing pairs along those axes).
extern "C" I42_EXPORT int gfx1010_int42_launch(
        int device,
        const void* a, const void* b, void* c,
        int M, int N, int K, void* stream) {
    if (M < 1 || N < 1 || K < 1) return (int)hipErrorInvalidValue;
    if ((K & 1) != 0 || (N & 1) != 0)
        return (int)hipErrorInvalidValue;
    if ((long long)K * 64LL > 2000000000LL)
        return (int)hipErrorInvalidValue;
    hipError_t e = hipSetDevice(device);
    if (e != hipSuccess) return (int)e;
    dim3 block(I42_THREADS);
    dim3 grid((unsigned)((N + I42_TILE_N - 1)
                         / I42_TILE_N),
              (unsigned)((M + I42_TILE_M - 1)
                         / I42_TILE_M));
    hipStream_t st = (hipStream_t)stream;
    gfx1010_int42_gemm_kernel<<<grid, block, 0, st>>>(
        (const unsigned char*)a,
        (const unsigned char*)b, (int*)c, M, N, K);
    return (int)hipGetLastError();
}
