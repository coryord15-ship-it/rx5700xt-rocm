
// gfx1010_int4.hip.cpp -- fused INT4-packed GEMM
// with IN-KERNEL unpack for the RX 5700 XT
// (gfx1010, RDNA1), v1: correctness-first. Project
// library candidate #4 (rolling queue item 9,
// first fallback build).
//
// PACKING (item 4e's convention, matched exactly):
// values are integers in [-8, 7]; BOTH operands
// are packed 2-per-byte along their LAST axis.
// A is M x K, packed along K: A_packed is
// M x (K/2) bytes; byte A_packed[m][k>>1] holds
// A[m][k] with k even in its LOW nibble and A[m][k]
// with k odd in its HIGH nibble. B is K x N, packed
// along N (item 4e packed B along its last axis
// too -- preserved, not "fixed"): B_packed is
// K x (N/2) bytes; byte B_packed[k][n>>1] holds
// B[k][n] with n even in its LOW nibble and B[k][n]
// with n odd in its HIGH nibble. Each nibble is the
// two's-complement low 4 bits of the value
// (v & 0xF); unpacking sign-extends from 4 bits
// (nibble >= 8 means value = nibble - 16).
//
// Design (deliberately simple; speed is measured,
// not promised):
//   - One thread per output element C[m][n];
//     block 16x16, grid covers (N, M). Each thread
//     loops k = 0..K-1 and unpacks BOTH nibbles
//     in-register per term: A's byte is re-read for
//     every n (redundant across the row) and B's
//     byte for every m -- no shared memory, no
//     tiling, no wave intrinsics, nothing to get
//     subtly wrong. v2 can tile/pack-load; v1's job
//     is to be CORRECT and to remove the host
//     unpack from the end-to-end path.
//   - INT32 accumulate: |term| <= 64 and K <= 4096
//     in the tested shapes bounds |sum| <= 262144,
//     far inside INT32; the launcher still rejects
//     any K whose worst-case sum could overflow
//     (64 * K must fit in INT32 with margin).
//   - C is INT32 out, row-major M x N, matching
//     item 4e's INT32-out GEMM contract.
#include <hip/hip_runtime.h>

#define I4_BLOCK_X 16
#define I4_BLOCK_Y 16

#ifdef _WIN32
#define I4_EXPORT __declspec(dllexport)
#else
#define I4_EXPORT
#endif

__device__ __forceinline__ int i4_unpack(
        unsigned char byte, int odd) {
    int nib = odd ? (int)(byte >> 4) : (int)(byte & 0x0F);
    return (nib >= 8) ? (nib - 16) : nib;
}

__global__ void gfx1010_int4_gemm_kernel(
        const unsigned char* __restrict__ A,
        const unsigned char* __restrict__ B,
        int* __restrict__ C,
        int M, int N, int K) {
    const int n = (int)(blockIdx.x * blockDim.x)
                  + (int)threadIdx.x;
    const int m = (int)(blockIdx.y * blockDim.y)
                  + (int)threadIdx.y;
    if (m >= M || n >= N) return;
    const int khalf = K >> 1;
    const int nhalf = N >> 1;
    const unsigned char* arow = A + (size_t)m
                                    * (size_t)khalf;
    const int bnib = n & 1;
    const int bcol = n >> 1;
    int acc = 0;
    for (int k = 0; k < K; k++) {
        const int av = i4_unpack(arow[k >> 1], k & 1);
        const int bv = i4_unpack(
            B[(size_t)k * (size_t)nhalf
              + (size_t)bcol], bnib);
        acc += av * bv;
    }
    C[(size_t)m * (size_t)N + (size_t)n] = acc;
}

extern "C" I4_EXPORT int gfx1010_int4_abi(void) {
    return 1;
}

extern "C" I4_EXPORT const char*
gfx1010_int4_error_string(int code) {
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
extern "C" I4_EXPORT int gfx1010_int4_launch(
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
    dim3 block(I4_BLOCK_X, I4_BLOCK_Y);
    dim3 grid((unsigned)((N + I4_BLOCK_X - 1)
                         / I4_BLOCK_X),
              (unsigned)((M + I4_BLOCK_Y - 1)
                         / I4_BLOCK_Y));
    hipStream_t st = (hipStream_t)stream;
    gfx1010_int4_gemm_kernel<<<grid, block, 0, st>>>(
        (const unsigned char*)a,
        (const unsigned char*)b, (int*)c, M, N, K);
    return (int)hipGetLastError();
}
