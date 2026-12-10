# gfx1010 library catalog — our own kernels/paths for the RX 5700 XT

Entries are recorded from completed, dual-reviewed queue jobs only.
Each entry: kernel/path, shapes, measured numbers, date, job id.

## Entry #1 — INT8 quantized linear (rocBLAS gemm_ex route)

- **Module:** `gfx1010_int8.py` — SHA-256 `2f9f579ccd2938e601006beffd8a97613c8a7c712b331509dc598818c5d06452`
- **Shipped to:** `D:\YourProject\gpu-driver-research\windows\gfx1010-test\venv-gfx1010\gfx1010_int8.py` (site-packages target per the job's in-venv resolution; copied + SHA-verified by job 20261209-111238, confirmed identical-in-place by job 20261209-112351)
- **Kernel/path:** rocBLAS `rocblas_gemm_ex` via ctypes: R_8I x R_8I -> R_32I, compute R_32I. Weights quantized per-channel INT8, activations per-token INT8, INT32 accumulate, dequantize to FP16 out. Device gate: HIP device named AMD Radeon RX 5700 XT + `gfx1010` confirmed in hipGetDeviceProperties bytes before any rocBLAS handle use. Does NOT use torch._int_mm or hipBLASLt (both broken on this stack — missing TensileLibrary_lazy_gfx1010.dat).
- **Device:** AMD Radeon RX 5700 XT, arch gfx1010
- **Correctness:**
  - Raw INT8 GEMM vs int64 reference: exact, max_abs_diff 0 at (256,256,256) and (320,4096,4096)
  - Quantized linear vs CPU FP32 reference (M=64, K=1024, N=512): rel RMS err 0.01117 (stated tolerance 0.05), max abs err 0.0479, cosine 0.99994
  - GGUF shape replay (Qwen3.5-4B, synthetic weights, shapes only): 6 linear shapes, rel RMS 0.0118–0.0129
- **Speed (N=K=4096, gemm-only):** INT8 5.18 / 5.20 / 5.27 / 5.31 TOPS at M=320 / 576 / 1024 / 2048 (rerun range 5.18–5.30 TOPS) vs FP16 3.99 / 4.01 / 4.07 / 4.10 TF — INT8 wins at every LLM shape
- **End-to-end module forward** (host quantization + gemm + dequantize, single calls): 8.50 ms at M=320, 85.2 ms at M=2048 — host-side quantization is the bottleneck, recorded honestly
- **Date:** Dec 9, 2026
- **Jobs:** 20261209-111238-int8-weight-path (built + shipped; formal status failed on a post-success verdict-format crash) and 20261209-112351-int8-weight-path (clean rerun, exit 0, PASS verdict + this catalog entry emitted by the job itself)

## Entry #2 — BF16 shim (torch-level, BF16 via FP16/FP32)

- **Module:** `gfx1010_bf16.py` — SHA-256 `acd35443cb4e028db273e74a3f721a5e715a5c79bf18949eb97f78390f801dd7`
- **Shipped to:** `D:\YourProject\gpu-driver-research\windows\gfx1010-test\venv-gfx1010\gfx1010_bf16.py` (copied + SHA-verified by job 20261209-121730)
- **Kernel/path:** torch-level shim: `enable()`/`bf16_shim` patches `torch.matmul` and `F.linear` for BF16-on-gfx1010 calls only (device re-verified at enable; refcounted). In-range tensors upconvert BF16 -> FP16 (lossless), FP16 GEMM, result cast to BF16; ANY out-of-FP16-range element routes the whole call to FP32 compute — never clipped. Not intercepted (documented): `@`/`Tensor.matmul`, mm/bmm/addmm/einsum/SDPA, batched, backward.
- **Device:** AMD Radeon RX 5700 XT, arch gfx1010
- **Correctness (tolerance stated up front: rel RMS <= 0.01, cosine >= 0.999, vs FP64 reference from the exact BF16 inputs):**
  - Shimmed matmul+linear at (320/576/1024, 4096, 4096) + odd shapes (33,257,129), (16,128,64): all pass, worst matmul rel RMS 0.00170; every correctness shape's route ASSERTED FP16 (ops delta 2 FP16 / 0 FP32 per shape — the route-coverage fix)
  - Range test (1e5 / -1e5 / subnormal spikes): FP32 route taken with exactly the expected 512 elements, rel RMS 0.00226, in tolerance
  - No-regression: FP16/FP32 matmul + FP16 linear bitwise identical shim-on vs shim-off
  - Baseline honesty: unshimmed BF16 matmul+linear SUCCEEDED on this stack in this job (rel RMS 0.00167) — recorded as succeeded-unshimmed; the Dec 8 rocblas status 2 was a direct rocBLAS BF16 gemm_ex probe, and torch's own BF16 path evidently routes differently. The shim's value is a guaranteed, range-safe route — not a rescue from a hard failure on the torch path.
- **Speed (torch F.linear, N=K=4096, route asserted FP16):** shimmed BF16 1.29 / 1.61 / 1.94 TF at M=320 / 576 / 1024 vs FP16 2.23 / 2.44 / 2.51 TF — overhead ratio 1.72x / 1.51x / 1.29x (host conversion cost, shrinking with M). Note: these are torch-level numbers, not comparable to the raw rocBLAS gemm_ex FP16 figures (4.16-4.32 TF, test 20).
- **Date:** Dec 9, 2026
- **Job:** 20261209-121730-bf16-shim (exit 0, PASS, catalog entry emitted by the job itself)

## Entry #3 — Fused attention kernel (hand-written HIP, gfx1010)

- **Module:** `gfx1010_attention.py` — SHA-256 `ae9388993d5e1b87390dae98700b437a990cbfb1b60fc29592b1fe2d0d66ada2`; DLL `gfx1010_attn.dll` — SHA-256 `2f2d90e1402687a7872329dfdbfce38493eee5908892e1a843c745da2f101394`
- **Shipped to:** `D:\YourProject\gpu-driver-research\windows\gfx1010-test\venv-gfx1010\gfx1010_attention.py` + `gfx1010_attn.dll` (copied + SHA-verified by job 20261209-123435)
- **Kernel/path:** hand-written HIP kernel compiled by hipcc `--offload-arch=gfx1010`, loaded via ctypes extern "C" launcher: one block per (row, query position), online softmax with FP32 running max/sum/accumulators, FP16 in/out (FP32-out variant), exact causal masking via qpos_offset. No shared memory, no wave intrinsics — v1 is correctness-first by design.
- **Device:** AMD Radeon RX 5700 XT, arch gfx1010 (hipcc 7.16.26332 from the gfx1010 venv's own ROCm tree)
- **Correctness (bars stated up front: cosine >= 0.999 AND rel RMS <= 0.01 vs an FP64 reference, EVERY shape):** 9 FP16 shapes + 1 FP32-out re-run (batch 1-2, heads 4-8, sq/skv up to 512, head_dim 64/128, causal + non-causal, qpos_offset 255 decode case) — worst cosine 0.99999888, worst rel RMS 0.000213. PASS with ~47x margin on the RMS bar.
- **Speed (decode, sq=1, rows=8, median of 15):** fused 2.28 / 11.00 / 21.75 ms at skv 512 / 2048 / 4096 (d=64) and 4.42 / 21.61 / 43.21 ms (d=128) vs unfused torch 0.14-0.84 ms and SDPA 0.19-0.96 ms — the v1 kernel is 16-50x SLOWER than the unfused path (ratios 0.02-0.06). Recorded honestly: v1's per-thread redundant score recomputation is the cost; the parity claim earned is FUNCTIONAL (a working hand-written fused attention on RDNA1), not speed. Optimization is future kernel work.
- **Date:** Dec 9, 2026
- **Job:** 20261209-123435-fused-attention (exit 0, PASS, catalog entry emitted by the job itself; attempt 1, job 20261209-122745, died at the device gate on the arch-string bug — see Test Record test 26)

## Entry #4 — Fused INT4 GEMM kernel (hand-written HIP, in-kernel unpack)

- **Module:** `gfx1010_int4.py` — SHA-256 `68daece238f52f57605412e45789a1c0ff8253a71cac70fbe804208a7d79e457`; DLL `gfx1010_int4.dll` — SHA-256 `7628b1cc2d880d02c4894e43abebe127e2248622a812686b64462f21fdc55b5f`
- **Shipped to:** `D:\YourProject\gpu-driver-research\windows\gfx1010-test\venv-gfx1010\gfx1010_int4.py` + `gfx1010_int4.dll` (copied + SHA-verified by job 20261209-124442)
- **Kernel/path:** hand-written HIP kernel (hipcc `--offload-arch=gfx1010`, ctypes extern "C" launcher): INT4-packed operands stay packed in device memory (item 4e convention: values [-8,7], A packed along K, B packed along N, low nibble = even index, two's-complement nibbles), nibbles unpacked in-register during the GEMM, INT32 accumulate. V1: one thread per output element, no shared memory / tiling / wave intrinsics. Timed path uses `gemm_into` (caller-supplied pre-allocated output).
- **Device:** AMD Radeon RX 5700 XT, arch gfx1010 (hipcc 7.16.26332 from the gfx1010 venv's own ROCm tree)
- **Correctness:** EXACT — max_abs_diff 0 vs the int64 reference over the INT4 values at 256x256x256 and 320x4096x4096; pack roundtrip exact.
- **Speed (honest negative):** fused kernel 0.103 / 0.105 / 0.105 / 0.105 TOPS at M=320 / 576 / 1024 / 2048 (N=K=4096) — the simple v1 kernel's own cost exceeds the 48-80 ms host unpack it removes, so end-to-end vs item 4e's emulated route it is SLOWER at every shape (speedups 0.48x / 0.31x / 0.22x / 0.14x). No speed claim is made; the parity earned is FUNCTIONAL (a working fused INT4 GEMM with in-kernel unpack on RDNA1), and the emulated rocBLAS route (catalog #1's family) remains the fast INT4 path. Optimization (tiling/shared memory) is future kernel work.
- **Date:** Dec 9, 2026
- **Job:** 20261209-124442-int4-fused-gemm (exit 0, PASS, catalog entry emitted by the job itself)

## Entry #5 — Fused attention kernel v2 (hand-written HIP, shared-memory / flash-style)

- **Module:** `gfx1010_attention_v2.py` — SHA-256 `9fd789700c526c6e0052f978b09b221b1caf02770c6609e9f39b4655b7f21074`; DLL `gfx1010_attn2.dll` — SHA-256 `1886879dd76ebf72b056c0bab654b28d9f6f958c71075fbb483e8bad45e97f92`
- **Shipped to:** `D:\YourProject\gpu-driver-research\windows\gfx1010-test\venv-gfx1010\gfx1010_attention_v2.py` + `gfx1010_attn2.dll` (copied + SHA-verified by job 20261209-150634; distinct names so entry #3's v1 pair is never overwritten — v1 remains the route for head_dim > 256)
- **Kernel/path:** hand-written HIP kernel v2 (hipcc `--offload-arch=gfx1010`, ctypes extern "C" launcher): one 256-thread workgroup per (row, query position), thread-per-dim output, Q row + K/V tiles of 16 keys cooperatively loaded into shared memory (each global element read once per block), scores computed cooperatively by a shared-memory tree reduction, flash-style online softmax with FP32 running max/sum and per-tile rescaling, FP16 in/out (FP32-out variant), head_dim 1..256, exact causal via qpos_offset. Timed path uses `attention_into` (caller-supplied pre-allocated output; non-contiguous tensors rejected fail-closed).
- **Device:** AMD Radeon RX 5700 XT, arch gfx1010 (hipcc 7.16.26332 from the gfx1010 venv's own ROCm tree)
- **Correctness (bars stated up front: cosine >= 0.999 AND rel RMS <= 0.01 vs an FP64 reference, EVERY shape):** 10/10 shapes PASS (9 FP16 + FP32-out re-run) — worst cosine 0.99999893, worst rel RMS 0.000213.
- **Speed (decode, sq=1, rows=8, median of 15; fused region = kernel launch only, unfused/SDPA = full calls):** v2 0.82 / 2.89 / 4.77 ms at skv 512 / 2048 / 4096 (d=64) and 0.86 / 2.51 / 4.97 ms (d=128) — **2.77x–8.70x faster than v1** at every config, but still ~5–7x slower than unfused torch (0.14–0.85 ms) and SDPA (0.19–0.97 ms). Recorded honestly: the redesign closed most of v1's gap; the remaining cost is the per-key LDS tree reduction (16 keys x 8 sync steps per tile). No speed claim over the unfused path is made.
- **Date:** Dec 9, 2026
- **Job:** 20261209-150634-fused-attention-v2 (exit 0, PASS, catalog entry emitted by the job itself)

## Entry #6 — Fused INT4 GEMM kernel v2 (hand-written HIP, tiled, in-kernel unpack)

- **Module:** `gfx1010_int4_v2.py` — SHA-256 `aa261f7b3da557969c4c22b179be64215f745c0c805024ebb9d2b03c4e6ff343`; DLL `gfx1010_int42.dll` — SHA-256 `3475325ae5b9c9dbc9467722774384c54c114dbc2f0edb1cbea05c0cd37a501b`
- **Shipped to:** `D:\YourProject\gpu-driver-research\windows\gfx1010-test\venv-gfx1010\gfx1010_int4_v2.py` + `gfx1010_int42.dll` (copied + SHA-verified by job 20261209-152516; distinct v2 names — entry #4's v1 pair untouched)
- **Kernel/path:** hand-written HIP kernel v2 (hipcc `--offload-arch=gfx1010`): 64x64 workgroup tile, K-step 32, 256 threads, 4x4 register micro-tile, LDS staging with in-kernel nibble unpack during the staging load (packed bytes stay packed in global memory), vectorized uint32 packed loads with guarded scalar fallback. Timed path uses `gemm_into` (caller-supplied pre-allocated output).
- **Device:** AMD Radeon RX 5700 XT, arch gfx1010:xnack- confirmed (hipcc 7.16.26332 from the gfx1010 venv's own ROCm tree)
- **Correctness:** EXACT — max_abs_diff 0 vs the int64 reference over the INT4 values at 256x256x256 and 320x4096x4096; pack roundtrip exact.
- **Speed (SPEED SET S2 — the v1 problem fixed):** fused v2 kernel 2.10 / 2.10 / 2.10 / 2.12 TOPS at M=320 / 576 / 1024 / 2048 (N=K=4096) — ~20x v1's 0.103-0.105 TOPS. Against the SAME-JOB re-measured emulated route (rocBLAS INT8 GEMM 5.17 TOPS + host unpack 40.5 ms at M=320, end-to-end 0.25 / 0.41 / 0.64 / 0.99 TOPS), v2 WINS END-TO-END at every shape (speedups 8.32x / 5.08x / 3.27x / 2.15x). Honest framing: the rocBLAS GEMM alone (5.17 TOPS) is still faster than the v2 kernel alone — v2's win is removing the host unpack from the end-to-end path, which is exactly what S2 targeted.
- **Date:** Dec 9, 2026
- **Job:** 20261209-152516-int4-fused-gemm-v2 (exit 0, PASS, catalog entry emitted by the job itself)

## Entry #1-extended — INT8 shape coverage widened (SPEED SET S3)

- **Extends:** Entry #1 (`gfx1010_int8.py`, unchanged — no v2 module shipped; the job's ship rule required a lever win and none occurred)
- **Kernel/path:** rocBLAS `rocblas_gemm_ex` via ctypes, R_8I x R_8I -> R_32I (baseline route, algo/flags/solution_index defaults) — the same proven route as entry #1
- **Device:** AMD Radeon RX 5700 XT, arch gfx1010:xnack-
- **Lever screen (all header/DLL-verified, none guessed):** no rocBLAS headers under the venv -> algo / flags / solution_index / workspace levers recorded not-exposed; batched + strided-batched symbols present in rocblas.dll but absent from headers -> not-exposed under the both-required rule. No lever beat the default (win bar: >=3% at >=2 of 3 probe shapes).
- **Speed (exact-int64 gated before timing, N=K=4096 family):** M=128 1.04, M=256 5.00, M=320 5.16, M=448 5.16, M=576 5.20, M=768 5.24, M=1024 5.27, M=1536 5.28, M=2048 5.31, M=3072 5.32, M=4096 5.33 TOPS. Extra LLM shapes: N=2048/K=4096: 5.02 / 5.20 / 5.30 (M=320/1024/2048); N=4096/K=2048: 5.17 / 5.29 (M=320/1024); FFN N=11008/K=4096: 1.52 / 5.27 / 5.32 (M=128/320/1024); N=5504/K=4096: 5.16 / 5.28 (M=320/1024) TOPS.
- **Date:** Dec 9, 2026
- **Job:** 20261209-154252-int8-speed-pass (exit 0, PASS verdict, catalog entry emitted by the job itself)

## Entry — E10 Leg A slow-tier weighted particles (catalog candidate; nothing shipped)

- **Kind:** slow-tier seat candidate (E9-style flag switch, proven both directions; off state = CPU)
- **Device:** AMD Radeon RX 5700 XT, arch gfx1010:xnack-
- **Envelope (5 Hz slow step, DT 0.2 s, vs full-rate 60 Hz reference, T_SIM 2.4 s):** drift boundary RMS 0.21 / 0.39 / 0.33 / 0.51 and midpoint (interpolation) RMS 0.20 / 0.36 / 0.30 / 0.48 at 4,096 / 65,536 / 262,144 / 1,048,576 particles vs the 0.75 gate; sorting (heavy below light) passes at every scene where floor occupancy exceeds CELL_CAP (65,536+); 4,096 is a floor monolayer — gate not applicable, raw numbers recorded.
- **Step rates (GPU direction):** 522 / 369 / 135 steps/s at 65,536 / 262,144 / 1,048,576 particles — far above the 5 Hz design rate.
- **Date:** Dec 9, 2026
- **Job:** 20261209-195509-slow-tier-particles (exit 0, PROVEN, catalog entry emitted by the job itself)

## Entry — E10 Leg B slow-tier volumetric dust (catalog candidate; nothing shipped)

- **Kind:** slow-tier seat candidate (same slow-tier flag switch as Leg A, proven both directions; off state = CPU)
- **Device:** AMD Radeon RX 5700 XT, arch gfx1010:xnack-
- **Envelope (5 Hz slow step, DT 0.2 s, vs 60 Hz reference, T_SIM 5.0 s, dust in a light shaft, person sphere R=1.0 crossing at 4.0 units/s):** drift boundary/midpoint RMS ~0.049-0.050 at 4,096 / 65,536 / 262,144 / 1,048,576 particles vs the 0.75 gate; reaction (ever-displaced, slow vs ref): 1,054/1,173, 16,815/18,582, 67,297/74,211, 267,724/295,367 (~9-10% under reference, inside the 30% gate); settling recovery slow 0.656-0.665 vs ref 0.749-0.755 (gate 0.35). All sanity/drift/reaction/settling gates pass at every repeat, both directions; problems [].
- **Step rates:** live OFF (CPU) 8,026 / 2,185 / 837 / 191 steps/s; simulated ON (GPU at 65,536+) 1,112 / 813 / 435 steps/s at 65,536 / 262,144 / 1,048,576 (4,096 control stays CPU both directions) — far above the 5 Hz design rate.
- **Date:** Dec 9, 2026
- **Job:** 20261209-200322-slow-tier-dust (exit 0, status done, catalog entry emitted by the job itself)

## Entry — E10 Leg C slow-tier audio propagation seat (catalog candidate; nothing shipped)

- **Kind:** slow-tier seat candidate (same slow-tier flag switch as Legs A/B, proven both directions; off state = CPU; near sources + the mix stay on the CPU hot tier, out of the claim)
- **Device:** AMD Radeon RX 5700 XT, arch gfx1010:xnack-
- **Envelope (5 Hz slow refresh, dt_slow 0.2 s, vs 60 Hz reference, T_SIM 2.0 s, 16 kHz, IR_LEN 1024, near split 10.0 m):** delay error 0 samples and gain error 0.0 dB at every far scene; err_boundary rel RMS ~1.7e-7 (GPU direction); err_hold rel RMS 0.079 / 0.151 / 0.087 at far16 / far64 / far256 vs gates 0.30 / 0.35; corrected per-source correlation 1.0 at every far scene (bar 0.90; legacy metric 0.375 / 0.265625 / 0.234375 retained alongside — it scored both-silent source pairs as 0.0, which was attempt 1's whole failure); corr_ref_self_final 1.0. Disclosed limit: sources beyond ~21.9 m are silent on both trajectories under the stated model.
- **Refresh rates (GPU direction):** 386.8 / 128.5 / 32.1 per s at far16 / far64 / far256 — far above the 5 Hz design rate.
- **Date:** Dec 9, 2026
- **Job:** 20261209-202908-slow-tier-audio (exit 0, PROVEN, catalog entry emitted by the job itself)

## Entry — E10 Leg E slow-tier shadow work seat (catalog candidate; nothing shipped)

- **Kind:** slow-tier seat candidate (same slow-tier flag switch as Legs A/B/C, proven both directions; off state = CPU; near cascade + dynamic casters stay on the hot tier and are NOT covered by this entry)
- **Device:** AMD Radeon RX 5700 XT, arch gfx1010:xnack-
- **Proven envelope (bounded, stated before the run):** far-cascade + static-geometry shadow maps refreshed at 2 Hz (DT_SLOW 0.5 s, zero-order hold) vs a full-rate reference of the same analytic math — hold rel RMS map 0.018 / 0.032 / 0.045 and image 0.019 / 0.038 / 0.056 at 32 / 128 / 512 casters vs the 0.10 bar; boundary rel RMS 0.0; texel agreement >= 0.95 at midpoints. Casters at or below ~1.45 texels/s at 1024² (per-component <= 0.001 uv/s), counts <= 512, resolutions <= 1024².
- **Transfer accounting:** one map crossing per refresh, 30 frames reused per crossing, 120 refreshes/sim-minute — 30x amortization vs per-frame transfer (attempt 1's 1 Hz design was 60x; the cadence cost is stated, not hidden).
- **Boundary (measured, NOT proven):** the attempt-1 fast tier (~5.5 texels/s at 1024²) at 2 Hz — far128 hold passes (map 0.065), far512 hold gate still fails; at 1 Hz both failed (test 81). The envelope edge is in the record.
- **Date:** Dec 9, 2026
- **Job:** 20261209-205245-slow-tier-shadows (exit 0, PROVEN bounded envelope, catalog entry emitted by the job itself)

## Entry — E10 Leg D emulated ray tracing parity exhibit (catalog candidate; nothing shipped)

- **Kind:** parity exhibit (catalog candidate; nothing shipped; NO speed claim — RDNA1 has no RT hardware, this is emulated ray tracing in pure compute)
- **Device:** AMD Radeon RX 5700 XT, arch gfx1010:xnack-
- **Scene:** 3 spheres + checkerboard plane + 1 point light, Lambert + ambient + specular, hard shadows, exactly one reflection bounce, FP32, deterministic rays.
- **Correctness (recalibrated ruler; geometry bars unchanged from attempt 1):** silhouette 1.0 and depth rel ~2-3e-07 at 64x48 / 128x96 / 192x144; rel RMS 4.7e-05 / 6.6e-04 / 1.6e-04 (bar 1e-3); >=99.9% of pixels within 0.01 at every resolution; worst-256 diagnosis coverage 1.0, unexplained 0.
- **Speed (honest negative, no claim):** GPU 0.0143 / 0.0153 / 0.0160 s/frame vs CPU 0.0048 / 0.0056 / 0.0099 s/frame — launch-bound and slower at these sizes.
- **Date:** Dec 9, 2026
- **Job:** 20261209-210149-slow-tier-raytrace (exit 0, CORRECT, catalog entry emitted by the job itself)

## Entry — E12 measured cache map, 5700 XT (cache-cliff copy sweep; nothing shipped)

- **Kind:** measured cache map (copy-bandwidth sweep, 2N convention; per-size exact full-buffer correctness gate before timing credit)
- **Device:** AMD Radeon RX 5700 XT, arch gfx1010:xnack-, 8,573,157,376 bytes VRAM
- **Map (median GB/s by buffer size):** 1 MiB 790.70; 2 MiB 447.52; 3 MiB 380.53; 4 MiB 379.54; 6 MiB 388.09; 8 MiB 390.09; 12 MiB 396.74; 16 MiB 399.04; 24 MiB 400.01; 32 MiB 401.40; 48 MiB 402.00; 64 MiB 402.07; 96 MiB 401.37; 128 MiB 400.64; 192 MiB 400.18; 256 MiB 399.40; 384 MiB 399.32; 512 MiB 400.22; 768 MiB 399.81; 1024 MiB 399.98. All 20 sizes credited, zero failures.
- **Ledge (pre-stated rule):** one ledge at buffer 2 MiB / combined 4 MiB — plateau 790.70 GB/s (at 1 MiB) to post-ledge max 447.52 GB/s, drop 1.77x, at the ~4 MiB L2 scale. No second ledge to 1 GiB.
- **Reference (9070 XT, same method, Nov 26, 2026):** ~1,250–1,314 GB/s inside a 64 MB combined working set (64 MB Infinity Cache), ~556–585 GB/s past it (~2.3x). The 5700 XT has no Infinity Cache tier; its only signature is the L2 ledge.
- **Date:** Dec 9, 2026
- **Job:** 20261209-213026-cache-cliff-5700xt (exit 0, CACHE MAP MEASURED, catalog entry emitted by the job itself)

## Entry #7 — Linux custom FP32 GEMM (hand-written HIP, tiled, gfx1010) — L4

- **Kind:** our own FP32 SGEMM library for Linux — the charter path after rocBLAS proved walled on gfx1010 (no gfx1010 Tensile files ship in ROCm 7.2.4, and rocBLAS's own launch path segfaults on a missing gfx1010 fatbin code object; Test Record tests 98, 109–112). Nothing here uses rocBLAS for the 5700 XT side.
- **Kernel/path:** hand-written HIP SGEMM, winning variant `w128k24padA` (128-wide tile, K-step 24, padded A staging), compiled for gfx1010 and run under the isolation workaround `HIP_VISIBLE_DEVICES=1` (the HIP launch segfault fires only when the gfx1201 9070 XT is co-visible with gfx1010; tests 96–97). Full per-shape tuning catalog built on the box during L4: 244 entries at capstone time, 245 after F1.
- **Device:** AMD Radeon RX 5700 XT, arch gfx1010:xnack-, Linux (Ubuntu 24.04.5, ROCm 7.2.4, kernel 7.0.0-44-generic)
- **Correctness — capstone (test 177):** 6144x6144x6144, FULL 37,748,736-element compare against a rocBLAS reference computed on the RX 9070 XT (cross-card rule: the card under test never grades its own homework) — maxerr 0.000019, bad=0, FULL-VERIFIED. Float64 CPU anchor (512 elements): ours 0.000120 vs reference 0.000123.
- **Correctness — F1 (test 222):** 9216x9216x9216, FULL 84,934,656-element compare vs the same 9070 XT reference — maxerr 0.000011, bad=0, FULL-VERIFIED. Float64 anchor: ours 0.000248 vs reference 0.000254. The 9216 headline no longer carries a sampled-verify asterisk.
- **Speed:** capstone 6144^3 median **5,963.0 GFLOPS** (rounds 5965.3 / 5963.0 / 5960.8); F1 9216^3 median **5,981.2 GFLOPS** (rounds 5983.3 / 5981.2 / 5978.2), within ~0.4% of the earlier sampled-verify standing peak 6,007.0 GFLOPS (tests 147/153). Earlier naive hand kernel (test 99) was 510.8 GFLOPS — the tuned tiled kernel is ~11.7x that.
- **Related Linux re-verifications (L3, tests 219–221):** catalog #1 INT8, #4/#6 INT4, and #3/#5 fused attention all re-verified exact via hand-HIP kernels on Linux under HVD=1 (INT8/INT4 bad=0 maxdiff=0 at 256^3; attention bad=0 maxdiff=0.000000 vs float64 at N=64 D=32). Catalog #2 BF16 shim stays blocked-with-reason on Linux via the torch-matmul / rocBLAS launch wall (test 217).
- **Date:** Dec 10, 2026
- **Jobs:** L4 series (tests 99–177, capstone job 20261210-063820-l4-step78-capstone-fullverify) and F1 job 20261210-095000-f1-fullverify9216

## Entry #8 — rocBLAS built from source for gfx1010 (R1)

- **Kind:** the stock library, fixed: rocBLAS compiled from the rocm-libraries source with gfx1010 as an explicit target and installed to a side prefix (`~/rocblas-gfx1010-install`) — nothing installed into /opt/rocm. This is the fix for the wall behind tests 98/107/112 (ROCm 7.2.4 ships no gfx1010 TensileLibrary.dat, so stock rocBLAS cannot run a GEMM on the 5700 XT) and for L1's blocked torch matmul (tests 214-217).
- **Kernel/path:** configure with amdclang/amdclang++ — a configure with plain /usr/bin/c++ fails the COMPILER_HAS_TARGET_ID_gfx1010 test spuriously (tests 269-271) — GPU_TARGETS=gfx1010, libmsgpack-cxx-dev installed (test 272); `make -j8` BUILD_RC=0 in 204 s, 538 objects (test 273); `make install` generates a real gfx1010 Tensile library in the side prefix: 112 files (fallback TensileLibrary .dat + .hsaco per contraction type, test 274). Consumers opt in via LD_LIBRARY_PATH=<side prefix>/lib.
- **Device:** AMD Radeon RX 5700 XT, arch gfx1010, Linux (Ubuntu 24.04.5, ROCm 7.2.4, kernel 7.0.0-44-generic)
- **Correctness:** SGEMM 512^3 vs the CPU double reference: maxerr 0.000000, bad=0 (test 281); identity/ones and dense general-pattern diagnostics exact at 4/64/512 (tests 276-277). The all-wrong SGEMM results in tests 275-279 were a defect in the feeder's smoke harness (unsigned size_t fill underflow, named in test 280), never the library. Stock torch matmul (PyTorch 2.9.1, no custom op): 64^3 maxerr 7.088e-06 bad=0, 512^3 maxerr 9.801e-05 bad=0 (test 282) — R1's named final test.
- **Speed:** SGEMM 4,589.4 GFLOPS @1024^3 (test 281); stock torch matmul 4,386.2 GFLOPS @1024^3 (test 282). Below Entry #7's hand-tuned 5,963.0 GFLOPS capstone — the win is that the standard path works at all.
- **Downstream proof (Q-series re-runs on the fixed library):** Q1 HIP arm — the 35B Qwen4 generates over HIP at -ngl 8, Prompt 27.3 / Gen 16.8 t/s (test 283; the same arm aborted on the stock wall in tests 238/250). Q3 RPC-over-HIP at 35B works, Prompt 13.3 / Gen 19.2 t/s (test 284; killed by the wall in tests 263-264).
- **Date:** Dec 10, 2026
- **Jobs:** R1 series, tests 268-282 (jobs 20261210-152611-r1-step1-rocblas-inventory through 20261210-161052-r1-step15-torchmatmul); re-run proofs 20261210-161437-q1hip-retry-step1 (test 283) and 20261210-161704-q3rpchip-retry-step1 (test 284).
