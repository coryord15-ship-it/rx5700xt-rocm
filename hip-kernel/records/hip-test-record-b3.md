# HIP kernel — Phase B3 test record

Stands alone. Goal: goal_aea15604535e. Date: Sun Dec 13, 2026, 10:17–10:27 PM EST.
Target device: AMD Radeon RX 5700 XT (gfx1010) — native HIP enumeration 0=RX 9070 XT (PCI 0000:03:00.0), 1=RX 5700 XT (0000:07:00.0), 2=iGPU (audit-verified Dec 13, 10:10 PM; see the correction entry in hip-build-state.md). Every harness name-asserts "5700" before measuring. Jobs that run under `HIP_VISIBLE_DEVICES=1` see the 5700 as their only (masked, process-local) device — that masked view is never reported as box enumeration. The 9070 XT was never loaded or measured in this phase. Q-tip stayed down; no model server was loaded; no model inference ran (weights were read from files and encoded — nothing network-facing ran, so the model network watch had nothing to watch).

## Environment
- Ubuntu 24.04.5 LTS, kernel 7.0.0-44-generic, ROCm 7.2.4 (rocm-core 7.2.4.70204-93), hipcc/clang 22.0.0git (roc-7.2.4).
- 5700 power/control=on verified on both PCI functions (0000:07:00.0 dev 0x731f, 0000:07:00.1 dev 0xab38) in every job preamble. VRAM baseline GPU[1] 11,681,792 B exact (recon job).
- Torch: 2.9.1a0+gitd38164a (source build, ~/src/pytorch) via ~/venv-torch-build, the Dec 10 T1 route. Grading numpy: system python3 numpy 1.26.4. (The Joe Link agent's own job interpreter has no numpy — extraction/grading sub-steps ran under /usr/bin/python3.)
- Jobs (Linux agent http://<box-ip>:8799, Python scripts, one at a time, host threads ≤8, nice +10): 20261213-221710-hip-b3-recon, 20261213-221934-hip-b3-extract, 20261213-222251-hip-b3-build, 20261213-222418-hip-b3-torch (carrier abort, below), 20261213-222506-hip-b3-torch2 (DEEPBIND retry, same abort), 20261213-222633-hip-b3-bench. Scripts: hidden_files/job-b3-{recon,extract,build,torch,bench}.py. Box work dir: ~/hip-kernel/b3/ (library source b8x2_lib.cpp 18,771 B; libb8x2.so 143,952 B; harness, bench, extracted tensors).

## Inputs — real campaign weights
Pristine small bed: Qwen2.5-3B-Instruct fp16 (kept at /mnt/nvme-stage/auth-models/Qwen2.5-3B-Instruct/, two safetensors shards 3,968,658,944 B + 2,203,268,048 B). Hidden size 2048, 36 layers, intermediate 11008 — layer 17 (the middle layer) projection tensors, saved as .f32.npy + authkit-encoded .b8x2.bin + dequantized .deq.f32.npy in ~/hip-kernel/b3/:

| tag | tensor | shape [M,K] | source sha256 (fp16 bytes, first 16) | packed bytes | encode rel-RMS vs orig |
|---|---|---|---|---|---|
| q17 | model.layers.17.self_attn.q_proj.weight | 2048×2048 | bc71cc6675a52d76 | 4,456,448 | 5.68e-03 |
| k17 | model.layers.17.self_attn.k_proj.weight | 256×2048 | ca54b4d898048e3e | 557,056 | 6.05e-03 |
| gate17 | model.layers.17.mlp.gate_proj.weight | 11008×2048 | 61a509e638560562 | 23,953,408 | 5.51e-03 |
| down17 | model.layers.17.mlp.down_proj.weight | 2048×11008 | 9365049d236859aa | 23,953,408 | 5.62e-03 |

Encoding: authkit's exact B8-X2 math (amd-tools/authkit.py `quantize_values`, spec "B8-X2" = blk_int8el_b32_fp16): blocks of 32 along the row-major flattening, scale = fp16_up(amax/127), codes = rint(w/scale) clipped to ±127, packed 34-byte blocks scale-first {half d; int8 qs[32]} — the frozen ggml-identical layout. (Note: B1's host encoder used a plain fp16 cast for the scale instead of fp16_up, a ≤1-ulp scale difference on some blocks; every B3 anchor below is computed from the packed bytes themselves, so no grade depends on the encoder variant.) Encode rel-RMS 5.5–6.0e-03 matches authkit's published B8-X2 GEMM-error scale (7.46e-03, different operands).
Activations: seeded synthetic, N(0,1) — per-token RMS ≈ 1, the scale of post-RMSNorm projection inputs in this model class (numpy default_rng seed 777 in the harness grading; torch Generator seed 777 in the torch probe). Weights are real; activations are synthetic and are stated as such wherever the numbers are used.

## What was built
One source (~/hip-kernel/b3/b8x2_lib.cpp): B1 base kernels (cut at main) + B2's LDS-tiled GEMM (byte-MAC inner loop; HAVE_SDWA=0 — the SDWA/dot4 roads are closed per B2) + B2's v4_ldg GEMV + a B3 device activation quantizer that mirrors host quantize_q81 exactly (d = f2h(amax/127), codes against h2f(d), s = f2h(sum of original values), BlockA 36 B) + output transpose + an FP16-carrier entry point (hipblasGemmEx on the from-source rocBLAS, the B1/B2 carrier). Built multi-arch (--offload-arch=gfx1010 --offload-arch=gfx1201) per the B2 measured workaround for the single-arch launch segfault; the gfx1201 image is never launched or measured. C API behind ctypes (the T1 pattern): `b8x2_linear` (path select: N=1 → v4_ldg GEMV; N%128=0, M%128=0, even block count → tiled GEMM; else B1 GEMM), `b8x2_dequantize`, `carrier_linear`, `b8x2_device_name` (name-assert helper).

## Correctness — ALL PASS (job hip-b3-build; FP64 anchors in numpy float64)
Anchors: kernel anchor = dequantized-B8-X2 weights × q8_1-dequantized activations (what the kernel is specified to compute); true anchor = original fp32 weights × fp32 activations. Bars pre-set: ours vs kernel anchor rel (max-abs / max|anchor|) < 1e-3; carrier vs its anchors < 2e-3 (fp16 rounding scale). 49 GRADE lines, zero FAIL, zero NOT_RUN — full output re-fetched and checked, not just the tail.

| check | result across 4 tensors × N ∈ {1, 64, 256} | verdict |
|---|---|---|
| ours vs kernel anchor | rel 7.5e-08 … 4.3e-07 | PASS (all 12) |
| carrier (dequantized weights) vs its anchor | rel 1.5e-04 … 4.6e-04 | PASS (all 12) |
| carrier (original fp16 weights) vs true anchor | rel 1.6e-04 … 3.7e-04 | PASS (all 12) |
| ours vs true anchor (total B8-X2 + q8_1 damage, informational) | rel-RMS 7.65e-03 … 9.17e-03 | as expected — the format's authenticated damage scale, not a kernel error |

Through the torch path (job hip-b3-torch): device asserted in both torch and the library ("AMD Radeon RX 5700 XT", rc 0). Re-grade at N=64 for all four tensors: rel vs kernel anchor 1.9e-07 … 3.8e-07 — PASS. **nn.Linear-equivalent proof (T1 step-4 pattern, real weight):** nn.Linear(2048→11008, bias=False — Qwen2.5 mlp projections are bias-free; the attn bias tensors were not extracted) loaded with the real gate17 weight; forward computed by b8x2_linear vs CPU float64 nn.Linear: rel vs kernel anchor 2.056e-07 (PASS), rel-RMS vs the true fp64 Linear output 7.660e-03 (the format damage, same scale as above).

## The carrier-in-torch wall (measured, verbatim)
The FP16 carrier cannot run inside the torch process. Diagnosis job (hip-b3-bench part A): after torch initializes, /proc/self/maps shows the loaded rocBLAS is the stock `/opt/rocm-7.2.4/lib/librocblas.so.5.2.70204`; an isolated tiny carrier call (4×64×64) then aborts the process (rc=134, core dumped) with, verbatim: `rocBLAS error: Cannot read /opt/rocm-7.2.4/lib/rocblas/library/TensileLibrary.dat: No such file or directory for GPU arch : gfx1010`. This is the campaign's original stock-baseline-zero fact — stock ROCm ships no gfx1010 rocBLAS library — and the already-loaded stock library cannot be displaced in-process by our from-source build (same SONAME; an RTLD_DEEPBIND load attempt in job hip-b3-torch2 aborted identically). Our own kernels are unaffected (they link no BLAS). Consequence: the interleaved speed comparison runs in the standalone harness (the B1/B2 pattern), not inside torch. The torch-side deliverables (op callable from torch, Linear proof, re-grade) are complete and PASS above.

## Speed — same session, interleaved (job hip-b3-bench, standalone harness)
Method: hipEvent timing, 5 interleaved rounds × median-of-5 per route, median of round medians. Per-call work included for every route: activation preparation (ours: device q8_1 quantize; carrier: fp16 transpose-cast) + matmul + output transpose. One-time weight prep excluded for all routes (ours: packing; carrier: dequantize-to-fp16), the B1/B2 convention. Carrier shown on the dequantized image of the same packed weights (identical to carrier-on-original within noise in every row; ratios below are vs carrier-dequantized).

| tensor [M,K] | N=1 (decode) ours vs carrier | N=64 ours vs carrier | N=256 ours vs carrier |
|---|---|---|---|
| q17 [2048,2048] | 0.0312 ms vs 0.3659 — **11.74×** (143 GB/s) | 0.2456 vs 0.5290 — **2.15×** | 0.7332 vs 0.7819 — **1.07×** |
| k17 [256,2048] | 0.0198 vs 0.1272 — **6.41×** (28 GB/s, launch-bound at this size) | 0.0747 vs 0.1514 — **2.03×** | 0.4798 vs 0.2851 — **0.59× (carrier wins)** |
| gate17 [11008,2048] | 0.0856 vs 1.5202 — **17.75×** (280 GB/s) | 1.1938 vs 1.7132 — **1.44×** | 2.8097 vs 2.8580 — **1.02×** |
| down17 [2048,11008] | 0.0890 vs 1.7674 — **19.86×** (269 GB/s) | 1.4337 vs 1.8941 — **1.32×** | 3.4281 vs 2.9055 — **0.85× (carrier wins)** |

Reading, honestly:
- **Decode (N=1) is the headline and it is large: 6.4×–19.9× the carrier route on real weights**, because the carrier pays an FP16 expansion of the weights plus a GEMM launch shaped wrong for N=1, while the op streams 8.5 bits/weight straight from DRAM. Effective weight bandwidth 269–280 GB/s on the two big tensors (~62% of the card's ~448 GB/s peak through the full op incl. activation quantize; B2's bare GEMV measured 319 GB/s at 4096×4096).
- Batch 64: the op wins everywhere (1.3×–2.2×). Batch 256: a wash that splits by shape — narrow wins on q17/gate17 (1.02×–1.07×), losses on k17 (M=256, a thin 2-tile GEMM) and down17 (long-K), where the tuned carrier GEMM is simply better than our first-pass tiled byte-MAC. This matches B2's synthetic result (tiled GEMM ties the carrier at 4096³, 0.77× at 1024³): GEMM parity is shape-dependent, GEMV is the blowout.
- Clocks: the bench job's rocm-smi sampler caught only n=3 samples across twelve short bench processes (min 800, max 2010 MHz) — too thin to claim an under-load median for this job; the torch job's sampler caught median 2010 MHz (n=4) during its grade phase, and B2's GEMM job holds the solid under-load evidence (median/max 2010 MHz, n=13). Flagged, not hidden.

## What this proves / what it does NOT prove
Proves: the B8-X2 packed format now runs as a callable torch-level op on the 5700 XT, on the campaign's real authenticated weights, computing exactly the product it specifies (FP64-anchor graded through two independent harnesses), with an nn.Linear-equivalent forward verified end-to-end, and op-level speed vs the FP16-carrier route measured same-session interleaved at the bed model's real projection shapes — a large decode win (6.4×–19.9×), a consistent small-batch win, and shape-dependent GEMM parity at batch 256.
Does NOT prove: **end-to-end tokens/sec. No runtime (llama.cpp / torch model) integration exists yet; no token was generated in this phase, and no tok/s figure is claimed or implied by any number above.** Also not measured: a full layer or full model forward (only the four projection Linears of one layer, individually); activations were synthetic (weights real); the big bed (Qwen3-4B) tensors were not run; the carrier could not be benched inside the torch process (stock-rocBLAS wall, above), so op-vs-carrier numbers come from the standalone harness session, not the torch session.

## NOT RUN in B3
- End-to-end tokens/sec (needs runtime integration — the next phase, unquoted until measured).
- Big-bed (Qwen3-4B-Instruct-2507) tensors; layers other than 17; fused multi-projection or full-layer forwards.
- Carrier inside the torch process (walled — stock rocBLAS gfx1010 absence, verbatim above; harness route used instead).
- SDWA sign-correction GEMM variant and the v3+__ldg combined GEMV (both named open roads from B2, untouched this phase).
- Any 9070 measurement; any model load; Q-tip untouched throughout.
