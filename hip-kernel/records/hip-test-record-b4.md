# HIP kernel — Phase B4 test record

Stands alone. Goal: goal_aea15604535e. Date: Sun Dec 13, 2026, 10:31–10:50 PM EST.
Target device: AMD Radeon RX 5700 XT (gfx1010) — native HIP enumeration 0=RX 9070 XT (PCI 0000:03:00.0), 1=RX 5700 XT (0000:07:00.0), 2=iGPU (audit-verified Dec 13, 10:10 PM; see the correction entry in hip-build-state.md). Every harness name-asserts "5700" before measuring. Jobs that run under `HIP_VISIBLE_DEVICES=1` see the 5700 as their only (masked, process-local) device — that masked view is never reported as box enumeration. The 9070 XT was never loaded or measured in this phase. Q-tip stayed down; no model server was loaded; no model inference ran (item 3 read weight tensors from files — nothing network-facing ran, so the model network watch had nothing to watch).

## Environment
- Ubuntu 24.04.5 LTS, kernel 7.0.0-44-generic, ROCm 7.2.4 (rocm-core 7.2.4.70204-93), hipcc/clang 22.0.0git (roc-7.2.4), HIP version 7.2.53211-97f5574fe2.
- 5700 power/control=on verified on both PCI functions (0000:07:00.0 dev 0x731f, 0000:07:00.1 dev 0xab38) in every job preamble. VRAM baseline GPU[1] 11,681,792 B exact (recon job).
- Jobs (Linux agent http://<box-ip>:8799, Python scripts, one at a time, host threads ≤8, nice +10): 20261213-223155-hip-b4-recon, 20261213-223253-hip-b4-gemv, 20261213-223333-hip-b4-gemvclk, 20261213-223534-hip-b4-sdwa, 20261213-223811-hip-b4-srcstage, 20261213-223825-hip-b4-sdwa2a, 20261213-224037-hip-b4-sdwa2b, 20261213-224227/224317-hip-b4-sdwa2c, 20261213-224306-hip-b4-blkstage, 20261213-224357/224433/224541-hip-b4-sdwa2d, 20261213-224530-hip-b4-padfix, 20261213-224656-hip-b4-librecon, 20261213-224711-hip-b4-librecon2, 20261213-224850-hip-b4-opbench, 20261213-224949-hip-b4-flaglogs. Scripts: hidden_files/job-b4-*.py. Box work dirs: ~/hip-kernel/b4gemv, b4sdwa, b4sdwa2, b4op.
- Clock sampling (the B4 fix): B3's bench sampler caught only n=3 samples because it sampled per bench process with a slow rocm-smi subprocess. B4 polls the sysfs file /sys/bus/pci/devices/0000:07:00.0/pp_dpm_sclk (active DPM level, marked *) from a thread at 0.1 s cadence through each whole job. Series quality now tracks total bench duration: dense and load-dominated in the long GEMM jobs (Part A: n=171, median 2010 MHz, 74% of samples ≥2000 MHz; asm GEMM job: n=159, median 2010, 82%), sparse in the ~4 s GEMV jobs (n=35 across both, load samples at 2010 MHz present but the median is the 800 MHz idle level — stated as measured, not dressed up).

## Item 1 — GEMV combined variant (v3 windows + __ldg): NO improvement
Design: B2's v3_win register-window kernel (lane owns 4 contiguous blocks, 9×uint4 window into registers, in-register extraction) with __ldg on the window loads and on the activation loads (v3's compute templated on an LDG flag; the plain v3 in the same harness is the same code with LDG=0, so the comparison isolates the load change). A probe first confirmed `__ldg` accepts uint4 on this toolchain (it does). Harness: B1 source base + variants, synthetic 4096×4096 (seed 4242, same as B2), FP64 host anchor, bytes counted = M·nb·34 + nb·36 = 17.83 MB.

Correctness (all PASS vs FP64 anchor): b1 rel 8.838e-08, v3_win 1.004e-07, v4_ldg 8.838e-08, v5_winldg 1.004e-07 (v5's errors identical to v3's and v4's to b1's — same accumulation orders, as expected).

Speed (same session, interleaved, median-of-5×5 per bench call, 3 rounds; GB/s):
| variant | round 1 | round 2 | round 3 |
|---|---|---|---|
| b1 | 291.3 | 294.6 | 293.1 |
| v3_win | 303.0 | 304.7 | 304.7 |
| v4_ldg (B2 best) | 319.1 | 321.8 | 320.5 |
| v5_winldg (new) | 305.1 | 305.9 | 304.5 |

A top-up job added 18 more interleaved measurements per variant (6 harness re-runs under the sampler): medians b1 289.6, v3_win 302.0, v4_ldg 316.0, v5_winldg 297.7 GB/s. **Verdict: the combination is not additive — v5 lands on v3's level (~300–306), not above v4_ldg (~316–322). The register-window structure itself is the limiter; __ldg adds ~nothing on top of it. The ~400 GB/s target was not reached by this lever either; v4_ldg remains the best GEMV at ~320 GB/s ≈ 71% of the ~448 GB/s DRAM peak.** No lib swap for GEMV (item 3's GEMV leg not triggered).

## Item 2 — SDWA sign-correction GEMM
### The scheme (designed this phase)
B2 proved `v_mul_i32_i24_sdwa` executes on gfx1010 but ZERO-EXTENDS the byte it selects from each operand, so it computes unsigned-byte products. Correction scheme: bias BOTH operands' codes by +128 before the multiply (byte = code XOR 0x80, so the zero-extended byte IS the biased value), and correct the integer dot per 32-element block:
  D = P − 128·(Wsum + Xsum) − 32·16384,
where P is the raw SDWA accumulation Σ(w+128)(x+128) and Wsum/Xsum are the per-block sums of the signed codes. All correction math is int32-exact (|P| ≤ 32·255·255 = 2,080,800), and the float path (dw·da·D) is identical to the byte-MAC kernel's, so the corrected kernel must land at the same error scale (~1e-7 rel) — that was the pre-set gate.

### Toolchain walls (verbatim, in the order hit)
1. hipcc inline asm, FORM 2 (both operands SDWA-selected): `error: sdwa variant of this instruction is not supported` (probe.cpp lines 16–19, one per asm statement).
2. hipcc inline asm, FORM 1 (src1-select only, weights pre-extracted signed): same error (lines 40–43).
3. Feature flags: `-mllvm -mattr=+sdwa` → `clang (LLVM option parsing): Unknown command line argument '-mattr=+sdwa'`; `-mllvm -mattr=+sdwa,+sdwa-oreg,+sdwa-scalar` → same option-parsing failure; `-Xarch_gfx1010 -mattr=+sdwa` → the flag reached device compilation and the assembler still answered `error: sdwa variant of this instruction is not supported`.
So clang's integrated assembler will not emit this instruction for gfx1010 through any hipcc route tried — while standalone llvm-mc assembles and executes the identical instruction (B2 asmk5, and Part B below). The route that works is the Tensile mechanism itself: whole-kernel .s → llvm-mc → ld.lld → hipModuleLoad.

### Part B — block probe: scheme EXACT on silicon
k_sdwablk (hand asm, template = B2's proven k_sdwa.s descriptor; one thread per 32-element block-pair; loads both packed operands, XOR-biases in registers, 32 SDWA muls, correction with Wsum/Xsum passed as arrays): **bad=0 over 1,048,576 random block-pairs (codes uniform in [−127,127]) plus edge blocks (all −128, all 127, −128×127, zeros, alternating)** — the corrected D equals the int64 host anchor for every block, AND the raw P equals the unsigned biased anchor for every block (the zero-extension mechanism behaving exactly as documented). First assembly attempt failed on `v_xor_b32_e32 v10, v10, 0x80808080` → `error: invalid operand for instruction` (a literal cannot sit in src1 of a VOP2 e32 op); fixed by materializing the constant in a VGPR once. **The sign-correction scheme is proven correct, at block level, on the silicon.**

### Part A — GEMM landscape (C++ harness, FP64 anchor, interleaved)
Grades: b1_gemm and tiled_bm PASS at all shapes, rel 1.77e-07…6.30e-07 (identical errors — same accumulation order). Speed (GFLOPS, median of 5 rounds × median-of-3):
| shape | carrier | b1_gemm | tiled_bm |
|---|---|---|---|
| k17-weak {256,2048,256} | 1,463 | 2,566 | **704** |
| sq1024 {1024,1024,1024} | 5,060 | 3,414 | 3,760 |
| sq4096 {4096,4096,4096} | 5,054 | 2,240 | 4,979 |
| down17-weak {2048,11008,256} | 4,709 | 2,179 | 3,887 |

New information vs B2/B3: at k17's shape the tiled kernel collapses to 704 GFLOPS — its 128×128 tiling makes a 2×2 thread-block grid that starves the card — and the simple b1_gemm (2,566) beats both it and the carrier there. At down17 the carrier still wins (4,709), tiled_bm at 0.83×.

### Part C — asm GEMM: correct everywhere, faster only where the tile grid starves
k_sdwagemm (hand asm, thread-per-output = B1-class structure, NO LDS tiling — stated plainly; host-precomputed Wsum/Xsum arrays; packed-stream loads dword-aligned via an alignbit T-normalization — the 34 B/36 B block phase is only ever 0 or 2 bytes; assembled first try, 67 VGPRs). Grades vs the FP64 anchor: **PASS at all 5 shapes, rel 1.64e-07 (corr), 2.76e-07 (k17), 2.82e-07 (sq1024), 4.97e-07 (sq4096), 6.39e-07 (down17)** — the byte-MAC error scale, gate met; at k17 its maxabs error (2.210e-06) is bit-identical to tiled_bm's. Speed (GFLOPS, interleaved vs carrier in the same host process; tiled_bm/b1 from Part A, same job):
| shape | carrier | asm_sdwa | vs tiled_bm | vs b1_gemm |
|---|---|---|---|---|
| k17-weak | 1,443–1,447 | **2,030–2,033** | 704 → wins 2.9× | 2,566 → loses |
| sq1024 | 5,067–5,069 | 2,445–2,446 | 3,760 → loses | 3,414 → loses |
| sq4096 | 5,051–5,054 | 2,068 | 4,979 → loses | 2,240 → loses |
| down17-weak | 4,692 | 2,082 | 3,887 → loses | 2,179 → loses |

Reading, honestly: the SDWA multiply itself is cheaper than the byte-MAC ladder (4 mul + 2 add per 4 MACs vs ~13 ops), but the hand-written loop serializes load→wait→compute per block with no software pipelining and pays the alignbit window normalization (~19 ops per block per operand), so against compiler-scheduled C++ of the same simple structure (b1_gemm) it is slightly slower at every shape, and against the LDS-tiled kernel it wins only where the tiling itself collapses (k17). One fault found and fixed en route: the aligned window load reads up to 3 bytes past the final block of a stream (the values are never used — only the fault matters); at sq4096 that crossed an unmapped page (`HIP ERR an illegal memory access was encountered`). Host allocations for the asm path are padded +64 B; the constraint is recorded with the kernel.

## Item 3 — op-level swap (triggered by the k17 cell)
Trigger: the asm GEMM improves over the lib's CURRENT k17 N=256 route (tiled GEMM, 704-GFLOPS class) by ~2.9× and over the carrier by 1.41× at that cell. (GEMV v5 did not improve → no GEMV swap.) Scoped swap: libb8x2_b4 = B3's libb8x2 source + the asm kernel loaded via hipModuleLoad (path from env B8X2_SDWA_HSACO, default ~/hip-kernel/b4sdwa2/k_sdwagemm.hsaco), dispatched ONLY at (M=256, N=256) — the measured cell. Supporting pieces inside the lib: quantize_act_kernel_xs (the device activation quantizer extended to also emit per-block code sums), wsum_kernel (per-block weight code sums, run inside b8x2_linear — i.e., inside the timed region; a production integration would cache it per weight tensor), a b8x2_sdwa_hits() counter proving dispatch, and fallback to the original paths if the module fails to load. Weights allocations for the SDWA path need the +64 B tail pad (the bench harness provides it; recorded constraint).

Grade (FP64 kernel anchor in numpy from the packed bytes' dequantized image + host q8_1 mirror — an anchor independent of both libs): **new lib PASS at all 12 cells, rel 7.5e-08…4.3e-07** (k17 N=256 via SDWA: 2.71e-07; old lib same cell: 3.12e-07). Dispatch proof: hits incremented exactly at the k17 N=256 call and at no other cell. Output diff new-vs-old: exactly 0.000 at 11/12 cells; 1.43e-06 maxabs at the swapped cell (both at kernel-error scale vs the anchor).

Bench (B3 protocol exactly: same layer-17 tensors, per-call work included — activation quantize (+ code sums and the Wsum pre-pass on the SDWA path) + matmul + output transpose, one-time weight prep excluded; hipEvent 5 rounds × median-of-5 per process; A/B by alternating old/new bench processes ×3 in one session, median of process medians):
| cell | b3 lib (ms) | b4 lib (ms) | ratio |
|---|---|---|---|
| **k17 N=256** | **0.4705** | **0.2130** | **2.21× faster** |
| q17 N=1 / 64 / 256 | 0.0292 / 0.2451 / 0.7181 | 0.0297 / 0.2450 / 0.7212 | 0.98 / 1.00 / 1.00 |
| k17 N=1 / 64 | 0.0198 / 0.0743 | 0.0200 / 0.0747 | 0.99 / 1.00 |
| gate17 N=1 / 64 / 256 | 0.0876 / 1.1955 / 2.8192 | 0.0870 / 1.1960 / 2.8202 | 1.01 / 1.00 / 1.00 |
| down17 N=1 / 64 / 256 | 0.0887 / 1.4172 / 3.4352 | 0.0883 / 1.4058 / 3.4355 | 1.01 / 1.01 / 1.00 |

Every unswapped cell is an unchanged control (0.98–1.01×), and the old lib's numbers reproduce B3's session within noise (k17 N=256: 0.4705 here vs 0.4798 in B3). SDWA hits = 26 per bench process at the swapped cell (1 warmup + 25 timed calls — the path ran on every call). Cross-session context, labeled as such: B3 measured the carrier at 0.2851 ms for this cell, so the swapped op (0.2130 ms) also beats the carrier route there; the in-session A/B above is the primary evidence.

## What this proves / what it does NOT prove
Proves: (1) the SDWA sign-correction scheme is exact on gfx1010 silicon (block-level, 1M+ cases) and works inside a full GEMM at kernel-error scale at every tested shape — the production rocBLAS lane B2 identified is now demonstrated end-to-end with a correction scheme of our own design; (2) the GEMV window+__ldg combination is a measured dead end (v4_ldg's 320 GB/s stands); (3) the asm GEMM, integrated into the torch-op library, makes the op 2.21× faster at the one cell where the incumbent tiled kernel structurally collapses, with every other cell bit-identical or unchanged. Does NOT prove: end-to-end tokens/sec — **no runtime integration exists yet, no token was generated in this phase, and no tok/s figure is claimed or implied by any number above.** Also not shown: an SDWA TILED GEMM (the structure that would contest the square shapes) — it exists only as hand-asm economics against us this phase: the tiled design in C++ cannot reach the instruction (toolchain wall), and a hand-asm tiled kernel with software pipelining is a larger build than this phase scoped. The k17 routing observation (b1_gemm, already in the lib, is faster still at that cell — 2,566 GFLOPS kernel-side) is recorded as a lib path-selection finding for a future phase, deliberately not folded into this swap.

## NOT RUN in B4
- End-to-end tokens/sec (needs runtime integration — the next phase, unquoted until measured).
- A tiled/pipelined SDWA GEMM; the C++ tiled SDWA variant (toolchain-walled, verbatim above).
- GEMV beyond the v5 combination (e.g. v4 with wider per-lane work) — not attempted; ~400 GB/s remains unreached.
- Big-bed (Qwen3-4B) tensors at the op level; layers other than 17; the SDWA dispatch at any cell other than (M=256, N=256).
- Any 9070 measurement; any model load; Q-tip untouched throughout.

## B4 verdicts, one line each
- GEMV v5 (windows + __ldg): **no improvement** — 305 vs v4_ldg's 320 GB/s; the window structure is the limiter.
- SDWA sign-correction: **scheme PROVEN exact** (block probe bad=0 / 1M+); hipcc cannot emit the instruction by any route tried (verbatim walls recorded); the llvm-mc whole-kernel route works.
- SDWA asm GEMM: **correct at all shapes** (rel ≤6.4e-07); beats carrier and tiled_bm only at k17 (2,030 vs 1,443 / 704 GFLOPS); loses elsewhere — no pipelining, and the tiled kernel owns the square shapes.
- Op-level swap: **k17 N=256 cell 2.21× faster** (0.4705 → 0.2130 ms), all other cells unchanged, grades PASS everywhere.
- Clocks: sampler fixed (sysfs poll through the bench); long-bench series solid at 2010 MHz median.
