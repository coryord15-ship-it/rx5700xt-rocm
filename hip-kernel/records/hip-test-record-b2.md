# HIP kernel — Phase B2 test record

Stands alone. Goal: goal_aea15604535e. Date: Sun Dec 13, 2026, 9:24–10:05 PM EST.
Target device: AMD Radeon RX 5700 XT (gfx1010), HIP ordinal selected by name-assert in every harness (see Incident — enumeration flipped mid-evening). The 9070 XT was never loaded or measured; it was displaying the user's anime throughout, per his instruction.

> **CORRECTION (audit, Dec 13, 2026, 10:10 PM EST):** The "enumeration flipped mid-evening" claim in this record (Incident section below) is **retracted — it was a coordinator misreport**. Native HIP enumeration never changed: a live audit probe (job 20261213-221028-hip-audit-enum) printed `ENUM DEV 0 name=[AMD Radeon RX 9070 XT] arch=[gfx1201] pciBusId=[0000:03:00.0]`, `ENUM DEV 1 name=[AMD Radeon RX 5700 XT] arch=[gfx1010:xnack-] pciBusId=[0000:07:00.0]`, `ENUM DEV 2 name=[AMD Radeon Graphics] arch=[gfx1036]` — the same order rocm-smi and rocminfo show, and the same order recorded in Phase A. The canary (like B1 and the GEMM harness) ran under `HIP_VISIBLE_DEVICES=1`, inside which the 5700 is always local ordinal 0 (audit probe with HIP_VISIBLE_DEVICES=1: count=1, DEV 0 = 5700 XT) — a masked process-local view the coordinator mistook for native enumeration. The ~22:01 name-assert abort was the B1 binary run *without* its mask in job hip-b2-bisect3, landing on the default device (the 9070) and correctly aborting. **No measurement in B1 or B2 ever ran on the wrong card**: every harness name-asserts "5700" before measuring, the saved canary and GEMM logs print `DEVICE AMD Radeon RX 5700 XT arch=gfx1010:xnack-`, and the B1/canary/GEMM binaries were built gfx1010-only. The single-arch launch segfault in the Incident section is real but its cause is unidentified; attributing it to a flip was wrong. Full audit entry: hip-build-state.md, "CORRECTION — enumeration 'flip' claim RETRACTED".

## Environment (verified in the canary job)
- Ubuntu 24.04.5 LTS, kernel 7.0.0-44-generic, ROCm 7.2.4 (rocm-core 7.2.4.70204-93), hipcc/clang 22.0.0git (roc-7.2.4).
- A release upgrade was offered by Ubuntu that evening and DECLINED; regular package updates only (unattended-upgrade 21:17:31). Stack unchanged.
- 5700 XT power/control=on verified on both PCI functions (0000:07:00.0 dev 0x731f, 0000:07:00.1 dev 0xab38) in every job preamble. VRAM baseline GPU[1] 11,681,792 B.
- Jobs: Linux agent http://<box-ip>:8799, Python job scripts, one at a time, host threads ≤8, nice +10. Scripts: hidden_files/job-b2-canary.py (canary, parent-run 21:24), job-b2-dot4*.py, job-b2-gemm.py, job-b2-asmk*.py, job-b2-gemv*.py, job-b2-bisect*.py, job-b2-recon*.py. Box work dirs: ~/hip-kernel/b2canary, b2dot4*, b2gemm, b2asmk, b2gemv, b2recon.
- Grading law held throughout: FP64 CPU anchor grades; the device under test never grades itself; same-session interleaved A/B for all speed claims; no model was loaded (Q-tip stayed down), so the model network watch was N/A this phase.

## Step 0 — post-update canary (job 20261213-212409-hip-b2-canary)
**Verdict: PASS — B1 reproduces; the ground did not move.**
- Correctness ALL PASS with B1-identical errors (q8_1 GEMM rel ≤5.7e-07, GEMV 8.8e-08).
- Speed vs B1: carrier 5,045/5,040 GFLOPS (B1: 4,793/5,020), q81 GEMM 3,345/2,238 (B1: 3,413/2,234), GEMV 0.060 ms / 298.6 GB/s (B1: 0.061 ms / 293.5), carrier N=1 1.183 ms (identical). All within noise.
- Canary clock sampler captured nothing (regex missed the rocm-smi format); fixed for later jobs.

## Step 1a — dot4 via the Tensile route: CLOSED, instruction yields 0 on this silicon/stack
Four sub-results, each measured:
1. **Feature gate (jobs hip-b2-dot4/b/c/d):** llvm-mc for -mcpu=gfx1010 rejects every dot instruction verbatim ("instruction not supported on this GPU"): v_dot4_i32_i8, v_dot4_u32_u8, v_dot2_i32_i16, v_dot2_u32_u16, v_pk_mad_i32. Sibling targets gfx1011/gfx1012/gfx1030/gfx906 accept them. With `-mattr=+dot1-insts`, llvm-mc DOES assemble v_dot4_i32_i8 for gfx1010 (encoding CC164000 1C0A0300).
2. **Leaf-link route dead:** a standalone-assembled dot4 leaf cannot be linked into a hipcc kernel — hipcc's amdgcn-link LTO step cannot see the native leaf object ("undefined hidden symbol: dot4_leaf" on every route, incl. -fgpu-rdc and visibility-default extern "C").
3. **Whole-kernel route works mechanically (jobs hip-b2-asmk..asmk5):** using clang's own emitted add4.s as the template (code object v6, kernarg pointer at s[4:5] after the private-segment-buffer SGPRs, SGPR-base + VGPR-offset global loads), assembled with llvm-mc, linked with ld.lld -shared, loaded with hipModuleLoad: clang's add4 PASS, hello kernel PASS on both kernarg setups (s[4:5] and s[0:1]).
4. **Execution verdict (jobs hip-b2-asmk5/asmk6):** the dot4 whole kernel loads and launches cleanly but returns **all zeros (256/256 wrong)** — with memory operands AND with constant operands (a=0x01010101, b=0x02020202, acc=7 → got 0, want 15; accumulator passthrough a=0, acc=12345 → got 0). In the same kernels, a control store of a known register value landed perfectly in all 256 slots, and the identical skeleton with SDWA-mul computed and stored real values. The load/store/descriptor path is proven; **v_dot4_i32_i8 itself produces 0 on gfx1010 in this stack.** The unsigned form v_dot4_u32_u8 does not assemble for gfx1010 even with +dot1-insts.
- Supporting context: the production from-source rocBLAS gfx1010 int8 Tensile kernel (the measured 5.18–5.30 TOPS path) contains **zero** dot instructions — census: v_mul_i32_i24_sdwa ×8,040 + v_mad_i32_i24 ×2,864. B1's premise that "Tensile ships dot4 on gfx1010" is retired (it came from a multi-target tree).

## Step 1a′ — SDWA path (the production kernel's actual lane): partially walled
- v_mad_i32_i24_sdwa: **rejected by the assembler in every form** (hipcc inline asm, standalone .s, with/without +sdwa, +wavefrontsize32): "sdwa variant of this instruction is not supported".
- v_mul_i32_i24_sdwa: assembles and executes, **but zero-extends the selected bytes** — measured: got −2,147,418,625, which is exactly the unsigned-byte result, vs the signed anchor 2,147,418,623; 254/256 cases wrong (only all-positive-byte cases pass). It is therefore NOT a drop-in signed byte-MAC; the production kernels that contain it must correct or constrain signs elsewhere. A sign-correction scheme was not built this phase (named open road).
- Assembler quirks recorded: plain `v_add_u32` is rejected by llvm-mc in this setup (clang's `v_add3_u32` form works); VOP2 inline constants must sit in the src0 slot.

## Step 1b — LDS-tiled GEMM (job hip-b2-gemm, Dec 13 21:43)
Kernel: 128×128 tile, BK=2 blocks, split-plane LDS tiles, thread tile 8 rows × 8 strided cols, B1 byte-MAC inner loop (dp4a_). Same-session interleaved vs the FP16 carrier (from-source rocBLAS hipBLAS FP16) and B1's GEMM.
- Correctness: PASS at 256×1024×256, 1024³, 4096³ — max errors identical to B1's kernel (rel 1.8e-07 / 3.0e-07 / 5.6e-07).
- **1024³: 3,867 GFLOPS** (B1 3,414; carrier 5,055) — 0.77× carrier.
- **4096³: 4,979 GFLOPS** (B1 2,241; carrier 5,052) — **0.985× carrier, a statistical tie** with the tuned FP16 carrier, from a first-pass tiled byte-MAC kernel.
- Clocks under load (step 1d): sclk n=13, median 2010 MHz, max 2010 MHz during the bench.

## Step 1c — GEMV improvements (job hip-b2-gemv4, Dec 13 22:03)
4096×4096, bytes counted = M·nb·34 + nb·36 = 17.83 MB. All variants graded vs the FP64 anchor: PASS (rel 8.8e-08; v3_win 1.0e-07). Three interleaved bench rounds, medians:
- B1 kernel in-session: 285.7 / 286.7 / 288.5 GB/s (B1's own session: 293.5; canary: 298.6).
- **v4_ldg (B1 shape + __ldg loads): 315.2 / 319.1 / 316.1 GB/s — best, ≈ +10% over in-session B1.**
- v3_win (uint4 register window, lane owns 4 contiguous blocks): 299.6 / 301.6 / 298.2 GB/s (≈ +4%).
- b1_cfg2 (64-thread blocks): 281.6–283.7 GB/s (no gain).
- v2_lds (coalesced uint4 stream staged through LDS): 129.7–133.4 GB/s — far worse; rejected (LDS round-trip + occupancy loss).
- The ~400 GB/s target was **not** reached; best is 319 GB/s ≈ 71% of the ~448 GB/s DRAM peak. Named next lever (not run): v3 windows + __ldg combined.
- Clock sampling in this job was thin (n=1 idle sample at 800 MHz — the bench window was ~2 s); the GEMM job's under-load clocks (median 2010 MHz) are this phase's clock evidence. Flagged, not hidden.

## Incident — enumeration flip + single-arch launch segfault (jobs hip-b2-bisect..bisect5)
- Between the 21:24 canary and 22:02, **HIP device enumeration flipped**: order is now 0=9070 XT (gfx1201), 1=5700 XT (gfx1010), 2=iGPU (gfx1036). At canary time, ordinal 0 was the 5700 (the B1 prebuilt binary passed its name-assert then; run again at 22:01 it aborts on the assert — **no wrong-device measurement occurred at any point; every B2 harness name-asserts the 5700**).
- After the flip, **runtime (<<<>>>) launches from single-arch fatbins (hipcc --offload-arch=gfx1010 only) segfault inside hipLaunchKernel** on the 5700 — proven with a trivial 64-thread kernel (malloc OK, launch segfaults, all B1-source kernels likewise). Module-API launches (hipModuleLoad of .hsaco) were unaffected throughout.
- **Workaround, measured: build multi-arch (--offload-arch=gfx1010 --offload-arch=gfx1201)** — the trivial kernel and the full GEMV harness then launch and run correctly on device 1. The gfx1201 image is inert ballast: never launched, never measured.
- dmesg showed heavy KFD/SVM workqueue noise but no explicit GPU reset line in the captured tail; the flip's trigger was not identified. Recorded in hip-build-state.md as standing box knowledge: select devices by name, build multi-arch.

## What did NOT run in B2
- No SDWA sign-correction variant (road identified, not built).
- No v3+__ldg combined GEMV variant.
- No B3 work (torch custom op on campaign weights) — that is the next phase.
- No end-to-end tok/s measurement (never quoted until integration exists).
- No 9070 measurement of any kind; no model loads; Q-tip stayed down.
- rocprof counters remain dead on gfx1010/7.2.4 (Phase A finding); timing is hipEvent medians throughout.

## B2 verdicts, one line each
- Canary: **PASS** — B1 reproduces after the Ubuntu updates.
- dot4: **CLOSED** — assembles only with a forced feature flag, links only as a whole kernel, and executes as 0 on gfx1010 in this stack.
- SDWA: mad form unassemblable; mul form executes but zero-extends — not a signed byte-MAC as-is.
- GEMM: tiled byte-MAC **ties the FP16 carrier at 4096³ (4,979 vs 5,052 GFLOPS)**; still 0.77× at 1024³.
- GEMV: **319 GB/s best (v4_ldg), +10% over B1**; 400 GB/s not reached.
