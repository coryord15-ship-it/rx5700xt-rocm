# Release notes — v0.1.0

**Status: PUBLIC. This release was published to GitHub under MIT.
The publication decisions were made by Cory on Dec 10, 2026 (MIT
license; per-venue repo shape; publish once R1 succeeded — it did,
test 282) — see PACKAGE-STATUS.md, which is preserved as the
build-time record of the pre-publication snapshot. (These notes were
drafted before publication; the status line was corrected in the
packaging pass, Dec 14, 2026.)**

Snapshot: tests 1–300, Dec 10, 2026.

## What this release is

The first packaged record of what an RX 5700 XT (gfx1010, RDNA1)
actually does on modern ROCm stacks — measured on the real card, on
Windows and on Linux, with every number traced to a test in
TEST-RECORD.md and a script in scripts/. Failures and walls are kept
in the record, not edited out.

## Highlights

- **Custom FP32 GEMM library (Linux, hand-written HIP):**
  5,963.0 GFLOPS at 6144×6144×6144 and 5,981.2 GFLOPS at
  9216×9216×9216 — both FULL-verified element-by-element against a
  rocBLAS reference computed on an RX 9070 XT, with a float64 CPU
  anchor (tests 177, 222).
- **HIP launch workaround (Linux):** ROCm 7.2.4's HIP runtime
  segfaults launching kernels on gfx1010 when a gfx1201 device is
  co-visible. Running with `HIP_VISIBLE_DEVICES=1` (5700 XT alone)
  works. Diagnosed to `hipHccModuleLaunchKernel`; the poison device
  was identified (tests 91–99).
- **Generated gfx1010 Tensile library:** navi21 logic adapted to
  navi10/gfx1010 generates a real Tensile library (252 code
  objects), but rocBLAS's own launch path is fatbin-walled on
  gfx1010, so rocBLAS cannot load it (tests 100–112). R1's from-source build later generated its own gfx1010 Tensile library, which does load.
- **Torch 2.9.1 from source for gfx1010 (Linux):** builds, imports,
  enumerates the 5700 XT, and non-BLAS compute is verified exact.
  Torch matmul was blocked-with-reason on the same rocBLAS launch
  wall (tests 178–217) — superseded by R1 (test 282).
- **Windows library (lib/):** six shipped modules — INT8 weight
  path 5.18–5.30 TOPS bit-exact, INT4 fused GEMM v2 2.10–2.12 TOPS,
  BF16 shim worst error 0.17%, fused attention v2 — with SHA-256
  hashes matching LIBRARY-CATALOG.md.
- **Linux library re-verification:** INT8, INT4, and fused-attention
  families re-verified exact with hand-HIP kernels under the
  isolation workaround (tests 218–221). The BF16 shim stays
  blocked-with-reason via the torch-matmul wall (test 217).
- **Torch matmul via our own GEMM (T1, tests 223–227):** torch-level matmul and nn.Linear on the 5700 XT verified exact through the project's own w128k24padA kernel (3,390.0 GFLOPS @1024, 5,721.2 GFLOPS @4096), bypassing the rocBLAS launch wall.
- **llama.cpp on Linux (L2R, tests 228–230):** the HIP build for gfx1010 under the HIP_VISIBLE_DEVICES=1 workaround runs — Qwen2.5-0.5B Q4_K_M, llama-bench pp128 2,368.01 t/s / tg32 342.49 t/s on the 5700 XT. L2's earlier blocked status is superseded.
- **rocBLAS from source for gfx1010 (R1, tests 268–282):** rocBLAS compiled from the rocm-libraries source with gfx1010 as a target, side-prefix installed; its build generates a working gfx1010 Tensile library (112 files). SGEMM verified exact (512³ maxerr 0, bad=0; 4,589.4 GFLOPS @1024³) and **stock torch matmul runs on the 5700 XT — 4,386.2 GFLOPS @1024³, verified bad=0** — superseding L1's blocked verdict (tests 214–217).
- **The Q series (tests 231–267, 283–300):** the 35.2 GB Qwen4-35B-A3B runs split on the 5700 XT (Vulkan Gen 17.4 t/s; HIP Gen 16.8 after R1); both cards together over RPC beat every solo rate at 35B (Vulkan-RPC Gen 19.4; HIP-RPC 19.2 after R1); the 5700's VRAM works as a peer/IPC stash tier (14.47 GB/s) and as a real overflow tier at ~10% speed cost for ~13.7 GB of system RAM freed; a 27B runs all-VRAM across both cards with a 20 MB RAM delta; the 5700 XT alone runs a vision model correctly (Gen 60.8 t/s); two seats generate simultaneously at ~zero contention. Kept honest: speculative decoding is speed-negative (Gen 9.6 vs 21.1 plain), the VRAM key register is break-even, and expert watching is blocked-with-reason (no profiling switch in this llama.cpp tree).
- **Serving:** Vulkan llama.cpp serves Qwen3.5-4B at 86.8 tok/s on
  the 5700 XT on Windows, where the ROCm build cannot launch a
  kernel.

## Known walls (kept honest)

- llama.cpp MTP speculative decoding crashes in llama.cpp itself;
  filed upstream as ggml-org/llama.cpp #34232.
- GPU clock/power were not logged for the Dec 8–9 Windows runs —
  no `amdsmi`/`rocm-smi` in those venvs. Linux perf jobs log
  rocm-smi at start/end.
- Stock rocBLAS GEMM on gfx1010 (Linux) remains fatbin-walled as shipped; the project's from-source rocBLAS (R1, test 282) removes the wall for anyone who builds it. llama.cpp runs on the card via HIP (L2R, tests 228–230) and Vulkan.

## Publication decisions — made by Cory, Dec 10, 2026

1. License: **MIT** (LICENSE included).
2. Repo shape: our library to our own repo, the rocBLAS changes to a
   fork of the upstream repo, the llama findings to issue #34232.
3. Timing: publish once R1 succeeded — R1 closed SUCCESS (test 282).
   This snapshot is the refreshed package for that publication;
   nothing has been posted yet.
