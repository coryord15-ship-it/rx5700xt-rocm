# Changelog

All notable changes to this package. Versions are package
snapshots of the project record; nothing here is published until
Cory says so.

## [0.1.0] — DRAFT, Dec 10, 2026 (not published)

### Added
- Full Test Record, tests 1–300 (TEST-RECORD.md), chronological,
  with pass / fail / walled verdicts and numbers.
- The six-module Windows library in lib/, SHA-256-verified against
  LIBRARY-CATALOG.md, plus four HIP kernel sources.
- All 334 job scripts that produced the record, in scripts/.
- T1 (tests 223–227): torch-level matmul + nn.Linear on gfx1010 through the project's own GEMM kernel.
- L2R (tests 228–230): llama.cpp HIP build + run proof on the 5700 XT under the isolation workaround (pp128 2,368 t/s, tg32 342.5 t/s, Qwen2.5-0.5B Q4_K_M).
- R1 (tests 268–282): rocBLAS built from source for gfx1010 (side-prefix install) — SGEMM verified exact (test 281), stock torch matmul on the 5700 XT at 4,386.2 GFLOPS @1024 (test 282); library catalog Entry #8.
- Q series (tests 231–267, 283–300): Q1 35B split-run PASS (Vulkan Gen 17.4 t/s; HIP Gen 16.8 after R1); Q2 stash pretest SUCCESS (peer copy 14.47 GB/s, IPC stash proven); Q3 dual-card RPC SUCCESS (Vulkan-RPC Gen 19.4 t/s at 35B; HIP-RPC 19.2 after R1); Q4 key register break-even; Q5 all-VRAM 27B split (RAM delta 20 MB); Q6 speculative decoding speed-negative; Q7 three-tier stash race (RAM 22.3 / disk-mmap 22.4 / 5700-VRAM 20.1 t/s); Q8 vision PASS on the 5700 XT alone (Gen 60.8 t/s); Q9 two seats, ~zero generation contention; Q10 blocked-with-reason (no expert-profiling switch in this llama.cpp tree).
- LICENSE file (MIT, decided by Cory Dec 10, 2026).
- Linux results section in README.md: the HIP_VISIBLE_DEVICES
  isolation workaround, the generated gfx1010 Tensile library, the
  custom FP32 GEMM catalog, the 6144 and 9216 full-verification
  capstones, the from-source torch 2.9.1 partial pass, and the
  Linux library re-verification.
- Docs: FSR-on-RDNA1 feasibility, the filed llama.cpp #34232
  report, and the Dec 9 environment fingerprint.
- RELEASE-NOTES.md for this snapshot.

### Known limitations
- GPU clock/power not logged for the Dec 8–9 Windows runs.
- Stock ROCm still ships no gfx1010 rocBLAS library; on Linux the
  gap is closed by this project's from-source build (catalog
  Entry #8, side-prefix install — the stock install is untouched),
  and torch matmul / rocBLAS GEMM on gfx1010 run through it
  (test 282).
