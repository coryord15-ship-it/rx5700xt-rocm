# Test record — B1 kernel v1 (Dec 13, 2026, job 20261213-204834-hip-b1-v1r3)
Stands alone: script = hidden_files/job-b1-v1.py (harness source embedded; written on the box to ~/hip-kernel/v1/b8x2_v1.hip.cpp, full run log ~/hip-kernel/v1/run1.txt).
Versions: ROCm 7.2.53211-97f5574fe2, hipcc clang 22.0.0git (roc-7.2.4), hipcc -O3 --offload-arch=gfx1010.
Device: RX 5700 XT (gfx1010:xnack-), HIP ordinal 1, name-asserted in-harness. power/control=on verified both PCI functions (0000:07:00.0/.1). VRAM baseline GPU[1] used 11,681,792 B (matches record). Clocks: rocm-smi snapshots at idle boundaries showed sclk level 1 (800 MHz) — idle state, NOT under-load clocks; treat perf numbers as unthrottled-burst medians, clock-under-load sampling is a B2 record fix.
Inputs: synthetic seeded (mt19937, seed 12345) weights ~N(0, 0.08), activations ~N(0, 0.5), quantized by the harness's B8-X2 encoder (per-32 max-scale, round-to-nearest, clamp ±127) — same math as authkit's encoder; campaign-file inputs are the B3 milestone, not B1.
Grading: FP64 anchor on CPU (dequantized weights × dequantized activations for q8_1 path; × FP32 activations for f16 path). The 5700 never graded itself.

## Correctness — ALL PASS
| kernel | shape | max abs err | rel err (vs max|C|) | bar | verdict |
|---|---|---|---|---|---|
| gemm_q81 | 64×128×64 | 1.07e-07 | 7.1e-08 | 1e-3 | PASS |
| gemm_q81 | 256×1024×256 | 1.29e-06 | 2.0e-07 | 1e-3 | PASS |
| gemm_q81 | 1024³ | 1.42e-06 | 2.0e-07 | 1e-3 | PASS |
| gemm_q81 | 4096³ | 8.24e-06 | 5.7e-07 | 1e-3 | PASS |
| gemm_f16 | 64×128×64 | 3.26e-04 | 2.2e-04 | 2e-3 | PASS |
| gemm_f16 | 256×1024×256 | 1.09e-03 | 1.7e-04 | 2e-3 | PASS |
| gemm_f16 | 1024³ | 1.43e-03 | 2.0e-04 | 2e-3 | PASS |
| gemm_f16 | 4096³ | 3.16e-03 | 2.2e-04 | 2e-3 | PASS |
| gemv_q81 | 4096×4096 | 7.67e-07 | 8.8e-08 | 1e-3 | PASS |

## Speed — same session, interleaved rounds (5 rounds × median-of-3), hipEvent timing
| shape | carrier (rocBLAS FP16 via hipblasGemmEx, our install) | gemm_q81 (byte-MAC) | gemm_f16 |
|---|---|---|---|
| GEMM 1024³ | 0.448 ms — 4,793 GFLOPS | 0.629 ms — 3,413 GFLOPS | 1.867 ms — 1,151 GFLOPS |
| GEMM 4096³ | 27.376 ms — 5,020 GFLOPS | 61.528 ms — 2,234 GFLOPS | 159.473 ms — 862 GFLOPS |
| GEMV 4096×4096 (N=1) | 1.183 ms | **gemv_q81: 0.061 ms — 293.5 GB/s (19.4× the carrier)** | — |

## Reading of the numbers (honest)
- The carrier at big square shapes measures ~5.0 TF, above the 2.87 TF campaign grid figure (the grid averaged many shapes incl. small). v1's untiled byte-MAC GEMM is at 0.71× (1024³) and 0.45× (4096³) of the tuned carrier — v1 GEMM does NOT beat the carrier; nobody claimed it would. The levers are known: dot4 (B2) and LDS tiling (B2).
- **GEMV — the decode shape — is the v1 headline: 293.5 GB/s ≈ 65% of the card's ~448 GB/s peak, 19.4× the carrier route**, because the carrier pays a full FP16 expansion + a GEMM launch shaped wrong for N=1, and we read 8.5 bits/weight straight from DRAM.
- NOT RUN in B1: campaign-file inputs (B3), torch op (B3), dot4 (B2), tokens/sec end-to-end (needs runtime integration, B3+).
