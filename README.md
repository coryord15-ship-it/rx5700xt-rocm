# RX 5700 XT: the card AMD stopped testing

One guy proving, with published receipts, that "unsupported" meant
"untested." The RX 5700 XT (gfx1010, RDNA1, 2019) was dropped from AMD's
ROCm support matrix. This repo is everything we measured on the real
card, the library we wrote for it, and the exact scripts that produced
every number — including the failures.

## Hardware

- **Card under test:** AMD Radeon RX 5700 XT, 8 GB GDDR6, gfx1010 (RDNA1)
- **Rig:** Ryzen 9 9900X3D, RX 9070 XT 16 GB (gfx1201, the main card),
  Radeon iGPU (gfx1036), 32 GB DDR5-5600, Windows 11 Pro 26H2
- **Stack:** ROCm 10.1 nightly pip packages for gfx1010
  (`rocm.nightlies.amd.com/v2/gfx1010-all/`), torch from the same index,
  llama.cpp built from source (upstream commit
  `5e01c72`), Vulkan via llama.cpp
- **Drivers (Dec 9, 2026):** 5700 XT 32.0.21045.29003, 9070 XT 32.0.32029.2010
- Full environment fingerprint: `docs/environment-fingerprint.txt`

## Headline results

Measured on the card, not from a spec sheet. Every number traces to a
test in `TEST-RECORD.md` and a script in `scripts/`.

| What | Measured |
|---|---|
| FP16 GEMM baseline (rocBLAS) | **4.1–4.3 TFLOPS**, flat across M=320–2048, N=K=4096 |
| INT8 weight path (library #1) | **5.18–5.30 TOPS**, bit-exact vs int64 CPU reference |
| INT4 fused GEMM v2 (library #6) | **2.10–2.12 TOPS**, beats the emulated route end-to-end 2.2–8.3× |
| BF16 shim (library #2) | worst error **0.17%** vs 1% bar, 1.29–1.94 TF |
| Fused attention v2 (library #5) | 2.77–8.70× faster than our v1, still ~5–7× slower than unfused torch |
| FP8 emulated GEMM | 4.07–4.20 TF; error is FP8 quantization itself, not the emulation |
| VRAM as a cache tier (E2) | **298 GB/s** cached vs 16 GB/s uncached vs 96 GB/s CPU RAM |
| Non-graphics compute (E5) | FFT ~18×, SAXPY ~2.5×, Monte Carlo ~47× vs CPU |
| Vulkan serving, Qwen3.5-4B | **86.8 tok/s** on the 5700 XT (ROCm llama.cpp cannot launch a kernel here) |
| Slow-tier seats (E10) | weighted particles, volumetric dust, footstep audio — all PROVEN on the spare card |
| Syophyte Scaler (α=0.85 blend) | beats bilinear on PSNR and SSIM at both scales |

## Linux results (Dec 10, 2026 — tests 90–300)

The same card, second operating system: Ubuntu 24.04.5, ROCm 7.2.4,
kernel 7.0.0-44, a Ryzen 9 9900X3D rig with the 9070 XT and iGPU also
present. Headlines:

| What | Measured |
|---|---|
| Custom FP32 GEMM library (ours, hand-written HIP) | **5,963.0 GFLOPS @6144** and **5,981.2 GFLOPS @9216**, both **FULL-verified** element-by-element against a rocBLAS reference computed on the 9070 XT, with a float64 CPU anchor (tests 177, 222) |
| HIP launch workaround | ROCm 7.2.4's HIP runtime segfaults launching kernels on gfx1010 when a gfx1201 device is co-visible; with `HIP_VISIBLE_DEVICES=1` (5700 XT alone) launches work — isolated, diagnosed to `hipHccModuleLaunchKernel`, poison device identified (tests 91–99) |
| Generated gfx1010 Tensile library | navi21 logic adapted to navi10/gfx1010 (real PCI id 731f) generates a real Tensile library (252 code objects) — but rocBLAS's own launch path is fatbin-walled on gfx1010, so it cannot be loaded (tests 100–112) |
| Torch 2.9.1 from source for gfx1010 | Builds, imports, enumerates the 5700 XT, non-BLAS compute verified exact; torch matmul blocked-with-reason on the same rocBLAS launch wall (tests 178–217) — superseded by R1 below (test 282) |
| Library re-verification on Linux | INT8, INT4 and fused-attention families re-verified exact with hand-HIP kernels under the isolation workaround (tests 218–221) |
| Torch matmul via our own GEMM (T1) | Torch-level matmul and nn.Linear on the 5700 XT verified exact through our w128k24padA kernel, bypassing the rocBLAS wall: 3,390.0 GFLOPS @1024, 5,721.2 GFLOPS @4096 (tests 223–227) |
| llama.cpp on Linux (L2R) | HIP build for gfx1010 under the isolation workaround runs: Qwen2.5-0.5B Q4_K_M — llama-bench pp128 2,368.01 t/s, tg32 342.49 t/s on the 5700 XT (tests 228–230) |
| rocBLAS from source for gfx1010 (R1) | rocBLAS compiled from the rocm-libraries source with gfx1010 as a target (side-prefix install; stock ROCm untouched) — its own build generates a working gfx1010 Tensile library (112 files). SGEMM verified exact at 512³ (maxerr 0, bad=0), 4,589.4 GFLOPS @1024³; **stock torch matmul — no custom op — verified on the 5700 XT, 4,386.2 GFLOPS @1024³** (tests 268–282). Breaks the rocBLAS wall; supersedes L1's blocked torch matmul |
| 35B split-run (Q1) | Qwen4-35B-A3B UD-Q4_K_M (35.2 GB, two shards) loads and generates on the 5700 XT: Vulkan reading the shards from the internal NVMe, Gen 17.4 t/s (test 250); after R1 the HIP arm generates too, Gen 16.8 t/s (test 283) |
| Both cards together (Q3) | Cross-card RPC at 35B: Vulkan-backend RPC Gen 19.4 t/s — beats every solo rate on record; after R1, HIP RPC ties it at 19.2 t/s (tests 265, 284). The in-process Vulkan split loses at 35B (Gen 8.5, test 252) |
| VRAM stash (Q2 + Q7) | Peer copy 5700→9070 at 14.47 GB/s byte-exact; a holder process's VRAM opened via HIP IPC and peer-fetched by another process (tests 248–249). In a real 35B run the stash tier (overflow in 5700 VRAM) runs Gen 20.1 t/s vs the RAM tier's 22.3 — ~10% slower, but frees ~13.7 GB of system RAM (tests 290–292) |
| All-VRAM split (Q5) | A 27B model (16.46 GB) that overfills the 9070 XT alone runs split across both cards' VRAM with zero system-RAM tier: RAM delta 20 MB, Gen 18.3 t/s (test 285) |
| Vision on the 5700 XT (Q8) | Qwen3-VL-8B-Instruct + mmproj on the 5700 XT alone (Vulkan): correct description of the known-answer test image, Prompt 244.5 / Gen 60.8 t/s (test 294) |
| Two seats at once (Q9) | Both cards generating different models simultaneously: generation contention ~zero (Seat A −1.3%, Seat B flat; prompt on the big seat −14.5%) (test 297) |
| Honest negatives (Q4, Q6, Q10) | VRAM key register: correct but break-even vs RAM (test 267). Speculative decoding: speed-negative even with a verified-identical draft vocabulary, Gen 9.6 vs 21.1 t/s plain (test 289). Expert watching: blocked-with-reason — this llama.cpp tree has no expert-usage profiling switch (tests 298–300) |

The Windows stack above and the Linux stack here disagree about almost
everything except the conclusion: the card computes correctly and fast
when the software lets it.

## Dec 13, 2026 — authentication campaign + the packed-format kernel

Two later additions, written up in full in the repo:

- **Authentication campaign** (`AUTHENTICATION-CAMPAIGN.md`): five
  house formats — f16_e4m11, blk_int8el_b16, B8-X2, B8-X1,
  blk_f8_e4m3_b32 — authenticated end-to-end inside real models on
  every test bed, and again under whole-model spill; three candidate
  formats failed the same exam everywhere and stay on the record as
  failures.
- **The B8-X2 kernel** (`HIP-KERNEL.md`, package in `hip-kernel/`): a
  hand-written HIP kernel that reads the packed 8.5-bit format
  natively on gfx1010, where the stock route scores zero (stock ROCm
  ships no FP16 Tensile data for this card at all). End-to-end decode
  on Qwen2.5-3B: **46.41 tok/s vs 4.01 tok/s for the FP16-carrier
  route (11.58×)**, graded against an FP64 reference. The honest
  caveats travel with the number: the harness is hand-written, not a
  tuned runtime; at large batch the GEMM merely ties the carrier; and
  the 400 GB/s stretch target for the streaming kernel was missed
  (320 GB/s measured).

## Upstream filings

- llama.cpp: [ggml-org/llama.cpp#34232](https://github.com/ggml-org/llama.cpp/issues/34232) — the MTP sidecar crash (also in `docs/llama-cpp-issue-34232.md`).
- The ROCm-side filings (hipBLASLt heuristic issue #16604, the
  TensileLite fix PR #17735, the gfx1310 rocBLAS PR #17721) live with
  the toolkit that produced them, in the sister repo
  [anychip](https://github.com/coryord15-ship-it/anychip).

The claim we set out to earn: **an RDNA1 card can do everything an
RDNA4 card can do, just much slower** — native, shimmed, or emulated,
speed and error measured honestly. Speed parity was never the goal.

## The library (`lib/`)

Six modules, shipped to the card's test venv and SHA-256-verified there.
Each file in `lib/` is byte-identical to the module as shipped
(Windows CRLF line endings, which is why the hashes match the catalog).

| # | Module | What it is | Speed |
|---|---|---|---|
| 1 | `gfx1010_int8.py` | INT8 weight path: per-channel weight scales, per-token activation quant, rocBLAS `gemm_ex` INT8→INT32, dequant to FP16 | 5.18–5.30 TOPS |
| 2 | `gfx1010_bf16.py` | BF16 shim: range-safe BF16→FP16→BF16, FP32 fallback, never clips | 1.29–1.94 TF |
| 3 | `gfx1010_attention.py` + `gfx1010_attn.hip.cpp` | Hand-written fused attention v1 (hipcc, `--offload-arch=gfx1010`) | correctness only — 16–50× slower than unfused |
| 4 | `gfx1010_int4.py` + `gfx1010_int4.hip.cpp` | Fused INT4 GEMM v1, in-kernel nibble unpack | 0.103–0.105 TOPS (slower than emulated — kept as the honest v1) |
| 5 | `gfx1010_attention_v2.py` + `gfx1010_attn2.hip.cpp` | Fused attention v2: tiled, shared-memory, tree reduction | 2.77–8.70× faster than v1 |
| 6 | `gfx1010_int4_v2.py` + `gfx1010_int4_v2.hip.cpp` | Fused INT4 GEMM v2: 64×64 tile, LDS staging, packed loads | 2.10–2.12 TOPS |

Verify any module against `LIBRARY-CATALOG.md`:

```
sha256sum lib/gfx1010_int8.py
# 2f9f579ccd2938e601006beffd8a97613c8a7c712b331509dc598818c5d06452
```

The compiled DLLs (`gfx1010_attn.dll`, `gfx1010_int4.dll`, …) are build
artifacts, not shipped here. The `.hip.cpp` sources are, with the build
command in each job script: `hipcc --offload-arch=gfx1010`.

## What's in this package

```
README.md                 this file
TEST-RECORD.md            all 300 tests, chronological, pass/fail/walled with numbers
LIBRARY-CATALOG.md        the library entries with hashes, shapes, jobs (eight numbered entries, incl. Linux Entry #7 and the from-source rocBLAS Entry #8)
HIP-KERNEL.md             the B8-X2 packed-format kernel write-up (Dec 13, 2026)
hip-kernel/               the HIP kernel package: sources, records, build outputs manifest
AUTHENTICATION-CAMPAIGN.md  the format authentication campaign write-up (Dec 13, 2026)
lib/                      the six shipped modules + four HIP kernel sources
scripts/                  all 334 job scripts that produced the record (snapshots; see scripts/README.md)
docs/
  fsr-rdna1-feasibility.md    can FSR run on this card? verdict + gates
  llama-cpp-issue-34232.md    the MTP sidecar crash, filed upstream
  environment-fingerprint.txt driver / OS / RAM / venv versions
PACKAGE-STATUS.md         snapshot scope, verification, what's still in flight (build-time record, preserved as written Dec 10)
CHANGELOG.md, RELEASE-NOTES.md, VERSION   release bookkeeping
```

## How to reproduce

Every test in `TEST-RECORD.md` names its job script in `scripts/`, its
input files and sizes, its pass criteria, and its verdict. The scripts
are self-contained single files: they verify the device by name and
architecture before measuring (never benchmark the wrong card), print an
environment header, and emit a `RESULT_JSON` verdict. Run one on a
gfx1010 machine with the ROCm 10.1 nightly venv and compare against the
recorded numbers.

## What failed — kept on the record

- **Speculative decoding via MTP is broken in llama.cpp itself.**
  The official MTP sidecar crashes `llama-speculative` in
  `llama_init_from_model` (exit 3221225477) on the prebuilt binary *and*
  our from-source build, and crashes as a plain model too — the sidecar
  itself is unloadable. Filed as
  [llama.cpp #34232](https://github.com/ggml-org/llama.cpp/issues/34232),
  with a full isolation series in `docs/llama-cpp-issue-34232.md`.
  Workaround that works: a self-driven draft loop (mechanism proven,
  needs cache-enabled sessions to be fast — see test 60).
- **The scaler took four versions to clear its gate.** v1–v4 each failed
  the pre-stated bar (beat bilinear on PSNR *and* SSIM at both scales)
  by 0.78 → 0.14 → 0.033 dB at 540p. The α=0.85 blend of EASU + bilinear
  clears it. The failures stay in the record; the gate was never moved.
- **Transfer tax is real.** Splitting render/upscale across cards (E1)
  costs about as much in host-staged copies as the kernel saves. The
  cache tier (E2) wins because the payload crosses once and stays.
- **A frame farm loses.** Three cards render slower in aggregate than
  the 9070 XT alone on short frames — startup and collection swamp the
  small cards. Only long, heavy frames would pay.
- **The canary is too expensive as a service.** Cross-checking the main
  card with the spare works (faults detected, zero false alarms) at
  58.6% overhead vs a 25% bar.
- **Some things are walled, not failed.** No ffmpeg on the machine (E3),
  no Vulkan compute route in the installed stack (E5b), no two
  fine-tunes of the same parent to blend (E8).

## Known gaps in this snapshot

- **GPU clock and power were never logged** for the Dec 8–9 runs — no
  `amdsmi`/`rocm-smi` exists in the test venvs. The one permanent gap;
  every perf number in the record carries it.
- A few job outputs survive only as 20,000-character tails, with the
  `RESULT_JSON` head outside the tail. Each is logged as a gap in the
  record; the verdicts were read from the record entries, not the tails.

## Who this is for

~750,000 PCs on Steam still run an RX 5700 XT (0.56%, Oct 2026 survey),
and over a million run some RDNA1 card. AMD stopped testing these. If
you own one, this is the missing row: what the card can actually do,
measured, with the code to do it yourself.

## License

MIT — see `LICENSE` (decided by the project owner Dec 10, 2026; the
same license as rocBLAS itself). This repo is the published record,
released under the owner's Dec 10 ruling (our library to our own
repo, the rocBLAS changes to a fork, the llama findings to issue
#34232). Status, in one line: **Experimental, measured on one rig
(Ryzen 9 9900X3D, RX 9070 XT, RX 5700 XT, ROCm 7.2.4). These numbers
are from that machine and aren't promises about yours.**
