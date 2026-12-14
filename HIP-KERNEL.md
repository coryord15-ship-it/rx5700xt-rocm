# A HIP kernel for a house format: making B8-X2 fast on the RX 5700 XT

*Built and measured Dec 13, 2026, on one machine in one evening, on top of the
authentication campaign written up in [AUTHENTICATION-CAMPAIGN.md](AUTHENTICATION-CAMPAIGN.md).
Every number below comes from a test record in `hip-kernel/records/`; the code is in
`hip-kernel/src/`; the job scripts that ran it are in `hip-kernel/jobs/`. Failures are
included at the same size as the wins.*

## Why this exists

The authentication campaign proved five house quantization formats correct — including
**B8-X2** (32 signed-int8 weights sharing one FP16 scale per 34-byte block, 8.5 bits per
weight) — but the campaign's exam dequantized everything to an FP16 carrier before the
matmul. Formats bought memory, not speed. Speed needs a kernel that dequantizes *inside*
the matmul, reading the packed bytes straight from memory.

The target made it interesting: the **RX 5700 XT (gfx1010)**. Stock ROCm 7.2.4 ships no
FP16 library for this card at all — the from-source rocBLAS built earlier in this repo is
the only reason an FP16 "carrier route" exists to compare against. Against stock ROCm,
the baseline for everything below is exactly zero.

**The goal, with the honest tiers stated before any code was written:**

- vs stock ROCm: unbounded (stock scores zero — it cannot run the workload).
- vs the FP16-carrier route: a bandwidth ceiling near **1.9×** for generation,
  a realistic **1.3–1.6×**.
- The fit headline: a 7B model at 8.5 bits/weight is ≈7.4 GB — it fits the card's 8 GB
  where FP16 (14 GB) cannot.

**Grading law (held in every phase):** a float64 anchor on the CPU grades everything;
the card under test never grades its own homework; every speed claim is a same-session,
interleaved A/B against the carrier route; clocks are logged; every record stands alone.
The three formats that failed authentication (blk_int4el_b16, B4-X1, F4-X1) were never
candidates.

## Phase A — inspections before code

Five inspections, all before kernel v1 (full text: `hip-kernel/records/hip-inspections.md`):

- **Layout frozen:** packed 34-byte blocks, scale first — byte-identical to ggml's
  `block_q8_0` (verified in llama.cpp: `{half d; int8 qs[32]}`, static_assert 34 B).
  Padding belongs in LDS tiles, never in storage.
- **Profiler reality:** rocprof's hardware counters are dead on gfx1010 / ROCm 7.2.4
  (v1 collects 0 metrics). Timing is therefore harness-first: hipEvent medians,
  interleaved rounds, clocks sampled under load.
- **Integration route:** standalone harness first, then the torch custom-op route that
  had already worked on this card on Dec 10. hipBLASLt solution registration deferred.
- The card's own back catalog said integer math is its fast lane (int8 4.53 TF vs FP16
  2.87 TF measured in the capability campaign) — B8-X2's arithmetic plays to it.

## B1 — kernel v1: correct, and the decode shape is a blowout

Kernel v1 passed every correctness check against the FP64 anchor (relative errors
7.1e-08 … 5.7e-07 across 64² up to 4096³). First speeds, same session, interleaved:

- **GEMV (the decode shape, 4096×4096, one token): 0.061 ms — 293.5 GB/s, 19.4× the
  carrier route's 1.183 ms**, ~65% of the card's ~448 GB/s peak, from the naive v1.
  The carrier pays a full FP16 expansion plus a GEMM launch shaped wrong for N=1;
  the kernel reads 8.5 bits/weight straight from DRAM.
- **GEMM: v1 does not beat the tuned carrier** — 3,413 / 2,234 GFLOPS at 1024³/4096³
  against the carrier's 4,793 / 5,020. Untiled, byte-at-a-time arithmetic. Reported
  as-is; the levers (an integer dot instruction, LDS tiling) were B2's job.

## B2 — the dot instruction is a dead end; tiling ties the carrier

First, a post-update canary: Ubuntu updates had landed that evening (a release upgrade
was offered and declined — the stack stays on 24.04 / ROCm 7.2.4). B1's correctness and
speeds reproduced within noise, so the ground had not moved.

**dot4 — closed, with a measured verdict.** The silicon's integer dot instruction
`v_dot4_i32_i8` exists in AMD's own int8 kernels for other targets, but on gfx1010:

- llvm-mc rejects every dot instruction for gfx1010 ("instruction not supported on
  this GPU"); sibling targets accept them. Forced with `-mattr=+dot1-insts`, it
  assembles.
- The assembled-leaf route is dead: hipcc's link step cannot see the leaf object.
- The whole-kernel route (the actual Tensile mechanism: hand-written assembly,
  llvm-mc, ld.lld, hipModuleLoad) works mechanically — control kernels load, launch,
  and compute correctly through it.
- **But the instruction itself returns all zeros: 256/256 wrong**, including a
  constant-operand probe (want 15, got 0) and an accumulator passthrough
  (want 12,345, got 0), while a control store in the same kernel landed perfectly.
- Corroboration: the production from-source rocBLAS gfx1010 int8 kernel — the one that
  measures 5.18–5.30 TOPS on this card — contains **zero** dot instructions
  (census: 8,040 SDWA multiplies + 2,864 MADs). The fast lane on this card is not dot4.

**Tiled GEMM:** an LDS-tiled byte-MAC kernel reached **4,979 GFLOPS at 4096³ vs the
carrier's 5,052 — a statistical tie (0.985×)** — and 3,867 at 1024³ (0.77×). **GEMV**
improved to **319 GB/s** with `__ldg` loads (~71% of peak). The ~400 GB/s target was
not reached.

**The enumeration misreport — told straight, because it happened on this watch.**
The B2 report originally claimed the box's GPU enumeration had "flipped" mid-evening
(that device 0 had been the 5700 and became the 9070). **That was wrong, and it was
the owner's catch** — he said GPU 0 had never been the 5700, and he was right. An audit the
same night (probe source in `hip-kernel/src/audit-enum/`, full entry in
`hip-kernel/records/hip-build-state.md`) proved: native enumeration was always
0 = RX 9070 XT, 1 = RX 5700 XT, 2 = iGPU. The jobs ran under a `HIP_VISIBLE_DEVICES=1`
mask, inside which the 5700 is local device 0; the coordinator mistook that masked,
process-local view for the box's native order. No measurement ever ran on the wrong
card — every harness asserts the card's name before measuring, the saved logs print
`DEVICE AMD Radeon RX 5700 XT arch=gfx1010`, and the main binaries were built for
gfx1010 only, so they cannot execute on the 9070 at all. The claim was retracted in
both records, as a labeled correction, not a quiet edit. The single-arch launch
segfault found that night is real; its cause is unidentified, and blaming a "flip"
was wrong. The multi-arch build workaround for it stands.

## B3 — a torch op on real campaign weights

The kernels were packaged as one library (`libb8x2`, ctypes C API, the Dec 10 torch-op
pattern) and run on **real weights**: layer 17 of the pristine Qwen2.5-3B bed model,
encoded as B8-X2 with the campaign's own encoder math (encode error 5.5–6.0e-03,
the format's authenticated damage scale). Correctness: **all 49 grade lines PASS**
against the FP64 anchor, including an nn.Linear-equivalent proof on the real gate
weight. Speeds vs the carrier, same session, interleaved, at the model's real shapes:

- **Decode (N=1): 6.41× to 19.86×** across the four projection tensors.
- **Batch 64: wins everywhere** (1.32×–2.15×).
- **Batch 256: shape-dependent** — parity on two tensors (1.02×, 1.07×), the carrier
  wins the thin one (0.59×) and the long-K one (0.85×).

One wall, quoted verbatim in the record: the FP16 carrier **cannot run inside the
torch process** — torch loads the stock rocBLAS, which aborts with
`rocBLAS error: Cannot read /opt/rocm-7.2.4/lib/rocblas/library/TensileLibrary.dat: No such file or directory for GPU arch : gfx1010`.
That is the campaign's stock-baseline-zero fact biting the comparison, not the kernel;
the B3 speed comparison ran in the standalone harness instead. B5 fixed it properly.

## B4 — SDWA sign-correction: an exact scheme, one op-level win

B2 had found the production kernels' actual lane: `v_mul_i32_i24_sdwa`. It executes on
gfx1010 but **zero-extends** the byte it selects, so it computes unsigned products.
B4 designed a correction: bias both operands' codes by +128 before the multiply
(byte = code XOR 0x80, so the zero-extended byte *is* the biased value), then correct
the integer dot per 32-block: D = P − 128·(Wsum + Xsum) − 32·16384, all in exact int32.

- **The scheme is proven exact on the silicon:** bad = 0 over 1,048,576 random
  block-pairs plus edge patterns.
- hipcc cannot emit the instruction by any route tried (the verbatim assembler
  refusals are in the record); the working route is the Tensile mechanism again —
  whole-kernel assembly via llvm-mc.
- The hand-assembled GEMM grades at kernel-error scale at all five shapes
  (rel 1.6e-07 … 6.4e-07). On speed it is a specialist: it **wins the k17 batch-256
  cell** (2,030 GFLOPS vs the carrier's 1,443 and the tiled kernel's 704) and loses
  the square and long-K shapes — no software pipelining.
- Integrated into the library at that one cell: **2.21× faster** (0.4705 → 0.2130 ms),
  every other cell an unchanged control (0.98–1.01×), outputs bit-identical where the
  path didn't swap.
- A side finding mattered more than the swap: at k17's shape the library's tiled route
  is its *worst* option (704 GFLOPS) while the simple B1 GEMM already in the library
  runs 2,566 — a path-selection bug, measured and queued for B5.
- **GEMV: the combined variant (register windows + `__ldg`) did not improve on
  320 GB/s.** The window structure itself is the limiter. The ~400 GB/s target was
  not reached by this lever either.

## B5 — end-to-end tokens/sec

Three steps. (1) The path-selection fix: thin-M cells route to the B1 GEMM —
k17 batch-256 improved again to 0.1714 ms (**2.74× vs where B3 left it**), all 12
cells re-graded PASS, every other cell unchanged. (2) The B3 wall fell: preloading
the from-source rocBLAS (`LD_PRELOAD`) into the torch process means the stock library
never loads, and **both routes run inside one process under identical configuration**
— probe-verified in /proc/self/maps, both routes passing their grades in-process.
(3) The full model: all **253 linears** of Qwen2.5-3B extracted and B8-X2-encoded
(**3.28 GB packed**, vs 6.16 GB of FP16 carrier images), and a hand-written greedy
generation loop with every linear routed through the route's backend. A float64
reference forward agrees with both routes' greedy choices on **16/16** checked steps;
both routes produce identical, fluent output. Network watch: zero non-loopback
connections.

**End-to-end, same loop, same session, interleaved:**

| | B8-X2 kernel | FP16 carrier | ratio |
|---|---|---|---|
| Decode, 5-token prompt | **46.41 tok/s** | 4.01 tok/s | **11.58×** |
| Decode, 42-token prompt | **45.97 tok/s** | 4.00 tok/s | **11.48×** |
| Prefill, 5-token prompt | 52.2 ms | 254.8 ms | 4.88× |
| Prefill, 42-token prompt | 142.9 ms | 274.7 ms | 1.92× |

**Why decode beat the pre-build ceiling (~1.9×) by ~6×:** the tier model assumed the
carrier would run decode at GEMM efficiency. In a real loop it pays 253 misshapen
N=1 GEMM launches over 6.16 GB of expanded FP16 weights for every token — 4 tok/s.
The packed op streams 3.28 GB once per token — 46 tok/s. The 1.3–1.6× tier does
honestly describe the large-batch GEMM regime (B3/B4 measured parity to ~2× there).

**The caveat, in plain words:** both absolute numbers come from a hand-written torch
harness, not a tuned runtime — the loop's effective bandwidth is ~152 GB/s against
the ~300 GB/s the bare GEMV kernel achieves, because 253 separate calls per token
carry launch overhead. The ratio is same-loop, same-session, FP64-anchored. What is
not a caveat: on stock ROCm this card scores zero — without the from-source library
and this kernel, the workload does not run on it at all.

## What did not run

- The big bed (Qwen3-4B) end-to-end — nothing about it is claimed.
- llama.cpp / production-runtime integration (a ggml backend is a different build;
  the goal's integration route was the torch op).
- A tiled/pipelined SDWA GEMM — the structure that would contest the square shapes.
- GEMV past 320 GB/s — the ~400 GB/s target was never reached.
- Prompts beyond 5/42 tokens, batched generation, sampling decoding (greedy only).
- Any measurement of the 9070 XT — it is the answer key, never the subject.
- The single-arch launch segfault's root cause — real, worked around, unexplained.

## The package

- `hip-kernel/records/` — the five test records, the Phase A inspections, and the
  build state file (including the enumeration correction, which stays in: it is part
  of the honest record).
- `hip-kernel/src/` — every kernel and library source from the build machine:
  the v1 kernels, the dot4 and assembly probes, the tiled GEMM and GEMV variants,
  the SDWA assembly kernels, the B3/B4/B5 library sources, the extraction and
  generation-loop code, the audit probe, and the compiler logs that document the
  toolchain walls.
- `hip-kernel/jobs/` — every job script that produced a number above, plus the
  submitter.
- `hip-kernel/MANIFEST.md` — every file, its size, and what it is.

Compiled binaries and encoded weight files are not in this package — they are build
outputs, reproducible from the sources, job scripts, and records here. The model
weights are Qwen2.5-3B-Instruct, from its own source.
