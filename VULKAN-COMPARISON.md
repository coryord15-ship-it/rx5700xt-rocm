# Vulkan vs HIP on the 5700 XT and 9070 XT: the "other" backend is faster on the card ROCm forgot

*Measured Dec 14, 2026, on one machine. Hardware: RX 9070 XT (gfx1201,
16 GB), RX 5700 XT (gfx1010, 8 GB), Ryzen 9 9900X3D. llama.cpp @ f7c9e79
— the same source for both backends. HIP side: ROCm 7.2.4. Vulkan side:
Mesa RADV 25.2.8 (Vulkan 1.4.318), stock Ubuntu packages, no side
prefixes, no per-arch library surgery. One-shot llama-bench / llama-cli
runs; nothing left running.*

## Why this comparison exists

The 5700 XT is the card stock ROCm 7.2.4 abandoned: stock rocBLAS ships
no gfx1010 Tensile data at all, and most of this repo is the record of
building around that absence. Vulkan via RADV does not consult ROCm's
library tables — it compiles its own shaders for whatever card is
present. So the question was simple: on identical llama.cpp source,
does the portable backend beat the native one, and where?

## Method

llama-bench, backends **alternated within one session** (VK, HIP, VK,
HIP, …), 3 rounds per card, `-r 2` per invocation. Every run pinned to
one card (GGML_VK_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES) and its stderr
asserted to name the expected card — 18/18 name-asserts passed. The
iGPU was excluded by pinning and never measured. HIP-side runs carried
the program's standing protections (the corrected hipBLASLt pick
tables + `TENSILE_AUTO_GSU_ALGO=1`); the Vulkan side ran stock RADV
as-is. Correctness: a greedy spot-check (fixed prompt, temp 0) on both
cards × both backends.

## Qwen2.5-0.5B-Instruct Q4_K_M — pp128 / tg32

| Card | Backend | pp128 (t/s) | tg32 (t/s) |
|---|---|---|---|
| RX 5700 XT | **Vulkan** | **5,382** | **395.0** |
| RX 5700 XT | HIP (interleaved) | 2,339 | 342.2 |
| RX 9070 XT | Vulkan | 9,966 | **406.4** |
| RX 9070 XT | HIP (fresh recheck) | **11,143** | 378.0 |

- **5700 XT: Vulkan wins decisively — pp128 2.30× the HIP number,
  tg32 +15%.** The interleaved HIP side (2,339 / 342.2) reproduces the
  previously published L2R baseline for this card (2,368 / 342) almost
  exactly, so the session was healthy and the comparison is clean.
- **9070 XT: parity.** In the interleaved sequence the HIP side
  degraded in rounds 2–3 (a within-sequence session effect — sustained
  back-to-back load / clock state — while Vulkan stayed flat); a
  separate HIP-only recheck after a cooldown restored HIP to
  11,143 / 378.0, stable. On that labeled, non-interleaved basis: HIP
  wins pp128 by ~12%, Vulkan wins tg32 by ~7.5%.

## Qwen2.5-3B-Instruct Q8_0 — tg128, 9070 XT only

| Backend | tg128 (t/s) |
|---|---|
| **Vulkan** | **148.23** |
| HIP (interleaved, same session) | 112.06 |
| HIP (earlier survey figure, cross-session) | 115.22 ± 0.09 |

**Vulkan is +32% faster than the same-session interleaved HIP run**
(+29% vs the survey figure). No HIP degradation appeared in this
sequence — the interleaved HIP numbers sit right next to the survey's,
so this ratio is a clean same-session claim.

## Correctness

All four runs — 9070 Vulkan, 9070 HIP, 5700 Vulkan, 5700 HIP —
generated exactly the same continuation ("Berlin.", then end-of-turn)
for the fixed greedy prompt. The Vulkan lane produces the same tokens
as the HIP lane on both cards. Speed without this note doesn't count;
this is the note.

## Caveats, all measured

- **Cold-start tax:** the first Vulkan run on a model pays a one-time
  shader-compilation warm-up (~13 s wall for the 0.5B, ~78 s wall for
  the 3B). The rates above are warm; a server left up pays it once.
- **RADV exposes bf16: 0 and int dot: 0 on both cards** in this stack,
  and the 5700 XT has no cooperative-matrix support (the 9070 XT gets
  KHR_coopmat). Some ggml-vulkan fast paths are therefore closed —
  the wins above were posted anyway.
- **RADV's own warning**, printed by vulkaninfo on this stack: "radv
  is not a conformant Vulkan implementation, testing use only."
- **Session sensitivity:** the 9070's HIP numbers proved sensitive to
  back-to-back load sequencing in a way Vulkan's were not. Worth
  remembering when scheduling mixed-backend sessions.
- Network watch: every run sampled established TCP connections for its
  whole duration — zero non-loopback destinations. Local inference
  made no network calls.

## Bottom line

Vulkan is a real second lane, not a curiosity. It beats the HIP backend
outright on the 5700 XT — the card the native stack abandoned — ties it
on the 9070 XT for the small model, and beats it by ~32% on 3B decode
on the 9070, with token-identical greedy output on both cards, on a
stock Mesa RADV stack that needed no building and no per-arch library
work. For a "point it at a card and it runs" toolkit, a backend that
works on both discrete cards today — faster than the native stack on
the card the native stack forgot — is arguably the portability lane.

A saved launch profile translating our HIP champion configuration to
this lane (what maps 1:1, what doesn't exist on RADV, and the fallback
where a preference can't map) lives in the AnyChip repo as
`launch-profiles/qtip-vulkan.sh`, with the measured lane data in
`VULKAN-LANE.md` there.
