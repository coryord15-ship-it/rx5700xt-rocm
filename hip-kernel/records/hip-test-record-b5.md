# HIP kernel — Phase B5 test record (FINAL PHASE: end-to-end tokens/sec)

Stands alone. Goal: goal_aea15604535e. Date: Sun Dec 13, 2026, 10:53–11:21 PM EST.
Target device: AMD Radeon RX 5700 XT (gfx1010) — native HIP enumeration 0=RX 9070 XT (PCI 0000:03:00.0), 1=RX 5700 XT (0000:07:00.0), 2=iGPU (audit-verified Dec 13, 10:10 PM; see the correction entry in hip-build-state.md). Every harness name-asserts "5700" before measuring. Jobs that run under `HIP_VISIBLE_DEVICES=1` see the 5700 as their only (masked, process-local) device — that masked view is never reported as box enumeration. The 9070 XT was never loaded or measured in this phase. Q-tip stayed down; no model server was loaded (the generation loop below is a standalone torch program reading local weight files; the model network watch ran throughout the e2e job — result in §6).

## Environment
- Ubuntu 24.04.5 LTS, kernel 7.0.0-44-generic, ROCm 7.2.4 (rocm-core 7.2.4.70204-93), hipcc/clang 22.0.0git (roc-7.2.4).
- 5700 power/control=on verified on both PCI functions (0000:07:00.0 dev 0x731f, 0000:07:00.1 dev 0xab38) in every job preamble. VRAM baseline GPU[1] 11,681,792 B exact in every job.
- Torch: 2.9.1a0+gitd38164a (source build, ~/src/pytorch) via ~/venv-torch-build, PYTHONPATH=~/src/pytorch — the Dec 10 T1 route. Grading/tokenizer/reference numpy: system python3, numpy 1.26.4.
- Jobs (Linux agent http://<box-ip>:8799, Python scripts, one at a time, host threads ≤8, nice +10): 20261213-225333-hip-b5-phases-probe, 20261213-225349-hip-b5-phases, 20261213-225410-hip-b5-recon, 20261213-225438-hip-b5-recon2, 20261213-225503-hip-b5-recon3, 20261213-225636-hip-b5-recon4, 20261213-225658-hip-b5-recon5, 20261213-225825-hip-b5-libfix (build fail, §7), 20261213-225859-hip-b5-libfix2, 20261213-225942-hip-b5-gradefix, 20261213-230026-hip-b5-carrierprobe, 20261213-230124-hip-b5-extract (impl fail at import, §7), 20261213-230205-hip-b5-extract2, 20261213-230543-hip-b5-e2e (attempt 1, §7), 20261213-231004-hip-b5-e2e2 (oomd kill, §7), 20261213-231112-hip-b5-diag, 20261213-231139-hip-b5-e2e3 (the measured run), 20261213-232052-hip-b5-phases-done, 20261213-232110-hip-b5-decode. Scripts: hidden_files/job-b5-*.py. Box work dir: ~/hip-kernel/b5/ (lib source b8x2_lib_b5.cpp, libb8x2_b5.so 167,016 B, weights/, gen_loop.py, cpu_ref.py, tokenizer.py, prompts.json, cpu_ref.json).

## Item 0 — watch-page checklist flip
~/joe-link/hip-phases.json on the box: B4 → done with the headline "SDWA exact, k17 cell 2.21×, GEMV stays 320 GB/s" (full note text in the job output), B5 → running at phase start; after the measured run, B5 → done with the tok/s headline. Both flips verified by fetching the box's /hip endpoint, which serves the file (job hip-b5-phases-done output quotes the B5 entry verbatim).

## Item 1 — lib path-selection fix (thin-M → B1 GEMM)
libb8x2_b5 = B4's libb8x2_b4 source + exactly four asserted patches (each pattern matched exactly once; patch log in the job output):
1. a `b8x2_b1_hits()` counter export (dispatch proof);
2. `thin_m = (M <= 256) && (N > 1)` defined beside `sdwa_cell`, and the activation-quantize pre-branch guarded with `!thin_m`;
3. the SDWA dispatch guarded with `!thin_m` — **the thin-M rule supersedes B4's SDWA dispatch at its only cell (256,256)**, because B4's kernel-side landscape measured b1_gemm faster there too (2,566 vs asm-SDWA 2,030 GFLOPS; the fix's stated basis is b1 vs the tiled route, 2,566 vs 704 = 3.6×);
4. a new dispatch branch: thin-M cells call `gemm_b8x2_q81` (the B1 GEMM) before the GEMV/tiled/fallback branches.
Nothing else changed. Build: hipcc -O3, multi-arch (gfx1010+gfx1201) per the B2 workaround; the gfx1201 image is never launched or measured.

**Grade (FP64 kernel anchor, numpy float64 from the packed bytes — the B3/B4 grade.py pattern; bar rel < 1e-3): all 12 cells PASS**, rel 7.5e-08 … 4.3e-07 (q17 7.6e-08/2.9e-07/3.3e-07; k17 8.0e-08/2.3e-07/3.1e-07; gate17 1.1e-07/1.9e-07/2.0e-07; down17 7.5e-08/3.2e-07/4.3e-07 for N = 1/64/256).
**No-other-cell-changed proof:** b5-vs-b4 output diff is exactly 0.000 at 11 of 12 cells; at the one rerouted cell (k17 N=256) it is 1.43e-06 max-abs — kernel-error scale, the same magnitude B4 recorded at its own swapped cell. Dispatch proof from the grade run: `b8x2_b1_hits` incremented exactly at k17 N=64 (1) and k17 N=256 (2 cumulative) and at no other cell; `b8x2_sdwa_hits` stayed 0 through the whole B5 grade (the SDWA path no longer fires anywhere).
**Bench (B4 protocol exactly: alternating bench processes b4-lib/b5-lib ×3, hipEvent, per-call work included — activation quantize + matmul + output transpose; median of process medians):**

| cell | b4 lib (ms) | b5 lib (ms) | ratio b5 vs b4 |
|---|---|---|---|
| **k17 N=256 (rerouted)** | **0.2075** | **0.1714** | **1.211× faster** |
| k17 N=64 | 0.0748 | 0.0746 | 1.003 |
| q17 N=1 / 64 / 256 | 0.0302 / 0.2448 / 0.7131 | 0.0302 / 0.2445 / 0.7192 | 1.000 / 1.001 / 0.992 |
| k17 N=1 | 0.0200 | 0.0200 | 1.000 |
| gate17 N=1 / 64 / 256 | 0.0889 / 1.1986 / 2.8167 | 0.0887 / 1.1896 / 2.8166 | 1.002 / 1.008 / 1.000 |
| down17 N=1 / 64 / 256 | 0.0876 / 1.4157 / 3.4459 | 0.0886 / 1.4428 / 3.4344 | 0.989 / 0.981 / 1.003 |

Every unaffected cell is a 0.981–1.008× control — no other cell changed. Against B3's tiled route at the same cell (0.4705 ms), the B5 lib is 2.74× faster at k17 N=256. (k17 N=64 routes to the B1 GEMM in both libs — new branch in b5, fallback in b4 — same kernel, 1.003×, as expected.) Clock series for this job was idle-dominated (compiles; n=168, max 2010 MHz, frac ≥2000 MHz = 0.27) — stated as measured; the e2e job below carries this phase's dense under-load series.

## Item 2 prep — full-model extraction + the carrier-in-torch configuration
**Extraction (job hip-b5-extract2, system python3):** all 253 linears of the pristine small bed (Qwen2.5-3B-Instruct at /mnt/nvme-stage/auth-models/; config verified in recon: hidden 2048, 36 layers, 16 q-heads, 2 kv-heads, head_dim 128, intermediate 11008, vocab 151,936, tie_word_embeddings=true, rope_theta 1e6, rms_norm_eps 1e-6, source dtype BF16) — embed_tokens + 36 layers × {q,k,v,o,gate,up,down} — written to ~/hip-kernel/b5/weights/ as authkit B8-X2 packed bins (verbatim authkit encoder math; per-tensor source sha256[:16] and encode rel-RMS in manifest.json) plus fp16 carrier images (fp32 cast of the BF16 source, then fp16). **Packed total 3,278,553,088 B. Encode rel-RMS: embed 5.39e-03; worst tensor 9.50e-03 (L1_down)** — the format's authenticated damage scale (authkit's published B8-X2 GEMM-error scale is 7.46e-03). Norms and attn biases saved as fp32 in small.npz.
**Carrier in the torch process — B3's wall, solved by configuration (job hip-b5-carrierprobe):** the e2e processes launch with `LD_PRELOAD=/home/user/rocblas-gfx1010-install/lib/librocblas.so`, resolving the process's rocBLAS to our from-source build before torch loads anything. Probe evidence: /proc/self/maps inside the torch process lists exactly one rocBLAS — `/home/user/rocblas-gfx1010-install/lib/librocblas.so.5.10` (stock hipblas/hipblaslt remain, dispatching to it); a tiny carrier_linear in-process PASSes (rel 2.0e-04 vs FP64 anchor) and b8x2_linear PASSes (5.1e-08). This differs from B3's in-torch attempt precisely in that the stock library never loads; the rocBLAS servicing the carrier is the same from-source build that services the standalone-harness carrier in B1–B4. Both routes run under this identical process configuration.

## Item 2 — end-to-end generation: scope, exactly
The loop (~/hip-kernel/b5/gen_loop.py, T1 torch) is a hand-written greedy decoder for the bed model. **Inside the measurement:**
- **Every linear layer runs through the route's backend**: all 252 projection linears (36 layers × q,k,v,o,gate,up,down) and the tied lm_head. Ours: `b8x2_linear` from libb8x2_b5 on the B8-X2 packed weights (the op q8_1-quantizes activations internally per call — the format's specified compute, graded in B3/B4/B5-item-1). Carrier: `carrier_linear` (hipblasGemmEx, from-source rocBLAS) on the fp16 weight images.
- **Attention (scores, causal mask, softmax, weighted V sum), RoPE (rotate-half, θ=1e6), RMSNorms, SiLU·up, residual adds, embedding lookup, and argmax run in torch fp32 on the GPU** — elementwise/reduction ops only; no torch BLAS op is called anywhere in the loop. KV cache is fp32 on GPU. Attn q/k/v biases are added in torch fp32 after the backend call (the op is bias-free).
- **Embedding lookup** gathers from a one-time dequantized fp16 copy of the packed embedding (ours, via the lib's own `b8x2_dequantize`) / the fp16 tensor (carrier). The lm_head runs through the backend on the (packed / fp16) tied embedding — it is not part of the lookup copy.
- Activations are fp32 end to end. No BOS is prepended (the Qwen2 tokenizer adds none). Generation is fixed-length: 64 tokens per run (1 from the prefill pass + 63 timed decode steps); EOS (151645) does not stop the clock — and never occurred in any run (eos=[] everywhere).
- Prompts are tokenized by a pure-python byte-level BPE built from the model's own vocab.json + merges.txt (GPT-4-style pretokenizer regex); both prompts are plain ASCII prose (no contractions/unicode/newlines), and encode→decode round-trip equality was asserted in-job. Prompt 0: "The capital of France is" (5 tokens, ids [785, 6722, 315, 9625, 374]). Prompt 1: "In a small village by the sea, an old lighthouse keeper named Tomas spent every morning checking the light, polishing the great lens, and writing the weather in a leather notebook that he kept beside the door." (42 tokens).
- Timing: host perf_counter with CUDA synchronization at the boundaries. Prefill time = the full batched prompt pass including final norm + lm_head + first-token argmax (median of 3 repeats). Decode rate = 63 single-token steps timed individually (each step: full 36-layer forward + lm_head + argmax, synchronized per step), reported as 63 / Σt and as median per-token time. Weight loading and one-time setup are excluded (untimed, before all timing). Each bench run is a fresh process; 3 interleaved rounds alternate route order; every route/prompt cell therefore has 6 decode measurements. Greedy determinism was asserted in-process: two full 64-token generations per process produced identical sequences.
- The loop is a measurement harness, not a tuned runtime: 253 sequential ctypes calls plus torch elementwise ops per token carry real launch overhead (see the bandwidth note in §5). The comparison is route-vs-route inside identical loop code; only the linear backend and the weight image differ.

**Sanity anchor (job hip-b5-e2e3):** a numpy **FP64** reference forward (same math, weights streamed from the original safetensors BF16→fp64, nothing retained across layers) ran prefill + 8 greedy steps per prompt. **Both GPU routes match the FP64 reference's argmax on 8/8 steps for both prompts (16/16 per route; first_diff_step=None everywhere)**, and the two routes' full 64-token sequences agree with each other on every token compared (first 20 printed identical; the in-process repeat assert also passed). Decoded, prompt 0 + the first 20 generated tokens (identical on both routes) reads: *"The capital of France is Paris. Paris is located in the north of France. The Eiffel Tower is located in Paris"* — fluent, factual, exactly what this model greedily says.

## Results — end-to-end tok/s (job hip-b5-e2e3, same session, interleaved)
Decode (median of 6 runs; per-run values in the job output, spread ≤ ±1.5%):

| prompt | ours (B8-X2 op) | carrier (FP16) | ratio |
|---|---|---|---|
| p0 (5 tokens) | **46.41 tok/s** (21.5 ms/tok) | **4.01 tok/s** (249 ms/tok) | **11.58×** |
| p1 (42 tokens) | **45.97 tok/s** (21.8 ms/tok) | **4.00 tok/s** (248 ms/tok) | **11.48×** |

Prefill (median of 3 repeats per process, median across processes; includes first-token logits):

| prompt | ours | carrier | time ratio (carrier ÷ ours) |
|---|---|---|---|
| p0 (5 tokens) | 52.2 ms → 95.7 prompt-tok/s | 254.8 ms → 19.6 prompt-tok/s | 4.88× |
| p1 (42 tokens) | 142.9 ms → 293.9 prompt-tok/s | 274.7 ms → 152.9 prompt-tok/s | 1.92× |

**Clocks (sysfs sampler, whole e2e job): n=4,893 samples, median 1,955 MHz, max 2,010 MHz, 46% of samples ≥2,000 MHz** — the series spans the CPU-reference phase (GPU idle at 800 MHz) as well as the GPU benches; load samples sit at 2,010 MHz, consistent with every prior phase.
**Network watch (model-running job rule):** `ss -tp state established` sampled every 5 s through the whole job against a baseline taken at job start (baseline: empty). **Zero NEW non-loopback established connections appeared during the job.** All model files are local; HF_HUB_OFFLINE=1 was set for the loop processes.

## What the numbers mean, honestly
- Decode is the generation regime the goal was built for, and the win is an order of magnitude: **~46 tok/s vs ~4 tok/s, 11.5×**, because the carrier pays an fp16 expansion of 6.16 GB of weights plus GEMM-shaped launches at N=1 for every one of the 253 linears, while the op streams 3.28 GB of packed weights straight from DRAM. Effective packed-weight bandwidth through the whole loop is ~152 GB/s (3.28 GB × 46 tok/s) — below the op-level GEMV's ~280–320 GB/s, the difference being per-token launch overhead across 253 ctypes calls, the fp32 attention/elementwise work, and per-step synchronization in this harness. A fused runtime would narrow that gap; the ratio against the identically-harnessed carrier is the measured fact.
- The absolute tok/s figures belong to this harness on this card — they are not a claim about any production runtime, and the carrier figure is likewise the B1–B4 carrier route (our from-source rocBLAS FP16 path) inside the same harness, not stock ROCm (which scores zero on this card — it cannot run the model at all).
- Prefill wins too (1.9–4.9× by time) but by less, as expected: at N=42 the carrier's GEMMs are less misshapen, and our prefill goes through the B1-GEMM-class paths.
- Correctness of the whole pipeline is anchored three ways: the op graded at kernel-error scale against FP64 anchors at every phase (B5 item 1: all 12 cells PASS); the FP64 reference forward agreeing 16/16 on greedy argmaxes per route; and the decoded output being the model's known fluent continuation.

## Incidents (all in the job outputs, all mine or environmental — none touched a measurement)
1. hip-b5-libfix first build failed: `fatal error: 'sdwa_ok.h' file not found` — the B4 source's include lives in the b4op dir; fixed by copying the header into the b5 dir; rebuild clean (job hip-b5-libfix2).
2. hip-b5-extract (first submission) died at `import numpy` — the agent's job interpreter has no numpy (the known B3 quirk); restructured as a wrapper running the impl under /usr/bin/python3 (hip-b5-extract2). The successful extract's impl then tripped a cosmetic NameError on its final `du` print (subprocess not imported in the impl) — after manifest.json and small.npz were written; no data affected.
3. hip-b5-e2e attempt 1: both routes crashed in attention with a broadcast error ("size of tensor a (5) must match size of tensor b (2)") — my attend() forgot to permute the grouped q heads before broadcasting; the CPU reference had the mirror-image mask-indexing bug. Both fixed before any number was produced.
4. hip-b5-e2e2 was **killed by systemd-oomd at ~47 s** (journal: "systemd-oomd killed 4 process(es) in this unit") — my first FP64 reference retained all 36 layers' fp64 weights (~25 GB). Diagnosed via job hip-b5-diag; the reference was rewritten to stream each layer per use and drop it (peak ~4 GB) and ran clean in hip-b5-e2e3. Same oomd failure class the campaign hit twice; the agent itself was unaffected.
5. The first e2e attempt's network watch flagged one established connection whose process was a system python3 — the watch could not attribute it (baseline-less sampling); the rerun's baseline-diff design showed an empty baseline and zero new connections, and the flagged entry did not recur.

## NOT RUN in B5
- The big bed (Qwen3-4B-Instruct-2507) end-to-end — the goal's target model class is the small bed; nothing about the 4B is claimed.
- Any llama.cpp / production-runtime integration of the op (the goal's integration route was the T1 torch op, per Phase A; a ggml backend is a different build).
- A tiled/pipelined SDWA GEMM (B4's named unbuilt road); GEMV beyond v4_ldg (~400 GB/s remains unreached — best 320 GB/s bare-kernel, B2/B4).
- Prompt lengths beyond 5/42 tokens, batch generation, sampling (temperature/top-p) decoding — greedy only, as specified.
- Any 9070 measurement; Q-tip untouched throughout.

## GEMM summary across the goal (B1–B5, all same-session interleaved vs the FP16-carrier route, FP64-anchored)
- **B1:** kernel v1 — GEMM 3,413 / 2,234 GFLOPS @1024³/4096³ vs carrier 4,793 / 5,020 (untiled, below carrier); GEMV 293.5 GB/s = 19.4× carrier at N=1.
- **B2:** LDS-tiled GEMM — 3,867 @1024³ (0.77×), 4,979 @4096³ (0.985×, tie); GEMV 319 GB/s best (v4_ldg). dot4 proven to return zeros on this silicon/stack; closed.
- **B3:** op level on real layer-17 weights — decode N=1: 6.41–19.86× vs carrier; N=64: 1.32–2.15×; N=256: 0.59–1.07× (shape-dependent).
- **B4:** SDWA sign-correction proven exact on silicon (block probe bad=0 / 1M+ cases); asm GEMM graded at kernel-error scale at all shapes, wins only at k17; op-level swap at k17 N=256: 2.21× at that cell, all other cells unchanged; GEMV v5 combo no gain (320 GB/s stands).
- **B5:** thin-M routing fix — k17 N=256 a further 1.211× over the B4 lib (2.74× over B3's route), all other cells bit-identical or unchanged; then end-to-end: **decode 11.5×, prefill 1.9–4.9×** vs the carrier route on the full model.

## Verdict against the goal's success bar
The goal asked for "a measured, same-session tokens/sec and GEMM improvement over the FP16-carrier route, big enough to make a stranger say holy fuck — reported honestly." Measured, same-session, FP64-anchored: **decode 46.4 vs 4.0 tok/s (11.6×) and 46.0 vs 4.0 (11.5×) on the two prompts; prefill up to 4.9×; op-level GEMM/GEMV wins from 1.2× at the weakest fixed cell to 19.9× at decode shapes — on a card where stock ROCm scores exactly zero.** Against the honest tiers stated before the build (bandwidth ceiling ~1.9× generation, realistic 1.3–1.6×): the decode result **beats the stated ceiling by ~6×**, because the tier model assumed the carrier route would run decode at GEMM efficiency — in a real loop it cannot (253 misshapen N=1 GEMM launches on expanded fp16 weights), while the packed op's cost is one DRAM stream of 8.5-bit weights. The 1.3–1.6× tier does describe the large-batch GEMM regime honestly (B3/B4: parity to ~2×). Bottom line: the stranger test is met on the decode numbers, with the harness caveat printed in the same breath — this is a hand-written torch loop, not a tuned runtime, and both sides of the ratio were measured inside it.
