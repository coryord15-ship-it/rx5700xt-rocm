# HIP kernel goal — Phase A inspection findings
Written Dec 13, 2026, ~8:45 PM EST, from box jobs hip-a1/a2/a3-inspect (Linux Joe Link agent)
plus the verified Dec 9–12 record. Kernel-writing starts only after this file (per GOAL.md).

## Inspection 5 (done first — it shapes the tuning loop): profiler reality on gfx1010 / ROCm 7.2.4
- rocprof v1: **kernel trace WORKS** (results.csv carries per-dispatch DurationNs, LDS, VGPR/SGPR, wave_size=32). **PMC metrics DO NOT**: v1 prints "rocprof(v1) is not supported on this device. Recommended use: rocprofv2" and collects **0 metrics**.
- rocprofv3: **kernel-trace WORKS** with correct syntax (`rocprofv3 --kernel-trace -d <dir> -f csv -- ./app`), CSV produced on gfx1010.
- rocprofv2 --pmc: invocation printed usage text (wrong args on our side) — inconclusive, not retried; v1's explicit "not supported" is the governing evidence.
- **Verdict: timing-harness-first.** All speed claims come from in-harness hipEvent timing (median of interleaved runs, clocks logged). rocprofv3 kernel-trace is the dispatch-duration cross-check. Hardware counters are treated as unavailable on this card/stack unless a later test proves otherwise.
- Canary facts: 5700 XT is **HIP ordinal 1** (HIP_VISIBLE_DEVICES=1; in-kernel name assert required — an ordinal-0 run segfaulted the trivial canary, so never run unguarded). Arch string `gfx1010:xnack-`. hipcc = ROCm 7.2.53211, clang 22.0.0git (roc-7.2.4).

## Inspection 2: ggml's Q8_0 HIP vecdot (llama.cpp @ f7c9e79, box clone ~/src/llama.cpp)
- Layout (ggml-common.h:253–256): `block_q8_0 { ggml_half d; int8_t qs[QK8_0=32]; }` — **34 bytes, scale FIRST, static_assert zero padding**. Byte-identical structure to B8-X2 (32 int8 + one FP16 scale, 8.5 bits/weight).
- vecdot (ggml-cuda/vecdotq.cuh): weights are consumed as **Q8_0 × Q8_1**: activations are quantized per-32-block to Q8_1 first (separate quantize pass), then `vec_dot_q8_0_q8_1_impl`: `sumi += ggml_cuda_dp4a(v[i], u[i], sumi)` over the block's int32-packed quants, result `= d8_0 * d8_1 * (float)sumi`. **The scale multiply happens ONCE per 32-weight block, after the integer dot** — dequantization inside the matmul costs one FP multiply per block, not per element.
- GEMM path (mmq.cuh): Q8_0 gets a dedicated SRAM tile layout (`GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0`) **with padding** (static_assert on stride, "Wrong padding") — i.e., ggml keeps global memory packed at 34 B but **repacks into padded LDS tiles** for the tiled GEMM. Two consumption patterns, one storage format.
- dp4a availability: ggml gates dp4a at VEGA20+ for AMD (common.cuh); RDNA keeps the integer dot path. Our own INT8 library file measured it directly on this card (below), so availability is proven, not inferred.

## Inspection 1: our HIP back catalog — the paid gfx1010 lessons
Sources: box `~/custom-gemm-catalog/sgemm-catalog.json` + capstone bins (~/capstone), the Dec 10 L4 job chain (~/joe-link/jobs/20261210-*: gemmv2→v24, step14–78, capstone fullverify), Dec 9 library files #1–4, T1 record (all in the rx5700xt-rocm publication + MEMORY).
1. **Integer dot is the fast lane.** INT8 weight path (library #1): bit-exact at 5.18–5.30 TOPS vs the FP16 path's 3.99–4.10 ceiling; capability campaign: int8 4.53 TF vs FP16 2.87 TF on the shipping route. B8-X2's arithmetic (dp4a/SDOT-class) plays to the card's strength.
2. **The SGEMM climb's winning shape: w128k24padA** — 128-wide output tile per wavefront group, K-tile 24, **A padded**; peak 6,007 GFLOPS @9216 (~62% of the 9.75 TF FP32 peak), capstone fully verified (84.9M elements vs 9070 + FP64 anchor, 0 bad). Padding A bought more than any arithmetic trick in the chain (padisol/padamap steps exist precisely to prove it).
3. **float4 vectorized loads** were a named step up (gemmv4-float4); **double buffering** another (gemmv10). Long-timing methodology (gemmv5-longtiming) preceded the claims — the ancestor of the interleaved-A/B law.
4. **Wavefront = 32** (RDNA1), confirmed live in the rocprof canary CSV (wave_size 32). All tiling math is wave32; no wave64 assumptions anywhere (the MOAT lesson from the other direction).
5. **Fused INT4 GEMM (library #4) and fused attention (library #3)** proved fused dequant-in-kernel and fused-softmax patterns compile and grade exact on this card; the BF16 shim (library #2) proved the emulation-cost accounting method.
6. **T1 (torch custom op)**: our w128k24padA GEMM registered as a torch op, nn.Linear verified exact on the 5700 (3,390 GFLOPS @1024 / 5,721 @4096). The integration mechanics are proven and recorded — no research needed when we integrate.
7. **The card never grades its own homework** was born here: capstone answers came from the 9070 + FP64 anchor. Carried into this goal's grading law unchanged.

## Inspection 3: the 34-byte problem — layout decision
B8-X2 block = 2 B FP16 scale + 32 B int8 = 34 B. Options weighed:
- **(a) Packed AoS, 34 B, scale-first (ggml-identical).** Quant loads are int32s at a 2-mod-4 offset (unaligned); on gfx1010 these cost extra transactions if done naively, but the block's 8 int32 words can be loaded as two 16 B vectors from the block base −2 B with a funnel shift, or byte-loaded and packed by the compiler — ggml ships exactly this and it runs on this card today. Storage keeps the full 8.5 bits/weight (the format's reason to exist). For tiled GEMM, repack into padded LDS tiles at load time (ggml MMQ pattern; our padA lesson says the repack pays).
- **(b) Split planes (scales array + quants array).** Quant loads perfectly aligned and float4-friendly; but it forks the byte format away from the authenticated record's layout and from every Q8_0 tool in the ecosystem, and the values in the campaign files are blocked-layout. Rejected for v1; remains legal as a *load-time* transform inside the kernel (repack), not a storage change.
- **(c) Padded AoS (36/40 B blocks).** Perfect alignment, but burns 6–15% of the bandwidth the format exists to save, on every read, forever. Rejected for storage; padding belongs in LDS tiles only.
- **DECISION: (a) packed 34 B AoS, scale-first, ggml-identical storage.** v1 loads via int32 words with the −2 B vector trick where profitable; GEMM path repacks to padded LDS tiles. Test tensors are produced by authkit's own B8-X2 encoder (the exam's quantizer), so values are the campaign's values; only the kernel is new.

## Inspection 4: integration route — decision
- **v1: standalone HIP harness** (own binary, hipEvent timing, FP64-anchor grading) — fastest path to a graded number, zero framework risk.
- **Integration milestone: the T1 route** — register the finished kernel as a torch custom op, exactly as w128k24padA was (mechanics proven Dec 10). That is what "callable" means for this goal.
- **Deferred:** hipBLASLt solution registration (Tensile plumbing; buys nothing until the kernel beats the carrier inside a real runtime) and ggml backend op (llama.cpp route; the natural follow-on goal once torch-side is proven).
- "Done" for this goal = standalone kernel graded + torch-op demo on campaign-format weights, interleaved A/B vs the FP16-carrier route in the same session.

## Environment facts locked for Phase B
- 5700 = HIP ordinal 1, always pinned + name-asserted. power/control set to `on` on both 5700 PCI functions (0x731f VGA + 0xab38 audio) at every job start (A1/A2 executed the set; each B job re-verifies and prints).
- VRAM baselines (from MEMORY, re-verified per job): GPU0 427,954,176 / GPU1 11,681,792 / GPU2 58,064,896 B.
- NEVER HSA_OVERRIDE_GFX_VERSION on the 5700. TENSILE_AUTO_GSU_ALGO=1 set for any 9070 grading run (Dec 13 rule).
