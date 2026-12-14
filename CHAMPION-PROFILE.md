# Profiling the champion: where a decode token actually goes

*Measured Dec 14, 2026, on one machine. Hardware: RX 9070 XT (gfx1201,
16 GB) alone, Ryzen 9 9900X3D. ROCm 7.2.4, llama.cpp @ f7c9e79. One-shot
llama-bench / llama-cli runs; no server was started, nothing was left
running.*

## The configuration being profiled

Our standing best Qwen4-35B-A3B configuration ("the champion"): the
stock UD Q4_K_M build on the 9070 XT alone, `-ngl 99`,
`--n-cpu-moe 20` (20 of the MoE layers' experts computed on the CPU),
`-c 131072`, KV cache q8_0, with the corrected hipBLASLt pick tables
and `TENSILE_AUTO_GSU_ALGO=1` in the launch environment. Warm,
same-session, three interleaved repeats: **tg128 ≈ 48.6 t/s — 20.6 ms
per decode token** (inside the campaign band of ~44–48 t/s; session
noise of ±10% is real on this box and is carried into the ranges
below).

## Method

Two independent attribution methods, plus supporting measures:

1. **Differential `--n-cpu-moe` variation.** Same binary, model, and
   session; only the number of CPU-MoE layers varies. Per-token time
   grows linearly in that count; the slope is the marginal wall-clock
   cost of one CPU-MoE layer, ×20 = the CPU expert compute sitting on
   the champion's critical path. Slopes by session: ~0.20 ms/layer
   (cold), ~0.30 and ~0.14 (warm) → pooled ≈ 0.2 ms/layer.
2. **rocprofv3 kernel + copy trace** of a tg128 champion run: GPU
   kernel durations summed over the run, divided by tokens traced
   (129). This measures GPU-busy time directly, independent of
   method 1.
3. Supporting: per-thread CPU accounting during steady-state decode
   (~214 thread-ms of total CPU work per token — an upper bound that
   includes work running parallel to the GPU, not the split figure).
   `perf` was attempted and is blocked on this box
   (perf_event_paranoid=4); recorded, not worked around silently.

## The split (per decode token, 20.6 ms)

| Bucket | ms/token | Share |
|---|---|---|
| CPU MoE expert compute (critical-path share, method 1) | ≈ 4.1 (range 3–6) | **≈ 20%** (range ~15–29%) |
| GPU compute (rocprof kernel-busy, method 2) | ≈ 10.4 | ≈ 50% |
| Transfer / sync / other (remainder) | ≈ 6.1 | ≈ 30% |

The transfer bucket deserves an honest note: the genuinely per-token
memory copies are tiny (~0.25 ms/token — about 20 small copies per
token, one per CPU-MoE layer). The rest of the bucket is launch, sync,
and the serial joints between the two pipelines. About a third of
every token is neither device computing — it is the cost of running
two pipelines in lockstep.

## What this prices

**About a fifth of each token is CPU expert compute on the critical
path. That ~20% is the maximum theoretical prize for moving experts
into a second card's VRAM, before pull costs** (range ~15–29% across
sessions). Even a perfect, zero-cost move of every CPU expert into
VRAM could make this configuration at most ~1.25× faster — and any
real move pays transfer/pull costs out of that fifth. (Our rocSHMEM
latency record prices those pulls on this rig: host-API put ~6 µs at
4 KB, ~13 µs at 16 KB, ~1.27 GB/s ceiling; the device-API path runs
0.02–0.03 GB/s.) The forecast for any VRAM-tier placement scheme on
this configuration therefore caps out near +25% decode speed, and
only if the pulls stay off the critical path.

## What this split does not include

- **Prompt processing** — this is a decode profile. (The champion's
  pp512 measured 1,130–1,200 t/s warm in earlier records; its split
  was not profiled here.)
- Long-context decode with a full 128K KV — benches ran at bench
  depth, the cli at `-c 131072` with a short prompt. Attention cost
  at a genuinely full context is not in these numbers.
- Any 5700 XT participation: none. Sampling cost sits inside the
  transfer/sync/other bucket, not separated.

Network watch: every run sampled established TCP connections for its
whole duration — zero non-loopback destinations.
