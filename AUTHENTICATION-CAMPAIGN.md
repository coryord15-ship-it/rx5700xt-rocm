# The Authentication Campaign — invented data formats, graded end-to-end in real models

**Ran December 12–13, 2026.** Full record: campaign Drops 0–20 (coordinator's stage file).
Headline-results version (gist): https://gist.github.com/coryord15-ship-it/9aa9ef0b2e5a928386d7c6ea6156c31c
Hardware: RX 9070 XT (gfx1201, 16 GB), RX 5700 XT (gfx1010, 8 GB), Ryzen 9 9900X3D CPU, Radeon iGPU (gfx1036, spill partner only). ROCm 7.2.4, Ubuntu 24.04.5.

## What this was

Our grading ladder is Found → Verified → **Authenticated**. The capability campaign that preceded this one *verified* 52 data types on silicon against an FP64 anchor (260/260 cells) — but GEMM error is not model quality. This campaign ran the top rung: eight candidate formats were applied to real models' weights and the damaged models were scored against their own unquantized baselines, end-to-end, live. Only the Authenticated rung can award a Final (F-grade) code to a house type.

The eight candidates: **f16_e4m11**, **blk_int8el_b16**, **B8-X2**, **B8-X1**, **blk_f8_e4m3_b32** (the 8-bit class), and **blk_int4el_b16**, **B4-X1**, **F4-X1** (the 4-bit class). B8-X1, B8-X2, B4-X1, F4-X1 are house types invented in the earlier discovery campaign.

## The exam (protocol pinned before any run — Drop 0)

- **Damage:** every projection matrix of the bed model (252 matrices per Phase 1 bed) is replaced by its quantize→dequantize image under the candidate format, computed once per candidate per bed (fp64 math, stored fp32). Embeddings/lm_head, norms, and biases stay baseline. The quantizer was implemented fresh from the house-type spec definitions and had to pass a validation fingerprint against the capability campaign's published candidate ordering before any verdict could rest on it.
- **Perplexity:** a pinned 3,396-word corpus (sha256 `85d47e97dbffd26265daaf3d5e3d25c2b8bd2f70cd66074d286a4c2a1b8cbc63`), scored as mean token NLL over non-overlapping 512-token chunks — 4,700 tokens per Phase 1 run.
- **Generation battery:** 8 fixed prompts, greedy decoding, 48 new tokens; agreement = mean per-token match with the baseline's generations.
- **Tolerance (pre-registered):** AUTHENTICATED iff **ΔPPL ≤ +5% AND agreement ≥ 0.50** against the same device×bed's own baseline. Both criteria — the big-bed blocks proved why (see blk_int4el_b16 below).
- **Phase 1 no-spill rule:** the bed sits fully resident on the device under measurement, verified from recorded peak-VRAM readings every run. The iGPU and the cpu+igpu combo were EXEMPT-BY-RULING from Phase 1 (the owner's ruling, recorded, never counted as absent or failed).

## Phase 1 — per-device live authentication

Beds: small = Qwen2.5-3B-Instruct fp16 (6.18 GB); big = Qwen3-4B-Instruct-2507 fp16 (~8.0 GB). Carriers: fp16 on both GPUs, fp32 on CPU. Residency peaks: 9070-small 7,406,465,024 B; 5700-small 7,406,483,456 B of 8,573,157,376 B; 9070-big 9,222,525,952 B of 17,095,983,104 B — fully resident, zero spill, every run.

### blk-9070-small — baseline PPL 16.9164

| candidate | PPL | ΔPPL | agreement | verdict |
|---|---|---|---|---|
| f16_e4m11 | 16.9140 | −0.01% | 1.000 | **AUTHENTICATED** |
| blk_int8el_b16_fp16 | 16.8837 | −0.19% | 0.953 | **AUTHENTICATED** |
| B8-X2 | 16.9843 | +0.40% | 0.935 | **AUTHENTICATED** |
| B8-X1 | 16.8456 | −0.42% | 0.790 | **AUTHENTICATED** |
| blk_f8_e4m3_b32_fp16 | 16.7415 | −1.03% | 0.746 | **AUTHENTICATED** |
| blk_int4el_b16_fp16 | 17.8075 | +5.27% | 0.110 | **FAILED** (both criteria) |
| B4-X1 | 18.2135 | +7.67% | 0.214 | **FAILED** (both criteria) |
| F4-X1 | 9,664,447.9 | +57,130,687% | 0.000 | **FAILED** (total collapse) |

### blk-5700-small — baseline PPL 16.9186

| candidate | PPL | ΔPPL | agreement | verdict |
|---|---|---|---|---|
| f16_e4m11 | 16.9172 | −0.01% | 1.000 | **AUTHENTICATED** |
| blk_int8el_b16_fp16 | 16.8906 | −0.17% | 0.956 | **AUTHENTICATED** |
| B8-X2 | 16.9783 | +0.35% | 0.883 | **AUTHENTICATED** |
| B8-X1 | 16.8395 | −0.47% | 0.834 | **AUTHENTICATED** |
| blk_f8_e4m3_b32_fp16 | 16.7448 | −1.03% | 0.746 | **AUTHENTICATED** |
| blk_int4el_b16_fp16 | 17.8100 | +5.27% | 0.116 | **FAILED** (both criteria) |
| B4-X1 | 18.2116 | +7.64% | 0.215 | **FAILED** (both criteria) |
| F4-X1 | 9,664,570.3 | +57,123,956% | 0.000 | **FAILED** (total collapse) |

The 5700 XT block ran on December's from-source torch 2.9.1 (gfx1010) with the from-source rocBLAS install — the road stock ROCm doesn't ship for this card.

### blk-cpu-small — baseline PPL 16.9205

| candidate | PPL | ΔPPL | agreement | verdict |
|---|---|---|---|---|
| f16_e4m11 | 16.9211 | +0.00% | 1.000 | **AUTHENTICATED** |
| blk_int8el_b16_fp16 | 16.8850 | −0.21% | 1.000 | **AUTHENTICATED** |
| B8-X2 | 16.9763 | +0.33% | 0.807 | **AUTHENTICATED** |
| B8-X1 | 16.8407 | −0.47% | 0.834 | **AUTHENTICATED** |
| blk_f8_e4m3_b32_fp16 | 16.7422 | −1.05% | 0.751 | **AUTHENTICATED** |
| blk_int4el_b16_fp16 | 17.8148 | +5.29% | 0.110 | **FAILED** (both criteria) |
| B4-X1 | 18.2020 | +7.57% | 0.220 | **FAILED** (both criteria) |
| F4-X1 | 9,619,904.2 | +56,853,381% | 0.000 | **FAILED** (total collapse) |

### blk-9070-big — baseline PPL 14.3083

| candidate | PPL | ΔPPL | agreement | verdict |
|---|---|---|---|---|
| f16_e4m11 | 14.3105 | +0.02% | 1.000 | **AUTHENTICATED** |
| blk_int8el_b16_fp16 | 14.3122 | +0.03% | 0.768 | **AUTHENTICATED** |
| B8-X2 (B8-F2) | 14.3144 | +0.04% | 0.805 | **AUTHENTICATED** |
| B8-X1 (B8-F1) | 14.3330 | +0.17% | 0.771 | **AUTHENTICATED** |
| blk_f8_e4m3_b32_fp16 | 14.3452 | +0.26% | 0.646 | **AUTHENTICATED** |
| blk_int4el_b16_fp16 | 14.9554 | +4.52% | 0.359 | **FAILED** (agreement criterion only) |
| B4-X1 | 15.3949 | +7.59% | 0.419 | **FAILED** (both criteria) |
| F4-X1 | 1,820,029.7 | +12,720,005% | 0.031 | **FAILED** (total collapse) |

### blk-cpu-big — baseline PPL 14.3113

| candidate | PPL | ΔPPL | agreement | verdict |
|---|---|---|---|---|
| f16_e4m11 | 14.3112 | −0.00% | 1.000 | **AUTHENTICATED** |
| blk_int8el_b16_fp16 | 14.3123 | +0.01% | 0.857 | **AUTHENTICATED** |
| B8-X2 (B8-F2) | 14.3153 | +0.03% | 0.711 | **AUTHENTICATED** |
| B8-X1 (B8-F1) | 14.3344 | +0.16% | 0.771 | **AUTHENTICATED** |
| blk_f8_e4m3_b32_fp16 | 14.3458 | +0.24% | 0.691 | **AUTHENTICATED** |
| blk_int4el_b16_fp16 | 14.9544 | +4.49% | 0.359 | **FAILED** (agreement criterion only) |
| B4-X1 | 15.3982 | +7.59% | 0.419 | **FAILED** (both criteria) |
| F4-X1 | 1,803,795.3 | +12,603,930% | 0.031 | **FAILED** (total collapse) |

**The verdict pattern is identical on all five blocks.** The whole 8-bit class authenticated everywhere; the 4-bit class failed everywhere. Two findings worth naming:

- **f16_e4m11 posted agreement 1.000 on all five blocks** — its damaged generations matched the baselines' token for token everywhere it ran.
- **The two-criterion exam earned its keep on the big beds:** blk_int4el_b16's perplexity damage there (+4.49…+4.52%) slips *under* the +5% PPL bar, and the agreement criterion alone catches it (0.359 < 0.50). Perplexity alone would have authenticated a format whose generations diverge from baseline almost two times in three.
- Cross-device law, holding at the live level: a format's damage is a property of the format, not the device — the three small-bed baselines (16.9164 / 16.9186 / 16.9205) and every candidate's ΔPPL agree to within corpus noise across an fp16 GPU carrier, a hand-built gfx1010 stack, and an fp32 CPU carrier. Small negative ΔPPL values are corpus noise at 4,700 tokens, reported as measured.

## F-grades (Final codes)

Rule (pinned in Drop 0): a house type earns its F code iff AUTHENTICATED on **both** discrete GPUs on the shared small bed.

- **B8-X1 → B8-F1**, `real_world_tested: true`
- **B8-X2 → B8-F2**, `real_world_tested: true`

Basis: both authenticated on the 9070 XT small bed (B8-X1 Δ −0.42%, agr 0.790; B8-X2 Δ +0.40%, agr 0.935) and on the 5700 XT small bed (B8-X1 Δ −0.47%, agr 0.834; B8-X2 Δ +0.35%, agr 0.883) — and on every other block besides. B4-X1 and F4-X1 failed on both GPUs and earn no F code; their X codes stand as the record of what was tested. The other authenticated formats are not house types and take no grade.

## Phase 2 — Qwen4-35B-A3B spillover

No candidate format had ever been probed spilled before this campaign. The pipeline: the stock Qwen4-35B-A3B UD-Q4_K_M GGUF (35.2 GB, two shards) was dequantized to an **F16 master (112.81 GB, 912 tensors)**; each candidate's damage was applied to **646 tensors** (523 dense 2D weights + 123 3D expert tensors; token_embd.weight and output.weight excluded, all <2D tensors clean); the result was requantized to **Q8_0 (59.99 GB)**. The Phase 2 baseline is the *undamaged* F16 through the identical Q8_0 path, so baseline and candidates share geometry and requantization noise — the only difference is the candidate's damage.

Placements (GPU-resident cap ordered by the owner: ~12–13 GB on the 9070, ~6.5–7 GB on the 5700; the rest spills CPU → RAM → SSD):

- **C1** = 9070 alone, HIP 0, -ngl 99, --n-cpu-moe 34. Baseline PPL 5.3141, pp 172.44, tg 25.73 tok/s. Reference run (original Q4_K_M, same config): PPL 5.3818, pp 888.75, tg 36.89 — the Q8_0 baseline is slightly *sharper* than the stock Q4_K_M.
- **C2** = 9070+5700 (HIP 0,1, RPC dual + merged rocBLAS, split 2,1, --n-cpu-moe 34). Baseline 5.3196, pp 241.31, tg 27.80.
- **C3** = CPU-heavy (HIP 0, --n-cpu-moe 99, sliced perplexity). Baseline 5.3521, pp 182.77, tg 22.10.
- **C4** = 9070 + iGPU as spill partner only, via RPC (tensor-split 9,1, --n-cpu-moe 32, sliced). Baseline 5.3521, pp 255.84, tg 28.70.

Eval: first 2,048 corpus tokens; battery prompts 1–4, 32 tokens, greedy; same +5% / 0.50 tolerance.

| Candidate | C1 PPL (Δ, agr) | C2 PPL (Δ, agr) | C3 PPL (Δ, agr) | C4 PPL (Δ, agr) | Verdict |
|---|---|---|---|---|---|
| blk_int8el_b16 | 5.2682 (−0.86%, 0.787) pp146.91 tg24.38 | 5.2869 (−0.61%, 0.943) pp244.32 tg28.35 | 5.2928 (−1.11%, 0.793) pp164.00 tg21.74 | 5.2928 (−1.11%, 0.787) pp268.23 tg29.03 | AUTHENTICATED ×4 |
| f16_e4m11 | 5.4072 (+1.75%, 0.731) pp141.17 tg25.19 | 5.4249 (+1.98%, 0.731) pp225.61 tg27.31 | NOT RUN — trimmed | NOT RUN — trimmed | AUTHENTICATED C1/C2 |
| B8-X2 (B8-F2) | 5.3247 (+0.20%, 0.772) pp128.79 tg14.66 | 5.2749 (−0.84%, 0.772) pp247.87 tg28.21 | NOT RUN — trimmed | NOT RUN — trimmed | AUTHENTICATED C1/C2 |
| B8-X1 (B8-F1) | 5.3170 (+0.05%, 0.717) pp191.29 tg25.34 | 5.3184 (−0.02%, 0.717) pp228.28 tg28.53 | 5.2662 (−1.61%, 0.642) pp150.00 tg21.23 | 5.2662 (−1.61%, 0.642) pp162.14 tg28.39 | AUTHENTICATED ×4 (champion completion row) |
| blk_f8_e4m3_b32 | 5.2859 (−0.53%, 0.673) pp162.34 tg25.30 | 5.2280 (−1.72%, 0.672) pp308.04 tg28.93 | NOT RUN — trimmed | NOT RUN — trimmed | AUTHENTICATED C1/C2 |
| F4-X1 (control) | NOT RUN — trimmed | 2,857,464.1911 (+53,715,671.70%, 0.092) pp213.78 tg28.26 | NOT RUN — trimmed | NOT RUN — trimmed | FAILED on C2, as designed |
| splitmix (experiment) | 5.4137 (+1.87%, 0.717) pp161.32 tg20.74 | 5.3438 (+0.45%, 0.717) pp256.09 tg27.60 | — | — | AUTHENTICATED, no win over pure formats |

Every "NOT RUN — trimmed" cell was trimmed by the owner's Dec 13, 8:42 AM grid-trim ruling — not run, not blurred, not implied. Under the trim, the best C1/C2 candidate without a full row (B8-X1, mean |ΔPPL| 0.04) received the C3+C4 completion row; blk_int8el_b16 already held a full row from round 1. One flagged measurement: B8-X2's C1 generation speed (tg 14.66) is a low outlier against that config's usual 24–25 tok/s, with no load explanation recorded — it stands as measured, with that caveat.

Negative ΔPPL means the damaged file scored slightly *better* than its baseline — sub-noise, i.e. no measurable damage, not the format improving the model. B8-X1's C3/C4 delta (−1.61%) is the largest of those; its agreement there (0.642) is also its loosest. Both numbers stand as measured.

**AUTO run:** with memory loading left to the stack's own fit tool (llama-fit-params chose -ngl 42 + per-tensor CPU overrides), blk_int8el_b16 ran at prompt 6.4 t/s, generation 4.3 t/s through llama-cli — far below every controlled config (tg 21.7–29.0). The stack's fit choice optimizes for fitting, not speed. Pure llama-bench defaults OOM'd (a 35,063 MiB allocation attempt on the 9070) and `-ngl auto` was rejected by this build. TN orientation: not applicable — the GGUF path exposes no NN/TN switch; stated plainly, never faked.

## The split-personality experiment — a measured negative

Design (the owner's, Dec 13, 9:49 AM): one per-tensor mixed artifact through the identical F16→damage→Q8_0 path — the 523 resident dense tensors carry the resident champion's damage (f16_e4m11), the 123 traveling MoE expert tensors (the ones `--n-cpu-moe` actually moves) carry the spill leader's damage (blk_int8el_b16).

| Config | Mixed PPL (Δ) | Pure f16_e4m11 (Δ) | Pure blk_int8el_b16 (Δ) | Agreement |
|---|---|---|---|---|
| C1 | 5.4137 (+1.87%) | 5.4072 (+1.75%) | 5.2682 (−0.86%) | 0.717 |
| C2 | 5.3438 (+0.45%) | 5.4249 (+1.98%) | 5.2869 (−0.61%) | 0.717 |

The mixed file authenticated on both configs but **did not beat both pure formats on either**: on C1 it is marginally worse than both parents; on C2 it beats pure e4m11 but not pure int8. **Verdict: no split-personality win.** Placement-aware per-tensor format assignment, at this resident/traveling split, buys nothing over the best pure format — the traveling tensors' format is not where the spill cost lives. Recorded as a measured negative.

## Spill-pattern verdict — and the spill-born accounting

**No patterned gap appeared, and no spill-born type was attempted — stated plainly, as ordered.** The standing order was explicit: if Phase 2 showed damage concentrating by placement, the type-design kit would run against the spill regime and a candidate would get the full regimen. The evidence says there is nothing to design against:

1. Within every candidate, per-prompt agreement profiles are identical or near-identical between placements (C1 vs C2, and C3 vs C4 where run).
2. ΔPPL signs and magnitudes track the **format**, not the placement (int8 negative everywhere, e4m11 positive on both its configs, B8-X1 near zero on C1/C2 and −1.61% on C3/C4).
3. C3 and C4 slice PPLs agree exactly in every sliced round — the RPC/iGPU path reproduces the local path digit for digit.
4. The split-personality experiment, built specifically to exploit a resident/traveling split if one existed, did not beat both pure formats on either config.

Because no patterned gap appeared, the type-design kit was not run and no spill-born candidate enters the registry. The design-brief inputs generated along the way (block-size joint-optimum sweep; bus-grain probe — measurement only; memory-grain axis; pinned staging buffer, with its honest limit: it raises bus utilization, not raw link bandwidth) are preserved as brief material for the HIP-kernel goal.

A second, quieter finding: the resident champion and the spill champion are different formats. f16_e4m11 is perfect resident (agreement 1.000 on all five Phase 1 blocks) and took its first scratches in the spill (+1.75% / +1.98%); blk_int8el_b16 leads the spill (authenticated on all four configs). The working hypothesis — labeled as a hypothesis — is that float formats pay a double-quantization cost through the F16→Q8_0 path that block formats, mapping block-to-block, avoid.

## The falsification control

F4-X1 was kept in the campaign for one reason: to prove the exam can still fail something. It did, everywhere. Phase 1: total collapse on all five blocks (PPL 1,803,795–9,664,448; generation is repeated-token garbage, recorded verbatim in the drops). Phase 2, C2 (its single control slot under the trim): **PPL 2,857,464.1911 vs baseline 5.3196 (+53,715,671.70%), agreement 0.092**, generation garbage as in every Phase 1 block. The spill path did not launder a known-bad format into a pass.

## Failures along the way (selection, verbatim)

- systemd-oomd was the campaign's repeat killer of the quantize stage: `Killed /user.slice/user-1000.slice/user@1000.service/app.slice/joe-link.service due to memory pressure for /user.slice/user-1000.slice/user@1000.service being 63.66% > 50.00% for > 20s with reclaim activity` (Dec 13, 05:11; again 05:18; 06:28 during plain quantize; 15:12 during the B8-X1 rebuild quantize; 17:59 during the splitmix quantize — both late cases recovered by a quantize-only recovery run, the damaged F16 intact each time).
- Pipeline: `llama_model_quantize: failed to quantize: requantizing from type q8_0 is disabled` (fixed with --allow-requantize); December's champion placement on the 60 GB Q8_0: `ggml_backend_cuda_buffer_type_alloc_buffer: allocating 18743.03 MiB on device 0: cudaMalloc failed: out of memory`.
- rocBLAS single-arch: `rocBLAS error: Cannot read /home/cory/rocblas-gfx1010-install/lib/rocblas/library/TensileLibrary.dat: No such file or directory for GPU arch : gfx1201` (mirror: `Illegal seek for GPU arch : gfx1010`) — fixed by the merged install.
- C3 multi-chunk perplexity degenerates at --n-cpu-moe 99; the standing fix is perplexity as four token-exact 512-token slices, geometric mean. C4's fresh RPC server aborts its first client load (rc=134); retrying against the same server succeeds.
- The 5700 XT's mid-campaign "power flap" was root-caused to Linux runtime power management parking the display-less card (power/control=auto); the fix (power/control=on on both PCI functions) held for the rest of the campaign and is re-verified at the start of every 5700 block.

## Model network watch

Under the owner's standing order (Dec 13, 10:52 AM), every model-running job from the B8-X1 round onward sampled established connections for the inference processes every 5 s, blocked nothing, and logged destinations. **Every watched eval recorded zero non-loopback outbound destinations** — local inference made no network calls. (One exception in form only: the first-version parser on C1 B8-X1 captured process descriptors instead of peer addresses — not evidence of any access; the parser was fixed before C2.)

## Honest limits — NOT measured

- **Live dequantizer speed** for the candidate formats: all Phase 1/2 damage was applied offline; no candidate has a runtime kernel in this campaign. Formats buy memory, not measured speed, until a kernel reads them directly — that kernel is the next goal.
- **f16_e4m11 activation-range exposure:** the quantizer clamps to its ~255.75 ceiling; proven for stored weights only — activations rode the FP16 carrier throughout and outliers are unmeasured.
- **Phase 2 VRAM peaks:** the bench sampler returned {} on every Phase 2 run; cap residency is asserted from fitted --n-cpu-moe numbers, not measured peaks.
- Trimmed cells (above) are NOT RUN by ruling, not by failure.
- Image generation on the 5700 XT: untested (the owner declined the probe).
- Split-personality at other resident/traveling splits (e.g. per-layer rather than dense/expert): only the dense-vs-expert split was tested.

## Closing cleanup

On the owner's order, the Phase 2 heavy artifacts were removed after the final record: the F16 master (112.81 GB), the baseline and splitmix Q8_0 builds (59.99 GB each), and 210.49 GB of damaged intermediates — **443.29 GB reclaimed, 547 GB free** on the staging NVMe afterward. Kept: the pristine bed models (the HIP-kernel goal's raw material), all results, slices, records, and scripts.

## Bottom line

Five formats — f16_e4m11, blk_int8el_b16, B8-X2, B8-X1, blk_f8_e4m3_b32 — are **Authenticated**: real models, real workloads, resident and spilled, on a current card, a vendor-abandoned card, and a CPU, against a pre-registered bar, with a falsification control proving the exam can fail. Two house types earned Final grades: **B8-X1 → B8-F1** and **B8-X2 → B8-F2**. The spill does not care where tensors sit; it cares what format they are in. What the formats have not yet bought is speed — that is a kernel, and it is the next goal.
