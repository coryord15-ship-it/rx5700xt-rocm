# FSR on RDNA1 — Stage 1 Feasibility Verdict (Item 4b)

- **Project:** RX 5700 XT (gfx1010, RDNA1) ROCm project
- **Item:** 4b, Stage 1 — research only. No GPU work, no code submission, no downloads to the PC were performed for this document.
- **Date:** Dec 9, 2026
- **Inputs from the project's own records:** item 4 (INT8 GEMM probe, job `20261209-100249-int8-gemm-probe`) full output at `hidden_files/int8-gemm-probe-100249-output.txt`, and the item 4 entry in `hidden_files/rolling-queue-state.md`.

---

## Verdict

### **buildable by us**

Evidence, in one paragraph: the floor already exists (FSR 1/2/3.1 are open shader code and officially support the RX 5000 series, §1); the official FSR 4 FP8 path is genuinely impossible on this card (no FP8, no WMMA, no matrix hardware of any kind on RDNA1, §2); **but** the INT8 requantization of the same model — the exact route AMD itself later used to bring FSR 4.1 to RDNA3 (Jun 2026) and RDNA2 (Oct 2026) — is not blocked by any missing hardware primitive on gfx1010. RDNA1 lacks a native integer dot-product instruction (§3), yet INT8 dot products are provably executable on this exact card two independent ways: (a) our own item 4 measured rocBLAS `gemm_ex` INT8 running **exactly** (max_abs_diff 0) at 5.17–5.33 TOPS on Cory's 5700 XT (§4), and (b) the community's SDWA byte-select multiply sequence emulates DP4A on gfx1010 in shipping inference code (§3). What is missing is not a capability — it is the porting work: replacing the dot/WMMA shader paths with FP16-packed and SDWA-INT8 kernels, and getting past the SDK's hardware gate. That is precisely the hand-written-kernel work this project already chartered (items 8/9, and item 4c's INT8 library file). Upstream has now walked FSR 4 back two generations and stopped at RDNA2 — there is no evidence AMD will take the last step to RDNA1, so waiting for upstream is not a plan; and it is not a dead end, because every arithmetic path the INT8 model needs has a demonstrated gfx1010 implementation.

Two honest qualifications, stated up front (details in §6):

1. "Buildable" means an **FSR4-class** path: the FSR 4 INT8 model (or a requantized equivalent) running through our own fallback kernels. It does **not** mean AMD's signed FSR 4 DLL will run unmodified — it will not; the SDK explicitly falls back to FSR 3.1.6 on unsupported hardware.
2. **Performance is unproven.** Nobody has published an FSR 4 INT8 run on gfx1010 hardware. The compute budget (§5) says 1080p-class output is plausible and 4K output is doubtful. Stage 2 is designed to measure this before any bigger commitment.

---

## 1. Where FSR comes from — the floor exists on RDNA1

**Findings**

- FSR is AMD's GPUOpen technology, shipped to developers through the FidelityFX SDK (now renamed the AMD FSR SDK). FSR 1 (spatial), FSR 2 and FSR 3/3.1 (temporal, analytical — no ML hardware required) were released as open source code that developers integrate as shaders.
- AMD's own FSR 3.1 announcement states the support floor explicitly: FSR 3 and 3.1 "are open technologies which do not require machine learning (ML) hardware," with **supported AMD hardware starting at the Radeon RX 5000 Series** (recommended: RX 6000 and above). The FidelityFX SDK v1.1 release, which shipped the FSR 3.1 source code, likewise lists FSR 3.1 as requiring an RX 5000-series (or later) GPU.
- AMD's consumer requirements table agrees: FSR 3 frame generation — Radeon RX 5000 Series and above; FSR 3 upscaling only — RX 590 and above; FSR 2 — RX 590 and above; FSR 1 — RX 400 and above.
- Current SDK versions, for the record:
  - **FidelityFX SDK 1.1.4** is the last of the v1 line (adds fixes on top of the FSR 3.1.x line; the CACAO page on GPUOpen lists "Download the latest version – v1.1.4" for the FidelityFX SDK v1).
  - **FidelityFX SDK 2.0** (Aug 20, 2025) was the first SDK release containing FSR 4 (as FSR 4.0.2), distributed as prebuilt, signed DLLs — not as open source (see §3 for the accidental-source episode).
  - **AMD FSR SDK 2.4** is the current line at research time: FSR Upscaling 4.1.2, FSR Frame Generation 4.0.2, and — importantly for us — it still bundles the analytical **FSR 3.1.6** upscaler and FSR 2.3.4, and the FSR API "selects the analytical FSR 3 path (3.1.6)" on GPUs that do not support FSR Upscaling 4. That bundled 3.1.6 is our Stage 2 comparison baseline and integration harness target.

**What this means for the 5700 XT:** any FSR4-class work starts from a working, officially supported FSR 3.1 integration on the card itself. The temporal-input contract (low-res color, depth, motion vectors, jitter, exposure, reactive/transparency masks) is identical in shape to what FSR 4 consumes, so the game/harness side of Stage 2 is already solved by the 3.1 path.

**Sources**

- AMD GPUOpen, FSR 3.1 release (supported hardware: RX 5000+, no ML hardware required): https://gpuopen.com/learn/amd_fsr_3_1_release/
- AMD FSR Technologies page (hardware compatibility table; ML upscaling listed for RX 6000/7000/9000 only): https://www.amd.com/en/products/graphics/technologies/fidelityfx/super-resolution.html
- AMD GPUOpen, AMD FSR SDK page (SDK 2.4 contents: Upscaling 4.1.2; bundled FSR 3.1.6 / 2.3.4; fallback to 3.1.6 on unsupported GPUs): https://gpuopen.com/amd-fsr-sdk/
- TechPowerUp, FidelityFX SDK v1.1 release incl. FSR 3.1 source (RX 5000 requirement): https://www.techpowerup.com/news-tags/FidelityFX?page=2

---

## 2. What ML-based FSR 4 needs that RDNA1 lacks

**Findings**

- FSR 4 (now renamed "FSR Upscaling" within the FSR "Redstone" suite) is AMD's first fully ML-based upscaler: a neural network trained on high-quality ground-truth game data on AMD Instinct accelerators. AMD's RDNA 4 launch announcement states the mechanism verbatim: the algorithm "uses the hardware-accelerated **FP8 Wave Matrix Multiply Accumulate (WMMA)** feature of the AMD RDNA 4 architecture."
- At launch (2025), FSR 4 was exclusive to Radeon RX 9000 (RDNA4): GPUOpen's own FSR 4 coverage says developers could integrate FSR 4.0.2 via FidelityFX SDK 2.0 "for AMD Radeon RX 9000 series graphics cards," with FSR 3.1 included "for upscaling support on other AMD graphics hardware," and that the FSR 4 driver-upgrade feature required "an AMD RDNA 4 architecture graphics card."
- Why RDNA1 is excluded, in hardware terms — three separate gaps, each independently fatal to the **official FP8 path**:
  1. **No FP8 data path.** The production FSR 4 model is quantized to FP8 (8-bit float). FP8 arithmetic support arrived with RDNA4's AI accelerators. RDNA1 has no FP8 format in its ISA at all.
  2. **No WMMA / matrix instructions of any generation.** WMMA instructions were introduced with RDNA3 and expanded in RDNA4. RDNA1 predates them entirely — it has no matrix-multiply instruction family (no WMMA, no MFMA; those are RDNA3+/CDNA features).
  3. **No vendor-supported INT8 matrix path in the graphics stack either** — see §3: RDNA1 also lacks the integer dot-product instructions that RDNA2 gained, which is why AMD's later INT8 backport (§3) stopped at RDNA2.
- AMD has since extended the **INT8** requantization of the model downward — FSR Upscaling 4.1 to RDNA3 (Adrenalin 26.6.2, Jun 22, 2026) and then to RDNA2 (Adrenalin 26.10.1, Oct 20, 2026) — and the current SDK 2.4 support list is RX 9000 / 7000 / 6000 plus selected Ryzen APUs. **RDNA1 (RX 5000) is not on it, and on unsupported hardware the FSR API falls back to analytical FSR 3.1.6.** As of this research, no AMD source announces or promises an RDNA1 tier.

**What this means:** "run official FSR 4" is a dead end on this card — but that is a statement about AMD's FP8 build and AMD's support list, not about whether the model's math can execute on gfx1010. That second question is §3–§5.

**Sources**

- AMD RDNA4 / FSR 4 announcement language (FP8 WMMA), quoted in: https://macmyths.com/what-is-amd-fsr-4-and-how-does-it-improve-image-quality-and-performance/
- Notebookcheck, AMD talks FSR 4 (FP8 capabilities of RDNA4's 2nd-gen AI accelerators; older cards excluded "for now"): https://www.notebookcheck.net/AMD-talks-FSR-4-Hypr-RX-and-new-Adrenalin-software-FSR-4-uses-proprietary-model-and-is-limited-to-RDNA-4-cards-for-now.969986.0.html
- AMD GPUOpen, FSR 4 in 85+ games (SDK 2.0 / FSR 4.0.2 for RX 9000; RDNA4 required): https://gpuopen.com/news/amd-fsr4-over-85-games/
- AMD GPUOpen, AMD FSR SDK 2.4 (Upscaling 4.1.2 runs on RX 9000/7000/6000; fallback to FSR 3.1.6 elsewhere): https://gpuopen.com/amd-fsr-sdk/
- FSR 4.1 rollout timeline to RDNA3 then RDNA2 via INT8 requantization: https://thetechabc.com/radeon-in-2026-why-fsr-4-on-older-cards-changes-the-value-math/

---

## 3. The community INT8 route (OptiScaler-style) — what it is, and what can target gfx1010

**What the route is made of**

1. **The leak.** On Aug 20, 2025, AMD accidentally published FSR 4 development source inside the FidelityFX SDK 2.0 GitHub release, under the MIT license, then removed it. Forks preserved it. Alongside the FP8 production path, the code contained an **unfinished INT8 inference path** apparently aimed at RDNA2/RDNA3.
2. **Compiled INT8 DLLs.** Community builders compiled that INT8 path into a replacement `amd_fidelityfx_upscaler_dx12.dll`. Because it uses INT8 instead of FP8, it ran on RDNA2 and RDNA3 — and reportedly even some NVIDIA RTX 30-series cards.
3. **OptiScaler as the delivery vehicle.** OptiScaler is an open-source middleware mod: installed beside a game's executable, it intercepts the game's existing DLSS 2+ / FSR 2+ / XeSS upscaler calls and redirects them to a different backend. It is how most users actually ran the INT8 FSR 4 DLL in games that only shipped FSR 3.1 or DLSS.
4. **AMD later legitimized the same idea.** AMD's own FSR 4.1 INT8 models for RDNA3/RDNA2 are the same model requantized to INT8 (reviewers found the INT8 version visually virtually indistinguishable from the FP8 version in most scenes). OptiScaler's current release (0.9.5) bundles FFX SDK 2.4 / FSR 4.1.2 with official RDNA2 INT8 support, names the model tiers (RDNA4 = FP8; RDNA3 = `FSR4-i8`; RDNA2 = `FSR4-i8-2`; APUs = INT8 Lite, `FSR4L-i8`), and exposes `Fsr4ForceEnableInt8` in `OptiScaler.ini` to force the INT8 model on **unsupported** GPUs (value 3 = INT8 Lite) — with the explicit warning that unsupported GPUs otherwise fall back to its internal FSR 3 upscaler, verifiable via the FSR4 watermark.

**Can any part target gfx1010? The ISA question, answered directly**

- **RDNA2 has a native integer dot product; RDNA1 does not.** The LLVM instruction syntax for RDNA2 (gfx1030 family) lists `v_dot4c_i32_i8` (packed 4× INT8 → INT32 dot product, DPP form). The equivalent RDNA1 (gfx1010) instruction listing contains no `v_dot*` integer instruction.
- The LLVM AMDGPU target-feature table for `gfx1010` lists only `cumode`, `wavefrontsize64`, `xnack` — no `dot1-insts` (or any dot feature). This is not just documentation: a current community inference-engine issue reports, verbatim, for gfx1010: *"(RX 5700 XT, RDNA1, no dot instructions)"*, with the compiler error `'__builtin_amdgcn_sdot4' needs target feature dot1-insts` when code falls through to the generic dot path.
- **But the emulation is proven, not theoretical.** The same project's gfx1010 branch implements DP4A by hand: an SDWA byte-select sequence that compiles to **4× `v_mul_i32_i24_sdwa` + 2× `v_add3_u32`** per 4-byte dot product (`dp4a_rdna1()`), used in production quantized-inference kernels on the 5700 XT. RDNA1's SDWA sub-dword addressing and its packed FP16 math (VOP3P, incl. 2-wide FP16 dot for the FP16 variant) are in the ISA — the card can do the arithmetic; it just pays ~6 instructions where RDNA2 pays 1.
- **One more data point, weak but on-target:** the HelixSR project (an OptiScaler-companion DLL) claims its "HLX FSR 4 Full" build runs the FSR 4 INT8 network with its own INT8 kernels on all RDNA cards including the RX 5300/5500 — while explicitly noting **RX 5000 cards are untested**. Treat this as an unverified claim, not evidence of a working run (see §6).

**What transfers to gfx1010, and what doesn't**

| Part of the INT8 route | Transfers to gfx1010? |
|---|---|
| The INT8 model itself (weights, layer structure) | Yes in principle — data, not code; requantization is architecture-neutral |
| OptiScaler's interception/swap mechanism | Yes — it is API-level (DX12), architecture-agnostic |
| `Fsr4ForceEnableInt8` force-enable | Tryable on day one of Stage 2 — cheapest possible first test |
| Precompiled INT8 shader binaries for RDNA2/3 | **No** — they use dot instructions gfx1010 lacks; shaders must be recompiled/re-authored for gfx1010 |
| The INT8 shader source's dot/WMMA intrinsics | **No, not as-is** — the hot inner loops need the §5 fallback kernels |

**Sources**

- Guru3D, AMD accidentally open-sources FSR 4 (MIT-licensed leak; unfinished INT8 branch): https://www.guru3d.com/story/amd-accidentally-opensources-fsr-4-code-on-github/
- Windows Central, FSR 4 running on unsupported GPUs via the INT8 files + OptiScaler: https://www.windowscentral.com/hardware/amd/fsr-4-rdna-2-3-nvidia-amd-unsupported
- OptiScaler repository (FSR4 "officially, RDNA4 and RDNA3 dGPUs only"; middleware mechanism): https://github.com/optiscaler/OptiScaler
- OptiScaler 0.9.5 release notes (FFX 2.4 / FSR 4.1.2, official RDNA2 INT8, `Fsr4ForceEnableInt8`, model tiers, FSR3 fallback + watermark check): https://playingtux.com/en/articles/2026/11/optiscaler-v095-released/
- LLVM RDNA2 instruction syntax (`v_dot4c_i32_i8` present): https://rocm.docs.amd.com/projects/llvm-project/en/docs-6.3.1/LLVM/llvm/html/AMDGPU/AMDGPUAsmGFX1030.html
- LLVM RDNA1 instruction syntax (gfx1010 instruction set; no integer dot instruction listed): https://prereleases.llvm.org/16.0.0/rc3/docs/AMDGPU/AMDGPUAsmGFX10.html
- LLVM AMDGPU usage guide (gfx1010 target features: cumode / wavefrontsize64 / xnack only): https://rocmdocs.amd.com/projects/llvm-project/en/latest/LLVM/llvm/html/AMDGPUUsage.html
- Community gfx1010 issue ("no dot instructions"; `sdot4 needs target feature dot1-insts`; SDWA `dp4a_rdna1` workaround): https://www.stratat.com/en/issues/8208
- HelixSR 3.4.0 notes (FSR 4 INT8 claimed for RX 5000, explicitly untested): https://playingtux.com/en/articles/2026/11/helixsr-v340-released/

---

## 4. What item 4's INT8 result implies

All numbers below are copied from the project's own records — job `20261209-100249-int8-gemm-probe`, output saved at `hidden_files/int8-gemm-probe-100249-output.txt`, verdict logged in `hidden_files/rolling-queue-state.md` (item 4). Nothing here is estimated.

**Measured on Cory's RX 5700 XT (HIP device 0, name- and arch-verified gfx1010 in the child before any measurement):**

- rocBLAS `gemm_ex` INT8: **correctness EXACT** (max_abs_diff 0 vs the int64 reference gate) at 256×256×256 and 320×4096×4096.
- rocBLAS INT8 speed, N=K=4096: **M=320: 5.17 TOPS · M=576: 5.24 · M=1024: 5.31 · M=2048: 5.33 · 4096³ cube: 5.33 TOPS.**
- FP16 baseline on the same card (Dec 8, 2026): **4.1–4.3 TF** across M=320–2048, N=K=4096. INT8 is therefore **~1.24–1.30× the FP16 rate** — a real but modest uplift, flat across shapes (kernel-bound, not kernel-pick-bound; item 4's state entry says the same).
- The torch path is broken for a different reason: `torch._int_mm` is present but fails with `HIPBLAS_STATUS_INVALID_VALUE` in `hipblasLtMatmulAlgoGetHeuristic`, because hipBLASLt/rocBLASLt cannot load `TensileLibrary_lazy_gfx1010.dat` / `Kernels.so-000-gfx1010.hsaco` — **those files simply do not exist for gfx1010** in the shipped library. The working INT8 route is rocBLAS `gemm_ex` directly, not the Lt/Tensile layer.

**Implications for FSR**

1. **INT8 compute is not hypothetical on this card — it is measured, exact, and faster than FP16.** Whatever implements the FSR4-class inference step can assume a working INT8 GEMM primitive at ~5.3 TOPS through rocBLAS today (that's the compute route item 4c is productizing into the project's own library).
2. **The missing-Tensile-library hole is the recurring shape of every gfx1010 problem in this project** (same root as items 8/9). Any FSR plan that depends on a vendor library having gfx1010 kernels inside it will fail the same way `torch._int_mm` did. The plan must own its kernels — which is the project's charter anyway.
3. **The 1.24–1.30× figure caps expectations.** INT8 on RDNA1 is not the 4–8× uplift it is on hardware with native dot/matrix units, because underneath, the work is done by emulated/packed math. An FSR4-class model on the 5700 XT will be **compute-expensive relative to FSR 3.1's analytical shaders**; §5 sizes what that means per frame.

---

## 5. What a hand-written FP16/INT8 fallback kernel for the inference step requires

The FSR 4 upscaler's inference step is a small convolutional neural network applied per frame to the temporally-accumulated inputs. A gfx1010 fallback implementation needs all of the following — none of it exotic, all of it real work:

1. **The model, in a usable form.** Layer graph + weights for the INT8 model, obtained from the leaked-source forks (MIT-licensed as published; distribution status contested — §6) or requantized from an accessible FP8/FP16 representation. Per-layer quantization parameters (scales/zero-points) must be preserved or re-derived; quality lives or dies on this step.
2. **Two arithmetic backends for the hot layers (conv/GEMM):**
   - **INT8 via SDWA DP4A emulation** — the proven gfx1010 sequence (4× `v_mul_i32_i24_sdwa` + 2× `v_add3_u32` per 4-element dot), with INT32 accumulation and per-layer requantization (scale multiply + rounding + clamp) fused into the epilogue. This mirrors how the community RDNA3 analysis found cheaper equivalent rounding instructions between layers — the epilogue details matter for both speed and output identity.
   - **FP16 via packed math** — RDNA1's VOP3P packed FP16 (2-wide FMA / dot2) at the measured 4.1–4.3 TF, as the correctness reference and as the fallback for any layer where INT8 quantization hurts quality.
   Delivered as HIP kernels compiled for gfx1010 (the item 8 route) for the compute-side proof, and as HLSL/SPIR-V compute shaders for the in-game path — the same math, two hosts.
3. **Memory-system respect.** The 5700 XT is bandwidth- and cache-limited compared to RDNA2/3; the RDNA3 INT8 analysis showed the single biggest FSR 4 INT8 inefficiency was a write-pattern problem (2×2 blocks scattered across three images flushing partial cache lines — fixing write grouping alone took the 1440p→4K Quality pass on an RX 7900 XT from 3.61 ms to 2.48 ms total). On gfx1010, tiled LDS staging, fused layer chains, and grouped final writes are not optimizations — they are the difference between usable and unusable.
4. **A frame budget, enforced by measurement.** At 60 fps the whole frame is 16.6 ms. For scale only (an estimate, not a measurement): the 7900 XT figure above (2.48–3.61 ms at 1440p→4K) comes from a card with several times the 5700 XT's throughput; a naive port plausibly lands in the high-single-digit to low-double-digit ms at 4K output — too slow — and in the ~2–5 ms range at 1080p output, which is viable. **Stage 2 targets 1080p first, and reports 1440p/4K honestly even if the answer is "too slow."**
5. **Integration past the gate.** The official SDK will refuse this card (§2). The realistic hosts, in order of increasing ownership: (a) OptiScaler with `Fsr4ForceEnableInt8` (test whether the existing INT8 DLL's shaders even compile for gfx1010 under the current driver — a one-evening experiment that decides how much of §5.2 is needed); (b) the FidelityFX Cauldron/sample harness built from the SDK 1.1.4 source line (which supports this card) with the ML pass swapped in; (c) a standalone harness feeding recorded frames (color/depth/motion vectors captured from a real game running FSR 3.1) through our kernels offline — the fully-controlled proof, and the one that produces defensible quality numbers.
6. **Validation tooling.** A bit-exactness/quality comparison path: same input frames through (i) FSR 3.1 on the 5700 XT, (ii) our FSR4-class path on the 5700 XT, (iii) if obtainable, reference FSR 4 INT8 output from a supported card (the project's 9070 XT runs official FSR 4 — it is the natural quality reference). The RDNA3 shader study's standard — byte-comparison over 200+ frames after optimization — is the bar for "the port didn't change the math."

This work ties directly into the existing queue: item 4c (INT8 library module over the proven rocBLAS route) covers the compute-proof half of step 2; item 8 (hand-written HIP kernel for gfx1010) is the toolchain proof; item 9 (own kernel library + catalog) is where the finished FSR kernels would live.

**Sources**

- FSR 4 INT8 shader analysis on RX 7900 XT / Linux (3.61 ms → 2.48 ms; write-grouping, loop unrolling, rounding-instruction findings; dot4 vs WMMA throughput note): https://en.gamegpu.com/news/zhelezo/modifikatsiya-shejderov-fsr-4-int8-uskorila-videokarty-amd-radeon-rx-7000-pod-linux-na-31
- Project records (item 4 numbers, Tensile gap): `hidden_files/int8-gemm-probe-100249-output.txt`; `hidden_files/rolling-queue-state.md`, item 4 entry.

---

## 6. Stage 2 sketch (because the verdict is "buildable by us")

**Goal of Stage 2:** first working FSR4-class upscaling path on the 5700 XT, proven in one real game or the FidelityFX sample harness, with quality and fps reported honestly against FSR 3.1 on the same card. Each step is a kill-gate: a failed step stops and re-verdicts, it does not get papered over.

1. **Force-enable experiment (cheapest first).** On the PC: OptiScaler + a current FSR 4.1.2 INT8 DLL in one DX12 game that already runs FSR 3.1 on the 5700 XT; set `Fsr4ForceEnableInt8=3` (INT8 Lite), enable the watermark. Outcomes: (a) watermark shows an FSR4-i8 tier and the game runs → the driver's shader compiler accepted the shaders for gfx1010, and Stage 2 jumps to step 4 with a head start nobody expected; (b) fallback watermark (FSR3) or a shader-compile failure → expected outcome; proceed to step 2 with the failure mode recorded as evidence.
2. **Offline harness proof.** Build the FidelityFX Cauldron/FSR sample from the SDK source line that supports this card; capture one real sequence of FSR inputs (color, depth, motion vectors, jitter, exposure) from a game scene. Implement the inference step standalone (HIP, gfx1010-verified device gate, PROGRESS lines, dual review — house rules) with the FP16 backend first (correctness), then the SDWA-INT8 backend (speed). Gate: output frames produced end-to-end on the 5700 XT; per-frame ms at 1080p output measured and recorded.
3. **Kernel port of the hot layers.** Replace the model's dot/WMMA inner loops with the §5 kernels; fuse requantization epilogues; group final writes. Gate: INT8 backend output matches the FP16 backend within a stated, pre-registered tolerance on the captured sequence (no tuning the tolerance after seeing the numbers — same discipline as item 4c).
4. **In-game (or in-harness) A/B.** Same game/scene, same settings, three arms on the 5700 XT: native, FSR 3.1 (Quality + Performance), FSR4-class (Quality + Performance). Report: fps and frame-time for each arm, upscaler ms/frame for our path, and quality — stills + a moving sequence, ghosting/foliage/particle cases named explicitly, plus the 9070 XT's official FSR 4 output on the same scene as the quality reference where the scene allows it.
5. **Catalog it.** Winning kernels, shapes, and measured numbers go into the project library catalog (item 9's home), with the full documentation standard (env header, clock/power at start/end, full output saved, Test Record updated).

**Honest expected outcome, stated before running:** quality should land near the RDNA2/3 INT8 results (the model is the same; INT8-vs-FP8 differences were found minor); performance is the open question — 1080p is the realistic target, 1440p is a stretch goal, 4K is expected to be too slow on this card and will be reported that way if so. Even a "1080p-only, Quality-mode" result is a real deliverable for the million-plus RDNA1 cards still in service; a negative result at every resolution, with measurements, closes the item as blocked-with-reason with evidence, per queue rules.

---

## 7. Gaps — what could not be verified

Stated plainly, per the task:

1. **No verified FSR 4 (any precision) run on gfx1010 hardware exists in any source found.** The only RDNA1-specific claim (HelixSR's) explicitly says RX 5000 is untested. The verdict rests on demonstrated primitives (exact INT8 GEMM on this card; proven SDWA DP4A emulation; FP16 packed math in the ISA), not on a demonstrated end-to-end FSR run. Stage 2 step 1–2 exist precisely to convert this gap into evidence.
2. **The RDNA1 ISA PDF's dot-instruction absence is corroborated indirectly.** Text search of the official RDNA 1.0 ISA reference did not surface a dot-product entry, but a negative search of a 259-page PDF is weak evidence on its own; the conclusion rests on the stronger sources: the LLVM gfx1010 target-feature list (no dot features), the LLVM RDNA1-vs-RDNA2 instruction listings, and a compiler error (`sdot4 needs target feature dot1-insts`) reported from real gfx1010 builds.
3. **The FSR 4 INT8 model's exact layer shapes and weights were not inspected.** Research-only scope: no leaked-repo download, no DLL extraction. §5's kernel requirements are therefore written against the model's known structure (a CNN inference pass with INT8 conv layers), not against an enumerated layer list. Stage 2 step 2 begins with that enumeration.
4. **Performance figures for the 5700 XT are scaling estimates, not measurements.** The only hard FSR 4 INT8 frame-time found (2.48–3.61 ms, 1440p→4K Quality) is from an RX 7900 XT under Linux/RADV. The 1080p/4K expectations in §5.4 are labeled estimates derived from it and from item 4's measured TOPS; they are not evidence.
5. **Legal/distribution status of the leaked source is unsettled.** Reports say the code was published under MIT and forks are "legally usable by anyone who grabbed it in time"; a separate report notes a developer declined to publish modified FSR 4 INT8 files "due to AMD's code licensing restrictions." This document takes no position; Stage 2 must settle what may be *used internally* vs *published* before anything ships to GitHub.
6. **Driver behavior on gfx1010 is unverified.** Whether the current Adrenalin driver's shader compiler accepts the RDNA2/3 INT8 shader binaries' source for a gfx1010 target (SM 6.x features, wave size, cooperative operations) is unknown until Stage 2 step 1 runs. This is the single cheapest unknown to eliminate and is deliberately first.
7. **SDK version snapshot is as of research time (Dec 9, 2026).** AMD has moved this support line twice in six months (RDNA3 in June, RDNA2 in October). If AMD later announces an RDNA1 tier, the verdict's "upstream won't" premise — though not its buildability evidence — should be re-checked.
