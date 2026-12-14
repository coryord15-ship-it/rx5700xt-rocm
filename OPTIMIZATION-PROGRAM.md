# The optimization program: what ROCm 7.2.4 left out, what we built, and what the grades actually said

*Built and measured Dec 14, 2026, on one machine. Hardware: RX 9070 XT (gfx1201, 16 GB), RX 5700 XT (gfx1010, 8 GB), Ryzen 9 9900X3D. Software: ROCm 7.2.4, Ubuntu 24.04.5. Unless a section says otherwise, builds went into side prefixes under `/home/cory`; stock `/opt/rocm` was not modified. The grading rule held throughout: a card does not grade its own homework — CPU references, FP64 anchors, and same-session interleaved comparisons are the evidence.*

## 1. B8-X2 in llama.cpp — integrated and correct, with no speed win over stock ggml

### What was missing or broken

The packed B8-X2 kernel had already been proven in a hand-written harness. The open question was whether it bought anything inside the real runtime, llama.cpp, whose stock Q8_0 decode path is a different and much stronger baseline than the harness's carrier route.

A Q8_0 GGUF is the B8-X2 packed format in storage terms: 34-byte blocks, byte-identical to ggml's `block_q8_0`. The integration hooked ggml's MMVQ decode path in `mmvq.cu`, gated to RDNA1, Q8_0 weights, F32 input and output, and single-column decode shapes. Every gate failure falls back to the original ggml code unchanged. The environment kill-switch is `GGML_B8X2_GEMV=0`. Prefill stayed on stock paths by design.

### What was built

llama.cpp was built in a new `build-hip-b8x2` directory for gfx1010 only. The patch added +120 lines in `mmvq.cu` only: the proven `gemv_v4_ldg` kernel, the activation quantizer, a scalar signed-byte MAC in place of the hardware dot path, and the gated dispatch. Stock builds were untouched.

### Verdict

**Integration DONE and proven live. Correctness matches stock exactly. Speed is parity with stock ggml — there is no decode speed win to claim.**

### Key numbers

- Packed-vs-stock token agreement: **16/16**; the generated text was byte-identical to stock ggml Q8_0 on both grade prompts.
- Agreement against the separate B5 FP64 anchor: packed **10/16**, stock **10/16**. The pre-set 16/16 bar against that anchor was **NOT met by either path**. The shared gap is attributed to the harness-vs-ggml environment difference, not to this kernel; the stock-identical control is the measured fact behind that attribution.
- llama-bench decode, same session, same binary, same model, RX 5700 XT only: packed tg128 median **81.78 tok/s**; stock tg128 median **81.94 tok/s**; ratio **0.998× — parity**.
- Prefill: packed pp512 ≈ **651–653 tok/s**; stock pp512 ≈ **650–652 tok/s**.
- Against the B5 torch harness's **46.41 tok/s**, llama.cpp packed ran **1.76×** faster. The earlier 11.58× figure was against the torch carrier route, not against ggml.
- Effective decode bandwidth through the full runtime: approximately **268 GB/s**.
- A llama-completion figure of 313 tok/s was discarded: it was rejected on a bandwidth sanity check and was not used.

### What it means

Inside the real runtime there was no decode speed left on the table at this shape: stock ggml MMVQ is already an efficient DRAM-bound Q8_0 GEMV on this card. The honest headline is narrower and still real — the proven packed kernel moved into llama.cpp, matched the best stock path, and replaced a dp4a-based vec-dot whose underlying instruction had already been proven dead on this silicon.

NOT RUN: prefill-shape packed GEMM integration (out of scope by design) and a big-bed Q8_0 run.

> [NOTE: "big-bed" is not defined anywhere in this write-up; left exactly as written.]

## 2. The hollow libraries — rocRAND, rocSPARSE, hipSOLVER, and MIOpen on gfx1010

### What was missing or broken

Stock ROCm 7.2.4 on gfx1010 was hollow in four libraries. hipSOLVER segfaulted inside Spotrf. rocSPARSE segfaulted inside create_handle. rocRAND segfaulted inside generate_uniform. MIOpen aborted in Find because stock rocBLAS has no gfx1010 Tensile library to read. Exact gfx1010 string counts in the stock libraries were: librocsolver 0, librocsparse 0, librocrand 0, libMIOpen 1.

The isolation work found the mechanism under much of the crash pattern: on this ROCm 7.2.4 stack, a fatbin containing **only** gfx1010 code objects segfaults inside libamdhip64 at kernel launch. The same staged kernel program compiled multi-arch with gfx1010 and gfx1201 code objects runs clean. Libraries that launch through standard device stubs were therefore built multi-arch gfx1010;gfx1201. rocBLAS and hipBLASLt do not hit this failure because they launch through the module API.

### What was built

All four libraries were built from source into side prefixes, with stock `/opt/rocm` untouched:

- rocRAND → `~/rocrand-gfx1010-1201-install` (final build; see the verdict history below)
- rocSPARSE → `~/rocsparse-gfx1010-install` (100 MB)
- rocSOLVER → `~/rocsolver-gfx1010-install` (69 MB); hipSOLVER → `~/hipsolver-gfx1010-install` (2.2 MB)
- MIOpen → `~/miopen-gfx1010-install` (1.7 GB)

rocSPARSE needed two source-level bitcast patches in `rocsparse_common.hpp`, applied only in the 1010lt worktree, because clang rejects scoped floating-point atomics on gfx1010. MIOpen was built with its hipconv engine excluded: that vendored engine cannot compile with ROCm 7.2.4's clang 22, which lacks a builtin the snapshot requires. ComposableKernel was also OFF in the MIOpen build; MIOpen fell back to a classic solver for the grade and produced the correct result.

### Verdict

**All four libraries: built+correct on gfx1010.** rocRAND's road there was not straight, and its first verdict is kept at full size below.

### Key numbers

**rocRAND — first built+broken, then built+correct.** The first from-source build installed cleanly with verified gfx1010 code objects — librocrand.so.1.1 = 92,908,656 B, strings gfx1010 count 30 against stock's 0 — and still segfaulted in every generation call, inside rocRAND's own `device_system::launch<init_xorwow_engines>` host dispatch. All 10 generator types tried (pseudo 400–407, quasi 501–502) created and seeded, then segfaulted in generate. A multi-arch gfx1010;gfx1030 rebuild crashed identically.

The fix was a rebuild of the pristine source with `GPU_TARGETS` gfx1010;gfx1201 — the exact pairing that cured the stub-launch path. Installed at `~/rocrand-gfx1010-1201-install` (129 MB; librocrand.so.1.1 = 130,320,736 B; roc-obj-ls: 60 gfx1010 + 15 gfx1201 bundles). Generation then completed: CREATE st=0, SEED st=0, UNIFORM st=0, NORMAL st=0, RUN_RC=0. Distributional grade on 2^20 floats: **UNIFORM mean=0.50033, var=0.08345 (target 1/12=0.08333), KS=0.00107; NORMAL mean=0.00078, var=1.00211, KS_sub=0.00130 — GRADE PASS.**

**rocSPARSE — built+correct.** CSR SpMV 256×256, nnz=2048, α=1.25, β=−0.5, against a numpy FP64 dense matvec: **SPMV_REL=7.008e-08** — the same accuracy measured for stock rocSPARSE on the healthy 9070 XT (7.01e-08). Stock crashed inside create_handle; the side build runs.

**hipSOLVER — built+correct.** Cholesky on a 64×64 SPD matrix against numpy: SPOTRF st=0, DEVINFO=0, **CHOL_REL=2.014e-07, RECON_REL=3.323e-07** — identical to the healthy stock-on-9070 numbers (2.01e-07 / 3.32e-07). Stock segfaulted inside Spotrf on gfx1010.

**MIOpen — built+correct.** Convolution 1×3×16×16 with 8×3×3×3 weights, pad 1, against a naive numpy FP64 convolution: FIND st=0, found=1, algo=1, FWD st=0, **CONV_REL=1.861e-07** (healthy stock-on-9070 grade: 1.36e-07). Stock MIOpen aborted in this same Find on gfx1010.

### What it means

Four libraries that crashed on the RX 5700 XT now run correctly on it, from source, in side prefixes, with the stock install untouched and recoverable. The rocRAND history matters as much as its final verdict: having the right architecture's code objects in the library was not sufficient, and the first build's failure was a launch-dispatch failure, not a missing-kernel failure.

NOT RUN: gfx1201 grades of these side builds (the multi-arch fatbins contain gfx1201 code, but this build's task was gfx1010); rocRAND host (CPU) generator mode; MIOpen with ComposableKernel or hipconv engines.

## 3. The trunkmix trial — the stock champion wins and stays

### What was tested

The trial asked whether the authenticated Q8_0 trunkmix file should replace the stock Q4_K_M file as Q-tip's real configuration. The trial ran on the RX 9070 XT alone, same session, with `TENSILE_AUTO_GSU_ALGO=1` in every run and zero non-loopback network destinations on every model run.

The artifacts: trunkmix GGUF **59,993,231,456 B (59.99 GB)**; stock Qwen4-35B-A3B-UD-Q4_K_M split GGUF **23,664,328,800 B + 11,520,258,240 B** (35.18 GB total).

### Verdict

**The stock champion config WINS and stays standing. Trunkmix loses on every axis that matters for Q-tip's real config.** Nothing was changed; Q-tip's standing configuration is the stock file at `-ngl 99 --n-cpu-moe 20 -c 131072`, KV cache q8_0, 9070 XT alone.

### Key numbers

- **At the exact champion settings, trunkmix cannot run at all.** The load fails out-of-memory: it tries to allocate an **18,743.03 MiB** GPU buffer on a card with **16,304 MiB**. Verbatim: `ggml_backend_cuda_buffer_type_alloc_buffer: allocating 18743.03 MiB on device 0: cudaMalloc failed: out of memory`. That failure is the trial result for that arm — NOT RUN past load.
- Stock champion baseline: llama-cli Generation **44.4 t/s**; llama-bench pp512 **1,198.87 t/s**; llama-bench tg128 **44.72 t/s**; battery agreement **0.928**.
- Trunkmix at its minimum feasible placement (moe 28): llama-bench tg128 **29.64 t/s** — **−33.7%** against the champion placement and **−25.4%** against stock at the same moe 28 placement (**39.73 t/s**). In the real-config cli harness at `-c 131072`, trunkmix Generation was **12.1–16.4 t/s** against stock's **44.4 t/s**.
- Fresh agreement under Q-tip's real flags: trunkmix **0.717** against stock **0.928**. Prompt 1 forks early at this placement and context (0.105); prompts 2–4 reproduce the campaign profile (0.950, 0.879, 0.935).

> [NOTE: The phrase saying the first prompt "forks early" is unclear, and the parenthetical values on this line are not labeled as a metric; left as written rather than guessed.]

### What it means

The gap is placement and file size, stated honestly: Q8_0 experts cost ~8.5 bits per weight against Q4_K_M's ~4.5, so more experts spill to the CPU and every spilled byte is twice as heavy. Trunkmix stays on disk — authenticated and harmless, just not Q-tip's config.

NOT RUN: a llama-server arm (the campaign harness was cli/bench; no server harness exists in the record to mirror) and a long-task check (already passed at the campaign placement; this trial's question was Q-tip's real config).

## 4. The 9070 XT's own hipBLASLt — built, graded, faster than stock, and not installed as the default

### What was broken

The 9070 XT's stock hipBLASLt works. Its disease is the pick table: AMD's shipped gfx1201 logic stops at N=1024 on the small-M rows, so for LLM-shaped FP16 GEMMs the library picks slow kernels that already exist inside its own library. Worst verified case from the earlier work: M=1024, N=K=2048 ran 45.6 TF stock against a 159.2 TF best kernel in the same library.

The plan was to build hipBLASLt from the pinned tree and bake the verified winner picks into our own tables. Reality intervened, and it is recorded at full size: **the pinned tree is not the shipped version.** Its hipBLASLt is version **1.5.1**; the shipped stock library is **1.2.70204**. The solution enumerations differ completely (ours run 45xxx–46xxx; stock's run 85xxx–87xxx), the table layouts differ, and stock winner 85920's parameter set has no exact counterpart among our 517 solutions in the same file. The corrected stock tables could not be copied in.

So the winners were re-derived inside our own build: every candidate in each shape's heuristic pool (536 NN / 549 TN candidates per shape) was timed on the card, the best kernel per shape was graded against the FP64 anchor, and the winners were baked into our tables as exact-match entries.

### What was built

From-source hipBLASLt 1.5.1 for gfx1201, built in its own worktree from the tree at a834f960, installed at `~/hipblaslt-gfx1201-install` (436 MB; libhipblaslt.so.1.5). Stock `/opt/rocm` verified untouched at close by hash.

### Verdict

**BUILD 4 COMPLETE — library built, graded, and honestly benchmarked; default NOT swapped (the pre-set bar was not cleared on one shape).**

The bar, set before the A/B ran: grades correct on the full set AND interleaved A/B at least as good as the current default (stock + `~/hipblaslt-override`) **everywhere**, and better where the winners live. Grade: PASS. A/B: better or parity on 16 of 17 shapes — but 128×4096×4096 trails the override arm by ~2–4% on every timing basis tried. The bar said everywhere, so nothing was installed as the running default. The build stays side-installed and opt-in per process via `LD_LIBRARY_PATH=/home/cory/hipblaslt-gfx1201-install/lib`.

### Key numbers

Grade (FP64 anchor, baked build, default picks): all 20 shapes **nan=0**, picks exactly the baked indices, maxAbs errors at 1–2 FP16 ulp at output scale and at parity with stock's own default picks on identical inputs (1024@2048 maxAbs 1.570e-02 ours vs 1.570e-02 stock; 1024@4096 2.851e-02 both; TN 512@4096 3.089e-02 both; control 2.630e-02 both). **GRADE VERDICT: PASS.**

Same-session interleaved A/B, medians in TF (stock / stock+override / ours):

| Shape | Stock | Stock+override | Ours |
|---|---|---|---|
| 1024,2048,2048 NN | 34.00 | 108.03 | 107.32 |
| 256,4096,4096 NN | 60.14 | 112.96 | 112.20 |
| 1024,4096,4096 NN | 65.13 | 124.73 | 126.34 |
| 1024,2048,2048 TN | 33.53 | 32.34 | 108.07 |
| 512,4096,4096 TN | 35.22 | 35.22 | 120.12 |
| 128,2048,2048 NN | 41.65 | 32.50 | 45.27 |
| 256,2048,2048 NN | 48.76 | 67.28 | 70.18 |
| 512,2048,2048 NN | 76.48 | 95.91 | 94.94 |
| 640,2048,2048 NN | 51.70 | 82.44 | 87.89 |
| 768,2048,2048 NN | 59.48 | 97.08 | 95.93 |
| 896,2048,2048 NN | 60.49 | 96.31 | 95.56 |
| 3712,2048,2048 NN | 111.76 | 111.87 | 110.62 → 116.31 after refine |
| 128,4096,4096 NN | 57.11 | 83.49 | **81.50** |
| 640,4096,4096 NN | 63.49 | 111.56 | 111.65 |
| 768,4096,4096 NN | 66.87 | 125.20 | 123.91 |
| 896,4096,4096 NN | 66.95 | 113.17 | 113.91 |
| 2048,4096,4096 control | 128.93 | 128.91 | 125.07 → **138.38 after control tuning** |

Against plain stock, ours wins on every graded shape (up to **3.41×**). Against the current default, the TN orientation is the standout: **3.34×** and **3.41×** on the two TN shapes, an orientation the override arm did not move in this harness. The holdout is 128,4096,4096 NN: ours **81.50** against override **83.49** (ratio **0.976**), after three honest attempts (the sweep winner, a full-pool per-rep sweep winner, and a Dec-11-basis A/B: ours 93.9 vs override 97.85). It is a 0.05 ms kernel where the two libraries' launch/workspace behaviour differs slightly; our pool's best was tried.

### What it means

We own a from-source hipBLASLt for gfx1201 whose default picks are our own sweep-verified winners, FP64-graded at stock parity. It beats stock everywhere graded and matches or beats the current stock+override default on 16 of 17 shapes — with the one deficit measured, attempted three ways, and reported rather than tuned around. The install decision followed the rule set before the run, not the size of the wins.

NOT RUN / open edges, labeled: PyTorch and llama.cpp callers against our build; the second TN stored-layout orientation against our build; long-run stability under sustained load (our sweeps ran minutes-scale only).

## 5. The full ROCm stack sweep — every remaining library, graded

### What was done

Every ROCm library not already covered by the earlier library work or the BLAS work was graded on gfx1010, gfx1201, and gfx1036, stock first, with side builds following the Build 2 pattern where the stock cell failed. Every harness name-asserted its device and was compiled multi-arch. `TENSILE_AUTO_GSU_ALGO=1` was set in every gfx1201 process. (hipTensor's sweep cell is not restated here; it is covered in the dedicated hipTensor section below.)

### Verdict

**No cell graded WRONG anywhere.** Where these libraries produce output, it matches the CPU anchor. The failure modes are absence, load-time refusal, and crashes — never silent corruption.

### Key numbers, by library

- **Healthy on all three chips, stock:** RCCL (1-device allreduce maxerr **0.000e+00** on all three; scope note: a single-rank allreduce is the identity map — multi-rank collectives were not graded), rocPRIM (reduce exact, rel **0.000e+00**), rocThrust (reduce and sort exact), hipCUB (DeviceReduce::Sum exact, rel **0.000e+00**), rocFFT direct layer (rel **6.685e-08** on all three, via the RTC path on gfx1010/gfx1036), hipFFTw (rel **6.044e-08** on all three).
- **rocWMMA:** PASS on gfx1201 (maxerr 1.192e-07, rel **5.677e-08**). On gfx1010 and gfx1036 it refuses the architecture at compile time, verbatim: `error: static assertion failed: Unsupported architecture`. A clean, honest gate — no code ships for those archs in rocWMMA, and it says so at compile time instead of crashing at run time.
- **Fixed by side builds in this sweep:** hipSPARSE gfx1010 (stock segfault → side **PASS**, rel **5.095e-08**, identical to the healthy stock-on-1201 accuracy; the gfx1036 cell still segfaults because the underlying rocSPARSE layer has no gfx1036 build on this box); rocSOLVER gfx1010 and gfx1036 (stock segfaults → side **PASS**, recon rel **3.219e-07** on both); RPP gfx1010 and gfx1036 (stock segfaults → side build librpp 3.3.0 **PASS**, **0/192 bad** on both, with the harness adapted to the new API); rocALUTION gfx1010 (stock segfault → side **PASS**, dot=130 on CPU and HIP backends; the gfx1036 cell still segfaults with the side build).
- **Healthy stock only on gfx1201 (plus the side fixes above):** RPP (stock **PASS**, 0/192 bad), MIGraphX (stock **PASS**, Relu err 0.0; the stock python GPU-compile path segfaulted on gfx1010 and gfx1036 — the from-source fix is §11 of this write-up), hiprand via stock rocRAND (gfx1201 **PASS**, mean 0.5003, var 0.0835; segfault in generate on gfx1010 and gfx1036 against stock rocRAND), MIVisionX/OpenVX (**PASS** on gfx1010 and gfx1201, interior **0/196 bad** — all 48 full-frame diffs are border pixels under VX_BORDER_UNDEFINED and were excluded from the grade; segfault at vxVerifyGraph on gfx1036).

> [NOTE: This bullet's label says "Healthy stock only on" the newest chip, but the MIVisionX/OpenVX entry inside it reports **PASS** on the older RDNA card as well; left as written.]
- **Clean failure, not a crash:** hipSPARSELT returned the same clean error on all three chips at the tested shape — `hipSPARSELt error(Err=10) : There are no solutions for this problem size`. The full diagnosis is §10 of this write-up.
- **Not installed at all in stock ROCm 7.2.4:** rocJPEG, rocDecode, rocSHMEM, hipDNN — no `.so`, no headers, find empty. hipDNN's source project exists in the pinned monorepo but was never installed by this ROCm build. rocSHMEM and hipDNN were built later in this same program (§6 and §8); at sweep time there was no source tree on the box for rocSHMEM or MIGraphX.
- **rocRoller:** internal to hipBLASLt — no standalone consumer API in the install; exercised by Build 4's hipBLASLt grades. **Composable Kernel:** present as headers and static libraries; a standalone TU attempt failed in its headers (the same failure pinned down in the hipTensor section below); consumed via other libraries' paths.

### What it means

The sweep drew the map the rest of the program worked from: which libraries were healthy, which were hollow per chip, which were absent entirely, and which failures were clean refusals rather than crashes. Four libraries that crashed on the 5700 XT were fixed by side builds inside the sweep itself.

## 6. hipDNN — the library AMD's packaging never built

### What was missing

hipDNN was **NOT INSTALLED** on any chip in stock ROCm 7.2.4: no headers, no `.so`. But its source project sits in the pinned rocm-libraries monorepo — AMD's packaging simply never built it. At the pinned commit (a834f96043ac2870fb4a1037cf968b60b1546725), the tree carries backend 0.6.0, frontend 0.7.0, plugin_sdk 1.2.0.

There is no GPU_TARGETS mechanism in the project: hipDNN core is host C++, and GPU execution is delegated to engine plugins loaded at runtime. There is no production (e.g. MIOpen) engine plugin in this tree. The one real GPU execution path in-tree is `samples/example_engine_plugin`: a plugin implementing a naive HIP ConvForward kernel and a ReLU kernel, compiled per device via HIPRTC at runtime.

### What was built

Out-of-tree build into the side prefix `/home/cory/hipdnn-gfx1201-1010-install` (29 MB; libhipdnn_backend.so = 3,134,872 B), source tree untouched. BUILD_RC=0 in one slice (~1 min, 109 host TUs). The example plugin was built against the side install and used from its build directory; it was not installed anywhere. Three configure attempts preceded the successful one — the first errors were a missing clang-format (fixed with the project's own `-DENABLE_CLANG_FORMAT=OFF`) and a missing flatbuffers (fixed with `-DALLOW_FETCH_DEPS=ON`, exactly as the error instructs).

Load probe: dlopen of the side library, `hipdnnCreate` st=0 and `hipdnnDestroy` st=0 on both cards — PROBE_PASS on gfx1201 and gfx1010.

### Verdict

**built + loads + correct on both cards.**

### Key numbers

Convolution grade through the public frontend graph API with the example plugin's `EXAMPLE_PROVIDER_CONV_FWD_ENGINE`, against an in-harness CPU FP64 reference:

- gfx1201: `MAX_ABS_ERR=1.434237e-07 MAX_REL_ERR=5.215406e-07` — GRADE_PASS
- gfx1010: `MAX_ABS_ERR=1.434237e-07 MAX_REL_ERR=5.215406e-07` — GRADE_PASS

Identical errors on both chips — expected, because both run the same FP32 math from the plugin's naive kernel, compiled per chip at runtime via HIPRTC. The vendor sample also completed all three scenarios on both chips (SAMPLE_RC=0), including ConvForward output exactly {54, 63, 90, 99} against its hardcoded CPU expectation.

Stock-untouched verification: the whole-tree hash of /opt/rocm was identical before configure, after install, and at close; `/opt/rocm/lib/libhipdnn*` still does not exist.

### What it means — with the honest scope

What is proven: the hipDNN backend and frontend from the pinned tree build, install, load, and execute a real convolution correctly on both cards, through the project's own example engine plugin. What is NOT proven: any production engine — there is no MIOpen-backed hipDNN engine plugin in this tree, so hipDNN here has no optimized kernels. The naive HIPRTC kernel is a correctness vehicle, not a performance one, and no performance numbers are claimed.

## 7. hipTensor — a CDNA library in substance: the shipped build exits at load, the from-source build loads on gfx1201 and cannot compute

### Failure A — the shipped library (gfx1201)

A minimal caller that prints its device name and then dlopens the stock library never returns from the dlopen on the RX 9070 XT:

```
MAIN_START
DEV0 AMD Radeon RX 9070 XT arch=gfx1201 getdev=0
DLOPEN_PATH /opt/rocm/lib/libhiptensor.so
RUN_RC=1
Cannot proceed: unsupported host device detected. Exiting.
```

The exit happens **inside dlopen**, in a load-time initializer, before `hiptensorCreate` or any other API call. The string `Cannot proceed: unsupported host device detected. Exiting.` exists in exactly one library under `/opt/rocm/lib`: libhiptensor itself (225,921,376 B). Its NEEDED list is only libamdhip64, libstdc++, libm, libgcc_s, and libc — there is no CK shared library in the chain, so any CK host-side check is compiled into libhiptensor itself. A control dlopen of libamdhip64 alone in the same probe loads clean.

What the shipped binary contains, by strings: gfx90a=41, gfx942=1, gfx950=1, gfx1201=1 — the single-occurrence counts are consistent with an arch-name table; the only arch with substantial content is gfx90a. There is **no gfx1010 content of any kind** in the shipped library. In substance, the shipped ROCm 7.2.4 hipTensor is a CDNA (gfx90a-class) library whose load-time guard rejects this box's newest chip. The exact predicate the initializer tests is **unproven** — the evidence localizes the exit to libhiptensor's load-time initialization; it does not identify what device property it rejects.

### Failure B — the from-source build, and the gfx1010 root cause

The source is present in the pinned tree at a834f96043ac2870fb4a1037cf968b60b1546725. Reproducing the build with gfx1010 in the target list dies in the installed CK headers, first error verbatim:

```
/opt/rocm-7.2.4/lib/llvm/bin/../../../include/ck/utility/amd_buffer_addressing_builtins.hpp:32:48: error: use of undeclared identifier 'CK_BUFFER_RESOURCE_3RD_DWORD'
```

(the same error appears at lines 47, 60, 72). The build compiles against the **installed** CK — version **1.2.0** — not the tree's own CK headers; whether the tree's sibling CK headers would behave differently was not tested.

The mechanism is fully identified. The macro is defined in `/opt/rocm/include/ck/ck.hpp` lines 79–87: the host pass defines it; the `__gfx803__`/`__gfx900__`/`__gfx906__`/`__gfx9__` branch defines it; the `__gfx103__` branch defines it; the `__gfx11__`/`__gfx12__` branch defines it. A gfx1010 device pass predefines only `__gfx1010__` — **no branch in the chain can match it**, so the macro is undefined exactly there. Per-arch compile probes of a TU including only `ck/utility/common_header.hpp` against the installed CK: gfx1010 **FAIL** with the exact error above; gfx1201 **PASS**; gfx942 (control) **PASS**.

Context from the trees: hipTensor's own defaults are `gfx90a:xnack+;gfx942:xnack+;gfx950:xnack+` — CDNA data-center targets only. CK's default target list includes gfx1201 and omits gfx1010; gfx1010 is not listed as unsupported either — it is simply absent.

**gfx1010 verdict: blocked-with-reason at the CK layer.** Patching the ck.hpp chain is conceivable but unproven and likely insufficient: it would only get compilation past this header, into instance translation units written for MFMA hardware RDNA1 does not have. The credible route, if hipTensor on the 5700 is ever actually needed, is a shim implementing hipTensor's contraction entry points over hipBLASLt, which runs correctly on gfx1010. Nothing in the current stack consumes hipTensor, so this blocks nothing downstream.

### The from-source gfx1201 build — loads, cannot compute

The gfx1201 build completed: BUILD_RC=0 in one slice, ~18 min, all 344 gfx1201 translation units, 0 errors. Installed into the side prefix (159M; libhiptensor.so.0.1 = 166,290,952 B). Stock `/opt/rocm` verified untouched by sha256 before and after.

Load probe on the RX 9070 XT, name-asserted: **DLOPEN OK, hiptensorCreate st=0, hiptensorDestroy st=0.** The shipped library's load-guard exit does not fire in the from-source build.

The grade attempt (GEMM-shaped contraction M=N=K=128, CPU FP64 reference harness) never reached an execution:

1. **FP32 compute:** all descriptors st=0; `hiptensorCreateContraction` = **8 (ARCH_MISMATCH)** for both FP16-in and FP32-in cases. Root cause at source: `HipDevice::matrixCoreSupport` admits gfx1201 **only** for HIPTENSOR_COMPUTE_DESC_16F / 16BF; the 32F list is gfx908/gfx90a/gfx942/gfx950/gfx1250/gfx1251 only. FP32-compute contractions are gated to CDNA-class archs by design in this version.
2. **16-bit compute:** with COMPUTE_DESC_16F and COMPUTE_DESC_16BF, `hiptensorCreateContraction` = **0** for both, and `hiptensorEstimateWorkspaceSize` = 0 — but `hiptensorCreatePlan` = **13 (EXECUTION_FAILED)** for both.
3. Not a workspace problem: CreatePlan with a 256 MB workspace limit still returns 13.
4. Not a preference problem: CreatePlan returns 13 under all four preference variants tried.
5. Mechanism at source: plan selection queries the registered ContractionSolution instances, and the selection specializations demand hard-coded XDL kernel names, returning EXECUTION_FAILED when no such registered candidate is found. The instances this build compiled are the XDL (MFMA) CK contraction family — the CDNA matrix-core family. The built library's strings confirm the family present: **70,092** occurrences of `DeviceContractionMultipleD_Xdl`. None of them admits gfx1201, an RDNA4 part whose matrix path is WMMA, not MFMA.

### Verdict

**gfx1201 (RX 9070 XT): BUILT + INSTALLED + LOADS, CANNOT COMPUTE — grade FAIL at plan stage.** No contraction ever ran, so no grade error numbers exist. This is not "loads but computes wrong" — it never computes. Making it compute on gfx1201 would require RDNA/WMMA contraction instances that do not exist in this tree — a write-from-scratch kernel effort, not a build fix.

**gfx1010 (RX 5700 XT): blocked-with-reason at the CK layer**, mechanism above.

## 8. rocSHMEM — built out for the multi-PC direction; cross-device communication demonstrated, asymmetric

### What was missing

rocSHMEM was **NOT INSTALLED** on any chip in stock ROCm 7.2.4 — no headers, no `.so`, find empty — and no source tree existed on the box. It was built out in full, not as a token attempt, on Cory's ruling: home multi-PC setups linked over USB-class interconnects (USB4/Thunderbolt-style) are the direction, and SHMEM-style communication is the layer that lets separate machines act as one. Two distinct upstream configurations and both API surfaces were worked before the verdict was settled.

Upstream's own support envelope is stated plainly by the finished install itself: rocshmem_info reports Version 3.2.0, ROCm 7.2.4, Open MPI 5.0.12, `System Arch: gfx1201`, **`Supported System Arch: No`**. Upstream tests rocSHMEM only on MI250X/MI300X/MI350X. Everything below was achieved on hardware upstream does not support; the failures are equally specific.

### What was built

Source cloned from github.com/ROCm/rocSHMEM at branch `release/rocm-rel-7.2` @ 61f20f3493f3d6bf8f9ac7e569705e2ff62b7663 (rocSHMEM 3.2.0). The real gate was dependencies: the README requires a ROCm-aware Open MPI (≥5.0.6) and UCX (≥1.17) built `--with-rocm`; the box's apt OpenMPI 4.1.6 / UCX 1.16 are neither ROCm-aware nor new enough. Both were built from source into `~/rocshmem-deps` (914 MB, side, opt-in only): UCX **1.17.0** and Open MPI **5.0.12rc1**.

Both configurations built clean on the first try (configure RC=0, build RC=0, install RC=0), with `-DGPU_TARGETS=gfx1201;gfx1010` passed explicitly — upstream's DEFAULT_GPUS includes gfx1201 but not gfx1010. The finished Config A library contains both archs' code objects (strings: 28× gfx1010, 29× gfx1201 in librocshmem.a), so the gfx1010 failures below are not a missing-code-object build miss.

- **Config A — `ipc_single`** (USE_IPC=ON, USE_SINGLE_NODE=ON, GDA/RO OFF): installed at `/home/cory/rocshmem-gfx1201-1010-install` (4.6 MB; librocshmem.a = 4,273,500 B).
- **Config B — `ro_ipc`** (USE_RO=ON + USE_IPC=ON): installed at `/home/cory/rocshmem-ro-install` (5.2 MB; librocshmem.a = 4,981,274 B).
- **GDA: not attempted.** This box has no supported NIC — no Mellanox/Broadcom/Pensando RDMA adapter exists in the machine. That is a hardware absence, not a configuration choice.

### Verdict

- **gfx1201 (RX 9070 XT): built + loads + init/teardown PASS + full put/get PASS** — device API and host API, solo and cross-device, every phase BAD=0.
- **gfx1010 (RX 5700 XT): built + loads + init/teardown PASS; communication PARTIAL** — host-API put works both directions and its heap is fully reachable from the 9070, but the RDNA1 device-side put path moves no data, and a GET executed by gfx1010 fails in every configuration and API tried.
- **Cross-device (the headline grade): DEMONSTRATED, asymmetric** — real put/get round-trips between the two cards with far-side verification pass in 3 of 4 phase/direction cells via the host API (and 2 of 4 via the device API); the failing cell is specifically "gfx1010 executes a get."

### Key numbers

The grade harness ran an MPI world of 2 ranks, card identity name-asserted in-process in every run. Each phase moves **16,384 bytes** (4,096 int32) with a distinct pattern; the receiving side verifies every value. Init/teardown PASS on both cards in both configurations, solo and in the 2-PE world; `rocshmem_malloc` from the symmetric heap works on both cards.

Transfer matrix (BAD = wrong values out of 4,096):

| Phase | A: device API | A: host API | B: device API | B: host API |
|---|---|---|---|---|
| PUT 0→1 (9070 puts into 5700 heap; verified on 5700) | **PASS 0** | **PASS 0** | **PASS 0** | **PASS 0** |
| PUT 1→0 (5700 puts into 9070 heap; verified on 9070) | FAIL 4096 | **PASS 0** | **CRASH** | **PASS 0** |
| GET 1←0 (5700 gets from 9070 heap) | FAIL 4096 | FAIL 4096 | (not reached — crash) | FAIL 4096 |
| GET 0←1 (9070 gets from 5700 heap) | **PASS 0** | **PASS 0** | (not reached) | **PASS 0** |
| Solo self-put, gfx1201 | **PASS 0** | — | — | — |
| Solo self-put, gfx1010 | FAIL 4096 | **PASS 0** | **CRASH** | — |

Verbatim failure evidence: Config A device API cross run printed `PUT_0_TO_1 ... BAD=0`, `PUT_1_TO_0 ... BAD=4096`, `GET_1_FROM_0 ... BAD=4096`, `GET_0_FROM_1 ... BAD=0`, `XGRADE ... TOTAL_BAD=8192 XGRADE_FAIL` — no HIP error; the gfx1010 device kernels return success and move nothing. Config B device API on gfx1010 is strictly worse: the self-put's synchronization returns `HIP_ERR an illegal memory access was encountered` and MPI_Abort kills the run. GET 1←0 fails identically (BAD=4096, destination untouched) in Config A device API, Config A host API, and Config B host API.

The reading of the matrix: the IPC symmetric-heap mapping itself works in both directions — the 9070 can put into and get from the 5700's heap, and under the host API the 5700 can put into the 9070's heap, all verified value-for-value. What does not work is code executing on RDNA1: its device-side put is a silent no-op under IPC and a crash under RO, and its get fails through every path tried.

Stock-untouched verification: the whole-tree hash of /opt/rocm was identical before the first job and at close; `/opt/rocm/lib/librocshmem*` still does not exist.

### What it means for multi-PC over USB

Grounded in what this source actually requires, layer by layer:

- **Same machine (what was graded here):** the IPC backend needs nothing but HIP IPC — GPUs in one OS instance exchanging `hipIpcMemHandle_t`s, bootstrapped over MPI, mapping each other's symmetric heaps. The data path is the PCIe/XGMI fabric the driver already exposes. This leg works today on this box, with the RDNA1 caveats above.
- **Across machines, RO backend:** inter-node communication is MPI + UCX over an RDMA fabric. Upstream's only officially supported configuration is Open MPI + UCX with a **CX7 InfiniBand adapter**; GPU buffers move via RDMA verbs, so the NIC must be able to read/write GPU memory (GPUDirect-RDMA class behavior) and UCX must have a working ROCm + verbs transport for it.
- **Across machines, GDA backend:** stricter still — the GPU itself posts work-queue entries to the NIC, which requires a supported vendor RDMA NIC (Mellanox mlx5 / Broadcom bnxt / Pensando ionic in this tree) with device-side queue access. No NIC, no GDA — by construction.
- **What a USB4/Thunderbolt-linked setup would have to provide:** (1) an IP/RDMA path over the USB link that UCX can drive — over plain IP-over-Thunderbolt, UCX falls back to TCP, functional for the MPI bootstrap and the RO proxy path in principle, but TCP copies through host memory and gives up the GPU-direct data path; (2) PCIe peer-to-peer through the tunnel, if the fast path is wanted — whether GPU↔NIC (or GPU↔GPU) P2P DMA survives the tunnel is an empirical question, the same question one level further out as the single-box P2P gate; (3) a verbs-class NIC on the far side for GDA — GDA cannot ride a generic USB network interface at all.

Honest bottom line: on today's source, the realistic cross-machine rocSHMEM story over USB-class links is **RO-over-TCP (slow, host-staged) as the floor**, with anything faster gated on P2P DMA surviving the USB4/PCIe tunnel — an empirical question, not a documentation one. The single-box IPC grade is the foundation either way: the SHMEM programming model, the symmetric heap, and the build all work on Cory's actual consumer cards (9070 fully; 5700 with the host-API put path).

## 9. rocSHMEM latency — the split-inference retest is not worth building

### What was measured

Latency and effective bandwidth for every rocSHMEM path the build-out proved works — 9070→5700 put (device API + host API), 9070 gets from 5700 (device API + host API), 5700→9070 host-API put — against two baselines at identical sizes in the same session: hipMemcpy peer-to-peer (both directions) and host-staged copy through a pinned host buffer (the marshaling-yard path). Sizes: 64 B, 256 B, 1 KB, 4 KB, 16 KB, 64 KB, 256 KB, 1 MB, 4 MB, 16 MB. Within each size, all paths were measured in round-robin rounds in the same session, and the reported number is the median of the per-round per-op times. Every path/size passed a correctness gate before timing — source filled with a distinct pattern, destination poisoned, one transfer, far side verifies every value; a path/size that failed was marked INVALID and not timed.

Clocks sat at low idle levels throughout (after run 1: RX 9070 XT sclk level 1, 777 MHz, 42 W, PCIe 32.0 GT/s x8; RX 5700 XT sclk level 1, 800 MHz, 33 W, PCIe 16.0 GT/s x8). These are NOT boost-clock numbers; the same-session interleaving is what protects every ratio below.

### Verdict

**A SHMEM-path split-inference retest is NOT worth building on this evidence.** The one fast SHMEM path is a host-driven call at a lower bandwidth ceiling than the plain hipMemcpy path the current runtime already uses; the device-side API — the only surface usable inside the per-token path — is two to three orders of magnitude slower than hipMemcpy; and the host-API get does not verify at ≥1 KB, so a get-based design is out entirely. If a split-inference retest is ever built, the transport these numbers point to is plain hipMemcpy P2P, which is already the incumbent — there is no SHMEM-shaped improvement waiting to be collected.

### Key numbers

- **SHMEM host-API put (both directions): the only SHMEM path worth a number.** Verifies clean at every size. Flat ~1.1–1.3 GB/s ceiling — it behaves like a CPU-driven staged copy inside the library — but genuinely low latency at small sizes: **3.1 µs at 64 B, 6.1 µs at 4 KB, 13.2 µs at 16 KB, 51.5 µs at 64 KB, 204.4 µs at 256 KB**. It beats hipMemcpy P2P below ~32 KB, because hipMemcpy carries a ~16 µs fixed floor in this session.
- **SHMEM device-API put/get (9070-executed): CORRECT but unusably slow.** Verifies clean at every size, single-thread and cooperative (run 2 drove the API with all 256 threads of a block calling putmem/getmem, the way the API is meant to be driven — coop put 0.033–0.035 GB/s, coop get 0.020–0.021 GB/s, identical to the single-thread numbers). Flat **0.033 GB/s** (put) / **0.021 GB/s** (get) — roughly 30 µs per KB, every KB, at every size. A 256 KB transfer takes 7.9 ms by device put. The crawl is a property of this IPC device path on this hardware pair, not of the harness's thread count.
- **SHMEM host-API get (9070-executed): DOES NOT VERIFY at ≥1 KB — not timed, not trustworthy.** Run 1 (host-filled source): valid only at 64/256 B; at 1 KB every value wrong (256/256); above that, a scattered few-hundred wrong values per transfer. Run 2 (device-kernel-filled source): valid at 1 KB (and fast — 1.2 µs), but still exactly 4 wrong int32 values at every size ≥16 KB. Two fill methods, two different failure shapes, zero sizes ≥16 KB fully clean. Series 2's "host get passes" grade (16 KB, both ranks filling identical patterns — a masking pattern this series deliberately did not repeat) does not survive the stricter harness. A get-based design cannot be built on this.
- **hipMemcpy P2P baseline: the fastest transport measured at ≥64 KB** — 7.429 GB/s at 256 KB, 11.124 GB/s at 1 MB, 13.335 GB/s at 4 MB, 11.845 GB/s at 16 MB (0→1) — with a ~16 µs (0→1) / ~17–24 µs (1→0) fixed floor at small sizes.
- **Host-staged baseline (pinned):** ~98 µs floor at ≤16 KB in this session, scaling to ~8 GB/s at 4–16 MB. It beats every SHMEM path at ≥64 KB except being ~even with host put at 64 KB.

At MoE-relevant sizes (a few KB to a few hundred KB — the per-token expert-transfer range): the best SHMEM path, host-API put, runs **6.1 µs at 4 KB, 13.2 µs at 16 KB, 51.5 µs at 64 KB, 204 µs at 256 KB** (~1.24–1.28 GB/s). hipMemcpy P2P in the same interleaved session: 16.2 / 16.7 / 20.4 / 35.3 µs. Host-staged: 98.5 / 102.8 / 44.0 / 124.7 µs. So in the MoE range the SHMEM host put beats the host-staged path everywhere and beats hipMemcpy only at the small end (≤16 KB); from 64 KB up, plain hipMemcpy is 2.5–5.8× faster than the best SHMEM path. The device-API path costs 146.3 µs at 4 KB and 7.9 ms at 256 KB — not a contender at any MoE size.

The crossover, direct SHMEM vs host-staged, sits between 16 KB and 64 KB: below it the SHMEM host-API put is faster than host-staged by ~7–30× at the smallest sizes (3.1 µs vs 98.0 µs at 64 B; 13.2 µs vs 102.8 µs at 16 KB); above it the host-staged path wins and keeps winning (44.0 vs 51.5 µs at 64 KB; 2,081 vs 13,186 µs at 16 MB), because the SHMEM host put is capped at ~1.27 GB/s while the staged copy scales to ~8 GB/s.

### What it means

The December split-run finding was that any second device in the per-token path cost ~20 tok/s with expert offload — a per-token latency/serialization cost. These numbers undercut, not support, revisiting that with SHMEM semantics. The narrow real finding — host-API put latency of ~3–13 µs for ≤16 KB messages, beating hipMemcpy's ~16 µs floor — is a ~10 µs-per-op edge on host-issued small messages only; it does not change the per-token math.

## 10. hipSPARSELT diagnosis — genuinely no solutions on either consumer card

### The question

The stack sweep ran hipSPARSELT's upstream example and got the same clean error on every chip: `hipSPARSELt error(Err=10) : There are no solutions for this problem size`. Was that test non-conforming — wrong input shape, dtype, or sparsity pattern for what this library requires — or does hipSPARSELT genuinely offer no solutions on consumer RDNA archs? Settled by experiment against the stock library; no from-source build was needed or attempted.

Status-code key, from the installed headers: **10 = HIPSPARSE_STATUS_NOT_SUPPORTED**; 0 = SUCCESS; 3 = HIPSPARSE_STATUS_INVALID_VALUE.

### What the library actually requires

Upstream's own README describes the library as "AMD sparse **MFMA matrix core** support." Exactly one sparsity mode exists in this version: `HIPSPARSELT_SPARSITY_50_PERCENT` — 2:4 for half, bfloat16, and int. Rows and cols must be multiples of 8. The documented call order reaches `hipsparseLtMatmulAlgSelectionInit`, where the library loads `TensileLibrary_lazy_<arch>.dat` for the current device arch and picks a kernel. No database for the arch → no solutions → status 10 at this step.

Upstream's supported-architectures list (BASE/SUPPORTED) is **gfx942, gfx950, gfx1250, gfx1250-strict** (plus xnack variants). No RDNA arch of any generation is on the list.

The installed kernel database, counted: `/opt/rocm/lib/hipsparselt/library/` holds 201 files, 150 MB — **gfx942 = 83 files, gfx950 = 115 files. Zero gfx1201, zero gfx1010**, and zero of every other arch. The only lazy loaders present are `TensileLibrary_lazy_gfx942.dat` and `TensileLibrary_lazy_gfx950.dat`.

### The sweep test's one real defect — corrected here

The sweep ran the upstream example with no arguments, and its record labeled the run 128×128×128. The example's source defaults are `DIM1 127`, `DIM2 128`, `DIM3 129` — so the default run was **m=127, n=128, k=129**. Both 127 and 129 violate the multiple-of-8 rule, so that run failed at *descriptor init* (status 10, with the library printing `row and col must be a multiple of 8`) and never reached a solution search at all. Everything else in the example is conforming: FP16 in/out with `HIPSPARSELT_COMPUTE_32F`, structured descriptor with 50% sparsity, the sparse matrix produced by the library's own prune call, COL order, alignment 16. Non-conforming in detail — and, as the experiments show, irrelevant to the outcome.

### Verdict

**gfx1201: GENUINELY NO SOLUTIONS. gfx1010: GENUINELY NO SOLUTIONS.** Eleven fully-conforming cases per chip were run — FP16, BF16, and INT8; STRIP and TILE prune patterns; sparse A and sparse B; 64³, 128³, 256³, and 1024³; batch 2 — and all eleven per chip pass descriptor init and matmul-descriptor init and fail at algorithm selection with status 10. (A twelfth case, FP32/TF32, was rejected even earlier, at matmul-descriptor init — the TF32 path is not offered by the HIP backend here.)

At every algorithm-selection failure the library prints, verbatim (per arch):

```
hipsparselt_error: Cannot read /opt/rocm-7.2.4/lib/hipsparselt/library/TensileLibrary_lazy_gfx1201.dat: Illegal seek
hipsparselt_error: Could not load /opt/rocm-7.2.4/lib/hipsparselt/library/TensileLibrary_lazy_gfx1201.dat
hipsparselt_error: Could not initialize Tensile library
There are no solutions for this problem size
```

(same with `gfx1010` substituted on the 5700 XT).

One more measured fact: the documented order reaches prune only after a successful algorithm selection, so prune-check could not be exercised in-flow. As a side probe, a variant harness called `hipsparseLtSpMMAPrune` before algorithm selection (FP16 and BF16, 128³, both chips): **the prune call segfaults (RC=139) on both chips** — the library's own conforming-input producer is itself unusable on these archs. It does not change the verdict; the in-flow failure at algorithm selection already settles it, cleanly and with a status code.

### What it means

The mechanism is proven, not inferred: the solution search is keyed to a per-arch Tensile database file; the installed database ships gfx942/gfx950 files only; the library's own stderr names the missing `TensileLibrary_lazy_<arch>.dat`; and upstream's supported-architectures list confirms this is by design. hipSPARSELT is a CDNA sparse-MFMA library. RDNA has no sparse MFMA matrix cores for it to target (RDNA4's WMMA is a different instruction family this library does not use), and no from-source rebuild can change that without writing RDNA sparse kernels upstream does not have — its build system refuses non-listed targets. No case ever reached plan execution, so there is no matmul output to grade against the CPU FP64 reference. That absence is the result. FP8/BF8 cases were not run: upstream documents them as gfx950-only, so on these archs they are non-conforming by definition.

## 11. MIGraphX for gfx1010 — the stock segfault does not occur in the from-source build

### What was broken

In the stack sweep, stock MIGraphX segfaulted on gfx1010 in the python GPU-compile path. Re-confirmed on the day of this build: the sweep's python Relu program on gfx1010 still dumps core, **RC=139** — stock is unchanged and still broken on the 5700. (The side build has no python bindings, so the literal python entry point was not re-run against it; the crash was in GPU compile, which is the path graded.)

### What was built

Source: ROCm/AMDMIGraphX at branch `release/rocm-rel-7.2` @ dd11a7555dcd1b464c77aeac051cc703317301fc — exactly tag `rocm-7.2.4^{}`, the same commit the stock install was built from (stock migraphx-driver reports version `2.15.0.20250912-17-221-gdd11a7555`; MIGraphX version in-tree: 2.15.0). Built with `GPU_TARGETS` gfx1010 ONLY, MLIR OFF, ComposableKernel OFF, Python OFF, MIOpen and rocBLAS/hipBLASLt kept ON. Grade vehicle: the internal C++ API plus `migraphx-driver`.

Two configurations were needed. Config A (deps built with system gcc) built and installed, but the installed driver's ONNX parse segfaulted inside protobuf — the gcc-built protobuf v30 was ABI-incompatible in practice with the ROCm-clang-built MIGraphX objects. Config B rebuilt abseil and protobuf with ROCm clang/clang++ (the compiler MIGraphX itself uses): full rebuild **616/616, RC=0**, install RC=0.

Four small source patches were required, all in `src/targets/gpu/mlir.cpp`, `git diff --stat` = 1 file, 7 insertions: wrapping an MLIR header include in `#ifdef MIGRAPHX_MLIR`, and adding four MLIR-off stubs (`is_module_fusible` returning false, plus empty `adjust_param_shapes`, `dump_mlir_to_file`, and `dump_mlir_to_mxr`) matching the pattern of the upstream stubs already in that block. Returning false/empty is semantically "MLIR fusion unavailable," which is the truth of an MLIR-off build. Final `ldd -r libmigraphx_gpu.so` undefined-symbol count = 0. Side install: /home/cory/migraphx-gfx1010-install (154 MB). Stock `/opt/rocm` untouched — the stock libmigraphx files still carry their install-era mtime.

> [NOTE: The paragraph above says "Four small source patches were required" but then lists one include wrap plus four stubs; the count is unclear. Left as written.]

### Verdict

**PASS — MIGraphX built from source for gfx1010, compiles and runs correctly on the 5700 XT.** The stock build's gfx1010 segfault does not occur in the side build.

### Key numbers

Grades on the RX 5700 XT, name-asserted, references computed in FP64 (numpy):

| Case | Result | Numbers |
|---|---|---|
| Relu [2,3] (the sweep's graph) | **PASS** | max abs err **0.0**, max rel err **0.0** (exact) |
| MatMul+Add+Relu chain [2,4]@[4,3]+[3] | **PASS** | max abs err **2.38418579e-07**, max rel err **9.70935813e-08** |
| migraphx-driver verify (gpu vs ref target), Relu | **PASS** | "MIGraphX verification passed successfully." |
| migraphx-driver verify, chain | **PASS** | "MIGraphX verification passed successfully." |

One dependency note, stated plainly: the chain case's `dot` routes through rocBLAS. Against stock rocBLAS the run aborts verbatim with `rocBLAS error: Cannot read /opt/rocm-7.2.4/lib/rocblas/library/TensileLibrary.dat: Illegal seek for GPU arch : gfx1010` — stock ships no gfx1010 Tensile data. The passing chain grade therefore ran against this program's earlier side rocBLAS gfx1010 install. The Relu grade needs no BLAS and passes against the stock versions of everything else. MIGraphX's own kernels (hiprtc-compiled for gfx1010 at program-compile time) are what both grades exercise.

### What it means — with the honest scope

This proves: the upstream 7.2.4-lineage MIGraphX source builds for gfx1010 (with MLIR and CK off and four small MLIR-off stub fixes), and its GPU target compiles and correctly executes a one-op Relu graph (exact) and a three-op MatMul+Add+Relu chain (FP32-grade accuracy) on the real 5700 XT, with the library's own verify also passing. It does NOT prove: the full operator set, the MLIR fusion path (disabled — rocMLIR was not built), CK JIT kernels (disabled), MIOpen convolution paths, the python bindings (not built), or any performance claim. GEMM-shaped work additionally depends on a gfx1010-capable rocBLAS, which stock does not ship and this program's earlier side build supplies.

---

## The bottom line

Across one day of graded work on one consumer rig: four hollow libraries made correct on a card the stock stack crashes on; a fifth library built that the packaging never shipped at all; a model compiler that segfaulted now running correctly from source; two cards exchanging verified data through a communication library upstream supports only on datacenter hardware; and a set of honest negatives kept at full size — a packed kernel at parity, a bigger model file that loses, a tensor library that loads and cannot compute, a sparse library with genuinely no solutions on either card, and a communication path too slow for the job it was measured for. Every build sits in a side prefix. Stock ROCm 7.2.4 is untouched, and every number above traces to a test record that stands alone.

*Not duplicated here: the PR #17735 comment and the profile README already exist as drafts in DRAFTS.md.*
