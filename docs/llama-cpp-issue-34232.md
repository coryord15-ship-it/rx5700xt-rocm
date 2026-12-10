# DRAFT — llama.cpp bug report: `llama-speculative --spec-type draft-mtp` access-violates in `llama_init_from_model`

**Status: FILED Dec 9, 2026, 3:33 PM EST** (Cory approved "file it as-is") — live as issue #34232: https://github.com/ggml-org/llama.cpp/issues/34232 — opened by coryord15-ship-it, labeled bug-unconfirmed. The GitHub App connector could not post to ggml-org's repo (403), so it was filed through the website; the issue used the repo's "Bug (model use)" template with the approved title verbatim and the approved body verbatim in the main field. A watch cron (llama-cpp-issue-34232-watch, every 2 h, silent unless something changes) is on it per Cory's Dec 9 order. Written Dec 9, 2026 from the project's own test records (tests 12, 13, 45).

---

## Title

`llama-speculative --spec-type draft-mtp` crashes with access violation (0xC0000005) in `llama_init_from_model` — reproduces on two independent builds

## Summary

`llama-speculative` with `--spec-type draft-mtp` and an official, verified MTP sidecar crashes before generating anything: exit code `3221225477` (0xC0000005, access violation), on every run, in `llama_init_from_model` reached through `common_fit_params`. The same target model run alone through `llama-cli` works fine (38.61 tok/s), and the crash reproduces identically on two independent builds — a prebuilt ROCm binary and a from-source build at upstream commit `5e01c72` — so it is not a packaging defect. The draft file is verified good (18 tensors, full-draft set, vocab 248320), and disabling the fit pass does not change the crash.

## Repro

Target model: `Qwen3.8-27B-UD-IQ4_XS.gguf` (14,252,845,984 bytes, unsloth)
Draft model: official MTP sidecar `mtp-Qwen3.8-27B-Q4_0.gguf` (1,369,590,656 bytes, from the target's own repo — verified: 18 tensors including all 4 `nextn` tensors, vocab 248320, arch `qwen35`)

```cmd
llama-speculative.exe -m Qwen3.8-27B-UD-IQ4_XS.gguf -md mtp-Qwen3.8-27B-Q4_0.gguf ^
  --spec-type draft-mtp -ngl 99 -c 4096 -n 128 -dev ROCm1 -p "<prompt>"
```

Also reproduced with the draft pinned to a second device (`--device-draft ROCm0`, an RX 5700 XT) — same crash, same place, before any device split could matter.

Control that works, same binaries, same target:

```cmd
llama-cli.exe -m Qwen3.8-27B-UD-IQ4_XS.gguf -ngl 99 -c 4096 -n 128 -dev ROCm1 -p "<prompt>"
```

→ 38.61 tok/s, 3/3 runs clean.

## Expected vs actual

Expected: the MTP sidecar drafts for the target and `llama-speculative` reports token generation and an acceptance rate.

Actual: the process exits with `3221225477` (access violation) during model init, on all 6 speculative runs across both arms (draft on the same GPU, draft on the second GPU). No tokens generated, no acceptance stats, no speedup to measure.

## Environment

- OS: Windows 11 Pro 26H2, build 26300.9974
- GPUs: AMD Radeon RX 9070 XT 16 GB (gfx1201, driver 32.0.32029.2010) and AMD Radeon RX 5700 XT 8 GB (gfx1010, driver 32.0.21045.29003); `llama-speculative --list-devices` names them ROCm1 and ROCm0 respectively
- Build 1 (prebuilt): lemonade ROCm build b1392 — crashed identically (first seen Dec 9, 2026, jobs 20261209-101432 and 20261209-103128)
- Build 2 (from source): upstream llama.cpp commit `5e01c729d7460409158a8b3c7e97c2056106d4de`, ggml 1.2.0, built Dec 9, 2026 with HIP archs `gfx1201;gfx1010` against the ROCm 10.3 nightly SDK (`torch 2.16.0a0+rocm10.3.0a20261123`, HIP 7.18.26466) — crashed identically (job 20261209-145239, test 45)
- The from-source build itself is verified working: all four binaries (`llama-cli`, `llama-speculative`, `llama-server`, `llama-bench`) answer `--help` rc=0 and `--list-devices` names both cards

## Stack trace (from-source build, identical on all 6 runs)

```
#3  llama.dll+0x41dae
#4  llama.dll+0x418bc
#5  llama.dll+0x416be
#6  llama_model_rope_type (llama.dll+0x2865a7)
#7  llama_get_memory (llama.dll+0x16b201)
#8  llama_get_memory (llama.dll+0x16a21d)
#9  llama_get_memory (llama.dll+0x16a0c1)
#10 llama_get_memory (llama.dll+0x1687c8)
#11 llama_chat_builtin_templates (llama.dll+0x166c05)
#12 llama_init_from_model (llama.dll+0x17693e)
#13 common_get_device_memory_data (llama-common.dll+0x228eaa)
#14 common_fit_params (llama-common.dll+0x2298e7)
#15 common_fit_params (llama-common.dll+0x22955d)
#16 common_fit_apply (llama-common.dll+0x1ebf98)
#17 common_init_result::common_init_result (llama-common.dll+0x1ec527)
#18 common_init_from_params (llama-common.dll+0x1ee8f9)
#19 llama-speculative.exe+0x1544
#20 llama-speculative.exe+0xebbf
```

## What was ruled out

- **The draft file.** The official sidecar was downloaded and re-verified before the retry: exact size 1,369,590,656 bytes, 18 tensors (full-draft set: `token_embd.weight`, `output.weight`, `output_norm.weight`, full `blk.64.*` layer, all 4 `nextn` tensors), vocab 248320. (An earlier attempt's verifier wrongly rejected this same file for containing non-`nextn` tensors and deleted it — that was our script's bug, owned and fixed; the file used in the failing runs is the verified official one.)
- **The prebuilt binary.** The from-source build at upstream commit `5e01c72` crashes identically, so this is not a lemonade packaging defect.
- **The fit pass.** A separate run with `--fit off` plus explicit `-ngl 99 -c 4096 --device-draft` still crashed with the same signature; the fit path appears in none of that run's outputs. The crash is in the draft-model init itself, not in memory fitting.
- **The second GPU.** Both arms crash: draft on the 9070 XT alongside the target, and draft on the 5700 XT. The crash happens before device placement can matter.
- **The target model.** It runs alone at 38.61 tok/s through the same from-source `llama-cli`, and the same target+sidecar pair is the documented MTP configuration for this model family.

## Why this matters

MTP self-drafting is the documented speculative path for Qwen3.5/3.8 models, and the official sidecar ships in the model's own repo. On this stack the path is unusable — not slow, not wrong, but a hard crash before a single token. Anyone testing MTP speculative decoding on Windows ROCm with this model family will hit the same wall.

## Logs available on request

Full per-run outputs (including the complete stack traces for all 6 runs), the exact submitted bench script, the build log for the from-source binaries (353 targets, 13-attempt build history), and the environment header (ROCm/torch/driver versions, device lists) are all on file and can be attached.
