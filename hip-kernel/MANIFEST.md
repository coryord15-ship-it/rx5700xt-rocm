# HIP kernel publication package — manifest

Staged Dec 13, 2026 for review. Target layout: `HIP-KERNEL.md` at the root of
github.com/coryord15-ship-it/rx5700xt-rocm (alongside AUTHENTICATION-CAMPAIGN.md),
everything else under `hip-kernel/`.

Compiled binaries (.so/.hsaco/executables) and encoded weight files are NOT in this
package — build outputs, reproducible from the sources, job scripts, and records here.
Box sources were transferred as a tarball and verified by SHA-256 against the box copy.

Publication-copy edit: first-name references in prose were replaced with a neutral
stand-in ("the owner") in this copy; the local original records are unchanged.

**201 files, 1071551 bytes total.**

| Path | Bytes | What it is |
|---|---:|---|
| `HIP-KERNEL.md` | 13436 | The write-up: the full HIP kernel story (goal, B1–B5, failures, corrections, what did not run). |
| `hip-kernel/jobs/b3_extract_impl.py` | 4252 | B3 weight-extraction implementation (run under system python3 on the box). |
| `hip-kernel/jobs/hip-watch-job-dump.py` | 581 | Watch-page job: built/patched the HIP KERNEL tab on the owner's live page (Dec 13 standing-rule work). |
| `hip-kernel/jobs/hip-watch-job-inspect.py` | 1466 | Watch-page job: built/patched the HIP KERNEL tab on the owner's live page (Dec 13 standing-rule work). |
| `hip-kernel/jobs/hip-watch-job-patch.py` | 9550 | Watch-page job: built/patched the HIP KERNEL tab on the owner's live page (Dec 13 standing-rule work). |
| `hip-kernel/jobs/hip-watch-job-restart.py` | 779 | Watch-page job: built/patched the HIP KERNEL tab on the owner's live page (Dec 13 standing-rule work). |
| `hip-kernel/jobs/hip-watch-job-source.py` | 864 | Watch-page job: built/patched the HIP KERNEL tab on the owner's live page (Dec 13 standing-rule work). |
| `hip-kernel/jobs/hip-watch-job-svc.py` | 1026 | Watch-page job: built/patched the HIP KERNEL tab on the owner's live page (Dec 13 standing-rule work). |
| `hip-kernel/jobs/job-a1-inspect.py` | 6764 | Phase A inspection job (box-side environment/source inspection). |
| `hip-kernel/jobs/job-a2-inspect.py` | 6666 | Phase A inspection job (box-side environment/source inspection). |
| `hip-kernel/jobs/job-a3-inspect.py` | 2584 | Phase A inspection job (box-side environment/source inspection). |
| `hip-kernel/jobs/job-b1-v1.py` | 16012 | B1 job: kernel v1 build + grade + bench harness. |
| `hip-kernel/jobs/job-b1a-probe.py` | 3654 | B1 dot4/toolchain probe job. |
| `hip-kernel/jobs/job-b1b-probe.py` | 2402 | B1 dot4/toolchain probe job. |
| `hip-kernel/jobs/job-b1c-probe.py` | 5329 | B1 dot4/toolchain probe job. |
| `hip-kernel/jobs/job-b1d-probe.py` | 3183 | B1 dot4/toolchain probe job. |
| `hip-kernel/jobs/job-b1e-probe.py` | 3537 | B1 dot4/toolchain probe job. |
| `hip-kernel/jobs/job-b2-asmk.py` | 13017 | B2 assembly-kernel job (llvm-mc whole-kernel route; dot4/SDWA execution probes). |
| `hip-kernel/jobs/job-b2-asmk3.py` | 7716 | B2 assembly-kernel job (llvm-mc whole-kernel route; dot4/SDWA execution probes). |
| `hip-kernel/jobs/job-b2-asmk4.py` | 4954 | B2 assembly-kernel job (llvm-mc whole-kernel route; dot4/SDWA execution probes). |
| `hip-kernel/jobs/job-b2-asmk5.py` | 10730 | B2 assembly-kernel job (llvm-mc whole-kernel route; dot4/SDWA execution probes). |
| `hip-kernel/jobs/job-b2-asmk6.py` | 7104 | B2 assembly-kernel job (llvm-mc whole-kernel route; dot4/SDWA execution probes). |
| `hip-kernel/jobs/job-b2-bisect.py` | 1603 | B2 bisect job for the single-arch launch segfault / enumeration incident. |
| `hip-kernel/jobs/job-b2-bisect2.py` | 1464 | B2 bisect job for the single-arch launch segfault / enumeration incident. |
| `hip-kernel/jobs/job-b2-bisect3.py` | 1267 | B2 bisect job for the single-arch launch segfault / enumeration incident. |
| `hip-kernel/jobs/job-b2-bisect4.py` | 2589 | B2 bisect job for the single-arch launch segfault / enumeration incident. |
| `hip-kernel/jobs/job-b2-bisect5.py` | 1438 | B2 bisect job for the single-arch launch segfault / enumeration incident. |
| `hip-kernel/jobs/job-b2-canary.py` | 17812 | B2 post-update canary job (B1 reproduction check). |
| `hip-kernel/jobs/job-b2-dot4.py` | 8495 | B2 dot4 feature-gate probe job. |
| `hip-kernel/jobs/job-b2-dot4b.py` | 8639 | B2 dot4 feature-gate probe job. |
| `hip-kernel/jobs/job-b2-dot4c.py` | 4495 | B2 dot4 feature-gate probe job. |
| `hip-kernel/jobs/job-b2-dot4d.py` | 4628 | B2 dot4 feature-gate probe job. |
| `hip-kernel/jobs/job-b2-gemm.py` | 18393 | B2 LDS-tiled GEMM build + grade + bench job. |
| `hip-kernel/jobs/job-b2-gemv.py` | 11382 | B2 GEMV variants job. |
| `hip-kernel/jobs/job-b2-gemvmini.py` | 2554 | B2 GEMV variants job. |
| `hip-kernel/jobs/job-b2-gemvmini2.py` | 2819 | B2 GEMV variants job. |
| `hip-kernel/jobs/job-b2-gemvsrc.py` | 847 | B2 GEMV variants job. |
| `hip-kernel/jobs/job-b2-gemvsrc2.py` | 603 | B2 GEMV variants job. |
| `hip-kernel/jobs/job-b2-recon.py` | 1775 | B2 recon job (assembly template/mechanism checks). |
| `hip-kernel/jobs/job-b2-recon2.py` | 1038 | B2 recon job (assembly template/mechanism checks). |
| `hip-kernel/jobs/job-b3-bench.py` | 8954 | B3 job (recon / extract / build / torch / bench — see filename). |
| `hip-kernel/jobs/job-b3-build.py` | 21516 | B3 job (recon / extract / build / torch / bench — see filename). |
| `hip-kernel/jobs/job-b3-extract.py` | 7443 | B3 job (recon / extract / build / torch / bench — see filename). |
| `hip-kernel/jobs/job-b3-recon.py` | 3830 | B3 job (recon / extract / build / torch / bench — see filename). |
| `hip-kernel/jobs/job-b3-torch.py` | 9735 | B3 job (recon / extract / build / torch / bench — see filename). |
| `hip-kernel/jobs/job-b4-asmcat.py` | 754 | B4 job (gemv / opbench / staging — see filename). |
| `hip-kernel/jobs/job-b4-blkstage.py` | 4611 | B4 job (gemv / opbench / staging — see filename). |
| `hip-kernel/jobs/job-b4-flaglogs.py` | 402 | B4 job (gemv / opbench / staging — see filename). |
| `hip-kernel/jobs/job-b4-gemv.py` | 11375 | B4 job (gemv / opbench / staging — see filename). |
| `hip-kernel/jobs/job-b4-gemvclk.py` | 3132 | B4 job (gemv / opbench / staging — see filename). |
| `hip-kernel/jobs/job-b4-librecon.py` | 505 | B4 job (gemv / opbench / staging — see filename). |
| `hip-kernel/jobs/job-b4-librecon2.py` | 337 | B4 job (gemv / opbench / staging — see filename). |
| `hip-kernel/jobs/job-b4-opbench.py` | 17793 | B4 job (gemv / opbench / staging — see filename). |
| `hip-kernel/jobs/job-b4-padfix.py` | 598 | B4 job (gemv / opbench / staging — see filename). |
| `hip-kernel/jobs/job-b4-recon.py` | 2820 | B4 job (gemv / opbench / staging — see filename). |
| `hip-kernel/jobs/job-b4-sdwa.py` | 26379 | B4 SDWA sign-correction job (block probe / asm GEMM — see filename). |
| `hip-kernel/jobs/job-b4-sdwa2a.py` | 6226 | B4 SDWA sign-correction job (block probe / asm GEMM — see filename). |
| `hip-kernel/jobs/job-b4-sdwa2b.py` | 22657 | B4 SDWA sign-correction job (block probe / asm GEMM — see filename). |
| `hip-kernel/jobs/job-b4-sdwa2c.py` | 26939 | B4 SDWA sign-correction job (block probe / asm GEMM — see filename). |
| `hip-kernel/jobs/job-b4-sdwa2d.py` | 3191 | B4 SDWA sign-correction job (block probe / asm GEMM — see filename). |
| `hip-kernel/jobs/job-b4-srcstage.py` | 13819 | B4 job (gemv / opbench / staging — see filename). |
| `hip-kernel/jobs/job-b5-carrierprobe.py` | 5813 | B5 job (phases flip / libfix / extract / carrier probe — see filename). |
| `hip-kernel/jobs/job-b5-decode.py` | 1265 | B5 job (phases flip / libfix / extract / carrier probe — see filename). |
| `hip-kernel/jobs/job-b5-diag.py` | 1073 | B5 job (phases flip / libfix / extract / carrier probe — see filename). |
| `hip-kernel/jobs/job-b5-e2e.py` | 26062 | B5 end-to-end generation job (the tok/s measurement). |
| `hip-kernel/jobs/job-b5-extract.py` | 6218 | B5 job (phases flip / libfix / extract / carrier probe — see filename). |
| `hip-kernel/jobs/job-b5-gradefix.py` | 2113 | B5 job (phases flip / libfix / extract / carrier probe — see filename). |
| `hip-kernel/jobs/job-b5-libfix.py` | 11489 | B5 job (phases flip / libfix / extract / carrier probe — see filename). |
| `hip-kernel/jobs/job-b5-phases-done.py` | 1278 | B5 job (phases flip / libfix / extract / carrier probe — see filename). |
| `hip-kernel/jobs/job-b5-phases-probe.py` | 554 | B5 job (phases flip / libfix / extract / carrier probe — see filename). |
| `hip-kernel/jobs/job-b5-phases.py` | 1744 | B5 job (phases flip / libfix / extract / carrier probe — see filename). |
| `hip-kernel/jobs/job-b5-recon.py` | 3105 | B5 job (phases flip / libfix / extract / carrier probe — see filename). |
| `hip-kernel/jobs/job-b5-recon2.py` | 1390 | B5 job (phases flip / libfix / extract / carrier probe — see filename). |
| `hip-kernel/jobs/job-b5-recon3.py` | 1588 | B5 job (phases flip / libfix / extract / carrier probe — see filename). |
| `hip-kernel/jobs/job-b5-recon4.py` | 1033 | B5 job (phases flip / libfix / extract / carrier probe — see filename). |
| `hip-kernel/jobs/job-b5-recon5.py` | 430 | B5 job (phases flip / libfix / extract / carrier probe — see filename). |
| `hip-kernel/jobs/submit_job.py` | 1781 | The job submitter/poller used to run every job below on the Linux agent. |
| `hip-kernel/records/hip-build-state.md` | 28940 | The live build-state file kept across all phases — includes the labeled enumeration correction entry (Dec 13, 10:10 PM audit). |
| `hip-kernel/records/hip-inspections.md` | 7656 | Phase A: the five pre-build inspections (layout freeze, profiler reality, integration route). |
| `hip-kernel/records/hip-test-record-b1.md` | 3142 | B1 record: kernel v1 correctness + first speeds (GEMV 19.4×, GEMM behind carrier). |
| `hip-kernel/records/hip-test-record-b2.md` | 10687 | B2 record: post-update canary, dot4 closed (returns zeros), tiled GEMM tie, GEMV 319 GB/s; carries the labeled correction blockquote retracting the enumeration claim. |
| `hip-kernel/records/hip-test-record-b3.md` | 11759 | B3 record: torch op on real layer-17 weights; decode 6.41–19.86×; the stock-rocBLAS in-torch wall quoted verbatim. |
| `hip-kernel/records/hip-test-record-b4.md` | 15177 | B4 record: SDWA sign-correction proven exact; k17 cell 2.21× op-level; GEMV v5 no gain. |
| `hip-kernel/records/hip-test-record-b5.md` | 19122 | B5 record (final): thin-M routing fix, LD_PRELOAD carrier fix, full-model extraction, end-to-end decode 11.58×. |
| `hip-kernel/src/audit-enum/enum.cpp` | 508 | The audit probe source (device-enumeration proof behind the Dec 13 correction). |
| `hip-kernel/src/b2asmk/host.cpp` | 4578 | B2 whole-kernel assembly experiment source (host + .s kernels). |
| `hip-kernel/src/b2asmk/host2.cpp` | 5223 | B2 whole-kernel assembly experiment source (host + .s kernels). |
| `hip-kernel/src/b2asmk/host3.cpp` | 2297 | B2 whole-kernel assembly experiment source (host + .s kernels). |
| `hip-kernel/src/b2asmk/k_dot4.s` | 3738 | Hand-written GCN assembly (llvm-mc route). |
| `hip-kernel/src/b2asmk/k_dotc.s` | 3380 | Hand-written GCN assembly (llvm-mc route). |
| `hip-kernel/src/b2asmk/k_dotp.s` | 3375 | Hand-written GCN assembly (llvm-mc route). |
| `hip-kernel/src/b2asmk/k_dotu.s` | 3382 | Hand-written GCN assembly (llvm-mc route). |
| `hip-kernel/src/b2asmk/k_h1.s` | 3289 | Hand-written GCN assembly (llvm-mc route). |
| `hip-kernel/src/b2asmk/k_h2.s` | 3289 | Hand-written GCN assembly (llvm-mc route). |
| `hip-kernel/src/b2asmk/k_hello.s` | 3340 | Hand-written GCN assembly (llvm-mc route). |
| `hip-kernel/src/b2asmk/k_sdwa.s` | 4070 | Hand-written GCN assembly (llvm-mc route). |
| `hip-kernel/src/b2asmk/k_sdwamul.s` | 4122 | Hand-written GCN assembly (llvm-mc route). |
| `hip-kernel/src/b2canary/b8x2_v1.hip.cpp` | 12639 | B2 canary: the B1 kernel source as re-run after the Ubuntu updates. |
| `hip-kernel/src/b2canary/cc-v1.log` | 0 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/b2canary/run3.txt` | 1264 | Run output captured on the box. |
| `hip-kernel/src/b2dot4/caller.cpp` | 2703 | B2 dot4 probe source (feature-gate / leaf experiments). |
| `hip-kernel/src/b2dot4/enc.s` | 37 | Hand-written GCN assembly (llvm-mc route). |
| `hip-kernel/src/b2dot4/feat.cpp` | 170 | B2 dot4 probe source (feature-gate / leaf experiments). |
| `hip-kernel/src/b2dot4/leaf.s` | 166 | Hand-written GCN assembly (llvm-mc route). |
| `hip-kernel/src/b2dot4b/caller2.cpp` | 268 | B2 dot4 probe source (feature-gate / leaf experiments). |
| `hip-kernel/src/b2dot4b/enc.s` | 37 | Hand-written GCN assembly (llvm-mc route). |
| `hip-kernel/src/b2dot4b/leaf2.s` | 167 | Hand-written GCN assembly (llvm-mc route). |
| `hip-kernel/src/b2dot4b/main2.cpp` | 2257 | B2 dot4 probe source (feature-gate / leaf experiments). |
| `hip-kernel/src/b2dot4c/enc.s` | 37 | Hand-written GCN assembly (llvm-mc route). |
| `hip-kernel/src/b2dot4c/leaf.s` | 166 | Hand-written GCN assembly (llvm-mc route). |
| `hip-kernel/src/b2dot4d/caller_v.cpp` | 2742 | B2 dot4 probe source (feature-gate / leaf experiments). |
| `hip-kernel/src/b2gemm/b8x2_b2.hip.cpp` | 14943 | B2 LDS-tiled GEMM source. |
| `hip-kernel/src/b2gemm/cc.log` | 495 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/b2gemm/probe.cpp` | 2985 | B2 LDS-tiled GEMM source. |
| `hip-kernel/src/b2gemm/run.txt` | 1276 | Run output captured on the box. |
| `hip-kernel/src/b2gemm/sdwa_ok.h` | 33 | Shared SDWA feature-probe header. |
| `hip-kernel/src/b2gemv/b8x2_gemv.hip.cpp` | 12985 | B2 GEMV variant source. |
| `hip-kernel/src/b2gemv/cc.log` | 14292 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/b2gemv/mini.hip.cpp` | 6671 | B2 GEMV variant source. |
| `hip-kernel/src/b2gemv/mini2.hip.cpp` | 6928 | B2 GEMV variant source. |
| `hip-kernel/src/b2gemv/triv.cpp` | 964 | B2 GEMV variant source. |
| `hip-kernel/src/b2recon/add4.cpp` | 247 | B2 recon source (clang add4 template experiment). |
| `hip-kernel/src/b2recon/add4.s` | 5030 | Hand-written GCN assembly (llvm-mc route). |
| `hip-kernel/src/b3/b8x2_lib.cpp` | 18771 | B3 library/harness source (libb8x2, bench, grading, extraction). |
| `hip-kernel/src/b3/bench.cpp` | 4017 | B3 library/harness source (libb8x2, bench, grading, extraction). |
| `hip-kernel/src/b3/cc_bench.log` | 0 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/b3/cc_har.log` | 4555 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/b3/cc_lib.log` | 4555 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/b3/diag_out.txt` | 1284 | Run output captured on the box. |
| `hip-kernel/src/b3/diag_probe.py` | 1070 | B3 library/harness source (libb8x2, bench, grading, extraction). |
| `hip-kernel/src/b3/extract_impl.py` | 4714 | B3 library/harness source (libb8x2, bench, grading, extraction). |
| `hip-kernel/src/b3/grade_driver.py` | 3632 | B3 library/harness source (libb8x2, bench, grading, extraction). |
| `hip-kernel/src/b3/sdwa_ok.h` | 33 | Shared SDWA feature-probe header. |
| `hip-kernel/src/b3/torch_probe.py` | 6305 | B3 library/harness source (libb8x2, bench, grading, extraction). |
| `hip-kernel/src/b4gemv/b8x2_gemv_b4.hip.cpp` | 12394 | B4 GEMV v5 (windows + __ldg) source. |
| `hip-kernel/src/b4gemv/cc.log` | 11928 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/b4gemv/probe_ldg.cpp` | 207 | B4 GEMV v5 (windows + __ldg) source. |
| `hip-kernel/src/b4op/b8x2_lib_b4.cpp` | 22032 | B4 op-level library source (libb8x2_b4 with the SDWA cell dispatch) + bench/grade. |
| `hip-kernel/src/b4op/bench4.cpp` | 4199 | B4 op-level library source (libb8x2_b4 with the SDWA cell dispatch) + bench/grade. |
| `hip-kernel/src/b4op/cc_bb3.log` | 0 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/b4op/cc_bb4.log` | 0 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/b4op/cc_gb3.log` | 0 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/b4op/cc_gb4.log` | 0 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/b4op/cc_libb3.log` | 4555 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/b4op/cc_libb4.log` | 6992 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/b4op/grade.py` | 1633 | B4 op-level library source (libb8x2_b4 with the SDWA cell dispatch) + bench/grade. |
| `hip-kernel/src/b4op/gradeop.cpp` | 2788 | B4 op-level library source (libb8x2_b4 with the SDWA cell dispatch) + bench/grade. |
| `hip-kernel/src/b4op/sdwa_ok.h` | 33 | Shared SDWA feature-probe header. |
| `hip-kernel/src/b4sdwa/cc_probe1.log` | 9266 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/b4sdwa/cc_probe2.log` | 8591 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/b4sdwa/cc_probefA.log` | 435 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/b4sdwa/cc_probefB.log` | 8620 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/b4sdwa/cc_probefC.log` | 507 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/b4sdwa/probe.cpp` | 6204 | B4 SDWA form probe source. |
| `hip-kernel/src/b4sdwa/sdwa_form.txt` | 1 | Run output captured on the box. |
| `hip-kernel/src/b4sdwa2/b8x2_b4_src.py` | 13511 | B4 SDWA sign-correction source (block probe + asm GEMM + host harnesses). |
| `hip-kernel/src/b4sdwa2/blkhost.cpp` | 4253 | B4 SDWA sign-correction source (block probe + asm GEMM + host harnesses). |
| `hip-kernel/src/b4sdwa2/ccA.log` | 986 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/b4sdwa2/cc_gemmhost.log` | 990 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/b4sdwa2/gemmhost.cpp` | 8728 | B4 SDWA sign-correction source (block probe + asm GEMM + host harnesses). |
| `hip-kernel/src/b4sdwa2/harnessA.cpp` | 13555 | B4 SDWA sign-correction source (block probe + asm GEMM + host harnesses). |
| `hip-kernel/src/b4sdwa2/k_sdwablk.s` | 8054 | Hand-written GCN assembly (llvm-mc route). |
| `hip-kernel/src/b4sdwa2/k_sdwagemm.s` | 10257 | Hand-written GCN assembly (llvm-mc route). |
| `hip-kernel/src/b4sdwa2/runA.txt` | 1927 | Run output captured on the box. |
| `hip-kernel/src/b4sdwa2/runC.txt` | 1343 | Run output captured on the box. |
| `hip-kernel/src/b4sdwa2/sdwa_ok.h` | 33 | Shared SDWA feature-probe header. |
| `hip-kernel/src/b5/b8x2_lib_b5.cpp` | 22491 | B5 source: final library (libb8x2_b5), extraction, generation loop, tokenizer, CPU FP64 reference. |
| `hip-kernel/src/b5/bench5.cpp` | 4313 | B5 source: final library (libb8x2_b5), extraction, generation loop, tokenizer, CPU FP64 reference. |
| `hip-kernel/src/b5/cc_bb5.log` | 0 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/b5/cc_gb5.log` | 0 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/b5/cc_libb5.log` | 6958 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/b5/cpu_ref.json` | 547 | B5 source: final library (libb8x2_b5), extraction, generation loop, tokenizer, CPU FP64 reference. |
| `hip-kernel/src/b5/cpu_ref.py` | 5977 | B5 source: final library (libb8x2_b5), extraction, generation loop, tokenizer, CPU FP64 reference. |
| `hip-kernel/src/b5/extract_impl.py` | 5108 | B5 source: final library (libb8x2_b5), extraction, generation loop, tokenizer, CPU FP64 reference. |
| `hip-kernel/src/b5/gen_loop.py` | 6429 | B5 source: final library (libb8x2_b5), extraction, generation loop, tokenizer, CPU FP64 reference. |
| `hip-kernel/src/b5/grade5.py` | 1265 | B5 source: final library (libb8x2_b5), extraction, generation loop, tokenizer, CPU FP64 reference. |
| `hip-kernel/src/b5/gradeop5.cpp` | 2887 | B5 source: final library (libb8x2_b5), extraction, generation loop, tokenizer, CPU FP64 reference. |
| `hip-kernel/src/b5/prompts.json` | 558 | B5 source: final library (libb8x2_b5), extraction, generation loop, tokenizer, CPU FP64 reference. |
| `hip-kernel/src/b5/sdwa_ok.h` | 33 | Shared SDWA feature-probe header. |
| `hip-kernel/src/b5/tokenizer.py` | 2375 | B5 source: final library (libb8x2_b5), extraction, generation loop, tokenizer, CPU FP64 reference. |
| `hip-kernel/src/b5/weights/manifest.json` | 53318 | B5 full-model extraction manifest: per-tensor source hashes + encode errors for all 253 linears. |
| `hip-kernel/src/v1/b8x2_v1.hip.cpp` | 12639 | B1 kernel v1 source / dot4 probe source. |
| `hip-kernel/src/v1/carrier.hip.cpp` | 1614 | B1 kernel v1 source / dot4 probe source. |
| `hip-kernel/src/v1/cc-asm.log` | 1708 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/v1/cc-builtin.log` | 2748 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/v1/cc-carrier.log` | 4328 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/v1/cc-carrier2.log` | 4723 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/v1/cc-mllvm.log` | 415 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/v1/cc-pragma.log` | 2377 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/v1/cc-tu.log` | 126 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/v1/cc-tu2.log` | 1671 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/v1/cc-tu3.log` | 357 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/v1/cc-v1.log` | 0 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/v1/cc-xarch.log` | 542 | Compiler log (documents a toolchain wall or the build of the file beside it). |
| `hip-kernel/src/v1/dot4.hip.cpp` | 1083 | B1 kernel v1 source / dot4 probe source. |
| `hip-kernel/src/v1/dot4b.hip.cpp` | 1065 | B1 kernel v1 source / dot4 probe source. |
| `hip-kernel/src/v1/dot4dev.hip.cpp` | 261 | B1 kernel v1 source / dot4 probe source. |
| `hip-kernel/src/v1/dot4host.hip.cpp` | 524 | B1 kernel v1 source / dot4 probe source. |
| `hip-kernel/src/v1/dot4p.hip.cpp` | 858 | B1 kernel v1 source / dot4 probe source. |
| `hip-kernel/src/v1/run1.txt` | 56 | Run output captured on the box. |
| `hip-kernel/src/v1/run3.txt` | 1264 | Run output captured on the box. |
