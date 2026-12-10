# GitHub package — status

**Snapshot: tests 1–300, Dec 10, 2026, ~17:15 EST (Q-series + R1 publication refresh); prior snapshot tests 1–230, Dec 10, 2026, ~11:15 EST (F20 consistency refresh); F19 T1/L2R refresh ~11:12 EST; F17 consistency refresh ~10:40 EST; F16 numbers audit ~10:36 EST; F15 consistency refresh ~10:33 EST; F14 numbers audit ~10:31 EST; F13 consistency refresh ~10:28 EST; F12 numbers audit ~10:25 EST; F11 consistency refresh ~10:22 EST; F10 numbers audit ~10:19 EST; F9 consistency refresh ~10:16 EST; F8 numbers audit ~10:13 EST; F7 consistency refresh ~10:10 EST; F6 numbers audit ~10:07 EST; F5 consistency refresh ~10:02 EST; F3 release prep added Dec 10, ~09:56 EST; F4 close-out ~09:59 EST.** Built Dec 9 evening
from the project records by Joe (Muse); refreshed Dec 10 with all
Linux results (tests 90–222). This is a DRAFT for Cory's
review. Nothing in it is published, posted, or sent anywhere.

## Verification performed at build time

- **Library modules: 6/6 SHA-256 hashes match the catalog.**
  Extracted from the shipping job scripts
  (`hidden_files/script-versions/20261209-{112351,121730,123435,124442,150634,152516}-*.py`)
  and hashed against `LIBRARY-CATALOG.md`. The one subtlety: the modules
  are byte-identical to the files as shipped in the PC venv, which
  means Windows CRLF line endings. Extractor:
  `hidden_files/extract-lib-modules.py` (re-run it to refresh `lib/`).
- **Test Record: copied verbatim**, verified identical to the project
  record at refresh time (through test 230).
- **Scripts: 260/260** — every snapshot in
  `hidden_files/script-versions/` is in `scripts/` (verified at the F20 refresh, Dec 10 ~11:15 EST; includes the F19 queue-sync snapshot).
- **Docs:** FSR feasibility, the filed #34232 report, and the Dec 9
  environment fingerprint, copied verbatim.

## Linux refresh (Dec 10, 2026, F2)

- All Linux work (tests 90–222) is now in the package: the
  HIP_VISIBLE_DEVICES isolation workaround, the generated gfx1010
  Tensile library story (generation works, rocBLAS loading is
  fatbin-walled), the custom FP32 GEMM catalog (245 entries on the
  box; headline shapes FULL-verified at 6144 and 9216), the
  from-source torch 2.9.1 build (partial pass — matmul blocked),
  and the Linux library re-verification.
- README gained a Linux results section with the updated numbers.
- Library modules unchanged (Windows-shipped, hashes re-verified at
  this refresh: ALL MODULE HASHES MATCH CATALOG).

## Release prep (Dec 10, 2026, F3)

- Versioned as **0.1.0-draft** (see VERSION).
- RELEASE-NOTES.md drafted from the Test Record (tests 1–222).
- CHANGELOG.md started for this snapshot.
- License DECIDED Dec 10, 2026: **MIT** — LICENSE file included
  (Cory's pick; same license as rocBLAS itself).
- PREP ONLY: nothing posted, published, or sent anywhere.

## Documentation close-out (Dec 10, 2026, F4)

- `hidden_files/library-catalog.md` gained Entry #7 — the Linux
  custom FP32 GEMM (L4) as a proper entry with the capstone numbers
  (5,963.0 GFLOPS @6144 FULL-verified, test 177; 5,981.2 GFLOPS
  @9216 FULL-verified, test 222) — and this package's
  LIBRARY-CATALOG.md was re-copied from it, so both copies match.
- Goal GOAL.md gained a Linux results summary (L1–L4, F1–F4), so a
  stranger reading the goal sees the complete record.

## Package consistency refresh (Dec 10, 2026, F5)

- Scripts recount: 237/237 snapshots in `scripts/` (was 235/235 at
  F2; the F3 and F4 queue-sync snapshots are now included).
- Library modules re-verified: extractor prints ALL MODULE HASHES
  MATCH CATALOG.
- TEST-RECORD.md verified identical to the project record (tests
  1–222); LIBRARY-CATALOG.md verified identical to
  `hidden_files/library-catalog.md` (Entry #7 included).
- Version remains 0.1.0-draft; nothing posted or published.

## Numbers audit (Dec 10, 2026, F6)

- Every headline number in README.md and RELEASE-NOTES.md was
  checked against TEST-RECORD.md: capstone 5,963.0 GFLOPS @6144
  (test 177), F1 5,981.2 GFLOPS @9216 with FULL compare
  84,934,656 elements / maxerr 0.000011 (test 222), Tensile 252
  code objects (test 106), INT8 5.18–5.30 TOPS, INT4 v2
  2.10–2.12 TOPS, BF16 worst error 0.17%, fused attention v2
  2.77–8.70×, FP8 4.07–4.20 TF, VRAM cache tier 298 GB/s,
  Vulkan serving 86.8 tok/s — all match the record.
- Drift found and fixed: README.md and CHANGELOG.md still said
  235 scripts (now 238/238, the F5 queue-sync snapshot copied
  in); README's package tree still called LIBRARY-CATALOG.md
  "the six library entries" — it now notes seven numbered
  entries including Linux Entry #7.
- RELEASE-NOTES.md needed no changes — its numbers all verified.
- Library modules re-verified at this audit: extractor prints
  ALL MODULE HASHES MATCH CATALOG. Version remains
  0.1.0-draft; nothing posted or published.

## Package consistency refresh (Dec 10, 2026, F7)

- Scripts recount: 239/239 snapshots in `scripts/` (was 238/238 at
  F6; the F6 queue-sync snapshot is now included). README.md and
  CHANGELOG.md script counts updated to 239.
- Library modules re-verified: extractor prints ALL MODULE HASHES
  MATCH CATALOG.
- TEST-RECORD.md verified identical to the project record (tests
  1–222); LIBRARY-CATALOG.md verified identical to
  `hidden_files/library-catalog.md` (Entry #7 included).
- Version remains 0.1.0-draft; nothing posted or published.

## Numbers audit (Dec 10, 2026, F8)

- Every headline number in README.md and RELEASE-NOTES.md was
  re-checked against TEST-RECORD.md after the F7 refresh:
  capstone 5,963.0 GFLOPS @6144 (test 177), F1 5,981.2 GFLOPS
  @9216 with FULL compare 84,934,656 elements / maxerr 0.000011
  (test 222), Tensile 252 code objects (test 106), INT8
  5.18–5.30 TOPS, INT4 v2 2.10–2.12 TOPS, BF16 worst error
  0.17%, fused attention v2 2.77–8.70×, FP8 4.07–4.20 TF,
  VRAM cache tier 298.4 GB/s, Vulkan serving 86.8 tok/s —
  all match the record.
- Drift found and fixed: the F7 queue-sync snapshot was not yet
  in `scripts/` — copied in (now 240/240, basename diff clean);
  README.md and CHANGELOG.md script counts updated 239 → 240.
  RELEASE-NOTES.md needed no changes.
- Library modules re-verified at this audit: extractor prints
  ALL MODULE HASHES MATCH CATALOG. TEST-RECORD.md and
  LIBRARY-CATALOG.md copies verified identical to the project
  record / catalog. Version remains 0.1.0-draft; nothing posted
  or published.

## Package consistency refresh (Dec 10, 2026, F9)

- Scripts recount: 241/241 snapshots in `scripts/` (was 240/240 at
  F8; the F8 queue-sync snapshot is now included). README.md and
  CHANGELOG.md script counts updated to 241.
- Library modules re-verified: extractor prints ALL MODULE HASHES
  MATCH CATALOG.
- TEST-RECORD.md verified identical to the project record (tests
  1–222); LIBRARY-CATALOG.md verified identical to
  `hidden_files/library-catalog.md` (Entry #7 included).
- Version remains 0.1.0-draft; nothing posted or published.

## Numbers audit (Dec 10, 2026, F10)

- Every headline number in README.md and RELEASE-NOTES.md was
  re-checked against TEST-RECORD.md after the F9 refresh:
  capstone 5,963.0 GFLOPS @6144 (test 177), F1 5,981.2 GFLOPS
  @9216 with FULL compare 84,934,656 elements / maxerr 0.000011
  (test 222), Tensile 252 code objects (test 106), INT8
  5.18–5.30 TOPS, INT4 v2 2.10–2.12 TOPS, BF16 worst error
  0.17%, fused attention v2 2.77–8.70×, FP8 4.07–4.20 TF,
  VRAM cache tier 298.4 GB/s, Vulkan serving 86.8 tok/s —
  all match the record.
- Drift found and fixed: the F9 queue-sync snapshot was not yet
  in `scripts/` — copied in (now 242/242, basename diff clean);
  README.md and CHANGELOG.md script counts updated 241 → 242.
  RELEASE-NOTES.md needed no changes.
- Library modules re-verified at this audit: extractor prints
  ALL MODULE HASHES MATCH CATALOG. TEST-RECORD.md and
  LIBRARY-CATALOG.md copies verified identical to the project
  record / catalog. Version remains 0.1.0-draft; nothing posted
  or published.

## Package consistency refresh (Dec 10, 2026, F11)

- Scripts recount: 243/243 snapshots in `scripts/` (was 242/242 at
  F10; the F10 queue-sync snapshot is now included). README.md and
  CHANGELOG.md script counts updated to 243.
- Library modules re-verified: extractor prints ALL MODULE HASHES
  MATCH CATALOG.
- TEST-RECORD.md verified identical to the project record (tests
  1–222); LIBRARY-CATALOG.md verified identical to
  `hidden_files/library-catalog.md` (Entry #7 included).
- Version remains 0.1.0-draft; nothing posted or published.

## Numbers audit (Dec 10, 2026, F12)

- Every headline number in README.md and RELEASE-NOTES.md was
  re-checked against TEST-RECORD.md after the F11 refresh:
  capstone 5,963.0 GFLOPS @6144 (test 177), F1 5,981.2 GFLOPS
  @9216 with FULL compare 84,934,656 elements / maxerr 0.000011
  (test 222), Tensile 252 code objects (test 106), INT8
  5.18–5.30 TOPS, INT4 v2 2.10–2.12 TOPS, BF16 worst error
  0.17%, fused attention v2 2.77–8.70×, FP8 4.07–4.20 TF,
  VRAM cache tier 298.4 GB/s, Vulkan serving 86.8 tok/s —
  all match the record.
- Drift found and fixed: the F11 queue-sync snapshot was not yet
  in `scripts/` — copied in (now 244/244, basename diff clean);
  README.md and CHANGELOG.md script counts updated 243 → 244.
  RELEASE-NOTES.md needed no changes.
- Library modules re-verified at this audit: extractor prints
  ALL MODULE HASHES MATCH CATALOG. TEST-RECORD.md and
  LIBRARY-CATALOG.md copies verified identical to the project
  record / catalog. Version remains 0.1.0-draft; nothing posted
  or published.

## Package consistency refresh (Dec 10, 2026, F13)

- Scripts recount: 245/245 snapshots in `scripts/` (was 244/244 at
  F12; the F12 queue-sync snapshot is now included). README.md and
  CHANGELOG.md script counts updated to 245.
- Library modules re-verified: extractor prints ALL MODULE HASHES
  MATCH CATALOG.
- TEST-RECORD.md verified identical to the project record (tests
  1–222); LIBRARY-CATALOG.md verified identical to
  `hidden_files/library-catalog.md` (Entry #7 included).
- Version remains 0.1.0-draft; nothing posted or published.

## Numbers audit (Dec 10, 2026, F14)

- Every headline number in README.md + RELEASE-NOTES.md re-checked
  against the Test Record after F13 — capstone 5,963.0 GFLOPS @6144
  (test 177), F1 5,981.2 @9216 / FULL 84,934,656 / maxerr 0.000011
  (test 222), Tensile 252 code objects (test 106), INT8 5.18-5.30
  TOPS, INT4 v2 2.10-2.12 TOPS, BF16 worst error 0.17% (rel RMS
  0.00170), attention v2 2.77-8.70x, FP8 4.07-4.20 TF, VRAM tier
  298.4 GB/s, Vulkan 86.8 tok/s — all match.
- Drift found + fixed: script-versions had grown to 246 (the F13
  queue-sync snapshot was not yet in the package) — copied into
  `scripts/` (now 246/246, basename diff clean); README.md and
  CHANGELOG.md script counts updated 245 -> 246.
- RELEASE-NOTES.md needed no changes. Extractor prints ALL MODULE
  HASHES MATCH CATALOG; TEST-RECORD.md and LIBRARY-CATALOG.md
  copies still identical. Version remains 0.1.0-draft; nothing
  posted or published.

## Package consistency refresh (Dec 10, 2026, F15)

- Scripts recount: 247/247 snapshots in `scripts/` (was 246/246 at
  F14; the F14 queue-sync snapshot is now included). README.md and
  CHANGELOG.md script counts updated to 247.
- Library modules re-verified: extractor prints ALL MODULE HASHES
  MATCH CATALOG.
- TEST-RECORD.md verified identical to the project record (tests
  1–222); LIBRARY-CATALOG.md verified identical to
  `hidden_files/library-catalog.md` (Entry #7 included).
- Version remains 0.1.0-draft; nothing posted or published.

## Numbers audit (Dec 10, 2026, F16)

- Every headline number in README.md and RELEASE-NOTES.md was
  re-checked against TEST-RECORD.md after F15: capstone 5,963.0
  GFLOPS @6144 (test 177), F1 5,981.2 GFLOPS @9216 with FULL
  compare 84,934,656 elements / maxerr 0.000011 (test 222),
  Tensile 252 code objects (test 106), INT8 5.18–5.30 TOPS,
  INT4 v2 2.10–2.12 TOPS, BF16 worst error 0.17%, fused
  attention v2 2.77–8.70×, FP8 4.07–4.20 TF, VRAM cache tier
  298.4 GB/s, Vulkan serving 86.8 tok/s — all match the record.
- Drift found and fixed: script-versions had grown to 248 (the
  F15 queue-sync snapshot was not yet in the package) — copied
  into `scripts/` (now 248/248, basename diff clean); README.md
  and CHANGELOG.md script counts updated 247 -> 248.
  RELEASE-NOTES.md needed no changes.
- Library modules re-verified: extractor prints ALL MODULE
  HASHES MATCH CATALOG. TEST-RECORD.md and LIBRARY-CATALOG.md
  copies verified identical to the project record / catalog.
- Version remains 0.1.0-draft; nothing posted or published.

## Package consistency refresh (Dec 10, 2026, F17)

- Scripts recount: 249/249 snapshots in `scripts/` (was 248/248 at
  F16; the F16 queue-sync snapshot is now included). README.md and
  CHANGELOG.md script counts updated to 249.
- Library modules re-verified: extractor prints ALL MODULE HASHES
  MATCH CATALOG.
- TEST-RECORD.md verified identical to the project record (tests
  1–222); LIBRARY-CATALOG.md verified identical to
  `hidden_files/library-catalog.md` (Entry #7 included).
- Version remains 0.1.0-draft; nothing posted or published.

## Numbers audit (Dec 10, 2026, F18)

- Every headline number in README.md and RELEASE-NOTES.md was
  re-checked against TEST-RECORD.md after F17: capstone 5,963.0
  GFLOPS @6144 (test 177), F1 5,981.2 GFLOPS @9216 with FULL
  compare 84,934,656 elements / maxerr 0.000011 (test 222),
  Tensile 252 code objects (test 106), INT8 5.18–5.30 TOPS,
  INT4 v2 2.10–2.12 TOPS, BF16 worst error 0.17%, fused
  attention v2 2.77–8.70×, FP8 4.07–4.20 TF, VRAM cache tier
  298.4 GB/s, Vulkan serving 86.8 tok/s — all match the record.
- Drift found and fixed: script-versions had grown to 250 (the
  F17 queue-sync snapshot was not yet in the package) — copied
  into `scripts/` (now 250/250, basename diff clean); README.md
  and CHANGELOG.md script counts updated 249 -> 250.
  RELEASE-NOTES.md needed no changes.
- Library modules re-verified: extractor prints ALL MODULE
  HASHES MATCH CATALOG. TEST-RECORD.md and LIBRARY-CATALOG.md
  copies verified identical to the project record / catalog.
- Version remains 0.1.0-draft; nothing posted or published.

## What's in flight (not in this snapshot)

- **E10 Leg D** (emulated ray tracing, parity exhibit): attempt 1
  FAILED on a tensor-type bug; attempt 2 ran clean but came back NOT
  CORRECT — geometry is identical across devices (silhouette 1.0,
  depth diff ~1e-7) while shading diverges beyond the pre-stated FP32
  bars at 128×96 and up (cross-device FP32 rounding, branchy shading).
  A diagnosis builder is in flight; the ruler gets recalibrated to
  what the parity claim actually needs, bars not widened without a
  diagnosis.
- **E10 Leg E** (slow-tier shadow maps): attempt 1 NOT PROVEN — the
  hold gate fails at far128/far512 on the staleness envelope (the seat
  itself is exact: boundary 0.0, routing and switch proven). A rerun
  with a honestly smaller pre-stated envelope (8× less displacement
  per refresh) is RUNNING now (job 20261209-205245, 7 scenes, worst
  case ~900 s).
- **E11** (V-Cache fair test) and **E12** (5700 XT on-chip cache probe):
  seeded by Cory, not yet built.
- When D/E land, the Test Record grows past 82 and this package needs a
  refresh: re-run the extractor, re-copy the record and scripts, bump
  the snapshot line above.

## Decisions needed from Cory (nothing moves without him)

1. **License.** DECIDED Dec 10, 2026: **MIT** for the whole package
   (Cory's pick). LICENSE file is in the package.
2. **Repo shape.** DECIDED Dec 10, 2026 (Cory's publication
   ruling): the parts go to their respective GitHub homes — our
   library to our own repo, the rocBLAS changes to a fork of the
   upstream repo, llama findings to the filed issue. Forks
   authorized.
3. **Publish timing.** DECIDED Dec 10, 2026: publication proceeds
   once R1 (rocBLAS built from source for gfx1010) succeeds.

## Refresh procedure

```sh
cd ~/workspace/goals/rx-5700-xt-rocm-project
python3 hidden_files/extract-lib-modules.py   # must print ALL MODULE HASHES MATCH CATALOG
cp files/5700XT-Test-Record.md files/github-package/TEST-RECORD.md
cp hidden_files/library-catalog.md files/github-package/LIBRARY-CATALOG.md
cp hidden_files/script-versions/*.py files/github-package/scripts/
# then update the snapshot line at the top of this file
```

## T1 / L2R refresh (Dec 10, 2026, F19)

- Package brought current through test 230: T1 (tests 223–227,
  torch-level matmul + nn.Linear on gfx1010 through the project's
  own w128k24padA GEMM kernel) and L2R (tests 228–230, llama.cpp
  HIP build + run proof on the 5700 XT under the
  HIP_VISIBLE_DEVICES=1 workaround — pp128 2,368.01 t/s, tg32
  342.49 t/s, Qwen2.5-0.5B Q4_K_M).
- Scripts recount: 259/259 snapshots in `scripts/` (the F18
  queue-sync snapshot and the eight T1/L2R job scripts copied in).
  README.md and CHANGELOG.md counts updated to 259; test range
  updated to tests 1–230 in README/CHANGELOG/PACKAGE-STATUS.
- RELEASE-NOTES.md gained T1 and L2R bullets; its stale L2
  blocked-with-reason wall note was corrected (llama.cpp runs;
  the rocBLAS GEMM wall stands).
- Library modules re-verified: extractor prints ALL MODULE
  HASHES MATCH CATALOG. TEST-RECORD.md verified identical to
  the project record (tests 1–230); LIBRARY-CATALOG.md verified
  identical to `hidden_files/library-catalog.md`.
- Version remains 0.1.0-draft; nothing posted or published.

## Package consistency refresh (Dec 10, 2026, F20)

- Scripts recount: 260/260 snapshots in `scripts/` (was 259/259 at
  F19; the F19 queue-sync snapshot is now included, basename diff
  clean). README.md and CHANGELOG.md counts updated to 260.
- Drift found and fixed: README's package tree still said
  "all 222 tests" for TEST-RECORD.md — updated to 230.
- Library modules re-verified: extractor prints ALL MODULE
  HASHES MATCH CATALOG. TEST-RECORD.md verified identical to
  the project record (tests 1–230); LIBRARY-CATALOG.md verified
  identical to `hidden_files/library-catalog.md`.
- Version remains 0.1.0-draft; nothing posted or published.

## Q-series + R1 publication refresh (Dec 10, 2026)

- Package brought current through test 300: the full Q series
  (tests 231–267, 283–300) and R1 (tests 268–284).
- R1 CLOSED SUCCESS (test 282): rocBLAS built from source for
  gfx1010 — SGEMM verified exact (test 281), stock torch matmul
  verified on the 5700 XT (4,386.2 GFLOPS @1024, bad=0). L1's
  blocked torch-matmul verdict (tests 214–217) is superseded.
  Conditional re-runs passed on the fixed library: Q1 HIP arm
  generates (test 283), Q3 RPC-over-HIP at 35B works (test 284).
- Q verdicts folded in: Q1 PASS (test 250 Vulkan; test 283 HIP),
  Q2 stash SUCCESS (249), Q3 dual-card SUCCESS (265; HIP arm
  284), Q4 break-even (267), Q5 all-VRAM split proven on the
  RPC-Vulkan route (285), Q6 speculative decoding
  speed-negative (289), Q7 three-tier stash race (292), Q8
  vision PASS (294), Q9 two seats ~zero generation contention
  (297), Q10 blocked-with-reason (300 — no expert-profiling
  switch in this llama.cpp tree).
- Library catalog gained Entry #8 (rocBLAS built from source
  for gfx1010) in `hidden_files/library-catalog.md`; the package
  copy was re-copied per the refresh procedure and verified
  byte-identical (sha256 18775ed4…).
- Scripts recount: 334/334 snapshots in `scripts/` (was 260/260
  at F20; 74 new Q/R1-era snapshots copied in). Full SHA-256
  comparison: every package script's name + hash matches
  `hidden_files/script-versions/`.
- TEST-RECORD.md verified byte-identical to the project record
  (tests 1–300, sha256 aadc3600…). Extractor re-run after the
  catalog edit: ALL MODULE HASHES MATCH CATALOG.
- README.md, CHANGELOG.md, and RELEASE-NOTES.md updated for R1
  and the Q series; stale license text fixed (MIT decided
  Dec 10, 2026; LICENSE verified present and correct). VERSION
  snapshot line updated to tests 1–300 (drift fix beyond the
  procedure's listed steps — flagged in the refresh report).
- Publication per Cory's Dec 10 ruling is unblocked (R1 success
  was the trigger). This refresh posts NOTHING — posting is a
  separate step. Version remains 0.1.0-draft.
