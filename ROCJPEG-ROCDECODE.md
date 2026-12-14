# rocJPEG and rocDecode: two libraries ROCm 7.2.4 didn't ship — built from source, graded on RX 9070 XT and RX 5700 XT

*Built and measured Dec 14, 2026, on one machine. Hardware: RX 9070 XT
(gfx1201, 16 GB), RX 5700 XT (gfx1010, 8 GB), Ryzen 9 9900X3D. ROCm 7.2.4,
Ubuntu 24.04.5. Both libraries were installed into side prefixes; the stock
/opt/rocm was verified untouched before and after.*

## What was missing

The full-stack sweep that preceded this work (Build 5 of the equipment
optimization program) found both libraries **not installed** in stock ROCm
7.2.4: no `.so`, no headers — `find /opt/rocm -iname '*rocjpeg*'` comes back
empty, and the same for rocDecode. There was also no source tree anywhere on
the box: both are standalone ROCm repos, not projects in the rocm-libraries
monorepo. Any program reaching for the ROCm-native JPEG or video decode path
on these cards got "library not found." That was the whole story — the
libraries weren't broken, they were absent.

Before building, the hardware paths were verified to exist: Mesa 25.2.8
(radeonsi) exposes `VAProfileJPEGBaseline: VAEntrypointVLD` and
`VAProfileH264*: VLD` on **both** cards. The silicon decodes. Only the
libraries were missing.

## What was built

Sources cloned at tag **rocm-7.2.4**, matching the installed ROCm:
rocJPEG @ `8c6d9c8`, rocDecode @ `3da7472`. Dependencies per the upstream
READMEs: **libva-dev 2.20.0** (stock Ubuntu — the READMEs' preferred
`libva-amdgpu-dev` has **no installation candidate** on this box; stock libva
worked), vainfo 2.12.0, **ffmpeg 6.1.1** + libav dev packages (rocDecode
samples/tests and the grade reference). Both builds used
`GPU_TARGETS='gfx1201;gfx1010'`, configure/build/install all RC=0:

- **rocJPEG** → side prefix `~/rocjpeg-install` (`librocjpeg.so.1.4.0`); the
  `.so` carries code objects for both gfx1010 and gfx1201.
- **rocDecode** → side prefix `~/rocdecode-install`
  (`librocdecode.so.1.7.0` + `librocdecode-host.so.1.0.0`). The library is
  host/VA code — `roc-obj-ls` lists no device code objects in it; the decode
  runs on the cards' VCN via VA-API.

Load probes: rocJPEG dlopens on both cards and
`rocJpegCreate(ROCJPEG_BACKEND_HARDWARE, 0)` returns status 0 on both
(`ROCJPEG_BACKEND_HYBRID` returns -12 on both cards — not supported here;
the hardware backend is the operative path). rocDecode dlopens on both cards
with all five core symbols resolving (`rocDecCreateDecoder`,
`rocDecDestroyDecoder`, `rocDecDecodeFrame`, `rocDecGetVideoFrame`,
`rocDecCreateVideoParser`).

## Grades

References are software decoders (ffmpeg); the card under test never grades
its own homework.

### rocJPEG — PASS on both cards

Test images: a synthetic 256×192 pattern with known content, encoded 4:4:4
and 4:2:0 at q95, plus the repo's real photo `data/images/mug_420.jpg`
(3840×2160, 4:2:0). Native YUV output (`ROCJPEG_OUTPUT_YUV_PLANAR`) vs
ffmpeg software decode to native YUV — **all 9 plane comparisons per card
pass on both cards**:

- **max abs diff 1** (IDCT rounding), **mean ≤ 0.024**
- **97.6–99.4% of samples byte-exact**
- The two cards' outputs are **identical to each other**

**One deviation, stated at full size:** the optional
`ROCJPEG_OUTPUT_RGB` conversion path differs measurably from libjpeg's
conversion — synth 4:4:4 mean 7.27 / max 40; synth 4:2:0 mean 10.16 /
max 119; photo mean 4.44 / max 15, the same numbers on both cards.
Per-channel least-squares fits (gpu = a·ref + b) on the 4:4:4 image:
R 1.079/−9.50, G 0.835/+19.59, B 1.019/−0.80 — not a single clean range
convention; the RGB conversion path uses different coefficients than
libjpeg. This is recorded as a measured deviation of the optional
conversion path, not decode corruption: the entropy/IDCT decode feeding it
is proven exact in native YUV above.

### rocDecode — PASS on both cards, bit-exact

Grade vehicle: the repo's own `videoDecode` sample, built against the side
prefix. Input: the repo's test stream
`data/videos/AMD_driving_virtual_20-H264.mp4` (H.264, 2048×1024); 30 frames
decoded and dumped as NV12 per card, card identity asserted in-process.
Reference: ffmpeg software decode to NV12, same 30 frames in display order.

- **gfx1201 (RX 9070 XT): 100.00% byte-exact on all 30 frames** (every
  frame max diff 0)
- **gfx1010 (RX 5700 XT): 100.00% byte-exact on all 30 frames** (every
  frame max diff 0)

## Companion result: hipDNN

Same day, same program: hipDNN was also absent from stock ROCm 7.2.4 (no
headers, no `.so`) — but its source project sits in the pinned rocm-libraries
monorepo, and AMD's packaging simply never built it. Built out-of-tree into a
side prefix, it loads on both cards and passes its convolution grade on both:
**max abs err 1.434237e-07, max rel err 5.215406e-07, GRADE_PASS on gfx1201
and gfx1010.** Honest scope: the grade runs through the tree's example engine
plugin (a naive HIPRTC-compiled kernel — a correctness vehicle; there is no
MIOpen-backed production engine plugin in this tree, and no performance is
claimed).

## Reproduction notes

- Sources: rocJPEG and rocDecode cloned at tag `rocm-7.2.4`
  (commits `8c6d9c8` / `3da7472`); hipDNN from the pinned rocm-libraries
  monorepo @ `a834f960`.
- Build targets: `GPU_TARGETS='gfx1201;gfx1010'` for rocJPEG/rocDecode.
- Prefixes: `~/rocjpeg-install`, `~/rocdecode-install`,
  `~/hipdnn-gfx1201-1010-install` — all side installs, opt-in via the prefix
  path; stock `/opt/rocm` untouched (verified by whole-tree hash for hipDNN
  and by absence checks for rocJPEG/rocDecode).
- Grade artifacts and callers live with the build records: test JPEGs and
  YUV outputs under `~/rocjpeg-grade/`, NV12 frame dumps
  `~/rocdecode-grade-*.nv12` against `~/rocdecode-grade-ref.nv12`.

## The bottom line

Three libraries the ROCm 7.2.4 stack ships as absent on consumer cards now
exist on an RX 9070 XT and an RX 5700 XT, with measured grades: JPEG decode
exact to IDCT rounding, H.264 decode byte-exact on every graded frame, and a
convolution through hipDNN correct to 5.2e-07 relative. "Not installed" was
a packaging decision, not a hardware limit.
