# MIGraphX on the RX 5700 XT: stock ROCm 7.2.4 segfaults, a from-source build compiles and runs correct

*Built and measured Dec 14, 2026, on one machine. Hardware: RX 5700 XT
(gfx1010, 8 GB), Ryzen 9 9900X3D. ROCm 7.2.4, Ubuntu 24.04.5. The build was
installed into a side prefix; the stock /opt/rocm was verified untouched
before and after.*

## The stock failure

Stock ROCm 7.2.4's MIGraphX segfaults on gfx1010 in the GPU-compile path
(module-API Relu program, `HIP_VISIBLE_DEVICES` pinned to the 5700 XT):
core dump, RC=139. Re-confirmed the same day as this build — stock is
unchanged and still broken on this card. (On the RX 9070 XT the same stock
library runs fine; this is a gfx1010 absence, not a general MIGraphX bug.)

## What was built

Source: ROCm/AMDMIGraphX, branch `release/rocm-rel-7.2` @ `dd11a755` — the
exact commit the stock 7.2.4 install was built from (tag `rocm-7.2.4`),
MIGraphX 2.15.0. Configuration: `GPU_TARGETS=gfx1010`, MLIR off, Composable
Kernel off, Python bindings off, MIOpen/rocBLAS/hipBLASLt on. Dependencies
(abseil, protobuf, and friends) built into a side prefix with the ROCm clang
— the same compiler MIGraphX itself uses; a gcc-built protobuf segfaulted in
ONNX parsing from ABI mismatch, which is worth knowing before you try this.

Build: 616/616, RC=0, installed to a side prefix. Four small source fixes
were needed, all in one file (`src/targets/gpu/mlir.cpp`, 7 insertions
total), all the same shape: an MLIR-off build still demanded MLIR pieces.

- The `#include <mlir-c/Dialect/RockEnums.h>` sat outside the
  `#ifdef MIGRAPHX_MLIR` guard, so MLIR-off builds required rocMLIR headers.
- Four functions (`is_module_fusible`, `adjust_param_shapes`,
  `dump_mlir_to_file`, `dump_mlir_to_mxr`) are defined only inside the
  MLIR-on region but called unconditionally, and were missing from the
  existing MLIR-off stub block. The added stubs follow the pattern of the
  stubs already there (`dump_mlir`, `compile_mlir`, …) and return
  false/empty — semantically "MLIR fusion unavailable," which is the truth
  of an MLIR-off build.

## Grades — RX 5700 XT, name-asserted, references in FP64

| Case | Result | Numbers |
|---|---|---|
| Relu [2,3] (the graph stock segfaults on) | **PASS** | max abs err **0.0** (exact) |
| MatMul+Add+Relu chain [2,4]@[4,3]+[3] | **PASS** | max abs err **2.38e-07**, max rel err **9.71e-08** |
| `migraphx-driver verify` (GPU vs reference target), both graphs | **PASS** | "MIGraphX verification passed successfully." |

One dependency note: the chain's `dot` routes through rocBLAS, and stock
rocBLAS ships no gfx1010 Tensile data — against stock it aborts with
`Illegal seek for GPU arch : gfx1010`. The passing chain grade used this
project's earlier from-source rocBLAS for gfx1010. The Relu grade needs no
BLAS and passes against stock everything else.

## Honest scope

This proves the upstream 7.2.4-lineage source builds for gfx1010 (MLIR and
CK off, four stub fixes) and its GPU target compiles and correctly executes
a one-op Relu graph (exact) and a three-op MatMul+Add+Relu chain (FP32-grade
accuracy) on the real card, with the library's own verify passing. It does
not prove the full operator set, the MLIR fusion path (disabled — rocMLIR
was not built), CK JIT kernels (disabled), MIOpen convolution paths, the
Python bindings (not built), or any performance claim.

*Experimental, measured on one rig (Ryzen 9 9900X3D, RX 9070 XT, RX 5700 XT,
ROCm 7.2.4). These numbers are from that machine and aren't promises about
yours.*
