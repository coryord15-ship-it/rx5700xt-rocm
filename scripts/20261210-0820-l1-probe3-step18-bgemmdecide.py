#!/usr/bin/env python3
"""L1 probe 3 step18: bgemm exclude-vs-patch decision data. Step17
(test 194) closed the root cause: ck.hpp defines
CK_BUFFER_RESOURCE_3RD_DWORD for gfx9/__gfx103__/gfx11/gfx12 only -
no gfx1010 branch; bgemm enters via unconditional globs in
aten/src/ATen/CMakeLists.txt (148/159/506). This job collects the
decision inputs, compact outputs, summary LAST: (1) ROCm CK ck.hpp
guard context; (2) ATen CMakeLists context around line 506;
(3) external references to bgemm symbols outside the bgemm files;
(4) which CK include path the failing bgemm compile uses (ninja -t
commands); (5) clang predefined __gfx* macros for gfx1010 and any
__gfx10 handling in the bundled CK headers. NO compile, NO GPU test.
"""
import json, os, subprocess

HOME = os.path.expanduser("~")
S = {}

def run(cmd, timeout=300, cap=1200):
    print("$ " + cmd[:160], flush=True)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout)
        out = (r.stdout + r.stderr).strip()
        print(out[-cap:] if out else "(no output)", flush=True)
        print("rc=%d" % r.returncode, flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print("TIMEOUT after %ds" % timeout, flush=True)
        return -999, ""

print("PROGRESS label=queue done=0 total=7 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 08:20 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step17: bgemm wiring diagnosis", "status": "done", "note": "test 194: ck.hpp has NO gfx1010 branch for CK_BUFFER_RESOURCE_3RD_DWORD; bgemm globbed in unconditionally; FAILED count 6"},
  {"name": "L1 probe 3 step18: bgemm exclude-vs-patch decision data", "status": "running", "note": "ROCm CK guard, CMakeLists 506 context, external bgemm refs, failing compile CK include path, clang __gfx macros; NO compile, NO GPU test"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": "reshapes on L1 outcome"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; ~/venv-torch-build/bin/python --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:' | head -4", cap=600)

print("PROGRESS label=l1p3s18 done=1 total=7 value=rocm-ck-guard", flush=True)
rc, out = run("grep -n -B4 -A2 'CK_BUFFER_RESOURCE_3RD_DWORD' /opt/rocm/include/ck/ck.hpp 2>/dev/null | cut -c1-160 | head -30; true", cap=1600)
S["rocm_ck_guard_lines"] = out.count("CK_BUFFER_RESOURCE_3RD_DWORD")

print("PROGRESS label=l1p3s18 done=2 total=7 value=cmakelists-506-context", flush=True)
run("sed -n '495,525p' ~/src/pytorch/aten/src/ATen/CMakeLists.txt | cut -c1-160; true", cap=1600)

print("PROGRESS label=l1p3s18 done=3 total=7 value=external-bgemm-refs", flush=True)
rc, out = run("grep -rn 'ck_bgemm\\|bgemm_kernel\\|BGEMM' ~/src/pytorch/aten/src/ATen/ --include='*.cpp' --include='*.h' --include='*.hip' --include='*.cu' 2>/dev/null | grep -v 'native/hip/bgemm_kernels/' | grep -v 'native/hip/ck_bgemm' | cut -c1-160 | head -15; echo ---CALLERS---; grep -rln 'bgemm' ~/src/pytorch/aten/src/ATen/native/ --include='*.cpp' 2>/dev/null | head -8; true", cap=1800)
S["external_ref_lines"] = len([l for l in out.splitlines() if "bgemm" in l.lower()])

print("PROGRESS label=l1p3s18 done=4 total=7 value=failing-compile-ck-path", flush=True)
run("cd ~/src/pytorch/build-probe && ~/venv-torch-build/bin/ninja -t commands caffe2/CMakeFiles/torch_hip.dir/__/aten/src/ATen/native/hip/bgemm_kernels/torch_hip_generated_bgemm_kernel_bf16bf16bf16_128_128_128_1_2_1_1_1.hip.o 2>/dev/null | tr ' ' '\\n' | grep -iE 'composable|/ck|fbgemm' | sort -u | head -12; ls ~/src/pytorch/build-probe/caffe2/CMakeFiles/torch_hip.dir/__/aten/src/ATen/native/hip/bgemm_kernels/ 2>/dev/null | head -6; true", cap=1400)

print("PROGRESS label=l1p3s18 done=5 total=7 value=clang-gfx-macros", flush=True)
rc, out = run("echo '' | /opt/rocm-7.2.4/lib/llvm/bin/clang --offload-arch=gfx1010 -x hip -dM -E - 2>/dev/null | grep -E '__gfx|__HIP_ARCH' | head -12; echo ---CK-GFX10---; grep -rn '__gfx10' ~/src/pytorch/third_party/fbgemm/external/composable_kernel/include/ck/ck.hpp /opt/rocm/include/ck/ck.hpp 2>/dev/null | cut -c1-160 | head -8; true", cap=1400)
S["gfx_macro_lines"] = out.count("__gfx")

print("PROGRESS label=l1p3s18 done=6 total=7 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ciE 'general protection'; true", cap=300)

print("PROGRESS label=l1p3s18 done=7 total=7 value=summary", flush=True)
print("L1P3S18 SUMMARY " + json.dumps(S), flush=True)
print("VERDICT L1-P3-S18 bgemm decision data - see ROCm CK guard, CMakeLists 506 context, external refs, compile CK path, and clang gfx macros above. No compile started, no GPU test run.", flush=True)
print("PROGRESS label=done done=7 total=7 value=l1p3s18-complete", flush=True)
