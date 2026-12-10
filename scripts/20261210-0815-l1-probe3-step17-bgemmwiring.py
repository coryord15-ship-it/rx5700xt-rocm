#!/usr/bin/env python3
"""L1 probe 3 step17: bgemm wiring diagnosis. Step16 (test 193) named
the error: 12x 'use of undeclared identifier
CK_BUFFER_RESOURCE_3RD_DWORD' in CK BF16 bgemm kernels, and found NO
cmake option to exclude them. This job (compact outputs, summary
LAST so it survives the 8000-char tail): (1) FAILED count in
torch-hipobj4.log (count only); (2) where CK_BUFFER_RESOURCE_3RD_DWORD
is DEFINED - grep pytorch tree (aten hip + third_party) and ROCm
include/ck headers, with the arch guard lines around the first
definition; (3) where bgemm_kernels / ck_bgemm enter the build -
grep source cmake/codegen (excluding build-probe); (4) arch guards
inside ck_bgemm_bfloat16.hip. NO compile, NO GPU test.
"""
import json, os, subprocess

HOME = os.path.expanduser("~")
LOG = os.path.join(HOME, "torch-hipobj4.log")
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

print("PROGRESS label=queue done=0 total=6 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 08:15 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step16: bgemm failure diagnosis", "status": "done", "note": "test 193: unique error CK_BUFFER_RESOURCE_3RD_DWORD undeclared x12 in CK BF16 bgemm kernels; no exclude option"},
  {"name": "L1 probe 3 step17: bgemm wiring diagnosis", "status": "running", "note": "macro definition/guard search + bgemm inclusion wiring + ck_bgemm arch guards; NO compile, NO GPU test"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": "reshapes on L1 outcome"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; ~/venv-torch-build/bin/python --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:' | head -4", cap=600)

print("PROGRESS label=l1p3s17 done=1 total=6 value=failed-count", flush=True)
rc, out = run("grep -c 'FAILED:' %s" % LOG, cap=200)
S["failed_count"] = out.strip().splitlines()[-1] if out.strip() else "?"

print("PROGRESS label=l1p3s17 done=2 total=6 value=macro-definition-search", flush=True)
rc, out = run("grep -rn 'CK_BUFFER_RESOURCE_3RD_DWORD' ~/src/pytorch/aten/src/ATen/native/hip/ ~/src/pytorch/third_party/ 2>/dev/null | cut -c1-160 | head -8; echo ---ROCM---; grep -rln 'CK_BUFFER_RESOURCE_3RD_DWORD' /opt/rocm/include/ 2>/dev/null | head -5; true", cap=1400)
S["macro_hits"] = out.count("CK_BUFFER_RESOURCE_3RD_DWORD")

print("PROGRESS label=l1p3s17 done=3 total=6 value=macro-guard-context", flush=True)
run("F=$(grep -rln 'define CK_BUFFER_RESOURCE_3RD_DWORD\\|CK_BUFFER_RESOURCE_3RD_DWORD =' ~/src/pytorch/ /opt/rocm/include/ 2>/dev/null | head -1); echo FILE=$F; if [ -n \"$F\" ]; then grep -n -B4 -A2 'CK_BUFFER_RESOURCE_3RD_DWORD' \"$F\" | cut -c1-160 | head -30; fi; true", cap=1800)

print("PROGRESS label=l1p3s17 done=4 total=6 value=bgemm-inclusion-wiring", flush=True)
rc, out = run("grep -rn 'bgemm' ~/src/pytorch/aten/src/ATen/native/hip/CMakeLists.txt ~/src/pytorch/aten/src/ATen/CMakeLists.txt ~/src/pytorch/cmake/Codegen.cmake ~/src/pytorch/tools/build_variables.bzl 2>/dev/null | cut -c1-160 | head -10; echo ---GLOB---; grep -rn 'bgemm_kernels\\|ck_bgemm' ~/src/pytorch/aten/ ~/src/pytorch/cmake/ --include='*.cmake' --include='CMakeLists.txt' --include='*.py' --include='*.bzl' 2>/dev/null | cut -c1-160 | head -10; true", cap=1800)
S["wiring_hits"] = out.count("bgemm")

print("PROGRESS label=l1p3s17 done=5 total=6 value=ck-bgemm-arch-guards", flush=True)
run("grep -nE 'gfx|__HIP|ifdef|ifndef|CK_TILE|BUFFER_RESOURCE' ~/src/pytorch/aten/src/ATen/native/hip/ck_bgemm_bfloat16.hip 2>/dev/null | cut -c1-160 | head -20; echo ---HEAD---; head -25 ~/src/pytorch/aten/src/ATen/native/hip/ck_bgemm_bfloat16.hip 2>/dev/null | cut -c1-140; true", cap=1800)

print("PROGRESS label=l1p3s17 done=6 total=6 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ciE 'general protection'; true", cap=300)

print("L1P3S17 SUMMARY " + json.dumps(S), flush=True)
print("VERDICT L1-P3-S17 bgemm wiring diagnosis - see macro definition/guard, inclusion wiring, and ck_bgemm guards above. No compile started, no GPU test run.", flush=True)
print("PROGRESS label=done done=6 total=6 value=l1p3s17-complete", flush=True)
