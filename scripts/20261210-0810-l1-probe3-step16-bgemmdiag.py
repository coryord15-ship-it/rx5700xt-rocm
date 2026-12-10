#!/usr/bin/env python3
"""L1 probe 3 step16: extract the real compiler error behind step15's
bgemm FAILED lines. Step15 (test 192) resumed the HIP-object build at
-j 8: no OOM evidence in dmesg, 912 steps remained, it reached 838/912
in 810 s then OBJBUILD_RC=1 - every FAILED target captured was a BF16
bgemm generated kernel (torch_hip_generated_bgemm_kernel_bf16...hip.o),
but only the FAILED target names were captured, NOT the compiler error
text. This job: (1) count FAILED lines in ~/torch-hipobj4.log and list
their unique kernel families; (2) print the full first FAILED block
(the ~120 lines after the first FAILED: line, which hold the actual
clang error); (3) collect unique 'error:' lines from the whole log;
(4) survey where bgemm kernels come from (grep bgemm in aten/src/ATen
native hip CMake / source tree, and any cmake option mentioning
BGEMM / BLAS / GEMM that could exclude them); (5) check whether the
Activation target depends on bgemm objects (ninja -t commands / query
on the exact object, compact). NO compile, NO GPU test.
"""
import json, os, subprocess

HOME = os.path.expanduser("~")
LOG = os.path.join(HOME, "torch-hipobj4.log")
RESULTS = {}

def run(cmd, timeout=300, cap=3000):
    print("$ " + cmd[:200], flush=True)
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
q = {"updated": "2026-12-10 08:10 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step15: resume HIP-object build (-j8)", "status": "done", "note": "test 192: OBJBUILD_RC=1 at 838/912 - BF16 bgemm generated kernels FAILED; no OOM evidence; error text not captured"},
  {"name": "L1 probe 3 step16: bgemm failure diagnosis", "status": "running", "note": "extract first FAILED block + unique error: lines from torch-hipobj4.log, bgemm source/option survey; NO compile, NO GPU test"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": "reshapes on L1 outcome"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; ~/venv-torch-build/bin/python --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:' | head -6", cap=900)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -10", cap=500)

print("PROGRESS label=l1p3s16 done=1 total=7 value=failed-count-and-families", flush=True)
rc, out = run("grep -c 'FAILED:' %s; grep 'FAILED:' %s | sed -E 's/.*(bgemm_kernel_[a-z0-9]+).*/\\1/; s/.*\\/([^\\/ ]+\\.hip\\.o).*/OTHER \\1/' | sort | uniq -c | head -20; true" % (LOG, LOG), cap=1800)
RESULTS["failed_rc"] = rc

print("PROGRESS label=l1p3s16 done=2 total=7 value=first-failed-block", flush=True)
rc, out = run("python3 -c \"\nimport sys\nlines=open('/home/cory/torch-hipobj4.log',errors='replace').readlines()\nidx=[i for i,l in enumerate(lines) if 'FAILED:' in l]\nprint('FIRST_FAILED_LINE', idx[0]+1 if idx else 'NONE')\nif idx:\n    sys.stdout.write(''.join(lines[idx[0]:idx[0]+120]))\n\"; true", cap=7000)
RESULTS["block_rc"] = rc

print("PROGRESS label=l1p3s16 done=3 total=7 value=unique-error-lines", flush=True)
rc, out = run("grep -E 'error:' %s | sed -E 's/^[^ ]+:[0-9]+:[0-9]+: //' | sort | uniq -c | sort -rn | head -25; true" % LOG, cap=2600)
RESULTS["errors_rc"] = rc

print("PROGRESS label=l1p3s16 done=4 total=7 value=bgemm-source-survey", flush=True)
rc, out = run("grep -rn 'bgemm' ~/src/pytorch/aten/src/ATen/native/hip/CMakeLists.txt ~/src/pytorch/cmake/ 2>/dev/null | head -20; echo ---SRC---; ls ~/src/pytorch/aten/src/ATen/native/hip/bgemm_kernels/ 2>/dev/null | head -10; find ~/src/pytorch/aten/src/ATen/native/hip -maxdepth 2 -iname '*bgemm*' 2>/dev/null | head -10; true", cap=2400)
RESULTS["src_rc"] = rc

print("PROGRESS label=l1p3s16 done=5 total=7 value=bgemm-option-survey", flush=True)
rc, out = run("grep -rniE 'option\\([^)]*(bgemm|blas|gemm)|USE_[A-Z_]*(BGEMM|BLAS)' ~/src/pytorch/CMakeLists.txt ~/src/pytorch/cmake/ ~/src/pytorch/caffe2/CMakeLists.txt 2>/dev/null | head -25; echo ---GEN---; grep -rn 'bgemm' ~/src/pytorch/build-probe/caffe2/CMakeFiles/torch_hip.dir/build.make 2>/dev/null | head -3; grep -rln 'torch_hip_generated_bgemm' ~/src/pytorch/build-probe/caffe2/CMakeFiles/torch_hip.dir/ 2>/dev/null | head -5; true", cap=2400)
RESULTS["opt_rc"] = rc

print("PROGRESS label=l1p3s16 done=6 total=7 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -iE 'general protection' | tail -2; true", cap=500)

print("L1P3S16 RESULTS " + json.dumps(RESULTS), flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -10", cap=500)
print("VERDICT L1-P3-S16 bgemm failure diagnosis - see FAILED count, first block, and unique error: lines above. No compile started, no GPU test run.", flush=True)
print("PROGRESS label=done done=7 total=7 value=l1p3s16-complete", flush=True)
