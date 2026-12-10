#!/usr/bin/env python3
"""L1 probe 3 step35: initModule undefined-symbol diagnosis.
Step34 (test 211) fixed the sys.path defect - torch/__init__.py now
loads and reaches `from torch._C import *`, which fails with:
ImportError: _C.cpython-312-x86_64-linux-gnu.so: undefined symbol:
_Z10initModulev. stub.c's PyInit__C shim calls initModule(); this
job finds WHERE initModule is (or is not) defined: full stub.c,
the _C .so's undefined symbols + DT_NEEDED (readelf), nm -D search
for _Z10initModulev across every build-probe/lib and torch/lib .so,
and a source grep for the initModule definition. NO compile, NO
import, NO kernel launch.
NOTE: no %-formatting anywhere."""
import json, os, subprocess

HOME = os.path.expanduser("~")
R = {}

def run(cmd, timeout=300, cap=1400):
    print("$ " + cmd[:220], flush=True)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        out = (r.stdout + r.stderr).strip()
        print(out[-cap:] if out else "(no output)", flush=True)
        print("rc=" + str(r.returncode), flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print("TIMEOUT after " + str(timeout) + "s", flush=True)
        return -999, ""

print("PROGRESS label=queue done=0 total=7 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 09:35 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step34: corrected import probe (PYTHONPATH)", "status": "done", "note": "test 211: torch found + __init__ reached torch._C import; fails undefined symbol _Z10initModulev in hand-rolled _C"},
  {"name": "L1 probe 3 step35: initModule undefined-symbol diagnosis", "status": "running", "note": "stub.c full, _C undefined/DT_NEEDED, nm search for initModule across all built libs, source grep; NO compile"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": "reshapes on L1 outcome"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; ~/venv-torch-build/bin/python --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:' | head -6", cap=800)

SRC = os.path.join(HOME, "src/pytorch")
CSO = os.path.join(SRC, "torch/_C.cpython-312-x86_64-linux-gnu.so")

print("PROGRESS label=l1p3s35 done=1 total=7 value=stub-c-full", flush=True)
rc, out = run("cat " + SRC + "/torch/csrc/stub.c", cap=900)
R["stub_rc"] = rc

print("PROGRESS label=l1p3s35 done=2 total=7 value=cext-undefined-and-needed", flush=True)
rc, out = run("nm -D -u " + CSO + " | head -30; echo ---NEEDED---; readelf -d " + CSO + " | grep -E 'NEEDED|RPATH|RUNPATH'", cap=1300)
R["undef_rc"] = rc

print("PROGRESS label=l1p3s35 done=3 total=7 value=initmodule-search-libs", flush=True)
rc, out = run("for f in " + SRC + "/build-probe/lib/*.so " + SRC + "/torch/lib/*.so; do nm -D \"$f\" 2>/dev/null | grep -q '_Z10initModulev' && echo FOUND-IN $f; done; echo SEARCH_DONE", cap=700)
R["libsearch_rc"] = rc
R["initmodule_in_libs"] = 1 if "FOUND-IN" in out else 0

print("PROGRESS label=l1p3s35 done=4 total=7 value=initmodule-any-symbol-type", flush=True)
rc, out = run("nm " + SRC + "/build-probe/lib/libtorch_python.so 2>/dev/null | grep -i 'initModule' | head -5; echo ---; nm -D " + SRC + "/build-probe/lib/libtorch_python.so | wc -l; nm -D " + SRC + "/build-probe/lib/libtorch_python.so | grep -ciE ' T '", cap=800)
R["tpnm_rc"] = rc

print("PROGRESS label=l1p3s35 done=5 total=7 value=initmodule-source-grep", flush=True)
rc, out = run("grep -rn 'initModule' " + SRC + "/torch/csrc/*.cpp " + SRC + "/torch/csrc/*.h 2>/dev/null | head -8 | cut -c1-160", cap=1100)
R["srcgrep_rc"] = rc

print("PROGRESS label=l1p3s35 done=6 total=7 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ciE 'general protection'; true", cap=300)

print("L1P3S35 RESULTS " + json.dumps(R), flush=True)
print("VERDICT L1-P3-S35 initModule diagnosis - FOUND-IN names the lib that exports initModule (step36 relinks _C against it or preloads it); no FOUND-IN + a source definition in a TU the cmake build compiled into another target = step36 adjusts the link set accordingly. No compile this job.", flush=True)
print("PROGRESS label=done done=7 total=7 value=l1p3s35-complete", flush=True)
