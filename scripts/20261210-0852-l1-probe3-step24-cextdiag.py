#!/usr/bin/env python3
"""L1 probe 3 step24: torch._C extension diagnosis.
Step23 (test 200) copied build-probe/lib/*.so into source
torch/lib/ (12 entries) - the global-deps error is gone, but
import now fails one layer deeper: torch/__init__.py raises
ImportError 'Failed to load PyTorch C extensions ... loaded
the torch/_C folder rather than the C extensions'. Step23's
find for _C*.so in build-probe returned NOTHING. This job
diagnoses where (if anywhere) the python C extension lives:
(1) full .so inventory of build-probe (names only, counts);
(2) any file/dir named _C* anywhere in build-probe + source;
(3) ninja target list grep for _C / torch_python / extension;
(4) install_manifest.txt + cmake_install.cmake presence;
(5) what torch/__init__.py expects (grep _C import lines) and
whether libtorch_python.so exports the PyInit__C symbol
(nm -D grep PyInit). NO compile, NO import retry beyond a
pure filesystem/symbol survey, NO kernel launch.
"""
import json, os, subprocess

HOME = os.path.expanduser("~")
R = {}

def run(cmd, timeout=300, cap=2000, env_extra=None):
    print("$ " + cmd[:200], flush=True)
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout, env=env)
        out = (r.stdout + r.stderr).strip()
        print(out[-cap:] if out else "(no output)", flush=True)
        print("rc=%d" % r.returncode, flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print("TIMEOUT after %ds" % timeout, flush=True)
        return -999, ""

print("PROGRESS label=queue done=0 total=7 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 08:52 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step23: import-layout fix", "status": "done", "note": "test 200: libs copied into source torch/lib; import now fails on missing torch._C extension"},
  {"name": "L1 probe 3 step24: torch._C extension diagnosis", "status": "running", "note": "locate _C extension / PyInit symbol / ninja targets / install manifest; no compile, no kernel launch"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": "reshapes on L1 outcome"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; ~/venv-torch-build/bin/python --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:' | head -6", cap=1000)

SRC = os.path.join(HOME, "src/pytorch")
BP = os.path.join(SRC, "build-probe")

print("PROGRESS label=l1p3s24 done=1 total=7 value=so-inventory", flush=True)
rc, out = run("find %s -name '*.so' | wc -l; find %s -name '*.so' -printf '%%f\\n' | sort | head -40" % (BP, BP), cap=1600)
R["so_count_rc"] = rc

print("PROGRESS label=l1p3s24 done=2 total=7 value=find-C-anywhere", flush=True)
rc, out = run("find %s %s -name '_C*' 2>/dev/null | head -20; echo ---; ls -la %s/torch/_C/ 2>/dev/null | head -8" % (BP, SRC, SRC), cap=1400)
R["findc_rc"] = rc

print("PROGRESS label=l1p3s24 done=3 total=7 value=ninja-targets", flush=True)
rc, out = run("cd %s && ~/venv-torch-build/bin/ninja -t targets all 2>/dev/null | grep -iE '_C\\.|torch_python|_extension' | head -20; echo TARGETS_DONE" % BP, cap=1400)
R["targets_rc"] = rc

print("PROGRESS label=l1p3s24 done=4 total=7 value=install-manifest", flush=True)
rc, out = run("ls %s/install_manifest.txt %s/cmake_install.cmake 2>&1; grep -m5 -iE '_C|torch_python' %s/install_manifest.txt 2>/dev/null; echo MANIFEST_DONE; ls %s/caffe2/CMakeFiles/ 2>/dev/null | grep -i python | head -5" % (BP, BP, BP, BP), cap=1200)
R["manifest_rc"] = rc

print("PROGRESS label=l1p3s24 done=5 total=7 value=pyinit-symbol-check", flush=True)
rc, out = run("for f in %s/lib/libtorch_python.so %s/torch/lib/libtorch_python.so; do echo ==$f; nm -D $f 2>/dev/null | grep -i PyInit | head -3; done; grep -nE 'from torch._C|import torch._C|_C import' %s/torch/__init__.py | head -6" % (BP, SRC, SRC), cap=1400)
R["pyinit_rc"] = rc

print("PROGRESS label=l1p3s24 done=6 total=7 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ciE 'general protection'; true", cap=400)

print("L1P3S24 RESULTS " + json.dumps(R), flush=True)
print("VERDICT L1-P3-S24 _C diagnosis - see PyInit / targets / manifest lines above. No compile, no kernel launch.", flush=True)
print("PROGRESS label=done done=7 total=7 value=l1p3s24-complete", flush=True)
