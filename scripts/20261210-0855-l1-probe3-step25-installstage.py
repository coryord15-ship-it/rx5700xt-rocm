#!/usr/bin/env python3
"""L1 probe 3 step25: cmake --install staging trial.
Step24 (test 201): build-probe holds 11 .so, no _C*.so anywhere,
no install_manifest.txt (cmake --install never ran), and
libtorch_python.so exports NO PyInit symbol - the torch._C
extension is not hiding under another name in the build output.
Hypothesis: the install step lays out the python package
(including the _C extension module, possibly as functorch/_C
under the installed torch tree). This job: (1) read the cached
CMAKE_INSTALL_PREFIX; (2) timed `cmake --install build-probe
--prefix ~/torch-install-probe` (copy/layout only, log on box);
(3) inventory the staging tree (_C* find, .so count, torch
__init__.py location); (4) ONLY if a staged torch package with
a _C*.so exists, ONE timed (180 s) import probe with
PYTHONPATH=<staging parent> under HIP_VISIBLE_DEVICES=1
(version / HIP / is_available / device name; NO kernel launch).
Nothing into /opt/rocm, nothing overwritten in the source tree.
"""
import json, os, subprocess, glob

HOME = os.path.expanduser("~")
R = {}

def run(cmd, timeout=300, cap=2000, env_extra=None):
    print("$ " + cmd[:220], flush=True)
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
q = {"updated": "2026-12-10 08:55 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step24: torch._C extension diagnosis", "status": "done", "note": "test 201: no _C*.so anywhere, no install manifest, libtorch_python.so has no PyInit symbol"},
  {"name": "L1 probe 3 step25: cmake --install staging trial", "status": "running", "note": "install to ~/torch-install-probe, inventory for _C, conditional timed HVD=1 import probe; no kernel launch"},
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
STAGE = os.path.join(HOME, "torch-install-probe")

print("PROGRESS label=l1p3s25 done=1 total=7 value=cache-prefix", flush=True)
rc, out = run("grep -E '^CMAKE_INSTALL_PREFIX' %s/CMakeCache.txt; ls -d %s 2>/dev/null || echo NO_STAGE_YET" % (BP, STAGE), cap=800)
R["prefix_rc"] = rc

print("PROGRESS label=l1p3s25 done=2 total=7 value=cmake-install", flush=True)
rc, out = run("timeout 600 ~/venv-torch-build/bin/cmake --install %s --prefix %s > ~/torch-install.log 2>&1; echo INSTALL_RC=$?; tail -15 ~/torch-install.log" % (BP, STAGE), timeout=660, cap=1600)
R["install_rc"] = rc

print("PROGRESS label=l1p3s25 done=3 total=7 value=stage-inventory", flush=True)
rc, out = run("find %s -name '_C*' 2>/dev/null | head -10; echo ---SOCOUNT; find %s -name '*.so' 2>/dev/null | wc -l; echo ---TORCHINIT; find %s -path '*/torch/__init__.py' 2>/dev/null | head -3; echo ---TOP; ls %s 2>/dev/null" % (STAGE, STAGE, STAGE, STAGE), cap=1400)
R["inventory_rc"] = rc

print("PROGRESS label=l1p3s25 done=4 total=7 value=import-probe-conditional", flush=True)
inits = glob.glob(os.path.join(STAGE, "**", "torch", "__init__.py"), recursive=True)
cexts = glob.glob(os.path.join(STAGE, "**", "_C*.so"), recursive=True)
R["staged_torch_init"] = len(inits)
R["staged_cext"] = len(cexts)
import_ok = 0
if inits and cexts:
    parent = os.path.dirname(os.path.dirname(inits[0]))
    probe = ("import torch; print('VERSION', torch.__version__); "
             "print('HIP', torch.version.hip); "
             "print('AVAIL', torch.cuda.is_available()); "
             "print('DEV0', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); "
             "print('IMPORT_PROBE_OK')")
    rc, out = run("HIP_VISIBLE_DEVICES=1 PYTHONPATH=%s timeout 180 ~/venv-torch-build/bin/python -c \"%s\"" % (parent, probe),
                  timeout=240, cap=1600, env_extra={"HIP_VISIBLE_DEVICES": "1"})
    import_ok = 1 if "IMPORT_PROBE_OK" in out else 0
    R["import_rc"] = rc
else:
    print("NO_STAGED_CEXT_OR_TORCH_PACKAGE - import probe skipped (setup.py develop route is next)", flush=True)
R["import_ok"] = import_ok

print("PROGRESS label=l1p3s25 done=5 total=7 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ciE 'general protection'; true", cap=400)

print("PROGRESS label=l1p3s25 done=6 total=7 value=results", flush=True)
print("L1P3S25 RESULTS " + json.dumps(R), flush=True)
print("VERDICT L1-P3-S25 install staging - see staged _C count + import_ok above. No kernel launch.", flush=True)
print("PROGRESS label=done done=7 total=7 value=l1p3s25-complete", flush=True)
