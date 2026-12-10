#!/usr/bin/env python3
"""L1 probe 3 step23: import-layout fix + import re-probe.
Step22 (test 199) confirmed the build COMPLETE (ninja no-op,
all libtorch libs in build-probe/lib/) but the import probe
failed: python loaded the SOURCE tree torch/__init__.py, whose
_load_global_deps expects torch/lib/libtorch_global_deps.so
inside the source package - the pure-cmake build put the libs
in build-probe/lib/ instead (what setup.py would copy over).
This job: (1) inspect both layouts (build-probe/torch contents,
source torch/lib, torch/version.py, _C extension location);
(2) copy build-probe/lib/*.so into ~/src/pytorch/torch/lib/
ONLY the ones missing there (cp -n, reversible, source tree is
Cory's own clone); (3) retry the timed (180 s) import probe
under HIP_VISIBLE_DEVICES=1 with PYTHONPATH=source root:
version / HIP / is_available / device name. NO kernel launch,
NO tensor op - the GPU smoke is step24. NO /opt/rocm changes.
"""
import json, os, subprocess

HOME = os.path.expanduser("~")
R = {}

def run(cmd, timeout=300, cap=2400, env_extra=None):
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

print("PROGRESS label=queue done=0 total=6 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 08:48 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step22: completion + import probe", "status": "done", "note": "test 199: build COMPLETE (ninja no-op); import failed on layout - source torch/lib lacks libtorch_global_deps.so"},
  {"name": "L1 probe 3 step23: import-layout fix + re-probe", "status": "running", "note": "copy build libs into source torch/lib (missing only), retry timed import under HVD=1; GPU smoke is step24"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": "reshapes on L1 outcome"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; ~/venv-torch-build/bin/python --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:' | head -6; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=1200)

SRC = os.path.join(HOME, "src/pytorch")
BP = os.path.join(SRC, "build-probe")
ENV2 = {"PYTORCH_ROCM_ARCH": "gfx1010", "ROCM_PATH": "/opt/rocm", "HIP_PATH": "/opt/rocm",
        "USE_ROCM": "1", "USE_CUDA": "0",
        "PATH": HOME + "/venv-torch-build/bin:" + os.environ.get("PATH", "")}

print("PROGRESS label=l1p3s23 done=1 total=6 value=layout-inspect", flush=True)
run("ls %s/torch/ 2>/dev/null | head -20; echo ---SRCLIB---; ls %s/torch/lib/ 2>/dev/null | head -20; echo ---VERSION---; ls -la %s/torch/version.py %s/torch/version.py 2>&1; echo ---CEXT---; find %s -maxdepth 2 -name '_C*.so' 2>/dev/null | head -3; find %s/torch -maxdepth 1 -name '*.so' 2>/dev/null | head -5" % (BP, SRC, BP, SRC, BP, SRC), cap=1800)

print("PROGRESS label=l1p3s23 done=2 total=6 value=copy-libs-into-source-torch-lib", flush=True)
rc, out = run("mkdir -p %s/torch/lib && cp -nv %s/lib/*.so %s/torch/lib/ 2>&1 | tail -8; ls %s/torch/lib/ | wc -l" % (SRC, BP, SRC, SRC), cap=1200)
R["copy_rc"] = rc

print("PROGRESS label=l1p3s23 done=3 total=6 value=cext-and-version-check", flush=True)
rc, out = run("find %s -name '_C*.so' 2>/dev/null | head -3; ls %s/torch/_C* 2>/dev/null | head -3; head -5 %s/torch/version.py 2>/dev/null; ls %s/torch/ | head -10" % (BP, SRC, SRC, BP), cap=1200)
R["cext_rc"] = rc

print("PROGRESS label=l1p3s23 done=4 total=6 value=timed-import-probe-hvd1", flush=True)
probe = ("import torch, sys; print('TORCH', torch.__version__); "
         "print('HIP', torch.version.hip); "
         "print('AVAIL', torch.cuda.is_available()); "
         "print('NDEV', torch.cuda.device_count()); "
         "print('DEV0', torch.cuda.get_device_name(0) if torch.cuda.device_count() else 'none'); "
         "print('IMPORT_PROBE_OK')")
env3 = dict(ENV2); env3["HIP_VISIBLE_DEVICES"] = "1"
env3["PYTHONPATH"] = SRC
rc, out = run("cd %s && timeout 180 ~/venv-torch-build/bin/python -c \"%s\" 2>&1 | tail -14" % (SRC, probe), timeout=240, cap=1800, env_extra=env3)
R["import_rc"] = rc
R["import_ok"] = 1 if "IMPORT_PROBE_OK" in out else 0

print("PROGRESS label=l1p3s23 done=5 total=6 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ciE 'general protection'; true", cap=400)

print("L1P3S23 RESULTS " + json.dumps(R), flush=True)
print("VERDICT L1-P3-S23 import-layout fix - see IMPORT_PROBE_OK above. No kernel launch attempted.", flush=True)
print("PROGRESS label=done done=6 total=6 value=l1p3s23-complete", flush=True)
