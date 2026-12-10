#!/usr/bin/env python3
"""L1 probe 3 step37: locate/build torch_shm_manager + import re-probe.
Step36 (test 213): the C-mode _C works - import now reaches
torch/__init__.py:2099 _C._initExtension -> _manager_path() and fails:
RuntimeError Unable to find torch_shm_manager at
~/src/pytorch/torch/bin/torch_shm_manager. This job: find any
torch_shm_manager binary in the build tree / source tree, check ninja
targets for it, check torch/bin/ and its source (torch/lib/libshm),
copy a found binary into torch/bin/ (chmod +x), and - only if placed -
re-run the timed (180 s) import probe under HIP_VISIBLE_DEVICES=1
with PYTHONPATH=~/src/pytorch. NO kernel launch.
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

print("PROGRESS label=queue done=0 total=8 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 09:45 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step36: C-mode stub recompile + import probe", "status": "done", "note": "test 213: _C fixed (plain initModule, NEEDED ok); import now fails only on missing torch/bin/torch_shm_manager"},
  {"name": "L1 probe 3 step37: torch_shm_manager hunt + import re-probe", "status": "running", "note": "find/copy shm_manager into torch/bin, timed import probe HVD=1, NO kernel launch"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": "reshapes on L1 outcome"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; ~/venv-torch-build/bin/python --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:' | head -6", cap=800)

SRC = os.path.join(HOME, "src/pytorch")
PY = os.path.join(HOME, "venv-torch-build/bin/python")
BP = os.path.join(SRC, "build-probe")

print("PROGRESS label=l1p3s37 done=1 total=8 value=find-shm-manager", flush=True)
rc, out = run("find " + SRC + " -name '*shm_manager*' -o -name 'torch_shm*' 2>/dev/null | head -20; echo ---BIN---; ls -la " + SRC + "/torch/bin/ 2>&1 | head -10; echo ---LIBSHM---; ls " + SRC + "/torch/lib/libshm/ 2>/dev/null | head -20", cap=1400)
R["find_rc"] = rc
R["found_paths"] = out.count("shm_manager")

print("PROGRESS label=l1p3s37 done=2 total=8 value=ninja-targets", flush=True)
rc, out = run("grep -c 'shm_manager' " + BP + "/build.ninja 2>/dev/null; grep -oE 'build [^:]*shm_manager[^:]*:' " + BP + "/build.ninja 2>/dev/null | head -5; true", cap=800)
R["ninja_rc"] = rc

print("PROGRESS label=l1p3s37 done=3 total=8 value=place-if-found", flush=True)
R["placed"] = 0
R["place_rc"] = -1
# pick the first executable-looking candidate outside torch/bin itself
rc, out = run("for f in $(find " + BP + " -name 'torch_shm_manager' -type f 2>/dev/null | head -3); do echo CANDIDATE $f; ls -la $f; done; true", cap=800)
cand = ""
for line in out.splitlines():
    if line.startswith("CANDIDATE "):
        cand = line.split(" ", 1)[1].strip()
        break
if cand:
    rc, out = run("mkdir -p " + SRC + "/torch/bin && cp -v " + cand + " " + SRC + "/torch/bin/torch_shm_manager && chmod +x " + SRC + "/torch/bin/torch_shm_manager && ls -la " + SRC + "/torch/bin/", cap=800)
    R["place_rc"] = rc
    R["placed"] = 1 if rc == 0 else 0
else:
    print("NO BINARY FOUND in build-probe - compile route is next step", flush=True)

print("PROGRESS label=l1p3s37 done=4 total=8 value=import-probe", flush=True)
R["import_ok"] = 0
R["import_rc"] = -1
if R["placed"] or os.path.exists(os.path.join(SRC, "torch/bin/torch_shm_manager")):
    probe = os.path.join(HOME, "torch_import_probe.py")
    rc, out = run("cd " + SRC + " && HIP_VISIBLE_DEVICES=1 PYTHONPATH=" + SRC + " timeout 180 " + PY + " " + probe + " 2>&1 | tail -30; echo IMPORT_PIPE_DONE", timeout=240, cap=1600)
    R["import_rc"] = rc
    R["import_ok"] = 1 if "IMPORT_PROBE_OK" in out else 0
else:
    print("IMPORT PROBE SKIPPED: torch_shm_manager not placed", flush=True)

print("PROGRESS label=l1p3s37 done=5 total=8 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ciE 'general protection'; true", cap=300)

print("PROGRESS label=l1p3s37 done=6 total=8 value=wrap-up", flush=True)
print("L1P3S37 RESULTS " + json.dumps(R), flush=True)
print("VERDICT L1-P3-S37 shm_manager hunt - find/ninja/place outcome and the import probe result are in the sections above. No kernel launch this job.", flush=True)
print("PROGRESS label=done done=8 total=8 value=l1p3s37-complete", flush=True)
