#!/usr/bin/env python3
"""L1 probe 3 step22: build-completion check + torch import probe.
Step21 (test 198) finished the full build: REMAINING 346 -> 1,
BUILDBUILD_RC=0 in 180 s, libtorch_python.so / libtorch.so /
libtorch_cpu.so / libtorch_hip.so all linked under build-probe/lib/.
The remaining_after=1 is suspected to be ninja's 'no work to do'
line counted by wc -l, i.e. the build is actually COMPLETE. This
job: (1) raw ninja -n output (not wc) + a plain ninja re-run rc
(test-first, cheap); (2) lib inventory (sizes); (3) locate the
built torch python package (build-probe/torch/__init__.py?);
(4) ONE timed-subprocess (180 s cap) import probe under
HIP_VISIBLE_DEVICES=1: import torch, print version + hip version,
torch.cuda.is_available(), device_count, device name [NO kernel
launch, NO tensor op - the GPU smoke is step23]. Import failure
is a result, not a job failure. NO compile beyond the ninja
no-op check, NO install into /opt/rocm or site-packages.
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
q = {"updated": "2026-12-10 08:42 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step21: full build chunk 1", "status": "done", "note": "test 198: REMAINING 346 -> 1, build rc=0 in 180s, libtorch_hip/libtorch_python linked - build essentially complete"},
  {"name": "L1 probe 3 step22: completion + import probe", "status": "running", "note": "raw ninja -n + lib inventory + timed import probe under HVD=1 (no kernel launch); GPU smoke is step23"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": "reshapes on L1 outcome"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; ~/venv-torch-build/bin/python --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:' | head -6; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=1200)

ENV2 = {"PYTORCH_ROCM_ARCH": "gfx1010", "ROCM_PATH": "/opt/rocm", "HIP_PATH": "/opt/rocm",
        "USE_ROCM": "1", "USE_CUDA": "0",
        "PATH": HOME + "/venv-torch-build/bin:" + os.environ.get("PATH", "")}
BP = os.path.join(HOME, "src/pytorch/build-probe")

print("PROGRESS label=l1p3s22 done=1 total=6 value=raw-ninja-dryrun", flush=True)
rc, out = run("cd %s && ~/venv-torch-build/bin/ninja -n 2>&1 | head -5; true" % BP, cap=800, env_extra=ENV2)
R["ninja_n_raw_head"] = out[:200]

print("PROGRESS label=l1p3s22 done=2 total=6 value=ninja-noop-rerun", flush=True)
rc, out = run("cd %s && timeout 600 ~/venv-torch-build/bin/ninja -j 8 2>&1 | tail -3" % BP, timeout=660, cap=800, env_extra=ENV2)
R["ninja_rerun_rc"] = rc

print("PROGRESS label=l1p3s22 done=3 total=6 value=lib-inventory", flush=True)
run("ls -la %s/lib/ 2>/dev/null | head -30; du -sh %s 2>/dev/null" % (BP, BP), cap=1800)

print("PROGRESS label=l1p3s22 done=4 total=6 value=locate-torch-package", flush=True)
rc, out = run("ls -d %s/torch %s/torch/__init__.py 2>&1; find %s -maxdepth 3 -name 'version.py' -path '*torch*' 2>/dev/null | head -3; ls %s/torch/lib 2>/dev/null | head -8" % (BP, BP, BP, BP), cap=1000)
R["pkg_probe_rc"] = rc

print("PROGRESS label=l1p3s22 done=5 total=6 value=timed-import-probe-hvd1", flush=True)
probe = ("import torch, sys; print('TORCH', torch.__version__); "
         "print('HIP', torch.version.hip); "
         "print('AVAIL', torch.cuda.is_available()); "
         "print('NDEV', torch.cuda.device_count()); "
         "print('DEV0', torch.cuda.get_device_name(0) if torch.cuda.device_count() else 'none'); "
         "print('IMPORT_PROBE_OK')")
env3 = dict(ENV2); env3["HIP_VISIBLE_DEVICES"] = "1"
env3["PYTHONPATH"] = BP + ":" + os.path.join(HOME, "src/pytorch")
rc, out = run("cd %s && timeout 180 ~/venv-torch-build/bin/python -c \"%s\" 2>&1 | tail -12" % (BP, probe), timeout=240, cap=1600, env_extra=env3)
R["import_rc"] = rc
R["import_ok"] = 1 if "IMPORT_PROBE_OK" in out else 0

print("PROGRESS label=l1p3s22 done=6 total=6 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ciE 'general protection'; true", cap=400)

print("L1P3S22 RESULTS " + json.dumps(R), flush=True)
print("VERDICT L1-P3-S22 completion + import probe - see ninja raw output, lib inventory and IMPORT_PROBE_OK above. No kernel launch attempted.", flush=True)
print("PROGRESS label=done done=6 total=6 value=l1p3s22-complete", flush=True)
