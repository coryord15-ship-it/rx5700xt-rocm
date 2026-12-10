#!/usr/bin/env python3
"""L1 probe 3 step20: offload survey after step19. Step19 (test 196)
finally BUILT the single HIP object target: reconfigure with
-DUSE_ROCM_CK_GEMM=OFF rc=0, BGEMM_STEPS_IN_PLAN=0, resume -j8
OBJBUILD_RC=0 in 510 s, Activation.cpp.o exists (33,008 bytes).
BUT llvm-objdump --offloading on it shows only 'file format
elf64-x86-64' and GFXCOUNT=0 - no offload bundles at all. That may
mean Activation.cpp is a host-side .cpp TU with no device kernels
(the step8 target-choice suspicion returns), NOT that gfx1010 code
objects are missing from the build. This job: (1) the Activation
compile command (does it carry --offload-arch=gfx1010?); (2) scan
ALL built torch_hip .o files with llvm-objdump --offloading and
count how many carry ANY offload bundle and how many name gfx1010;
(3) list .hip.o ninja targets; (4) build ONE real .hip.o target
(timed, -j8, 1200 s cap) and objdump IT. NO full build, NO GPU test.
"""
import json, os, subprocess, time

HOME = os.path.expanduser("~")
OBJDUMP = "/opt/rocm-7.2.4/lib/llvm/bin/llvm-objdump"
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

print("PROGRESS label=queue done=0 total=7 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 08:35 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step19: CK-GEMM OFF + HIP-object build", "status": "done", "note": "test 196: OBJBUILD_RC=0, Activation.cpp.o built, but GFXCOUNT=0 - no offload bundles in that TU"},
  {"name": "L1 probe 3 step20: offload survey + real .hip.o build", "status": "running", "note": "Activation compile command, scan all built torch_hip .o for offload/gfx1010, build one real .hip.o target and objdump it; NO full build, NO GPU test"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": "reshapes on L1 outcome"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; ~/venv-torch-build/bin/python --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:' | head -6", cap=900)

ENV2 = {"PYTORCH_ROCM_ARCH": "gfx1010", "ROCM_PATH": "/opt/rocm", "HIP_PATH": "/opt/rocm",
        "PATH": HOME + "/venv-torch-build/bin:" + os.environ.get("PATH", "")}
BP = os.path.join(HOME, "src/pytorch/build-probe")
ACT = "caffe2/CMakeFiles/torch_hip.dir/__/aten/src/ATen/native/hip/Activation.cpp.o"

print("PROGRESS label=l1p3s20 done=1 total=7 value=activation-compile-command", flush=True)
rc, out = run("cd %s && ~/venv-torch-build/bin/ninja -t commands '%s' 2>/dev/null | tail -1 | tr ' ' '\\n' | grep -iE 'offload|gfx|hipcc|clang' | head -20; true" % (BP, ACT), cap=1600, env_extra=ENV2)
R["act_cmd_rc"] = rc

print("PROGRESS label=l1p3s20 done=2 total=7 value=scan-built-objects-for-offload", flush=True)
scan = r'''
import glob, os, subprocess
od = "/opt/rocm-7.2.4/lib/llvm/bin/llvm-objdump"
objs = sorted(glob.glob(os.path.expanduser("~/src/pytorch/build-probe/caffe2/CMakeFiles/torch_hip.dir/**/*.o"), recursive=True))
print("BUILT_TORCH_HIP_OBJECTS=%d" % len(objs))
any_off = 0; gfx = 0; examples = []
for o in objs:
    try:
        r = subprocess.run([od, "--offloading", o], capture_output=True, text=True, timeout=20)
        t = r.stdout + r.stderr
    except Exception:
        continue
    if "offload" in t.lower() or "elf64-unknown" in t or "bundle" in t.lower():
        any_off += 1
    if "gfx1010" in t:
        gfx += 1
        if len(examples) < 5: examples.append(o.split("torch_hip.dir/")[-1])
print("ANY_OFFLOAD=%d GFX1010=%d" % (any_off, gfx))
for e in examples: print("GFX_EXAMPLE " + e)
'''
rc, out = run("~/venv-torch-build/bin/python -c '%s'" % scan.replace("'", "'\\''"), timeout=900, cap=1600, env_extra=ENV2)
R["scan_rc"] = rc
for line in out.splitlines():
    if line.startswith("ANY_OFFLOAD="):
        try:
            R["any_offload"] = int(line.split()[0].split("=")[1]); R["gfx1010_objs"] = int(line.split()[1].split("=")[1])
        except Exception: pass

print("PROGRESS label=l1p3s20 done=3 total=7 value=list-hip-object-targets", flush=True)
rc, out = run("cd %s && ~/venv-torch-build/bin/ninja -t targets all 2>/dev/null | grep -E '\\.hip\\.o:' | head -12; echo ---COUNT---; ~/venv-torch-build/bin/ninja -t targets all 2>/dev/null | grep -cE '\\.hip\\.o:'; true" % BP, cap=1800, env_extra=ENV2)
R["targets_rc"] = rc
hip_targets = []
for line in out.splitlines():
    line = line.strip()
    if line.endswith(".hip.o:") or ".hip.o:" in line:
        hip_targets.append(line.split(":")[0].strip())

print("PROGRESS label=l1p3s20 done=4 total=7 value=build-one-real-hip-object", flush=True)
build_rc = -2; pick = ""
if hip_targets:
    pick = hip_targets[0]
    log = os.path.join(HOME, "torch-hipobj6.log")
    cmd = "cd %s && timeout 1200 ~/venv-torch-build/bin/ninja -j 8 '%s' > %s 2>&1; echo HIPOBJ_RC=$?; tail -3 %s" % (BP, pick, log, log)
    rc, out = run(cmd, timeout=1300, cap=1600, env_extra=ENV2)
    build_rc = rc
    print("HIP_PICK=%s" % pick, flush=True)
    rc2, out2 = run("%s --offloading '%s/%s' 2>&1 | head -25; echo ---GFXCOUNT---; %s --offloading '%s/%s' 2>&1 | grep -c gfx1010; true" % (OBJDUMP, BP, pick, OBJDUMP, BP, pick), cap=2000)
    R["hip_objdump_rc"] = rc2
    for line in out2.splitlines():
        if line.strip().isdigit():
            R["hip_gfxcount"] = int(line.strip())
else:
    print("NO .hip.o targets found in ninja target list - build skipped", flush=True)
R["hip_build_rc"] = build_rc; R["hip_pick"] = pick

print("PROGRESS label=l1p3s20 done=5 total=7 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ciE 'general protection'; true", cap=400)

print("PROGRESS label=l1p3s20 done=6 total=7 value=summary", flush=True)
print("L1P3S20 RESULTS " + json.dumps(R), flush=True)
print("VERDICT L1-P3-S20 offload survey - see ANY_OFFLOAD / GFX1010 counts, the Activation compile flags, and the real .hip.o objdump above. No full build started, no GPU test run.", flush=True)
print("PROGRESS label=done done=7 total=7 value=l1p3s20-complete", flush=True)
