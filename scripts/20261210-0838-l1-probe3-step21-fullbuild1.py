#!/usr/bin/env python3
"""L1 probe 3 step21: full-build chunk 1. Step20 (test 197) PROVED
the compile route end to end: of 257 built torch_hip objects, 208
carry offload bundles and 169 name gfx1010; a real .hip.o
(torch_hip_generated_Sleep.hip.o) objdumps a
hipv4-amdgcn-amd-amdhsa--gfx1010 bundle. So build-probe genuinely
compiles device code for gfx1010 under ROCm 7.2.4 with the step13/
step19 flags (attention OFF, USE_ROCM_CK_GEMM=OFF). This job starts
the FULL build as a resumable chunk: (1) count remaining steps
(ninja -n, default target); (2) run ninja -j 8 (default target)
with PROGRESS streamed every ~30 s from the log tail, internal cap
3000 s, log ~/torch-fullbuild1.log; hitting the cap is a CHUNK
BOUNDARY, not a failure - ninja resumes where it stopped in the
next chunk job. (3) Report last [n/total], FAILED lines if any,
disk. NO GPU test (compile only; the GPU smoke comes after a
linked libtorch_hip exists).
"""
import json, os, re, subprocess, time

HOME = os.path.expanduser("~")
LOG = os.path.join(HOME, "torch-fullbuild1.log")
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
q = {"updated": "2026-12-10 08:38 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step20: offload survey", "status": "done", "note": "test 197: compile route PROVEN - 169 built objects carry gfx1010 offload bundles, real .hip.o shows hipv4 gfx1010 bundle"},
  {"name": "L1 probe 3 step21: full build chunk 1", "status": "running", "note": "ninja -j8 default target, streamed PROGRESS, 3000s chunk cap, log ~/torch-fullbuild1.log; resumable - a cap hit is a chunk boundary, not a failure; NO GPU test"},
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

print("PROGRESS label=l1p3s21 done=1 total=6 value=count-remaining-steps", flush=True)
rc, out = run("cd %s && ~/venv-torch-build/bin/ninja -n 2>/dev/null | wc -l; true" % BP, cap=400, env_extra=ENV2)
rem = -1
for line in out.splitlines():
    if line.strip().isdigit():
        rem = int(line.strip())
R["remaining_before"] = rem
print("REMAINING_BEFORE=%d" % rem, flush=True)

print("PROGRESS label=l1p3s21 done=2 total=6 value=full-build-chunk1-j8", flush=True)
cmd = "cd %s && ~/venv-torch-build/bin/ninja -j 8 > %s 2>&1" % (BP, LOG)
env = dict(os.environ); env.update(ENV2)
t0 = time.time()
proc = subprocess.Popen(cmd, shell=True, env=env)
build_rc = None
while True:
    r = proc.poll()
    elapsed = time.time() - t0
    done_n, tot_n = 0, 0
    try:
        with open(LOG, "rb") as f:
            f.seek(0, 2); sz = f.tell(); f.seek(max(0, sz - 4000))
            tail = f.read().decode("utf-8", "replace")
        m = re.findall(r"\[(\d+)/(\d+)\]", tail)
        if m:
            done_n, tot_n = int(m[-1][0]), int(m[-1][1])
    except Exception:
        pass
    print("PROGRESS label=fullbuild1 done=%d total=%d value=chunk1-elapsed-%ds" % (done_n, tot_n if tot_n else max(rem, 1), int(elapsed)), flush=True)
    if r is not None:
        build_rc = r
        break
    if elapsed > 3000:
        proc.kill()
        build_rc = -999
        print("CHUNK CAP 3000s reached - killed; this is a chunk boundary, ninja resumes next chunk", flush=True)
        break
    time.sleep(30)
print("BUILDBUILD_RC=%s elapsed=%.0fs" % (build_rc, time.time() - t0), flush=True)
R["build_rc"] = build_rc
R["elapsed_s"] = int(time.time() - t0)

print("PROGRESS label=l1p3s21 done=3 total=6 value=build-tail-and-failures", flush=True)
run("grep -n 'FAILED:' %s | head -6; grep -m4 -iE 'error:' %s | cut -c1-180; tail -4 %s" % (LOG, LOG, LOG), cap=2200)

print("PROGRESS label=l1p3s21 done=4 total=6 value=count-remaining-after", flush=True)
rc, out = run("cd %s && ~/venv-torch-build/bin/ninja -n 2>/dev/null | wc -l; ls -la %s/libtorch_hip.so %s/libtorch_cpu.so 2>&1 | head -4; true" % (BP, BP, BP), cap=800, env_extra=ENV2)
rem2 = -1
for line in out.splitlines():
    if line.strip().isdigit():
        rem2 = int(line.strip()); break
R["remaining_after"] = rem2
print("REMAINING_AFTER=%d" % rem2, flush=True)

print("PROGRESS label=l1p3s21 done=5 total=6 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ciE 'general protection'; true", cap=400)

print("PROGRESS label=l1p3s21 done=6 total=6 value=summary", flush=True)
print("L1P3S21 RESULTS " + json.dumps(R), flush=True)
print("VERDICT L1-P3-S21 full-build chunk 1 - see REMAINING_BEFORE/AFTER, BUILDBUILD_RC, FAILED lines above. Compile only, no GPU test run.", flush=True)
print("PROGRESS label=done done=6 total=6 value=l1p3s21-complete", flush=True)
