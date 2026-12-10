#!/usr/bin/env python3
"""L1 probe 3 step15: resume step13's single-HIP-object build.
Step14 (test 191) found step13's ninja log (~/torch-hipobj3.log,
1216 lines) stops at [1056/1971] building torch_cpu objects with
NO FAILED line and NO error - the run ended mid-stream for an
unknown reason (OOM-kill of a compiler or of ninja itself is the
prime suspect on a 30G box at default ninja parallelism), and the
target HIP object Activation.cpp.o was never built (ninja builds
its ~1971 dependency steps first; the HIP objects come late).
This job: (1) check dmesg for OOM/killed-process evidence + free
RAM; (2) count remaining steps via ninja -n; (3) RESUME the same
target build with -j 8 (ninja resumes from the 1056 completed
steps), streaming PROGRESS from the log every ~30 s, timed cap
3000 s, log to ~/torch-hipobj4.log; (4) ls the exact object +
real llvm-objdump offload check for gfx1010. NO full build,
NO GPU test.
"""
import json, os, re, subprocess, time

HOME = os.path.expanduser("~")
PICK = "caffe2/CMakeFiles/torch_hip.dir/__/aten/src/ATen/native/hip/Activation.cpp.o"
OBJDUMP = "/opt/rocm-7.2.4/lib/llvm/bin/llvm-objdump"
LOG = os.path.join(HOME, "torch-hipobj4.log")
RESULTS = {}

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
q = {"updated": "2026-12-10 07:55 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: gfx1201 co-visible poisons gfx1010 HIP launch (test 97); workaround HVD=1 proven"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 probe 3 step14: step13 object outcome diagnosis", "status": "done", "note": "test 191: hipobj3 log stops at 1056/1971, NO FAILED line; HIP object never built - step13 ninja ended mid-stream"},
  {"name": "L1 probe 3 step15: resume HIP-object build (-j8, streamed)", "status": "running", "note": "OOM check, ninja -n remaining count, resume same target, objdump gfx1010 check; NO full build, NO GPU test"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": "reshapes on L1 outcome"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; ~/venv-torch-build/bin/python --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:' | head -6", cap=900)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -10", cap=500)

print("PROGRESS label=l1p3s15 done=1 total=7 value=oom-and-ram-check", flush=True)
rc, out = run("free -h | head -3; sudo -n dmesg 2>/dev/null | grep -iE 'oom|killed process|out of memory' | tail -6; echo ---HIPOBJ3-END---; tail -3 ~/torch-hipobj3.log 2>/dev/null; true", cap=1800)
RESULTS["oom_rc"] = rc

print("PROGRESS label=l1p3s15 done=2 total=7 value=remaining-steps", flush=True)
env2 = {"PYTORCH_ROCM_ARCH": "gfx1010", "ROCM_PATH": "/opt/rocm", "HIP_PATH": "/opt/rocm",
        "PATH": HOME + "/venv-torch-build/bin:" + os.environ.get("PATH", "")}
rc, out = run("cd ~/src/pytorch/build-probe && ~/venv-torch-build/bin/ninja -n '%s' 2>/dev/null | wc -l; ls ~/src/pytorch/build-probe/caffe2/CMakeFiles/torch_hip.dir/__/aten/src/ATen/native/hip/*.o 2>/dev/null | wc -l" % PICK, cap=800, env_extra=env2)
RESULTS["dryrun_rc"] = rc

print("PROGRESS label=l1p3s15 done=3 total=7 value=resume-object-build-j8", flush=True)
cmd = "cd ~/src/pytorch/build-probe && ~/venv-torch-build/bin/ninja -j 8 '%s' > %s 2>&1" % (PICK, LOG)
env = dict(os.environ); env.update(env2)
t0 = time.time()
proc = subprocess.Popen(cmd, shell=True, env=env)
build_rc = None
while True:
    r = proc.poll()
    elapsed = time.time() - t0
    # read progress from log tail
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
    print("PROGRESS label=objbuild done=%d total=%d value=resume-j8-elapsed-%ds" % (done_n, tot_n if tot_n else 1971, int(elapsed)), flush=True)
    if r is not None:
        build_rc = r
        break
    if elapsed > 3000:
        proc.kill()
        build_rc = -999
        print("BUILD TIMEOUT after 3000s - killed (HANG verdict for this step)", flush=True)
        break
    time.sleep(30)
print("OBJBUILD_RC=%s elapsed=%.0fs" % (build_rc, time.time() - t0), flush=True)
RESULTS["objbuild_rc"] = build_rc if build_rc is not None else -1
rc, out = run("grep -n 'FAILED:' %s | head -4; tail -4 %s" % (LOG, LOG), cap=1600)
RESULTS["logtail_rc"] = rc

print("PROGRESS label=l1p3s15 done=5 total=7 value=object-and-objdump", flush=True)
rc, out = run("ls -la ~/src/pytorch/build-probe/%s 2>&1 | head -2; echo ---OFFLOAD---; %s --offloading ~/src/pytorch/build-probe/%s 2>&1 | head -30; echo ---GFXCOUNT---; %s --offloading ~/src/pytorch/build-probe/%s 2>&1 | grep -c gfx1010; true" % (PICK, OBJDUMP, PICK, OBJDUMP, PICK), cap=2600)
RESULTS["objdump_rc"] = rc

print("PROGRESS label=l1p3s15 done=6 total=7 value=disk-and-dmesg", flush=True)
run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -iE 'general protection' | tail -2; true", cap=500)

print("L1P3S15 RESULTS " + json.dumps(RESULTS), flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -10", cap=500)
print("VERDICT L1-P3-S15 resumed HIP-object build - see OBJBUILD_RC / object ls / GFXCOUNT above. No full build started, no GPU test run.", flush=True)
print("PROGRESS label=done done=7 total=7 value=l1p3s15-complete", flush=True)
