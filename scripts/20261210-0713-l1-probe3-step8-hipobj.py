#!/usr/bin/env python3
"""L1 probe 3 step8: gfx1010 code-object proof on a REAL HIP kernel object.
Step7 compiled c10+c10_hip clean (COMPILE_RC=0, both .so built) but the
artifact check found NO gfx1010 in libc10_hip.so -- that library is
host-side allocator/guard code, so it may carry no device code at all.
This job: (1) dump libc10_hip.so's full offloading table, (2) survey
ATen HIP object targets, (3) build ONE such object (timed subprocess)
and check ITS offloading table + compile command for gfx1010.
NO full build, NO GPU test.
"""
import json, subprocess, time

HOME = "/home/cory"
RESULTS = {}

def run(cmd, timeout=120):
    print("$ " + cmd, flush=True)
    try:
        p = subprocess.run(["bash", "-lc", cmd], capture_output=True,
                           text=True, timeout=timeout)
        out = (p.stdout + p.stderr).strip()
        print(out[-3500:] if out else "(no output)", flush=True)
        print("rc=%d" % p.returncode, flush=True)
        return p.returncode
    except subprocess.TimeoutExpired:
        print("TIMEOUT after %ds" % timeout, flush=True)
        return -99

# --- step 0: queue.json ---
print("PROGRESS label=queue done=0 total=7 value=writing-queue-json", flush=True)
q = [
    {"id": "L0", "name": "Resource monitors (nvtop/btop)", "status": "done"},
    {"id": "L0b", "name": "Mission Center install", "status": "done"},
    {"id": "L1", "name": "Torch probes gfx1010 - probe 3 step8: HIP kernel object gfx1010 proof", "status": "running"},
    {"id": "L5", "name": "Watch page rebuild (Jobs/Monitor tabs)", "status": "done"},
    {"id": "L2", "name": "llama.cpp Linux build", "status": "blocked"},
    {"id": "L3", "name": "Library re-verification w/ clock+power logging", "status": "queued"},
    {"id": "L4", "name": "Tensile generation for gfx1010 (5700 XT only)", "status": "done"},
]
with open(HOME + "/joe-link/queue.json", "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

# --- env header ---
print("=== ENV HEADER ===", flush=True)
RESULTS["env_rc"] = run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; "
                        "~/venv-torch-build/bin/python --version; "
                        "/opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:|Marketing' | head -8")
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -14")

# --- step 1: full offload dump of libc10_hip.so ---
print("PROGRESS label=l1p3s8 done=1 total=7 value=c10hip-offload-dump", flush=True)
RESULTS["dump_rc"] = run(
    "SO=~/src/pytorch/build-probe/lib/libc10_hip.so; "
    "/opt/rocm/bin/llvm-objdump --offloading $SO 2>&1 | head -20; echo ---; "
    "strings $SO | grep -i -m5 'gfx[0-9]' || true")

# --- step 2: survey ATen HIP object targets ---
print("PROGRESS label=l1p3s8 done=2 total=7 value=hip-object-survey", flush=True)
RESULTS["survey_rc"] = run(
    "cd ~/src/pytorch/build-probe && ~/venv-torch-build/bin/ninja -t targets all 2>/dev/null "
    "| grep -E 'native/hip.*\\.o:' | head -12; echo COUNT=; "
    "~/venv-torch-build/bin/ninja -t targets all 2>/dev/null | grep -cE 'native/hip.*\\.o:' || true")

# --- step 3: build ONE HIP object + check it (timed, in python) ---
print("PROGRESS label=l1p3s8 done=3 total=7 value=building-one-hip-object", flush=True)
t0 = time.time()
pick = ""
try:
    p = subprocess.run(["bash", "-lc",
        "cd ~/src/pytorch/build-probe && ~/venv-torch-build/bin/ninja -t targets all 2>/dev/null "
        "| grep -E 'native/hip.*\\.o:' | cut -d: -f1 | sort | head -40"],
        capture_output=True, text=True, timeout=120)
    cands = [l.strip() for l in p.stdout.splitlines() if l.strip()]
    print("candidates=%d first=%s" % (len(cands), cands[0] if cands else "NONE"), flush=True)
    # prefer a small well-known kernel file if present
    for pref in ("Activation", "Reduce", "Foreach", "Binary"):
        for c in cands:
            if pref in c:
                pick = c; break
        if pick: break
    if not pick and cands:
        pick = cands[0]
except Exception as e:
    print("pick error: %r" % e, flush=True)
print("PICK=" + (pick or "NONE"), flush=True)
RESULTS["pick"] = pick
if pick:
    RESULTS["objbuild_rc"] = run(
        "cd ~/src/pytorch/build-probe && timeout 900 ~/venv-torch-build/bin/ninja '%s' "
        "> ~/torch-hipobj.log 2>&1; echo OBJBUILD_RC=$?; tail -4 ~/torch-hipobj.log" % pick,
        timeout=1000)
    RESULTS["objbuild_secs"] = round(time.time() - t0, 1)
    print("PROGRESS label=l1p3s8 done=4 total=7 value=object-gfx1010-check", flush=True)
    RESULTS["objcheck_rc"] = run(
        "OBJ=$(find ~/src/pytorch/build-probe -path '*%s' 2>/dev/null | head -1); "
        "echo OBJ=$OBJ; ls -la $OBJ 2>/dev/null; "
        "/opt/rocm/bin/llvm-objdump --offloading $OBJ 2>&1 | head -12; echo ---GFXCOUNT---; "
        "/opt/rocm/bin/llvm-objdump --offloading $OBJ 2>/dev/null | grep -c gfx1010 || true; "
        "cd ~/src/pytorch/build-probe && ~/venv-torch-build/bin/ninja -t commands '%s' 2>/dev/null "
        "| tail -1 | grep -o -m2 -E -- '--offload-arch=[a-z0-9]+|gfx1010' | head -4 || true" % (pick.split("/")[-1], pick))
else:
    RESULTS["objbuild_rc"] = -1

# --- step 4: disk + dmesg ---
print("PROGRESS label=l1p3s8 done=5 total=7 value=disk-and-dmesg", flush=True)
RESULTS["disk_rc"] = run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -iE 'general protection' | tail -2; true")

print("L1P3S8 RESULTS " + json.dumps(RESULTS), flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -12")
print("VERDICT L1-P3-S8 HIP object proof - see OBJBUILD_RC / offload dump / GFXCOUNT above. "
      "No full build started, no GPU test run.", flush=True)
print("PROGRESS label=done done=7 total=7 value=l1p3s8-complete", flush=True)
