import json, os, subprocess

HOME = os.path.expanduser("~")
HIPCC = "/opt/rocm/bin/hipcc"

def run(cmd, timeout=120, env=None):
    print("$", cmd, flush=True)
    e = dict(os.environ); e.update(env or {})
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        out = (r.stdout + r.stderr).strip()
        print(out[-3000:] if out else "(no output)", flush=True)
        print(f"rc={r.returncode}", flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {timeout}s (HANG verdict for this step; job continues)", flush=True)
        return -999, ""

print("PROGRESS label=queue done=0 total=1 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 02:19 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: canary segfault x2 (tests 91/92); diagnosis ongoing"},
  {"name": "L2-diag4 launch split", "status": "done", "note": "test 96: HIP_VISIBLE_DEVICES isolation FIXES launch on gfx1010 + gfx1036 (both rc=0 verified); cov4/cov6 still fail; OpenCL arms inconclusive (match bug)"},
  {"name": "L2-diag5 visibility poison + OpenCL fixed", "status": "running", "note": "which co-visible device poisons the launch; OpenCL re-run with arch-name matching; isolation re-confirm"},
  {"name": "L1 probe 3: torch source build gfx1010", "status": "queued", "note": "behind the HIP diagnosis"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": ""},
  {"name": "L4 Tensile generation gfx1010 only", "status": "queued", "note": "5700 XT only per Cory"},
  {"name": "L1 torch probes 1-2", "status": "done", "note": "both failed: wheel+override route dead on gfx1010"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -a; head -2 /etc/os-release; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:|Marketing Name' | head -20; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -12")

probe_dir = os.path.join(HOME, "joe-link", "canary")
os.makedirs(probe_dir, exist_ok=True)
src = os.path.join(probe_dir, "probe2.cpp")
results = {}
total = 8
idx = 0

def hip_arm(label, arch, want, env=None):
    global idx
    print(f"PROGRESS label=diag5 done={idx} total={total} value={label}", flush=True)
    idx += 1
    binp = os.path.join(probe_dir, f"probe5-{label}")
    rc, _ = run(f"{HIPCC} -O2 --offload-arch={arch} {src} -o {binp}", timeout=300)
    if rc != 0:
        results[label] = f"BUILD FAIL rc={rc}"
        print(f"ARM {label}: {results[label]}", flush=True)
        return
    prc, pout = run(binp + " " + want, timeout=60, env=env)
    ok = "PROBE OK" in pout
    results[label] = f"rc={prc} {'LAUNCH OK + verified' if ok else 'FAIL'}"
    print(f"ARM {label}: {results[label]}", flush=True)

# 1-2: re-confirm single-device isolation
hip_arm("gfx1010-only-visible-confirm", "gfx1010", "gfx1010", env={"HIP_VISIBLE_DEVICES": "1"})
hip_arm("gfx1036-only-visible-confirm", "gfx1036", "gfx1036", env={"HIP_VISIBLE_DEVICES": "2"})
# 3-4: which co-visible device poisons gfx1010 launch?
hip_arm("gfx1010-with-9070-visible", "gfx1010", "gfx1010", env={"HIP_VISIBLE_DEVICES": "0,1"})
hip_arm("gfx1010-with-igpu-visible", "gfx1010", "gfx1010", env={"HIP_VISIBLE_DEVICES": "1,2"})

# 5-8: OpenCL with FIXED arch-name matching (diag4 matched marketing names and found nothing)
print(f"PROGRESS label=diag5 done={idx} total={total} value=opencl-build", flush=True)
idx += 1
cl_src = os.path.join(probe_dir, "clprobe.c")
cl_bin = os.path.join(probe_dir, "clprobe")
if os.path.exists(cl_bin):
    for label, want in [("opencl-gfx1010", "gfx1010"), ("opencl-gfx1036", "gfx1036"), ("opencl-gfx1201", "gfx1201")]:
        print(f"PROGRESS label=diag5 done={idx} total={total} value={label}", flush=True)
        idx += 1
        prc, pout = run(cl_bin + " " + want, timeout=60)
        ok = "CLPROBE OK" in pout
        results[label] = f"rc={prc} {'LAUNCH OK + verified' if ok else 'FAIL'}"
        print(f"ARM {label}: {results[label]}", flush=True)
else:
    for label in ["opencl-gfx1010", "opencl-gfx1036", "opencl-gfx1201"]:
        results[label] = "SKIP - clprobe binary missing from diag4"

print(f"PROGRESS label=diag5 done={total} total={total} value=dmesg-after", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -iE 'traps|general protection' | tail -6; echo dmesg-done", timeout=60)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -12")
print("DIAG5 RESULTS:", json.dumps(results), flush=True)
print("VERDICT DIAG5 complete - see DIAG5 RESULTS: isolation re-confirm + which co-visible device poisons gfx1010 launch + OpenCL (fixed matching) split HIP vs driver/HSA.", flush=True)
print("PROGRESS label=done done=8 total=8 value=diag5-complete", flush=True)
