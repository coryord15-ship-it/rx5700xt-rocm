import json, os, subprocess, sys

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

# step 0: queue.json
print("PROGRESS label=queue done=0 total=1 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 02:04 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: canary segfaulted in attempt 1 AND attempt 2 (attempt 2 after a clean recovery reboot) - wedge theory dead, no reboot loop. Blocked on the HIP canary segfault diagnosis."},
  {"name": "L2-diag canary isolation (per-arch)", "status": "running", "note": "trivial kernel per arch gfx1010/gfx1036/gfx1201 + rocminfo/hipinfo/dmesg, every step timed"},
  {"name": "L1 probe 3: torch source build gfx1010", "status": "queued", "note": "behind the canary diagnosis - a source build is pointless until HIP launches a trivial kernel"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": ""},
  {"name": "L4 Tensile generation gfx1010 only", "status": "queued", "note": "5700 XT only per Cory"},
  {"name": "L1 torch probes 1-2", "status": "done", "note": "both failed: wheel+override route dead on gfx1010"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -a; head -2 /etc/os-release; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/rocm-smi --showproductname 2>/dev/null | grep -E 'Card Series'; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -30")

print("PROGRESS label=diag done=0 total=5 value=rocminfo-hipinfo", flush=True)
run("/opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:|Marketing Name|gfx' | head -40", timeout=60)
run("ls /opt/rocm/bin/hipinfo /opt/rocm/bin/rocm_agent_enumerator 2>/dev/null; /opt/rocm/bin/rocm_agent_enumerator 2>/dev/null", timeout=60)
run("sudo -n dmesg 2>/dev/null | tail -30 | grep -iE 'amdgpu|segfault|gpu|drm' | tail -20; echo dmesg-done", timeout=60)

# reuse the exact L2 canary source
canary_dir = os.path.join(HOME, "joe-link", "canary")
src = os.path.join(canary_dir, "canary.cpp")
print("canary source present:", os.path.exists(src), flush=True)

results = {}
for i, arch in enumerate(["gfx1010", "gfx1036", "gfx1201"]):
    print(f"PROGRESS label=diag done={i+1} total=5 value=canary-{arch}", flush=True)
    binp = os.path.join(canary_dir, f"canary-{arch}")
    rc, _ = run(f"{HIPCC} -O2 --offload-arch={arch} {src} -o {binp}", timeout=300)
    if rc != 0:
        results[arch] = f"COMPILE FAIL rc={rc}"
        continue
    rc, out = run(binp, timeout=60)
    ok = (rc == 0 and "CANARY OK" in out)
    results[arch] = ("PASS" if ok else f"FAIL rc={rc}")
    print(f"CANARY {arch}: {results[arch]}", flush=True)

print("PROGRESS label=diag done=5 total=5 value=dmesg-after", flush=True)
run("sudo -n dmesg 2>/dev/null | tail -15; echo dmesg-done", timeout=60)
print("DIAG RESULTS:", json.dumps(results), flush=True)
print(f"VERDICT DIAG gfx1010={results.get('gfx1010')} gfx1036={results.get('gfx1036')} gfx1201={results.get('gfx1201')} - if only gfx1010 fails, the fault is gfx1010-specific on ROCm 7.2.4; if all fail, the HIP runtime/driver stack is broken globally on this box.", flush=True)
print("PROGRESS label=done done=5 total=5 value=diag-complete", flush=True)
