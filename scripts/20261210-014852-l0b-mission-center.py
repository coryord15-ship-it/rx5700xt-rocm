import subprocess, json, os, time, sys

def progress(label, done, total, value):
    print(f"PROGRESS label={label} done={done} total={total} value={value}", flush=True)

def run(cmd, timeout=1800):
    print(f"$ {cmd}", flush=True)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        out = (r.stdout or "") + (r.stderr or "")
        print(out[-4000:], flush=True)
        return r.returncode
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {timeout}s: {cmd}", flush=True)
        return -99

# Step 0: queue.json
progress("queue", 0, 1, "writing-queue-json")
q = {"updated": time.strftime("%Y-%m-%d %H:%M EST"), "items": [
 {"name": "L0 resource monitors (nvtop/btop)", "status": "done", "note": "installed Dec 9"},
 {"name": "L0b Mission Center install (interim GUI monitor)", "status": "running", "note": "snap install"},
 {"name": "L1 torch probes for gfx1010", "status": "failed", "note": "probe 1 + probe 2 both failed: wheels ship no gfx1010 kernel; override route segfaults/hangs. Probe 3 = source build, queued later"},
 {"name": "L5 Linux watch page upgrade (Jobs/Monitor tabs, kill switch, watchdog)", "status": "queued", "note": "next after L0b; idle-gap deploy only"},
 {"name": "L2 llama.cpp Linux build, dual-stack serving + MTP repro", "status": "queued", "note": ""},
 {"name": "L3 library re-verification on Linux with clock/power logging", "status": "queued", "note": "catalog #1-#6; reshapes on L1 outcome"},
 {"name": "L4 Tensile generation for gfx1010", "status": "queued", "note": "the item-9 wall, native Linux attempt"}]}
try:
    os.makedirs(os.path.expanduser("~/joe-link"), exist_ok=True)
    with open(os.path.expanduser("~/joe-link/queue.json"), "w") as f: json.dump(q, f, indent=1)
    print("queue.json written", flush=True)
except Exception as e:
    print(f"queue.json write failed: {e}", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -a; cat /etc/os-release | head -2; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; which snap && snap --version | head -2")

progress("mission-center-install", 0, 2, "snap-install-starting")
rc = run("sudo -n snap install mission-center", timeout=1500)
progress("mission-center-install", 1, 2, f"snap-install-rc={rc}")

progress("mission-center-verify", 1, 2, "verifying")
rc2 = run("snap list 2>/dev/null | grep -i mission; ls /snap/bin 2>/dev/null | grep -i mission; ls /snap/mission-center/current 2>/dev/null | head -5")
progress("mission-center-verify", 2, 2, f"verify-rc={rc2}")

if rc == 0:
    print("VERDICT PASS mission-center snap install rc=0 (see verify output above)", flush=True)
else:
    print(f"VERDICT FAIL mission-center snap install rc={rc} — if snap reports the package is not found, report that plainly; no flatpak improvisation in this job", flush=True)
