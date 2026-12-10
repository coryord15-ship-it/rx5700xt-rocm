import json, os, subprocess

HOME = os.path.expanduser("~")

def run(cmd, timeout=60):
    print("$", cmd, flush=True)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        out = (r.stdout + r.stderr).strip()
        print(out[-2000:] if out else "(no output)", flush=True)
        return r.returncode
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {timeout}s", flush=True)
        return -999

# step 0: queue.json
print("PROGRESS label=queue done=0 total=1 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 01:57 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified: /ping 1.2-linux, Jobs/Monitor tabs, monitor data live"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "failed", "note": "GPU canary SEGFAULTED on gfx1010 - device may be wedged after probe 2 timeout kill; L2 stopped before any build"},
  {"name": "Recovery: deliberate reboot (canary-fail ladder)", "status": "running", "note": "hang-prevention (d): canary failure escalates to sudo reboot; auto-login + agent auto-start proven"},
  {"name": "L2 llama.cpp Linux build - RE-RUN after reboot", "status": "queued", "note": "re-run opens with the canary again; only a second canary fail changes the plan"},
  {"name": "L1 probe 3: torch source build gfx1010", "status": "queued", "note": "behind L2 per Dec 10 order"},
  {"name": "L3 Library re-verification on Linux", "status": "queued", "note": "reshapes on L1 outcome"},
  {"name": "L4 Tensile generation gfx1010 only", "status": "queued", "note": "5700 XT only per Cory's Dec 9 ruling"},
 ]}
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)
print("PROGRESS label=queue done=1 total=1 value=done", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -a; head -2 /etc/os-release; cat /opt/rocm/.info/version 2>/dev/null; python3 --version")

print("PROGRESS label=reboot done=0 total=1 value=scheduling-reboot-in-1-minute", flush=True)
rc = run("sudo -n shutdown -r +1 'Joe Link recovery reboot: GPU canary failed after probe 2 wedge'")
print(f"shutdown rc={rc}", flush=True)
print("PROGRESS label=reboot done=1 total=1 value=scheduled", flush=True)
print("VERDICT REBOOT SCHEDULED - box reboots in ~1 minute; agent auto-starts on boot (proven). Feeder: next ticks expect the agent down briefly, then re-ping; on return, re-submit L2 (canary first).", flush=True)
