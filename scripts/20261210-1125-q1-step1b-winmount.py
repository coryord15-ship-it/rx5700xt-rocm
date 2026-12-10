import json, os, subprocess

HOME = os.path.expanduser("~")

def run(cmd, timeout=120, cap=2500, env_extra=None):
    print("$", cmd[:220], flush=True)
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        out = (r.stdout + r.stderr).strip()
        print(out[:cap] if out else "(no output)", flush=True)
        print("rc=%d" % r.returncode, flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print("TIMEOUT after %ds (HANG verdict for this step; job continues)" % timeout, flush=True)
        return -999, ""

print("PROGRESS label=queue done=0 total=7 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 11:25 EST",
 "items": [
  {"name": "L1-L4, T1, L2R Linux queue", "status": "done", "note": "L2R SUCCESS test 230; T1 SUCCESS test 227; L1 partial pass test 217; L3 closed tests 218-221; L4 closed test 177"},
  {"name": "F-series GitHub package refresh", "status": "suspended", "note": "suspended while Q1 runs (Cory priority override); package v0.1.0-draft through test 230, nothing posted"},
  {"name": "Q1 Q-tip big model on Linux (5700 XT first, rest RAM, rest disk)", "status": "running", "note": "step1 done (test 231): no big build on reachable mounts, Windows NTFS drives unmounted; step1b running: mount NTFS partitions READ-ONLY, search for LM Studio store / big GGUF, unmount"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written Q1 step1b running", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/hipcc --version 2>/dev/null | head -3", cap=700)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -25", cap=900)
run("free -g; df -h ~ | tail -1; nproc; lsblk -o NAME,SIZE,FSTYPE,LABEL,MOUNTPOINT 2>/dev/null | grep -E 'sda|nvme'", cap=900)

results = {"mounted": 0, "big_gguf_count": 0, "lmstudio_store_found": 0}

PARTS = [("/dev/sda2", "/mnt/q1-content", "Content-sda2"),
         ("/dev/nvme0n1p2", "/mnt/q1-project", "PROJECT-nvme0n1p2"),
         ("/dev/nvme1n1p3", "/mnt/q1-win", "WIN-nvme1n1p3")]

all_big = []
for i, (dev, mnt, label) in enumerate(PARTS):
    print("PROGRESS label=mount-%s done=%d total=7 value=mount-ro-and-search" % (label, i + 1), flush=True)
    run("sudo -n mkdir -p %s && sudo -n mount -t ntfs3 -o ro %s %s 2>&1; mountpoint %s" % (mnt, dev, mnt, mnt), timeout=60, cap=700)
    rc_mp, out_mp = run("mountpoint -q %s && echo MOUNTED || echo NOT-MOUNTED" % mnt, timeout=30, cap=200)
    if "MOUNTED" in out_mp and "NOT-MOUNTED" not in out_mp:
        results["mounted"] += 1
        rc_s, out_s = run("find %s -iname '*.gguf' -size +500M -printf '%%s %%p\\n' 2>/dev/null | sort -rn | head -30" % mnt, timeout=600, cap=2400)
        for line in out_s.splitlines():
            parts = line.strip().split(" ", 1)
            if len(parts) == 2 and parts[0].isdigit():
                all_big.append((int(parts[0]), parts[1].strip()))
                print("BIG_GGUF size=%d path=%s" % (int(parts[0]), parts[1].strip()), flush=True)
        rc_l, out_l = run("find %s -maxdepth 7 \\( -iname '*lm-studio*' -o -iname '*lmstudio*' \\) 2>/dev/null | head -20; ls %s/Users 2>/dev/null" % (mnt, mnt), timeout=300, cap=1500)
        if "lm-studio" in out_l.lower() or "lmstudio" in out_l.lower():
            results["lmstudio_store_found"] = 1
    run("sudo -n umount %s 2>&1; mountpoint -q %s && echo STILL-MOUNTED || echo UNMOUNTED-OK" % (mnt, mnt), timeout=60, cap=400)

results["big_gguf_count"] = len(all_big)

print("PROGRESS label=wrapup done=6 total=7 value=disk-dmesg", flush=True)
run("df -h ~ | tail -1; sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", cap=500)

print("PROGRESS label=done done=7 total=7 value=step1b-winmount-complete", flush=True)
print("Q1S1B RESULTS " + json.dumps(results), flush=True)
for size, path in all_big:
    print("Q1S1B BIG_GGUF size=%d path=%s" % (size, path), flush=True)
if all_big:
    print("VERDICT Q1-STEP1B WINMOUNT: %d big GGUF(s) found on the Windows drives (listed above as Q1S1B BIG_GGUF lines, exact filename + byte size); feeder picks Q-tip exact big build from that list (ambiguous = report, do not guess); all partitions unmounted after the search" % len(all_big), flush=True)
else:
    print("VERDICT Q1-STEP1B WINMOUNT: NO big GGUF found on the Windows drives (mounted=%d of 3) - LM Studio store not located there; sourcing falls back to identifying the exact model another way before any HF download" % results["mounted"], flush=True)
