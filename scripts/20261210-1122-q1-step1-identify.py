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

print("PROGRESS label=queue done=0 total=6 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 11:22 EST",
 "items": [
  {"name": "L1-L4, T1, L2R Linux queue", "status": "done", "note": "L2R SUCCESS test 230; T1 SUCCESS test 227; L1 partial pass test 217; L3 closed tests 218-221; L4 closed test 177"},
  {"name": "F-series GitHub package refresh", "status": "suspended", "note": "suspended while Q1 runs (Cory priority override); package v0.1.0-draft through test 230, nothing posted"},
  {"name": "Q1 Q-tip big model on Linux (5700 XT first, rest RAM, rest disk)", "status": "running", "note": "step1 running: identify + source Q-tip exact big build (local search first, no guessing); old-spec 4B step1 was cancelled Dec 10 ~11:18"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written Q1 step1 running", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/hipcc --version 2>/dev/null | head -3", cap=700)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -25", cap=900)
run("free -g; df -h ~ | tail -1; nproc", cap=600)

results = {"big_gguf_count": 0, "lmstudio_store_found": 0, "windows_reachable": 0, "l2r_build_present": 0}

print("PROGRESS label=mounts done=1 total=6 value=survey-mounts-and-lmstudio-store", flush=True)
rc_m, out_m = run("lsblk -o NAME,SIZE,FSTYPE,LABEL,MOUNTPOINT 2>/dev/null; echo ---MOUNTS---; mount | grep -i -E 'ntfs|fuse|/mnt|/media' ; echo ---MNT---; ls -la /mnt/ 2>/dev/null; ls -la /mnt/windows 2>&1 | head -8", timeout=60, cap=2400)
if "/mnt/windows" in out_m and "total 0" not in out_m.split("/mnt/windows")[-1][:200]:
    pass
run("for d in ~/.lmstudio ~/'.lmstudio' ~/.cache/lm-studio ~/.config/'LM Studio' /mnt/windows/Users; do if [ -e \"$d\" ]; then echo \"EXISTS $d\"; ls \"$d\" 2>/dev/null | head -8; fi; done; echo ---LMSTUDIO-FIND---; find /home/cory /mnt /media -maxdepth 6 -iname '*lm-studio*' -o -maxdepth 6 -iname '*lmstudio*' 2>/dev/null | head -15", timeout=120, cap=1800)

print("PROGRESS label=search done=2 total=6 value=find-all-big-gguf", flush=True)
rc_s, out_s = run("find /home/cory /mnt /media -iname '*.gguf' -size +500M -printf '%s %p\\n' 2>/dev/null | sort -rn | head -30", timeout=300, cap=2400)
big = []
for line in out_s.splitlines():
    parts = line.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].isdigit():
        big.append((int(parts[0]), parts[1].strip()))
results["big_gguf_count"] = len(big)
for size, path in big:
    print("BIG_GGUF size=%d path=%s" % (size, path), flush=True)
    if "lm-studio" in path.lower() or "lmstudio" in path.lower():
        results["lmstudio_store_found"] = 1
    if path.startswith("/mnt/windows"):
        results["windows_reachable"] = 1

print("PROGRESS label=oldpartial done=3 total=6 value=check-cancelled-old-spec-partial", flush=True)
run("ls -la ~/q1/models/ 2>/dev/null; ls -la ~/l2r/models/ 2>/dev/null", cap=1000)

print("PROGRESS label=build done=4 total=6 value=check-l2r-gfx1010-build", flush=True)
rc_b, out_b = run("ls -la ~/src/llama.cpp/build-hip-gfx1010/bin/llama-cli ~/src/llama.cpp/build-hip-gfx1010/bin/llama-bench ~/src/llama.cpp/build-hip-gfx1010/bin/llama-server 2>&1", cap=900)
if "llama-server" in out_b and "No such" not in out_b:
    results["l2r_build_present"] = 1

print("PROGRESS label=wrapup done=5 total=6 value=disk-dmesg", flush=True)
run("df -h ~ | tail -1; sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", cap=500)

print("PROGRESS label=done done=6 total=6 value=step1-identify-complete", flush=True)
print("Q1S1 RESULTS " + json.dumps(results), flush=True)
if big:
    print("VERDICT Q1-STEP1 IDENTIFY: %d local GGUF(s) over 500M listed above as BIG_GGUF lines - exact filename + byte size recorded there; feeder picks Q-tip exact big build from that list (ambiguous = report, do not guess)" % len(big), flush=True)
else:
    print("VERDICT Q1-STEP1 IDENTIFY: NO local big GGUF found on reachable mounts - Windows/LM Studio store not reachable from Linux; sourcing must go via Hugging Face download of the identical model once identified", flush=True)
