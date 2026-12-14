#!/usr/bin/env python3
"""Schedule a joe-link service restart 6 seconds from now via a transient
systemd timer unit (runs OUTSIDE the agent's cgroup, so this job and the
agent exit cleanly first). Used to pick up the HIP-tab watch page change."""
import subprocess, time

def out(s=""): print(s, flush=True)
out(f"[hb] {time.strftime('%H:%M:%S')} scheduling restart")
r = subprocess.run("systemd-run --user --on-active=6 --unit=joe-link-restart-once "
                   "/bin/systemctl --user restart joe-link.service",
                   shell=True, capture_output=True, text=True, timeout=30)
out("RC " + str(r.returncode))
out("OUT " + (r.stdout or "").strip().replace("\n", " | "))
out("ERR " + (r.stderr or "").strip().replace("\n", " | "))
out("[done] restart-scheduled")
