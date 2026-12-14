#!/usr/bin/env python3
"""Read-only: report joe-link service state, start time, and recent journal,
plus whether the restart-once timer unit ran."""
import subprocess, time

def out(s=""): print(s, flush=True)
def run(cmd, timeout=30):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return ((r.stdout or "") + (r.stderr or "")).strip()
    except Exception as e:
        return f"ERR {e}"

out("NOW " + time.strftime("%H:%M:%S"))
out("STATUS " + run("systemctl --user show joe-link.service -p ActiveState -p SubState -p MainPID -p ExecMainStartTimestamp -p NRestarts").replace("\n", " | "))
out("TIMER " + run("systemctl --user list-timers --all 2>/dev/null | grep -i restart; systemctl --user show joe-link-restart-once.timer -p ActiveState -p LastTriggerUSec 2>/dev/null").replace("\n", " | ")[:400])
out("JOURNAL " + run("journalctl --user -u joe-link.service --since '-6 min' --no-pager 2>/dev/null | tail -12").replace("\n", " | ")[:1200])
out("[done] svc")
