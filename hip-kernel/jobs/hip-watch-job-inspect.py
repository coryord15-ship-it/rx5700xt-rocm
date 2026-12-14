#!/usr/bin/env python3
"""Read-only inspection: locate the Linux Joe Link agent source, how the
/watch page and /grid + /livetest endpoints are served, and what files
back their data. No writes, no kills."""
import os, subprocess, time

os.nice(10)
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return f"ERR {e}"

hb("agent process + service")
out("PS " + run("ps aux | grep -i 'joe\\|agent' | grep -v grep | head -10").strip().replace("\n", " | ")[:1500])
out("SVC " + run("systemctl --user list-units --type=service --all 2>/dev/null | grep -i 'joe\\|link' ; systemctl --user cat joe-link 2>/dev/null | head -30; ls ~/.config/systemd/user/ 2>/dev/null").strip().replace("\n", " | ")[:1500])

hb("agent source file")
out("PROC " + run("for p in $(pgrep -f 'python.*8799|joe-link|agent'); do echo \"pid=$p cwd=$(readlink /proc/$p/cwd) cmd=$(tr '\\0' ' ' < /proc/$p/cmdline)\"; done").strip().replace("\n", " | ")[:1200])
out("FIND " + run("ls -la ~/joe-link-linux/ ~/joe_link/ ~/agent/ 2>/dev/null; find ~ -maxdepth 3 -name '*.py' -newermt '2026-12-08' ! -newermt '2026-12-12' 2>/dev/null | grep -vi 'hip-kernel\\|src/' | head -20").strip().replace("\n", " | ")[:1500])
hb("DONE")
out("[done] inspect")
