#!/usr/bin/env python3
"""HIP B5 diag: why did job hip-b5-e2e2 end at ~60s? Check for leftover
processes, OOM evidence, RAM, and the agent's stored job output."""
import os, subprocess, time
os.nice(10)
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
hb("B5-diag start")
rc, o = run("ps aux | grep -E 'cpu_ref|gen_loop|python3' | grep -v grep | head -8")
out("PS:\n" + o[:800])
rc, o = run("free -g | head -2; dmesg 2>/dev/null | tail -5; journalctl --user -u joe-link --since '23:09' --no-pager 2>/dev/null | tail -15")
out("SYS:\n" + o[:1200])
rc, o = run("ls -la ~/joe-link/jobs/20261213-231004-hip-b5-e2e2/ 2>/dev/null; tail -c 1500 ~/joe-link/jobs/20261213-231004-hip-b5-e2e2/output.txt 2>/dev/null; ls ~/hip-kernel/b5/")
out("JOBDIR:\n" + o[:1800])
hb("done")
