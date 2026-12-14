#!/usr/bin/env python3
"""HIP B5 recon5: only the B4 compile logs, nothing else."""
import os, subprocess, time
os.nice(10)
HOME = "/home/user"
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
hb("B5-recon5 start")
for f in ["cc_libb4.log", "cc_bb4.log", "cc_gb4.log"]:
    o = open(f"{HOME}/hip-kernel/b4op/{f}").read()
    out(f"== {f} ({len(o)} chars) ==\n" + o[:1500])
hb("done")
