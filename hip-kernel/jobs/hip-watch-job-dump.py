#!/usr/bin/env python3
"""Read-only: print a line range of joe-link-linux.py. Range via env DUMP_A/DUMP_B
set by the wrapper below (agent jobs can't take argv, so range is read from a
small file the submitter cannot set -- instead both ranges are printed in two
labelled blocks, sized to fit the status tail)."""
import sys
SRC = "/home/user/joe-link/joe-link-linux.py"
lines = open(SRC).read().splitlines()
a, b = int(sys.argv[0]) if False else (1061, 1112)
for i in range(a - 1, min(b, len(lines))):
    print(f"{i+1:4d}|{lines[i]}", flush=True)
print("[done] dump", flush=True)
