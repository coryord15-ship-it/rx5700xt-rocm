#!/usr/bin/env python3
import subprocess
p = "/home/user/hip-kernel/b4sdwa2/gemmhost.cpp"
s = open(p).read()
s = s.replace("CK(hipMalloc(&dW, Wq.size() * sizeof(Block)));",
              "CK(hipMalloc(&dW, Wq.size() * sizeof(Block) + 64));  // tail pad: asm window load overreads <=3B past final block (unused bytes)")
s = s.replace("CK(hipMalloc(&dX, Xq.size() * sizeof(BlockA)));",
              "CK(hipMalloc(&dX, Xq.size() * sizeof(BlockA) + 64));  // tail pad, same reason")
open(p, "w").write(s)
print("PADFIX applied:", s.count("tail pad"), flush=True)
print("[done] B4-padfix", flush=True)
