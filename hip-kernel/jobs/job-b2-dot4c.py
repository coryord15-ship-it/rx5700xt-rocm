#!/usr/bin/env python3
"""HIP goal Phase B2, job dot4c: decisive dot4 test.
(1) Re-verify the -mattr=+dot1-insts encode with a clean exit code + objdump.
(2) Assemble dot4_leaf with -mattr=+dot1-insts, link with the dot4 caller from
    job b2dot4 (~/hip-kernel/b2dot4/caller.cpp), run the 1M-case verification
    vs the int64 anchor on the 5700. PASS = v_dot4_i32_i8 executes correctly
    on gfx1010 silicon despite the stock target definition.
(3) Record the caller ABI from caller2.dis (swappc/setpc/symbol structure).
(4) Bonus recon: rocBLAS gfx1010 Tensile hsaco dot-instruction census.
5700 only (ordinal 1, name-asserted in the caller). No model binaries.
"""
import os, subprocess, time

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
D = f"{HOME}/hip-kernel/b2dot4c"
PREV = f"{HOME}/hip-kernel/b2dot4"
PREVB = f"{HOME}/hip-kernel/b2dot4b"
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=300, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

hb("B2-dot4c start: preamble")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
rc, o = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d dev=$dev control=$(cat $d/power/control)\"; fi; done")
out("PWR " + o.strip().replace("\n", " | ")[:300])
os.makedirs(D, exist_ok=True)
LLVM = "/opt/rocm-7.2.4/llvm/bin"
MC = f"{LLVM}/llvm-mc -triple amdgcn-amd-amdhsa -mcpu=gfx1010 -mattr=+dot1-insts -filetype=obj"

hb("encode check with clean rc")
open(f"{D}/enc.s", "w").write("\t.text\n\tv_dot4_i32_i8 v0, v1, v2, v0\n")
rc, o = run(f"{MC} {D}/enc.s -o {D}/enc.o 2>&1; echo \"mc_rc=$?\"; ls -la {D}/enc.o 2>/dev/null; {LLVM}/llvm-objdump -d {D}/enc.o 2>/dev/null | grep -A1 -B1 dot")
out("ENCODE2 " + o.strip().replace("\n", " | ")[:700])

hb("ABI structure from caller2.dis (previous job)")
rc, o = run(f"grep -c 's_swappc' {PREVB}/caller2.dis 2>/dev/null; grep -n 's_swappc\\|s_setpc\\|dot2_leaf\\|k_dot2' {PREVB}/caller2.dis 2>/dev/null | head -12; "
            f"{LLVM}/llvm-nm {PREVB}/caller2.o 2>/dev/null | head -12")
out("ABISTRUCT " + o.strip().replace("\n", " | ")[:900])

hb("assemble dot4 leaf with -mattr, link, verify on the 5700")
LEAF = "\t.text\n\t.globl\tdot4_leaf\n\t.type\tdot4_leaf,@function\ndot4_leaf:\n\tv_dot4_i32_i8 v0, v0, v1, v2\n\ts_setpc_b64 s[30:31]\n.Lleaf_end:\n\t.size\tdot4_leaf, .Lleaf_end-dot4_leaf\n"
open(f"{D}/leaf.s", "w").write(LEAF)
rc, o = run(f"{MC} {D}/leaf.s -o {D}/leaf.o 2>&1; echo \"mc_rc=$?\"; ls -la {D}/leaf.o 2>/dev/null; {LLVM}/llvm-objdump -d {D}/leaf.o 2>/dev/null | head -12")
out("LEAFASM " + o.strip().replace("\n", " | ")[:800])
if os.path.exists(f"{D}/leaf.o"):
    rc, o = run(f"hipcc -O3 --offload-arch=gfx1010 {PREV}/caller.cpp {D}/leaf.o -o {D}/dot4test 2>&1 | head -8; echo built; ls -la {D}/dot4test 2>/dev/null", timeout=600)
    out("LEAFLINK " + o.strip().replace("\n", " | ")[:700])
    if os.path.exists(f"{D}/dot4test"):
        hb("run dot4 verification (1M cases vs int64 anchor)")
        rc, o = run(f"{D}/dot4test 2>&1", timeout=300, env={"HIP_VISIBLE_DEVICES": "1"})
        for ln in o.splitlines():
            if ln.startswith(("RSLT", "DEVICE", "ALLDONE", "HIP ERR", "ABORT")):
                out(ln[:220])
        out(f"RUN rc={rc}")
    else:
        out("RSLT dot4_verify NOT_RUN (link failed)")
else:
    out("RSLT dot4_verify NOT_RUN (leaf asm failed)")

hb("bonus recon: rocBLAS gfx1010 Tensile hsaco census")
rc, o = run("ls ~/rocblas-gfx1010-install/lib/rocblas/library/gfx1010/ 2>/dev/null | head -8; "
            "f=$(ls ~/rocblas-gfx1010-install/lib/rocblas/library/gfx1010/*.hsaco 2>/dev/null | head -1); echo \"HSACO=$f\"; "
            "if [ -n \"$f\" ]; then " + f"{LLVM}/llvm-objdump -d \"$f\" 2>/dev/null | grep -oE 'v_(dot[0-9]|mad|mul|pk_)[a-z0-9_]*' | sort | uniq -c | sort -rn | head -12" + "; fi", timeout=600)
out("HSACO-CENSUS " + o.strip().replace("\n", " | ")[:800])
hb("B2-dot4c DONE")
out("[done] B2-dot4c")
