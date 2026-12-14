#!/usr/bin/env python3
"""HIP goal Phase B2, job dot4d: link the dot4 leaf the RDC way and run it.
(1) hipcc -fgpu-rdc -c caller.cpp -> caller.o (deferred device link).
(2) hipcc -fgpu-rdc caller.o leaf.o -> dot4test (leaf.o from job b2dot4c,
    assembled with -mattr=+dot1-insts). Fallback: caller variant declaring
    the extern with visibility("default").
(3) Run the 1M-case verification vs the int64 anchor on the 5700.
(4) Census the rocBLAS int8 (4xi8I) Tensile hsaco for dot instructions.
(5) ABI: objdump caller2.o with the amdgcn triple, find the s_swappc call site.
5700 only (ordinal 1, name-asserted). No model binaries.
"""
import os, subprocess, time

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
D = f"{HOME}/hip-kernel/b2dot4d"
PREV = f"{HOME}/hip-kernel/b2dot4"
PREVC = f"{HOME}/hip-kernel/b2dot4c"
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

hb("B2-dot4d start: preamble")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
rc, o = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d dev=$dev control=$(cat $d/power/control)\"; fi; done")
out("PWR " + o.strip().replace("\n", " | ")[:300])
os.makedirs(D, exist_ok=True)
LLVM = "/opt/rocm-7.2.4/llvm/bin"

hb("RDC compile caller, RDC link with leaf")
rc, o = run(f"hipcc -O3 --offload-arch=gfx1010 -fgpu-rdc -c {PREV}/caller.cpp -o {D}/caller.o 2>&1 | head -5; echo cc_rc=$?; ls -la {D}/caller.o {PREVC}/leaf.o 2>/dev/null")
out("RDCCOMPILE " + o.strip().replace("\n", " | ")[:500])
rc, o = run(f"hipcc -O3 --offload-arch=gfx1010 -fgpu-rdc {D}/caller.o {PREVC}/leaf.o -o {D}/dot4test 2>&1 | head -8; echo link_rc=$?; ls -la {D}/dot4test 2>/dev/null")
out("RDCLINK " + o.strip().replace("\n", " | ")[:700])
if not os.path.exists(f"{D}/dot4test"):
    hb("fallback: visibility-default extern declaration")
    src = open(f"{PREV}/caller.cpp").read()
    src = src.replace('extern "C" __device__ int dot4_leaf(int a, int b, int c);',
                      'extern "C" __device__ __attribute__((visibility("default"))) int dot4_leaf(int a, int b, int c);')
    open(f"{D}/caller_v.cpp", "w").write(src)
    rc, o = run(f"hipcc -O3 --offload-arch=gfx1010 -fgpu-rdc -c {D}/caller_v.cpp -o {D}/caller_v.o 2>&1 | head -4; "
                f"hipcc -O3 --offload-arch=gfx1010 -fgpu-rdc {D}/caller_v.o {PREVC}/leaf.o -o {D}/dot4test 2>&1 | head -8; echo link2_rc=$?; ls -la {D}/dot4test 2>/dev/null")
    out("RDCLINK2 " + o.strip().replace("\n", " | ")[:700])

if os.path.exists(f"{D}/dot4test"):
    hb("run dot4 verification (1M cases vs int64 anchor)")
    rc, o = run(f"{D}/dot4test 2>&1", timeout=300, env={"HIP_VISIBLE_DEVICES": "1"})
    for ln in o.splitlines():
        if ln.startswith(("RSLT", "DEVICE", "ALLDONE", "HIP ERR", "ABORT")):
            out(ln[:220])
    out(f"RUN rc={rc}")
else:
    out("RSLT dot4_verify NOT_RUN (both link routes failed)")

hb("census: rocBLAS int8 Tensile hsaco")
rc, o = run("f=$(ls ~/rocblas-gfx1010-install/lib/rocblas/library/gfx1010/TensileLibrary_Type_4xi8I_HPA_Contraction_l_Ailk_Bjlk_Cijk_Dijk_fallback_gfx1010.hsaco 2>/dev/null | head -1); echo \"HSACO=$f\"; "
            "if [ -n \"$f\" ]; then " + f"{LLVM}/llvm-objdump -d \"$f\" 2>/dev/null | grep -oE 'v_(dot[0-9]|mad|mul|pk_)[a-z0-9_]*' | sort | uniq -c | sort -rn | head -12" + "; fi", timeout=600)
out("I8-CENSUS " + o.strip().replace("\n", " | ")[:800])

hb("ABI: device-side call site in caller2.o")
rc, o = run(f"{LLVM}/llvm-objdump -d --triple=amdgcn-amd-amdhsa {PREVB}/caller2.o > {D}/caller2dev.dis 2>&1; wc -l {D}/caller2dev.dis; grep -n 's_swappc' {D}/caller2dev.dis | head -4")
out("ABIDEV " + o.strip().replace("\n", " | ")[:400])
rc, o = run(f"ln=$(grep -n 's_swappc' {D}/caller2dev.dis | head -1 | cut -d: -f1); echo \"line=$ln\"; if [ -n \"$ln\" ]; then s=$((ln-24)); [ $s -lt 1 ] && s=1; sed -n \"${{s}},$((ln+6))p\" {D}/caller2dev.dis; fi")
out("CALLSITE-DEV >>>\n" + o[:2400])
hb("B2-dot4d DONE")
out("[done] B2-dot4d")
