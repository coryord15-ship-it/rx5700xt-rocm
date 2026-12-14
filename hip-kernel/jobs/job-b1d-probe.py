#!/usr/bin/env python3
"""B1d probe: how does Tensile invoke v_dot4_i32_i8? + -mllvm mattr route + carrier smoke fix."""
import os, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"; D = f"{HOME}/hip-kernel/v1"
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
def cc(args, tag, logf=None):
    logf = logf or f"{D}/cc-{tag}.log"
    rc, o = run(f"hipcc {args} > {logf} 2>&1; echo rc=$?; grep -E 'error' {logf} | head -4", timeout=300)
    return o.strip()[:500]

hb("B1d start")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; fi; done")

hb("how Tensile invokes v_dot4_i32_i8")
rc, o = run("grep -rn 'v_dot4_i32_i8' /home/user/rocblas-combo-build/Tensile/TensileLibrary_Type_4xi8I_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_fallback.cpp 2>/dev/null | head -3; echo ---; grep -rn -B3 -A1 'v_dot4_i32_i8' /home/user/rocblas-combo-build/Tensile/Source/KernelHeader.h 2>/dev/null | head -14", timeout=120)
out("INVOKE " + o.strip().replace("\n", " | ")[:1500])
rc, o = run("python3 -c \"\nimport json\ncc = json.load(open('/home/user/rocblas-combo-build/compile_commands.json'))\nfor e in cc:\n    if '4xi8I' in e['file'] or 'fallback' in e['file']:\n        print(e['command'][:1500]); break\n\" 2>/dev/null | head -c 1600", timeout=120)
out("TENSILE COMPILE LINE:\n" + o.strip()[:1600])

hb("-mllvm -mattr route for sdot4 builtin")
SRC = open(f"{D}/dot4.hip.cpp").read()
open(f"{D}/dot4b.hip.cpp", "w").write(SRC.replace("#ifdef TRY_BUILTIN_ATTR", "#if 1").replace("__device__ int dot4", "__device__ int dot4"))
out("CC " + cc(f"-O2 --offload-arch=gfx1010 -mllvm -mattr=+dot1-insts -o {D}/dot4_mllvm {D}/dot4b.hip.cpp", "mllvm"))
rc, o = run(f"{D}/dot4_mllvm", timeout=60, env={"HIP_VISIBLE_DEVICES": "1"})
out("RUN " + o.strip().replace("\n", " | ")[:300])

hb("carrier smoke (fixed include)")
src3 = open(f"{D}/carrier.hip.cpp").read()
if "hip_fp16" not in src3:
    src3 = src3.replace("#include <hip/hip_runtime.h>", "#include <hip/hip_runtime.h>\n#include <hip/hip_fp16.h>")
    open(f"{D}/carrier.hip.cpp", "w").write(src3)
RB = "/home/user/rocblas-gfx1010-install"
out("CC " + cc(f"-O2 --offload-arch=gfx1010 -o {D}/carrier {D}/carrier.hip.cpp -I/opt/rocm-7.2.4/include -L/opt/rocm-7.2.4/lib -lhipblas -L{RB}/lib -lrocblas -Wl,-rpath,{RB}/lib -Wl,-rpath,/opt/rocm-7.2.4/lib", "carrier2"))
rc, o = run(f"{D}/carrier", timeout=120, env={"HIP_VISIBLE_DEVICES": "1"})
out("RUN " + o.strip().replace("\n", " | ")[:400])
hb("B1d DONE")
out("[done] B1d")
