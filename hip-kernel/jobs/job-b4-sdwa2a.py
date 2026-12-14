#!/usr/bin/env python3
"""HIP goal Phase B4, job sdwa2a (item 2, round 2): feature-flag route for
SDWA under hipcc. Round 1 proved clang's integrated assembler rejects
v_mul_i32_i24_sdwa inline asm in both operand forms ("sdwa variant of this
instruction is not supported"), while standalone llvm-mc assembles and
executes it (B2 asmk5). LLVM's amdgcn backend has a real 'sdwa' subtarget
feature; try enabling it under hipcc:
  A: -mllvm -mattr=+sdwa
  B: -Xarch_gfx1010 -mattr=+sdwa
  C: -mllvm -mattr=+sdwa,+sdwa-oreg,+sdwa-scalar
Each attempt compiles the round-1 probe (SDWA_FORM=2, both-biased
correction) and, if it builds, runs it: the flag wins only if the probe
is EXACT (bad=0 over 1M blocks + edges). On a win, build + run the full
GEMM harness (B2 tiled byte-MAC + B4 SDWA tiled GEMM + carrier, graded vs
FP64 anchor, interleaved benches at 1024^3, 4096^3, k17/down17 weak
shapes) with the winning flag. Clocks: sysfs sampler through the job.
"""
import os, subprocess, threading, time, re

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
D = f"{HOME}/hip-kernel/b4sdwa"
RB = f"{HOME}/rocblas-gfx1010-install"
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

hb("B4-sdwa2a start: preamble")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
rc, o = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d dev=$dev control=$(cat $d/power/control)\"; fi; done")
out("PWR " + o.strip().replace("\n", " | ")[:300])
os.makedirs(D, exist_ok=True)

CLK = []
CLK_STOP = threading.Event()
def sampler():
    path = "/sys/bus/pci/devices/0000:07:00.0/pp_dpm_sclk"
    while not CLK_STOP.is_set():
        try:
            txt = open(path).read()
            for ln in txt.splitlines():
                ln = ln.strip()
                if ln.endswith("*"):
                    m = re.search(r"(\d+)Mhz", ln)
                    if m: CLK.append(int(m.group(1)))
        except Exception:
            pass
        CLK_STOP.wait(0.1)
th = threading.Thread(target=sampler, daemon=True); th.start()

FLAGS = [
    ("A", "-mllvm -mattr=+sdwa"),
    ("B", "-Xarch_gfx1010 -mattr=+sdwa"),
    ("C", "-mllvm -mattr=+sdwa,+sdwa-oreg,+sdwa-scalar"),
]
winflag = ""
for tag, fl in FLAGS:
    hb(f"flag attempt {tag}: {fl}")
    rc, o = run(f"hipcc -O3 -DSDWA_FORM=2 {fl} --offload-arch=gfx1010 --offload-arch=gfx1201 -o {D}/probef{tag} {D}/probe.cpp > {D}/cc_probef{tag}.log 2>&1; echo rc=$?; grep -E 'error' {D}/cc_probef{tag}.log | head -4", timeout=600)
    out(f"FLAG{tag}-BUILD " + o.strip().replace("\n", " | ")[:450])
    if not os.path.exists(f"{D}/probef{tag}"):
        out(f"RSLT sdwa_flag{tag} NOT_RUN (build rejected)")
        continue
    rc, o = run(f"{D}/probef{tag} 2>&1", timeout=600, env={"HIP_VISIBLE_DEVICES": "1"})
    ok = False
    for ln in o.splitlines():
        if ln.startswith(("RSLT", "DEVICE", "SDWA_FORM", "ALLDONE", "HIP ERR", "ABORT")):
            out(f"F{tag} " + ln[:230])
        if "sdwa_probe form=2" in ln and "bad=0" in ln and "PASS" in ln: ok = True
    out(f"FLAG{tag}-RUN rc={rc} exact={ok}")
    if ok:
        winflag = fl
        out(f"SDWA_FLAG_WINNER {tag}: {fl}")
        break
out(f"SDWA_FLAG_RESULT winflag=[{winflag}]")

if winflag:
    hb("build + run full GEMM harness with winning flag")
    # regenerate the harness source: reuse the strings embedded in the
    # round-1 job by re-writing them here is avoided - the round-1 job's
    # TILED/MAIN are regenerated from the local copies stored alongside.
    import pathlib
    # The harness source was assembled by job-b4-sdwa.py only when a form
    # won; reconstruct it now from the same embedded blocks saved in D2.
    D2 = f"{HOME}/hip-kernel/b4sdwa2"
    os.makedirs(D2, exist_ok=True)
    # NOTE: source blocks are injected by the wrapper below (b8x2_b4_src.py)
    import importlib.util
    spec = importlib.util.spec_from_file_location("b4src", f"{D2}/b8x2_b4_src.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    b1src = open(f"{HOME}/hip-kernel/v1/b8x2_v1.hip.cpp").read()
    cut = b1src.index("// ---------- main ----------")
    base = b1src[:cut]
    open(f"{D2}/sdwa_ok.h", "w").write("#pragma once\n#define HAVE_SDWA 0\n")
    src = base + mod.TILED + mod.MAIN
    open(f"{D2}/b8x2_b4.hip.cpp", "w").write(src)
    out(f"SRC written {len(src)} bytes")
    rc, o = run(f"hipcc -O3 {winflag} --offload-arch=gfx1010 --offload-arch=gfx1201 -I{D2} -o {D2}/b8x2_b4 {D2}/b8x2_b4.hip.cpp -I/opt/rocm-7.2.4/include -L/opt/rocm-7.2.4/lib -lhipblas -L{RB}/lib -lrocblas -Wl,-rpath,{RB}/lib -Wl,-rpath,/opt/rocm-7.2.4/lib > {D2}/cc.log 2>&1; echo rc=$?; grep -E 'error' {D2}/cc.log | head -8", timeout=900)
    out("COMPILE " + o.strip().replace("\n", " | ")[:700])
    if os.path.exists(f"{D2}/b8x2_b4"):
        hb("run GEMM harness (sampler live)")
        rc, o = run(f"{D2}/b8x2_b4 2>&1", timeout=3000, env={"HIP_VISIBLE_DEVICES": "1"})
        open(f"{D2}/run.txt", "w").write(o)
        for ln in o.splitlines():
            if ln.startswith(("RSLT", "DEVICE", "ALLDONE", "HIP ERR", "ABORT", "MARK")):
                out(ln[:230])
        out(f"RUN rc={rc}")
    else:
        out("RSLT gemm_harness NOT_RUN (build failed with winning flag)")
CLK_STOP.set(); th.join(timeout=5)
if CLK:
    cs = sorted(CLK)
    n2000 = sum(1 for v in CLK if v >= 2000)
    out(f"CLKLOAD 5700 sclk (sysfs active level) whole job: n={len(cs)} min={cs[0]} median={cs[len(cs)//2]} max={cs[-1]} MHz frac>=2000MHz={n2000/len(CLK):.2f}")
else:
    out("CLKLOAD NO SAMPLES CAPTURED")
hb("B4-sdwa2a DONE")
out("[done] B4-sdwa2a")
