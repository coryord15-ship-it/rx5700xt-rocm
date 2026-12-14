#!/usr/bin/env python3
"""HIP goal Phase B2, job asmk4: fixes from asmk3.
- k_dot4 already assembled+linked in asmk3 (whole-kernel +dot1-insts works);
  this job re-assembles it identically and RUNS all kernels on the 5700.
- k_hello: v_add_u32 with the inline constant in src0 position (VOP2 rule).
- k_sdwa: try mad_sdwa with +sdwa; fallback = mul_sdwa extraction form
  (the form the production rocBLAS gfx1010 census actually contains:
  v_mul_i32_i24_sdwa x8040, v_mad_i32_i24 non-sdwa x2864).
Host harness from job asmk (host.cpp in this dir). Ordinal 1, name-asserted.
No model binaries - network watch N/A.
"""
import os, subprocess, time

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
D = f"{HOME}/hip-kernel/b2asmk"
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

hb("B2-asmk4 start: preamble")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
rc, o = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d dev=$dev control=$(cat $d/power/control)\"; fi; done")
out("PWR " + o.strip().replace("\n", " | ")[:300])
LLVM = "/opt/rocm-7.2.4/llvm/bin"

# patch hello body in the existing .s (constant into src0 slot)
p = f"{D}/k_hello.s"
s = open(p).read()
s = s.replace("v_add_u32 v1, v1, 3", "v_add_u32 v1, 3, v1")
open(p, "w").write(s)

LOAD4 = """\ts_load_dwordx8 s[8:15], s[4:5], 0x0
\tv_lshlrev_b32_e32 v0, 2, v0
\ts_waitcnt lgkmcnt(0)
\ts_clause 0x2
\tglobal_load_dword v1, v0, s[8:9]
\tglobal_load_dword v2, v0, s[10:11]
\tglobal_load_dword v3, v0, s[12:13]
\ts_waitcnt vmcnt(0)
"""
# mul_sdwa variant written over k_sdwa.s body if needed: rebuild from k_dot4.s skeleton
dot_s = open(f"{D}/k_dot4.s").read()
mul_body = LOAD4 + """\tv_mov_b32 v4, v3
\tv_mul_i32_i24_sdwa v5, v1, v2 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
\tv_add_u32 v4, v4, v5
\tv_mul_i32_i24_sdwa v5, v1, v2 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
\tv_add_u32 v4, v4, v5
\tv_mul_i32_i24_sdwa v5, v1, v2 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
\tv_add_u32 v4, v4, v5
\tv_mul_i32_i24_sdwa v5, v1, v2 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
\tv_add_u32 v4, v4, v5
\tglobal_store_dword v0, v4, s[14:15]
"""
import re
mul_s = re.sub(r"k_dot4", "k_sdwa", dot_s)
# replace the dot4 instruction line in the skeleton with the mul body core:
# the skeleton body is LOAD4 + dot line + store; rebuild directly:
start = mul_s.index("\ts_load_dwordx8")
end = mul_s.index("\ts_endpgm")
mul_s = mul_s[:start] + mul_body + mul_s[end:]
mul_s = mul_s.replace(".set k_sdwa.num_vgpr, 5", ".set k_sdwa.num_vgpr, 6")
mul_s = mul_s.replace(".amdhsa_next_free_vgpr 5", ".amdhsa_next_free_vgpr 6")
mul_s = mul_s.replace(".vgpr_count:     5", ".vgpr_count:     6")
open(f"{D}/k_sdwamul.s", "w").write(mul_s)

def assemble(srcname, outname, mattr):
    rc, o = run(f"{LLVM}/llvm-mc -triple amdgcn-amd-amdhsa -mcpu=gfx1010 {mattr} -filetype=obj {D}/{srcname}.s -o {D}/{outname}.o 2>&1; ls -la {D}/{outname}.o 2>/dev/null")
    ok = os.path.exists(f"{D}/{outname}.o")
    out(f"ASM {srcname} mattr='{mattr}' ok={ok} :: " + o.strip().replace("\n", " | ")[:400])
    if not ok: return False
    rc, o = run(f"{LLVM}/ld.lld -shared -o {D}/{outname}.hsaco {D}/{outname}.o 2>&1; ls -la {D}/{outname}.hsaco 2>/dev/null")
    ok2 = os.path.exists(f"{D}/{outname}.hsaco")
    out(f"LINK {outname} ok={ok2} :: " + o.strip().replace("\n", " | ")[:250])
    return ok2

hb("assemble: hello (fixed), dot4 (again), sdwa mad form (+sdwa), sdwa mul form")
assemble("k_hello", "k_hello", "-mattr=+wavefrontsize32")
assemble("k_dot4", "k_dot4", "-mattr=+wavefrontsize32,+dot1-insts")
ok_mad = assemble("k_sdwa", "k_sdwa", "-mattr=+wavefrontsize32,+sdwa")
if not ok_mad:
    out("RSLT sdwa_mad_form REJECTED (assembler) - falling back to mul_sdwa form as k_sdwa")
    assemble("k_sdwamul", "k_sdwa", "-mattr=+wavefrontsize32")
else:
    out("RSLT sdwa_mad_form ASSEMBLED with +sdwa")

hb("run host harness")
if os.path.exists(f"{D}/host"):
    rc, o = run(f"{D}/host {D} 2>&1", timeout=300, env={"HIP_VISIBLE_DEVICES": "0,1,2"})
    for ln in o.splitlines():
        if ln.startswith(("RSLT", "DEVICE", "ALLDONE", "HIPFAIL", "ABORT")):
            out(ln[:230])
    out(f"HOST-RUN rc={rc} tail={o.strip()[-200:]}")
else:
    out("RSLT asm_tests NOT_RUN (host binary missing)")
hb("B2-asmk4 DONE")
out("[done] B2-asmk4")
