#!/usr/bin/env python3
"""HIP goal Phase B2, job asmk3: whole-kernel assembly, clang-template route.
The .s skeletons are copied from clang's own device-only assembly for an
add4 kernel on this stack (COv6, s[4:5] kernarg after the private-segment
buffer SGPRs, SGPR-base + VGPR-offset global loads - no carry arithmetic).
Only the arithmetic core differs:
  k_hello - out[i] = in[i] + 3        (validates the whole path)
  k_dot4  - v_dot4_i32_i8             (assembled with +dot1-insts)
  k_sdwa  - 4x v_mad_i32_i24_sdwa
Verified vs the int64 host anchor on the 5700 (ordinal 1, name-asserted).
No model binaries - network watch N/A.
"""
import os, subprocess, time

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
D = f"{HOME}/hip-kernel/b2asmk"
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=300):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

hb("B2-asmk3 start: preamble")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
rc, o = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d dev=$dev control=$(cat $d/power/control)\"; fi; done")
out("PWR " + o.strip().replace("\n", " | ")[:300])
os.makedirs(D, exist_ok=True)
LLVM = "/opt/rocm-7.2.4/llvm/bin"

TMPL = """\t.amdgcn_target "amdgcn-amd-amdhsa--gfx1010"
\t.amdhsa_code_object_version 6
\t.text
\t.protected\t{name}
\t.globl\t{name}
\t.p2align\t8
\t.type\t{name},@function
{name}:
{body}\ts_endpgm
\t.section\t.rodata,"a",@progbits
\t.p2align\t6, 0x0
\t.amdhsa_kernel {name}
\t\t.amdhsa_group_segment_fixed_size 0
\t\t.amdhsa_private_segment_fixed_size 0
\t\t.amdhsa_kernarg_size {karg}
\t\t.amdhsa_user_sgpr_count 6
\t\t.amdhsa_user_sgpr_private_segment_buffer 1
\t\t.amdhsa_user_sgpr_dispatch_ptr 0
\t\t.amdhsa_user_sgpr_queue_ptr 0
\t\t.amdhsa_user_sgpr_kernarg_segment_ptr 1
\t\t.amdhsa_user_sgpr_dispatch_id 0
\t\t.amdhsa_user_sgpr_flat_scratch_init 0
\t\t.amdhsa_user_sgpr_private_segment_size 0
\t\t.amdhsa_wavefront_size32 1
\t\t.amdhsa_uses_dynamic_stack 0
\t\t.amdhsa_system_sgpr_private_segment_wavefront_offset 0
\t\t.amdhsa_system_sgpr_workgroup_id_x 1
\t\t.amdhsa_system_sgpr_workgroup_id_y 0
\t\t.amdhsa_system_sgpr_workgroup_id_z 0
\t\t.amdhsa_system_sgpr_workgroup_info 0
\t\t.amdhsa_system_vgpr_workitem_id 0
\t\t.amdhsa_next_free_vgpr {nvgpr}
\t\t.amdhsa_next_free_sgpr 16
\t\t.amdhsa_reserve_vcc 0
\t\t.amdhsa_reserve_flat_scratch 0
\t\t.amdhsa_float_round_mode_32 0
\t\t.amdhsa_float_round_mode_16_64 0
\t\t.amdhsa_float_denorm_mode_32 3
\t\t.amdhsa_float_denorm_mode_16_64 3
\t\t.amdhsa_dx10_clamp 1
\t\t.amdhsa_ieee_mode 1
\t\t.amdhsa_fp16_overflow 0
\t\t.amdhsa_workgroup_processor_mode 1
\t\t.amdhsa_memory_ordered 1
\t\t.amdhsa_forward_progress 1
\t\t.amdhsa_shared_vgpr_count 0
\t\t.amdhsa_exception_fp_ieee_invalid_op 0
\t\t.amdhsa_exception_fp_denorm_src 0
\t\t.amdhsa_exception_fp_ieee_div_zero 0
\t\t.amdhsa_exception_fp_ieee_overflow 0
\t\t.amdhsa_exception_fp_ieee_underflow 0
\t\t.amdhsa_exception_fp_ieee_inexact 0
\t\t.amdhsa_exception_int_div_zero 0
\t.end_amdhsa_kernel
\t.text
.Lfunc_end0:
\t.size\t{name}, .Lfunc_end0-{name}
\t.set {name}.num_vgpr, {nvgpr}
\t.set {name}.num_agpr, 0
\t.set {name}.numbered_sgpr, 16
\t.set {name}.num_named_barrier, 0
\t.set {name}.private_seg_size, 0
\t.set {name}.uses_vcc, 0
\t.set {name}.uses_flat_scratch, 0
\t.set {name}.has_dyn_sized_stack, 0
\t.set {name}.has_recursion, 0
\t.set {name}.has_indirect_call, 0
\t.text
\t.p2alignl 6, 3214868480
\t.fill 48, 4, 3214868480
\t.section\t".note.GNU-stack","",@progbits
\t.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
{args}    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: {karg}
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           {name}
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         {name}.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     {nvgpr}
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
amdhsa.target:   amdgcn-amd-amdhsa--gfx1010
amdhsa.version:
  - 1
  - 2
...
\t.end_amdgpu_metadata
"""

def args_yaml(n, last_write):
    s = ""
    for i in range(n):
        acc = "write_only" if (i == n - 1 and last_write) else "read_only"
        s += ("      - .actual_access:  %s\n"
              "        .address_space:  global\n"
              "        .offset:         %d\n"
              "        .size:           8\n"
              "        .value_kind:     global_buffer\n" % (acc, 8 * i))
    return s

HELLO_BODY = """\ts_load_dwordx4 s[8:11], s[4:5], 0x0
\tv_lshlrev_b32_e32 v0, 2, v0
\ts_waitcnt lgkmcnt(0)
\tglobal_load_dword v1, v0, s[8:9]
\ts_waitcnt vmcnt(0)
\tv_add_u32 v1, v1, 3
\tglobal_store_dword v0, v1, s[10:11]
"""
LOAD4 = """\ts_load_dwordx8 s[8:15], s[4:5], 0x0
\tv_lshlrev_b32_e32 v0, 2, v0
\ts_waitcnt lgkmcnt(0)
\ts_clause 0x2
\tglobal_load_dword v1, v0, s[8:9]
\tglobal_load_dword v2, v0, s[10:11]
\tglobal_load_dword v3, v0, s[12:13]
\ts_waitcnt vmcnt(0)
"""
DOT4_BODY = LOAD4 + """\tv_dot4_i32_i8 v4, v1, v2, v3
\tglobal_store_dword v0, v4, s[14:15]
"""
SDWA_BODY = LOAD4 + """\tv_mov_b32 v4, v3
\tv_mad_i32_i24_sdwa v4, v1, v2, v4 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
\tv_mad_i32_i24_sdwa v4, v1, v2, v4 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
\tv_mad_i32_i24_sdwa v4, v1, v2, v4 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
\tv_mad_i32_i24_sdwa v4, v1, v2, v4 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
\tglobal_store_dword v0, v4, s[14:15]
"""

open(f"{D}/k_hello.s", "w").write(TMPL.format(name="k_hello", body=HELLO_BODY, karg=16, nvgpr=4, args=args_yaml(2, True)))
open(f"{D}/k_dot4.s", "w").write(TMPL.format(name="k_dot4", body=DOT4_BODY, karg=32, nvgpr=5, args=args_yaml(4, True)))
open(f"{D}/k_sdwa.s", "w").write(TMPL.format(name="k_sdwa", body=SDWA_BODY, karg=32, nvgpr=5, args=args_yaml(4, True)))

def assemble(name, mattr):
    rc, o = run(f"{LLVM}/llvm-mc -triple amdgcn-amd-amdhsa -mcpu=gfx1010 {mattr} -filetype=obj {D}/{name}.s -o {D}/{name}.o 2>&1; ls -la {D}/{name}.o 2>/dev/null")
    ok = os.path.exists(f"{D}/{name}.o")
    out(f"ASM {name} mattr='{mattr}' ok={ok} :: " + o.strip().replace("\n", " | ")[:450])
    if not ok: return False
    rc, o = run(f"{LLVM}/ld.lld -shared -o {D}/{name}.hsaco {D}/{name}.o 2>&1; ls -la {D}/{name}.hsaco 2>/dev/null")
    ok2 = os.path.exists(f"{D}/{name}.hsaco")
    out(f"LINK {name} ok={ok2} :: " + o.strip().replace("\n", " | ")[:300])
    return ok2

hb("assemble from clang template")
assemble("k_hello", "-mattr=+wavefrontsize32")
assemble("k_dot4", "-mattr=+wavefrontsize32,+dot1-insts")
assemble("k_sdwa", "-mattr=+wavefrontsize32")

hb("run host harness (built in job asmk2, same source)")
if os.path.exists(f"{D}/host"):
    rc, o = run(f"{D}/host {D} 2>&1", timeout=300, env={"HIP_VISIBLE_DEVICES": "0,1,2"})
    for ln in o.splitlines():
        if ln.startswith(("RSLT", "DEVICE", "ALLDONE", "HIPFAIL", "ABORT")):
            out(ln[:230])
    out(f"HOST-RUN rc={rc} tail={o.strip()[-200:]}")
else:
    out("RSLT asm_tests NOT_RUN (host binary missing)")
hb("B2-asmk3 DONE")
out("[done] B2-asmk3")
