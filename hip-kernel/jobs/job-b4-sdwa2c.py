#!/usr/bin/env python3
"""HIP goal Phase B4, job sdwa2c (item 2, round 4): asm route, fixed + GEMM.
Part B': k_sdwablk re-assembled with the bias constant in a VGPR
  (v_xor_b32_e32 cannot take a literal as src1 - round-3 error, verbatim
  in the record). Same block-probe: exactness vs int64 anchor.
Part C (if B' passes): k_sdwagemm - whole-kernel asm GEMM, thread per
  output (B1-class structure, NO LDS tiling - stated plainly), both-biased
  SDWA dot with in-kernel correction, host-precomputed per-block code
  sums. Packed-stream loads are dword-aligned via a T-normalization
  (alignbit) step: the 34B/36B block phase is only ever 0 or 2 bytes.
  Graded vs the FP64 anchor at all 5 shapes; benched interleaved vs the
  FP16 carrier in the same host process at the 4 speed shapes.
Clocks: sysfs sampler through the job. 5700 only, name-asserted.
"""
import os, subprocess, threading, time, re

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
D = f"{HOME}/hip-kernel/b4sdwa2"
RB = f"{HOME}/rocblas-gfx1010-install"
LLVM = "/opt/rocm-7.2.4/llvm/bin"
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

hb("B4-sdwa2c start: preamble")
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

tmpl = open(f"{HOME}/hip-kernel/b2asmk/k_sdwa.s").read()
body_end = tmpl.index("\ts_endpgm") + len("\ts_endpgm")
desc = tmpl[body_end:]
def make_kernel(name, body, kernarg_size, nvgpr, nsgpr, args_yaml=None, desc_repl=()):
    d = desc
    d = d.replace("k_sdwa", name)
    d = d.replace(".amdhsa_kernarg_size 32", f".amdhsa_kernarg_size {kernarg_size}")
    d = re.sub(r"\.set " + name + r"\.num_vgpr, \d+", f".set {name}.num_vgpr, {nvgpr}", d)
    d = re.sub(r"\.set " + name + r"\.numbered_sgpr, \d+", f".set {name}.numbered_sgpr, {nsgpr}", d)
    d = d.replace(".amdhsa_next_free_vgpr 9", f".amdhsa_next_free_vgpr {nvgpr}")
    d = d.replace(".amdhsa_next_free_sgpr 16", f".amdhsa_next_free_sgpr {nsgpr}")
    d = d.replace(".vgpr_count:     9", f".vgpr_count:     {nvgpr}")
    d = d.replace(".sgpr_count:     16", f".sgpr_count:     {nsgpr}")
    d = d.replace(".kernarg_segment_size: 32", f".kernarg_segment_size: {kernarg_size}")
    for a, b in desc_repl: d = d.replace(a, b)
    if args_yaml is not None:
        i0 = d.index("  - .args:")
        i1 = d.index("    .group_segment_fixed_size: 0")
        d = d[:i0] + args_yaml + d[i1:]
    hdr = (f'\t.amdgcn_target "amdgcn-amd-amdhsa--gfx1010"\n'
           f'\t.amdhsa_code_object_version 6\n\t.text\n'
           f'\t.protected\t{name}\n\t.globl\t{name}\n\t.p2align\t8\n'
           f'\t.type\t{name},@function\n{name}:\n')
    return hdr + body + "\n" + d

def assemble(name):
    if os.path.exists(f"{D}/{name}.o"): os.remove(f"{D}/{name}.o")
    if os.path.exists(f"{D}/{name}.hsaco"): os.remove(f"{D}/{name}.hsaco")
    rc, o = run(f"{LLVM}/llvm-mc -triple amdgcn-amd-amdhsa -mcpu=gfx1010 -mattr=+wavefrontsize32 -filetype=obj {D}/{name}.s -o {D}/{name}.o 2>&1 | head -8")
    ok = os.path.exists(f"{D}/{name}.o") and "error" not in o
    out(f"ASM {name} ok={ok} :: " + o.strip().replace("\n", " | ")[:450])
    if not ok: return False
    rc, o = run(f"{LLVM}/ld.lld -shared -o {D}/{name}.hsaco {D}/{name}.o 2>&1 | head -4; ls -la {D}/{name}.hsaco 2>/dev/null")
    ok2 = os.path.exists(f"{D}/{name}.hsaco")
    out(f"LINK {name} ok={ok2} :: " + o.strip().replace("\n", " | ")[:250])
    return ok2

ARGS6 = """  - .args:
      - .actual_access:  read_only
        .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  write_only
        .address_space:  global
        .offset:         32
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  write_only
        .address_space:  global
        .offset:         40
        .size:           8
        .value_kind:     global_buffer
"""

# ---------------- Part B': fixed block probe ----------------
hb("Part B': fixed asm block probe")
BLK_BODY = r'''	s_load_dwordx16 s[8:23], s[4:5], 0x0
	v_mov_b32 v1, s6
	v_mad_u32_u24 v1, v1, 256, v0
	v_lshlrev_b32_e32 v2, 5, v1
	v_lshlrev_b32_e32 v3, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dwordx4 v[10:13], v2, s[8:9] offset:0
	global_load_dwordx4 v[14:17], v2, s[8:9] offset:16
	global_load_dwordx4 v[18:21], v2, s[10:11] offset:0
	global_load_dwordx4 v[22:25], v2, s[10:11] offset:16
	global_load_dword v26, v3, s[12:13]
	global_load_dword v27, v3, s[14:15]
	s_waitcnt vmcnt(0)
	v_mov_b32 v4, 0x80808080
	v_xor_b32_e32 v10, v10, v4
	v_xor_b32_e32 v11, v11, v4
	v_xor_b32_e32 v12, v12, v4
	v_xor_b32_e32 v13, v13, v4
	v_xor_b32_e32 v14, v14, v4
	v_xor_b32_e32 v15, v15, v4
	v_xor_b32_e32 v16, v16, v4
	v_xor_b32_e32 v17, v17, v4
	v_xor_b32_e32 v18, v18, v4
	v_xor_b32_e32 v19, v19, v4
	v_xor_b32_e32 v20, v20, v4
	v_xor_b32_e32 v21, v21, v4
	v_xor_b32_e32 v22, v22, v4
	v_xor_b32_e32 v23, v23, v4
	v_xor_b32_e32 v24, v24, v4
	v_xor_b32_e32 v25, v25, v4
	v_mov_b32 v28, 0
	v_mul_i32_i24_sdwa v29, v10, v18 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v30, v10, v18 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v31, v10, v18 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v32, v10, v18 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v29, v29, v30, v31
	v_add3_u32 v28, v28, v29, v32
	v_mul_i32_i24_sdwa v29, v11, v19 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v30, v11, v19 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v31, v11, v19 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v32, v11, v19 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v29, v29, v30, v31
	v_add3_u32 v28, v28, v29, v32
	v_mul_i32_i24_sdwa v29, v12, v20 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v30, v12, v20 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v31, v12, v20 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v32, v12, v20 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v29, v29, v30, v31
	v_add3_u32 v28, v28, v29, v32
	v_mul_i32_i24_sdwa v29, v13, v21 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v30, v13, v21 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v31, v13, v21 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v32, v13, v21 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v29, v29, v30, v31
	v_add3_u32 v28, v28, v29, v32
	v_mul_i32_i24_sdwa v29, v14, v22 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v30, v14, v22 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v31, v14, v22 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v32, v14, v22 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v29, v29, v30, v31
	v_add3_u32 v28, v28, v29, v32
	v_mul_i32_i24_sdwa v29, v15, v23 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v30, v15, v23 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v31, v15, v23 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v32, v15, v23 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v29, v29, v30, v31
	v_add3_u32 v28, v28, v29, v32
	v_mul_i32_i24_sdwa v29, v16, v24 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v30, v16, v24 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v31, v16, v24 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v32, v16, v24 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v29, v29, v30, v31
	v_add3_u32 v28, v28, v29, v32
	v_mul_i32_i24_sdwa v29, v17, v25 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v30, v17, v25 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v31, v17, v25 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v32, v17, v25 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v29, v29, v30, v31
	v_add3_u32 v28, v28, v29, v32
	v_mad_u32_u24 v33, v26, 1, v27
	v_lshlrev_b32_e32 v33, 7, v33
	v_mad_u32_u24 v34, v33, -1, v28
	v_mad_u32_u24 v34, v34, 1, -524288
	global_store_dword v3, v34, s[16:17]
	global_store_dword v3, v28, s[18:19]
	s_endpgm'''
open(f"{D}/k_sdwablk.s", "w").write(make_kernel("k_sdwablk", BLK_BODY, 48, 35, 24, args_yaml=ARGS6))
blk_ok = assemble("k_sdwablk")
blk_pass = False
if blk_ok:
    # blkhost.cpp was written by job sdwa2b; rebuild + run if present
    if os.path.exists(f"{D}/blkhost.cpp"):
        rc, o = run(f"hipcc -O3 -o {D}/blkhost {D}/blkhost.cpp 2>&1 | head -4; ls {D}/blkhost 2>/dev/null", timeout=600)
        out("BLKHOST-BUILD " + o.strip().replace("\n", " | ")[:250])
        if os.path.exists(f"{D}/blkhost"):
            rc, o = run(f"{D}/blkhost {D}/k_sdwablk.hsaco 2>&1", timeout=600, env={"HIP_VISIBLE_DEVICES": "0,1,2"})
            for ln in o.splitlines():
                if ln.startswith(("RSLT", "DEVICE", "ALLDONE", "HIPFAIL", "ABORT")):
                    out("B " + ln[:230])
                if "sdwa_blkprobe" in ln and "bad=0" in ln and "PASS" in ln: blk_pass = True
            out(f"BLK-RUN rc={rc} pass={blk_pass}")
    else:
        out("RSLT blkprobe NOT_RUN (blkhost.cpp missing)")
else:
    out("RSLT blkprobe NOT_RUN (assembly failed)")
out(f"BLK_RESULT pass={blk_pass}")

# ---------------- Part C: asm GEMM ----------------
if not blk_pass:
    out("RSLT sdwagemm NOT_RUN (block probe did not pass)")
else:
    hb("Part C: asm GEMM")
    # generate the GEMM body programmatically (unrolled pair loop)
    L = []
    A = L.append
    A("\ts_load_dwordx16 s[8:23], s[4:5], 0x0")
    A("\ts_waitcnt lgkmcnt(0)")
    A("\tv_mov_b32 v2, s6")
    A("\tv_mad_u32_u24 v2, v2, 16, v0")          # n
    A("\tv_mov_b32 v3, s7")
    A("\tv_mad_u32_u24 v3, v3, 16, v1")          # m
    A("\tv_mov_b32 v4, s21")                     # nb
    A("\tv_mov_b32 v5, s20")                     # N
    A("\tv_mov_b32 v6, 0")                       # acc
    A("\tv_mov_b32 v58, 0x80808080")             # bias const
    A("\ts_mov_b32 s24, 0")                      # b = 0
    A("Lloop:")
    A("\tv_mov_b32 v8, s24")                     # b copy
    A("\tv_mad_u32_u24 v7, v3, v4, v8")          # widx = m*nb + b
    # --- W block ---
    A("\tv_mad_u32_u24 v9, v7, 34, 0")           # wbyte
    A("\tv_and_b32_e32 v10, 3, v9")              # phase
    A("\tv_and_b32_e32 v11, 0xfffffffc, v9")     # aligned base
    A("\tglobal_load_dwordx4 v[12:15], v11, s[8:9] offset:0")
    A("\tglobal_load_dwordx4 v[16:19], v11, s[8:9] offset:16")
    A("\tglobal_load_dwordx2 v[20:21], v11, s[8:9] offset:32")
    A("\tv_lshlrev_b32_e32 v42, 2, v7")          # widx*4
    A("\tglobal_load_dword v41, v42, s[12:13]")  # Wsum
    A("\ts_waitcnt vmcnt(0)")
    A("\tv_lshlrev_b32_e32 v22, 3, v10")         # shift = phase*8
    for i in range(9):
        A(f"\tv_alignbit_b32 v{23+i}, v{13+i}, v{12+i}, v22")
    A("\tv_and_b32_e32 v32, 0xffff, v23")        # scaleW bits
    for j in range(8):
        A(f"\tv_alignbit_b32 v{33+j}, v{24+j}, v{23+j}, 16")
    # --- X block ---
    A("\tv_mad_u32_u24 v43, v8, v5, v2")         # xidx = b*N + n
    A("\tv_mad_u32_u24 v44, v43, 36, 0")         # xbyte
    A("\tv_and_b32_e32 v45, 3, v44")             # phaseX
    A("\tv_and_b32_e32 v46, 0xfffffffc, v44")    # aligned base X
    A("\tglobal_load_dwordx4 v[12:15], v46, s[10:11] offset:0")
    A("\tglobal_load_dwordx4 v[16:19], v46, s[10:11] offset:16")
    A("\tglobal_load_dwordx2 v[20:21], v46, s[10:11] offset:32")
    A("\tv_lshlrev_b32_e32 v57, 2, v43")         # xidx*4
    A("\tglobal_load_dword v56, v57, s[14:15]")  # Xsum
    A("\ts_waitcnt vmcnt(0)")
    A("\tv_lshlrev_b32_e32 v22, 3, v45")
    for i in range(9):
        A(f"\tv_alignbit_b32 v{23+i}, v{13+i}, v{12+i}, v22")
    A("\tv_and_b32_e32 v47, 0xffff, v23")        # scaleA bits
    for j in range(8):
        A(f"\tv_mov_b32 v{48+j}, v{24+j}")       # qsX[j] = T[j+1]
    # --- bias ---
    for j in range(8):
        A(f"\tv_xor_b32_e32 v{33+j}, v{33+j}, v58")
    for j in range(8):
        A(f"\tv_xor_b32_e32 v{48+j}, v{48+j}, v58")
    # --- dot ---
    A("\tv_mov_b32 v59, 0")
    for i in range(8):
        w, x = 33 + i, 48 + i
        for jj in range(4):
            A(f"\tv_mul_i32_i24_sdwa v{60+jj}, v{w}, v{x} dst_sel:DWORD src0_sel:BYTE_{jj} src1_sel:BYTE_{jj}")
        A("\tv_add3_u32 v60, v60, v61, v62")
        A("\tv_add3_u32 v59, v59, v60, v63")
    # --- correction + float accumulate ---
    A("\tv_mad_u32_u24 v64, v41, 1, v56")
    A("\tv_lshlrev_b32_e32 v64, 7, v64")
    A("\tv_mad_u32_u24 v65, v64, -1, v59")
    A("\tv_mad_u32_u24 v65, v65, 1, -524288")
    A("\tv_cvt_f32_i32_e32 v65, v65")
    A("\tv_cvt_f32_f16_e32 v32, v32")
    A("\tv_cvt_f32_f16_e32 v47, v47")
    A("\tv_mul_f32_e32 v66, v32, v47")
    A("\tv_mul_f32_e32 v66, v66, v65")
    A("\tv_add_f32_e32 v6, v6, v66")
    A("\ts_add_u32 s24, s24, 1")
    A("\ts_cmp_lt_u32 s24, s21")
    A("\ts_cbranch_scc1 Lloop")
    A("\tv_mad_u32_u24 v7, v3, v5, v2")          # cidx = m*N + n
    A("\tv_lshlrev_b32_e32 v7, 2, v7")
    A("\tglobal_store_dword v7, v6, s[16:17]")
    A("\ts_endpgm")
    GEMM_BODY = "\n".join(L)
    ARGS_GEMM = """  - .args:
      - .actual_access:  read_only
        .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  write_only
        .address_space:  global
        .offset:         32
        .size:           8
        .value_kind:     global_buffer
      - .offset:         40
        .size:           4
        .value_kind:     by_value
      - .offset:         44
        .size:           4
        .value_kind:     by_value
      - .offset:         48
        .size:           4
        .value_kind:     by_value
      - .offset:         52
        .size:           4
        .value_kind:     by_value
"""
    gemm_s = make_kernel("k_sdwagemm", GEMM_BODY, 56, 67, 25, args_yaml=ARGS_GEMM,
                         desc_repl=[(".amdhsa_system_sgpr_workgroup_id_y 0", ".amdhsa_system_sgpr_workgroup_id_y 1"),
                                    (".amdhsa_system_vgpr_workitem_id 0", ".amdhsa_system_vgpr_workitem_id 1")])
    open(f"{D}/k_sdwagemm.s", "w").write(gemm_s)
    gemm_ok = assemble("k_sdwagemm")
    if not gemm_ok:
        out("RSLT sdwagemm NOT_RUN (assembly failed)")
    else:
        GEMMHOST = r'''
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <random>
#include <string>
#include <vector>
#include <algorithm>
static void chk(hipError_t e, const char* what){
  if(e != hipSuccess){ printf("HIPFAIL %s: %s\n", what, hipGetErrorString(e)); exit(2); }
}
#define CK(x) do{ auto _e=(x); if(_e!=hipSuccess){ printf("HIP ERR %s @%d\n", hipGetErrorString(_e), __LINE__); exit(2);} }while(0)
struct __attribute__((packed)) Block { __half d; int8_t qs[32]; };
struct __attribute__((packed)) BlockA { __half d; __half s; int8_t qs[32]; };
static float h2f(__half h){ return __half2float(h); }
static __half f2h(float f){ return __float2half(f); }
static void quantize_b8x2(const float* w, Block* out, size_t nblocks){
  for(size_t b = 0; b < nblocks; b++){
    const float* s = w + b*32;
    float mx = 0.f; for(int i = 0; i < 32; i++) mx = fmaxf(mx, fabsf(s[i]));
    float d = mx/127.f; out[b].d = f2h(d);
    float dd = h2f(out[b].d);
    for(int i = 0; i < 32; i++){
      int q = (dd > 0) ? (int)lrintf(s[i]/dd) : 0;
      q = q > 127 ? 127 : (q < -127 ? -127 : q);
      out[b].qs[i] = (int8_t)q;
    }
  }
}
static void quantize_q81(const float* x, BlockA* out, size_t nblocks){
  for(size_t b = 0; b < nblocks; b++){
    const float* s = x + b*32;
    float mx = 0.f, sum = 0.f; for(int i = 0; i < 32; i++){ mx = fmaxf(mx, fabsf(s[i])); sum += s[i]; }
    float d = mx/127.f; out[b].d = f2h(d); out[b].s = f2h(sum);
    float dd = h2f(out[b].d);
    for(int i = 0; i < 32; i++){
      int q = (dd > 0) ? (int)lrintf(s[i]/dd) : 0;
      q = q > 127 ? 127 : (q < -127 ? -127 : q);
      out[b].qs[i] = (int8_t)q;
    }
  }
}
static double median(std::vector<double> v){ std::sort(v.begin(), v.end()); return v[v.size()/2]; }
int main(int argc, char** argv){
  chk(hipInit(0), "init");
  chk(hipSetDevice(1), "setDevice(1)");
  hipDeviceProp_t p; chk(hipGetDeviceProperties(&p, 1), "props");
  printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
  if(std::string(p.name).find("5700") == std::string::npos){ printf("ABORT not the 5700\n"); return 3; }
  hipModule_t mod;
  hipError_t e = hipModuleLoad(&mod, argv[1]);
  if(e != hipSuccess){ printf("RSLT gemmmod load FAIL %s\n", hipGetErrorString(e)); return 2; }
  hipFunction_t fn;
  e = hipModuleGetFunction(&fn, mod, "k_sdwagemm");
  if(e != hipSuccess){ printf("RSLT gemmmod getfn FAIL %s\n", hipGetErrorString(e)); return 2; }
  hipblasHandle_t hb2; hipblasCreate(&hb2);
  struct Shape{int M,K,N; bool speed; const char* tag;};
  std::vector<Shape> shapes = {
    {256,1024,256,false,"corr"},
    {256,2048,256,true,"k17-weak"},
    {1024,1024,1024,true,"sq1024"},
    {4096,4096,4096,true,"sq4096"},
    {2048,11008,256,true,"down17-weak"},
  };
  std::mt19937 rng(12345);
  std::normal_distribution<float> dw_(0.f, 0.08f), dx_(0.f, 0.5f);
  for(auto S : shapes){
    int M = S.M, K = S.K, N = S.N; int nb = K / 32;
    printf("MARK shape %s M=%d K=%d N=%d\n", S.tag, M, K, N);
    size_t wnum = (size_t)M * K, xnum = (size_t)K * N;
    std::vector<float> W(wnum), X(xnum);
    for(auto& v : W) v = dw_(rng);
    for(auto& v : X) v = dx_(rng);
    std::vector<Block> Wq((size_t)M * nb);
    quantize_b8x2(W.data(), Wq.data(), (size_t)M * nb);
    std::vector<BlockA> Xq((size_t)nb * N);
    {
      std::vector<float> col(K);
      for(int n = 0; n < N; n++){
        for(int k = 0; k < K; k++) col[k] = X[(size_t)k * N + n];
        std::vector<BlockA> cq(nb);
        quantize_q81(col.data(), cq.data(), nb);
        for(int b = 0; b < nb; b++) Xq[(size_t)b * N + n] = cq[b];
      }
    }
    std::vector<int32_t> Wsum((size_t)M * nb), Xsum((size_t)nb * N);
    for(size_t i = 0; i < (size_t)M * nb; i++){ int s2 = 0; for(int j = 0; j < 32; j++) s2 += Wq[i].qs[j]; Wsum[i] = s2; }
    for(size_t i = 0; i < (size_t)nb * N; i++){ int s2 = 0; for(int j = 0; j < 32; j++) s2 += Xq[i].qs[j]; Xsum[i] = s2; }
    double cmax = 0;
    std::vector<double> Cq((size_t)M * N);
    for(int m = 0; m < M; m++) for(int n = 0; n < N; n++){
      double sq = 0;
      for(int b = 0; b < nb; b++){
        const Block& wb = Wq[(size_t)m * nb + b];
        const BlockA& xb = Xq[(size_t)b * N + n];
        int sumi = 0;
        for(int j = 0; j < 32; j++) sumi += (int)wb.qs[j] * (int)xb.qs[j];
        sq += (double)h2f(wb.d) * (double)h2f(xb.d) * (double)sumi;
      }
      Cq[(size_t)m * N + n] = sq; cmax = fmax(cmax, fabs(sq));
    }
    printf("MARK anchor done %s\n", S.tag);
    void *dW, *dX, *dC; int32_t *dWs, *dXs;
    // +64B tail padding: the asm kernel's aligned window load reads up to
    // 3B past the final block's end (values never used; only the fault
    // matters). Documented in the B4 record.
    CK(hipMalloc(&dW, Wq.size() * sizeof(Block) + 64));
    CK(hipMalloc(&dX, Xq.size() * sizeof(BlockA) + 64));
    CK(hipMalloc(&dWs, Wsum.size() * 4));
    CK(hipMalloc(&dXs, Xsum.size() * 4));
    CK(hipMalloc(&dC, (size_t)M * N * sizeof(float)));
    CK(hipMemcpy(dW, Wq.data(), Wq.size() * sizeof(Block), hipMemcpyHostToDevice));
    CK(hipMemcpy(dX, Xq.data(), Xq.size() * sizeof(BlockA), hipMemcpyHostToDevice));
    CK(hipMemcpy(dWs, Wsum.data(), Wsum.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dXs, Xsum.data(), Xsum.size() * 4, hipMemcpyHostToDevice));
    int iM = M, iK = K, iN = N, inb = nb;
    void* args[] = { &dW, &dX, &dWs, &dXs, &dC, &iM, &iK, &iN, &inb };
    auto launch_asm = [&](){
      return hipModuleLaunchKernel(fn, N / 16, M / 16, 1, 16, 16, 1, 0, 0, args, nullptr);
    };
    e = launch_asm();
    if(e != hipSuccess){ printf("RSLT sdwagemm M=%d K=%d N=%d launch FAIL %s\n", M, K, N, hipGetErrorString(e)); }
    else {
      CK(hipDeviceSynchronize());
      std::vector<float> C((size_t)M * N);
      CK(hipMemcpy(C.data(), dC, (size_t)M * N * sizeof(float), hipMemcpyDeviceToHost));
      double mx = 0; size_t fbi = 0;
      for(size_t i = 0; i < (size_t)M * N; i++){ double d2 = fabs((double)C[i] - Cq[i]); if(d2 > mx){ mx = d2; fbi = i; } }
      double rel = mx / (cmax > 0 ? cmax : 1);
      printf("RSLT grade tiled_sdwa_asm M=%d K=%d N=%d maxabs=%.3e rel=%.3e %s\n", M, K, N, mx, rel, (rel < 1e-3 ? "PASS" : "FAIL"));
      if(rel >= 1e-3) printf("RSLT sdwa_firstbad m=%zu n=%zu got=%.6f want=%.6f\n", fbi / N, fbi % N, C[fbi], Cq[fbi]);
      fflush(stdout);
      bool gate = rel < 1e-5;
      if(S.speed && gate){
        // carrier on host-dequantized fp16 weights
        std::vector<__half> Wf(wnum), Xh(xnum);
        for(int m = 0; m < M; m++) for(int b = 0; b < nb; b++){
          const Block& wb = Wq[(size_t)m * nb + b];
          for(int j = 0; j < 32; j++) Wf[(size_t)m * K + b * 32 + j] = f2h(h2f(wb.d) * (float)wb.qs[j]);
        }
        for(size_t i = 0; i < xnum; i++) Xh[i] = f2h(X[i]);
        __half *dWf, *dXh;
        CK(hipMalloc(&dWf, wnum * sizeof(__half)));
        CK(hipMalloc(&dXh, xnum * sizeof(__half)));
        CK(hipMemcpy(dWf, Wf.data(), wnum * sizeof(__half), hipMemcpyHostToDevice));
        CK(hipMemcpy(dXh, Xh.data(), xnum * sizeof(__half), hipMemcpyHostToDevice));
        float alpha = 1.f, beta = 0.f;
        auto carrier = [&](){
          hipblasGemmEx(hb2, HIPBLAS_OP_N, HIPBLAS_OP_N, N, M, K, &alpha,
                        dXh, HIP_R_16F, N, dWf, HIP_R_16F, K, &beta,
                        (float*)dC, HIP_R_32F, N, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
        };
        carrier(); CK(hipDeviceSynchronize());
        hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
        auto timeit = [&](auto&& fn2, int reps){
          std::vector<double> ts;
          for(int r = 0; r < reps; r++){
            CK(hipEventRecord(e0)); fn2(); CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
            float ms; CK(hipEventElapsedTime(&ms, e0, e1)); ts.push_back(ms);
          }
          return median(ts);
        };
        std::vector<double> t_car, t_asm;
        for(int r = 0; r < 5; r++){
          t_car.push_back(timeit([&]{ carrier(); }, 3));
          t_asm.push_back(timeit([&]{ launch_asm(); }, 3));
        }
        double gf = 2.0 * M * N * K / 1e9;
        printf("RSLT time carrier M=%d K=%d N=%d med_ms=%.3f GFLOPS=%.1f\n", M, K, N, median(t_car), gf / median(t_car) * 1000.0);
        printf("RSLT time tiled_sdwa_asm M=%d K=%d N=%d med_ms=%.3f GFLOPS=%.1f\n", M, K, N, median(t_asm), gf / median(t_asm) * 1000.0);
        fflush(stdout);
        CK(hipFree(dWf)); CK(hipFree(dXh));
      } else if(S.speed){
        printf("RSLT time tiled_sdwa_asm M=%d K=%d N=%d NOT_RUN (grade gate rel=%.3e)\n", M, K, N, rel);
      }
    }
    CK(hipFree(dW)); CK(hipFree(dX)); CK(hipFree(dWs)); CK(hipFree(dXs)); CK(hipFree(dC));
  }
  printf("ALLDONE\n");
  return 0;
}
'''
        open(f"{D}/gemmhost.cpp", "w").write(GEMMHOST)
        rc, o = run(f"hipcc -O3 --offload-arch=gfx1010 --offload-arch=gfx1201 -o {D}/gemmhost {D}/gemmhost.cpp -I/opt/rocm-7.2.4/include -L/opt/rocm-7.2.4/lib -lhipblas -L{RB}/lib -lrocblas -Wl,-rpath,{RB}/lib -Wl,-rpath,/opt/rocm-7.2.4/lib 2>&1 | head -6; ls {D}/gemmhost 2>/dev/null", timeout=900)
        out("GEMMHOST-BUILD " + o.strip().replace("\n", " | ")[:400])
        if os.path.exists(f"{D}/gemmhost"):
            hb("run asm GEMM host")
            rc, o = run(f"{D}/gemmhost {D}/k_sdwagemm.hsaco 2>&1", timeout=3000, env={"HIP_VISIBLE_DEVICES": "1"})
            open(f"{D}/runC.txt", "w").write(o)
            for ln in o.splitlines():
                if ln.startswith(("RSLT", "DEVICE", "ALLDONE", "HIPFAIL", "HIP ERR", "ABORT", "MARK")):
                    out("C " + ln[:230])
            out(f"C-RUN rc={rc}")
        else:
            out("RSLT sdwagemm NOT_RUN (host build failed)")
CLK_STOP.set(); th.join(timeout=5)
if CLK:
    cs = sorted(CLK)
    n2000 = sum(1 for v in CLK if v >= 2000)
    out(f"CLKLOAD 5700 sclk (sysfs active level) whole job: n={len(cs)} min={cs[0]} median={cs[len(cs)//2]} max={cs[-1]} MHz frac>=2000MHz={n2000/len(CLK):.2f}")
else:
    out("CLKLOAD NO SAMPLES CAPTURED")
hb("B4-sdwa2c DONE")
out("[done] B4-sdwa2c")
