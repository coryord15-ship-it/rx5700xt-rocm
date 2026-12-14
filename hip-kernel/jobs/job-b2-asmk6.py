#!/usr/bin/env python3
"""HIP goal Phase B2, job asmk6: dot4 constant-operand probe - the decisive
silicon test. Three whole-kernel variants on the proven clang template,
constant inputs only, plus a control store of a known register value:
  k_dotc  v_dot4_i32_i8  a=0x01010101 b=0x02020202 acc=7     -> expect 15
  k_dotu  v_dot4_u32_u8  a=0x01010101 b=0x03030303 acc=100   -> expect 112
  k_dotp  v_dot4_i32_i8  a=0 b=0x05060708 acc=12345          -> expect 12345
Also: encoding comparison of v_dot4_i32_i8 as encoded for gfx1010
(+dot1-insts) vs gfx1012 (native), via llvm-objdump.
5700 only (ordinal 1, name-asserted). No models - network watch N/A.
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

hb("B2-asmk6 start: preamble")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
rc, o = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d dev=$dev control=$(cat $d/power/control)\"; fi; done")
out("PWR " + o.strip().replace("\n", " | ")[:300])
LLVM = "/opt/rocm-7.2.4/llvm/bin"

hello_s = open(f"{D}/k_hello.s").read()
def make_kernel(name, body):
    s = hello_s.replace("k_hello", name)
    start = s.index("\ts_load_dwordx4")
    end = s.index("\ts_endpgm")
    s = s[:start] + body + s[end:]
    s = s.replace(f".set {name}.num_vgpr, 4", f".set {name}.num_vgpr, 5")
    s = s.replace(".amdhsa_next_free_vgpr 4", ".amdhsa_next_free_vgpr 5")
    s = s.replace(".vgpr_count:     4", ".vgpr_count:     5")
    open(f"{D}/{name}.s", "w").write(s)

PRE = """\ts_load_dwordx4 s[8:11], s[4:5], 0x0
\tv_lshlrev_b32_e32 v0, 2, v0
\ts_waitcnt lgkmcnt(0)
"""
make_kernel("k_dotc", PRE + """\tv_mov_b32 v1, 0x01010101
\tv_mov_b32 v2, 0x02020202
\tv_mov_b32 v3, 7
\tv_dot4_i32_i8 v4, v1, v2, v3
\tglobal_store_dword v0, v2, s[8:9]
\tglobal_store_dword v0, v4, s[10:11]
""")
make_kernel("k_dotu", PRE + """\tv_mov_b32 v1, 0x01010101
\tv_mov_b32 v2, 0x03030303
\tv_mov_b32 v3, 100
\tv_dot4_u32_u8 v4, v1, v2, v3
\tglobal_store_dword v0, v2, s[8:9]
\tglobal_store_dword v0, v4, s[10:11]
""")
make_kernel("k_dotp", PRE + """\tv_mov_b32 v1, 0
\tv_mov_b32 v2, 0x05060708
\tv_mov_b32 v3, 12345
\tv_dot4_i32_i8 v4, v1, v2, v3
\tglobal_store_dword v0, v2, s[8:9]
\tglobal_store_dword v0, v4, s[10:11]
""")

def assemble(name, mattr, srcdir=None, objname=None):
    src = f"{srcdir or D}/{name}.s"
    obj = objname or name
    rc, o = run(f"{LLVM}/llvm-mc -triple amdgcn-amd-amdhsa -mcpu=gfx1010 {mattr} -filetype=obj {src} -o {D}/{obj}.o 2>&1; ls -la {D}/{obj}.o 2>/dev/null")
    ok = os.path.exists(f"{D}/{obj}.o")
    out(f"ASM {obj} ok={ok} :: " + o.strip().replace("\n", " | ")[:300])
    if not ok: return False
    rc, o = run(f"{LLVM}/ld.lld -shared -o {D}/{obj}.hsaco {D}/{obj}.o 2>&1; ls -la {D}/{obj}.hsaco 2>/dev/null")
    ok2 = os.path.exists(f"{D}/{obj}.hsaco")
    out(f"LINK {obj} ok={ok2} :: " + o.strip().replace("\n", " | ")[:200])
    return ok2

hb("assemble probes")
for nm in ["k_dotc", "k_dotu", "k_dotp"]:
    assemble(nm, "-mattr=+wavefrontsize32,+dot1-insts")

hb("encoding comparison: dot4 for gfx1010(+dot1) vs gfx1012 (native)")
run(f"{LLVM}/llvm-mc -triple amdgcn-amd-amdhsa -mcpu=gfx1012 -filetype=obj {D}/k_dot4.s -o {D}/k_dot4_1012.o 2>&1")
for f in ["k_dot4.o", "k_dot4_1012.o"]:
    rc, o = run(f"{LLVM}/llvm-objdump -d {D}/{f} 2>&1 | grep -i -A0 -B0 dot4")
    out(f"ENC {f}: " + (o.strip().replace("\n", " | ")[:300] if o.strip() else "(no dot4 decoded)"))

HOST3 = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
static void chk(hipError_t e, const char* what){
  if(e != hipSuccess){ printf("HIPFAIL %s: %s\n", what, hipGetErrorString(e)); exit(2); }
}
int main(int argc, char** argv){
  chk(hipInit(0), "init");
  chk(hipSetDevice(1), "setDevice(1)");
  hipDeviceProp_t p; chk(hipGetDeviceProperties(&p, 1), "props");
  printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
  if(std::string(p.name).find("5700") == std::string::npos){ printf("ABORT not the 5700\n"); return 3; }
  const int N = 256;
  std::string dir = argv[1];
  auto test = [&](const char* name, int32_t expect, int32_t ctrl){
    int32_t *din, *dout;
    chk(hipMalloc(&din, N * 4), "malloc"); chk(hipMalloc(&dout, N * 4), "malloc");
    chk(hipMemset(din, 0, N * 4), "memset"); chk(hipMemset(dout, 0, N * 4), "memset");
    hipModule_t mod;
    hipError_t e = hipModuleLoad(&mod, (dir + "/" + name + ".hsaco").c_str());
    if(e != hipSuccess){ printf("RSLT %s load FAIL %s\n", name, hipGetErrorString(e)); return; }
    hipFunction_t fn;
    e = hipModuleGetFunction(&fn, mod, name);
    if(e != hipSuccess){ printf("RSLT %s getfn FAIL %s\n", name, hipGetErrorString(e)); return; }
    void* args[] = { &din, &dout };
    e = hipModuleLaunchKernel(fn, 1, 1, 1, 256, 1, 1, 0, 0, args, nullptr);
    if(e != hipSuccess){ printf("RSLT %s launch FAIL %s\n", name, hipGetErrorString(e)); return; }
    e = hipDeviceSynchronize();
    if(e != hipSuccess){ printf("RSLT %s sync FAIL %s\n", name, hipGetErrorString(e)); return; }
    std::vector<int32_t> hin(N), hout(N);
    chk(hipMemcpy(hin.data(), din, N * 4, hipMemcpyDeviceToHost), "memcpy");
    chk(hipMemcpy(hout.data(), dout, N * 4, hipMemcpyDeviceToHost), "memcpy");
    long bad = 0, cbad = 0;
    for(int i = 0; i < N; i++){ if(hout[i] != expect) bad++; if(hin[i] != ctrl) cbad++; }
    printf("RSLT %s expect=%d got0=%d bad=%ld ctrl_expect=%d ctrl_bad=%ld %s\n",
           name, expect, hout[0], bad, ctrl, cbad, (bad == 0 && cbad == 0) ? "PASS" : "FAIL");
    hipFree(din); hipFree(dout);
  };
  test("k_dotc", 15, 0x02020202);
  test("k_dotu", 112, 0x03030303);
  test("k_dotp", 12345, 0x05060708);
  printf("ALLDONE\n");
  return 0;
}
'''
open(f"{D}/host3.cpp", "w").write(HOST3)
hb("build host3 + run")
rc, o = run(f"hipcc -O3 -o {D}/host3 {D}/host3.cpp 2>&1; ls -la {D}/host3 2>/dev/null", timeout=600)
out("HOST3-BUILD " + o.strip().replace("\n", " | ")[:250])
if os.path.exists(f"{D}/host3"):
    rc, o = run(f"{D}/host3 {D} 2>&1", timeout=300, env={"HIP_VISIBLE_DEVICES": "0,1,2"})
    for ln in o.splitlines():
        if ln.startswith(("RSLT", "DEVICE", "ALLDONE", "HIPFAIL", "ABORT")):
            out(ln[:230])
    out(f"HOST3-RUN rc={rc}")
else:
    out("RSLT dot4_const NOT_RUN (host3 build failed)")
hb("B2-asmk6 DONE")
out("[done] B2-asmk6")
