#!/usr/bin/env python3
"""HIP goal Phase B5, job libfix (item 1): lib path-selection fix.
libb8x2_b5 = B4's libb8x2_b4 source + ONE routing change: thin-M cells
(M <= 256, N > 1) route to the B1 GEMM (gemm_b8x2_q81) instead of the
tiled GEMM / SDWA dispatch. Basis (B4, kernel-side, same job): at k17
{256,2048,256} b1_gemm 2,566 GFLOPS vs tiled_bm 704 (3.6x) vs asm SDWA
2,030 vs carrier 1,443-1,463. The tiled kernel's 128x128 tiling makes a
2x2 block grid at M=256 and starves the card. This supersedes B4's SDWA
dispatch at its only cell (256,256): the SDWA code stays in the source
but the thin-M branch takes precedence; b8x2_sdwa_hits must stay 0 and
the new b8x2_b1_hits counter must fire at the thin-M cells.
Grade: all 12 cells (4 layer-17 tensors x N in {1,64,256}) vs the FP64
kernel anchor (numpy, from the packed bytes -- B3/B4 grade.py pattern),
bar rel < 1e-3; DIFF b5-vs-b4 per cell.
Bench: B4 protocol exactly -- alternating bench processes (b4 lib / b5
lib x3 each), hipEvent, per-call work included, median of process
medians; all 12 cells so every unaffected cell is a ~1.00x control.
Clocks: sysfs sampler thread through the whole job. 5700 only,
name-asserted in every harness; HIP_VISIBLE_DEVICES=1 masked view."""
import os, re, statistics, subprocess, threading, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
B3 = f"{HOME}/hip-kernel/b3"
B4 = f"{HOME}/hip-kernel/b4op"
D = f"{HOME}/hip-kernel/b5"
RB = f"{HOME}/rocblas-gfx1010-install"
HSACO = f"{HOME}/hip-kernel/b4sdwa2/k_sdwagemm.hsaco"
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

hb("B5-libfix start: preamble")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
rc, o = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d dev=$dev control=$(cat $d/power/control)\"; fi; done")
out("PWR " + o.strip().replace("\n", " | ")[:300])
rc, o = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[[0-9]\\].*Used'")
out("VRAM " + " | ".join(l.strip() for l in o.splitlines() if "Used" in l)[:250])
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
        time.sleep(0.1)
th = threading.Thread(target=sampler, daemon=True); th.start()

# ---------------- patch the lib source ----------------
hb("patch lib source (thin-M routing)")
src = open(f"{B4}/b8x2_lib_b4.cpp").read()
def patch(old, new, tag):
    global src
    n = src.count(old)
    if n != 1:
        out(f"PATCHFAIL {tag}: pattern found {n} times (need exactly 1)")
        raise SystemExit(7)
    src = src.replace(old, new)
    out(f"PATCH OK {tag}")
patch('extern "C" int b8x2_sdwa_hits(){ return g_sdwa_hits; }',
      'extern "C" int b8x2_sdwa_hits(){ return g_sdwa_hits; }\n'
      'static int g_b1_hits = 0;\n'
      'extern "C" int b8x2_b1_hits(){ return g_b1_hits; }', "counter")
patch('  const bool sdwa_cell = (N == 256 && M == 256);\n  if(sdwa_cell){',
      '  const bool sdwa_cell = (N == 256 && M == 256);\n'
      '  const bool thin_m = (M <= 256) && (N > 1);  // B5: thin-M -> B1 GEMM (B4 finding: b1 2,566 vs tiled 704 GFLOPS at k17); supersedes the SDWA dispatch at (256,256), which b1 also beat kernel-side (2,566 vs 2,030)\n'
      '  if(sdwa_cell && !thin_m){', "quantize-branch")
patch('  if(sdwa_cell && sdwa_ensure_module() == 0){',
      '  if(sdwa_cell && !thin_m && sdwa_ensure_module() == 0){', "dispatch-guard")
patch('  } else if(N == 1){\n    if(M % 8 != 0) return 22;',
      '  } else if(thin_m){\n'
      '    dim3 blk(16, 16), grd((N + 15) / 16, (M + 15) / 16);\n'
      '    gemm_b8x2_q81<<<grd, blk>>>(W, Xq, C, M, K, N);\n'
      '    g_b1_hits++;\n'
      '  } else if(N == 1){\n    if(M % 8 != 0) return 22;', "thin-m-branch")
open(f"{D}/b8x2_lib_b5.cpp", "w").write(src)
out(f"LIBSRC b8x2_lib_b5.cpp {len(src)} bytes (b4 source {len(open(f'{B4}/b8x2_lib_b4.cpp').read())} bytes)")
rc, o = run(f"cp {B4}/sdwa_ok.h {D}/sdwa_ok.h && ls -la {D}/sdwa_ok.h")
out("SDWA_HDR " + o.strip().replace("\n", " | ")[:200])

# ---------------- build lib + harnesses ----------------
LIBFLAGS = f"-I{D} -I/opt/rocm-7.2.4/include -L/opt/rocm-7.2.4/lib -lhipblas -L{RB}/lib -lrocblas -Wl,-rpath,{RB}/lib -Wl,-rpath,/opt/rocm-7.2.4/lib"
rc, o = run(f"hipcc -O3 -shared -fPIC --offload-arch=gfx1010 --offload-arch=gfx1201 -o {D}/libb8x2_b5.so {D}/b8x2_lib_b5.cpp {LIBFLAGS} > {D}/cc_libb5.log 2>&1; echo rc=$?; grep -E 'error' {D}/cc_libb5.log | head -5; ls -la {D}/libb8x2_b5.so 2>/dev/null; nm -D {D}/libb8x2_b5.so 2>/dev/null | grep -E 'b8x2_b1_hits|b8x2_linear|carrier_linear'", timeout=900)
out("LIBBUILD " + o.strip().replace("\n", " | ")[:600])
if not os.path.exists(f"{D}/libb8x2_b5.so"):
    out("RSLT libfix NOT_RUN (lib build failed)")
    CLK_STOP.set(); raise SystemExit(0)

gsrc = open(f"{B4}/gradeop.cpp").read()
gsrc = gsrc.replace('extern "C" int b8x2_sdwa_hits() __attribute__((weak));',
                    'extern "C" int b8x2_sdwa_hits() __attribute__((weak));\nextern "C" int b8x2_b1_hits() __attribute__((weak));')
gsrc = gsrc.replace('printf("GRADEOUT %s N=%d rc=%d hits=%d\\n", t.tag, N, rc2, b8x2_sdwa_hits ? b8x2_sdwa_hits() : -1);',
                    'printf("GRADEOUT %s N=%d rc=%d hits=%d b1hits=%d\\n", t.tag, N, rc2, b8x2_sdwa_hits ? b8x2_sdwa_hits() : -1, b8x2_b1_hits ? b8x2_b1_hits() : -1);')
assert "b8x2_b1_hits" in gsrc
open(f"{D}/gradeop5.cpp", "w").write(gsrc)
rc, o = run(f"hipcc -O3 --offload-arch=gfx1010 --offload-arch=gfx1201 -o {D}/gradeop_b5 {D}/gradeop5.cpp -L{D} -lb8x2_b5 -Wl,-rpath,{D} -Wl,-rpath,{RB}/lib -Wl,-rpath,/opt/rocm-7.2.4/lib > {D}/cc_gb5.log 2>&1; echo rc=$?; grep -E 'error' {D}/cc_gb5.log | head -4; ls {D}/gradeop_b5 2>/dev/null", timeout=900)
out("GRADEBUILD " + o.strip().replace("\n", " | ")[:400])

bsrc = open(f"{B4}/bench4.cpp").read()
bsrc = bsrc.replace('extern "C" int b8x2_sdwa_hits() __attribute__((weak));',
                    'extern "C" int b8x2_sdwa_hits() __attribute__((weak));\nextern "C" int b8x2_b1_hits() __attribute__((weak));')
bsrc = bsrc.replace('printf("SDWAHITS %d\\n", b8x2_sdwa_hits ? b8x2_sdwa_hits() : -1);',
                    'printf("SDWAHITS %d\\n", b8x2_sdwa_hits ? b8x2_sdwa_hits() : -1);\n  printf("B1HITS %d\\n", b8x2_b1_hits ? b8x2_b1_hits() : -1);')
assert "B1HITS" in bsrc
open(f"{D}/bench5.cpp", "w").write(bsrc)
rc, o = run(f"hipcc -O3 --offload-arch=gfx1010 --offload-arch=gfx1201 -o {D}/bench_b5 {D}/bench5.cpp -L{D} -lb8x2_b5 -Wl,-rpath,{D} -Wl,-rpath,{RB}/lib -Wl,-rpath,/opt/rocm-7.2.4/lib > {D}/cc_bb5.log 2>&1; echo rc=$?; grep -E 'error' {D}/cc_bb5.log | head -4; ls {D}/bench_b5 2>/dev/null", timeout=900)
out("BENCHBUILD " + o.strip().replace("\n", " | ")[:400])

# ---------------- grade ----------------
hb("grade b5 lib at all 12 cells")
rc, o = run(f"{D}/gradeop_b5 {B3} {D} b5 2>&1", timeout=1200, env={"HIP_VISIBLE_DEVICES": "1", "B8X2_SDWA_HSACO": HSACO})
for ln in o.splitlines():
    if ln.startswith(("DEVICE", "GRADEOUT", "ABORT", "HIP ERR", "READFAIL", "ALLDONE")):
        out(ln[:230])
NPY = '''
import numpy as np
B = "/home/user/hip-kernel/b3"; O5 = "/home/user/hip-kernel/b5"; O4 = "/home/user/hip-kernel/b4op"
TAGS = {"q17": (2048, 2048), "k17": (256, 2048), "gate17": (11008, 2048), "down17": (2048, 11008)}
def q81_deq(x):
    N, K = x.shape; nb = K // 32
    xb = x.reshape(N, nb, 32)
    mx = np.abs(xb).max(axis=2)
    d = (mx / 127.0).astype(np.float16).astype(np.float64)
    dd = np.where(d == 0, 1.0, d)
    codes = np.rint(xb / dd[:, :, None]); codes = np.clip(codes, -127, 127)
    return (codes * d[:, :, None]).reshape(N, K)
for tag, (M, K) in TAGS.items():
    Wdeq = np.load(f"{B}/{tag}.deq.f32.npy").astype(np.float64)
    for N in (1, 64, 256):
        X = np.fromfile(f"{B}/{tag}_x{N}.bin", dtype=np.float32).reshape(N, K).astype(np.float64)
        anch = (Wdeq @ q81_deq(X).T).T.copy()
        cmax = np.abs(anch).max()
        Y5 = np.fromfile(f"{O5}/{tag}_y{N}_b5.bin", dtype=np.float32).reshape(N, M).astype(np.float64)
        rel = np.abs(Y5 - anch).max() / cmax
        print(f"GRADE {tag} N={N} b5 rel={rel:.3e} {'PASS' if rel < 1e-3 else 'FAIL'}")
        Y4 = np.fromfile(f"{O4}/{tag}_y{N}_b4.bin", dtype=np.float32).astype(np.float64)
        print(f"DIFF {tag} N={N} b5-vs-b4 maxabs={np.abs(Y5-Y4).max():.3e}")
'''
open(f"{D}/grade5.py", "w").write(NPY)
rc, o = run(f"/usr/bin/python3 {D}/grade5.py 2>&1", timeout=1200)
for ln in o.splitlines():
    if ln.startswith(("GRADE", "DIFF")):
        out(ln[:230])
out(f"NPYGRADE rc={rc} tail={o.strip()[-150:]}")

# ---------------- bench A/B (B4 protocol, all 12 cells) ----------------
hb("bench A/B b4-vs-b5, all 12 cells")
TAGS = {"q17": (2048, 2048), "k17": (256, 2048), "gate17": (11008, 2048), "down17": (2048, 11008)}
BENCH = {"b4": f"{B4}/bench_b4", "b5": f"{D}/bench_b5"}
for tag, (M, K) in TAGS.items():
    for N in (1, 64, 256):
        res, hits = {}, {}
        for rep in range(3):
            for sfx in ("b4", "b5"):
                rc, o = run(f"{BENCH[sfx]} {B3}/{tag}.b8x2.bin {B3}/{tag}.wf16.bin {B3}/{tag}_x{N}.bin {M} {K} {N} 2>&1",
                            timeout=900, env={"HIP_VISIBLE_DEVICES": "1", "B8X2_SDWA_HSACO": HSACO})
                for ln in o.splitlines():
                    if ln.startswith("BENCH"):
                        mm = re.search(r"ours_ms=([0-9.]+)", ln)
                        if mm: res.setdefault(sfx, []).append(float(mm.group(1)))
                    if ln.startswith(("SDWAHITS", "B1HITS")):
                        hits[(sfx, ln.split()[0])] = ln.strip()
                    if ln.startswith(("RSLT", "HIP ERR", "ABORT")):
                        out(f"BENCHWARN {tag} N={N} {sfx} " + ln[:180])
        if "b4" in res and "b5" in res:
            m4, m5 = statistics.median(res["b4"]), statistics.median(res["b5"])
            out(f"AB {tag} N={N} ours_b4_ms={m4:.4f} ours_b5_ms={m5:.4f} ratio_b5_vs_b4={m4/m5:.3f} "
                f"b5_sdwa={hits.get(('b5','SDWAHITS'),'?')} b5_b1={hits.get(('b5','B1HITS'),'?')}")
        else:
            out(f"AB {tag} N={N} INCOMPLETE res={ {k: len(v) for k, v in res.items()} }")
        hb(f"bench {tag} N={N} done")

CLK_STOP.set(); th.join(timeout=5)
if CLK:
    cs = sorted(CLK)
    n2000 = sum(1 for v in CLK if v >= 2000)
    out(f"CLKLOAD 5700 sclk (sysfs active level) whole job: n={len(cs)} min={cs[0]} median={cs[len(cs)//2]} max={cs[-1]} MHz frac>=2000MHz={n2000/len(CLK):.2f}")
else:
    out("CLKLOAD NO SAMPLES CAPTURED")
hb("B5-libfix DONE")
out("[done] B5-libfix")
