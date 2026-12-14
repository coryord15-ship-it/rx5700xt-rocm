#!/usr/bin/env python3
"""HIP goal Phase B4, job recon: env verify (power/control, VRAM baseline,
versions), sysfs clock-poll path check (the B4 sampler fix), b3 artifact
inventory (tensors, lib, x files), rocBLAS install check. Read-only except
the power/control=on setting, which is standing per-job practice.
"""
import os, subprocess, time, glob

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=120, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

hb("B4-recon start: preamble")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
rc, o = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d dev=$dev control=$(cat $d/power/control)\"; fi; done")
out("PWR " + o.strip().replace("\n", " | ")[:300])
rc, o = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[[0-9]\\].*Used'")
out("VRAM " + " | ".join(l.strip() for l in o.splitlines() if "Used" in l)[:250])
rc, o = run("uname -r; /opt/rocm-7.2.4/bin/hipcc --version 2>/dev/null | head -2; cat /opt/rocm-7.2.4/.info/version 2>/dev/null || dpkg -l rocm-core 2>/dev/null | tail -1")
out("ENV " + o.strip().replace("\n", " | ")[:300])

hb("sysfs clock poll path check")
rc, o = run("ls /sys/bus/pci/devices/0000:07:00.0/pp_dpm_sclk 2>/dev/null; cat /sys/bus/pci/devices/0000:07:00.0/pp_dpm_sclk 2>/dev/null; echo ---; ls /sys/class/drm/ 2>/dev/null")
out("SYSFS1 " + o.strip().replace("\n", " | ")[:400])
# timed poll test: 20 reads, measure wall time
t0 = time.time()
vals = []
for _ in range(20):
    try:
        txt = open("/sys/bus/pci/devices/0000:07:00.0/pp_dpm_sclk").read()
        for ln in txt.splitlines():
            if ln.strip().endswith("*"):
                vals.append(ln.strip())
    except Exception as ex:
        vals.append(f"ERR {ex}")
    time.sleep(0.05)
out(f"SYSFS-POLL 20 reads in {time.time()-t0:.2f}s sample={vals[:2]}")

hb("b3 artifact inventory")
rc, o = run(f"ls -la {HOME}/hip-kernel/b3/ | head -40; echo ---; ls -la {HOME}/rocblas-gfx1010-install/lib/librocblas* 2>/dev/null | head -3; ls {HOME}/hip-kernel/b2gemv/ {HOME}/hip-kernel/b2gemm/ 2>/dev/null")
out("B3DIR " + o.strip().replace("\n", " | ")[:1200])
hb("B4-recon DONE")
out("[done] B4-recon")
