#!/usr/bin/env python3
"""HIP goal Phase B4, job gemvclk: clock-series top-up for the B4 GEMV bench.
Re-runs the B4 GEMV harness binary 6x back-to-back under the sysfs sclk
sampler (0.1 s cadence, whole job) so the GEMV perf record carries a solid
under-load clock series, and aggregates the per-variant bench medians
across runs as a second interleaved data set.
"""
import os, subprocess, threading, time, re, statistics

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
D = f"{HOME}/hip-kernel/b4gemv"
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

hb("B4-gemvclk start: preamble")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
rc, o = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d dev=$dev control=$(cat $d/power/control)\"; fi; done")
out("PWR " + o.strip().replace("\n", " | ")[:300])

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

times = {}
grades = []
for i in range(6):
    hb(f"bench binary run {i+1}/6")
    rc, o = run(f"{D}/b8x2_gemv_b4 2>&1", timeout=1200, env={"HIP_VISIBLE_DEVICES": "0,1,2"})
    for ln in o.splitlines():
        if ln.startswith("RSLT time"):
            parts = ln.split()
            tag = parts[2]
            gbs = float([p for p in parts if p.startswith("GBs=")][0][4:])
            times.setdefault(tag, []).append(gbs)
        if ln.startswith("RSLT grade"):
            grades.append(ln.strip())
    out(f"RUN{i+1} rc={rc}")
CLK_STOP.set(); th.join(timeout=5)
for tag, vs in sorted(times.items()):
    out(f"AGG {tag}: runs={len(vs)} median_GBs={statistics.median(vs):.1f} min={min(vs):.1f} max={max(vs):.1f}")
out("GRADESAMPLE " + (grades[0] if grades else "none"))
if CLK:
    cs = sorted(CLK)
    n2000 = sum(1 for v in CLK if v >= 2000)
    out(f"CLKLOAD 5700 sclk (sysfs active level) across 6 bench runs: n={len(cs)} min={cs[0]} median={cs[len(cs)//2]} max={cs[-1]} MHz frac>=2000MHz={n2000/len(CLK):.2f}")
else:
    out("CLKLOAD NO SAMPLES CAPTURED")
hb("B4-gemvclk DONE")
out("[done] B4-gemvclk")
