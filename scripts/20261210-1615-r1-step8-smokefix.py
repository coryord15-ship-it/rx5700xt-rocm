import subprocess, json, time, os

HOME = "/home/cory"
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1-step7", "label": "R1 step7 DONE (test 274): install RC=0, 112 gfx1010 Tensile files in side prefix; smoke compile void on feeder PIPESTATUS/sh defect", "state": "done"},
    {"id": "R1", "label": "R1 step8 running: sh-compatible smoke compile (log to file, no PIPESTATUS) + rb_smoke SGEMM vs NEW library under HVD=1 + stock control arm", "state": "running"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: R1 step7 done/test 274, R1 step8 running", flush=True)

def run(cmd, timeout=300, tail=3000, env=None):
    print("$ " + cmd, flush=True)
    e = dict(os.environ)
    if env:
        e.update(env)
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        out = (p.stdout + p.stderr).strip()
        print(out[-tail:] if out else "(no output)", flush=True)
        print("rc=%d" % p.returncode, flush=True)
        return p.returncode, out
    except subprocess.TimeoutExpired:
        print("TIMEOUT after %ds" % timeout, flush=True)
        return -99, ""

print("PROGRESS label=env done=0 total=5 value=header", flush=True)
run("uname -r; python3 --version; cat /opt/rocm/.info/version 2>/dev/null; date; free -m | head -2; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -6", 120)

print("PROGRESS label=compile done=1 total=5 value=smoke-compile-no-pipestatus", flush=True)
# step7 defect fix: NO pipe into head, NO ${PIPESTATUS}; full log to file, rc from $? directly in sh
crc, cout = run("cd ~ && /opt/rocm/bin/hipcc -O2 -o ~/r1_rb_smoke ~/r1_rb_smoke.cpp -I$HOME/rocblas-gfx1010-install/include -L$HOME/rocblas-gfx1010-install/lib -L/opt/rocm/lib -lrocblas -lamdhip64 > ~/r1-smoke-compile.log 2>&1; echo COMPILE_RC=$?; tail -15 ~/r1-smoke-compile.log; ls -la ~/r1_rb_smoke 2>/dev/null; echo SRC_BYTES=$(wc -c < ~/r1_rb_smoke.cpp)", 600)

print("PROGRESS label=armA done=2 total=5 value=sgemm-new-lib-hvd1", flush=True)
arc, aout = run("timeout 300 ~/r1_rb_smoke > ~/r1-armA.log 2>&1; echo ARMA_RC=$?; cat ~/r1-armA.log", 360, env={"HIP_VISIBLE_DEVICES": "1", "LD_LIBRARY_PATH": HOME + "/rocblas-gfx1010-install/lib:/opt/rocm/lib"})

print("PROGRESS label=armB done=3 total=5 value=sgemm-stock-control", flush=True)
brc, bout = run("timeout 300 ~/r1_rb_smoke > ~/r1-armB.log 2>&1; echo ARMB_RC=$?; cat ~/r1-armB.log", 360, env={"HIP_VISIBLE_DEVICES": "1", "LD_LIBRARY_PATH": "/opt/rocm/lib"})

print("PROGRESS label=dmesg done=4 total=5 value=dmesg-and-smi-check", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -6", 120)

def grab(out, key):
    import re
    m = re.findall(key + r"=([0-9.]+)", out)
    return float(m[-1]) if m else -1

def grab_rc(out, key):
    import re
    m = re.findall(key + r"=(-?[0-9]+)", out)
    return int(m[-1]) if m else -999

print("R1S8 RESULTS " + json.dumps({"compile_rc": grab_rc(cout, "COMPILE_RC"), "armA_rc": grab_rc(aout, "ARMA_RC"), "armA_maxerr": grab(aout, "maxerr"), "armA_bad": grab(aout, "bad"), "armA_gflops": grab(aout, "GFLOPS"), "armB_rc": grab_rc(bout, "ARMB_RC")}), flush=True)
print("VERDICT R1-STEP8: smoke arms printed above (armA = from-source rocBLAS on gfx1010 under HVD=1; armB = stock control, expected missing-.dat abort rc=134).", flush=True)
