import subprocess, json, time, os

HOME = "/home/cory"
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1-step10", "label": "R1 step10 DONE (test 277): fresh smoke still all-wrong; dense general diag EXACT at 4/64/512 - fault is inside the smoke source", "state": "done"},
    {"id": "R1", "label": "R1 step11 running: read full smoke source in slices, diff fill/call/reference vs the passing general diag", "state": "running"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: R1 step10 done/test 277, R1 step11 running", flush=True)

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

print("PROGRESS label=env done=0 total=4 value=header", flush=True)
run("uname -r; python3 --version; cat /opt/rocm/.info/version 2>/dev/null; date; wc -l ~/r1_rb_smoke.cpp ~/r1_general.cpp ~/r1_diag.cpp 2>/dev/null", 120)

print("PROGRESS label=smokesrc done=1 total=4 value=smoke-source-numbered-slices", flush=True)
# tail-safe: numbered source in slices of 25 lines each (each slice well under the tail cap when printed alone is NOT true
# for the agent tail, so print KEY slices last: the fill loops, the sgemm call, and the reference/verify loop)
run("grep -n 'sgemm\\|alpha\\|beta\\|operation\\|lda\\|ldb\\|ldc' ~/r1_rb_smoke.cpp | head -30", 120)
run("grep -n 'for\\|% 13\\|%13\\|% 7\\|%7\\|rand\\|A\\[\\|B\\[\\|C\\[' ~/r1_rb_smoke.cpp | head -40", 120)

print("PROGRESS label=smokefull done=2 total=4 value=smoke-source-lines-30-90", flush=True)
run("sed -n '30,60p' ~/r1_rb_smoke.cpp", 120)
run("sed -n '60,95p' ~/r1_rb_smoke.cpp", 120)

print("PROGRESS label=dmesg done=3 total=4 value=dmesg-check", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", 120)
print("VERDICT R1-STEP11: smoke source lines printed above; compare fill/call/reference against r1_general.cpp (passing).", flush=True)
