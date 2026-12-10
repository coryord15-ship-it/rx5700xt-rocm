import subprocess, json, time, os

HOME = "/home/cory"
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1-step11", "label": "R1 step11 DONE (test 278): smoke fill/call/reference all correct-looking; defect must be in unread lines 1-25 or vs general source", "state": "done"},
    {"id": "R1", "label": "R1 step12 running: smoke lines 1-30 + FULL general + diag sources numbered, setup grep", "state": "running"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: R1 step11 done/test 278, R1 step12 running", flush=True)

def run(cmd, timeout=300, tail=7000):
    print("$ " + cmd, flush=True)
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        out = (p.stdout + p.stderr).strip()
        print(out[-tail:] if out else "(no output)", flush=True)
        print("rc=%d" % p.returncode, flush=True)
        return p.returncode, out
    except subprocess.TimeoutExpired:
        print("TIMEOUT after %ds" % timeout, flush=True)
        return -99, ""

print("PROGRESS label=env done=0 total=5 value=header", flush=True)
run("uname -r; python3 --version; cat /opt/rocm/.info/version 2>/dev/null; date", 120)

print("PROGRESS label=setupgrep done=1 total=5 value=smoke-setup-grep", flush=True)
run("grep -n 'hipMalloc\\|hipMemcpy\\|SetDevice\\|rocblas_create\\|rocblas_set\\|malloc\\|const int M\\|int M=' ~/r1_rb_smoke.cpp", 120)

print("PROGRESS label=smokehead done=2 total=5 value=smoke-lines-1-30", flush=True)
run("cat -n ~/r1_rb_smoke.cpp | sed -n '1,30p'", 120)

print("PROGRESS label=general done=3 total=5 value=general-full", flush=True)
run("cat -n ~/r1_general.cpp", 120)

print("PROGRESS label=diag done=4 total=5 value=diag-full", flush=True)
run("cat -n ~/r1_diag.cpp", 120)

print("PROGRESS label=dmesg done=5 total=5 value=dmesg-check", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", 120)
print("VERDICT R1-STEP12: smoke head + general + diag sources printed above; diff setup/fill/call/reference to name the smoke defect.", flush=True)
