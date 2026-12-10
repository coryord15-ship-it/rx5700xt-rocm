import subprocess, json, time, os, re, signal

HOME = "/home/cory"
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1-step5", "label": "R1 step5 DONE (test 272): msgpack installed, device-code gfx1010 compiles pass, amdclang configure reached Configuring done with Tensile_ARCHITECTURE=gfx1010", "state": "done"},
    {"id": "R1", "label": "R1 step6 running: rocBLAS build chunk 1 in rocblas-gfx1010-build2 (make -j8, streamed, 3000 s resumable cap)", "state": "running"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: R1 step5 done/test 272, R1 step6 running", flush=True)

def run(cmd, timeout=300, tail=3000):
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
run("uname -r; python3 --version; cat /opt/rocm/.info/version 2>/dev/null; date; free -m | head -2", 120)

print("PROGRESS label=verifycfg done=1 total=5 value=configure-verify", flush=True)
run("ls -la ~/rocblas-gfx1010-build2/Makefile 2>/dev/null; grep -E 'Configuring done|Generating done|Configuring incomplete' ~/r1-configure3.log | head -5; grep -c 'CMake Error' ~/r1-configure3.log; grep 'CMAKE_RC' ~/r1-configure3.log | head -2; ls ~/rocblas-gfx1010-build2/ | head -20", 120)

print("PROGRESS label=build done=2 total=5 value=rocblas-build-chunk1-streamed", flush=True)
BUILD_DIR = os.path.join(HOME, "rocblas-gfx1010-build2")
LOG = os.path.join(HOME, "r1-build1.log")
CAP = 3000
t0 = time.time()
build_rc = None
timed_out = 0
with open(LOG, "w") as lf:
    proc = subprocess.Popen(["make", "-j8"], cwd=BUILD_DIR, stdout=lf, stderr=subprocess.STDOUT, text=True)
    last_beat = 0
    while True:
        rc = proc.poll()
        el = int(time.time() - t0)
        if el - last_beat >= 30 or rc is not None:
            last_beat = el
            pct = "?"
            try:
                with open(LOG, "rb") as f2:
                    data = f2.read().decode(errors="replace")
                ms = re.findall(r"\[\s*(\d+)%\]", data)
                if ms:
                    pct = ms[-1]
            except Exception:
                pass
            print("PROGRESS label=build done=" + str(el) + " total=" + str(CAP) + " value=make-j8 elapsed-" + str(el) + "s pct=" + str(pct), flush=True)
        if rc is not None:
            build_rc = rc
            break
        if el > CAP:
            timed_out = 1
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except Exception:
                proc.kill()
            build_rc = -99
            break
        time.sleep(5)
print("BUILD_RC=" + str(build_rc) + " TIMED_OUT=" + str(timed_out) + " ELAPSED=" + str(int(time.time() - t0)) + "s", flush=True)
run("tail -15 ~/r1-build1.log; grep -c 'error:' ~/r1-build1.log; grep 'error:' ~/r1-build1.log | head -5", 120)

print("PROGRESS label=inventory done=3 total=5 value=build-inventory", flush=True)
run("find ~/rocblas-gfx1010-build2 -name 'librocblas*' 2>/dev/null | head -5; find ~/rocblas-gfx1010-build2 -name '*.o' | wc -l; du -sh ~/rocblas-gfx1010-build2 2>/dev/null; ls ~/rocblas-gfx1010-build2/library/src/ 2>/dev/null | head -5", 180)

print("PROGRESS label=dmesg done=4 total=5 value=dmesg-and-smi-check", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -12", 120)

print("PROGRESS label=done done=5 total=5 value=step6-complete", flush=True)
print("R1S6 RESULTS " + json.dumps({"build_rc": build_rc, "timed_out": timed_out, "elapsed_s": int(time.time() - t0)}), flush=True)
print("VERDICT R1-STEP6: rocBLAS build chunk 1 printed (BUILD_RC above; -99 = chunk cap hit, build is resumable by re-running make); NO install, NO test yet.", flush=True)
