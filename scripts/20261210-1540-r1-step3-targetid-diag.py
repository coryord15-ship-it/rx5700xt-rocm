import subprocess, json, time, os

HOME = "/home/cory"
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1-step2", "label": "R1 step2 DONE (test 269): skiplist=gfx1250-strict;gfx1251 only (gfx1010 NOT skiplisted); configure CMAKE_RC=1 COMPILER_HAS_TARGET_ID_gfx1010 Failed", "state": "done"},
    {"id": "R1", "label": "R1 step3 running: compiler target-id diagnosis (toolchain-options + CMake logs + manual amdclang++/hipcc gfx1010 tests, NO build)", "state": "running"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: R1 step2 done/test 269, R1 step3 running", flush=True)

def run(cmd, timeout=300, tail=2500):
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
run("uname -r; python3 --version; cat /opt/rocm/.info/version 2>/dev/null; which amdclang++ hipcc clang++ 2>/dev/null; ls /opt/rocm/bin/ | grep -E 'clang|hipcc' | head", 60)

RB = "/home/cory/src/rocm-libraries/projects/rocblas"
print("PROGRESS label=cmake done=1 total=5 value=toolchain-and-cmakelists", flush=True)
run("sed -n '40,90p' %s/cmake/toolchain-options.cmake; echo ---CMAKELISTS---; sed -n '130,175p' %s/CMakeLists.txt" % (RB, RB), 60, tail=3500)

print("PROGRESS label=logs done=2 total=5 value=cmake-test-logs", flush=True)
run("grep -A 30 'COMPILER_HAS_TARGET_ID_gfx1010' ~/rocblas-gfx1010-build/CMakeFiles/CMakeError.log 2>/dev/null | head -50; echo ---OUTLOG---; grep -B2 -A 20 'gfx1010' ~/rocblas-gfx1010-build/CMakeFiles/CMakeOutput.log 2>/dev/null | head -40; echo ---CONFLOG---; grep -B3 -A8 'TARGET_ID' ~/r1-configure.log | head -40", 60, tail=3500)

print("PROGRESS label=manual done=3 total=5 value=manual-compiler-tests", flush=True)
run("cd /tmp && printf 'int main(){return 0;}\\n' > tid.c && for A in gfx1010 'gfx1010:xnack-' 'gfx1010:xnack+'; do /opt/rocm/bin/amdclang++ --offload-arch=$A -c tid.c -o tid.o 2>&1 | head -3; echo \"amdclang++ $A rc=$?\"; done; /opt/rocm/bin/hipcc --offload-arch=gfx1010 -c tid.c -o tid.o 2>&1 | head -3; echo hipcc-done; /opt/rocm/bin/amdclang++ --print-targets 2>&1 | head -5", 180, tail=2500)

print("PROGRESS label=cache done=4 total=5 value=cache-compiler-vars", flush=True)
run("grep -E 'CMAKE_CXX_COMPILER:|CMAKE_HIP|ROCM_PATH|HIP_PATH|COMPILER_HAS' ~/rocblas-gfx1010-build/CMakeCache.txt 2>/dev/null | head -20; sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", 60)

print("PROGRESS label=done done=5 total=5 value=step3-complete", flush=True)
print("R1S3 RESULTS " + json.dumps({"diag": "see sections above"}), flush=True)
print("VERDICT R1-STEP3: target-id diagnosis printed; NO build, NO install.", flush=True)
