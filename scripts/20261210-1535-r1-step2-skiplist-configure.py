import subprocess, json, time, os

HOME = "/home/cory"
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1-step1", "label": "R1 step1 rocBLAS inventory DONE (test 268): gfx1010 IS in TARGET_LISTs; Tensile_ARCHITECTURE = GPU_TARGETS minus ROCBLAS_TENSILE_ARCH_SKIPLIST", "state": "done"},
    {"id": "R1", "label": "R1 step2 running: skiplist contents + rocBLAS Logic dirs + adapted-logic location + side-prefix configure probe GPU_TARGETS=gfx1010 (NO compile)", "state": "running"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: R1 step1 done/test 268, R1 step2 running", flush=True)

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
run("uname -r; python3 --version; cat /opt/rocm/.info/version 2>/dev/null; date", 60)

RB = "/home/cory/src/rocm-libraries/projects/rocblas"
print("PROGRESS label=skiplist done=1 total=5 value=tensile-arch-skiplist", flush=True)
run("cat %s/cmake/tensile-arch-skiplist.cmake; echo ---BUILDOPTS---; sed -n '85,110p' %s/cmake/build-options.cmake" % (RB, RB), 120, tail=4500)

print("PROGRESS label=logic done=2 total=5 value=rocblas-logic-dirs", flush=True)
run("find %s/library -type d -name Logic 2>/dev/null | head; echo ---; find %s/library -type d -name 'asm_full' 2>/dev/null | head; echo ---NAVI---; find %s/library -type d -name 'navi*' 2>/dev/null | head -20" % (RB, RB, RB), 120)

print("PROGRESS label=adapted done=3 total=5 value=our-adapted-logic-location", flush=True)
run("ls -d ~/tensile-gfx1010-trial ~/tensile-gfx1010-trial/logic ~/tensile-gfx1010-trial/out-msgpack ~/tensile-gfx1010-trial/out-msgpack/library/gfx1010 2>/dev/null; ls ~/tensile-gfx1010-trial/logic/ 2>/dev/null | head; ls ~/tensile-gfx1010-trial/out-msgpack/library/gfx1010/ 2>/dev/null | head", 60)

print("PROGRESS label=configure done=4 total=5 value=side-prefix-configure-probe", flush=True)
# Configure ONLY, side prefix, GPU_TARGETS=gfx1010. Capture whether Tensile_ARCHITECTURE keeps or skips gfx1010.
run("rm -rf ~/rocblas-gfx1010-build && mkdir -p ~/rocblas-gfx1010-build && cd ~/rocblas-gfx1010-build && timeout 600 cmake %s -DCMAKE_INSTALL_PREFIX=$HOME/rocblas-gfx1010-install -DCMAKE_BUILD_TYPE=Release -DGPU_TARGETS=gfx1010 -DBUILD_CLIENTS_TESTS=OFF -DBUILD_CLIENTS_BENCHMARKS=OFF -DBUILD_CLIENTS_SAMPLES=OFF > ~/r1-configure.log 2>&1; echo CMAKE_RC=$?; grep -E 'GPU_TARGETS|Tensile_ARCHITECTURE|Tensile|gfx1010|FATAL|Error' ~/r1-configure.log | head -30" % RB, 700, tail=3500)
run("sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", 60)

print("PROGRESS label=done done=5 total=5 value=step2-complete", flush=True)
print("R1S2 RESULTS " + json.dumps({"configure": "see CMAKE_RC + grep above"}), flush=True)
print("VERDICT R1-STEP2: skiplist + logic dirs + adapted location printed; configure probe only, NO compile.", flush=True)
