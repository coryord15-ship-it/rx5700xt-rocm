import subprocess, json, time, os

HOME = "/home/cory"
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1-step4", "label": "R1 step4 DONE (test 271): amdclang configure PASSES gfx1010 target-id test; configure fails only on missing msgpackc-cxx", "state": "done"},
    {"id": "R1", "label": "R1 step5 running: install libmsgpack-cxx-dev, redo device-code compile, re-run amdclang configure (configure ONLY, no rocBLAS compile)", "state": "running"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: R1 step4 done/test 271, R1 step5 running", flush=True)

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

print("PROGRESS label=env done=0 total=6 value=header", flush=True)
run("uname -r; python3 --version; cat /opt/rocm/.info/version 2>/dev/null; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20; date", 120)

print("PROGRESS label=survey done=1 total=6 value=msgpack-survey", flush=True)
run("sed -n '90,115p' /home/cory/src/rocm-libraries/shared/tensile/Source/lib/CMakeLists.txt 2>/dev/null || find /home/cory/rocblas-gfx1010-build2/virtualenv -name CMakeLists.txt -path '*Tensile*' | head -3; apt-cache policy libmsgpack-cxx-dev libmsgpack-dev 2>/dev/null; dpkg -l 2>/dev/null | grep -i msgpack | head -5; find /usr/include /usr/local/include -maxdepth 2 -iname '*msgpack*' 2>/dev/null | head -10", 120)

print("PROGRESS label=install done=2 total=6 value=apt-install-msgpack-cxx", flush=True)
run("sudo -n apt-get install -y libmsgpack-cxx-dev > ~/r1s5-apt.log 2>&1; echo APT_RC=$?; tail -5 ~/r1s5-apt.log; dpkg -l 2>/dev/null | grep -i msgpack | head -5; ls /usr/lib/x86_64-linux-gnu/cmake/ 2>/dev/null | grep -i msgpack; find /usr -name 'msgpackc-cxx*' 2>/dev/null | head -5", 900)

print("PROGRESS label=devicecode done=3 total=6 value=real-gfx1010-device-compile-redo", flush=True)
run("mkdir -p ~/r1s4 && cd ~/r1s4 && printf '#include <hip/hip_runtime.h>\\n__global__ void k(float* x){ x[threadIdx.x] = 1.0f; }\\nint main(){ return 0; }\\n' > kern.hip.cpp && /opt/rocm/bin/hipcc --offload-arch=gfx1010 -c kern.hip.cpp -o kern_hipcc.o > hc.log 2>&1; echo HIPCC_RC=$?; cat hc.log | head -5; /opt/rocm/bin/amdclang++ -x hip --offload-arch=gfx1010 -c kern.hip.cpp -o kern_amd.o > ac.log 2>&1; echo AMDCLANG_RC=$?; cat ac.log | head -5; ls -la kern_*.o 2>/dev/null; /opt/rocm/lib/llvm/bin/llvm-objdump --offloading kern_hipcc.o 2>/dev/null | grep -c gfx1010; /opt/rocm/lib/llvm/bin/llvm-objdump --offloading kern_amd.o 2>/dev/null | grep -c gfx1010", 300)

RB = "/home/cory/src/rocm-libraries/projects/rocblas"
print("PROGRESS label=configure done=4 total=6 value=amdclang-configure-rerun", flush=True)
run("rm -rf ~/rocblas-gfx1010-build2 && mkdir -p ~/rocblas-gfx1010-build2 && cd ~/rocblas-gfx1010-build2 && timeout 900 cmake %s -DCMAKE_INSTALL_PREFIX=$HOME/rocblas-gfx1010-install -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=/opt/rocm/bin/amdclang -DCMAKE_CXX_COMPILER=/opt/rocm/bin/amdclang++ -DGPU_TARGETS=gfx1010 -DBUILD_CLIENTS_TESTS=OFF -DBUILD_CLIENTS_BENCHMARKS=OFF -DBUILD_CLIENTS_SAMPLES=OFF > ~/r1-configure3.log 2>&1; echo CMAKE_RC=$?; grep -E 'COMPILER_HAS_TARGET_ID|Tensile_ARCHITECTURE|gfx1010|FATAL|CMake Error|Configuring done|Generating done|msgpack' ~/r1-configure3.log | head -30" % RB, 1000, tail=3500)

print("PROGRESS label=dmesg done=5 total=6 value=dmesg-and-smi-check", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", 120)

print("PROGRESS label=done done=6 total=6 value=step5-complete", flush=True)
print("R1S5 RESULTS " + json.dumps({"apt": "see APT_RC + dpkg lines above", "device_compile": "see HIPCC_RC/AMDCLANG_RC + objdump counts above", "configure": "see CMAKE_RC + greps above"}), flush=True)
print("VERDICT R1-STEP5: msgpack fix attempt + device-code redo + amdclang configure re-run printed; NO rocBLAS compile, NO install.", flush=True)
