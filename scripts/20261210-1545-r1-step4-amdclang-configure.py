import subprocess, json, time, os

HOME = "/home/cory"
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1-step3", "label": "R1 step3 DONE (test 270): step2 configure used plain /usr/bin/c++ (g++), not amdclang++ - target-id test failure is a configure-invocation defect", "state": "done"},
    {"id": "R1", "label": "R1 step4 running: real gfx1010 device-code compile proof + fresh configure with amdclang/amdclang++ (side prefix, GPU_TARGETS=gfx1010, NO compile of rocBLAS)", "state": "running"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: R1 step3 done/test 270, R1 step4 running", flush=True)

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
run("uname -r; python3 --version; cat /opt/rocm/.info/version 2>/dev/null; /opt/rocm/bin/amdclang++ --version | head -2; date", 60)

print("PROGRESS label=devicecode done=1 total=5 value=real-gfx1010-device-compile", flush=True)
# Real device code (a __global__ kernel), not a host-only TU: offload-arch must actually be used.
run("mkdir -p ~/r1s4 && cd ~/r1s4 && printf '#include <hip/hip_runtime.h>\\n__global__ void k(float* x){ x[threadIdx.x] = 1.0f; }\\nint main(){ return 0; }\\n' > kern.hip.cpp && /opt/rocm/bin/hipcc --offload-arch=gfx1010 -c kern.hip.cpp -o kern_hipcc.o 2>&1 | head -5; echo HIPCC_RC=${PIPESTATUS[0]}; /opt/rocm/bin/amdclang++ -x hip --offload-arch=gfx1010 -c kern.hip.cpp -o kern_amd.o 2>&1 | head -5; echo AMDCLANG_RC=${PIPESTATUS[0]}; ls -la kern_*.o 2>/dev/null; /opt/rocm/lib/llvm/bin/llvm-objdump --offloading kern_hipcc.o 2>/dev/null | grep -c gfx1010; /opt/rocm/lib/llvm/bin/llvm-objdump --offloading kern_amd.o 2>/dev/null | grep -c gfx1010", 300)

RB = "/home/cory/src/rocm-libraries/projects/rocblas"
print("PROGRESS label=configure done=2 total=5 value=amdclang-configure-probe", flush=True)
run("rm -rf ~/rocblas-gfx1010-build2 && mkdir -p ~/rocblas-gfx1010-build2 && cd ~/rocblas-gfx1010-build2 && timeout 900 cmake %s -DCMAKE_INSTALL_PREFIX=$HOME/rocblas-gfx1010-install -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=/opt/rocm/bin/amdclang -DCMAKE_CXX_COMPILER=/opt/rocm/bin/amdclang++ -DGPU_TARGETS=gfx1010 -DBUILD_CLIENTS_TESTS=OFF -DBUILD_CLIENTS_BENCHMARKS=OFF -DBUILD_CLIENTS_SAMPLES=OFF > ~/r1-configure2.log 2>&1; echo CMAKE_RC=$?; grep -E 'COMPILER_HAS_TARGET_ID|GPU_TARGETS|Tensile_ARCHITECTURE|gfx1010|FATAL|CMake Error|Configuring done|Generating done' ~/r1-configure2.log | head -30" % RB, 1000, tail=3500)

print("PROGRESS label=cache done=3 total=5 value=cache-and-tensile-check", flush=True)
run("grep -E 'CMAKE_CXX_COMPILER:|CMAKE_C_COMPILER:|COMPILER_HAS_TARGET_ID_gfx1010' ~/rocblas-gfx1010-build2/CMakeCache.txt 2>/dev/null; grep -E 'Tensile_ARCHITECTURE|ROCBLAS_TENSILE' ~/rocblas-gfx1010-build2/CMakeCache.txt 2>/dev/null | head -5; tail -5 ~/r1-configure2.log", 60)

print("PROGRESS label=dmesg done=4 total=5 value=dmesg-check", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", 60)

print("PROGRESS label=done done=5 total=5 value=step4-complete", flush=True)
print("R1S4 RESULTS " + json.dumps({"device_compile": "see HIPCC_RC/AMDCLANG_RC + objdump gfx1010 counts above", "configure": "see CMAKE_RC + greps above"}), flush=True)
print("VERDICT R1-STEP4: device-code compile proof + amdclang configure probe printed; NO rocBLAS compile, NO install.", flush=True)
