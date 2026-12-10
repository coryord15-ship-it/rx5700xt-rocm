import subprocess, json, time, os

HOME = "/home/cory"
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "L0-L4", "label": "L0-L4 monitors/HIP-isolation/torch-partial/Tensile+custom GEMM capstone 5,963 GFLOPS", "state": "done"},
    {"id": "L5b", "label": "Watch page v1.4", "state": "done"},
    {"id": "F1-F19", "label": "F-series package refresh (MIT, 0.1.0-draft)", "state": "done"},
    {"id": "T1", "label": "Torch matmul via own GEMM - CLOSED SUCCESS (tests 223-227)", "state": "done"},
    {"id": "L2R", "label": "llama.cpp Linux retry - CLOSED SUCCESS (tests 228-230)", "state": "done"},
    {"id": "Q1", "label": "Q1 Qwen4-35B split-run - Vulkan PASS (test 250), HIP blocked on rocBLAS wall", "state": "done"},
    {"id": "Q2", "label": "Q2 stash pretest - CLOSED SUCCESS (test 249, IPC stash 14.47 GB/s)", "state": "done"},
    {"id": "Q3", "label": "Q3 both cards together - CLOSED SUCCESS (test 265: Vulkan RPC 35B Gen 19.4 t/s)", "state": "done"},
    {"id": "Q4", "label": "Q4 key register in 5700 VRAM - CLOSED (test 267): E2E bad=0, VRAM register 0.0790s vs RAM register 0.0779s per 64 fetches = break-even/slight loss; lookup 24.90us single, batched copy 2.048ms", "state": "done"},
    {"id": "R1", "label": "R1 step1 running: rocBLAS source inventory (arch lists, where gfx1010 was dropped, build plan) - NO compile", "state": "running"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q4 done/test 267 CLOSED, R1 step1 running", flush=True)

def run(cmd, timeout=300, tail=3500):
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
run("uname -r; python3 --version; cat /opt/rocm/.info/version 2>/dev/null; date; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -4", 60)
run("free -m | head -2; df -h / | tail -1; nproc", 60)

RB = "/home/cory/src/rocm-libraries/projects/rocblas"
print("PROGRESS label=clone done=1 total=6 value=rocblas-tree", flush=True)
run("ls /home/cory/src/rocm-libraries/projects/ 2>/dev/null; echo ---; du -sh %s 2>/dev/null; ls %s | head -30; cd /home/cory/src/rocm-libraries && git log --oneline -1" % (RB, RB), 120)

print("PROGRESS label=archlists done=2 total=6 value=gfx1010-in-rocblas-cmake", flush=True)
# Where do arch lists live? grep gfx1030 (a shipped RDNA arch) and gfx1010 across rocblas cmake/build files
run("grep -rn 'gfx1010' %s --include='*.cmake' --include='CMakeLists.txt' --include='*.sh' --include='*.py' 2>/dev/null | head -20; echo ---GFX1010-COUNT---; grep -rl 'gfx1010' %s 2>/dev/null | wc -l" % (RB, RB), 180)
run("grep -rn 'gfx1030' %s/CMakeLists.txt %s/library/CMakeLists.txt %s/cmake/*.cmake 2>/dev/null | head -25" % (RB, RB, RB), 120)

print("PROGRESS label=targets done=3 total=6 value=AMDGPU_TARGETS-handling", flush=True)
run("grep -rn 'AMDGPU_TARGETS\\|GPU_TARGETS\\|Tensile_ARCHITECTURE\\|gfx101\\|navi10\\|navi21' %s/CMakeLists.txt %s/library/CMakeLists.txt %s/cmake/*.cmake 2>/dev/null | head -40" % (RB, RB, RB), 120, tail=4500)

print("PROGRESS label=tensile done=4 total=6 value=tensile-logic-selection", flush=True)
run("ls %s/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/ 2>/dev/null; echo ---; grep -rn 'TensileCreateLibrary\\|SEPARATE_ARCHITECTURES\\|Tensile_LOGIC' %s/library/CMakeLists.txt %s/CMakeLists.txt 2>/dev/null | head -20" % (RB, RB, RB), 120)

print("PROGRESS label=fatbin done=5 total=6 value=internal-kernel-sources", flush=True)
# The fatbin wall: rocBLAS launches internal kernels compiled per-arch. Find where internal .hip/.cpp kernel sources are compiled and which arch variable drives them.
run("grep -rn 'offload-arch\\|AMDGPU_TARGETS\\|GPU_TARGETS' %s/library/src/CMakeLists.txt %s/library/src/*/CMakeLists.txt 2>/dev/null | head -20; echo ---SRCSIZE---; find %s/library/src -name '*.hip' -o -name '*.cpp' 2>/dev/null | wc -l; du -sh %s/library/src 2>/dev/null" % (RB, RB, RB, RB), 120)
run("sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", 60)

print("PROGRESS label=done done=6 total=6 value=step1-complete", flush=True)
print("R1S1 RESULTS " + json.dumps({"inventory": "see grep output above"}), flush=True)
print("VERDICT R1-STEP1: inventory only - arch lists / gfx1010 drop points / Tensile selection / internal-kernel build wiring printed above; NO compile attempted.", flush=True)
