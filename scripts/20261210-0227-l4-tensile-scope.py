import json, os, subprocess

HOME = os.path.expanduser("~")

def run(cmd, timeout=120, env=None):
    print("$", cmd, flush=True)
    e = dict(os.environ); e.update(env or {})
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        out = (r.stdout + r.stderr).strip()
        print(out[-3500:] if out else "(no output)", flush=True)
        print(f"rc={r.returncode}", flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {timeout}s (HANG verdict for this step; job continues)", flush=True)
        return -999, ""

print("PROGRESS label=queue done=0 total=1 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 02:27 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: canary segfault x2 (tests 91/92); HIP launch fault isolated: gfx1201 co-visible poisons gfx1010 launch (test 97); workaround HVD=1 proven on hand kernels + custom GEMM (test 99)"},
  {"name": "L2-diag7 rocBLAS inventory + hand-written HIP SGEMM", "status": "done", "note": "test 99: custom SGEMM on gfx1010 under HVD=1 verified, 510.8 GFLOPS naive 512^3; rocBLAS ships NO gfx1010 and NO gfx1036 Tensile files; rocBLAS on iGPU also aborts rc=134"},
  {"name": "L4-step1 Tensile generation scoping (gfx1010 only)", "status": "running", "note": "inventory rocm-libraries clone, Tensile tooling + logic files; NO generation yet - scope first per test-first"},
  {"name": "L1 probe 3: torch source build gfx1010", "status": "queued", "note": "behind L4 scoping; HIP workaround HVD=1 now known"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": ""},
  {"name": "L4 Tensile generation gfx1010 only", "status": "queued", "note": "5700 XT only per Cory - load-bearing: no gfx1010 Tensile files ship in ROCm 7.2.4 rocBLAS"},
  {"name": "L1 torch probes 1-2", "status": "done", "note": "both failed: wheel+override route dead on gfx1010"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -a; head -2 /etc/os-release; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:|Marketing Name' | head -20; df -h ~ /opt/rocm | tail -3; free -g | head -2")

results = {}

print("PROGRESS label=l4scope done=0 total=4 value=src-inventory", flush=True)
rc, out = run("ls ~/src/ 2>/dev/null; echo ---; ls ~/src/rocm-libraries/ 2>/dev/null | head -30; echo ---; du -sh ~/src/rocm-libraries 2>/dev/null; cd ~/src/rocm-libraries 2>/dev/null && git log --oneline -3 2>/dev/null; git status --porcelain 2>/dev/null | head -5")
results["rocm-libraries-clone"] = "present" if "rocm-libraries" in out or rc == 0 else "check-output"

print("PROGRESS label=l4scope done=1 total=4 value=tensile-tooling", flush=True)
rc, out = run("find ~/src/rocm-libraries -name 'TensileCreateLibrary.py' 2>/dev/null | head; find /opt/rocm -name 'TensileCreateLibrary*' 2>/dev/null | head; ls ~/src/rocm-libraries/projects/rocblas/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/ 2>/dev/null | head; find ~/src/rocm-libraries -type d -name '*gfx1010*' 2>/dev/null | head; find ~/src/rocm-libraries -iname '*gfx1010*' 2>/dev/null | head -20")
results["tensile-create-found"] = "yes" if "TensileCreateLibrary.py" in out else "no"

print("PROGRESS label=l4scope done=2 total=4 value=logic-files", flush=True)
rc, out = run("find ~/src/rocm-libraries -path '*Logic*' -name '*.yaml' 2>/dev/null | grep -iE 'gfx1030|gfx1010' | head -20; echo ---COUNT---; find ~/src/rocm-libraries -path '*Logic*' -name '*.yaml' 2>/dev/null | wc -l; find ~/src/rocm-libraries -path '*Logic*' -name '*.yaml' 2>/dev/null | sed 's/.*gfx/gfx/' | sort | uniq -c | head -20")
results["logic-yaml-survey"] = "see-output"

print("PROGRESS label=l4scope done=3 total=4 value=tensile-help", flush=True)
rc, out = run("TCL=$(find ~/src/rocm-libraries -name 'TensileCreateLibrary.py' 2>/dev/null | head -1); echo TCL=$TCL; if [ -n \"$TCL\" ]; then timeout 60 python3 \"$TCL\" --help 2>&1 | head -40; fi; python3 -c 'import yaml, msgpack; print(\"yaml+msgpack ok\")' 2>&1; which cmake ninja; cmake --version | head -1", timeout=120)
results["tensile-help-rc"] = rc

print("PROGRESS label=l4scope done=4 total=4 value=clocks-end", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20")
print("L4SCOPE RESULTS:", json.dumps(results), flush=True)
print("VERDICT L4-SCOPE complete - see L4SCOPE RESULTS + output: rocm-libraries/Tensile tooling and logic-file inventory for gfx1010 generation planning. NO generation attempted in this job.", flush=True)
print("PROGRESS label=done done=4 total=4 value=l4scope-complete", flush=True)
