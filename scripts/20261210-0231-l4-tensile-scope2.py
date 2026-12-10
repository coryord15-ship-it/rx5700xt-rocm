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
q = {"updated": "2026-12-10 02:31 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: HIP launch fault = gfx1201 co-visible poisons gfx1010 launch (test 97); workaround HVD=1 proven on hand kernels + custom GEMM (test 99)"},
  {"name": "L4-step1 Tensile generation scoping", "status": "done", "note": "test 100: rocm-libraries clone present (11G), TensileCreateLibrary present in shared/tensile, msgpack MISSING, no gfx1010 logic yaml found in first survey"},
  {"name": "L4-step2 Tensile scoping deep-dive", "status": "running", "note": "per-arch logic counts, Tensile entry point + deps, gfx1030 logic template, gfx1010 support in Tensile source; NO generation yet"},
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
run("uname -a; head -2 /etc/os-release; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:|Marketing Name' | head -12")

results = {}

print("PROGRESS label=l4scope2 done=0 total=4 value=logic-counts-per-arch", flush=True)
rc, out = run("cd ~/src/rocm-libraries; for a in gfx1010 gfx1030 gfx1036 gfx1100 gfx1201; do printf '%s logic-yaml: ' $a; find . -path '*Logic*' -name \"*${a}*.yaml\" 2>/dev/null | wc -l; done; echo ---ASM-FULL-DIRS---; find . -type d -name 'asm_full' 2>/dev/null | head; find . -path '*Logic*' -type d 2>/dev/null | head -20; echo ---ANY-GFX1010-FILES---; find . -iname '*gfx1010*' 2>/dev/null | head -30; find . -iname '*gfx1010*' 2>/dev/null | wc -l", timeout=180)
results["logic-counts"] = "see-output"

print("PROGRESS label=l4scope2 done=1 total=4 value=tensile-entry-and-deps", flush=True)
rc, out = run("ls ~/src/rocm-libraries/shared/tensile/Tensile/bin/ 2>/dev/null; echo ---; head -30 ~/src/rocm-libraries/shared/tensile/Tensile/bin/TensileCreateLibrary 2>/dev/null; echo ---DEPS---; python3 -c 'import yaml; print(\"yaml ok\")' 2>&1; python3 -c 'import msgpack; print(\"msgpack ok\")' 2>&1; python3 -c 'import joblib; print(\"joblib ok\")' 2>&1; ls ~/src/rocm-libraries/shared/tensile/*.txt ~/src/rocm-libraries/shared/tensile/requirements* 2>/dev/null; find ~/src/rocm-libraries/shared/tensile -maxdepth 2 -name 'requirements*.txt' 2>/dev/null | head", timeout=120)
results["entry-deps"] = "see-output"

print("PROGRESS label=l4scope2 done=2 total=4 value=tensile-help-real-entry", flush=True)
rc, out = run("cd ~/src/rocm-libraries/shared/tensile && timeout 60 python3 Tensile/bin/TensileCreateLibrary --help 2>&1 | head -50", timeout=90)
results["tensile-help-rc"] = rc

print("PROGRESS label=l4scope2 done=3 total=4 value=gfx1030-template-and-gfx1010-support", flush=True)
rc, out = run("F=$(find ~/src/rocm-libraries -path '*Logic*' -name '*gfx1030*.yaml' 2>/dev/null | head -1); echo TEMPLATE=$F; if [ -n \"$F\" ]; then head -60 \"$F\"; fi; echo ---GFX1010-IN-TENSILE-SRC---; grep -rl 'gfx1010' ~/src/rocm-libraries/shared/tensile/Tensile/*.py 2>/dev/null | head; grep -rn 'gfx1010' ~/src/rocm-libraries/shared/tensile/Tensile/Common.py 2>/dev/null | head -5", timeout=120)
results["template"] = "see-output"

print("PROGRESS label=l4scope2 done=4 total=4 value=clocks-end", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20")
print("L4SCOPE2 RESULTS:", json.dumps(results), flush=True)
print("VERDICT L4-SCOPE2 complete - per-arch logic counts, Tensile entry/deps, gfx1030 template and gfx1010 support surveyed. NO generation attempted.", flush=True)
print("PROGRESS label=done done=4 total=4 value=l4scope2-complete", flush=True)
