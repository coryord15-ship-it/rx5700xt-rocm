import json, os, subprocess

HOME = os.path.expanduser("~")

def run(cmd, timeout=120, cap=1600):
    print("$", cmd[:200], flush=True)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        out = (r.stdout + r.stderr).strip()
        print(out[:cap] if out else "(no output)", flush=True)
        print(f"rc={r.returncode}", flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {timeout}s (HANG verdict for this step; job continues)", flush=True)
        return -999, ""

print("PROGRESS label=queue done=0 total=1 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 02:34 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: HIP launch fault = gfx1201 co-visible poisons gfx1010 launch (test 97); workaround HVD=1 proven on hand kernels + custom GEMM (test 99)"},
  {"name": "L4-step1 Tensile generation scoping", "status": "done", "note": "test 100: tooling present, msgpack missing, no gfx1010 logic in first survey"},
  {"name": "L4-step2 Tensile scoping deep-dive", "status": "done", "note": "test 101: TensileCreateLibrary --help rc=0 (YAML backend), yaml ok, msgpack+joblib missing, gfx1010 known in Tensile Common.py (navi10), NO gfx1030 logic template found by filename, only 2 gfx1010 files (test fixtures)"},
  {"name": "L4-step3 locate logic files by content", "status": "running", "note": "find where Logic yamls actually live, grep content for gfx1030/gfx1010, sample one logic file, read requirements; NO generation yet"},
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
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version", cap=400)

print("PROGRESS label=l4scope3 done=0 total=4 value=logic-dirs-and-samples", flush=True)
run("cd ~/src/rocm-libraries; echo TOTAL_LOGIC_YAML=$(find . -path '*Logic*' -name '*.yaml' 2>/dev/null | wc -l); echo ---DIRS---; find . -path '*Logic*' -name '*.yaml' 2>/dev/null | sed 's|/[^/]*$||' | sort | uniq -c | sort -rn | head -12; echo ---SAMPLES---; find . -path '*Logic*' -name '*.yaml' 2>/dev/null | head -15", timeout=180, cap=1800)

print("PROGRESS label=l4scope3 done=1 total=4 value=content-grep-archs", flush=True)
run("cd ~/src/rocm-libraries; echo GFX1030_CONTENT=$(grep -rl 'gfx1030' --include='*.yaml' . 2>/dev/null | wc -l); grep -rl 'gfx1030' --include='*.yaml' . 2>/dev/null | head -8; echo GFX1010_CONTENT=$(grep -rl 'gfx1010' --include='*.yaml' . 2>/dev/null | wc -l); grep -rl 'gfx1010' --include='*.yaml' . 2>/dev/null | head -8; echo GFX1201_CONTENT=$(grep -rl 'gfx1201' --include='*.yaml' . 2>/dev/null | wc -l)", timeout=300, cap=1500)

print("PROGRESS label=l4scope3 done=2 total=4 value=sample-logic-file-head", flush=True)
run("cd ~/src/rocm-libraries; F=$(find . -path '*Logic*' -name '*.yaml' 2>/dev/null | head -1); echo SAMPLE=$F; head -35 \"$F\" 2>/dev/null", timeout=60, cap=1500)

print("PROGRESS label=l4scope3 done=3 total=4 value=requirements-and-pip", flush=True)
run("cat ~/src/rocm-libraries/shared/tensile/requirements.txt 2>/dev/null; echo ---PIP---; python3 -m pip --version 2>&1 | head -2; which pip3 uv 2>/dev/null; ls ~/venv-torch57/bin/pip ~/venv-torch62/bin/pip 2>/dev/null", timeout=60, cap=1200)

print("PROGRESS label=l4scope3 done=4 total=4 value=clocks-end", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | grep -A2 'GPU\\[1\\]'", cap=500)
print("VERDICT L4-SCOPE3 complete - logic file locations, content arch grep, sample logic format, requirements/pip surveyed. NO generation attempted.", flush=True)
print("PROGRESS label=done done=4 total=4 value=l4scope3-complete", flush=True)
