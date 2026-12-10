import json, os, subprocess, shutil

HOME = os.path.expanduser("~")

def run(cmd, timeout=120, cap=1500):
    print("$", cmd[:180], flush=True)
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
q = {"updated": "2026-12-10 02:45 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: HIP launch fault = gfx1201 co-visible poisons gfx1010 launch (test 97); workaround HVD=1 proven on hand kernels + custom GEMM (test 99)"},
  {"name": "L4-step1 Tensile generation scoping", "status": "done", "note": "test 100: tooling present, msgpack missing, no gfx1010 logic in first survey"},
  {"name": "L4-step2 Tensile scoping deep-dive", "status": "done", "note": "test 101: TensileCreateLibrary runs (YAML backend), gfx1010 known in Tensile source, no gfx1030 logic template by filename"},
  {"name": "L4-step3 locate logic files by content", "status": "done", "note": "test 102: 5555 Logic yamls, per-arch dirs under asm_full; content grep polluted by test yamls; sample logic format read"},
  {"name": "L4-step4 rocblas logic arch map", "status": "done", "note": "test 103: rocblas Logic dirs listed (navi21/22/23/24, no navi10 in head); arch-field scan FAILED on a python -c quoting bug (script defect)"},
  {"name": "L4-step5 arch-field scan fixed + navi21 template", "status": "done", "note": "test 104: navi10/gfx1010 search EMPTY in rocblas Logic; installed gfx1010 files=0 vs gfx1030=88; navi21 sample header = navi21/gfx1030 (the adaptation template)"},
  {"name": "L4-step6 adapt navi21 SB logic to gfx1010 + single-file TensileCreateLibrary trial", "status": "running", "note": "test-first: ONE adapted SGEMM logic file, generation only, timed subprocess; no install into /opt/rocm"},
  {"name": "L1 probe 3: torch source build gfx1010", "status": "queued", "note": "behind L4; HIP workaround HVD=1 now known"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": ""},
  {"name": "L4 Tensile generation gfx1010 only", "status": "queued", "note": "5700 XT only per Cory - load-bearing: no gfx1010 Tensile files ship in ROCm 7.2.4 rocBLAS"},
  {"name": "L1 torch probes 1-2", "status": "done", "note": "both failed: wheel+override route dead on gfx1010"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -12", cap=700)

TRIAL = os.path.join(HOME, "tensile-gfx1010-trial")
SRC = os.path.expanduser("~/src/rocm-libraries/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full/navi21/navi21_Cijk_Ailk_Bjlk_SB.yaml")

print("PROGRESS label=l4adapt1 done=0 total=4 value=deps-and-device-id", flush=True)
run("python3 -m pip install --user -q msgpack joblib rich 2>&1 | tail -2; python3 -c \"import msgpack, joblib; print('deps OK msgpack+joblib')\"", timeout=300, cap=600)
run("lspci -nn 2>/dev/null | grep -i -E '5700|navi 10' | head -3; /opt/rocm/bin/rocminfo 2>/dev/null | grep -A2 -i '5700' | head -6", timeout=120, cap=700)

print("PROGRESS label=l4adapt1 done=1 total=4 value=adapt-one-logic-file", flush=True)
results = {}
if not os.path.exists(SRC):
    print(f"SRC MISSING: {SRC}", flush=True)
    results["adapt"] = "SRC-MISSING"
else:
    with open(SRC, errors="ignore") as f:
        txt = f.read()
    print(f"SRC chars={len(txt)} solutions~={txt.count('SolutionName')}", flush=True)
    # show any kernel/asm references in the source logic
    import re
    refs = sorted(set(re.findall(r"(?i)[A-Za-z0-9_./-]*\.(?:s|asm|hsaco|co)\b", txt)))[:8]
    print(f"ASMREFS {refs}", flush=True)
    dev = re.findall(r"Device [0-9a-fx]+", txt)
    print(f"DEVICEFIELDS {sorted(set(dev))[:4]}", flush=True)
    adapted = txt.replace("navi21", "navi10").replace("gfx1030", "gfx1010")
    logic_dir = os.path.join(TRIAL, "logic")
    shutil.rmtree(TRIAL, ignore_errors=True)
    os.makedirs(logic_dir, exist_ok=True)
    dst = os.path.join(logic_dir, "navi10_Cijk_Ailk_Bjlk_SB.yaml")
    with open(dst, "w") as f:
        f.write(adapted)
    print(f"ADAPTED written {dst} navi10={adapted.count('navi10')} gfx1010={adapted.count('gfx1010')} leftover1030={adapted.count('gfx1030')}", flush=True)
    results["adapt"] = "written"

print("PROGRESS label=l4adapt1 done=2 total=4 value=tensile-create-library-trial", flush=True)
out_dir = os.path.join(TRIAL, "out")
tensile = os.path.expanduser("~/src/rocm-libraries/shared/tensile/Tensile/bin/TensileCreateLibrary")
cmd = (f"cd ~/src/rocm-libraries/shared/tensile && timeout 900 python3 Tensile/bin/TensileCreateLibrary "
       f"--architecture=gfx1010 --library-format=yaml --no-enumerate {TRIAL}/logic {out_dir} HIP 2>&1 | tail -25")
print("$", cmd[:200], flush=True)
try:
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=1000)
    out = (r.stdout + r.stderr).strip()
    print(out[-1800:] if out else "(no output)", flush=True)
    print(f"rc={r.returncode}", flush=True)
    results["create_rc"] = r.returncode
except subprocess.TimeoutExpired:
    print("TIMEOUT after 1000s (HANG verdict; job continues)", flush=True)
    results["create_rc"] = -999

print("PROGRESS label=l4adapt1 done=3 total=4 value=output-inventory", flush=True)
run(f"find {out_dir} -type f 2>/dev/null | head -20; echo FILES=$(find {out_dir} -type f 2>/dev/null | wc -l); du -sh {out_dir} 2>/dev/null", timeout=120, cap=1200)
print(f"L4ADAPT1 RESULTS {json.dumps(results)}", flush=True)

run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -12", cap=700)
print("VERDICT L4-ADAPT1 complete - deps attempt, navi21 SB logic adapted to navi10/gfx1010 (string-level), single-file TensileCreateLibrary trial run timed, output inventoried. Generation trial only; nothing installed into /opt/rocm, no GPU run attempted.", flush=True)
print("PROGRESS label=done done=4 total=4 value=l4adapt1-complete", flush=True)
