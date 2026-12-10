import json, os, re, subprocess, shutil

HOME = os.path.expanduser("~")

def run(cmd, timeout=120, cap=1200):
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
q = {"updated": "2026-12-10 02:49 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: HIP launch fault = gfx1201 co-visible poisons gfx1010 launch (test 97); workaround HVD=1 proven on hand kernels + custom GEMM (test 99)"},
  {"name": "L4-step1 Tensile generation scoping", "status": "done", "note": "test 100: tooling present, msgpack missing, no gfx1010 logic in first survey"},
  {"name": "L4-step2 Tensile scoping deep-dive", "status": "done", "note": "test 101: TensileCreateLibrary runs (YAML backend), gfx1010 known in Tensile source"},
  {"name": "L4-step3 locate logic files by content", "status": "done", "note": "test 102: 5555 Logic yamls, per-arch dirs under asm_full"},
  {"name": "L4-step4 rocblas logic arch map", "status": "done", "note": "test 103: rocblas Logic dirs codename-named; arch-field scan failed on a feeder quoting bug"},
  {"name": "L4-step5 arch-field scan fixed + navi21 template", "status": "done", "note": "test 104: no navi10/gfx1010 logic anywhere; installed gfx1010=0 vs gfx1030=88; decision ADAPT navi21"},
  {"name": "L4-step6 adapt navi21 SB logic + generation trial", "status": "done", "note": "test 105: adapted file parses/processes, but generation stopped at Writing Kernels - Unknown CodeObjectVersion None; only 7 header/manifest files, NO library; deps pip --user blocked by PEP 668"},
  {"name": "L4-step7 generation retry: venv deps + real device id + explicit code-object-version arms", "status": "running", "note": "V5/V4/default arms, timed subprocesses, full log per arm saved on box, inventory per arm; generation only, nothing into /opt/rocm"},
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
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/rocminfo 2>/dev/null | grep -m1 'Marketing Name'; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -8", cap=700)

TRIAL = os.path.join(HOME, "tensile-gfx1010-trial")
VENV = os.path.join(HOME, "tensile-venv")
SRC = os.path.expanduser("~/src/rocm-libraries/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full/navi21/navi21_Cijk_Ailk_Bjlk_SB.yaml")
results = {}

print("PROGRESS label=l4adapt2 done=0 total=5 value=venv-deps", flush=True)
# Dedicated venv for deps (PEP 668 blocks pip --user on this box - test 105)
if not os.path.exists(os.path.join(VENV, "bin", "python")):
    run(f"python3 -m venv {VENV} 2>&1 | tail -3; ls {VENV}/bin/python", timeout=300, cap=500)
run(f"{VENV}/bin/pip install -q msgpack joblib rich pyyaml 2>&1 | tail -2; {VENV}/bin/python -c \"import msgpack, joblib, yaml; print('venv deps OK')\"", timeout=600, cap=600)

print("PROGRESS label=l4adapt2 done=1 total=5 value=device-id", flush=True)
rc, lspci_out = run("lspci -nn 2>/dev/null | grep -i -E 'VGA|Display|3D controller'", timeout=60, cap=900)
# Find the Navi 10 VGA device id: the AMD VGA line that is not the 9070 XT / iGPU.
# rocminfo gives per-agent details; also dump the gfx1010 agent block compactly.
run("/opt/rocm/bin/rocminfo 2>/dev/null | grep -B2 -A8 'gfx1010' | head -30", timeout=60, cap=900)
dev_id = None
for line in lspci_out.splitlines():
    m = re.search(r"\[1002:([0-9a-f]{4})\]", line)
    if m and ("5700" in line or "Navi" in line):
        dev_id = m.group(1)
        print(f"CANDIDATE device id from lspci line: {dev_id} :: {line[:120]}", flush=True)
results["lspci_dev_candidate"] = dev_id

print("PROGRESS label=l4adapt2 done=2 total=5 value=adapt-with-device-id", flush=True)
logic_dir = os.path.join(TRIAL, "logic2")
os.makedirs(logic_dir, exist_ok=True)
if not os.path.exists(SRC):
    print(f"SRC MISSING: {SRC}", flush=True)
    results["adapt"] = "SRC-MISSING"
else:
    with open(SRC, errors="ignore") as f:
        txt = f.read()
    adapted = txt.replace("navi21", "navi10").replace("gfx1030", "gfx1010")
    if dev_id:
        adapted = adapted.replace("Device 73a2", f"Device {dev_id}")
    dst = os.path.join(logic_dir, "navi10_Cijk_Ailk_Bjlk_SB.yaml")
    with open(dst, "w") as f:
        f.write(adapted)
    print(f"ADAPTED2 written {dst} navi10={adapted.count('navi10')} gfx1010={adapted.count('gfx1010')} dev73a2_left={adapted.count('73a2')} dev_new={adapted.count(dev_id) if dev_id else 0}", flush=True)
    results["adapt"] = "written"
    results["dev_id_used"] = dev_id

print("PROGRESS label=l4adapt2 done=3 total=5 value=generation-arms", flush=True)
py = os.path.join(VENV, "bin", "python")
if not os.path.exists(py):
    py = "python3"
    print("venv python missing - falling back to system python3 (YAML backend)", flush=True)
tensile_dir = os.path.expanduser("~/src/rocm-libraries/shared/tensile")
arms = {}
for cov in ["V5", "V4", "default"]:
    out_dir = os.path.join(TRIAL, f"out-{cov}")
    shutil.rmtree(out_dir, ignore_errors=True)
    logf = os.path.join(TRIAL, f"gen-{cov}.log")
    cmd = (f"cd {tensile_dir} && timeout 600 {py} Tensile/bin/TensileCreateLibrary "
           f"--architecture=gfx1010 --library-format=yaml --code-object-version={cov} "
           f"--no-enumerate {logic_dir} {out_dir} HIP > {logf} 2>&1; echo GENRC=$?")
    print(f"PROGRESS label=gen-{cov} done={list(['V5','V4','default']).index(cov)} total=3 value=running", flush=True)
    print("$", cmd[:200], flush=True)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=700)
        print((r.stdout + r.stderr).strip()[:300], flush=True)
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT cov={cov} after 700s (HANG verdict for this arm; job continues)", flush=True)
        arms[cov] = {"rc": -999}
        continue
    # Summarize from the saved full log + output inventory (compact on purpose)
    logtxt = ""
    if os.path.exists(logf):
        with open(logf, errors="ignore") as f:
            logtxt = f.read()
    tail = [ln for ln in logtxt.splitlines() if ln.strip()][-4:]
    errs = [ln.strip()[:140] for ln in logtxt.splitlines() if re.search(r"(?i)error|unknown|fail|exception|traceback", ln)][:4]
    nfiles = nhsaco = nlib = 0
    for root, _dirs, files in os.walk(out_dir):
        nfiles += len(files)
        nhsaco += sum(1 for x in files if x.endswith((".hsaco", ".co")))
        nlib += sum(1 for x in files if "TensileLibrary" in x or x.endswith(".dat"))
    arms[cov] = {"files": nfiles, "hsaco_co": nhsaco, "libfiles": nlib, "errs": errs, "tail": tail}
    print(f"ARM {cov}: files={nfiles} hsaco/co={nhsaco} libfiles={nlib} errs={errs} tail={tail}", flush=True)
results["arms"] = arms

print("PROGRESS label=l4adapt2 done=4 total=5 value=inventory", flush=True)
run(f"du -sh {TRIAL}/out-* 2>/dev/null; find {TRIAL} -name '*.hsaco' -o -name 'TensileLibrary*' 2>/dev/null | head -10", timeout=60, cap=800)
print(f"L4ADAPT2 RESULTS {json.dumps(results)[:1200]}", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -8", cap=500)
print("VERDICT L4-ADAPT2 complete - venv deps, real device-id adaptation, TensileCreateLibrary generation arms V5/V4/default inventoried. Generation only; nothing installed into /opt/rocm, no GPU run attempted.", flush=True)
print("PROGRESS label=done done=5 total=5 value=l4adapt2-complete", flush=True)
