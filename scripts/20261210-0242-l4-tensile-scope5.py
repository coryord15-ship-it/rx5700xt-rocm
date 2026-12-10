import json, os, subprocess, re, collections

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
q = {"updated": "2026-12-10 02:42 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: HIP launch fault = gfx1201 co-visible poisons gfx1010 launch (test 97); workaround HVD=1 proven on hand kernels + custom GEMM (test 99)"},
  {"name": "L4-step1 Tensile generation scoping", "status": "done", "note": "test 100: tooling present, msgpack missing, no gfx1010 logic in first survey"},
  {"name": "L4-step2 Tensile scoping deep-dive", "status": "done", "note": "test 101: TensileCreateLibrary runs (YAML backend), gfx1010 known in Tensile source, no gfx1030 logic template by filename"},
  {"name": "L4-step3 locate logic files by content", "status": "done", "note": "test 102: 5555 Logic yamls, per-arch dirs under asm_full; content grep polluted by test yamls; sample logic format read"},
  {"name": "L4-step4 rocblas logic arch map", "status": "done", "note": "test 103: rocblas Logic dirs listed (navi21/22/23/24, no navi10 in head); arch-field scan FAILED on a python -c quoting bug (script defect); installed layout shows gfx1030 hsaco + lazy dat, no gfx1010 in head"},
  {"name": "L4-step5 arch-field scan fixed + navi21 template", "status": "running", "note": "inline arch-field scan (no -c quoting), navi10 search, navi21 sample logic read, installed gfx1010 file count, fixture locations; NO generation yet"},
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
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -12", cap=700)

print("PROGRESS label=l4scope5 done=0 total=4 value=arch-field-scan-inline", flush=True)
# Inline scan (fixes step4's python -c quoting bug): read arch FIELD of each rocblas Logic yaml
base = os.path.expanduser("~/src/rocm-libraries/projects/rocblas/library/src/blas3/Tensile/Logic")
cnt = collections.Counter()
navi = collections.Counter()
total = 0
for root, dirs, files in os.walk(base):
    for fn in files:
        if not fn.endswith(".yaml"):
            continue
        total += 1
        rel = os.path.relpath(root, base)
        top = rel.split(os.sep)[1] if os.sep in rel else rel
        if top.startswith("navi"):
            navi[top] += 1
        try:
            with open(os.path.join(root, fn), errors="ignore") as f:
                head = [next(f, "") for _ in range(6)]
        except Exception:
            continue
        arch = None
        for ln in head:
            m = re.match(r"^-\s+(gfx[0-9a-z]+)\s*$", ln.strip())
            if m:
                arch = m.group(1); break
        cnt[arch or "NONE"] += 1
print(f"ARCHFIELD total={total} counts={dict(cnt.most_common(16))}", flush=True)
print(f"NAVIDIRS {dict(navi.most_common(10))}", flush=True)

print("PROGRESS label=l4scope5 done=1 total=4 value=navi10-search", flush=True)
run("find ~/src/rocm-libraries/projects/rocblas/library/src/blas3/Tensile/Logic -iname '*navi10*' -o -iname '*gfx1010*' 2>/dev/null | head -5; echo SEARCH-DONE", timeout=120, cap=400)

print("PROGRESS label=l4scope5 done=2 total=4 value=navi21-sample", flush=True)
run("ls ~/src/rocm-libraries/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full/navi21/ 2>/dev/null | head -12; F=$(ls ~/src/rocm-libraries/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full/navi21/*.yaml 2>/dev/null | head -1); echo SAMPLE=$F; head -30 \"$F\" 2>/dev/null", timeout=120, cap=1500)

print("PROGRESS label=l4scope5 done=3 total=4 value=installed-counts-fixtures", flush=True)
run("echo GFX1010-COUNT=$(ls /opt/rocm-7.2.4/lib/rocblas/library/ | grep -ci 1010); echo GFX1030-COUNT=$(ls /opt/rocm-7.2.4/lib/rocblas/library/ | grep -ci 1030); find ~/src/rocm-libraries -name '*gfx1010*' 2>/dev/null | head -6", timeout=120, cap=800)

run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -12", cap=700)
print("VERDICT L4-SCOPE5 complete - arch-field counts done inline, navi10 search, navi21 sample logic read, installed gfx1010/gfx1030 file counts, fixture locations. NO generation attempted.", flush=True)
print("PROGRESS label=done done=4 total=4 value=l4scope5-complete", flush=True)
