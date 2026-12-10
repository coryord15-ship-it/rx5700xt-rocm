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
q = {"updated": "2026-12-10 02:37 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: HIP launch fault = gfx1201 co-visible poisons gfx1010 launch (test 97); workaround HVD=1 proven on hand kernels + custom GEMM (test 99)"},
  {"name": "L4-step1 Tensile generation scoping", "status": "done", "note": "test 100: tooling present, msgpack missing, no gfx1010 logic in first survey"},
  {"name": "L4-step2 Tensile scoping deep-dive", "status": "done", "note": "test 101: TensileCreateLibrary runs (YAML backend), gfx1010 known in Tensile source, no gfx1030 logic template by filename"},
  {"name": "L4-step3 locate logic files by content", "status": "done", "note": "test 102: 5555 Logic yamls, per-arch dirs under asm_full; content grep counts polluted by test yamls listing many arches; sample logic format read; requirements = pyyaml/msgpack/joblib/rich"},
  {"name": "L4-step4 rocblas logic arch map", "status": "running", "note": "map rocblas Logic dirs + per-arch counts from the arch field inside each Logic yaml, installed rocblas library layout, gfx1010 test-fixture location; NO generation yet"},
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
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -25", cap=900)

print("PROGRESS label=l4scope4 done=0 total=4 value=rocblas-logic-tree", flush=True)
run("cd ~/src/rocm-libraries/projects/rocblas/library/src/blas3/Tensile/Logic 2>/dev/null && { find . -type d | sort | head -40; echo ---COUNTS---; find . -name '*.yaml' | sed 's|/[^/]*$||' | sort | uniq -c | sort -rn | head -15; }", timeout=120, cap=1700)

print("PROGRESS label=l4scope4 done=1 total=4 value=arch-field-scan", flush=True)
scan = r'''
import os, re, collections
for proj in ["projects/rocblas", "projects/hipblaslt"]:
    cnt = collections.Counter()
    base = os.path.expanduser("~/src/rocm-libraries/" + proj)
    for root, dirs, files in os.walk(base):
        if "Logic" not in root:
            continue
        for fn in files:
            if not fn.endswith(".yaml"):
                continue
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
    print(proj, dict(cnt.most_common(14)), flush=True)
'''
run("python3 -c " + json.dumps(scan), timeout=600, cap=1200)

print("PROGRESS label=l4scope4 done=2 total=4 value=installed-rocblas-layout", flush=True)
run("ls /opt/rocm-7.2.4/lib/rocblas/library/ 2>/dev/null | head -30; echo ---GFX1030---; ls /opt/rocm-7.2.4/lib/rocblas/library/ 2>/dev/null | grep -i 1030 | head -10; echo ---GFX1010---; ls /opt/rocm-7.2.4/lib/rocblas/library/ 2>/dev/null | grep -i 1010 | head -5; echo ---FIXTURE---; find ~/src/rocm-libraries -name '*gfx1010*' 2>/dev/null | head -10", timeout=120, cap=1700)

print("PROGRESS label=l4scope4 done=3 total=4 value=clocks-end", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -25", cap=900)
print("VERDICT L4-SCOPE4 complete - rocblas Logic tree + per-arch counts from arch fields, installed rocblas library layout, gfx1010 fixture locations. NO generation attempted.", flush=True)
print("PROGRESS label=done done=4 total=4 value=l4scope4-complete", flush=True)
