import json, os, subprocess

HOME = os.path.expanduser("~")

def run(cmd, timeout=120, cap=4000, env_extra=None):
    print("$", cmd[:200], flush=True)
    env = dict(os.environ)
    if env_extra: env.update(env_extra)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        out = (r.stdout + r.stderr).strip()
        print(out[:cap] if out else "(no output)", flush=True)
        print(f"rc={r.returncode}", flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {timeout}s (HANG verdict for this step; job continues)", flush=True)
        return -999, ""

print("PROGRESS label=queue done=0 total=1 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 03:40 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "blocked", "note": "BLOCKED-WITH-REASON: HIP launch fault = gfx1201 co-visible poisons gfx1010 launch (test 97); workaround HVD=1 proven on hand kernels + custom GEMM"},
  {"name": "L4-step24 GEMM v10 fix", "status": "failed", "note": "test 123: BUILD FAILED again rc=2, error text again lost to warning flood under the 3000-char cap; no GEMM ran"},
  {"name": "L4 GEMM v10 double-buffer", "status": "blocked", "note": "BLOCKED-WITH-REASON: two build failures (tests 122+123), same item; pivot to build-error capture before any further GEMM attempt"},
  {"name": "L4-step25 build-error capture", "status": "running", "note": "compile-only diagnosis of /tmp/gemm_v10f.cpp: full log to a file on the box, only error lines printed"},
  {"name": "L1 probe 3: torch source build gfx1010", "status": "queued", "note": "behind L4; HIP workaround HVD=1 now known"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": ""},
  {"name": "L4 Tensile generation gfx1010 only", "status": "queued", "note": "5700 XT only per Cory; rocBLAS route fatbin-walled (test 112), custom-kernel route is the live pivot"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=900)

results = {}
print("PROGRESS label=l4s25 done=1 total=3 value=check-source", flush=True)
rc, out = run("ls -la /tmp/gemm_v10f.cpp /tmp/gemm_v10.cpp 2>&1; wc -l /tmp/gemm_v10f.cpp 2>/dev/null", cap=600)
results["src_present"] = ("gemm_v10f.cpp" in out and "No such" not in out)

print("PROGRESS label=l4s25 done=2 total=3 value=compile-capture-errors", flush=True)
if results["src_present"]:
    # Full compiler log goes to a file; ONLY error-context lines are printed, so warnings cannot flood the tail.
    rc2, out2 = run("/opt/rocm/bin/hipcc -O3 --offload-arch=gfx1010 /tmp/gemm_v10f.cpp -o /tmp/gemm_v10f > ~/gemm_v10_build.log 2>&1; echo BUILD_RC=$?; echo ---ERROR-LINES---; grep -n 'error' ~/gemm_v10_build.log | head -30; echo ---FIRST-ERROR-CONTEXT---; L=$(grep -n 'error' ~/gemm_v10_build.log | head -1 | cut -d: -f1); if [ -n \"$L\" ]; then S=$((L>10?L-10:1)); E=$((L+15)); sed -n \"${S},${E}p\" ~/gemm_v10_build.log; fi; echo ---LOG-STATS---; wc -l ~/gemm_v10_build.log; grep -c 'warning' ~/gemm_v10_build.log", timeout=300, cap=3500)
    results["build_rc"] = rc2
    results["log_lines_printed"] = len(out2)
else:
    print("source /tmp/gemm_v10f.cpp missing on the box - cannot diagnose; report plainly", flush=True)

print("PROGRESS label=l4s25 done=3 total=3 value=dmesg-check", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -iE 'gemm_v10|general protection' | tail -3", cap=600)
print(f"L4S25 RESULTS {json.dumps(results)[:600]}", flush=True)
print("VERDICT L4-S25 complete - build-error capture for the double-buffer GEMM v10 source: full compiler log saved to ~/gemm_v10_build.log on the box, error lines + first-error context printed above. Compile only, no GPU run, nothing installed into /opt/rocm.", flush=True)
print("PROGRESS label=done done=3 total=3 value=l4s25-complete", flush=True)
