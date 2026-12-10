import json, os, subprocess, time

HOME = os.path.expanduser("~")
WORK = os.path.join(HOME, "l2r")
SRC = os.path.join(HOME, "src", "llama.cpp")
BUILD = os.path.join(SRC, "build-hip-gfx1010")
LOG = os.path.join(WORK, "build.log")
os.makedirs(WORK, exist_ok=True)

def run(cmd, timeout=120, cap=2500, env_extra=None):
    print("$", cmd[:200], flush=True)
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        out = (r.stdout + r.stderr).strip()
        print(out[:cap] if out else "(no output)", flush=True)
        print("rc=%d" % r.returncode, flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print("TIMEOUT after %ds (HANG verdict for this step; job continues)" % timeout, flush=True)
        return -999, ""

print("PROGRESS label=queue done=0 total=6 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 11:05 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build", "status": "blocked", "note": "BLOCKED-WITH-REASON tests 91-92; retry as L2R (Cory go Dec 10 ~10:40)"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 torch probes for gfx1010 (probe 3 source build)", "status": "done", "note": "PARTIAL PASS test 217: import + non-BLAS compute verified; torch matmul BLOCKED-WITH-REASON (rocBLAS launch path)"},
  {"name": "L3 library re-verification on Linux", "status": "done", "note": "CLOSED tests 218-221"},
  {"name": "F1-F18 GitHub package refresh / audits", "status": "done", "note": "F-series SUSPENDED per Cory priority override Dec 10 ~10:40; package v0.1.0-draft, nothing posted"},
  {"name": "T1 torch matmul via our own GEMM (custom op)", "status": "done", "note": "SUCCESS test 227: nn.Linear verified vs CPU at batch 64 (padded) and 128 (direct), bad=0"},
  {"name": "L2R llama.cpp Linux build retry (HVD=1 isolation)", "status": "running", "note": "step1 PASS test 228: canary OK under HVD=1; step2 running: llama.cpp HIP build for gfx1010"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written L2R step1 done/PASS, step2 running", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/hipcc --version 2>/dev/null | head -3; cmake --version | head -1; git --version", cap=900)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -25", cap=900)

results = {}
print("PROGRESS label=src done=1 total=6 value=llamacpp-source-state", flush=True)
run("cd %s && git log --oneline -1 2>/dev/null; git status --porcelain 2>/dev/null | head -5; ls | head -25" % SRC, cap=1200)

print("PROGRESS label=configure done=2 total=6 value=cmake-hip-gfx1010", flush=True)
cfg_env = {"HIP_VISIBLE_DEVICES": "1", "ROCM_PATH": "/opt/rocm", "HIP_PATH": "/opt/rocm"}
rc_cfg, out_cfg = run(
    "cmake -S %s -B %s -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1010 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DCMAKE_PREFIX_PATH=/opt/rocm 2>&1 | tail -30" % (SRC, BUILD),
    timeout=600, cap=2200, env_extra=cfg_env)
results["configure_rc"] = rc_cfg

print("PROGRESS label=build done=3 total=6 value=build-llama-cli-bench-streamed", flush=True)
build_rc = -1
if rc_cfg == 0:
    with open(LOG, "w") as lf:
        p = subprocess.Popen("cmake --build %s -j 8 --target llama-cli llama-bench" % BUILD,
                             shell=True, stdout=lf, stderr=subprocess.STDOUT,
                             env=dict(os.environ, **cfg_env))
        t0 = time.time()
        while p.poll() is None:
            time.sleep(30)
            el = int(time.time() - t0)
            try:
                tail = subprocess.run("tail -1 %s" % LOG, shell=True, capture_output=True, text=True).stdout.strip()[:100]
            except Exception:
                tail = ""
            print("PROGRESS label=build done=3 total=6 value=building-%ds %s" % (el, tail), flush=True)
            if el > 3000:
                p.kill()
                print("BUILD TIMEOUT at 3000s cap (chunk boundary; build is resumable)", flush=True)
                break
        build_rc = p.returncode if p.returncode is not None else -998
    run("tail -15 %s" % LOG, cap=1800)
results["build_rc"] = build_rc

print("PROGRESS label=verify done=4 total=6 value=binaries-check", flush=True)
rc_ls, out_ls = run("ls -la %s/bin/llama-cli %s/bin/llama-bench 2>&1; ls %s/bin 2>/dev/null | head -20" % (BUILD, BUILD, BUILD), cap=1200)
results["binaries_present"] = 1 if ("llama-cli" in out_ls and "llama-bench" in out_ls) else 0

print("PROGRESS label=wrapup done=5 total=6 value=disk-dmesg", flush=True)
run("df -h ~ | tail -1; free -g | head -2; sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", cap=700)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=700)

print("PROGRESS label=done done=6 total=6 value=step2-complete", flush=True)
print("L2RS2 RESULTS " + json.dumps(results), flush=True)
ok = results.get("configure_rc") == 0 and results.get("build_rc") == 0 and results.get("binaries_present") == 1
print("VERDICT L2R-STEP2 " + ("PASS: llama.cpp built with the HIP backend for gfx1010; llama-cli + llama-bench present - step3 is the run proof under HVD=1 (needs a usable model GGUF; step1 found vocab-only GGUFs and an empty /mnt/windows listing)" if ok else "DID NOT COMPLETE - see configure/build rc and log tail above; build dir is resumable"), flush=True)
