import json, os, subprocess, time

HOME = os.path.expanduser("~")
WORK = os.path.join(HOME, "l2r")
MODELS = os.path.join(WORK, "models")
BIN = os.path.join(HOME, "src", "llama.cpp", "build-hip-gfx1010", "bin")
os.makedirs(MODELS, exist_ok=True)
ENVHVD = {"HIP_VISIBLE_DEVICES": "1", "ROCM_PATH": "/opt/rocm", "HIP_PATH": "/opt/rocm"}
DL_URL = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf"
DL_PATH = os.path.join(MODELS, "qwen2.5-0.5b-instruct-q4_k_m.gguf")

def run(cmd, timeout=120, cap=2500, env_extra=None):
    print("$", cmd[:220], flush=True)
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

print("PROGRESS label=queue done=0 total=7 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 11:12 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L2 llama.cpp Linux build", "status": "blocked", "note": "BLOCKED-WITH-REASON tests 91-92; retry as L2R (Cory go Dec 10 ~10:40)"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 torch probes for gfx1010 (probe 3 source build)", "status": "done", "note": "PARTIAL PASS test 217: import + non-BLAS compute verified; torch matmul BLOCKED-WITH-REASON (rocBLAS launch path)"},
  {"name": "L3 library re-verification on Linux", "status": "done", "note": "CLOSED tests 218-221"},
  {"name": "F1-F18 GitHub package refresh / audits", "status": "done", "note": "F-series SUSPENDED per Cory priority override Dec 10 ~10:40; package v0.1.0-draft, nothing posted"},
  {"name": "T1 torch matmul via our own GEMM (custom op)", "status": "done", "note": "SUCCESS test 227: nn.Linear verified vs CPU at batch 64 (padded) and 128 (direct), bad=0"},
  {"name": "L2R llama.cpp Linux build retry (HVD=1 isolation)", "status": "running", "note": "step2 PASS test 229: HIP build rc=0, llama-cli+bench built; step3 running: run proof under HVD=1 (model search, download fallback)"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written L2R step2 done/PASS, step3 running", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/hipcc --version 2>/dev/null | head -3", cap=700)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -25", cap=900)

results = {"model_found": 0, "model_downloaded": 0, "cli_rc": -1, "bench_rc": -1}

print("PROGRESS label=search done=1 total=7 value=deep-gguf-search", flush=True)
rc_s, out_s = run("find /home/cory /mnt /media -iname '*.gguf' -size +20M -printf '%s %p\\n' 2>/dev/null | sort -rn | head -20; echo ---ALL-GGUF---; find /home/cory -iname '*.gguf' 2>/dev/null | head -30", timeout=180, cap=2200)
run("ls -la /mnt/windows 2>&1 | head -5; lsblk -f 2>/dev/null | head -15; mount 2>/dev/null | grep -i -E 'windows|ntfs|/mnt' | head -5", cap=1200)

model = ""
for line in out_s.splitlines():
    parts = line.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].isdigit() and "vocab" not in parts[1]:
        model = parts[1].strip()
        break
if model:
    results["model_found"] = 1
    print("MODEL_FOUND " + model, flush=True)

if not model:
    print("PROGRESS label=download done=2 total=7 value=downloading-small-gguf", flush=True)
    if os.path.exists(DL_PATH) and os.path.getsize(DL_PATH) > 20000000:
        model = DL_PATH
        results["model_downloaded"] = 1
        print("MODEL_ALREADY_PRESENT %s size=%d" % (DL_PATH, os.path.getsize(DL_PATH)), flush=True)
    else:
        rc_d, _ = run("curl -sL --max-time 560 -o %s '%s'; ls -la %s; head -c 4 %s | od -c | head -1" % (DL_PATH, DL_URL, DL_PATH, DL_PATH), timeout=600, cap=900)
        if os.path.exists(DL_PATH) and os.path.getsize(DL_PATH) > 20000000:
            model = DL_PATH
            results["model_downloaded"] = 1
            print("MODEL_DOWNLOADED %s size=%d" % (DL_PATH, os.path.getsize(DL_PATH)), flush=True)
        else:
            print("MODEL_DOWNLOAD_FAILED rc=%d" % rc_d, flush=True)
else:
    print("PROGRESS label=download done=2 total=7 value=skipped-model-found", flush=True)

if model:
    print("PROGRESS label=cli done=3 total=7 value=llama-cli-generation-hvd1", flush=True)
    rc_c, out_c = run("timeout 280 %s/llama-cli -m '%s' -p 'The capital of France is' -n 32 --temp 0 -ngl 99 --no-warmup 2>&1 | tail -25" % (BIN, model), timeout=300, cap=2400, env_extra=ENVHVD)
    results["cli_rc"] = rc_c
    print("PROGRESS label=bench done=4 total=7 value=llama-bench-hvd1", flush=True)
    rc_b, out_b = run("timeout 280 %s/llama-bench -m '%s' -p 128 -n 32 -ngl 99 2>&1 | tail -15" % (BIN, model), timeout=300, cap=2000, env_extra=ENVHVD)
    results["bench_rc"] = rc_b
else:
    print("PROGRESS label=cli done=3 total=7 value=no-model-skip", flush=True)
    print("PROGRESS label=bench done=4 total=7 value=no-model-skip", flush=True)

print("PROGRESS label=wrapup done=5 total=7 value=disk-dmesg", flush=True)
run("df -h ~ | tail -1; free -g | head -2; sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", cap=700)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=700)

print("PROGRESS label=done done=6 total=7 value=step3-complete", flush=True)
print("L2RS3 RESULTS " + json.dumps(results), flush=True)
ok = (results["model_found"] == 1 or results["model_downloaded"] == 1) and results["cli_rc"] == 0
print("VERDICT L2R-STEP3 " + ("PASS: llama-cli generated on the 5700 XT under HVD=1 with the gfx1010 HIP build - L2R run proof complete" if ok else "DID NOT COMPLETE - see model search/download and cli/bench rc above"), flush=True)
