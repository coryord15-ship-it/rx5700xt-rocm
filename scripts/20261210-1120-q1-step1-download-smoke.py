import json, os, subprocess, urllib.request

HOME = os.path.expanduser("~")
WORK = os.path.join(HOME, "q1")
MODELS = os.path.join(WORK, "models")
BIN = os.path.join(HOME, "src", "llama.cpp", "build-hip-gfx1010", "bin")
os.makedirs(MODELS, exist_ok=True)
ENVHVD = {"HIP_VISIBLE_DEVICES": "1", "ROCM_PATH": "/opt/rocm", "HIP_PATH": "/opt/rocm"}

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

print("PROGRESS label=queue done=0 total=6 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 11:20 EST",
 "items": [
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144"},
  {"name": "L1 torch probes for gfx1010 (probe 3 source build)", "status": "done", "note": "PARTIAL PASS test 217; stock torch matmul blocked-with-reason"},
  {"name": "L3 library re-verification on Linux", "status": "done", "note": "CLOSED tests 218-221"},
  {"name": "T1 torch matmul via our own GEMM", "status": "done", "note": "SUCCESS tests 223-227"},
  {"name": "L2R llama.cpp Linux retry (HVD=1)", "status": "done", "note": "SUCCESS tests 228-230: pp128 2,368.01 t/s, tg32 342.49 t/s on Qwen2.5-0.5B"},
  {"name": "F1-F20 GitHub package refresh / audits", "status": "done", "note": "F-series SUSPENDED per Cory Q1 priority Dec 10 ~11:13; package v0.1.0-draft, nothing posted"},
  {"name": "Q1 Qwen 4B on Linux (5700 XT, llama.cpp HIP)", "status": "running", "note": "step1 running: HF search + download Qwen 4B-class instruct Q4_K_M GGUF, verify, llama-cli smoke under HVD=1; step2 = bench pp128/tg64 + llama-server left running"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written Q1 step1 running, F-series suspended", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; /opt/rocm/bin/hipcc --version 2>/dev/null | head -3; ls -la %s | head" % BIN, cap=900)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -25", cap=900)

results = {"repo": "", "file": "", "size": 0, "magic_ok": 0, "cli_rc": -1}

print("PROGRESS label=search done=1 total=6 value=hf-api-search-qwen4b", flush=True)
candidates = []
for term in ["Qwen3.5-4B", "Qwen3.5 4B GGUF", "Qwen3-4B-Instruct GGUF", "Qwen3-4B GGUF"]:
    try:
        url = "https://huggingface.co/api/models?search=" + urllib.request.quote(term) + "&limit=30&full=true"
        with urllib.request.urlopen(url, timeout=60) as resp:
            data = json.load(resp)
        for m in data:
            mid = m.get("id", "")
            sibs = [s.get("rfilename", "") for s in m.get("siblings", [])]
            ggufs = [s for s in sibs if s.lower().endswith(".gguf") and "q4_k_m" in s.lower() and "mmproj" not in s.lower()]
            if ggufs:
                candidates.append((mid, ggufs))
                print("CANDIDATE repo=%s files=%s" % (mid, ggufs[:4]), flush=True)
    except Exception as e:
        print("HF_SEARCH_FAIL term=%s err=%s" % (term, e), flush=True)

# preference: Qwen3.5-4B first, then any 4B instruct GGUF
def score(c):
    repo = c[0].lower()
    s = 0
    if "qwen3.5-4b" in repo: s += 100
    if "qwen3.5" in repo: s += 40
    if repo.startswith("qwen/"): s += 20
    if "instruct" in repo: s += 10
    if "gguf" in repo: s += 5
    return s
candidates.sort(key=score, reverse=True)
model = ""
if candidates:
    repo, files = candidates[0]
    fname = sorted(files)[0]
    results["repo"] = repo; results["file"] = fname
    local = os.path.join(MODELS, os.path.basename(fname))
    url = "https://huggingface.co/%s/resolve/main/%s" % (repo, fname)
    print("CHOSEN repo=%s file=%s url=%s" % (repo, fname, url), flush=True)
    if os.path.exists(local) and os.path.getsize(local) > 1000000000:
        model = local
        print("MODEL_ALREADY_PRESENT %s size=%d" % (local, os.path.getsize(local)), flush=True)
    else:
        print("PROGRESS label=download done=2 total=6 value=downloading-4b-gguf", flush=True)
        rc_d, _ = run("curl -sL --max-time 1700 -o %s '%s'; ls -la %s" % (local, url, local), timeout=1800, cap=700)
        if os.path.exists(local) and os.path.getsize(local) > 1000000000:
            model = local
            print("MODEL_DOWNLOADED %s size=%d rc=%d" % (local, os.path.getsize(local), rc_d), flush=True)
        else:
            print("MODEL_DOWNLOAD_FAILED rc=%d size=%s" % (rc_d, os.path.getsize(local) if os.path.exists(local) else 0), flush=True)
else:
    print("NO_CANDIDATES_FOUND on HF API search", flush=True)

if model:
    results["size"] = os.path.getsize(model)
    with open(model, "rb") as f:
        magic = f.read(4)
    results["magic_ok"] = 1 if magic == b"GGUF" else 0
    print("MODEL %s size=%d magic=%r magic_ok=%d" % (model, results["size"], magic, results["magic_ok"]), flush=True)
    with open(os.path.join(WORK, "model.txt"), "w") as f:
        f.write(model + "\n")

if model and results["magic_ok"]:
    print("PROGRESS label=smoke done=3 total=6 value=llama-cli-smoke-hvd1", flush=True)
    rc_c, out_c = run("timeout 280 %s/llama-cli -m '%s' -p 'The capital of France is' -n 32 --temp 0 -ngl 99 --no-warmup 2>&1 | tail -25" % (BIN, model), timeout=300, cap=2400, env_extra=ENVHVD)
    results["cli_rc"] = rc_c
else:
    print("PROGRESS label=smoke done=3 total=6 value=no-model-skip", flush=True)

print("PROGRESS label=wrapup done=4 total=6 value=disk-dmesg", flush=True)
run("df -h ~ | tail -1; free -g | head -2; sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", cap=700)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -20", cap=700)

print("PROGRESS label=done done=5 total=6 value=step1-complete", flush=True)
print("Q1S1 RESULTS " + json.dumps(results), flush=True)
ok = bool(model) and results["magic_ok"] == 1 and results["cli_rc"] == 0
print("VERDICT Q1-STEP1 " + ("PASS: Qwen 4B-class GGUF downloaded+verified, llama-cli smoke generated on the 5700 XT under HVD=1 - step2 is bench + serve" if ok else "DID NOT COMPLETE - see HF candidates / download / smoke rc above"), flush=True)
