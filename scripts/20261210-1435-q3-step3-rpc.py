import subprocess, json, time, os

HOME = "/home/cory"
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "L0-L4", "label": "L0-L4 monitors/HIP-isolation/torch-partial/Tensile+custom GEMM capstone 5,963 GFLOPS", "state": "done"},
    {"id": "L5b", "label": "Watch page v1.4", "state": "done"},
    {"id": "F1-F19", "label": "F-series package refresh (MIT, 0.1.0-draft)", "state": "done"},
    {"id": "T1", "label": "Torch matmul via own GEMM - CLOSED SUCCESS (tests 223-227)", "state": "done"},
    {"id": "L2R", "label": "llama.cpp Linux retry - CLOSED SUCCESS (tests 228-230)", "state": "done"},
    {"id": "Q1", "label": "Q1 Qwen4-35B split-run - NVMe retry test 250: Vulkan ngl8 PASS (26.3/17.4 t/s), HIP blocked on rocBLAS wall", "state": "done"},
    {"id": "Q2", "label": "Q2 stash pretest - CLOSED SUCCESS (test 249, IPC stash 14.47 GB/s)", "state": "done"},
    {"id": "Q3", "label": "Q3 step2 done/test 252 (35B Vulkan ngl16: vk1-solo prompt 48.2/gen 18.6, vk0-solo 12.7/17.6, both-cards 9.8/8.5 - dual split loses at ngl16); step3 running: RPC inventory tail-safe + conditional small-model RPC smoke", "state": "running"},
    {"id": "Q4", "label": "Q4 key register in 5700 VRAM", "state": "queued"},
    {"id": "R1", "label": "R1 rocBLAS from source for gfx1010", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q3 step2 done/test 252, step3 running", flush=True)

def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

print("PROGRESS label=env done=0 total=4 value=header", flush=True)
rc, env = run("uname -r; python3 --version; date; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:' | head -6", 60)

# --- RPC inventory (kept in variables, printed at END so the tail cannot lose it) ---
rc1, find_out = run("find ~/src/llama.cpp/build-hip-gfx1010/bin ~/src/llama.cpp/build-vulkan/bin -maxdepth 1 -type f 2>/dev/null | sort", 60)
bins = [l.split("/")[-2] + "/" + l.split("/")[-1] for l in find_out.splitlines() if l.strip()]
rpc_bins = [b for b in bins if "rpc" in b.lower()]
rc2, cache_hip = run("grep -iE 'GGML_RPC|LLAMA_RPC' ~/src/llama.cpp/build-hip-gfx1010/CMakeCache.txt 2>/dev/null | head -5; echo ---; grep -iE 'GGML_RPC|LLAMA_RPC' ~/src/llama.cpp/build-vulkan/CMakeCache.txt 2>/dev/null | head -5", 60)
rc3, help_rpc = run("~/src/llama.cpp/build-hip-gfx1010/bin/llama-cli --help 2>&1 | grep -iE 'rpc' | head -6; echo ===VK===; ~/src/llama.cpp/build-vulkan/bin/llama-cli --help 2>&1 | grep -iE 'rpc' | head -6", 120)

print("PROGRESS label=inventory done=1 total=4 value=rpc-inventory-captured", flush=True)

# --- Conditional small-model RPC smoke: HIP rpc-server on the 5700 (HVD=1), HIP client on the 9070 (HVD=0) ---
smoke = {"attempted": 0}
hip_rpc_server = os.path.join(HOME, "src/llama.cpp/build-hip-gfx1010/bin/rpc-server")
hip_cli = os.path.join(HOME, "src/llama.cpp/build-hip-gfx1010/bin/llama-cli")
small = None
for cand in [os.path.join(HOME, "q1/models/qwen2.5-0.5b-q4km.gguf"),
             os.path.join(HOME, "models/qwen2.5-0.5b-q4km.gguf")]:
    if os.path.exists(cand):
        small = cand
        break
if small is None:
    rcg, gout = run("find ~/q1 ~/models ~/src/llama.cpp -name '*0.5B*.gguf' -o -name '*0.5b*.gguf' 2>/dev/null | head -4", 60)
    for l in gout.splitlines():
        if l.strip().endswith(".gguf"):
            small = l.strip(); break

if os.path.exists(hip_rpc_server) and os.path.exists(hip_cli) and small:
    smoke["attempted"] = 1
    smoke["model"] = small
    print("PROGRESS label=rpc-smoke done=2 total=4 value=starting-rpc-server-on-5700", flush=True)
    env_srv = dict(os.environ); env_srv["HIP_VISIBLE_DEVICES"] = "1"
    srvlog = open("/home/cory/q3-step3-rpcserver.log", "w")
    srv = subprocess.Popen([hip_rpc_server, "-H", "127.0.0.1", "-p", "50052"], stdout=srvlog, stderr=subprocess.STDOUT, env=env_srv)
    time.sleep(8)
    smoke["server_alive_after_8s"] = int(srv.poll() is None)
    if srv.poll() is None:
        env_cli = dict(os.environ); env_cli["HIP_VISIBLE_DEVICES"] = "0"
        cmd = [hip_cli, "-m", small, "--rpc", "127.0.0.1:50052", "-ngl", "99", "-n", "16", "--temp", "0",
               "-p", "The capital of France is", "--no-display-prompt"]
        t0 = time.time()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env_cli)
            txt = p.stdout + p.stderr
            smoke["client_rc"] = p.returncode
            smoke["secs"] = int(time.time() - t0)
            smoke["paris"] = ("Paris" in txt)
            smoke["rates"] = [l.strip()[:200] for l in txt.splitlines() if "t/s" in l][-3:]
        except subprocess.TimeoutExpired:
            smoke["client_rc"] = -99; smoke["secs"] = int(time.time() - t0)
    try:
        srv.terminate(); srv.wait(timeout=10)
    except Exception:
        try: srv.kill()
        except Exception: pass
    srvlog.close()
    try:
        smoke["server_log_tail"] = open("/home/cory/q3-step3-rpcserver.log", errors="ignore").read()[-600:]
    except Exception:
        smoke["server_log_tail"] = ""
else:
    print("PROGRESS label=rpc-smoke done=2 total=4 value=skipped-no-rpc-server-or-model", flush=True)

rc4, smi = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[1\\]|Used' | head -4; sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", 60)

print("PROGRESS label=done done=4 total=4 value=step3-complete", flush=True)
print("ENV: " + env.replace("\n", " | ")[:300], flush=True)
print("BINS: " + json.dumps(bins), flush=True)
print("RPC_BINS: " + json.dumps(rpc_bins), flush=True)
print("CACHE_RPC: " + cache_hip.replace("\n", " | ")[:400], flush=True)
print("HELP_RPC: " + help_rpc.replace("\n", " | ")[:500], flush=True)
print("SMOKE: " + json.dumps(smoke)[:1200], flush=True)
print("SMI_TAIL: " + smi.replace("\n", " | ")[:300], flush=True)
print("Q3S3 RESULTS " + json.dumps({"rpc_bins": rpc_bins, "smoke_attempted": smoke.get("attempted", 0),
      "smoke_client_rc": smoke.get("client_rc"), "smoke_paris": smoke.get("paris")}), flush=True)
print("VERDICT Q3-STEP3: RPC inventory above (printed last, tail-safe); smoke result in SMOKE if attempted", flush=True)
