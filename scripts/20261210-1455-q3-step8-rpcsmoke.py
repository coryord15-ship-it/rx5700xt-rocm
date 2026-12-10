import subprocess, json, time, os

HOME = "/home/cory"
SRC = os.path.join(HOME, "src/llama.cpp")
BLD = os.path.join(SRC, "build-hip-rpc")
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
    {"id": "Q3", "label": "Q3 step7 done/test 257 (ggml-rpc-server built rc=0; smoke skipped on feeder name check); step8 running: small-model RPC smoke with the correct ggml-rpc-server binary", "state": "running"},
    {"id": "Q4", "label": "Q4 key register in 5700 VRAM", "state": "queued"},
    {"id": "R1", "label": "R1 rocBLAS from source for gfx1010", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q3 step7 done/test 257, step8 running", flush=True)

def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

print("PROGRESS label=env done=0 total=5 value=header", flush=True)
rc, env = run("uname -r; python3 --version; date; cat /opt/rocm/.info/version 2>/dev/null; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -4", 60)
rc, smi0 = run("rocm-smi --showclocks --showpower 2>/dev/null | head -12", 60)

rpc_bin = os.path.join(BLD, "bin/ggml-rpc-server")
cli_bin = os.path.join(BLD, "bin/llama-cli")
bins = {}
for name, path in [("ggml-rpc-server", rpc_bin), ("llama-cli", cli_bin)]:
    bins[name] = os.path.getsize(path) if os.path.exists(path) else 0
print("PROGRESS label=bins done=1 total=5 value=checked", flush=True)

small = None
for cand in [os.path.join(HOME, "q1/models/qwen2.5-0.5b-q4km.gguf"),
             os.path.join(HOME, "models/qwen2.5-0.5b-q4km.gguf")]:
    if os.path.exists(cand):
        small = cand; break
if not small:
    rcg, gout = run("find /home/cory -iname '*qwen2.5-0.5b*.gguf' 2>/dev/null | head -4", 120)
    for l in gout.splitlines():
        if l.strip().endswith(".gguf"):
            small = l.strip(); break

smoke = {"attempted": 0}
if bins.get("ggml-rpc-server") and os.path.exists(cli_bin) and small:
    smoke["attempted"] = 1
    smoke["model"] = small
    print("PROGRESS label=rpc-smoke done=2 total=5 value=starting-server-on-5700", flush=True)
    env_srv = dict(os.environ); env_srv["HIP_VISIBLE_DEVICES"] = "1"
    srvlog = open(os.path.join(HOME, "q3-step8-rpcserver.log"), "w")
    srv = subprocess.Popen([rpc_bin, "-H", "127.0.0.1", "-p", "50052"], stdout=srvlog, stderr=subprocess.STDOUT, env=env_srv)
    time.sleep(8)
    smoke["server_alive_after_8s"] = int(srv.poll() is None)
    attempts = []
    if srv.poll() is None:
        tries = [
            ("hip-cli-hvd0", cli_bin, {"HIP_VISIBLE_DEVICES": "0"}, []),
            ("vulkan-cli-vk0", os.path.join(SRC, "build-vulkan/bin/llama-cli"), {}, ["--device", "Vulkan0"]),
        ]
        for label, cli, extra_env, extra_args in tries:
            if not os.path.exists(cli):
                attempts.append({"label": label, "rc": None, "note": "cli missing"}); continue
            print(f"PROGRESS label=rpc-smoke-{label} done=3 total=5 value=running", flush=True)
            env_cli = dict(os.environ); env_cli.update(extra_env)
            cmd = [cli, "-m", small, "--rpc", "127.0.0.1:50052", "-ngl", "99", "-n", "16", "--temp", "0",
                   "-p", "The capital of France is", "--no-display-prompt"] + extra_args
            t0 = time.time()
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env_cli)
                txt = p.stdout + p.stderr
                attempts.append({"label": label, "rc": p.returncode, "secs": int(time.time() - t0),
                                 "paris": ("Paris" in txt),
                                 "rates": [l.strip()[:160] for l in txt.splitlines() if "t/s" in l][-2:],
                                 "tail": txt.replace("\n", " | ")[-300:]})
            except subprocess.TimeoutExpired:
                attempts.append({"label": label, "rc": -99, "secs": int(time.time() - t0)})
            if attempts[-1].get("rc") == 0:
                break
    smoke["attempts"] = attempts
    try:
        srv.terminate(); srv.wait(timeout=10)
    except Exception:
        try: srv.kill()
        except Exception: pass
    srvlog.close()
    try:
        smoke["server_log_tail"] = open(os.path.join(HOME, "q3-step8-rpcserver.log"), errors="ignore").read()[-500:]
    except Exception:
        smoke["server_log_tail"] = ""
else:
    print("PROGRESS label=rpc-smoke done=2 total=5 value=skipped-missing-prereq", flush=True)

rc, smi = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[1\\]|Used' | head -4; sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true; df -h / | tail -1", 60)
print("PROGRESS label=done done=5 total=5 value=step8-complete", flush=True)
print("ENV: " + env.replace("\n", " | ")[:300], flush=True)
print("SMI_START: " + smi0.replace("\n", " | ")[:200], flush=True)
print("BINS: " + json.dumps(bins), flush=True)
print("SMALL_MODEL: " + str(small), flush=True)
print("SMOKE: " + json.dumps(smoke)[:1800], flush=True)
print("SMI_TAIL: " + smi.replace("\n", " | ")[:300], flush=True)
print("Q3S8 RESULTS " + json.dumps({"bins": bins, "small_model": small,
      "smoke_attempted": smoke.get("attempted", 0),
      "server_alive": smoke.get("server_alive_after_8s"),
      "smoke_attempts": [{"label": a.get("label"), "rc": a.get("rc"), "paris": a.get("paris"), "secs": a.get("secs")} for a in smoke.get("attempts", [])]}), flush=True)
print("VERDICT Q3-STEP8: RPC smoke result above", flush=True)
