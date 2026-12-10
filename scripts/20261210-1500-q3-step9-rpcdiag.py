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
    {"id": "Q3", "label": "Q3 step8 done/test 258 (RPC smoke failed: HIP client rc=-11 segfault on 9070, Vulkan client has no RPC); step9 running: client-arch diagnosis (solo HVD=1 vs HVD=0, RPC both-on-5700 arm)", "state": "running"},
    {"id": "Q4", "label": "Q4 key register in 5700 VRAM", "state": "queued"},
    {"id": "R1", "label": "R1 rocBLAS from source for gfx1010", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q3 step8 done/test 258, step9 running", flush=True)

def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

print("PROGRESS label=env done=0 total=6 value=header", flush=True)
rc, env = run("uname -r; python3 --version; date; cat /opt/rocm/.info/version 2>/dev/null; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -4", 60)
rc, smi0 = run("rocm-smi --showclocks --showpower 2>/dev/null | head -12", 60)
rc, cache = run("grep -E 'AMDGPU_TARGETS|GGML_RPC|CMAKE_HIP_ARCH' " + BLD + "/CMakeCache.txt 2>/dev/null | head -8", 30)
print("CACHE: " + cache.replace("\n", " | ")[:400], flush=True)

rpc_bin = os.path.join(BLD, "bin/ggml-rpc-server")
cli_bin = os.path.join(BLD, "bin/llama-cli")
small = "/home/cory/l2r/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
if not os.path.exists(small):
    rcg, gout = run("find /home/cory -iname '*qwen2.5-0.5b*.gguf' 2>/dev/null | head -2", 120)
    for l in gout.splitlines():
        if l.strip().endswith(".gguf"):
            small = l.strip(); break

def cli_arm(label, hvd, use_rpc, secs_cap=180):
    print(f"PROGRESS label={label} done=2 total=6 value=running", flush=True)
    e = dict(os.environ); e["HIP_VISIBLE_DEVICES"] = hvd
    cmd = [cli_bin, "-m", small, "-ngl", "99", "-n", "16", "--temp", "0",
           "-p", "The capital of France is", "--no-display-prompt"]
    if use_rpc:
        cmd += ["--rpc", "127.0.0.1:50052"]
    logp = os.path.join(HOME, f"q3-step9-{label}.log")
    t0 = time.time()
    try:
        with open(logp, "w") as lf:
            p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=secs_cap, env=e)
        rcx = p.returncode
    except subprocess.TimeoutExpired:
        rcx = -99
    secs = int(time.time() - t0)
    txt = ""
    try:
        txt = open(logp, errors="ignore").read()
    except Exception:
        pass
    clean = "".join(c if (c.isprintable() or c == "\n") else " " for c in txt)
    rates = [l.strip()[:140] for l in clean.splitlines() if "t/s" in l][-2:]
    return {"label": label, "hvd": hvd, "rpc": int(use_rpc), "rc": rcx, "secs": secs,
            "paris": ("Paris" in txt), "rates": rates, "tail": clean.replace("\n", " | ")[-260:]}

arms = []
arms.append(cli_arm("solo-hvd1", "1", False))
arms.append(cli_arm("solo-hvd0", "0", False))

print("PROGRESS label=rpc-both5700 done=4 total=6 value=starting-server", flush=True)
rpc_arm = {"label": "rpc-both5700", "attempted": 0}
if os.path.exists(rpc_bin):
    env_srv = dict(os.environ); env_srv["HIP_VISIBLE_DEVICES"] = "1"
    srvlog = open(os.path.join(HOME, "q3-step9-rpcserver.log"), "w")
    srv = subprocess.Popen([rpc_bin, "-H", "127.0.0.1", "-p", "50052"], stdout=srvlog, stderr=subprocess.STDOUT, env=env_srv)
    time.sleep(8)
    rpc_arm["server_alive"] = int(srv.poll() is None)
    if srv.poll() is None:
        rpc_arm = cli_arm("rpc-both5700", "1", True)
        rpc_arm["attempted"] = 1
    try:
        srv.terminate(); srv.wait(timeout=10)
    except Exception:
        try: srv.kill()
        except Exception: pass
    srvlog.close()
arms.append(rpc_arm)

rc, smi = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[1\\]|Used' | head -4; sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true; df -h / | tail -1", 60)
print("PROGRESS label=done done=6 total=6 value=step9-complete", flush=True)
print("ENV: " + env.replace("\n", " | ")[:300], flush=True)
print("SMI_START: " + smi0.replace("\n", " | ")[:200], flush=True)
for a in arms:
    print("ARM: " + json.dumps(a)[:700], flush=True)
print("SMI_TAIL: " + smi.replace("\n", " | ")[:300], flush=True)
print("Q3S9 RESULTS " + json.dumps({"cache": cache.replace("\n", " ")[:200],
      "arms": [{"label": a.get("label"), "rc": a.get("rc"), "paris": a.get("paris"), "secs": a.get("secs")} for a in arms]}), flush=True)
print("VERDICT Q3-STEP9: client-arch diagnosis above", flush=True)
