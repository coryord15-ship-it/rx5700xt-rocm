import subprocess, json, time, os

HOME = "/home/cory"
SRC = os.path.join(HOME, "src/llama.cpp")
BLD = os.path.join(SRC, "build-hip-rpc-dual")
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
    {"id": "Q3", "label": "Q3 step9 done/test 259 (diagnosis confirmed: gfx1010-only client segfaults on 9070, RPC works arch-matched); step10 running: dual-arch gfx1010+gfx1201 HIP+RPC build, solo proofs + cross-card RPC arm", "state": "running"},
    {"id": "Q4", "label": "Q4 key register in 5700 VRAM", "state": "queued"},
    {"id": "R1", "label": "R1 rocBLAS from source for gfx1010", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q3 step9 done/test 259, step10 running", flush=True)

def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

def streamed(cmd, logpath, cap, label):
    with open(logpath, "w") as lf:
        p = subprocess.Popen(cmd, shell=True, stdout=lf, stderr=subprocess.STDOUT)
        t0 = time.time()
        while p.poll() is None:
            if time.time() - t0 > cap:
                p.kill()
                return -99
            print(f"PROGRESS label={label} done={int(time.time()-t0)} total={cap} value=running", flush=True)
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
        return p.returncode

print("PROGRESS label=env done=0 total=8 value=header", flush=True)
rc, env = run("uname -r; python3 --version; date; cat /opt/rocm/.info/version 2>/dev/null; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -4", 60)
rc, smi0 = run("rocm-smi --showclocks --showpower 2>/dev/null | head -12", 60)

cfg_log = os.path.join(HOME, "q3-step10-configure.log")
cfg_rc = streamed(f"cmake -S {SRC} -B {BLD} -DGGML_HIP=ON -DGGML_RPC=ON '-DAMDGPU_TARGETS=gfx1010;gfx1201' -DCMAKE_BUILD_TYPE=Release", cfg_log, 600, "configure")
print(f"PROGRESS label=configure done=1 total=8 value=rc={cfg_rc}", flush=True)
rc, cache = run("grep -E 'AMDGPU_TARGETS|GGML_RPC' " + BLD + "/CMakeCache.txt 2>/dev/null | head -6", 30)
print("CACHE: " + cache.replace("\n", " | ")[:400], flush=True)

build_rc = None
build_log = os.path.join(HOME, "q3-step10-build.log")
if cfg_rc == 0:
    build_rc = streamed(f"cmake --build {BLD} -j 12 --target ggml-rpc-server llama-cli", build_log, 3000, "build")
print(f"PROGRESS label=build done=3 total=8 value=rc={build_rc}", flush=True)
bins = {}
for name in ["ggml-rpc-server", "llama-cli"]:
    path = os.path.join(BLD, "bin", name)
    bins[name] = os.path.getsize(path) if os.path.exists(path) else 0
blog_tail = ""
try:
    blog_tail = open(build_log, errors="ignore").read()[-900:]
except Exception:
    pass

rpc_bin = os.path.join(BLD, "bin/ggml-rpc-server")
cli_bin = os.path.join(BLD, "bin/llama-cli")
small = "/home/cory/l2r/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
if not os.path.exists(small):
    rcg, gout = run("find /home/cory -iname '*qwen2.5-0.5b*.gguf' 2>/dev/null | head -2", 120)
    for l in gout.splitlines():
        if l.strip().endswith(".gguf"):
            small = l.strip(); break

def cli_arm(label, hvd, use_rpc, secs_cap=300):
    print(f"PROGRESS label={label} done=5 total=8 value=running", flush=True)
    e = dict(os.environ); e["HIP_VISIBLE_DEVICES"] = hvd
    cmd = [cli_bin, "-m", small, "-ngl", "99", "-n", "16", "--temp", "0",
           "-p", "The capital of France is", "--no-display-prompt"]
    if use_rpc:
        cmd += ["--rpc", "127.0.0.1:50052"]
    logp = os.path.join(HOME, f"q3-step10-{label}.log")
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
if build_rc == 0 and bins.get("llama-cli"):
    arms.append(cli_arm("solo-dual-hvd0", "0", False))
    arms.append(cli_arm("solo-dual-hvd1", "1", False))
    print("PROGRESS label=rpc-cross done=6 total=8 value=starting-server-on-5700", flush=True)
    rpc_arm = {"label": "rpc-cross", "attempted": 0}
    if os.path.exists(rpc_bin):
        env_srv = dict(os.environ); env_srv["HIP_VISIBLE_DEVICES"] = "1"
        srvlog = open(os.path.join(HOME, "q3-step10-rpcserver.log"), "w")
        srv = subprocess.Popen([rpc_bin, "-H", "127.0.0.1", "-p", "50052"], stdout=srvlog, stderr=subprocess.STDOUT, env=env_srv)
        time.sleep(8)
        rpc_arm["server_alive"] = int(srv.poll() is None)
        if srv.poll() is None:
            rpc_arm = cli_arm("rpc-cross", "0", True)
            rpc_arm["attempted"] = 1
        try:
            srv.terminate(); srv.wait(timeout=10)
        except Exception:
            try: srv.kill()
            except Exception: pass
        srvlog.close()
    arms.append(rpc_arm)
else:
    print("PROGRESS label=arms done=6 total=8 value=skipped-build-failed", flush=True)

rc, smi = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[1\\]|Used' | head -4; sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true; df -h / | tail -1", 60)
print("PROGRESS label=done done=8 total=8 value=step10-complete", flush=True)
print("ENV: " + env.replace("\n", " | ")[:300], flush=True)
print("SMI_START: " + smi0.replace("\n", " | ")[:200], flush=True)
print("CFG_RC: " + str(cfg_rc) + " BUILD_RC: " + str(build_rc), flush=True)
print("BUILDLOG_TAIL: " + blog_tail.replace("\n", " | ")[-600:], flush=True)
print("BINS: " + json.dumps(bins), flush=True)
for a in arms:
    print("ARM: " + json.dumps(a)[:700], flush=True)
print("SMI_TAIL: " + smi.replace("\n", " | ")[:300], flush=True)
print("Q3S10 RESULTS " + json.dumps({"cfg_rc": cfg_rc, "build_rc": build_rc, "bins": bins,
      "arms": [{"label": a.get("label"), "rc": a.get("rc"), "paris": a.get("paris"), "secs": a.get("secs")} for a in arms]}), flush=True)
print("VERDICT Q3-STEP10: dual-arch build + cross-card RPC result above", flush=True)
