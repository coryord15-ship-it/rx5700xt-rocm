import subprocess, json, time, os, sys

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
    {"id": "Q3", "label": "Q3 step3 done/test 253 (no rpc-server binary, GGML_RPC=OFF both builds, smoke skipped); step4 running: build rpc-server (GGML_RPC=ON, gfx1010) in build-hip-rpc + conditional small-model RPC smoke", "state": "running"},
    {"id": "Q4", "label": "Q4 key register in 5700 VRAM", "state": "queued"},
    {"id": "R1", "label": "R1 rocBLAS from source for gfx1010", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q3 step3 done/test 253, step4 running", flush=True)

def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

def streamed(cmd, logpath, cap, label):
    """Run cmd streaming nothing but PROGRESS heartbeats; full output to logpath. Returns rc."""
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

print("PROGRESS label=env done=0 total=5 value=header", flush=True)
rc, env = run("uname -r; python3 --version; date; cat /opt/rocm/.info/version 2>/dev/null || /opt/rocm/bin/rocminfo 2>/dev/null | grep -m1 'Runtime Version'; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -4", 60)
rc, smi0 = run("rocm-smi --showclocks --showpower 2>/dev/null | head -20", 60)

# RPC source inventory (compact, kept for the tail)
rc, rpcsrc = run("find ~/src/llama.cpp/ggml/src ~/src/llama.cpp/examples ~/src/llama.cpp/tools -maxdepth 2 -iname '*rpc*' 2>/dev/null | head -12; grep -rn 'GGML_RPC' ~/src/llama.cpp/ggml/CMakeLists.txt ~/src/llama.cpp/CMakeLists.txt 2>/dev/null | head -4", 60)
print("PROGRESS label=inventory done=1 total=5 value=rpc-source-checked", flush=True)

# Configure a SEPARATE build dir with RPC on (existing builds untouched)
cfg_log = os.path.join(HOME, "q3-step4-configure.log")
cfg_rc = streamed(f"cmake -S {SRC} -B {BLD} -DGGML_HIP=ON -DGGML_RPC=ON -DAMDGPU_TARGETS=gfx1010 -DCMAKE_BUILD_TYPE=Release", cfg_log, 600, "configure")
print(f"PROGRESS label=configure done=2 total=5 value=rc={cfg_rc}", flush=True)

build_rc = None
if cfg_rc == 0:
    bld_log = os.path.join(HOME, "q3-step4-build.log")
    build_rc = streamed(f"cmake --build {BLD} -j 12 --target rpc-server llama-cli", bld_log, 2400, "build")
print(f"PROGRESS label=build done=3 total=5 value=rc={build_rc}", flush=True)

rpc_bin = os.path.join(BLD, "bin/rpc-server")
cli_bin = os.path.join(BLD, "bin/llama-cli")
bins = {}
for name, path in [("rpc-server", rpc_bin), ("llama-cli", cli_bin)]:
    bins[name] = os.path.getsize(path) if os.path.exists(path) else 0

# Conditional small-model RPC smoke: server on 5700 (HVD=1), clients tried in order
smoke = {"attempted": 0}
small = None
for cand in [os.path.join(HOME, "q1/models/qwen2.5-0.5b-q4km.gguf"), os.path.join(HOME, "models/qwen2.5-0.5b-q4km.gguf")]:
    if os.path.exists(cand):
        small = cand; break
if small is None:
    rcg, gout = run("find ~/q1 ~/models ~/l2r -name '*0.5b*.gguf' -o -name '*0.5B*.gguf' 2>/dev/null | head -4", 60)
    for l in gout.splitlines():
        if l.strip().endswith(".gguf"):
            small = l.strip(); break

if bins.get("rpc-server") and small:
    smoke["attempted"] = 1
    smoke["model"] = small
    print("PROGRESS label=rpc-smoke done=4 total=5 value=starting-server-on-5700", flush=True)
    env_srv = dict(os.environ); env_srv["HIP_VISIBLE_DEVICES"] = "1"
    srvlog = open(os.path.join(HOME, "q3-step4-rpcserver.log"), "w")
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
                                 "tail": txt.strip().splitlines()[-2:] if txt.strip() else []})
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
        smoke["server_log_tail"] = open(os.path.join(HOME, "q3-step4-rpcserver.log"), errors="ignore").read()[-500:]
    except Exception:
        smoke["server_log_tail"] = ""
else:
    print("PROGRESS label=rpc-smoke done=4 total=5 value=skipped-no-rpc-binary-or-model", flush=True)

rc, smi = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[1\\]|Used' | head -4; rocm-smi --showclocks --showpower 2>/dev/null | head -8; sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", 60)
print("PROGRESS label=done done=5 total=5 value=step4-complete", flush=True)
print("ENV: " + env.replace("\n", " | ")[:350], flush=True)
print("SMI_START: " + smi0.replace("\n", " | ")[:250], flush=True)
print("RPCSRC: " + rpcsrc.replace("\n", " | ")[:500], flush=True)
print("CFG_RC: " + str(cfg_rc) + " BUILD_RC: " + str(build_rc), flush=True)
print("BINS: " + json.dumps(bins), flush=True)
print("SMOKE: " + json.dumps(smoke)[:1500], flush=True)
print("SMI_TAIL: " + smi.replace("\n", " | ")[:300], flush=True)
print("Q3S4 RESULTS " + json.dumps({"cfg_rc": cfg_rc, "build_rc": build_rc, "bins": bins,
      "smoke_attempted": smoke.get("attempted", 0),
      "smoke_attempts": [{"label": a.get("label"), "rc": a.get("rc"), "paris": a.get("paris")} for a in smoke.get("attempts", [])]}), flush=True)
print("VERDICT Q3-STEP4: RPC build result above; smoke attempts in SMOKE if attempted", flush=True)
