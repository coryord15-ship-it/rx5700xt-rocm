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
    {"id": "Q3", "label": "Q3 step6 done/test 256 (step4 build failed on wrong target name: no rule for 'rpc-server'); step7 running: discover real rpc-server target from CMake, build it + llama-cli, conditional small-model RPC smoke", "state": "running"},
    {"id": "Q4", "label": "Q4 key register in 5700 VRAM", "state": "queued"},
    {"id": "R1", "label": "R1 rocBLAS from source for gfx1010", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q3 step6 done/test 256, step7 running", flush=True)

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

print("PROGRESS label=env done=0 total=6 value=header", flush=True)
rc, env = run("uname -r; python3 --version; date; cat /opt/rocm/.info/version 2>/dev/null; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -4", 60)
rc, smi0 = run("rocm-smi --showclocks --showpower 2>/dev/null | head -12", 60)

# Discover the real rpc-server executable target
rc, cm = run("grep -rn -iE 'add_executable\\([^)]*rpc|rpc-server' ~/src/llama.cpp/ggml/src/ggml-rpc/CMakeLists.txt ~/src/llama.cpp/tools/rpc/CMakeLists.txt ~/src/llama.cpp/tools/CMakeLists.txt 2>/dev/null | head -20; echo ---; ls ~/src/llama.cpp/tools/rpc/ 2>/dev/null; ls ~/src/llama.cpp/ggml/src/ggml-rpc/ 2>/dev/null", 60)
rc, allt = run("cmake --build " + BLD + " --target help 2>/dev/null | grep -i rpc", 120)
print("PROGRESS label=discover done=1 total=6 value=target-checked", flush=True)

# Candidate order: an add_executable name found in CMake, else ggml-rpc-server
candidates = []
for tok in ["ggml-rpc-server", "rpc-server"]:
    if tok in allt or tok in cm:
        candidates.append(tok)
if not candidates:
    candidates = ["ggml-rpc-server"]
build_rc = None
built_target = None
build_log = os.path.join(HOME, "q3-step7-build.log")
for cand in candidates:
    built_target = cand
    build_rc = streamed(f"cmake --build {BLD} -j 12 --target {cand} llama-cli", build_log, 2400, "build-" + cand)
    if build_rc == 0:
        break
print(f"PROGRESS label=build done=2 total=6 value=rc={build_rc} target={built_target}", flush=True)

bins = {}
for name in ["rpc-server", "llama-cli"]:
    path = os.path.join(BLD, "bin", name)
    bins[name] = os.path.getsize(path) if os.path.exists(path) else 0
rc, binls = run("ls -la " + BLD + "/bin 2>/dev/null | head -20", 60)
blog_tail = ""
try:
    blog_tail = open(build_log, errors="ignore").read()[-1200:]
except Exception:
    pass

# Conditional small-model RPC smoke (same design as step4)
smoke = {"attempted": 0}
rpc_bin = os.path.join(BLD, "bin/rpc-server")
cli_bin = os.path.join(BLD, "bin/llama-cli")
small = None
rcg, gout = run("find ~/q1 ~/models ~/l2r ~/src/llama.cpp/models -name '*0.5b*.gguf' -o -name '*0.5B*.gguf' 2>/dev/null | head -4", 60)
for l in gout.splitlines():
    if l.strip().endswith(".gguf"):
        small = l.strip(); break
if bins.get("rpc-server") and small:
    smoke["attempted"] = 1
    smoke["model"] = small
    print("PROGRESS label=rpc-smoke done=3 total=6 value=starting-server-on-5700", flush=True)
    env_srv = dict(os.environ); env_srv["HIP_VISIBLE_DEVICES"] = "1"
    srvlog = open(os.path.join(HOME, "q3-step7-rpcserver.log"), "w")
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
                                 "rates": [l.strip()[:160] for l in txt.splitlines() if "t/s" in l][-2:]})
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
        smoke["server_log_tail"] = open(os.path.join(HOME, "q3-step7-rpcserver.log"), errors="ignore").read()[-400:]
    except Exception:
        smoke["server_log_tail"] = ""
else:
    print("PROGRESS label=rpc-smoke done=3 total=6 value=skipped-no-rpc-binary-or-model", flush=True)

rc, smi = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[1\\]|Used' | head -4; sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true; df -h / | tail -1", 60)
print("PROGRESS label=done done=6 total=6 value=step7-complete", flush=True)
print("ENV: " + env.replace("\n", " | ")[:300], flush=True)
print("SMI_START: " + smi0.replace("\n", " | ")[:200], flush=True)
print("CMAKE_RPC: " + cm.replace("\n", " | ")[:700], flush=True)
print("ALL_RPC_TARGETS: " + allt.replace("\n", " | ")[:500], flush=True)
print("BUILD_TARGET: " + str(built_target) + " BUILD_RC: " + str(build_rc), flush=True)
print("BUILDLOG_TAIL: " + blog_tail.replace("\n", " | ")[-700:], flush=True)
print("BINLS: " + binls.replace("\n", " | ")[:400], flush=True)
print("BINS: " + json.dumps(bins), flush=True)
print("SMOKE: " + json.dumps(smoke)[:1200], flush=True)
print("SMI_TAIL: " + smi.replace("\n", " | ")[:300], flush=True)
print("Q3S7 RESULTS " + json.dumps({"build_rc": build_rc, "built_target": built_target, "bins": bins,
      "smoke_attempted": smoke.get("attempted", 0),
      "smoke_attempts": [{"label": a.get("label"), "rc": a.get("rc"), "paris": a.get("paris")} for a in smoke.get("attempts", [])]}), flush=True)
print("VERDICT Q3-STEP7: correct-target RPC build + smoke result above", flush=True)
