import subprocess, json, time, os

HOME = "/home/cory"
SRC = os.path.join(HOME, "src/llama.cpp")
BLD = os.path.join(SRC, "build-vulkan-rpc")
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
    {"id": "Q3", "label": "Q3 step14 done/test 264 (35B HIP-RPC died at first compute on rocBLAS wall); step15 running: Vulkan-backend RPC build + smoke + conditional 35B arm, then Q3 verdict", "state": "running"},
    {"id": "Q4", "label": "Q4 key register in 5700 VRAM", "state": "queued"},
    {"id": "R1", "label": "R1 rocBLAS from source for gfx1010", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q3 step14 done/test 264, step15 running", flush=True)

def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

def mem_avail_gb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576.0
    except Exception:
        pass
    return 99.0

def streamed(cmd, logpath, cap, label, total):
    t0 = time.time()
    with open(logpath, "w") as lf:
        p = subprocess.Popen(cmd, shell=True, stdout=lf, stderr=subprocess.STDOUT)
        while p.poll() is None:
            el = time.time() - t0
            if el > cap:
                p.kill()
                return -99, int(el)
            print(f"PROGRESS label={label} done={int(el)} total={total} value=running", flush=True)
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
    return p.returncode, int(time.time() - t0)

print("PROGRESS label=env done=0 total=7 value=header", flush=True)
rc, env = run("uname -r; python3 --version; date; cat /opt/rocm/.info/version 2>/dev/null; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -4", 60)
print("ENV: " + env.replace("\n", " | ")[:500], flush=True)
rc, smi0 = run("rocm-smi 2>/dev/null | grep -E 'VRAM Total Used' | head -4; free -m | head -2; df -h / | tail -1", 60)
print("SMI_START: " + smi0.replace("\n", " | ")[:500], flush=True)
run("pkill -f ggml-rpc-server; sleep 1; echo stray-cleared", 30)

MODEL35 = "/mnt/win-c/Users/coryo/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
if not os.path.exists(MODEL35):
    run("sudo -n mkdir -p /mnt/win-c; sudo -n mount -t ntfs3 -o ro /dev/nvme0n1p3 /mnt/win-c", 120)
print("MODEL35_EXISTS=%s" % os.path.exists(MODEL35), flush=True)
small = None
for cand in [os.path.join(HOME, "q1/models/qwen2.5-0.5b-q4km.gguf"),
             os.path.join(HOME, "models/qwen2.5-0.5b-q4km.gguf")]:
    if os.path.exists(cand):
        small = cand
        break
if not small:
    rcg, gout = run("find /home/cory -iname '*qwen2.5-0.5b*.gguf' 2>/dev/null | head -4", 120)
    for l in gout.splitlines():
        if l.strip().endswith(".gguf"):
            small = l.strip()
            break
print("SMALL_MODEL: " + str(small), flush=True)

print("PROGRESS label=configure done=1 total=7 value=vulkan-rpc-configure", flush=True)
cfg_rc, cfg_secs = streamed(f"cmake -S {SRC} -B {BLD} -DGGML_VULKAN=ON -DGGML_RPC=ON -DCMAKE_BUILD_TYPE=Release",
                            os.path.join(HOME, "q3-step15-configure.log"), 600, "configure", 600)
print("CFG_RC=%s secs=%s" % (cfg_rc, cfg_secs), flush=True)
rc, cache = run(f"grep -E 'GGML_VULKAN:|GGML_RPC:' {BLD}/CMakeCache.txt 2>/dev/null", 30)
print("CACHE: " + cache.replace("\n", " | ")[:200], flush=True)

build_rc = None; build_secs = 0
if cfg_rc == 0:
    print("PROGRESS label=build done=2 total=7 value=vulkan-rpc-build", flush=True)
    build_rc, build_secs = streamed(f"cmake --build {BLD} --target ggml-rpc-server llama-cli -j 8",
                                    os.path.join(HOME, "q3-step15-build.log"), 2400, "build", 2400)
print("BUILD_RC=%s secs=%s" % (build_rc, build_secs), flush=True)
bins = {n: (os.path.getsize(os.path.join(BLD, "bin", n)) if os.path.exists(os.path.join(BLD, "bin", n)) else 0)
        for n in ["llama-cli", "ggml-rpc-server"]}
print("BINS: " + json.dumps(bins), flush=True)
if build_rc != 0:
    rc, btail = run("tail -c 1500 ~/q3-step15-build.log", 30)
    print("BUILDLOG_TAIL: " + btail.replace("\n", " | ")[:1500], flush=True)

rpc_bin = os.path.join(BLD, "bin/ggml-rpc-server")
cli_bin = os.path.join(BLD, "bin/llama-cli")
rc, helpout = run(f"{rpc_bin} --help 2>&1 | head -30", 30) if bins.get("ggml-rpc-server") else (0, "")
print("RPCHELP: " + helpout.replace("\n", " | ")[:600], flush=True)
srv_args = [rpc_bin, "-H", "127.0.0.1", "-p", "50052"]
if "--device" in helpout:
    srv_args += ["--device", "Vulkan1"]
elif " -d " in helpout or helpout.startswith("-d"):
    srv_args += ["-d", "Vulkan1"]
print("SRV_ARGS: " + " ".join(srv_args), flush=True)

def rpc_arm(label, model, extra, cap):
    arm = {"label": label, "attempted": 0}
    srvlog_path = os.path.join(HOME, f"q3-step15-{label}-server.log")
    srvlog = open(srvlog_path, "w")
    srv = subprocess.Popen(srv_args, stdout=srvlog, stderr=subprocess.STDOUT)
    time.sleep(8)
    arm["server_alive"] = int(srv.poll() is None)
    if srv.poll() is None:
        arm["attempted"] = 1
        cmd = [cli_bin, "-m", model, "-t", "12", "-n", "16", "--temp", "0",
               "-p", "The capital of France is", "--no-display-prompt",
               "--rpc", "127.0.0.1:50052"] + extra
        logp = os.path.join(HOME, f"q3-step15-{label}.log")
        t0 = time.time(); guard = 0
        with open(logp, "w") as lf:
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
            while p.poll() is None:
                el = time.time() - t0
                if el > cap:
                    p.kill(); guard = -99; break
                if mem_avail_gb() < 1.5:
                    p.kill(); guard = -98; break
                print(f"PROGRESS label={label} done={int(el)} total={cap} value=running", flush=True)
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
        arm["rc"] = p.returncode if guard == 0 else guard
        arm["secs"] = int(time.time() - t0)
        txt = ""
        try:
            txt = open(logp, errors="ignore").read()
        except Exception:
            pass
        clean = "".join(c if (c.isprintable() or c == "\n") else " " for c in txt)
        arm["paris"] = ("Paris" in txt)
        arm["rates"] = [l.strip()[:140] for l in clean.splitlines() if "t/s" in l][-2:]
        arm["gen_ran"] = bool(arm["rates"])
        arm["errkeys"] = [l.strip()[:160] for l in clean.splitlines() if ("error" in l.lower() or "out of memory" in l.lower() or "failed" in l.lower())][:6]
    try:
        srv.terminate(); srv.wait(timeout=10)
    except Exception:
        try:
            srv.kill()
        except Exception:
            pass
    try:
        stxt = open(srvlog_path, errors="ignore").read()
        sclean = "".join(c if (c.isprintable() or c == "\n") else " " for c in stxt)
        arm["server_head"] = sclean.replace("\n", " | ")[:400]
        arm["server_errkeys"] = [l.strip()[:160] for l in sclean.splitlines() if ("error" in l.lower() or "out of memory" in l.lower() or "failed" in l.lower())][:6]
    except Exception:
        arm["server_errkeys"] = []
    return arm

smoke = {"attempted": 0}
if bins.get("llama-cli") and bins.get("ggml-rpc-server") and small:
    print("PROGRESS label=smoke done=3 total=7 value=small-model-vulkan-rpc-smoke", flush=True)
    smoke = rpc_arm("vk-rpc-smoke", small, ["-ngl", "99"], 300)
print("SMOKE: " + json.dumps(smoke)[:900], flush=True)

arm35 = {"attempted": 0}
if smoke.get("rc") == 0 and os.path.exists(MODEL35):
    print("PROGRESS label=arm35 done=4 total=7 value=35b-vulkan-rpc-arm", flush=True)
    arm35 = rpc_arm("vk-rpc-35b", MODEL35, ["-ngl", "16", "-c", "512", "--batch-size", "64", "--ubatch-size", "64"], 1200)
print("ARM35: " + json.dumps(arm35)[:900], flush=True)

print("PROGRESS label=state done=6 total=7 value=box-state", flush=True)
rc, smi1 = run("rocm-smi 2>/dev/null | grep -E 'VRAM Total Used' | head -4; df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ci 'general protection'", 60)
print("SMI_TAIL: " + smi1.replace("\n", " | ")[:500], flush=True)
res = {"cfg_rc": cfg_rc, "build_rc": build_rc, "bins": bins,
       "smoke": {k: v for k, v in smoke.items() if k not in ("server_head",)},
       "arm35": {k: v for k, v in arm35.items() if k not in ("server_head",)}}
print("Q3S15 RESULTS " + json.dumps(res), flush=True)
print("PROGRESS label=done done=7 total=7 value=step15-complete", flush=True)
print("VERDICT Q3-STEP15: Vulkan-backend RPC build + smoke + conditional 35B arm in RESULTS above", flush=True)
