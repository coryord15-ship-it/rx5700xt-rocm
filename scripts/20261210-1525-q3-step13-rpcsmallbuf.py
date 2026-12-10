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
    {"id": "Q3", "label": "Q3 step12 done/test 262 (35B RPC load OOM: 1.50 GiB compute buffer on 5700); step13 running: RPC fix arm -c 512 -b 64 -ub 64, then Q3 verdict", "state": "running"},
    {"id": "Q4", "label": "Q4 key register in 5700 VRAM", "state": "queued"},
    {"id": "R1", "label": "R1 rocBLAS from source for gfx1010", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q3 step12 done/test 262, step13 running", flush=True)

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

print("PROGRESS label=env done=0 total=5 value=header", flush=True)
rc, env = run("uname -r; python3 --version; date; cat /opt/rocm/.info/version 2>/dev/null; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -4", 60)
print("ENV: " + env.replace("\n", " | ")[:500], flush=True)
rc, smi0 = run("rocm-smi --showclocks --showpower 2>/dev/null | head -12; rocm-smi 2>/dev/null | grep -E 'VRAM Total Used' | head -4; free -m | head -2; df -h / | tail -1", 60)
print("SMI_START: " + smi0.replace("\n", " | ")[:700], flush=True)

MODEL = "/mnt/win-c/Users/coryo/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
if not os.path.exists(MODEL):
    run("sudo -n mkdir -p /mnt/win-c; sudo -n mount -t ntfs3 -o ro /dev/nvme1n1p3 /mnt/win-c", 120)
print("MODEL_EXISTS=%s" % os.path.exists(MODEL), flush=True)
run("pkill -f ggml-rpc-server; sleep 1; echo stray-check-done", 30)

cli_bin = os.path.join(BLD, "bin/llama-cli")
rpc_bin = os.path.join(BLD, "bin/ggml-rpc-server")
bins = {n: (os.path.getsize(os.path.join(BLD, "bin", n)) if os.path.exists(os.path.join(BLD, "bin", n)) else 0) for n in ["llama-cli", "ggml-rpc-server"]}
print("BINS: " + json.dumps(bins), flush=True)

arm = {"label": "rpc-cross-35b-smallbuf", "attempted": 0}
if os.path.exists(MODEL) and bins.get("llama-cli") and bins.get("ggml-rpc-server"):
    env_srv = dict(os.environ); env_srv["HIP_VISIBLE_DEVICES"] = "1"
    srvlog_path = os.path.join(HOME, "q3-step13-rpcserver.log")
    srvlog = open(srvlog_path, "w")
    srv = subprocess.Popen([rpc_bin, "-H", "127.0.0.1", "-p", "50052"], stdout=srvlog, stderr=subprocess.STDOUT, env=env_srv)
    time.sleep(8)
    arm["server_alive"] = int(srv.poll() is None)
    print("PROGRESS label=rpc-smallbuf done=1 total=5 value=server-alive-%s" % arm["server_alive"], flush=True)
    if srv.poll() is None:
        arm["attempted"] = 1
        e = dict(os.environ); e["HIP_VISIBLE_DEVICES"] = "0"
        cmd = [cli_bin, "-m", MODEL, "-ngl", "16", "-t", "12", "-n", "16", "--temp", "0",
               "-c", "512", "--batch-size", "64", "--ubatch-size", "64",
               "-p", "The capital of France is", "--no-display-prompt", "--rpc", "127.0.0.1:50052"]
        logp = os.path.join(HOME, "q3-step13-rpc-cross-35b-smallbuf.log")
        cap = 1200; guard = 0; t0 = time.time()
        with open(logp, "w") as lf:
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=e)
            while p.poll() is None:
                el = time.time() - t0
                if el > cap:
                    p.kill(); guard = -99; break
                if mem_avail_gb() < 1.5:
                    p.kill(); guard = -98; break
                print(f"PROGRESS label=rpc-smallbuf done={int(el)} total={cap} value=running", flush=True)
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
        arm["errkeys"] = [l.strip()[:160] for l in clean.splitlines() if ("error" in l.lower() or "out of memory" in l.lower() or "failed to allocate" in l.lower())][:6]
        arm["tail"] = clean.replace("\n", " | ")[-300:]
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
        arm["server_errkeys"] = [l.strip()[:160] for l in sclean.splitlines() if ("error" in l.lower() or "out of memory" in l.lower() or "alloc" in l.lower())][:6]
    except Exception:
        arm["server_errkeys"] = []
else:
    print("SKIPPED: model or binaries missing", flush=True)

print("PROGRESS label=state done=4 total=5 value=box-state", flush=True)
rc, smi1 = run("rocm-smi --showclocks --showpower 2>/dev/null | head -12; rocm-smi 2>/dev/null | grep -E 'VRAM Total Used' | head -4; df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ci 'general protection'", 60)
print("SMI_TAIL: " + smi1.replace("\n", " | ")[:700], flush=True)
res = {"bins": bins, "model_exists": os.path.exists(MODEL), "arm": {k: v for k, v in arm.items() if k != "tail"}}
print("Q3S13 RESULTS " + json.dumps(res), flush=True)
print("ARM_DETAIL " + json.dumps(arm)[:800], flush=True)
print("PROGRESS label=done done=5 total=5 value=step13-complete", flush=True)
print("VERDICT Q3-STEP13: 35B RPC small-buffer fix arm in RESULTS above", flush=True)
