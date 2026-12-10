import subprocess, json, time, os

HOME = "/home/cory"
SRC = os.path.join(HOME, "src/llama.cpp")
BLD = os.path.join(SRC, "build-hip-rpc-dual")
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1", "label": "R1 CLOSED SUCCESS (test 282): stock torch matmul on 5700 XT via from-source rocBLAS", "state": "done"},
    {"id": "Q1-HIP-retry", "label": "Q1 HIP retry DONE (test 283): HIP -ngl 8 GENERATES Prompt 27.3 / Gen 16.8 t/s - rocBLAS wall broken for llama, but Vulkan 17.4 (test 250) still wins, no server step", "state": "done"},
    {"id": "Q3-RPC-HIP-retry", "label": "Q3 RPC-over-HIP 35B retry running: dual-build server on 5700 with from-source rocBLAS (LD_LIBRARY_PATH side prefix), client on 9070, -ngl 16 -c 512 -b 64 -ub 64 (tests 263-264 died on rocBLAS wall)", "state": "running"},
    {"id": "Q5", "label": "Q5 all-VRAM split queued", "state": "queued"},
    {"id": "Q6-Q10", "label": "Q6-Q10 queued", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q1-HIP retry done/test 283, Q3-RPC-HIP retry running", flush=True)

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

NEWLIB = HOME + "/rocblas-gfx1010-install/lib:/opt/rocm/lib"
print("PROGRESS label=env done=0 total=5 value=header", flush=True)
rc, env = run("uname -r; python3 --version; date; cat /opt/rocm/.info/version 2>/dev/null; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -4", 60)
print("ENV: " + env.replace("\n", " | ")[:500], flush=True)
rc, smi0 = run("rocm-smi --showclocks --showpower 2>/dev/null | head -12; rocm-smi 2>/dev/null | grep -E 'VRAM Total Used' | head -4; free -m | head -2; df -h / | tail -1", 60)
print("SMI_START: " + smi0.replace("\n", " | ")[:700], flush=True)
rc, lddo = run("LD_LIBRARY_PATH=" + NEWLIB + " ldd " + BLD + "/bin/ggml-rpc-server 2>/dev/null | grep -i rocblas; ls -la ~/rocblas-gfx1010-install/lib/librocblas.so.5.10", 60)
print("SERVER_LDD_NEWLIB: " + lddo.replace("\n", " | ")[:400], flush=True)

MODEL = "/mnt/win-c/Users/coryo/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
print("MODEL_EXISTS=%s" % os.path.exists(MODEL), flush=True)
run("pkill -9 -x ggml-rpc-server 2>/dev/null; pkill -9 -x llama-cli 2>/dev/null; sleep 1; echo stray-check-done", 30)

cli_bin = os.path.join(BLD, "bin/llama-cli")
rpc_bin = os.path.join(BLD, "bin/ggml-rpc-server")
bins = {n: (os.path.getsize(os.path.join(BLD, "bin", n)) if os.path.exists(os.path.join(BLD, "bin", n)) else 0) for n in ["llama-cli", "ggml-rpc-server"]}
print("BINS: " + json.dumps(bins), flush=True)

arm = {"label": "rpc-hip-cross-35b-smallbuf-retry", "attempted": 0}
if os.path.exists(MODEL) and bins.get("llama-cli") and bins.get("ggml-rpc-server"):
    env_srv = dict(os.environ); env_srv["HIP_VISIBLE_DEVICES"] = "1"; env_srv["LD_LIBRARY_PATH"] = NEWLIB
    srvlog_path = os.path.join(HOME, "q3-rpchip-retry-rpcserver.log")
    srvlog = open(srvlog_path, "w")
    srv = subprocess.Popen([rpc_bin, "-H", "127.0.0.1", "-p", "50052"], stdout=srvlog, stderr=subprocess.STDOUT, env=env_srv)
    time.sleep(8)
    arm["server_alive"] = int(srv.poll() is None)
    print("PROGRESS label=rpc-hip-retry done=1 total=5 value=server-alive-%s" % arm["server_alive"], flush=True)
    if srv.poll() is None:
        arm["attempted"] = 1
        e = dict(os.environ); e["HIP_VISIBLE_DEVICES"] = "0"
        cmd = [cli_bin, "-m", MODEL, "-ngl", "16", "-t", "12", "-n", "16", "--temp", "0",
               "-c", "512", "--batch-size", "64", "--ubatch-size", "64",
               "-p", "The capital of France is", "--no-display-prompt", "--rpc", "127.0.0.1:50052"]
        logp = os.path.join(HOME, "q3-rpchip-retry-client.log")
        cap = 1200; guard = 0; t0 = time.time()
        with open(logp, "w") as lf:
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=e)
            while p.poll() is None:
                el = time.time() - t0
                if el > cap:
                    p.kill(); guard = -99; break
                if mem_avail_gb() < 1.5:
                    p.kill(); guard = -98; break
                print("PROGRESS label=rpc-hip-retry done=%d total=%d value=running" % (int(el), cap), flush=True)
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
print("Q3RPCHIP_RETRY RESULTS " + json.dumps(res), flush=True)
print("ARM_DETAIL " + json.dumps(arm)[:800], flush=True)
print("PROGRESS label=done done=5 total=5 value=retry-complete", flush=True)
print("VERDICT Q3-RPC-HIP-RETRY: arm rc=0 + gen_ran = RPC-over-HIP at 35B works with from-source rocBLAS (tests 263-264 wall broken); compare Gen vs Vulkan-RPC 19.4 t/s (test 265). Any other rc is the verdict instead.", flush=True)
