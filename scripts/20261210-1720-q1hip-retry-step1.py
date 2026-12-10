import subprocess, json, time, os

HOME = "/home/cory"
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1", "label": "R1 CLOSED SUCCESS (test 282): stock torch matmul on 5700 XT via from-source rocBLAS - SMALL64 bad=0, VERIFY512 maxerr 9.801e-05 bad=0, TIMING1024 4,386.2 GFLOPS", "state": "done"},
    {"id": "Q1-HIP-retry", "label": "Q1 HIP retry step1 running: 35B HIP -ngl 8 arm (tests 238/250 died on rocBLAS wall) with from-source rocBLAS in LD_LIBRARY_PATH, shards in place from /mnt/win-c, RAM guard, 1200 s cap", "state": "running"},
    {"id": "Q3-RPC-HIP-retry", "label": "Q3 RPC-over-HIP 35B retry queued (after Q1-HIP)", "state": "queued"},
    {"id": "Q5", "label": "Q5 all-VRAM split queued", "state": "queued"},
    {"id": "Q6-Q10", "label": "Q6-Q10 queued", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: R1 done/test 282, Q1-HIP retry step1 running", flush=True)

MODELDIR = "/mnt/win-c/Users/coryo/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF"
MODEL = os.path.join(MODELDIR, "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
EXPECT = {"Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf": 23664328800,
          "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf": 11520258240}
BIN = os.path.join(HOME, "src/llama.cpp/build-hip-gfx1010/bin/llama-cli")
NEWLIB = HOME + "/rocblas-gfx1010-install/lib:/opt/rocm/lib"

def run(cmd, timeout=120, tail=3000, env=None):
    print("$ " + cmd, flush=True)
    e = dict(os.environ)
    if env:
        e.update(env)
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        out = (p.stdout + p.stderr).strip()
        print(out[-tail:] if out else "(no output)", flush=True)
        print("rc=%d" % p.returncode, flush=True)
        return p.returncode, out
    except subprocess.TimeoutExpired:
        print("TIMEOUT after %ds" % timeout, flush=True)
        return -99, ""

def mem_avail_kb():
    try:
        with open("/proc/meminfo") as f:
            for ln in f:
                if ln.startswith("MemAvailable:"):
                    return int(ln.split()[1])
    except Exception:
        pass
    return -1

print("PROGRESS label=env done=0 total=6 value=header", flush=True)
run("uname -r; python3 --version; cat /opt/rocm/.info/version 2>/dev/null; date; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -8; ls -la " + BIN + " 2>/dev/null; ls -la ~/rocblas-gfx1010-install/lib/librocblas.so.5.10", 120)

print("PROGRESS label=stray done=1 total=6 value=stray-check", flush=True)
run("ps -C llama-cli,llama-server,ggml-rpc-server -o pid,stat,rss,comm 2>/dev/null | head; pkill -9 -x llama-cli 2>/dev/null; pkill -9 -x llama-server 2>/dev/null; sleep 2; echo STRAY_AFTER=$(ps -C llama-cli,llama-server -o pid= 2>/dev/null | wc -l); free -m | head -2", 60)

print("PROGRESS label=shards done=2 total=6 value=shard-size-verify", flush=True)
ok = 1
for name, want in EXPECT.items():
    pth = os.path.join(MODELDIR, name)
    got = os.path.getsize(pth) if os.path.exists(pth) else -1
    print("SHARD %s got=%d want=%d match=%s" % (name, got, want, got == want), flush=True)
    if got != want:
        ok = 0
print("SHARDS_OK=%d" % ok, flush=True)
run("LD_LIBRARY_PATH=" + NEWLIB + " ldd " + BIN + " 2>/dev/null | grep -i rocblas; echo ---noenv---; ldd " + BIN + " 2>/dev/null | grep -i rocblas", 60)

arm = {"rc": None, "secs": 0, "paris": False, "guard": 0}
if ok and os.path.exists(BIN):
    print("PROGRESS label=hip-arm done=3 total=6 value=ngl8-HIP-fromsource-rocblas", flush=True)
    os.makedirs(os.path.join(HOME, "q1"), exist_ok=True)
    logf = os.path.join(HOME, "q1/r1retry-hip-ngl8.log")
    env = dict(os.environ)
    env["HIP_VISIBLE_DEVICES"] = "1"
    env["LD_LIBRARY_PATH"] = NEWLIB
    cmd = [BIN, "-m", MODEL, "-ngl", "8", "-t", "12", "-n", "16", "--temp", "0",
           "-p", "The capital of France is", "--no-display-prompt"]
    print("$ HIP_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=<side prefix> " + " ".join(cmd), flush=True)
    with open(logf, "w") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        t0 = time.time()
        timed_out = False
        while p.poll() is None:
            time.sleep(15)
            el = time.time() - t0
            avail = mem_avail_kb()
            print("PROGRESS label=hip-ngl8 done=3 total=6 value=elapsed-%ds-memavail-%dMB" % (int(el), avail // 1024), flush=True)
            if 0 <= avail < 1500000:
                print("RAM_GUARD TRIPPED MemAvailable=%d kB" % avail, flush=True)
                arm["guard"] = 1
                p.kill()
                break
            if el > 1200:
                print("ARM TIMEOUT after 1200s", flush=True)
                timed_out = True
                p.kill()
                break
        try:
            rc = p.wait(timeout=15)
        except Exception:
            p.kill()
            rc = -98
    run("pkill -9 -x llama-cli 2>/dev/null; sleep 2; echo cleaned", 30)
    if timed_out:
        rc = -99
    if arm["guard"]:
        rc = -97
    arm["rc"] = rc
    arm["secs"] = round(time.time() - t0)
    tail = ""
    try:
        with open(logf, errors="replace") as f:
            tail = f.read()[-3500:]
    except Exception as ex:
        tail = "(log read failed: %s)" % ex
    print("LOG_TAIL:\n" + tail, flush=True)
    arm["paris"] = "Paris" in tail
    print("HIP_ARM rc=%s secs=%s paris=%s guard=%s" % (arm["rc"], arm["secs"], arm["paris"], arm["guard"]), flush=True)
else:
    print("ARM SKIPPED: shards_ok=%d bin_exists=%s" % (ok, os.path.exists(BIN)), flush=True)

print("PROGRESS label=smi done=4 total=6 value=rocm-smi-end", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -8; /opt/rocm/bin/rocm-smi --showmeminfo vram 2>/dev/null | head -12; free -m | head -2", 120)

print("PROGRESS label=dmesg done=5 total=6 value=dmesg-check", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", 60)

print("Q1HIP_RETRY RESULTS " + json.dumps({"shards_ok": ok, "arm": arm}), flush=True)
print("VERDICT Q1-HIP-RETRY-STEP1: HIP_ARM rc=0 above = the 35B HIP -ngl 8 arm GENERATES with from-source rocBLAS (the tests 238/250 rocBLAS wall is broken for llama too); rates are in the log tail. Any other rc is the verdict instead.", flush=True)
