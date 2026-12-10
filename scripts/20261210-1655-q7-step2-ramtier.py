import subprocess, json, time, os, re

HOME = "/home/cory"
SRC = os.path.join(HOME, "src/llama.cpp")
BLD_VK = os.path.join(SRC, "build-vulkan")
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1", "label": "R1 CLOSED SUCCESS (test 282): stock torch matmul on 5700 XT via from-source rocBLAS", "state": "done"},
    {"id": "Q1-HIP-retry", "label": "Q1 HIP retry DONE (test 283): HIP 27.3/16.8 t/s, Vulkan 17.4 still wins", "state": "done"},
    {"id": "Q3-RPC-HIP-retry", "label": "Q3 RPC-HIP retry DONE (test 284): RPC-over-HIP 35B works, 13.3/19.2 t/s", "state": "done"},
    {"id": "Q5", "label": "Q5 DONE (tests 285-286): RPC-Vulkan all-VRAM 27B split PROVEN (38.7/18.3, VRAM 7402+7750 MB, RAM delta 20 MB)", "state": "done"},
    {"id": "Q6", "label": "Q6 DONE (test 289): speculative decoding speed-NEGATIVE with verified pairing - plain Gen 21.1 vs spec 9.6 t/s", "state": "done"},
    {"id": "Q7", "label": "Q7 step2 running: step1 (test 290) tier-a disk-mmap Gen 22.4, tier-c RPC 5700-VRAM Gen 20.1 (VRAM 4630+4303 MB); tier-b RAM arm void on invalid --no-mmap flag - step2 finds the correct mmap-off syntax from llama.cpp source and runs the RAM tier at identical settings", "state": "running"},
    {"id": "Q8-Q10", "label": "Q8-Q10 queued", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q7 step1 done/test 290, Q7 step2 running", flush=True)

def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

def mem_avail_mb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except Exception:
        pass
    return 999999

def vram_used():
    rc, out = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'VRAM Total Used'", 30)
    vals = []
    for l in out.splitlines():
        try:
            vals.append(int(l.rsplit(":", 1)[1].strip()) // 1048576)
        except Exception:
            pass
    return vals

print("PROGRESS label=env done=0 total=7 value=header", flush=True)
rc, env = run("uname -r; python3 --version; date; cat /opt/rocm/.info/version 2>/dev/null; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -4", 60)
print("ENV: " + env.replace("\n", " | ")[:500], flush=True)
rc, smi0 = run("rocm-smi --showclocks --showpower 2>/dev/null | head -12; free -m | head -2", 60)
print("SMI_START: " + smi0.replace("\n", " | ")[:600], flush=True)
print("VRAM_START_MB: " + json.dumps(vram_used()), flush=True)
run("pkill -9 -x ggml-rpc-server 2>/dev/null; pkill -9 -x llama-cli 2>/dev/null; sleep 1; echo stray-check-done", 30)

MODEL = "/mnt/win-c/Users/coryo/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
if not os.path.isdir("/mnt/win-c/Users"):
    run("sudo -n mkdir -p /mnt/win-c; sudo -n mount -t ntfs3 -o ro /dev/nvme0n1p3 /mnt/win-c", 120)
print("MODEL_EXISTS=%d" % int(os.path.exists(MODEL)), flush=True)

cli_vk = os.path.join(BLD_VK, "bin/llama-cli")
print("PROGRESS label=mmap-scope done=1 total=7 value=source-grep", flush=True)
rc, grepout = run("grep -rn 'mmap' %s/common/arg.cpp %s/common/common.h 2>/dev/null | head -40" % (SRC, SRC), 60)
print("MMAP_SOURCE: " + grepout.replace("\n", " | ")[:1500], flush=True)
rc, helpout = run(cli_vk + " --help 2>&1", 60)
flags = sorted(set(re.findall(r"--[a-z0-9-]*mmap[a-z0-9-]*", helpout)))
print("MMAP_HELP_FLAGS=" + json.dumps(flags), flush=True)
ctx = []
lines = helpout.splitlines()
for i, l in enumerate(lines):
    if "mmap" in l.lower():
        ctx.extend(lines[max(0, i-1):i+2])
print("MMAP_HELP_CTX: " + " | ".join(x.strip()[:130] for x in ctx[:12]), flush=True)

BASE = ["-ngl", "16", "-t", "12", "-n", "32", "--temp", "0", "-c", "512",
        "--batch-size", "64", "--ubatch-size", "64",
        "-p", "The capital of France is", "--no-display-prompt"]

def run_attempt(label, extra):
    a = {"label": label, "extra": extra}
    logp = os.path.join(HOME, "q7-step2-%s.log" % label)
    cap = 600; guard = 0; t0 = time.time()
    avail0 = mem_avail_mb(); avail_min = avail0; vram_peak = vram_used()
    cmd = [cli_vk, "-m", MODEL, "--device", "Vulkan0"] + extra + BASE
    with open(logp, "w") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        while p.poll() is None:
            el = time.time() - t0
            if el > cap:
                p.kill(); guard = -99; break
            if mem_avail_mb() < 1536:
                p.kill(); guard = -98; break
            avail_min = min(avail_min, mem_avail_mb())
            vu = vram_used()
            if len(vu) == len(vram_peak):
                vram_peak = [max(x, y) for x, y in zip(vram_peak, vu)]
            print("PROGRESS label=%s done=3 total=7 value=running-%ds" % (label, int(el)), flush=True)
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
    a["rc"] = p.returncode if guard == 0 else guard
    a["secs"] = int(time.time() - t0)
    a["mem_used_delta_mb"] = avail0 - avail_min
    a["vram_peak_mb"] = vram_peak
    txt = ""
    try:
        txt = open(logp, errors="ignore").read()
    except Exception:
        pass
    clean = "".join(c if (c.isprintable() or c == "\n") else " " for c in txt)
    a["paris"] = ("Paris" in txt)
    a["rates"] = [l.strip()[:160] for l in clean.splitlines() if "t/s" in l][-3:]
    a["gen_ran"] = bool(a["rates"])
    a["errkeys"] = [l.strip()[:160] for l in clean.splitlines() if ("error" in l.lower() or "invalid" in l.lower() or "out of memory" in l.lower())][:6]
    a["tail"] = clean.replace("\n", " | ")[-300:]
    time.sleep(3)
    return a

candidates = []
for f in flags:
    candidates.append([f])
candidates += [["--no-mmap"], ["--mmap", "false"], ["--mmap=false"], ["--mmap", "0"]]
seen = set(); uniq = []
for c in candidates:
    k = tuple(c)
    if k not in seen:
        seen.add(k); uniq.append(c)
print("CANDIDATES=" + json.dumps(uniq), flush=True)
print("PROGRESS label=ram-tier done=2 total=7 value=candidate-loop", flush=True)
attempts = []
winner = None
for i, cand in enumerate(uniq):
    att = run_attempt("cand%d" % i, cand)
    attempts.append(att)
    print("ATTEMPT " + json.dumps({k: v for k, v in att.items() if k != "tail"})[:700], flush=True)
    if att["rc"] == 0 and att["gen_ran"]:
        winner = att
        break

print("PROGRESS label=state done=6 total=7 value=box-state", flush=True)
rc, smi1 = run("rocm-smi --showclocks --showpower 2>/dev/null | head -12; df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ci 'general protection'", 60)
print("SMI_TAIL: " + smi1.replace("\n", " | ")[:600], flush=True)
res = {"winner_extra": winner["extra"] if winner else None,
       "winner": {k: v for k, v in winner.items() if k != "tail"} if winner else None,
       "attempts": [{k: v for k, v in a.items() if k != "tail"} for a in attempts]}
print("Q7_STEP2 RESULTS " + json.dumps(res)[:1800], flush=True)
print("PROGRESS label=done done=7 total=7 value=step2-complete", flush=True)
print("VERDICT Q7-STEP2: a candidate with rc=0 + rates = the RAM tier run at identical settings (-ngl 16, Vulkan0); its Generation t/s + mem_used_delta vs tier-a 22.4 t/s (RAM delta 10 MB) and tier-c 20.1 t/s (RAM delta 187 MB, test 290) closes Q7. No winning candidate = the RAM tier is blocked-with-reason on this build's CLI (no mmap-off switch), and Q7 closes on the a-vs-c comparison.", flush=True)
