import subprocess, json, time, os

HOME = "/home/cory"
SRC = os.path.join(HOME, "src/llama.cpp")
BLD = os.path.join(SRC, "build-vulkan")
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1", "label": "R1 CLOSED SUCCESS (test 282): stock torch matmul on 5700 XT via from-source rocBLAS", "state": "done"},
    {"id": "Q1-HIP-retry", "label": "Q1 HIP retry DONE (test 283): HIP 27.3/16.8 t/s, Vulkan 17.4 still wins", "state": "done"},
    {"id": "Q3-RPC-HIP-retry", "label": "Q3 RPC-HIP retry DONE (test 284): RPC-over-HIP 35B works, 13.3/19.2 t/s", "state": "done"},
    {"id": "Q5", "label": "Q5 DONE (tests 285-286): RPC-Vulkan all-VRAM 27B split PROVEN (38.7/18.3, VRAM 7402+7750 MB, RAM delta 20 MB); in-process arm 51.7/20.6 VRAM sampler missed load", "state": "done"},
    {"id": "Q6", "label": "Q6 step2 done (test 288): vocab pairing VERIFIED (both n_tokens=496645, tok_sha c90f4a1de9c11f97). Step3 running: plain baseline vs speculative (draft-simple + Qwen3.5-4B draft) at identical settings, Vulkan split, acceptance + tg compared", "state": "running"},
    {"id": "Q7-Q10", "label": "Q7-Q10 queued", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q6 step2 done/test 288, Q6 step3 running", flush=True)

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

print("PROGRESS label=env done=0 total=7 value=header", flush=True)
rc, env = run("uname -r; python3 --version; date; cat /opt/rocm/.info/version 2>/dev/null; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -4", 60)
print("ENV: " + env.replace("\n", " | ")[:500], flush=True)
rc, smi0 = run("rocm-smi --showclocks --showpower 2>/dev/null | head -12; free -m | head -2", 60)
print("SMI_START: " + smi0.replace("\n", " | ")[:600], flush=True)
run("pkill -9 -x llama-cli 2>/dev/null; sleep 1; echo stray-check-done", 30)

TARGET = "/mnt/win-c/Users/coryo/.lmstudio/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_M.gguf"
DRAFT = "/mnt/win-c/Users/coryo/.cache/huggingface/hub/models--unsloth--Qwen3.5-4B-MTP-GGUF/snapshots/86835bf9949e4d14d6860f7910b1340ad4f271a9/Qwen3.5-4B-UD-Q4_K_XL.gguf"
if not os.path.isdir("/mnt/win-c/Users"):
    run("sudo -n mkdir -p /mnt/win-c; sudo -n mount -t ntfs3 -o ro /dev/nvme0n1p3 /mnt/win-c", 120)
print("TARGET_EXISTS=%d DRAFT_EXISTS=%d" % (os.path.exists(TARGET), os.path.exists(DRAFT)), flush=True)
cli_bin = os.path.join(BLD, "bin/llama-cli")
print("CLI_EXISTS=%d" % int(os.path.exists(cli_bin)), flush=True)

help_txt = ""
try:
    help_txt = open(os.path.join(HOME, "q6-cli-help.txt"), errors="ignore").read()
except Exception:
    pass
if not help_txt:
    rc, help_txt = run(cli_bin + " --help 2>&1", 60)
cache_lines = [l.strip()[:150] for l in help_txt.splitlines() if "cache" in l.lower()][:20]
print("CACHE_LINES: " + " | ".join(cache_lines)[:1200], flush=True)
extra = []
if "--prompt-cache" in help_txt:
    extra = ["--prompt-cache", os.path.join(HOME, "q6-prompt-cache.bin")]
    run("rm -f ~/q6-prompt-cache.bin", 30)
print("PROMPT_CACHE_ARGS: " + json.dumps(extra), flush=True)
draft_ngl = []
if "--spec-draft-ngl" in help_txt:
    draft_ngl = ["--spec-draft-ngl", "99"]
print("DRAFT_NGL_ARGS: " + json.dumps(draft_ngl), flush=True)

def arm(label, spec, idx):
    a = {"label": label, "spec": spec, "attempted": 0}
    if not (os.path.exists(TARGET) and os.path.exists(cli_bin)):
        return a
    a["attempted"] = 1
    cmd = [cli_bin, "-m", TARGET, "--device", "Vulkan0,Vulkan1", "-ngl", "99", "-t", "12",
           "-n", "64", "--temp", "0", "-c", "512", "--batch-size", "64", "--ubatch-size", "64",
           "-p", "The capital of France is", "--no-display-prompt"] + extra
    if spec:
        cmd += ["--spec-type", "draft-simple", "--spec-draft-model", DRAFT] + draft_ngl
    a["cmd_tail"] = cmd[-8:]
    logp = os.path.join(HOME, "q6-step3-%s.log" % label)
    cap = 900; guard = 0; t0 = time.time()
    avail0 = mem_avail_mb(); avail_min = avail0
    with open(logp, "w") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        while p.poll() is None:
            el = time.time() - t0
            if el > cap:
                p.kill(); guard = -99; break
            if mem_avail_mb() < 1536:
                p.kill(); guard = -98; break
            avail_min = min(avail_min, mem_avail_mb())
            print("PROGRESS label=%s done=%d total=7 value=running-%ds" % (label, idx, int(el)), flush=True)
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pass
    a["rc"] = p.returncode if guard == 0 else guard
    a["secs"] = int(time.time() - t0)
    a["mem_used_delta_mb"] = avail0 - avail_min
    txt = ""
    try:
        txt = open(logp, errors="ignore").read()
    except Exception:
        pass
    clean = "".join(c if (c.isprintable() or c == "\n") else " " for c in txt)
    a["paris"] = ("Paris" in txt)
    a["rates"] = [l.strip()[:160] for l in clean.splitlines() if "t/s" in l][-3:]
    a["gen_ran"] = bool(a["rates"])
    a["spec_lines"] = [l.strip()[:180] for l in clean.splitlines() if ("accept" in l.lower() or "speculative" in l.lower() or ("draft" in l.lower() and ("stat" in l.lower() or "ngl" in l.lower() or "token" in l.lower())) )][:10]
    a["errkeys"] = [l.strip()[:160] for l in clean.splitlines() if ("error" in l.lower() or "out of memory" in l.lower() or "failed to allocate" in l.lower())][:6]
    a["tail"] = clean.replace("\n", " | ")[-300:]
    time.sleep(3)
    return a

arms = []
print("PROGRESS label=baseline done=1 total=7 value=plain-arm", flush=True)
arms.append(arm("q6-plain-27b", 0, 2))
print("PROGRESS label=spec done=4 total=7 value=spec-arm", flush=True)
arms.append(arm("q6-spec-27b-draft4b", 1, 5))

print("PROGRESS label=state done=6 total=7 value=box-state", flush=True)
rc, smi1 = run("rocm-smi --showclocks --showpower 2>/dev/null | head -12; df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ci 'general protection'", 60)
print("SMI_TAIL: " + smi1.replace("\n", " | ")[:600], flush=True)
res = {"target": TARGET, "draft": DRAFT, "prompt_cache_args": extra, "arms": [{k: v for k, v in a.items() if k != "tail"} for a in arms]}
print("Q6_STEP3 RESULTS " + json.dumps(res)[:1800], flush=True)
for a in arms:
    print("ARM_DETAIL " + json.dumps(a)[:900], flush=True)
print("PROGRESS label=done done=7 total=7 value=step3-complete", flush=True)
print("VERDICT Q6-STEP3: compare the two arms' generation t/s at identical settings (spec_lines carry the acceptance stats if llama-cli prints them): spec faster + acceptance > 0 = speculative decoding pays on this pairing; spec slower = the Windows speed-negative result reproduces even with the verified pairing, and the acceptance rate says why.", flush=True)
