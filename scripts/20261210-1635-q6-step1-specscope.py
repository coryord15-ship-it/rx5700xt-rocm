import subprocess, json, time, os, sys

HOME = "/home/cory"
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1", "label": "R1 CLOSED SUCCESS (test 282): stock torch matmul on 5700 XT via from-source rocBLAS", "state": "done"},
    {"id": "Q1-HIP-retry", "label": "Q1 HIP retry DONE (test 283): HIP 27.3/16.8 t/s, Vulkan 17.4 still wins", "state": "done"},
    {"id": "Q3-RPC-HIP-retry", "label": "Q3 RPC-HIP retry DONE (test 284): RPC-over-HIP 35B works, 13.3/19.2 t/s", "state": "done"},
    {"id": "Q5", "label": "Q5 DONE (tests 285-286): RPC-Vulkan all-VRAM 27B split PROVEN (38.7/18.3, VRAM 7402+7750 MB, RAM delta 20 MB); in-process arm generated 51.7/20.6 but VRAM sampler missed the load (peak=baseline), solo-9070 131.6/32.2", "state": "done"},
    {"id": "Q6", "label": "Q6 step1 running: speculative-decoding scope - vocab match (27B target vs 4B draft) + llama-cli speculative/cache-prompt flags; no generation yet", "state": "running"},
    {"id": "Q7-Q10", "label": "Q7-Q10 queued", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q5 done/test 286, Q6 step1 running", flush=True)

def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

print("PROGRESS label=env done=0 total=6 value=header", flush=True)
rc, env = run("uname -r; python3 --version; date; cat /opt/rocm/.info/version 2>/dev/null; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -4", 60)
print("ENV: " + env.replace("\n", " | ")[:500], flush=True)

if not os.path.isdir("/mnt/win-c/Users"):
    run("sudo -n mkdir -p /mnt/win-c; sudo -n mount -t ntfs3 -o ro /dev/nvme0n1p3 /mnt/win-c", 120)

print("PROGRESS label=models done=1 total=6 value=locate", flush=True)
rc, t = run("find /mnt/win-c/Users -iname '*27B*Q4_K_M*.gguf' 2>/dev/null | head -3", 180)
target = t.splitlines()[0].strip() if t.strip() else ""
rc, d = run("find /mnt/win-c/Users -iname '*Qwen3.5-4B*.gguf' 2>/dev/null | head -5", 180)
drafts = [l.strip() for l in d.splitlines() if l.strip().endswith(".gguf")]
print("TARGET27: " + target, flush=True)
print("DRAFT_CANDIDATES: " + json.dumps(drafts), flush=True)
draft = ""
for c in drafts:
    if "UD-Q4_K_XL" in c:
        draft = c; break
if not draft and drafts:
    draft = drafts[0]
print("DRAFT4B: " + draft, flush=True)
for pth in (target, draft):
    if pth and os.path.exists(pth):
        print("SIZE %s = %d" % (os.path.basename(pth), os.path.getsize(pth)), flush=True)

print("PROGRESS label=flags done=2 total=6 value=cli-help", flush=True)
cli = os.path.join(HOME, "src/llama.cpp/build-vulkan/bin/llama-cli")
rc, helpout = run(cli + " --help 2>&1 | grep -iE 'draft|speculative|cache.prompt|cache_prompt' | head -30", 60)
print("SPEC_FLAGS: " + helpout.replace("\n", " | ")[:1200], flush=True)
rc, bins = run("ls ~/src/llama.cpp/build-vulkan/bin/ | grep -iE 'spec|gguf' ; ls ~/src/llama.cpp/build-vulkan/bin/llama-speculative 2>/dev/null; echo ---; ls ~/src/llama.cpp/gguf-py 2>/dev/null | head", 30)
print("SPEC_BINS: " + bins.replace("\n", " | ")[:600], flush=True)

print("PROGRESS label=vocab done=3 total=6 value=gguf-meta", flush=True)
vocab = {}
try:
    sys.path.insert(0, os.path.join(HOME, "src/llama.cpp/gguf-py"))
    import gguf
    for name, pth in (("target", target), ("draft", draft)):
        if not pth or not os.path.exists(pth):
            vocab[name] = "missing"; continue
        r = gguf.GGUFReader(pth)
        info = {}
        for f in r.fields.values():
            if "token" in f.name or "vocab" in f.name or f.name.endswith("context_length") or "expert" in f.name:
                try:
                    if f.name == "tokenizer.ggml.tokens":
                        info[f.name] = len(f.parts[-1]) if hasattr(f, "parts") else "?"
                    else:
                        info[f.name] = str(f.contents())[:80]
                except Exception as e:
                    info[f.name] = "err:" + str(e)[:60]
        vocab[name] = info
except Exception as e:
    vocab = {"reader_error": str(e)[:200]}
print("VOCAB_META: " + json.dumps(vocab)[:1500], flush=True)

print("PROGRESS label=state done=5 total=6 value=box-state", flush=True)
rc, tail = run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ci 'general protection'", 60)
print("BOXTAIL: " + tail.replace("\n", " | ")[:300], flush=True)
res = {"target": target, "draft": draft, "draft_candidates": drafts, "vocab": vocab}
print("Q6_STEP1 RESULTS " + json.dumps(res)[:1600], flush=True)
print("PROGRESS label=done done=6 total=6 value=step1-complete", flush=True)
print("VERDICT Q6-STEP1: scope only - model paths + speculative flags + vocab metadata above decide step2 (speculative run with cache-prompt ON vs plain baseline, identical settings).", flush=True)
