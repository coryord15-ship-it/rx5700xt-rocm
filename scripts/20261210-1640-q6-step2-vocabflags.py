import subprocess, json, time, os, sys

HOME = "/home/cory"
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1", "label": "R1 CLOSED SUCCESS (test 282): stock torch matmul on 5700 XT via from-source rocBLAS", "state": "done"},
    {"id": "Q1-HIP-retry", "label": "Q1 HIP retry DONE (test 283): HIP 27.3/16.8 t/s, Vulkan 17.4 still wins", "state": "done"},
    {"id": "Q3-RPC-HIP-retry", "label": "Q3 RPC-HIP retry DONE (test 284): RPC-over-HIP 35B works, 13.3/19.2 t/s", "state": "done"},
    {"id": "Q5", "label": "Q5 DONE (tests 285-286): RPC-Vulkan all-VRAM 27B split PROVEN (38.7/18.3, VRAM 7402+7750 MB, RAM delta 20 MB); in-process arm 51.7/20.6 VRAM sampler missed load", "state": "done"},
    {"id": "Q6", "label": "Q6 step1 done (test 287): target 27B + draft Qwen3.5-4B-UD-Q4_K_XL located; vocab reader failed (system python no numpy). Step2 running: vocab via venv python + full speculative/cache-prompt flag capture; no generation yet", "state": "running"},
    {"id": "Q7-Q10", "label": "Q7-Q10 queued", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q6 step1 done/test 287, Q6 step2 running", flush=True)

def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

print("PROGRESS label=env done=0 total=5 value=header", flush=True)
rc, env = run("uname -r; python3 --version; date; cat /opt/rocm/.info/version 2>/dev/null; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -4", 60)
print("ENV: " + env.replace("\n", " | ")[:500], flush=True)

TARGET = "/mnt/win-c/Users/coryo/.lmstudio/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_M.gguf"
DRAFT = "/mnt/win-c/Users/coryo/.cache/huggingface/hub/models--unsloth--Qwen3.5-4B-MTP-GGUF/snapshots/86835bf9949e4d14d6860f7910b1340ad4f271a9/Qwen3.5-4B-UD-Q4_K_XL.gguf"
print("TARGET_EXISTS=%d DRAFT_EXISTS=%d" % (os.path.exists(TARGET), os.path.exists(DRAFT)), flush=True)

print("PROGRESS label=vocab done=1 total=5 value=venv-python-numpy", flush=True)
# find a python with numpy
pycands = [os.path.join(HOME, "venv-torch-build/bin/python"), os.path.join(HOME, "venv-torch62/bin/python"), os.path.join(HOME, "venv-torch57/bin/python"), "/usr/bin/python3"]
goodpy = ""
for pc in pycands:
    if os.path.exists(pc):
        rc, o = run(pc + " -c 'import numpy; print(numpy.__version__)'", 60)
        print("PYCAND %s rc=%d %s" % (pc, rc, o[:80]), flush=True)
        if rc == 0 and not goodpy:
            goodpy = pc
print("GOODPY: " + goodpy, flush=True)

vocab = {}
if goodpy:
    vscript = os.path.join(HOME, "q6_vocab_probe.py")
    with open(vscript, "w") as f:
        f.write("import sys, json, hashlib\n")
        f.write("sys.path.insert(0, '/home/cory/src/llama.cpp/gguf-py')\n")
        f.write("import gguf\n")
        f.write("out = {}\n")
        f.write("for name, pth in (('target', sys.argv[1]), ('draft', sys.argv[2])):\n")
        f.write("    r = gguf.GGUFReader(pth)\n")
        f.write("    info = {}\n")
        f.write("    for f in r.fields.values():\n")
        f.write("        if f.name == 'tokenizer.ggml.tokens':\n")
        f.write("            toks = [bytes(p) for p in f.parts]\n")
        f.write("            info['n_tokens'] = len(toks)\n")
        f.write("            info['tok_sha'] = hashlib.sha256(b'|'.join(toks)).hexdigest()[:16]\n")
        f.write("        elif f.name in ('tokenizer.ggml.model','general.architecture','general.name') or f.name.endswith('context_length'):\n")
        f.write("            try: info[f.name] = str(f.contents())[:60]\n")
        f.write("            except Exception as e: info[f.name] = 'err'\n")
        f.write("    out[name] = info\n")
        f.write("print('VOCAB_JSON ' + json.dumps(out))\n")
    rc, o = run(goodpy + " " + vscript + " '" + TARGET + "' '" + DRAFT + "'", 300)
    print("VOCAB_RC=%d" % rc, flush=True)
    for l in o.splitlines():
        if l.startswith("VOCAB_JSON"):
            print(l[:1400], flush=True)
            try: vocab = json.loads(l[len("VOCAB_JSON "):])
            except Exception: pass
    if rc != 0:
        print("VOCAB_ERR: " + o.replace("\n", " | ")[:600], flush=True)
else:
    print("VOCAB_ERR: no numpy python found", flush=True)

print("PROGRESS label=flags done=2 total=5 value=full-help", flush=True)
cli = os.path.join(HOME, "src/llama.cpp/build-vulkan/bin/llama-cli")
run(cli + " --help > ~/q6-cli-help.txt 2>&1", 60)
rc, o = run("grep -nE 'model-draft|draft-model|--draft|spec-type|spec-draft-model|cache-prompt|cache_prompt' ~/q6-cli-help.txt | head -40", 30)
print("FLAG_LINES: " + o.replace("\n", " | ")[:1500], flush=True)
rc, o = run("ls ~/src/llama.cpp/build-vulkan/bin/ ~/src/llama.cpp/build-vulkan-rpc/bin/ 2>/dev/null | grep -iE 'spec|cli|server' | sort -u", 30)
print("BINS: " + o.replace("\n", " | ")[:400], flush=True)
specbin = os.path.join(HOME, "src/llama.cpp/build-vulkan/bin/llama-speculative")
if os.path.exists(specbin):
    rc, o = run(specbin + " --help 2>&1 | grep -iE 'draft|cache' | head -20", 60)
    print("SPECBIN_HELP: " + o.replace("\n", " | ")[:1000], flush=True)
else:
    print("SPECBIN_HELP: llama-speculative binary NOT present in build-vulkan/bin", flush=True)

print("PROGRESS label=state done=4 total=5 value=box-state", flush=True)
rc, tail = run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ci 'general protection'", 60)
print("BOXTAIL: " + tail.replace("\n", " | ")[:300], flush=True)
res = {"vocab": vocab, "goodpy": goodpy}
print("Q6_STEP2 RESULTS " + json.dumps(res)[:1400], flush=True)
print("PROGRESS label=done done=5 total=5 value=step2-complete", flush=True)
print("VERDICT Q6-STEP2: vocab n_tokens + tok_sha equal for target/draft = pairing verified; FLAG_LINES name the exact speculative + cache-prompt syntax for step3 (speculative run vs plain baseline, identical settings, Vulkan route).", flush=True)
