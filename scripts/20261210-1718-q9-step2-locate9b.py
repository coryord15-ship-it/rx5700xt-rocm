import subprocess, json, time, os, glob

HOME = "/home/cory"
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1", "label": "R1 CLOSED SUCCESS (test 282): stock torch matmul on 5700 XT via from-source rocBLAS", "state": "done"},
    {"id": "Q1-HIP-retry", "label": "Q1 HIP retry DONE (test 283): HIP 27.3/16.8 t/s, Vulkan 17.4 still wins", "state": "done"},
    {"id": "Q3-RPC-HIP-retry", "label": "Q3 RPC-HIP retry DONE (test 284): RPC-over-HIP 35B works, 13.3/19.2 t/s", "state": "done"},
    {"id": "Q5", "label": "Q5 DONE (tests 285-286): RPC-Vulkan all-VRAM 27B split PROVEN (38.7/18.3, VRAM 7402+7750 MB, RAM delta 20 MB)", "state": "done"},
    {"id": "Q6", "label": "Q6 DONE (test 289): speculative decoding speed-NEGATIVE with verified pairing - plain Gen 21.1 vs spec 9.6 t/s", "state": "done"},
    {"id": "Q7", "label": "Q7 DONE (tests 290-292): three overflow tiers - disk-mmap Gen 22.4, system RAM Gen 22.3 (RAM delta 13,851 MB), 5700-VRAM RPC Gen 20.1 (RAM delta 187 MB)", "state": "done"},
    {"id": "Q8", "label": "Q8 PASS (test 294): vision on the 5700 XT ALONE (Vulkan1) - Qwen3-VL-8B-Instruct answered 'A red circle.' Prompt 244.5 / Generation 60.8 t/s", "state": "done"},
    {"id": "Q9", "label": "Q9 step1 FAILED TO LOCATE seat-B model (test 295): Qwen3.5-9B glob returned ZERO candidates, no arm ran, RESULTS {}. Step2 running: full GGUF inventory of the Windows store + HF cache to find the real 9B path or the closest fit for the 5700 seat", "state": "running"},
    {"id": "Q10", "label": "Q10 queued: expert watching on the 35B (research the profiling switch first)", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q9 step1 done/test 295, Q9 step2 running", flush=True)

def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

print("PROGRESS label=env done=0 total=5 value=header", flush=True)
rc, env = run("uname -r; python3 --version; date; cat /opt/rocm/.info/version 2>/dev/null; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -4", 60)
print("ENV: " + env.replace("\n", " | ")[:500], flush=True)

if not os.path.isdir("/mnt/win-c/Users"):
    run("sudo -n mkdir -p /mnt/win-c; sudo -n mount -t ntfs3 -o ro /dev/nvme0n1p3 /mnt/win-c", 120)

print("PROGRESS label=inventory done=1 total=5 value=walking-stores", flush=True)
roots = ["/mnt/win-c/Users/coryo/.lmstudio/models",
         "/mnt/win-c/Users/coryo/.cache/huggingface",
         "/mnt/win-c/Users/coryo/.lmstudio/extensions",
         os.path.join(HOME, "models")]
all_gguf = []
for root in roots:
    if not os.path.isdir(root):
        print("ROOT_MISSING=" + root, flush=True)
        continue
    for dirpath, dirnames, filenames in os.walk(root):
        for fn in filenames:
            if fn.lower().endswith(".gguf"):
                p = os.path.join(dirpath, fn)
                try:
                    sz = os.path.getsize(p)
                except Exception:
                    sz = -1
                all_gguf.append((p, sz))
print("TOTAL_GGUF=%d" % len(all_gguf), flush=True)

def show(tag, items):
    items = sorted(items)
    print("%s_COUNT=%d" % (tag, len(items)), flush=True)
    for p, sz in items[:40]:
        print("%s %d %s" % (tag, sz, p), flush=True)

# seat-B candidates: name mentions 9B (any case pattern), or Qwen3.5 family
nine = [(p, s) for p, s in all_gguf if "9b" in os.path.basename(p).lower()]
q35 = [(p, s) for p, s in all_gguf if "qwen3.5" in p.lower() or "qwen3_5" in p.lower()]
fits = [(p, s) for p, s in all_gguf if 0 < s <= 7800000000 and "mmproj" not in os.path.basename(p).lower()]
show("NINEB", nine)
show("QWEN35", q35)
print("PROGRESS label=inventory done=3 total=5 value=candidates-listed", flush=True)
# compact full inventory: basename + size only, sorted by size, capped
inv = sorted(all_gguf, key=lambda x: x[1])
print("INVENTORY_BEGIN", flush=True)
for p, s in inv[:80]:
    print("INV %d %s" % (s, os.path.basename(p)), flush=True)
print("INVENTORY_END", flush=True)

res = {"total_gguf": len(all_gguf), "nineb": [p for p, s in nine], "qwen35": [p for p, s in q35],
       "fits5700_count": len(fits)}
print("PROGRESS label=state done=4 total=5 value=box-state", flush=True)
rc, smi1 = run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ci 'general protection'", 60)
print("STATE_TAIL: " + smi1.replace("\n", " | ")[:300], flush=True)
print("Q9_STEP2 RESULTS " + json.dumps(res), flush=True)
print("PROGRESS label=done done=5 total=5 value=step2-complete", flush=True)
print("VERDICT Q9-STEP2: locate only, NO generation. NINEB list = the real seat-B candidates; if empty, QWEN35/fits list decides the substitute seat-B model (must fit the 5700 XT whole, <= ~7.8 GB, no mmproj).", flush=True)
