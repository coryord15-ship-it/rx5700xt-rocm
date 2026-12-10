import subprocess, json, time, os, glob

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
    {"id": "Q7", "label": "Q7 DONE (tests 290-292): three overflow tiers - disk-mmap Gen 22.4 (RAM delta 10 MB), system RAM --load-mode none Gen 22.3 (RAM delta 13,851 MB), 5700-VRAM RPC Gen 20.1 (RAM delta 187 MB, 5700 held 4,303 MB). Stash tier ~10% slower than RAM, frees ~13.7 GB system RAM", "state": "done"},
    {"id": "Q8", "label": "Q8 step1 running: vision scope - locate Qwen3-VL-8B-Thinking UD-Q4_K_XL + mmproj-F16 in the LM Studio store, capture llama-cli vision flags (--mmproj/--image/mtmd), build a known-answer test image (red circle on white, pure-python PNG)", "state": "running"},
    {"id": "Q9-Q10", "label": "Q9-Q10 queued", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q7 done/test 292, Q8 step1 running", flush=True)

def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

print("PROGRESS label=env done=0 total=6 value=header", flush=True)
rc, env = run("uname -r; python3 --version; date; cat /opt/rocm/.info/version 2>/dev/null; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -4", 60)
print("ENV: " + env.replace("\n", " | ")[:500], flush=True)
rc, smi0 = run("rocm-smi --showclocks --showpower 2>/dev/null | head -12; free -m | head -2", 60)
print("SMI_START: " + smi0.replace("\n", " | ")[:600], flush=True)
run("pkill -9 -x llama-cli 2>/dev/null; sleep 1; echo stray-check-done", 30)

if not os.path.isdir("/mnt/win-c/Users"):
    run("sudo -n mkdir -p /mnt/win-c; sudo -n mount -t ntfs3 -o ro /dev/nvme0n1p3 /mnt/win-c", 120)

print("PROGRESS label=locate done=1 total=6 value=find-vl-model-mmproj", flush=True)
roots = ["/mnt/win-c/Users/coryo/.lmstudio/models", "/mnt/win-c/Users/coryo/.cache/huggingface/hub"]
found = {"vl": [], "mmproj": []}
for root in roots:
    if not os.path.isdir(root):
        print("ROOT_MISSING " + root, flush=True)
        continue
    for pat in ["**/*VL*8B*.gguf", "**/*Qwen3-VL*.gguf", "**/*VL*.gguf"]:
        for p in glob.glob(os.path.join(root, pat), recursive=True):
            if "mmproj" not in os.path.basename(p).lower():
                found["vl"].append((p, os.path.getsize(p)))
    for p in glob.glob(os.path.join(root, "**/*mmproj*.gguf"), recursive=True):
        found["mmproj"].append((p, os.path.getsize(p)))
# dedupe keep order
for k in found:
    seen = set(); uniq = []
    for p, s in found[k]:
        if p not in seen:
            seen.add(p); uniq.append((p, s))
    found[k] = uniq
print("VL_CANDIDATES " + json.dumps(found["vl"])[:1200], flush=True)
print("MMPROJ_CANDIDATES " + json.dumps(found["mmproj"])[:1200], flush=True)

print("PROGRESS label=flags done=2 total=6 value=vision-flags", flush=True)
cli_vk = os.path.join(BLD_VK, "bin/llama-cli")
print("VK_CLI_EXISTS=%d" % int(os.path.exists(cli_vk)), flush=True)
rc, bins = run("ls " + os.path.join(BLD_VK, "bin") + " 2>/dev/null", 30)
print("VK_BINS: " + bins.replace("\n", " | ")[:600], flush=True)
if os.path.exists(cli_vk):
    rc, helpout = run(cli_vk + " --help 2>&1", 60)
    vlines = [l.strip()[:160] for l in helpout.splitlines() if ("mmproj" in l.lower() or "--image" in l.lower() or "mtmd" in l.lower())]
    print("VISION_FLAG_LINES " + json.dumps(vlines)[:1200], flush=True)

print("PROGRESS label=image done=3 total=6 value=make-test-image", flush=True)
# Pure-python PNG: 512x512 white background, big red circle center. Known answer: red circle.
import zlib, struct
W = H = 512
def chunk(typ, data):
    c = struct.pack(">I", len(data)) + typ + data
    c += struct.pack(">I", zlib.crc32(typ + data) & 0xffffffff)
    return c
rows = []
cx = cy = 256; r = 150
for y in range(H):
    row = bytearray()
    row.append(0)
    for x in range(W):
        if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
            row += bytes([220, 30, 30])
        else:
            row += bytes([255, 255, 255])
    rows.append(bytes(row))
raw = b"".join(rows)
png = b"\x89PNG\r\n\x1a\n"
png += chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
png += chunk(b"IDAT", zlib.compress(raw, 6))
png += chunk(b"IEND", b"")
odir = os.path.join(HOME, "q8")
os.makedirs(odir, exist_ok=True)
ipath = os.path.join(odir, "test-red-circle.png")
with open(ipath, "wb") as f:
    f.write(png)
print("TEST_IMAGE %s bytes=%d" % (ipath, os.path.getsize(ipath)), flush=True)
rc, pil = run("python3 -c 'import PIL; print(PIL.__version__)' 2>&1 | head -1", 30)
print("PIL_SYSTEM: " + pil[:120], flush=True)

print("PROGRESS label=state done=5 total=6 value=box-state", flush=True)
rc, smi1 = run("rocm-smi --showclocks --showpower 2>/dev/null | head -12; df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ci 'general protection'", 60)
print("SMI_TAIL: " + smi1.replace("\n", " | ")[:600], flush=True)
res = {"vl": found["vl"], "mmproj": found["mmproj"], "image": ipath}
print("Q8_STEP1 RESULTS " + json.dumps(res)[:1500], flush=True)
print("PROGRESS label=done done=6 total=6 value=step1-complete", flush=True)
print("VERDICT Q8-STEP1: scope only - VL model + mmproj candidates with exact paths/sizes, vision flag lines, and the known-answer test image (red circle on white, 512x512 PNG at ~/q8/test-red-circle.png) decide step2: the vision run on the 5700 XT ALONE (Vulkan, device Vulkan1 in-process or HVD-equivalent for Vulkan; -ngl 99, --mmproj + --image, prompt asking shape+color; PASS = answer names a red circle + pp/tg recorded).", flush=True)
