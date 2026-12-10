# llamacpp-inventory: read-only map of llama.cpp binaries
# and GGUF model files already on Cory's PC. Feeds queue
# items 3 (speculative-decoding bench: needs a small
# same-family draft GGUF + a target GGUF) and 4 (Vulkan
# layer-split: needs a GGUF too big for the 9070 XT's
# 16 GB). READ-ONLY: lists and stats files (names and
# sizes only -- no file contents are ever read), runs no
# binaries, writes nothing.
import os
import sys

# Roots worth scanning. User profile holds LM Studio's
# model store (~/.lmstudio/models) and downloads; D: holds
# the project trees. Walks are capped per root so a huge
# tree cannot hang the job.
USERPROFILE = os.environ.get("USERPROFILE", r"C:\Users\Cory")
ROOTS = [
    ("lmstudio-models",
     os.path.join(USERPROFILE, ".lmstudio")),
    ("userprofile-top", USERPROFILE),
    ("d-root", "D:\\"),
    ("c-local-models", r"C:\models"),
    ("d-yourproject", r"D:\YourProject"),
]
SKIP_DIRS = {
    "$recycle.bin", "system volume information", "windows",
    "program files", "program files (x86)", "programdata",
    "appdata", "__pycache__", "node_modules", ".git",
}
BIN_NAMES = ("llama-cli", "llama-server", "llama-bench",
             "llama-quantize", "llama-run", "main.exe")
MAX_SCAN = 60000          # entries examined per root
MAX_GGUF = 500
MAX_BINS = 100


def log(msg):
    print(msg, flush=True)


def progress(done, total, value=""):
    print("PROGRESS label=scan done=%d total=%d value=%s"
          % (done, total, value), flush=True)


def scan_root(root):
    """Return (ggufs, bins): lists of (path, size_bytes)."""
    ggufs, bins = [], []
    scanned = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames
                       if d.lower() not in SKIP_DIRS]
        for fn in filenames:
            scanned += 1
            if scanned > MAX_SCAN:
                return ggufs, bins, scanned, True
            low = fn.lower()
            if low.endswith(".gguf"):
                p = os.path.join(dirpath, fn)
                try:
                    ggufs.append((p, os.path.getsize(p)))
                except OSError:
                    ggufs.append((p, -1))
                if len(ggufs) >= MAX_GGUF:
                    return ggufs, bins, scanned, True
            elif low.endswith(".exe") and (
                    low.startswith("llama")
                    or low in BIN_NAMES):
                p = os.path.join(dirpath, fn)
                try:
                    bins.append((p, os.path.getsize(p)))
                except OSError:
                    bins.append((p, -1))
                if len(bins) >= MAX_BINS:
                    return ggufs, bins, scanned, True
    return ggufs, bins, scanned, False


def main():
    log("=== LLAMA.CPP / GGUF INVENTORY (read-only) ===")
    log("USERPROFILE=%s" % USERPROFILE)
    all_gguf, all_bins = [], []
    seen_gguf, seen_bin = set(), set()
    total = len(ROOTS)
    for i, (label, root) in enumerate(ROOTS, 1):
        progress(i - 1, total, label)
        log("--- %s: %s" % (label, root))
        if not os.path.isdir(root):
            log("  (not present)")
            continue
        ggufs, bins, scanned, capped = scan_root(root)
        log("  scanned %d entries%s; %d gguf, %d llama bins"
            % (scanned, " (CAPPED)" if capped else "",
               len(ggufs), len(bins)))
        for p, s in ggufs:
            if p not in seen_gguf:
                seen_gguf.add(p)
                all_gguf.append((p, s))
        for p, s in bins:
            if p not in seen_bin:
                seen_bin.add(p)
                all_bins.append((p, s))
    progress(total, total, "report")
    log("=== GGUF MODELS: %d unique ===" % len(all_gguf))
    for p, s in sorted(all_gguf, key=lambda t: t[1]):
        log("  %.2f GB  %s" % (s / 1e9 if s >= 0 else -1, p))
    log("=== LLAMA.CPP BINARIES: %d unique ===" % len(all_bins))
    for p, s in sorted(all_bins):
        log("  %.1f MB  %s" % (s / 1e6 if s >= 0 else -1, p))
    # Quick suitability read for queue items 3 and 4.
    small = [p for p, s in all_gguf if 0 < s <= 3_000_000_000]
    big = [p for p, s in all_gguf if s > 16_000_000_000]
    log("draft-size candidates (<=3 GB): %d" % len(small))
    log("over-16GB candidates (layer-split): %d" % len(big))
    log("=== INVENTORY DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
