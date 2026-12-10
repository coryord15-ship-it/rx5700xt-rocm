# spec-draft-fetch: STAGE A of the speculative-decoding
# bench. Verify and download the right DRAFT model for
# the Qwen3.8-27B target that lives on Cory's PC.
#
# What it does, in order:
#   1. Reads the target GGUF's header metadata locally
#      (pure-Python minimal GGUF parser, metadata only,
#      tensors never loaded).
#   2. Probes HuggingFace for small same-family draft
#      repos, in priority order, and lists their GGUFs.
#   3. Applies the decision rule (see decide()): a
#      Qwen3.8 small if one exists; otherwise the older
#      unsloth/Qwen3-0.6B-GGUF ONLY if its vocab size and
#      tokenizer model match the target's exactly.
#   4. Downloads the chosen file into the LM Studio
#      models folder (streamed, size- and magic-checked).
#   5. Verifies the downloaded GGUF's header against
#      the target's and prints a DRAFT READY line.
#
# Stdlib only. The only write anywhere is the single
# downloaded file (plus its .part temp, removed on any
# failure). No LM Studio / Unsloth interaction.
import json
import os
import struct
import sys
import urllib.error
import urllib.request

TARGET_PATH = (r"C:\Users\coryo\.lmstudio\models\unsloth"
               r"\Qwen3.8-27B-GGUF"
               r"\Qwen3.8-27B-UD-Q4_K_M.gguf")
MODELS_ROOT = r"C:\Users\coryo\.lmstudio\models\unsloth"
TARGET_REPO = "unsloth/Qwen3.8-27B-GGUF"
Q38_SMALL = ["unsloth/Qwen3.8-0.6B-GGUF",
             "unsloth/Qwen3.8-1.7B-GGUF",
             "unsloth/Qwen3.8-4B-GGUF",
             "Qwen/Qwen3.8-0.6B-GGUF"]
Q3_FALLBACK = "unsloth/Qwen3-0.6B-GGUF"
CANDIDATES = Q38_SMALL + [Q3_FALLBACK]
UA = "spec-draft-fetch/1.0 (Joe Link job; contact: local)"
API_TIMEOUT = 30
DL_TIMEOUT = 60
HEADER_CAP = 512 * 1024 * 1024  # local header read cap
RANGE_BYTES = 8 * 1024 * 1024   # ranged probe size


def log(msg):
    print(msg, flush=True)


def stage(done, total, value):
    print("PROGRESS label=stages done=%d total=%d value=%s"
          % (done, total, value), flush=True)


# ---------------- minimal GGUF header parser ----------------
# Parses magic + metadata key-values only. Works on a
# bytes buffer; raises Truncated when the buffer ends
# mid-metadata so callers can fetch/read more.

class Truncated(Exception):
    pass


VT_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4,
            7: 1, 10: 8, 11: 8, 12: 8}  # scalar types
VT_STRING = 8
VT_ARRAY = 9


class Buf:
    def __init__(self, data):
        self.d = data
        self.p = 0

    def take(self, n):
        if self.p + n > len(self.d):
            raise Truncated("need %d more bytes"
                            % (self.p + n - len(self.d)))
        b = self.d[self.p:self.p + n]
        self.p += n
        return b

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def scalar(self, vt):
        raw = self.take(VT_SIZES[vt])
        if vt in (4,):
            return struct.unpack("<I", raw)[0]
        if vt in (5,):
            return struct.unpack("<i", raw)[0]
        if vt in (10,):
            return struct.unpack("<Q", raw)[0]
        if vt in (11,):
            return struct.unpack("<q", raw)[0]
        if vt in (6,):
            return struct.unpack("<f", raw)[0]
        if vt in (12,):
            return struct.unpack("<d", raw)[0]
        if vt in (7,):
            return raw[0] != 0
        if vt in (2,):
            return struct.unpack("<H", raw)[0]
        if vt in (3,):
            return struct.unpack("<h", raw)[0]
        if vt in (0,):
            return raw[0]
        if vt in (1,):
            return struct.unpack("<b", raw)[0]
        raise ValueError("bad scalar type %d" % vt)

    def string(self):
        n = self.u64()
        return self.take(n).decode("utf-8", "replace")

    def skip_value(self, vt):
        """Skip one value; return a summary for the
        types we care about (string value, array
        length), else None."""
        if vt == VT_STRING:
            return self.string()
        if vt == VT_ARRAY:
            et = self.u32()
            n = self.u64()
            if et == VT_STRING:
                for _ in range(n):
                    ln = self.u64()
                    self.take(ln)
            else:
                self.take(VT_SIZES[et] * n)
            return ("array", et, n)
        self.scalar(vt)
        return None


WANT = ("tokenizer.ggml.model", "tokenizer.ggml.tokens",
        "general.architecture", "general.name")


def parse_gguf_metadata(data):
    """Return dict with the WANT keys found. Array values
    come back as ('array', elem_type, count)."""
    b = Buf(data)
    magic = b.take(4)
    if magic != b"GGUF":
        raise ValueError("not a GGUF file (magic %r)"
                         % magic)
    b.u32()  # version
    b.u64()  # tensor count
    kv_count = b.u64()
    out = {}
    for _ in range(kv_count):
        key = b.string()
        vt = b.u32()
        val = b.skip_value(vt)
        if key in WANT:
            out[key] = val
    return out


def read_local_metadata(path):
    """Read a local GGUF's metadata, growing the read
    window until the header parses."""
    size = 8 * 1024 * 1024
    with open(path, "rb") as f:
        while True:
            f.seek(0)
            data = f.read(size)
            try:
                return parse_gguf_metadata(data)
            except Truncated:
                if len(data) < size or size >= HEADER_CAP:
                    raise
                size = min(size * 4, HEADER_CAP)


def meta_summary(meta):
    toks = meta.get("tokenizer.ggml.tokens")
    vocab = toks[2] if isinstance(toks, tuple) else None
    return {"arch": meta.get("general.architecture"),
            "name": meta.get("general.name"),
            "tok_model": meta.get("tokenizer.ggml.model"),
            "vocab": vocab}


# ---------------- HuggingFace probe ----------------

def http_get(url, headers=None, timeout=API_TIMEOUT):
    req = urllib.request.Request(url, headers=
                                 dict({"User-Agent": UA},
                                      **(headers or {})))
    return urllib.request.urlopen(req, timeout=timeout)


def probe_repo(repo):
    """Return (files, None) with files = [(name, size)]
    for .gguf siblings, or (None, reason)."""
    url = ("https://huggingface.co/api/models/%s?blobs=true"
           % repo)
    try:
        with http_get(url) as r:
            info = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return None, "HTTP %d" % e.code
    except Exception as e:
        return None, "error: %r" % (e,)
    files = []
    for sib in info.get("siblings", []):
        name = sib.get("rfilename", "")
        if name.lower().endswith(".gguf"):
            files.append((name, sib.get("size")))
    return files, None


def fetch_range(repo, fname, nbytes):
    """Fetch the first nbytes of a repo file via a Range
    request. Returns the bytes read (may be fewer)."""
    url = ("https://huggingface.co/%s/resolve/main/%s"
           % (repo, fname))
    req = urllib.request.Request(
        url, headers={"User-Agent": UA,
                      "Range": "bytes=0-%d" % (nbytes - 1)})
    with urllib.request.urlopen(req, timeout=DL_TIMEOUT) \
            as r:
        return r.read(nbytes)


# ---------------- download ----------------

def download(repo, fname, dest, expect_size):
    """Stream repo/fname to dest (via dest+'.part').
    Returns final size. Raises on any failure after
    removing the partial."""
    url = ("https://huggingface.co/%s/resolve/main/%s"
           % (repo, fname))
    part = dest + ".part"
    total_mb = (expect_size / 1e6) if expect_size else 0
    try:
        got = 0
        last_pct = -1
        with http_get(url, timeout=DL_TIMEOUT) as r, \
                open(part, "wb") as f:
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                if got > (expect_size if expect_size
                          else 2000000000):
                    raise IOError("download exceeded "
                                  "the size cap")
                if expect_size:
                    pct = int(got * 100 / expect_size)
                    if pct >= last_pct + 5 or pct == 100:
                        last_pct = pct
                        print("PROGRESS label=download "
                              "done=%d total=%d value=%d%%"
                              % (got // 1000000,
                                 int(total_mb), pct),
                              flush=True)
        if expect_size and got != expect_size:
            raise IOError("size mismatch: got %d, "
                          "expected %d" % (got, expect_size))
        with open(part, "rb") as f:
            if f.read(4) != b"GGUF":
                raise IOError("downloaded file is not GGUF")
        os.replace(part, dest)
        return got
    except Exception:
        try:
            if os.path.exists(part):
                os.remove(part)
        except OSError:
            pass
        raise


def pick_quant(files):
    """From [(name, size)], pick by quant preference:
    Q4_K_M, then UD-Q4_K_XL, then Q8_0. Skips mmproj
    and non-model sidecar files."""
    usable = [(n, s) for (n, s) in files
              if "mmproj" not in n.lower()
              and "/" not in n and "\\" not in n
              and ".." not in n]
    for token in ("Q4_K_M", "UD-Q4_K_XL", "Q8_0"):
        for (n, s) in usable:
            if token in n:
                return (n, s)
    return None


# ---------------- main flow ----------------

def main():
    log("=== SPEC DRAFT FETCH (stage A) ===")
    if not os.path.isfile(TARGET_PATH):
        log("FATAL: target GGUF not found: %s" % TARGET_PATH)
        return 1

    # 1. target metadata
    stage(1, 5, "target-metadata")
    tmeta = meta_summary(read_local_metadata(TARGET_PATH))
    log("TARGET: arch=%s name=%s tokenizer=%s vocab=%s"
        % (tmeta["arch"], tmeta["name"], tmeta["tok_model"],
           tmeta["vocab"]))
    if tmeta["vocab"] is None:
        log("FATAL: could not read target vocab "
            "(tokenizer.ggml.tokens missing)")
        return 1

    # 2. candidate probe
    stage(2, 5, "probing-hf")
    probed = {}
    for repo in CANDIDATES:
        files, why = probe_repo(repo)
        if files is None:
            log("probe %s: not available (%s)" % (repo, why))
        else:
            probed[repo] = files
            log("probe %s: %d gguf file(s)" % (repo,
                                               len(files)))
            for (n, s) in files:
                log("    %s (%s bytes)" % (n, s))
    tfiles, twhy = probe_repo(TARGET_REPO)
    if tfiles:
        extras = [(n, s) for (n, s) in tfiles
                  if any(k in n.lower() for k in
                         ("draft", "mtp", "0.6b", "1.7b",
                          "small"))]
        log("target repo %s: %d gguf; draft-like files: %s"
            % (TARGET_REPO, len(tfiles),
               [n for (n, _) in extras] or "none"))
    else:
        log("target repo probe: not available (%s)" % twhy)

    # 3. decision
    stage(3, 5, "deciding")
    chosen = None        # (repo, fname, size)
    already = None       # path if probe already downloaded
    for repo in Q38_SMALL:
        if repo in probed:
            pick = pick_quant(probed[repo])
            if pick:
                chosen = (repo, pick[0], pick[1])
                log("DECISION: Qwen3.8 small repo %s -> %s "
                    "(quant preference order Q4_K_M, "
                    "UD-Q4_K_XL, Q8_0)" % (repo, pick[0]))
                break
            log("DECISION: %s exists but no usable quant "
                "file; continuing" % repo)
    if chosen is None and Q3_FALLBACK in probed:
        pick = pick_quant(probed[Q3_FALLBACK])
        if pick:
            fname, fsize = pick
            log("DECISION: no Qwen3.8 small found; testing "
                "%s/%s vocab against the target before "
                "accepting (older generation)"
                % (Q3_FALLBACK, fname))
            dmeta = None
            try:
                head = fetch_range(Q3_FALLBACK, fname,
                                   RANGE_BYTES)
                dmeta = meta_summary(
                    parse_gguf_metadata(head))
                log("ranged header OK: vocab=%s "
                    "tokenizer=%s"
                    % (dmeta["vocab"], dmeta["tok_model"]))
            except Truncated:
                log("ranged header truncated; falling "
                    "back to a full probe download")
            except Exception as e:
                log("ranged header failed (%r); falling "
                    "back to a full probe download" % (e,))
            if dmeta is None:
                folder = os.path.join(
                    MODELS_ROOT,
                    Q3_FALLBACK.split("/")[-1])
                os.makedirs(folder, exist_ok=True)
                dest = os.path.join(folder, fname)
                if os.path.isfile(dest):
                    log("probe file already exists at "
                        "%s; parsing it in place (never "
                        "overwritten, never deleted)"
                        % dest)
                else:
                    try:
                        download(Q3_FALLBACK, fname,
                                 dest, fsize)
                    except Exception as e:
                        log("probe download failed: %r"
                            % (e,))
                        return 1
                    already = dest
                dmeta = meta_summary(
                    read_local_metadata(dest))
                log("probe file parsed: vocab=%s "
                    "tokenizer=%s"
                    % (dmeta["vocab"], dmeta["tok_model"]))
            if (dmeta["vocab"] == tmeta["vocab"]
                    and dmeta["tok_model"]
                    == tmeta["tok_model"]):
                log("DECISION: vocab and tokenizer MATCH "
                    "the target -- Qwen3-0.6B accepted as "
                    "draft")
                chosen = (Q3_FALLBACK, fname, fsize)
            else:
                log("DECISION: vocab/tokenizer MISMATCH "
                    "(draft vocab=%s vs target %s; "
                    "tokenizer %s vs %s) -- not a valid "
                    "draft"
                    % (dmeta["vocab"], tmeta["vocab"],
                       dmeta["tok_model"],
                       tmeta["tok_model"]))
                if already and os.path.exists(already):
                    os.remove(already)
                    log("probe file deleted: %s" % already)
    if chosen is None:
        log("RESULT: no compatible draft found. Nothing "
            "downloaded. A same-family Qwen3.8 small "
            "GGUF does not appear to be published, and "
            "the Qwen3-0.6B fallback did not pass the "
            "vocab test (or was unavailable).")
        return 0

    # 4. download
    repo, fname, fsize = chosen
    folder = os.path.join(MODELS_ROOT,
                          repo.split("/")[-1])
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder, fname)
    if os.path.commonpath([os.path.abspath(dest),
                            os.path.abspath(folder)]) \
            != os.path.abspath(folder):
        log("FATAL: destination escapes the models "
            "folder: %s" % dest)
        return 1
    if already == dest and os.path.isfile(dest):
        log("download already completed during probe: %s"
            % dest)
        final_size = os.path.getsize(dest)
    elif (os.path.isfile(dest) and fsize
            and os.path.getsize(dest) == fsize):
        with open(dest, "rb") as f:
            magic_ok = f.read(4) == b"GGUF"
        if magic_ok:
            log("file already present with expected size "
                "and GGUF magic; skipping download")
            final_size = fsize
        else:
            stage(4, 5, "downloading")
            final_size = download(repo, fname, dest, fsize)
    else:
        stage(4, 5, "downloading")
        try:
            final_size = download(repo, fname, dest, fsize)
        except Exception as e:
            log("DOWNLOAD FAILED: %r" % (e,))
            return 1
    log("downloaded: %s (%d bytes)" % (dest, final_size))

    # 5. verify
    stage(5, 5, "verifying")
    dmeta = meta_summary(read_local_metadata(dest))
    match = (dmeta["vocab"] == tmeta["vocab"]
             and dmeta["tok_model"] == tmeta["tok_model"])
    log("draft: arch=%s tokenizer=%s vocab=%s"
        % (dmeta["arch"], dmeta["tok_model"],
           dmeta["vocab"]))
    log("target: arch=%s tokenizer=%s vocab=%s"
        % (tmeta["arch"], tmeta["tok_model"],
           tmeta["vocab"]))
    if not match:
        log("WARNING: downloaded draft's vocab/tokenizer "
            "does NOT match the target. File kept for "
            "inspection; do not bench with it until this "
            "is resolved.")
    print("DRAFT READY: %s (%d bytes) vocab_match=%s"
          % (dest, final_size, match), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
