# vocab-mtp-probe: read-only sweep of every GGUF on
# Cory's PC answering two questions for the blocked
# speculative-decoding bench:
#   1. Does any model ALREADY on disk share the
#      Qwen3.8-27B target's vocab (248,320) and
#      tokenizer model string? If yes, the smallest
#      such model is a draft candidate today.
#   2. Did any on-disk Qwen3.8-27B GGUF keep its
#      built-in MTP draft-head tensors?
#
# Method: the proven pure-Python GGUF header parser
# from spec-draft-fetch.py, reworked onto a streaming
# buffered reader (headers are parsed incrementally;
# a 16 GB file is never loaded). For the MTP probe the
# same reader continues past the metadata into the
# tensor-info section and walks tensor names only.
#
# Read-only everywhere: no writes, no downloads, no
# network. Stdlib only.
import os
import re
import struct
import sys

TARGET_PATH = (r"C:\Users\coryo\.lmstudio\models\unsloth"
               r"\Qwen3.8-27B-GGUF"
               r"\Qwen3.8-27B-UD-Q4_K_M.gguf")
LM_MODELS = r"C:\Users\coryo\.lmstudio\models"
HF_HUB = r"C:\Users\coryo\.cache\huggingface\hub"
D_FORMATS = r"D:\YourProject\moe-arm2\formats"
EXPECTED_VOCAB = 248320
DRAFT_MAX_BYTES = 5 * 1024 * 1024 * 1024  # ~5 GB
WALK_ENTRY_CAP = 300000

MTP_FILE_NAMES = ("Qwen3.8-27B-UD-IQ4_XS.gguf",
                  "Qwen3.8-27B-UD-Q3_K_XL.gguf")
MTP_NEEDLES = ("mtp", "nextn", "draft", "eh_proj",
               "enorm", "hnorm")
SHARD_RE = re.compile(r"-(\d{5})-of-\d+")


def log(msg):
    print(msg, flush=True)


def progress(label, done, total, value):
    print("PROGRESS label=%s done=%d total=%d value=%s"
          % (label, done, total, value), flush=True)


# ------------- streaming GGUF reader -------------
# Buffered reader over a file object. read_exact()
# serves small structured fields; skip() discards
# bulk array data, using a real seek whenever the
# buffer is empty so big tokenizer arrays are
# stepped over, not read through Python byte loops.

VT_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4,
            7: 1, 10: 8, 11: 8, 12: 8}  # scalar types
VT_STRING = 8
VT_ARRAY = 9


class StreamReader:
    def __init__(self, fobj):
        self.f = fobj
        self.buf = bytearray()
        self.pos = 0  # read offset into self.buf

    def _fill(self, need):
        while len(self.buf) - self.pos < need:
            if self.pos:
                del self.buf[:self.pos]
                self.pos = 0
            chunk = self.f.read(max(1 << 20, need))
            if not chunk:
                raise EOFError("unexpected end of file")
            self.buf += chunk

    def read_exact(self, n):
        if n < 0:
            raise ValueError("negative read")
        self._fill(n)
        out = bytes(self.buf[self.pos:self.pos + n])
        self.pos += n
        return out

    def skip(self, n):
        if n < 0:
            raise ValueError("negative skip")
        buffered = len(self.buf) - self.pos
        if n <= buffered:
            self.pos += n
            return
        n -= buffered
        self.buf = bytearray()
        self.pos = 0
        if n:
            self.f.seek(n, os.SEEK_CUR)

    def u32(self):
        return struct.unpack("<I", self.read_exact(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read_exact(8))[0]

    def string(self, max_len):
        n = self.u64()
        if n > max_len:
            raise ValueError("string length %d over cap "
                             "%d" % (n, max_len))
        return self.read_exact(n).decode("utf-8",
                                         "replace")

    def scalar(self, vt):
        raw = self.read_exact(VT_SIZES[vt])
        if vt == 4:
            return struct.unpack("<I", raw)[0]
        if vt == 5:
            return struct.unpack("<i", raw)[0]
        if vt == 10:
            return struct.unpack("<Q", raw)[0]
        if vt == 11:
            return struct.unpack("<q", raw)[0]
        if vt == 6:
            return struct.unpack("<f", raw)[0]
        if vt == 12:
            return struct.unpack("<d", raw)[0]
        if vt == 7:
            return raw[0] != 0
        if vt == 2:
            return struct.unpack("<H", raw)[0]
        if vt == 3:
            return struct.unpack("<h", raw)[0]
        if vt in (0, 1):
            return raw[0]
        raise ValueError("bad scalar type %d" % vt)

    def read_value(self, vt, want):
        """Read one metadata value. Returns a summary
        when want is True (string value, array
        ('array', elem_type, count), or scalar);
        otherwise skips efficiently and returns None."""
        if vt == VT_STRING:
            if want:
                return self.string(4 << 20)
            n = self.u64()
            self.skip(n)
            return None
        if vt == VT_ARRAY:
            et = self.u32()
            n = self.u64()
            if et == VT_STRING:
                for _ in range(n):
                    ln = self.u64()
                    self.skip(ln)
            elif et in VT_SIZES:
                self.skip(VT_SIZES[et] * n)
            else:
                raise ValueError("bad array elem type "
                                 "%d" % et)
            return ("array", et, n) if want else None
        if want:
            return self.scalar(vt)
        self.skip(VT_SIZES[vt])
        return None


WANT_KEYS = ("tokenizer.ggml.model",
             "tokenizer.ggml.tokens",
             "general.architecture", "general.name")


def parse_header(reader):
    """Parse magic + metadata KVs from a StreamReader
    positioned at offset 0. Returns (tensor_count,
    meta) where meta holds the WANT_KEYS summaries plus
    every key containing 'mtp' or 'nextn'. The reader
    is left positioned at the tensor-info section."""
    magic = reader.read_exact(4)
    if magic != b"GGUF":
        raise ValueError("not a GGUF file (magic %r)"
                         % magic)
    reader.u32()  # version
    tensor_count = reader.u64()
    kv_count = reader.u64()
    meta = {}
    for _ in range(kv_count):
        key = reader.string(8192)
        vt = reader.u32()
        low = key.lower()
        want = (key in WANT_KEYS or "mtp" in low
                or "nextn" in low)
        val = reader.read_value(vt, want)
        if want:
            meta[key] = val
    return tensor_count, meta


def meta_summary(meta):
    toks = meta.get("tokenizer.ggml.tokens")
    vocab = toks[2] if isinstance(toks, tuple) else None
    return {"arch": meta.get("general.architecture"),
            "name": meta.get("general.name"),
            "tok_model": meta.get("tokenizer.ggml.model"),
            "vocab": vocab}


def special_keys(meta):
    return dict((k, v) for (k, v) in meta.items()
                if "mtp" in k.lower()
                or "nextn" in k.lower())


def fmt_val(v):
    if isinstance(v, tuple):
        return "array(elem_type=%s, count=%s)" % (v[1],
                                                  v[2])
    return str(v)[:200]


# ------------- enumeration -------------

def is_excluded(fname):
    low = fname.lower()
    if "mmproj" in low:
        return True
    m = SHARD_RE.search(fname)
    if m and int(m.group(1)) >= 2:
        return True
    return False


def enumerate_ggufs():
    """Return [(path, size)] deduplicated by
    (basename, size), sorted by path."""
    found = {}
    scanned = 0
    for root in (LM_MODELS, HF_HUB):
        if not os.path.isdir(root):
            log("scan: root not present: %s" % root)
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()
            for fname in sorted(filenames):
                scanned += 1
                if scanned > WALK_ENTRY_CAP:
                    log("scan: entry cap %d reached; "
                        "walk truncated"
                        % WALK_ENTRY_CAP)
                    break
                if not fname.lower().endswith(".gguf"):
                    continue
                if is_excluded(fname):
                    continue
                path = os.path.join(dirpath, fname)
                try:
                    size = os.path.getsize(path)
                except OSError:
                    continue
                key = (fname, size)
                if key not in found:
                    found[key] = (path, size)
                if len(found) % 50 == 0:
                    progress("scan", len(found),
                             len(found), "enumerating")
            if scanned > WALK_ENTRY_CAP:
                break
    if os.path.isdir(D_FORMATS):
        for fname in sorted(os.listdir(D_FORMATS)):
            if not fname.lower().endswith(".gguf"):
                continue
            if is_excluded(fname):
                continue
            path = os.path.join(D_FORMATS, fname)
            try:
                size = os.path.getsize(path)
            except OSError:
                continue
            key = (fname, size)
            if key not in found:
                found[key] = (path, size)
    out = sorted(found.values())
    progress("scan", len(out), len(out), "complete")
    return out


# ------------- MTP tensor walk -------------

def walk_tensor_names(reader, tensor_count):
    """Walk the tensor-info section from the reader's
    current position; return the list of tensor names
    matching an MTP needle (case-insensitive)."""
    matches = []
    for _ in range(tensor_count):
        name = reader.string(8192)
        n_dims = reader.u32()
        if n_dims > 8:
            raise ValueError("implausible n_dims %d "
                             "for tensor %r"
                             % (n_dims, name))
        reader.skip(n_dims * 8)   # dims
        reader.skip(4)            # type
        reader.skip(8)            # offset
        low = name.lower()
        if any(k in low for k in MTP_NEEDLES):
            matches.append(name)
    return matches


def probe_mtp(path):
    """Return (verdict_line, matches, tensor_count,
    special_meta) for one 27B file. Raises on any
    format surprise; the caller reports and moves on."""
    with open(path, "rb") as f:
        reader = StreamReader(f)
        tensor_count, meta = parse_header(reader)
        matches = walk_tensor_names(reader,
                                    tensor_count)
    return matches, tensor_count, special_keys(meta)


def resolve_mtp_files(all_files):
    """The LM Studio Q4_K_M plus the HF-cache IQ4_XS
    and Q3_K_XL copies, located by basename."""
    out = []
    if os.path.isfile(TARGET_PATH):
        out.append(TARGET_PATH)
    by_name = {}
    for (path, _size) in all_files:
        by_name.setdefault(os.path.basename(path),
                           path)
    for name in MTP_FILE_NAMES:
        path = by_name.get(name)
        if path and path not in out:
            out.append(path)
        elif not path:
            log("mtp: file not found on disk: %s"
                % name)
    return out


# ------------- main flow -------------

def main():
    log("=== VOCAB + MTP PROBE ===")
    if not os.path.isfile(TARGET_PATH):
        log("FATAL: target GGUF not found: %s"
            % TARGET_PATH)
        return 1
    with open(TARGET_PATH, "rb") as f:
        _tc, tmeta_raw = parse_header(StreamReader(f))
    tmeta = meta_summary(tmeta_raw)
    log("REFERENCE (target): arch=%s tokenizer=%s "
        "vocab=%s -- %s"
        % (tmeta["arch"], tmeta["tok_model"],
           tmeta["vocab"], TARGET_PATH))
    if tmeta["vocab"] is None:
        log("FATAL: could not read target vocab")
        return 1
    if tmeta["vocab"] != EXPECTED_VOCAB:
        log("NOTE: target vocab %s differs from the "
            "expected %d; using the target's own "
            "header as the reference"
            % (tmeta["vocab"], EXPECTED_VOCAB))

    # 1-2. enumerate + per-file header sweep
    files = enumerate_ggufs()
    log("scan: %d GGUF file(s) to inspect"
        % len(files))
    same_vocab = []
    total = len(files)
    for i, (path, size) in enumerate(files, 1):
        progress("headers", i, total, "parsing")
        try:
            with open(path, "rb") as f:
                _tc, raw = parse_header(
                    StreamReader(f))
            s = meta_summary(raw)
        except Exception as e:
            log("PARSE FAILED: %s (%r)" % (path, e))
            continue
        same = (s["vocab"] == tmeta["vocab"]
                and s["tok_model"]
                == tmeta["tok_model"])
        if same:
            same_vocab.append((size, path))
        log("MODEL %.2f GB arch=%s tokenizer=%s "
            "vocab=%s%s -- %s"
            % (size / 1e9, s["arch"], s["tok_model"],
               s["vocab"],
               " SAME-VOCAB" if same else "", path))
    progress("headers", total, total, "complete")

    # 3. MTP probe on the 27B files
    mtp_files = resolve_mtp_files(files)
    mtp_results = []  # (path, matches or None, count)
    for j, path in enumerate(mtp_files, 1):
        progress("mtp", j, len(mtp_files), "walking")
        log("MTP PROBE: %s" % path)
        try:
            matches, tcount, special = probe_mtp(path)
        except Exception as e:
            log("MTP PROBE FAILED: %s (%r)"
                % (path, e))
            mtp_results.append((path, None, None))
            continue
        for k in sorted(special):
            log("  META KEY: %s = %s"
                % (k, fmt_val(special[k])))
        if matches:
            log("  MTP PRESENT: %d matching tensor(s) "
                "of %d scanned"
                % (len(matches), tcount))
            for name in matches[:20]:
                log("    tensor: %s" % name)
        else:
            log("  MTP ABSENT: 0 matching tensors in "
                "%d scanned" % tcount)
        mtp_results.append((path, matches, tcount))
    progress("mtp", len(mtp_files), len(mtp_files),
             "complete")

    # 4. summary
    log("=== SUMMARY ===")
    log("SAME-VOCAB MODELS (%d):" % len(same_vocab))
    for (size, path) in sorted(same_vocab):
        log("  %.2f GB -- %s" % (size / 1e9, path))
    log("MTP VERDICTS:")
    for (path, matches, tcount) in mtp_results:
        if matches is None:
            log("  PROBE FAILED -- %s" % path)
        elif matches:
            log("  MTP PRESENT (%d matches) -- %s"
                % (len(matches), path))
        else:
            log("  MTP ABSENT (%d tensors scanned) "
                "-- %s" % (tcount, path))
    if same_vocab:
        size, path = sorted(same_vocab)[0]
        if size <= DRAFT_MAX_BYTES:
            log("DRAFT CANDIDATE FOUND: %s" % path)
        else:
            log("smallest same-vocab model is %.2f GB "
                "-- too big to be a draft"
                % (size / 1e9))
    else:
        log("no same-vocab models found")
    for (path, matches, _tc) in mtp_results:
        if matches:
            log("MTP HEAD PRESENT: %s" % path)
    log("=== VOCAB + MTP PROBE DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
