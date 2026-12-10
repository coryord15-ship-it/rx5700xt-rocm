# mtp-sidecar-bench.py
#
# Joe Link job: MTP SIDECAR BENCH for the RX 5700 XT
# rolling queue, item 3b.
#
# Question: the Qwen3.8-27B GGUFs carry a retained
# MTP (multi-token prediction) head -- metadata
# qwen35.nextn_predict_layers=1 and 4 nextn tensors
# (blk.64.nextn.eh_proj / enorm / hnorm /
# shared_head_norm). Can llama-speculative use that
# head, via a standalone MTP draft sidecar, to beat
# the target-alone baseline?
#
# Baseline of record (item 2, established): target
# alone on the RX 9070 XT via llama-cli = 38.09
# tok/s mean tg over 3 runs. This bench compares
# against that number; it does not re-run a baseline.
#
# Two stages in one script:
#   Stage 1 -- obtain the MTP draft sidecar:
#     (a) Preferred: download the single file
#         MTP/mtp-Qwen3.8-27B-Q4_0.gguf from HF repo
#         unsloth/Qwen3.8-27B-GGUF into the same
#         folder as the target GGUF. Bounded: the
#         expected size comes from HF repo metadata
#         FIRST and is enforced as a hard cap while
#         streaming; an existing file is never
#         overwritten (right size -> reused). After
#         download, the file is verified by parsing
#         its GGUF header/metadata with stdlib only:
#         magic must be GGUF, vocab must equal
#         248320 (the target's vocab), arch must be
#         qwen35, and the file must carry the
#         official full-draft tensor set (see
#         REQUIRED_SIDECAR_TENSORS: the official file
#         is a FULL draft model -- token_embd,
#         output, output_norm, the full blk.64.*
#         layer, PLUS the 4 nextn tensors; the
#         nextn-only assumption was proven wrong by
#         job 20261209-100842). Any failure falls
#         back to (b) with the reason recorded.
#     (b) Fallback: carve the sidecar out of the
#         on-disk 27B GGUF -- copy that SAME
#         full-draft tensor set (token_embd, output,
#         output_norm, all blk.64.* including
#         nextn.*) plus ALL of the source metadata
#         (which includes every key llama.cpp's
#         draft-mtp path reads: arch, tokenizer,
#         vocab, and the qwen35.nextn_predict_layers
#         key) into a standalone GGUF written with a
#         stdlib GGUF writer, so a carved file
#         mirrors the official sidecar and is
#         loadable. The result is verified with the
#         same verify_sidecar. An existing carve is
#         re-verified with the current rules and
#         never trusted on presence alone; a stale
#         unverified carve (the script's own file)
#         is removed and re-carved. If the carve
#         cannot be verified, stage 1 fails CLOSED:
#         stage 2 reports not-run with the reason.
#         A sidecar is never faked.
#   Stage 2 -- bench:
#     llama-speculative with the target Qwen3.8-27B
#     IQ4_XS and the draft BOTH on the RX 9070 XT
#     (the ROCm build has no valid gfx1010 kernel --
#     proven twice in item 2 -- so the 5700 XT is
#     not used here; both devices pin to the 9070 XT
#     matched BY NAME from --list-devices). The
#     target is pinned with the verified device
#     flag; the draft device flag is added only if
#     it verifies in --help. --model-draft <sidecar>
#     is always passed (llama-speculative requires
#     it, proven in item 2). --spec-type draft-mtp
#     is passed ONLY if both the flag spelling and
#     the draft-mtp value verify in the binary's
#     --help at runtime; every speculative flag
#     spelling is verified from --help with
#     token-boundary matching, and any unverifiable
#     core flag fails the bench closed to not-run.
#     Same 3 fixed prompts x 128 tokens as
#     speculative-bench.py (copied verbatim).
#     Per-run device evidence follows the same
#     standard as speculative-bench.py's final
#     version (see check_device_evidence): the
#     run's own output naming the expected card, OR
#     the verified -dev pin (device id mapped BY
#     NAME in this job's own --list-devices) present
#     on the run's real command line; a run naming
#     a different card is discarded as contradictory.
#     tg is parsed fail-closed (label-bound lines
#     only), acceptance stats are parsed fail-closed
#     (label-bound patterns only), and a speedup vs
#     38.09 may be claimed ONLY with non-None
#     acceptance stats AND all runs ok (the same
#     acceptance gate speculative-bench.py applies
#     to its SPECULATIVE_ARMS).
#
# House rules: PROGRESS lines throughout; LM Studio
# gate is a read-only check (abort if a model is
# loaded; nothing is ever unloaded or killed); no
# process killing (only children this script spawns
# are waited on, via subprocess.run timeouts); no
# writes outside this job's log, the sidecar file
# location stated above, and temp files the script
# cleans up; no network except the single bounded
# HF download in stage 1(a) (plus its one metadata
# lookup); argv-form subprocess only; stdin DEVNULL
# for every child; per-run timeout 420 s; soft
# overall deadline 6000 s (Joe Link agent hard cap
# is 7200 s), re-checked in every loop. Stdlib
# only. ASCII only.
import json
import os
import re
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BUILD = Path(r"D:\YourProject\moe-arm2\lemonade-b1392\build")
SPEC_EXE = BUILD / "llama-speculative.exe"

# Target discovery mirrors speculative-bench.py:
# IQ4_XS preferred (14.25 GB; the Q4_K_M file is
# 16.46 GB, larger than the 9070 XT's 16 GB before
# any KV cache).
TARGET_PREFERRED = Path(
    r"C:\Users\coryo\.cache\huggingface\hub"
    r"\models--unsloth--Qwen3.8-27B-GGUF\snapshots"
    r"\4ca720788d1e01f1bff70c033e0d0028fd02e502"
    r"\Qwen3.8-27B-UD-IQ4_XS.gguf")
TARGET_FALLBACK = Path(
    r"C:\Users\coryo\.lmstudio\models\unsloth"
    r"\Qwen3.8-27B-GGUF\Qwen3.8-27B-UD-Q4_K_M.gguf")

EXPECTED_VOCAB = 248320
BASELINE_TG = 38.09  # item 2: target alone, 9070 XT

HF_REPO = "unsloth/Qwen3.8-27B-GGUF"
HF_SIDECAR_PATH = "MTP/mtp-Qwen3.8-27B-Q4_0.gguf"
HF_API_TREE = ("https://huggingface.co/api/models/"
               + HF_REPO + "/tree/main/MTP")
HF_API_REPO = ("https://huggingface.co/api/models/"
               + HF_REPO)
HF_DOWNLOAD_URL = ("https://huggingface.co/" + HF_REPO
                   + "/resolve/main/" + HF_SIDECAR_PATH)
SIDECAR_NAME = "mtp-Qwen3.8-27B-Q4_0.gguf"
CARVED_NAME = "mtp-Qwen3.8-27B-carved.gguf"
NEXTN_PREFIX = "blk.64.nextn."
EXPECTED_ARCH = "qwen35"
# The official MTP sidecar is a FULL draft model, not
# a nextn-only file (proven by job 20261209-100842:
# the downloaded official file was rejected for its
# non-nextn tensors, and a nextn-only carve then
# failed to load with "tensor 'token_embd.weight'
# not found"). The required set below is exactly the
# tensor set of the official file: the embedding /
# output head, the full blk.64 transformer layer,
# and the 4 nextn tensors.
REQUIRED_SIDECAR_TENSORS = (
    "token_embd.weight",
    "output.weight",
    "output_norm.weight",
    "blk.64.attn_norm.weight",
    "blk.64.attn_q.weight",
    "blk.64.attn_q_norm.weight",
    "blk.64.attn_k.weight",
    "blk.64.attn_k_norm.weight",
    "blk.64.attn_v.weight",
    "blk.64.attn_output.weight",
    "blk.64.post_attention_norm.weight",
    "blk.64.ffn_gate.weight",
    "blk.64.ffn_up.weight",
    "blk.64.ffn_down.weight",
    "blk.64.nextn.eh_proj.weight",
    "blk.64.nextn.enorm.weight",
    "blk.64.nextn.hnorm.weight",
    "blk.64.nextn.shared_head_norm.weight",
)
REQUIRED_SIDECAR_SET = frozenset(REQUIRED_SIDECAR_TENSORS)
NEXTN_TENSORS = tuple(
    n for n in REQUIRED_SIDECAR_TENSORS if ".nextn." in n)


def select_sidecar_tensors(src_info):
    """Return (selected, missing): the source tensors
    forming the required full-draft sidecar set, in
    REQUIRED_SIDECAR_TENSORS order, plus the required
    names the source does not carry."""
    by_name = {}
    for t in src_info["tensors"]:
        by_name.setdefault(t["name"], t)
    selected = [by_name[n]
                for n in REQUIRED_SIDECAR_TENSORS
                if n in by_name]
    missing = [n for n in REQUIRED_SIDECAR_TENSORS
               if n not in by_name]
    return selected, missing

LM_BASE = "http://127.0.0.1:1298"
N_PREDICT = 128
CTX = 4096
RUN_TIMEOUT = 420
HELP_TIMEOUT = 60
NET_TIMEOUT = 60
DOWNLOAD_CHUNK = 1024 * 1024
VERBOSITY_CANDIDATES = ["--verbose", "-v"]
KNOWN_CARD_NEEDLES = ("9070", "5700")
SOFT_DEADLINE_S = 6000
START = time.time()

PROMPTS = [
    ("code",
     "Write a Python function that computes the nth "
     "Fibonacci number iteratively, then explain its "
     "time and space complexity step by step:"),
    ("repetitive",
     "The quick brown fox jumps over the lazy dog. "
     "The quick brown fox jumps over the lazy dog. "
     "The quick brown fox jumps over the lazy dog. "
     "Continue this exact pattern, numbering each "
     "repetition as you go:"),
    ("chat",
     "User: I am planning a weekend trip to the "
     "mountains with my family. What should I pack "
     "and what activities do you recommend?\n"
     "Assistant:"),
]

TOTAL_RUNS = len(PROMPTS)
RUN_COUNTER = [0]


def log(msg):
    print(msg, flush=True)


def progress(label, done, total, value):
    print("PROGRESS label=%s done=%d total=%d value=%s"
          % (label, done, total, value), flush=True)


def elapsed():
    return time.time() - START


def deadline_hit():
    return elapsed() > SOFT_DEADLINE_S


# ---------------- LM Studio gate ----------------

def lm_loaded_models():
    """Fail-closed LM Studio gate check.

    Returns (status, detail) where status is one of:
      "loaded"       -- positively established that a
                        model is loaded; detail is the
                        list of loaded model ids.
      "clear"        -- positively established that no
                        model is loaded (a well-formed
                        response listing no loaded
                        model, or LM Studio definitively
                        not running; see below).
      "indeterminate" -- the check cannot establish
                        the state; detail is the reason.
                        Callers MUST abort on this.

    A connection-refused error on the LM Studio port
    counts as "clear" (not running): LM Studio serves
    its API from that exact loopback port, so a
    refusal means no process is listening there at
    all, hence no LM Studio model can be loaded and
    competing for VRAM. Every other failure -- any
    HTTP error status, a timeout, a malformed or
    structurally unexpected response, or any other
    exception -- is ambiguous (the server might be
    running with a model loaded) and is therefore
    "indeterminate", never "clear".
    """
    import errno
    import socket
    import urllib.error
    try:
        req = urllib.request.Request(
            LM_BASE + "/api/v0/models",
            headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            status_code = getattr(r, "status", None)
            if status_code is not None \
                    and status_code != 200:
                return "indeterminate", (
                    "LM Studio API returned HTTP %s"
                    % status_code)
            raw = r.read().decode("utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict) \
                or not isinstance(data.get("data"), list):
            return "indeterminate", (
                "LM Studio API response malformed: "
                "expected an object with a 'data' list")
        loaded = []
        for m in data["data"]:
            if not isinstance(m, dict):
                return "indeterminate", (
                    "LM Studio API response malformed: "
                    "model entry is not an object")
            if m.get("state") == "loaded":
                loaded.append(m.get("id"))
        if loaded:
            return "loaded", loaded
        return "clear", []
    except urllib.error.HTTPError as e:
        # The server answered but with an error status:
        # its model state is unknown, not "clear".
        log("  LM Studio API check failed: %r" % (e,))
        return "indeterminate", (
            "LM Studio API HTTP error: %r" % (e,))
    except urllib.error.URLError as e:
        reason = getattr(e, "reason", None)
        # Definitive connection-refused only: see the
        # docstring justification above.
        if isinstance(reason, ConnectionRefusedError) \
                or getattr(reason, "errno", None) in (
                    errno.ECONNREFUSED, 10061):
            log("  LM Studio API unreachable "
                "(connection refused): LM Studio is "
                "not running on %s" % LM_BASE)
            return "clear", []
        log("  LM Studio API check failed: %r" % (e,))
        return "indeterminate", (
            "LM Studio API unreachable, state unknown: "
            "%r" % (e,))
    except (TimeoutError, socket.timeout) as e:
        log("  LM Studio API check failed: %r" % (e,))
        return "indeterminate", (
            "LM Studio API timed out: %r" % (e,))
    except Exception as e:
        log("  LM Studio API check failed: %r" % (e,))
        return "indeterminate", (
            "LM Studio API check failed: %r" % (e,))


# ---------------- subprocess helper ----------------

def run_capture(exe, args, timeout_s, cwd=None):
    """Run one child process this script spawned and
    capture combined output. subprocess.run's timeout
    kills only that child -- nothing else on the
    machine is ever touched. stdin is DEVNULL for
    every child, so no child can block on console
    input."""
    try:
        p = subprocess.run([str(exe)] + args,
                           capture_output=True, text=True,
                           stdin=subprocess.DEVNULL,
                           timeout=timeout_s,
                           cwd=str(cwd) if cwd else None)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired as e:
        out = ""
        if e.stdout:
            out += e.stdout.decode("utf-8", "replace") \
                if isinstance(e.stdout, bytes) else e.stdout
        if e.stderr:
            out += e.stderr.decode("utf-8", "replace") \
                if isinstance(e.stderr, bytes) else e.stderr
        return None, out + "\n[TIMEOUT after %ds]" % timeout_s
    except Exception as e:
        return None, "ERROR: %r" % (e,)


def log_tail(out, n=30):
    for line in out.strip().splitlines()[-n:]:
        log("    %s" % line.rstrip())


# ---------------- help / flag verification ----------------

def flag_in_help(help_text, spelling):
    """True if `spelling` appears in the help text as
    a standalone token (start-of-token boundary on
    the left, non-word char or end on the right), so
    e.g. '-m' does not match inside '--model'."""
    pat = r"(?<![\w-])" + re.escape(spelling) + r"(?![\w-])"
    return re.search(pat, help_text) is not None


def pick_flag(help_text, candidates, what):
    """Return the first candidate spelling verified
    in the help text, or None (caller fails closed)."""
    for cand in candidates:
        if flag_in_help(help_text, cand):
            log("  flag verified: %s -> %s" % (what, cand))
            return cand
    log("  flag NOT verified for %s (tried %s)"
        % (what, ", ".join(candidates)))
    return None


def fetch_help(exe):
    rc, out = run_capture(exe, ["--help"], HELP_TIMEOUT,
                          cwd=exe.parent)
    log("--- %s --help rc=%s (%d chars)"
        % (exe.name, rc, len(out)))
    if rc is None:
        log("  %s --help failed/timed out; treating "
            "as no help text" % exe.name)
        return ""
    return out


# ---------------- device enumeration ----------------

def list_devices(exe):
    """Parse the binary's --list-devices into
    {device_id_token: name}. Lines look like
    'ROCm0: AMD Radeon RX 9070 XT (16304 MiB)'."""
    rc, out = run_capture(exe, ["--list-devices"],
                          HELP_TIMEOUT, cwd=exe.parent)
    log("--- %s --list-devices rc=%s" % (exe.name, rc))
    devs = {}
    for line in out.splitlines():
        if line.strip():
            log("    %s" % line.rstrip())
        m = re.match(r"\s*([A-Za-z]+\d+):\s*(.+)", line)
        if m and ("Radeon" in m.group(2)
                  or "Graphics" in m.group(2)):
            devs[m.group(1)] = m.group(2).strip()
    return devs


def find_device(devs, needle):
    for dev_id, name in devs.items():
        if needle in name:
            return dev_id, name
    return None, None


# ---------------- GGUF parsing (stdlib only) ----------------
# GGUF layout: magic "GGUF", u32 version, u64 tensor
# count, u64 metadata kv count, then metadata KVs
# (string key, u32 value type, value), then tensor
# infos (string name, u32 n_dims, u64 dims[], u32
# ggml type, u64 offset relative to the aligned
# data section), padding to general.alignment
# (default 32), then tensor data.

GGUF_MAGIC = b"GGUF"
# metadata value types
T_UINT8, T_INT8, T_UINT16, T_INT16 = 0, 1, 2, 3
T_UINT32, T_INT32, T_FLOAT32, T_BOOL = 4, 5, 6, 7
T_STRING, T_ARRAY, T_UINT64, T_INT64, T_FLOAT64 = \
    8, 9, 10, 11, 12

_SCALAR_FMT = {
    T_UINT8: ("<B", 1), T_INT8: ("<b", 1),
    T_UINT16: ("<H", 2), T_INT16: ("<h", 2),
    T_UINT32: ("<I", 4), T_INT32: ("<i", 4),
    T_FLOAT32: ("<f", 4), T_BOOL: ("<B", 1),
    T_UINT64: ("<Q", 8), T_INT64: ("<q", 8),
    T_FLOAT64: ("<d", 8),
}

# ggml type -> (elements per block, bytes per block).
# Covers the types a Qwen GGUF's sidecar tensors can
# plausibly use (norms/projections are F32/F16 or a
# standard quant). An unknown type fails the carve
# closed rather than guessing a tensor size.
GGML_TYPES = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    15: (256, 292),  # Q8_K
    # Real ggml enum beyond Q8_K (ggml.h): 16 IQ2_XXS,
    # 17 IQ2_XS, 18 IQ3_XXS, 19 IQ1_S, 20 IQ4_NL,
    # 21 IQ3_S, 22 IQ2_S, 23 IQ4_XS, 24 I8, 25 I16,
    # 26 I32, 27 I64, 28 F64, 29 IQ3_M, 30 BF16.
    # Types whose block geometry is not listed here
    # (16-19, 21, 22, 29 and any other unlisted id)
    # are deliberately OMITTED so tensor_nbytes fails
    # closed on them rather than guessing a size.
    20: (32, 18),   # IQ4_NL
    23: (256, 136),  # IQ4_XS
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    30: (1, 2),     # BF16
}


class GGUFError(Exception):
    pass


def _read_exact(f, n):
    data = f.read(n)
    if len(data) != n:
        raise GGUFError("short read: wanted %d, got %d"
                        % (n, len(data)))
    return data


def _read_scalar(f, vtype):
    fmt, size = _SCALAR_FMT[vtype]
    return struct.unpack(fmt, _read_exact(f, size))[0]


def _read_string(f):
    n = struct.unpack("<Q", _read_exact(f, 8))[0]
    if n > 100000000:
        raise GGUFError("implausible string length %d" % n)
    return _read_exact(f, n).decode("utf-8", "replace")


def _read_value(f, vtype, depth=0):
    """Return (value, array_elem_type_or_None). For
    arrays, value is a list; strings decode to str."""
    if vtype == T_STRING:
        return _read_string(f), None
    if vtype == T_ARRAY:
        if depth > 4:
            raise GGUFError("array nesting too deep")
        etype = struct.unpack("<I", _read_exact(f, 4))[0]
        n = struct.unpack("<Q", _read_exact(f, 8))[0]
        if n > 100000000:
            raise GGUFError("implausible array length %d" % n)
        vals = []
        for _ in range(n):
            v, _ = _read_value(f, etype, depth + 1)
            vals.append(v)
        return vals, etype
    if vtype in _SCALAR_FMT:
        return _read_scalar(f, vtype), None
    raise GGUFError("unknown metadata value type %d"
                    % vtype)


def gguf_vocab(meta):
    """Vocab size from parsed metadata, or None.
    Prefers the tokenizer token list length (the
    authoritative count); falls back to any
    '<arch>.vocab_size' style integer key."""
    tokens = meta.get("tokenizer.ggml.tokens")
    if isinstance(tokens, list) and tokens:
        return len(tokens)
    for key in sorted(meta):
        if key.endswith("vocab_size"):
            val = meta[key]
            if isinstance(val, int) and val > 0:
                return val
    return None


def parse_gguf(path):
    """Parse a GGUF file's header, metadata and
    tensor infos (no tensor data is loaded). Returns
    a dict; raises GGUFError on any structural
    problem. Metadata values keep their types via a
    parallel 'meta_types' map: key -> (vtype,
    array_elem_type)."""
    info = {"path": str(path)}
    with open(path, "rb") as f:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise GGUFError("bad magic %r (not GGUF)"
                            % (magic,))
        info["magic_ok"] = True
        version = struct.unpack("<I", _read_exact(f, 4))[0]
        info["version"] = version
        if version not in (2, 3):
            raise GGUFError("unsupported GGUF version %d"
                            % version)
        tensor_count = struct.unpack(
            "<Q", _read_exact(f, 8))[0]
        kv_count = struct.unpack(
            "<Q", _read_exact(f, 8))[0]
        meta = {}
        meta_types = {}
        meta_order = []
        for _ in range(kv_count):
            key = _read_string(f)
            vtype = struct.unpack(
                "<I", _read_exact(f, 4))[0]
            val, etype = _read_value(f, vtype)
            meta[key] = val
            meta_types[key] = (vtype, etype)
            meta_order.append(key)
        tensors = []
        for _ in range(tensor_count):
            name = _read_string(f)
            n_dims = struct.unpack(
                "<I", _read_exact(f, 4))[0]
            if n_dims > 8:
                raise GGUFError("tensor %s: n_dims %d"
                                % (name, n_dims))
            dims = []
            for _ in range(n_dims):
                dims.append(struct.unpack(
                    "<Q", _read_exact(f, 8))[0])
            dtype = struct.unpack(
                "<I", _read_exact(f, 4))[0]
            offset = struct.unpack(
                "<Q", _read_exact(f, 8))[0]
            tensors.append({"name": name,
                            "dims": dims,
                            "type": dtype,
                            "offset": offset})
        header_end = f.tell()
    alignment = meta.get("general.alignment", 32)
    if not isinstance(alignment, int) or alignment <= 0:
        alignment = 32
    data_start = (header_end + alignment - 1) \
        // alignment * alignment
    info["tensor_count"] = tensor_count
    info["meta"] = meta
    info["meta_types"] = meta_types
    info["meta_order"] = meta_order
    info["tensors"] = tensors
    info["alignment"] = alignment
    info["data_start"] = data_start
    info["file_size"] = os.path.getsize(path)
    info["vocab"] = gguf_vocab(meta)
    return info


def tensor_nbytes(tensor):
    """Exact byte size of one tensor from its dims
    and ggml type. Raises GGUFError on an unknown
    type or a non-divisible element count."""
    dtype = tensor["type"]
    if dtype not in GGML_TYPES:
        raise GGUFError("tensor %s: unknown ggml type "
                        "%d; size cannot be computed"
                        % (tensor["name"], dtype))
    block_elems, block_bytes = GGML_TYPES[dtype]
    n = 1
    for d in tensor["dims"]:
        n *= d
    if n % block_elems != 0:
        raise GGUFError("tensor %s: %d elements not "
                        "divisible by block %d"
                        % (tensor["name"], n, block_elems))
    return n // block_elems * block_bytes


def verify_sidecar(path, expect_tensor_names=None):
    """Verify a candidate sidecar by parsing it.
    Returns (ok, detail). Requires: GGUF magic,
    vocab == EXPECTED_VOCAB, arch == EXPECTED_ARCH,
    at least one tensor, EVERY tensor of the
    official full-draft required set
    (REQUIRED_SIDECAR_TENSORS: token_embd, output,
    output_norm, the full blk.64.* layer and all 4
    nextn tensors), and -- when expect_tensor_names
    is given -- an exact name match with that set.
    Fails closed with the missing names if any
    required tensor is absent."""
    try:
        info = parse_gguf(path)
    except Exception as e:
        return False, "GGUF parse failed: %r" % (e,)
    if info["vocab"] != EXPECTED_VOCAB:
        return False, ("vocab %r != expected %d"
                       % (info["vocab"], EXPECTED_VOCAB))
    arch = info["meta"].get("general.architecture")
    if arch != EXPECTED_ARCH:
        return False, ("arch %r != expected %s"
                       % (arch, EXPECTED_ARCH))
    names = [t["name"] for t in info["tensors"]]
    if not names:
        return False, "sidecar contains no tensors"
    missing = [n for n in REQUIRED_SIDECAR_TENSORS
               if n not in names]
    if missing:
        return False, ("sidecar missing required "
                       "full-draft tensors: %s"
                       % (missing,))
    if expect_tensor_names is not None \
            and sorted(names) != sorted(expect_tensor_names):
        return False, ("tensor names %s != expected "
                       "sidecar tensor set %s"
                       % (sorted(names),
                          sorted(expect_tensor_names)))
    # Data-bounds check: every tensor's data must lie
    # entirely inside the file, so a mis-sized carve
    # (e.g. from a wrong ggml type size) can never
    # pass verification.
    for t in info["tensors"]:
        try:
            nbytes = tensor_nbytes(t)
        except GGUFError as e:
            return False, ("tensor size cannot be "
                           "verified: %s" % e)
        end = info["data_start"] + t["offset"] + nbytes
        if end > info["file_size"]:
            return False, ("tensor %s data out of "
                           "bounds: data_start %d + "
                           "offset %d + size %d = %d > "
                           "file size %d"
                           % (t["name"],
                              info["data_start"],
                              t["offset"], nbytes, end,
                              info["file_size"]))
    return True, ("verified: %d tensors (full-draft "
                  "set incl. all %d nextn), vocab "
                  "%d, arch %s"
                  % (len(names), len(NEXTN_TENSORS),
                     info["vocab"], arch))


# ---------------- GGUF writing (carve) ----------------

def _write_string(f, s):
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def _write_value(f, vtype, etype, val):
    if vtype == T_STRING:
        _write_string(f, val)
        return
    if vtype == T_ARRAY:
        f.write(struct.pack("<I", etype))
        f.write(struct.pack("<Q", len(val)))
        for item in val:
            _write_value(f, etype, None, item)
        return
    fmt, _size = _SCALAR_FMT[vtype]
    if vtype == T_BOOL:
        val = 1 if val else 0
    f.write(struct.pack(fmt, val))


def carve_sidecar(src_path, src_info, dst_path):
    """Write a standalone GGUF at dst_path holding
    the source's full-draft sidecar tensor set
    (REQUIRED_SIDECAR_TENSORS: token_embd, output,
    output_norm, all blk.64.* including nextn.* --
    the same set the official sidecar carries, so a
    carved file mirrors it and is loadable as a
    draft model) plus a full copy of the source
    metadata (arch, tokenizer, vocab and
    qwen35.nextn_predict_layers included -- the keys
    llama.cpp's draft-mtp path reads). The result is
    verified with verify_sidecar. Returns
    (ok, detail). Never overwrites an existing
    dst_path."""
    if dst_path.exists():
        return False, ("carve target already exists "
                       "(never overwritten): %s"
                       % dst_path)
    selected, missing = select_sidecar_tensors(src_info)
    if missing:
        return False, ("source GGUF is missing "
                       "required sidecar tensors, "
                       "cannot carve a loadable "
                       "full-draft sidecar: %s"
                       % (missing,))
    log("  carve: %d sidecar tensors: %s"
        % (len(selected),
           [t["name"] for t in selected]))
    try:
        sizes = [tensor_nbytes(t) for t in selected]
    except GGUFError as e:
        return False, "carve aborted: %s" % e
    alignment = src_info["alignment"]
    # Offsets: each tensor starts aligned, in order.
    offsets = []
    cur = 0
    for size in sizes:
        offsets.append(cur)
        cur += size
        cur = (cur + alignment - 1) // alignment \
            * alignment
    tmp_path = dst_path.with_name(dst_path.name + ".tmp")
    try:
        with open(src_path, "rb") as src, \
                open(tmp_path, "wb") as out:
            out.write(GGUF_MAGIC)
            out.write(struct.pack(
                "<I", src_info["version"]))
            out.write(struct.pack("<Q", len(selected)))
            out.write(struct.pack(
                "<Q", len(src_info["meta_order"])))
            for key in src_info["meta_order"]:
                vtype, etype = \
                    src_info["meta_types"][key]
                _write_string(out, key)
                out.write(struct.pack("<I", vtype))
                _write_value(out, vtype, etype,
                             src_info["meta"][key])
            for t, off in zip(selected, offsets):
                _write_string(out, t["name"])
                out.write(struct.pack(
                    "<I", len(t["dims"])))
                for d in t["dims"]:
                    out.write(struct.pack("<Q", d))
                out.write(struct.pack("<I", t["type"]))
                out.write(struct.pack("<Q", off))
            pad = (alignment - out.tell() % alignment) \
                % alignment
            out.write(b"\x00" * pad)
            # Data section begins right after the
            # padding just written; tensor offsets are
            # relative to it.
            data_begin = out.tell()
            for t, off, size in zip(selected, offsets,
                                    sizes):
                target_pos = data_begin + off
                if target_pos > out.tell():
                    out.write(b"\x00"
                              * (target_pos - out.tell()))
                src.seek(src_info["data_start"]
                         + t["offset"])
                remaining = size
                while remaining > 0:
                    if deadline_hit():
                        raise GGUFError(
                            "soft deadline reached "
                            "during carve")
                    chunk = src.read(
                        min(DOWNLOAD_CHUNK, remaining))
                    if not chunk:
                        raise GGUFError(
                            "short tensor data for %s"
                            % t["name"])
                    out.write(chunk)
                    remaining -= len(chunk)
        # Re-check immediately before the replace:
        # the destination must still not exist (the
        # entry check alone leaves a race window in
        # which another file could appear there).
        if dst_path.exists():
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except Exception:
                pass
            return False, ("carve target appeared "
                           "before replace (never "
                           "overwritten): %s" % dst_path)
        os.replace(str(tmp_path), str(dst_path))
    except Exception as e:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:
            pass
        return False, "carve write failed: %r" % (e,)
    ok, detail = verify_sidecar(
        dst_path,
        expect_tensor_names=[t["name"] for t in selected])
    if not ok:
        # The placed file failed verification: remove
        # it so an unverified file never sits at the
        # final path or blocks future runs.
        try:
            if dst_path.exists():
                dst_path.unlink()
        except Exception:
            pass
        return False, ("carved sidecar failed "
                       "verification (placed file "
                       "removed): %s" % detail)
    return True, ("carved + verified: %s (%s)"
                  % (dst_path, detail))


# ---------------- stage 1(a): bounded HF download ----------------

def hf_expected_size():
    """Expected byte size of the sidecar from HF
    repo metadata, or None. Tries the MTP tree
    listing first (carries per-file sizes), then the
    repo sibling list."""
    try:
        req = urllib.request.Request(
            HF_API_TREE,
            headers={"Accept": "application/json"})
        with urllib.request.urlopen(
                req, timeout=NET_TIMEOUT) as r:
            entries = json.loads(
                r.read().decode("utf-8"))
        for e in entries:
            if e.get("path") == HF_SIDECAR_PATH:
                size = e.get("size")
                if size is None and isinstance(
                        e.get("lfs"), dict):
                    size = e["lfs"].get("size")
                if isinstance(size, int) and size > 0:
                    return size
        log("  HF tree metadata: sidecar entry/size "
            "not found; trying repo metadata")
    except Exception as e:
        log("  HF tree metadata failed: %r" % (e,))
    try:
        req = urllib.request.Request(
            HF_API_REPO,
            headers={"Accept": "application/json"})
        with urllib.request.urlopen(
                req, timeout=NET_TIMEOUT) as r:
            data = json.loads(r.read().decode("utf-8"))
        for s in data.get("siblings", []):
            if s.get("rfilename") == HF_SIDECAR_PATH:
                size = s.get("size")
                if isinstance(size, int) and size > 0:
                    return size
    except Exception as e:
        log("  HF repo metadata failed: %r" % (e,))
    return None


def download_sidecar(dst_path):
    """Stage 1(a). Returns (path_or_None, detail).
    Bounded single-file download: expected size from
    HF metadata is a hard cap; an existing file is
    never overwritten."""
    progress("stage1-download", 0, 3, "metadata")
    expected = hf_expected_size()
    if expected is None:
        return None, ("HF metadata gave no expected "
                      "size for %s; refusing an "
                      "unbounded download"
                      % HF_SIDECAR_PATH)
    log("  HF expected sidecar size: %d bytes"
        % expected)
    if dst_path.is_file():
        have = dst_path.stat().st_size
        if have == expected:
            ok, detail = verify_sidecar(dst_path)
            if ok:
                return dst_path, ("existing sidecar "
                                  "reused: %s" % detail)
            return None, ("existing sidecar at %s has "
                          "the right size but failed "
                          "verification (%s); not "
                          "overwriting it"
                          % (dst_path, detail))
        return None, ("existing file at %s has size "
                      "%d != expected %d; not "
                      "overwriting it"
                      % (dst_path, have, expected))
    progress("stage1-download", 1, 3, "download")
    tmp_path = dst_path.with_name(dst_path.name + ".part")
    written = 0
    try:
        req = urllib.request.Request(
            HF_DOWNLOAD_URL,
            headers={"User-Agent": "mtp-sidecar-bench"})
        with urllib.request.urlopen(
                req, timeout=NET_TIMEOUT) as r, \
                open(tmp_path, "wb") as out:
            clen = r.headers.get("Content-Length")
            if clen is not None and int(clen) > expected:
                # Raise (do NOT return directly here):
                # returning inside this with block would
                # bypass the .part cleanup in the except
                # handler below and leak the temp file.
                raise GGUFError(
                    "HF Content-Length %s exceeds "
                    "expected size %d; aborting download"
                    % (clen, expected))
            while True:
                if deadline_hit():
                    raise GGUFError("soft deadline "
                                    "reached during "
                                    "download")
                chunk = r.read(DOWNLOAD_CHUNK)
                if not chunk:
                    break
                written += len(chunk)
                if written > expected:
                    raise GGUFError(
                        "download exceeded the "
                        "expected-size cap (%d > %d)"
                        % (written, expected))
                out.write(chunk)
    except Exception as e:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:
            pass
        return None, "download failed: %r" % (e,)
    if written != expected:
        try:
            tmp_path.unlink()
        except Exception:
            pass
        return None, ("download size mismatch: got %d, "
                      "expected %d" % (written, expected))
    if dst_path.exists():
        # Appeared while downloading: never overwrite.
        try:
            tmp_path.unlink()
        except Exception:
            pass
        return None, ("sidecar path appeared during "
                      "download; not overwriting: %s"
                      % dst_path)
    os.replace(str(tmp_path), str(dst_path))
    progress("stage1-download", 2, 3, "verify")
    ok, detail = verify_sidecar(dst_path)
    if not ok:
        # Delete the unverified file at the final
        # path so it never sits there unverified or
        # blocks future runs.
        try:
            if dst_path.exists():
                dst_path.unlink()
        except Exception:
            pass
        return None, ("downloaded sidecar failed "
                      "verification (file removed): %s"
                      % detail)
    progress("stage1-download", 3, 3, "ok")
    return dst_path, ("downloaded + verified: %s"
                      % detail)


def obtain_sidecar(target):
    """Stage 1 driver. Returns (path_or_None,
    how, detail): try (a) download, then (b) carve."""
    log("=== STAGE 1: obtain MTP draft sidecar ===")
    # The sidecar destination is PINNED to the LM
    # Studio Qwen3.8-27B-GGUF folder (the
    # TARGET_FALLBACK folder), regardless of which
    # target GGUF was selected for the bench. Deriving
    # it from target.parent would, when the HF-cache
    # TARGET_PREFERRED target is selected, drop the
    # downloaded sidecar and the carved GGUF inside
    # the HF snapshot folder.
    folder = TARGET_FALLBACK.parent
    dl_path = folder / SIDECAR_NAME
    path, detail = download_sidecar(dl_path)
    if path is not None:
        log("  stage 1(a) OK: %s" % detail)
        return path, "download", detail
    log("  stage 1(a) failed, falling back to "
        "carve: %s" % detail)
    progress("stage1-carve", 0, 2, "parse-source")
    try:
        src_info = parse_gguf(target)
    except Exception as e:
        return None, "none", ("stage 1(a) failed "
                              "(%s); stage 1(b): "
                              "source GGUF parse "
                              "failed: %r" % (detail, e))
    log("  source: %d tensors, vocab %s, arch %s"
        % (src_info["tensor_count"], src_info["vocab"],
           src_info["meta"].get(
               "general.architecture")))
    if src_info["vocab"] != EXPECTED_VOCAB:
        return None, "none", ("stage 1(a) failed "
                              "(%s); stage 1(b): "
                              "source vocab %r != %d"
                              % (detail, src_info["vocab"],
                                 EXPECTED_VOCAB))
    carved_path = folder / CARVED_NAME
    if carved_path.is_file():
        # Re-verify any existing carve with the
        # CURRENT verify_sidecar: a carve left by an
        # earlier run (e.g. the stale nextn-only carve
        # from job 20261209-100842, which llama.cpp
        # cannot load) must never be trusted on its
        # presence alone. The expected set is the
        # required full-draft set as present in the
        # source.
        expected_names = [t["name"] for t in
                          select_sidecar_tensors(
                              src_info)[0]]
        ok, vdetail = verify_sidecar(
            carved_path,
            expect_tensor_names=expected_names)
        if ok:
            progress("stage1-carve", 2, 2, "reused")
            return carved_path, "carve-reused", \
                ("existing carved sidecar reused: %s"
                 % vdetail)
        # This is the script's OWN carved file (the
        # CARVED_NAME path is written only by this
        # script's carve), so removing the stale
        # unverified file and re-carving is allowed;
        # the download path's no-overwrite rule for a
        # verified file is untouched.
        log("  existing carved sidecar failed "
            "verification (%s); removing the stale "
            "unverified carve and re-carving"
            % vdetail)
        try:
            carved_path.unlink()
        except Exception as e:
            return None, "none", ("stage 1(a) failed "
                                  "(%s); stage 1(b): "
                                  "stale carved sidecar "
                                  "failed verification "
                                  "(%s) and could not "
                                  "be removed: %r"
                                  % (detail, vdetail, e))
    progress("stage1-carve", 1, 2, "carve")
    ok, cdetail = carve_sidecar(target, src_info,
                                carved_path)
    if not ok:
        return None, "none", ("stage 1(a) failed "
                              "(%s); stage 1(b) failed: "
                              "%s" % (detail, cdetail))
    progress("stage1-carve", 2, 2, "ok")
    log("  stage 1(b) OK: %s" % cdetail)
    return carved_path, "carve", cdetail


# ---------------- output parsing (fail-closed) ----------------

def parse_perf(out):
    """Return (tg_tps, pp_tps) from llama.cpp timing
    lines. tg stays None unless a line containing
    'eval time' but not 'prompt eval' matched -- an
    unlabelled 'tokens per second' figure is never
    promoted to the generation rate."""
    tg = pp = None
    for line in out.splitlines():
        m = re.search(r"([\d]+\.[\d]+)\s*tokens per second",
                      line)
        if not m:
            continue
        val = float(m.group(1))
        if "prompt eval" in line:
            pp = val
        elif "eval time" in line:
            tg = val
    return tg, pp


def parse_acceptance(out):
    """Draft acceptance, percent or None. Only
    patterns bound to an explicit acceptance stat
    label are tried (plus the labelled counts form);
    absence is None, never invented."""
    pats = [
        r"acceptance rate[^0-9]*([\d]+\.[\d]+)\s*%",
        r"draft acceptance[^0-9]*([\d]+\.[\d]+)\s*%",
    ]
    for pat in pats:
        m = re.search(pat, out, re.IGNORECASE)
        if m:
            return float(m.group(1))
    m = re.search(r"accepted\s*[=:]\s*(\d+)\D{0,40}?"
                  r"(?:drafted|proposed|total)\s*[=:]\s*(\d+)",
                  out, re.IGNORECASE)
    if m and int(m.group(2)) > 0:
        return 100.0 * int(m.group(1)) / int(m.group(2))
    return None


# ---------------- device evidence ----------------

def check_device_evidence(out, args, banner_needles,
                          pinned):
    """Decide whether a finished run's device
    evidence is trustworthy (same standard as
    speculative-bench.py's final version). `pinned`
    is a sequence of (device_flag, device_id,
    needle) triples: device_id is the id THIS job's
    setup mapped BY NAME from the binary's own
    --list-devices to the card `needle` names, and
    device_flag is that binary's --help-verified
    device flag. Rules, in order:
      1. Output names every expected card: trusted.
      2. Output names a known card that is NOT
         expected: NOT trusted (contradiction).
      3. Output names no known card: trusted ONLY
         if pinning covers every expected needle
         AND each (flag, device_id) pair is present,
         flag immediately followed by its id, on the
         run's real command line."""
    named = [n for n in KNOWN_CARD_NEEDLES if n in out]
    missing = [n for n in banner_needles if n not in out]
    if not missing:
        return True, ("banner names expected "
                      "card(s): %s"
                      % ", ".join(banner_needles))
    unexpected = [n for n in named
                  if n not in banner_needles]
    if unexpected:
        return False, ("run output names unexpected "
                       "card(s) %s instead of %s; "
                       "contradicts the pinned device"
                       % (", ".join(unexpected),
                          ", ".join(missing)))
    if not pinned:
        return False, ("run output names no card and "
                       "no pinned-device evidence was "
                       "supplied for %s"
                       % ", ".join(missing))
    pinned_needles = [p[2] for p in pinned]
    for needle in banner_needles:
        if needle not in pinned_needles:
            return False, ("run output names no card "
                           "and pinning does not cover "
                           "the %s card" % needle)
    for (flag, dev_id, needle) in pinned:
        if flag is None or dev_id is None:
            return False, ("pinned evidence for the "
                           "%s card is incomplete "
                           "(flag=%s, device=%s)"
                           % (needle, flag, dev_id))
        try:
            idx = args.index(flag)
        except ValueError:
            return False, ("device flag %s for the "
                           "%s card (%s) is not on the "
                           "run command line"
                           % (flag, needle, dev_id))
        if idx + 1 >= len(args) or args[idx + 1] != dev_id:
            return False, ("device flag %s on the run "
                           "command line is not "
                           "followed by the by-name "
                           "device id %s for the %s card"
                           % (flag, dev_id, needle))
    return True, ("no card named in run output; "
                  "trusted via setup pinning: %s"
                  % "; ".join("%s %s=%s (by-name "
                              "device for %s)"
                              % ("device flag", flag,
                                 dev_id, needle)
                              for (flag, dev_id, needle)
                              in pinned))


# ---------------- bench runs ----------------

def run_one(exe, args, prompt_name, banner_needles,
            pinned=()):
    RUN_COUNTER[0] += 1
    progress("runs", RUN_COUNTER[0], TOTAL_RUNS,
             prompt_name)
    res = {"prompt": prompt_name, "tg": None, "pp": None,
           "accept_pct": None, "status": "not-run"}
    rc, out = run_capture(exe, args, RUN_TIMEOUT,
                          cwd=exe.parent)
    log_tail(out, 20)
    log("    run rc=%s" % rc)
    if rc is None:
        res["status"] = "timed out after %ds" % RUN_TIMEOUT
        return res
    if rc != 0:
        res["status"] = "exited rc=%s" % rc
        return res
    trusted, evidence = check_device_evidence(
        out, args, banner_needles, pinned)
    log("  device evidence: %s" % evidence)
    if not trusted:
        res["status"] = ("DISCARDED: %s; numbers not "
                         "trusted" % evidence)
        log("  run numbers discarded: %s" % evidence)
        return res
    tg, pp = parse_perf(out)
    if tg is None:
        res["status"] = "no tokens-per-second parsed"
        return res
    res["tg"] = tg
    res["pp"] = pp
    res["accept_pct"] = parse_acceptance(out)
    res["status"] = "ok"
    return res


def run_bench(exe, args_for_prompt, pinned):
    """Run the 3 fixed prompts. The arm counts as ok
    ONLY if every run is ok AND a non-None
    acceptance stat was seen (the speculative
    acceptance gate: tg alone proves nothing about
    whether the MTP draft engaged)."""
    res = {"runs": [], "tg_mean": None,
           "accept_mean": None, "status": "not-run"}
    for (pname, ptext) in PROMPTS:
        if deadline_hit():
            res["status"] = ("not-run: soft deadline "
                             "%ds reached during the "
                             "bench (%d/%d runs "
                             "launched)"
                             % (SOFT_DEADLINE_S,
                                len(res["runs"]),
                                len(PROMPTS)))
            log("  %s" % res["status"])
            return res
        r = run_one(exe, args_for_prompt(pname, ptext),
                    pname, ["9070"], pinned=pinned)
        res["runs"].append(r)
        log("  [mtp/%s] tg=%s accept=%s status=%s"
            % (pname,
               ("%.2f" % r["tg"]) if r["tg"] else "--",
               ("%.1f%%" % r["accept_pct"])
               if r["accept_pct"] is not None else "--",
               r["status"]))
    oks = [r for r in res["runs"] if r["status"] == "ok"]
    if len(oks) == len(PROMPTS):
        res["tg_mean"] = sum(r["tg"] for r in oks) / len(oks)
        accs = [r["accept_pct"] for r in oks
                if r["accept_pct"] is not None]
        # Require EVERY ok run to carry acceptance
        # stats: computing the mean from a subset
        # would let 1 of 3 runs with stats claim ok
        # plus a speedup for the whole arm.
        if not oks or len(accs) != len(oks):
            missing = len(oks) - len(accs)
            res["accept_mean"] = None
            res["status"] = ("incomplete: acceptance "
                             "stats missing for %d/%d "
                             "runs"
                             % (missing, len(PROMPTS)))
        else:
            res["accept_mean"] = sum(accs) / len(accs)
            res["status"] = "ok"
    else:
        res["status"] = ("incomplete: %d/%d runs ok"
                         % (len(oks), len(PROMPTS)))
    return res


def not_run_result(reason):
    log("=== STAGE 2 not-run: %s" % reason)
    return {"runs": [], "tg_mean": None,
            "accept_mean": None,
            "status": "not-run: " + reason}


# ---------------- main ----------------

def fmt(v):
    return "%.2f" % v if v is not None else "  --  "


def main():
    log("=== MTP SIDECAR BENCH (item 3b) ===")
    log("PROGRESS label=setup done=0 total=4 value=gate")
    lm_status, lm_detail = lm_loaded_models()
    if lm_status == "loaded":
        log("ABORT (clean negative): LM Studio has "
            "loaded models %s -- bench will not "
            "compete for VRAM." % (lm_detail,))
        log("=== MTP SIDECAR BENCH DONE (aborted) ===")
        return 0
    if lm_status == "indeterminate":
        # Fail closed: the gate cannot establish that
        # LM Studio holds no model, so the bench must
        # not run (not-run / blocked, reason recorded).
        log("ABORT (blocked, gate indeterminate): LM "
            "Studio model state could not be "
            "established -- %s. Bench not run."
            % (lm_detail,))
        log("=== MTP SIDECAR BENCH DONE "
            "(blocked: LM Studio gate indeterminate) "
            "===")
        return 0
    log("  LM Studio loaded models: none "
        "(gate positively clear)")

    # ---- target model (existence only) ----
    target = None
    for cand in (TARGET_PREFERRED, TARGET_FALLBACK):
        if cand.is_file():
            target = cand
            break
        log("  target candidate missing: %s" % cand)
    if target is None:
        log("ABORT (clean negative): no target GGUF "
            "exists. Nothing benched.")
        log("=== MTP SIDECAR BENCH DONE (no target) ===")
        return 0
    log("  target: %s" % target)
    progress("setup", 1, 4, "models")

    # ---- stage 1: sidecar ----
    sidecar, sidecar_how, sidecar_detail = \
        obtain_sidecar(target)
    progress("setup", 2, 4, "sidecar")
    if sidecar is None:
        result = not_run_result(
            "stage 1 failed closed: %s" % sidecar_detail)
        summary = {"target": str(target),
                   "sidecar": None,
                   "sidecar_how": sidecar_how,
                   "sidecar_detail": sidecar_detail,
                   "baseline_tg": BASELINE_TG,
                   "bench": result}
        log("RESULT_JSON " + json.dumps(summary))
        log("=== MTP SIDECAR BENCH DONE "
            "(stage 1 failed) ===")
        return 0
    log("  sidecar: %s (via %s)" % (sidecar, sidecar_how))

    # ---- stage 2 setup: binary, help, devices ----
    log("=== STAGE 2: draft-mtp bench ===")
    bench = None
    if not SPEC_EXE.is_file():
        bench = not_run_result(
            "llama-speculative missing: %s" % SPEC_EXE)
        spec_help = ""
    else:
        spec_help = fetch_help(SPEC_EXE)
    if bench is None and not spec_help:
        bench = not_run_result(
            "llama-speculative --help produced no "
            "text; no flag spelling is verifiable")
    flags = {}
    dev_9070 = name_9070 = None
    if bench is None:
        log("  verifying flags from llama-speculative "
            "--help")
        flags = {
            "model": pick_flag(spec_help,
                               ["-m", "--model"],
                               "target model"),
            "md": pick_flag(spec_help,
                            ["-md", "--model-draft"],
                            "draft model"),
            "prompt": pick_flag(spec_help,
                                ["-p", "--prompt"],
                                "prompt"),
            "n": pick_flag(spec_help,
                           ["-n", "--n-predict",
                            "--predict"],
                           "n-predict"),
            "dev": pick_flag(spec_help,
                             ["-dev", "--device"],
                             "target device"),
            "devd": pick_flag(
                spec_help,
                ["--device-draft", "-devd",
                 "--draft-device",
                 "--spec-draft-device",
                 "--spec-device-draft"],
                "draft device (optional)"),
            "ngl": pick_flag(spec_help,
                             ["-ngl", "--gpu-layers",
                              "--n-gpu-layers"],
                             "gpu layers (optional)"),
            "ctx": pick_flag(spec_help,
                             ["-c", "--ctx-size"],
                             "context size (optional)"),
            "sm": pick_flag(spec_help,
                            ["-sm", "--split-mode"],
                            "split mode (optional)"),
            "spec": pick_flag(spec_help, ["--spec-type"],
                              "spec type"),
        }
        missing = [name for name in
                   ("model", "md", "prompt", "n", "dev")
                   if flags[name] is None]
        if missing:
            bench = not_run_result(
                "core llama-speculative flags could "
                "not be verified from --help: %s"
                % ", ".join(missing))
        elif flags["spec"] is None \
                or not flag_in_help(spec_help,
                                    "draft-mtp"):
            bench = not_run_result(
                "--spec-type / draft-mtp not verified "
                "in llama-speculative --help; "
                "refusing to guess the spelling")
    if bench is None:
        progress("setup", 3, 4, "flags")
        devs = list_devices(SPEC_EXE)
        dev_9070, name_9070 = find_device(devs, "9070")
        log("  llama-speculative 9070 XT device: %s (%s)"
            % (dev_9070, name_9070))
        if dev_9070 is None:
            bench = not_run_result(
                "9070 XT not found in "
                "llama-speculative --list-devices %s "
                "-- refusing to benchmark an "
                "unverified card" % (devs,))
    if bench is None:
        progress("setup", 4, 4, "devices")
        verbose = pick_flag(spec_help,
                            VERBOSITY_CANDIDATES,
                            "llama-speculative verbosity "
                            "(optional)")
        base_args = [flags["model"], str(target),
                     flags["md"], str(sidecar),
                     flags["spec"], "draft-mtp",
                     flags["n"], str(N_PREDICT)]
        if flags["ctx"]:
            base_args += [flags["ctx"], str(CTX)]
        if flags["ngl"]:
            base_args += [flags["ngl"], "99"]
        base_args += [flags["dev"], dev_9070]
        pinned = [(flags["dev"], dev_9070, "9070")]
        if flags["devd"]:
            # Draft on the SAME card (9070 XT): the
            # ROCm build has no valid gfx1010 kernel,
            # so the sidecar never goes to the 5700 XT.
            base_args += [flags["devd"], dev_9070]
            pinned.append((flags["devd"], dev_9070,
                           "9070"))
        if flags["sm"]:
            base_args += [flags["sm"], "none"]
        if verbose is not None:
            base_args += [verbose]

        def args_for_prompt(_pname, ptext,
                            _base=base_args):
            return _base + [flags["prompt"], ptext]

        if deadline_hit():
            bench = not_run_result(
                "soft deadline %ds reached before "
                "stage 2 runs" % SOFT_DEADLINE_S)
        else:
            bench = run_bench(SPEC_EXE, args_for_prompt,
                              pinned)

    # ---- verdict ----
    log("=== RESULT (mean tg tok/s over %d prompts x "
        "%d tokens) ===" % (len(PROMPTS), N_PREDICT))
    log("  mtp draft-mtp  tg=%s  accept=%s  %s"
        % (fmt(bench["tg_mean"]),
           ("%.1f%%" % bench["accept_mean"])
           if bench["accept_mean"] is not None
           else " -- ",
           bench["status"]))
    if bench["status"] == "ok" and bench["tg_mean"]:
        # run_bench only returns ok with all runs ok
        # AND a non-None acceptance mean, so the
        # acceptance gate is satisfied here.
        ratio = bench["tg_mean"] / BASELINE_TG
        log("VERDICT mtp: %.2f tok/s vs item-2 "
            "baseline %.2f tok/s = %.2fx %s "
            "(acceptance %.1f%%)"
            % (bench["tg_mean"], BASELINE_TG, ratio,
               "(FASTER)" if bench["tg_mean"]
               > BASELINE_TG else "(not faster)",
               bench["accept_mean"]))
    elif bench["accept_mean"] is None \
            and bench["tg_mean"] is not None:
        log("VERDICT mtp: no speedup claimed -- no "
            "acceptance stats, speculative engagement "
            "unverified (%s)" % bench["status"])
    else:
        log("VERDICT mtp: no verdict -- bench did not "
            "complete (%s); no speedup claimed."
            % bench["status"])
    summary = {"target": str(target),
               "sidecar": str(sidecar),
               "sidecar_how": sidecar_how,
               "sidecar_detail": sidecar_detail,
               "spec_binary": str(SPEC_EXE),
               "devices": {"9070": [dev_9070, name_9070]},
               "baseline_tg": BASELINE_TG,
               "bench": bench}
    log("RESULT_JSON " + json.dumps(summary))
    log("=== MTP SIDECAR BENCH DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
