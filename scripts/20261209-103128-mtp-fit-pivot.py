# mtp-fit-pivot.py
#
# Joe Link job: MTP FIT-CRASH PIVOT for the RX 5700 XT
# rolling queue, item 3c. Pivot from item 3b, which is
# BLOCKED-WITH-REASON.
#
# Evidence (item 3b, job 20261209-101432-mtp-sidecar-
# bench): llama-speculative (lemonade-b1392 build)
# access-violates (rc=3221225477, 0xC0000005) inside
# llama.dll on ALL 3 bench runs, even with the
# known-good official MTP sidecar (downloaded and
# verified in that job: 18 tensors, full-draft set
# incl. all 4 nextn tensors, vocab 248320, arch
# qwen35). The crash stack runs through
# llama-common.dll common_fit_params ->
# common_get_device_memory_data -> llama.dll
# llama_init_from_model / llama_get_memory: the
# binary dies while FITTING / INITIALIZING the draft
# model, before any generation.
#
# Hypothesis under test (item 3c): the crash is the
# FIT path. If fitting is disabled and explicit memory
# parameters are supplied instead, the same bench may
# run.
#
# What this script does:
#   Stage 1 -- RE-VERIFY the official sidecar already
#     on disk in the LM Studio Qwen3.8-27B-GGUF folder
#     (mtp-Qwen3.8-27B-Q4_0.gguf, expected size
#     1,369,590,656 bytes). Verification is the same
#     fail-closed GGUF check item 3b ended with: magic
#     GGUF, vocab == 248320, arch == qwen35, the full
#     required 18-tensor full-draft set (incl. all 4
#     nextn tensors), and a data-bounds check for
#     every tensor. This script NEVER downloads,
#     NEVER overwrites and NEVER deletes that file.
#     If it is missing or fails verification, stage 1
#     is recorded as failed and stage 2 does NOT run
#     (fail closed).
#   Stage 2 -- rerun the item 3b bench: llama-
#     speculative, target Qwen3.8-27B IQ4_XS + the
#     verified sidecar as draft, BOTH on the RX 9070
#     XT verified BY NAME from --list-devices.
#     --spec-type draft-mtp is passed ONLY if both the
#     flag spelling and the draft-mtp value verify in
#     the binary's --help at runtime (else stage 2 is
#     not-run). KEY DIFFERENCE from 3b: the fit pass
#     is disabled. A fit flag spelling is verified
#     from --help at runtime with token-boundary
#     matching (see fit_off_args): a boolean-off
#     spelling (--no-fit style) is passed bare; a
#     value spelling (--fit) is set OFF only when the
#     help text itself evidences an "off" value for
#     it. Explicit memory parameters are ALSO passed
#     so no fit pass is needed: -ngl, -c and
#     --device-draft pinned by the name-mapped device
#     id (each flag spelling verified from --help; an
#     unverifiable one is omitted and the omission
#     logged). If NO fit-off flag verifies, that fact
#     is recorded explicitly and the bench still runs
#     as the explicit-parameters-only variant, exactly
#     as the item 3c spec directs.
#     Same 3 fixed prompts x 128 tokens as items 2/3b
#     (copied verbatim from mtp-sidecar-bench.py).
#     Same acceptance gate: a speedup vs the item 2
#     baseline (38.09 tok/s) may be claimed ONLY if
#     all 3 runs are ok AND every ok run carries
#     non-None acceptance stats.
#
# Documentation standard: an environment header is
# printed (OS, Python, binary path + size, build
# path, driver where obtainable, ROCm/torch noted as
# not applicable in-process for a llama.cpp binary
# bench, GPU name + arch, input file names AND
# sizes). GPU clock + power state is logged at start
# and end, best-effort via the same amdsmi / rocm-smi
# routes env-fingerprint.py uses; if no route is
# available that is logged explicitly, never omitted.
# PROGRESS lines throughout.
#
# House rules: no process killing (only subprocess
# timeouts on this script's own children); the LM
# Studio gate is read-only and fail-closed exactly as
# in mtp-sidecar-bench.py (clear only on a well-formed
# 200 with no model loaded, or a definitive
# connection-refused on 127.0.0.1:1298; indeterminate
# aborts clean); no downloads and no network except
# the localhost LM Studio gate check; this script
# writes NO files on the PC (its deliverable is only
# its printed results -- the only writes are whatever
# llama-speculative itself does); devices matched BY
# NAME, never by assumed index; every run's numbers
# are discarded if its device evidence contradicts
# the expected card (check_device_evidence); argv-
# form subprocess only; stdin DEVNULL for every
# child; per-run timeout 420 s; soft overall deadline
# 6000 s (Joe Link agent hard cap is 7200 s),
# re-checked in every loop. Stdlib only. ASCII only.
#
# A "--self-test" argument runs in-process synthetic
# unit checks (fit-flag logic, GGUF verification,
# parsers, device evidence) against temporary files
# and exits; it touches no GPU, no binary and no LM
# Studio state. Normal Joe Link runs pass no argument.
import json
import os
import platform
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

# Target discovery mirrors mtp-sidecar-bench.py:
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

# The sidecar lives in the LM Studio Qwen3.8-27B-GGUF
# folder (TARGET_FALLBACK's folder), pinned exactly
# as item 3b's fixed obtain_sidecar pinned it. It was
# downloaded and verified there by job
# 20261209-101432; this script only re-verifies it.
SIDECAR_PATH = TARGET_FALLBACK.parent / \
    "mtp-Qwen3.8-27B-Q4_0.gguf"
SIDECAR_EXPECTED_SIZE = 1369590656

EXPECTED_VOCAB = 248320
EXPECTED_ARCH = "qwen35"
BASELINE_TG = 38.09  # item 2: target alone, 9070 XT
CRASH_RC = 3221225477  # 0xC0000005 access violation

# The official MTP sidecar is a FULL draft model (see
# mtp-sidecar-bench.py): the embedding / output head,
# the full blk.64 transformer layer, and the 4 nextn
# tensors. Exactly the tensor set verified in job
# 20261209-101432.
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

LM_BASE = "http://127.0.0.1:1298"
N_PREDICT = 128
CTX = 4096
NGL = "99"
RUN_TIMEOUT = 420
HELP_TIMEOUT = 60
SMI_TIMEOUT = 60
VERBOSITY_CANDIDATES = ["--verbose", "-v"]
KNOWN_CARD_NEEDLES = ("9070", "5700")
SOFT_DEADLINE_S = 6000
START = time.time()

# Fit-flag candidates. Boolean-off spellings disable
# fitting by their presence alone; value spellings
# need an "off" value evidenced in the help text
# (see fit_off_args).
FIT_BOOL_OFF_CANDIDATES = ["--no-fit", "--fit-off",
                           "--disable-fit", "-no-fit"]
FIT_VALUE_CANDIDATES = ["--fit", "-fit"]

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


def file_size_or_none(path):
    try:
        return os.path.getsize(path)
    except Exception:
        return None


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


# ---------------- LM Studio gate ----------------

def lm_loaded_models():
    """Fail-closed LM Studio gate check (identical
    semantics to mtp-sidecar-bench.py).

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


# ---------------- help / flag verification ----------------

def flag_in_help(help_text, spelling):
    """True if `spelling` appears in the help text as
    a standalone token (start-of-token boundary on
    the left, non-word char or end on the right), so
    e.g. '-m' does not match inside '--model' and
    '--fit' does not match inside '--fit-target'."""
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


def fit_help_lines(help_text):
    """Every help line mentioning 'fit' (case-
    insensitive), for the record: the fit decision
    must be auditable from the job output alone."""
    return [ln.rstrip() for ln in help_text.splitlines()
            if "fit" in ln.lower()]


def fit_off_args(help_text):
    """Decide how to DISABLE the fit pass, from the
    binary's own --help text only. Returns
    (args_or_None, how) where `how` describes the
    outcome for the record.

    Rules (all matching is token-boundary, via
    flag_in_help, so '--fit' never matches inside
    '--fit-target' / '--fit-ctx'):
      1. A boolean-off spelling (--no-fit style) that
         verifies is passed bare: its presence IS the
         off state.
      2. A value spelling (--fit / -fit) is set OFF
         only when the help text evidences an "off"
         value for it: the window of help text right
         after the flag's first verified occurrence
         must contain the standalone token 'off'. If
         the help shows the '--fit=...' form, the
         single-token '--fit=off' is used; otherwise
         the two-token '--fit off' form is used.
      3. If a value spelling verifies but NO 'off'
         value is evidenced, the flag might be a
         presence-enables-fit boolean: passing it
         could ENABLE the very pass under test, and
         omitting it is the only safe state -- but
         that state is indistinguishable from the
         default, so it does NOT count as a verified
         fit-off. Returns None with the reason.
      4. If nothing verifies, returns None: the
         caller records that fact explicitly and runs
         the explicit-parameters-only variant (the
         item 3c spec's directed fallback).
    """
    for cand in FIT_BOOL_OFF_CANDIDATES:
        if flag_in_help(help_text, cand):
            return [cand], ("boolean-off spelling %s "
                            "verified in --help" % cand)
    for cand in FIT_VALUE_CANDIDATES:
        if not flag_in_help(help_text, cand):
            continue
        pat = r"(?<![\w-])" + re.escape(cand) + r"(?![\w-])"
        m = re.search(pat, help_text)
        window = help_text[m.start():m.start() + 400]
        if re.search(r"(?<![\w-])off(?![\w-])", window,
                     re.IGNORECASE):
            if window[len(cand):len(cand) + 1] == "=":
                return [cand + "=off"], (
                    "value spelling %s verified in "
                    "--help with an evidenced 'off' "
                    "value; using %s=off" % (cand, cand))
            return [cand, "off"], (
                "value spelling %s verified in --help "
                "with an evidenced 'off' value; using "
                "%s off" % (cand, cand))
        return None, ("fit flag %s IS present in "
                      "--help but no 'off' value is "
                      "evidenced for it; it may be a "
                      "presence-enables-fit boolean, so "
                      "no fit-off argument can be "
                      "verified" % cand)
    return None, ("no fit-off flag verified in --help "
                  "(tried boolean-off %s; value %s)"
                  % (", ".join(FIT_BOOL_OFF_CANDIDATES),
                     ", ".join(FIT_VALUE_CANDIDATES)))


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


# ---------------- environment header / GPU state ----------------

def print_env_header(target):
    """Documentation-standard environment header.
    Best-effort fields are labelled as such; a field
    that cannot be obtained is printed as unavailable
    with the reason, never silently omitted."""
    log("=== ENVIRONMENT ===")
    log("  os: %s" % platform.platform())
    log("  python: %s (%s)"
        % (sys.version.split()[0], sys.executable))
    log("  bench binary: %s (size %s bytes)"
        % (SPEC_EXE, file_size_or_none(SPEC_EXE)))
    log("  build path: %s" % BUILD)
    log("  ROCm/torch: not applicable in-process -- "
        "this is a llama.cpp binary bench; no Python "
        "ROCm/torch stack is imported by this script. "
        "The binary's own --version output follows "
        "where it provides one.")
    rc, out = run_capture(SPEC_EXE, ["--version"],
                          HELP_TIMEOUT, cwd=BUILD)
    if out.strip():
        for ln in out.strip().splitlines()[:5]:
            log("  binary --version: %s" % ln.rstrip())
    else:
        log("  binary --version: unavailable "
            "(rc=%s, no output)" % rc)
    # Driver, best-effort via CIM (read-only).
    ps = ("Get-CimInstance Win32_VideoController | "
          "Select-Object Name,DriverVersion | "
          "Format-List")
    rc, out = run_capture(
        "powershell",
        ["-NoProfile", "-Command", ps], HELP_TIMEOUT)
    body = out.strip()
    if body and "ERROR" not in body[:16]:
        for ln in body.splitlines():
            if ln.strip():
                log("  driver (CIM): %s" % ln.rstrip())
    else:
        log("  driver (CIM): unavailable (%s)"
            % (body[:200] if body else "no output"))
    log("  expected GPU: AMD Radeon RX 9070 XT "
        "(gfx1201, RDNA4) -- name verified by "
        "--list-devices in stage 2 setup; arch is "
        "that card's known architecture")
    if target is not None:
        log("  target file: %s (%s bytes)"
            % (target, file_size_or_none(target)))
    else:
        log("  target file: NONE FOUND (see setup)")
    log("  sidecar file: %s (expected %d bytes; "
        "on-disk size %s)"
        % (SIDECAR_PATH, SIDECAR_EXPECTED_SIZE,
           file_size_or_none(SIDECAR_PATH)))
    log("  baseline of record: %.2f tok/s (item 2, "
        "target alone on the 9070 XT)" % BASELINE_TG)
    log("  prior crash of record: item 3b job "
        "20261209-101432, rc=%d in common_fit_params / "
        "llama_init_from_model" % CRASH_RC)


def find_smi_exes():
    """amdsmi / rocm-smi executables in the project
    venvs -- the same routes env-fingerprint.py
    uses."""
    found = []
    for root in (
            r"D:\YourProject\gpu-driver-research"
            r"\windows\gfx1010-test\venv-gfx1010",
            r"D:\YourProject\gpu-driver-research"
            r"\windows\venv-rocm10"):
        for rel in (
                r"Lib\site-packages\_rocm_sdk_core"
                r"\bin\amdsmi.exe",
                r"Lib\site-packages\_rocm_sdk_core"
                r"\bin\rocm-smi.exe",
                r"Scripts\amdsmi.exe",
                r"Scripts\rocm-smi.exe"):
            p = os.path.join(root, rel)
            if os.path.exists(p):
                found.append(p)
    return found


def log_gpu_state(tag):
    """Log GPU clock + power state (best-effort).
    Returns a short status string for RESULT_JSON.
    If no route yields data, that is logged
    explicitly -- the documentation standard forbids
    silently omitting clock/power state."""
    log("--- GPU clock/power state (%s) ---" % tag)
    if deadline_hit():
        msg = ("skipped: soft deadline reached before "
               "the %s GPU state could be sampled" % tag)
        log("  %s" % msg)
        return msg
    exes = find_smi_exes()
    if not exes:
        msg = ("unavailable: no amdsmi/rocm-smi "
               "executable found in the project venvs "
               "(routes per env-fingerprint.py); clock "
               "+ power state cannot be sampled on "
               "this run")
        log("  GPU clock/power: %s" % msg)
        return msg
    captured = []
    for exe in exes:
        for sub in ("showclocks", "metric"):
            rc, out = run_capture(exe, [sub], SMI_TIMEOUT)
            body = (out or "").strip()
            log("  [%s %s rc=%s]" % (exe, sub, rc))
            if body:
                for ln in body.splitlines()[:40]:
                    log("    %s" % ln.rstrip())
                captured.append("%s %s" % (exe, sub))
            else:
                log("    (no output)")
    if captured:
        return "captured via " + "; ".join(captured)
    msg = ("unavailable: amdsmi/rocm-smi executables "
           "were found but produced no clock/power "
           "output")
    log("  GPU clock/power: %s" % msg)
    return msg


# ---------------- GGUF parsing (stdlib only) ----------------
# Copied from mtp-sidecar-bench.py (proven in items
# 3b's jobs). GGUF layout: magic "GGUF", u32 version,
# u64 tensor count, u64 metadata kv count, then
# metadata KVs (string key, u32 value type, value),
# then tensor infos (string name, u32 n_dims, u64
# dims[], u32 ggml type, u64 offset relative to the
# aligned data section), padding to
# general.alignment (default 32), then tensor data.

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
# Identical to mtp-sidecar-bench.py's corrected
# table: types whose block geometry is not listed
# (16-19, 21, 22, 29 and any other unlisted id) are
# deliberately OMITTED so tensor_nbytes fails closed
# on them rather than guessing a size.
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


def verify_sidecar(path):
    """Verify the on-disk sidecar by parsing it
    (identical rules to mtp-sidecar-bench.py's final
    verify_sidecar). Returns (ok, detail). Requires:
    GGUF magic, vocab == EXPECTED_VOCAB, arch ==
    EXPECTED_ARCH, at least one tensor, EVERY tensor
    of the official full-draft required set
    (REQUIRED_SIDECAR_TENSORS, incl. all 4 nextn
    tensors), and every tensor's data lying entirely
    inside the file (data-bounds check). Fails closed
    with the missing names if any required tensor is
    absent."""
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
    # Data-bounds check: every tensor's data must lie
    # entirely inside the file, so a corrupt or
    # truncated file can never pass verification.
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


# ---------------- stage 1: re-verify on-disk sidecar ----------------

def verify_on_disk_sidecar():
    """Stage 1. Returns (path_or_None, detail).
    Read-only: this function NEVER downloads, writes,
    overwrites or deletes the sidecar. Fail closed:
    a missing file, a size other than the expected
    1,369,590,656 bytes, or any verify_sidecar
    failure means stage 1 failed and stage 2 must
    not run."""
    log("=== STAGE 1: re-verify on-disk MTP sidecar "
        "(read-only; never downloaded/overwritten) ===")
    progress("stage1-verify", 0, 2, "exists")
    if not SIDECAR_PATH.is_file():
        return None, ("sidecar missing on disk: %s -- "
                      "stage 1 failed closed; this "
                      "script never downloads"
                      % SIDECAR_PATH)
    size = file_size_or_none(SIDECAR_PATH)
    log("  sidecar on disk: %s (%s bytes; expected "
        "%d)" % (SIDECAR_PATH, size,
                 SIDECAR_EXPECTED_SIZE))
    if size != SIDECAR_EXPECTED_SIZE:
        return None, ("sidecar size %s != expected %d "
                      "bytes; refusing to bench with "
                      "an unverified file"
                      % (size, SIDECAR_EXPECTED_SIZE))
    progress("stage1-verify", 1, 2, "verify")
    ok, detail = verify_sidecar(SIDECAR_PATH)
    if not ok:
        return None, ("sidecar failed re-verification: "
                      "%s" % detail)
    progress("stage1-verify", 2, 2, "ok")
    log("  stage 1 OK: %s" % detail)
    return SIDECAR_PATH, detail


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
    speculative-bench.py's final version, reused by
    mtp-sidecar-bench.py). `pinned` is a sequence of
    (device_flag, device_id, needle) triples:
    device_id is the id THIS job's setup mapped BY
    NAME from the binary's own --list-devices to the
    card `needle` names, and device_flag is that
    binary's --help-verified device flag. Rules, in
    order:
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
           "accept_pct": None, "status": "not-run",
           "rc": None, "fit_trace": False}
    rc, out = run_capture(exe, args, RUN_TIMEOUT,
                          cwd=exe.parent)
    res["rc"] = rc
    # Crash-signature evidence for the hypothesis:
    # did this run die the 3b way (access violation,
    # and/or the fit path named in its output)?
    res["fit_trace"] = ("common_fit_params" in out
                        or "common_fit_apply" in out)
    log_tail(out, 20)
    log("    run rc=%s" % rc)
    if res["fit_trace"]:
        log("    crash evidence: fit path "
            "(common_fit_params/common_fit_apply) "
            "named in this run's output")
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
    ONLY if every run is ok AND every ok run carries
    a non-None acceptance stat (the speculative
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
        log("  [mtp-fit/%s] tg=%s accept=%s status=%s"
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
        # stats (item 3b's fixed gate): a subset mean
        # would let 1 of 3 runs claim the arm.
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


# ---------------- self-test (synthetic, in-process) ----------------

def _st_write_string(f, s):
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def _st_make_gguf(path, tensor_names, truncate=0):
    """Write a minimal synthetic GGUF: metadata
    arch=qwen35 + qwen35.vocab_size=EXPECTED_VOCAB,
    and the given tensors as F32 dims [4] (16 bytes
    each, offsets aligned to 32)."""
    with open(path, "wb") as f:
        f.write(GGUF_MAGIC)
        f.write(struct.pack("<I", 3))
        f.write(struct.pack("<Q", len(tensor_names)))
        f.write(struct.pack("<Q", 2))
        _st_write_string(f, "general.architecture")
        f.write(struct.pack("<I", T_STRING))
        _st_write_string(f, EXPECTED_ARCH)
        _st_write_string(f, "qwen35.vocab_size")
        f.write(struct.pack("<I", T_UINT32))
        f.write(struct.pack("<I", EXPECTED_VOCAB))
        offsets = []
        cur = 0
        for _ in tensor_names:
            offsets.append(cur)
            cur += 16
            cur = (cur + 31) // 32 * 32
        for name, off in zip(tensor_names, offsets):
            _st_write_string(f, name)
            f.write(struct.pack("<I", 1))
            f.write(struct.pack("<Q", 4))
            f.write(struct.pack("<I", 0))  # F32
            f.write(struct.pack("<Q", off))
        pad = (32 - f.tell() % 32) % 32
        f.write(b"\x00" * pad)
        data_begin = f.tell()
        for off in offsets:
            if data_begin + off > f.tell():
                f.write(b"\x00" * (data_begin + off
                                   - f.tell()))
            f.write(b"\x00" * 16)
    if truncate:
        with open(path, "r+b") as f:
            f.truncate(os.path.getsize(path) - truncate)


def self_test():
    """Synthetic unit checks. No GPU, no binary, no
    LM Studio, no network; the only writes are
    temporary synthetic GGUFs under the OS temp dir,
    removed before exit. Returns 0 iff all pass."""
    import tempfile
    results = []

    def check(name, cond, detail=""):
        results.append((name, bool(cond), detail))
        log("SELFTEST %s: %s %s"
            % (name, "PASS" if cond else "FAIL", detail))

    # -- token-boundary flag matching --
    check("flag_boundary_short_not_in_long",
          not flag_in_help("--model <path>", "-m"))
    check("flag_boundary_fit_not_in_fit_target",
          not flag_in_help("--fit-target <mb>", "--fit"))
    check("flag_boundary_fit_matches",
          flag_in_help("--fit [on|off]  fit params",
                       "--fit"))

    # -- fit-off logic --
    args, how = fit_off_args(
        "usage\n --fit [on|off]  fit model params\n")
    check("fit_value_off_two_token",
          args == ["--fit", "off"], how)
    args, how = fit_off_args(
        "usage\n --fit=<on|off>  fit model params\n")
    check("fit_value_off_equals",
          args == ["--fit=off"], how)
    args, how = fit_off_args(
        "usage\n --no-fit  disable fitting\n")
    check("fit_bool_off", args == ["--no-fit"], how)
    args, how = fit_off_args(
        "usage\n --fit-target <mb>  fit target only\n")
    check("fit_target_only_is_not_fit_off",
          args is None, how)
    args, how = fit_off_args(
        "usage\n --fit  enable the fit pass\n")
    check("fit_presence_only_unverifiable",
          args is None, how)
    args, how = fit_off_args("usage\n -m, --model <f>\n")
    check("fit_absent", args is None, how)

    # -- GGUF verification on synthetic files --
    tmpdir = tempfile.mkdtemp(prefix="mtp-fit-pivot-st-")
    try:
        good = os.path.join(tmpdir, "good.gguf")
        _st_make_gguf(good, list(REQUIRED_SIDECAR_TENSORS))
        ok, detail = verify_sidecar(good)
        check("gguf_full_set_verifies", ok, detail)
        trunc = os.path.join(tmpdir, "trunc.gguf")
        _st_make_gguf(trunc, list(REQUIRED_SIDECAR_TENSORS),
                      truncate=8)
        ok, detail = verify_sidecar(trunc)
        check("gguf_truncated_rejected_by_bounds",
              not ok, detail)
        partial = os.path.join(tmpdir, "partial.gguf")
        _st_make_gguf(partial, [n for n in
                                REQUIRED_SIDECAR_TENSORS
                                if n != "token_embd.weight"])
        ok, detail = verify_sidecar(partial)
        check("gguf_missing_tensor_fails_naming_it",
              not ok and "token_embd.weight" in detail,
              detail)
    finally:
        for name in os.listdir(tmpdir):
            try:
                os.unlink(os.path.join(tmpdir, name))
            except Exception:
                pass
        try:
            os.rmdir(tmpdir)
        except Exception:
            pass

    # -- fail-closed parsers --
    tg, pp = parse_perf(
        "llama_perf: prompt eval time = 1 ms / "
        "10.00 tokens per second\n"
        "llama_perf: eval time = 1 ms / "
        "42.50 tokens per second\n")
    check("parse_perf_labelled", tg == 42.50
          and pp == 10.00, "tg=%s pp=%s" % (tg, pp))
    tg, pp = parse_perf("speed: 99.99 tokens per second\n")
    check("parse_perf_unlabelled_is_none", tg is None)
    check("parse_acceptance_labelled",
          parse_acceptance("acceptance rate: 55.5 %\n")
          == 55.5)
    check("parse_acceptance_counts",
          parse_acceptance("accepted: 30 drafted: 60\n")
          == 50.0)
    check("parse_acceptance_unrelated_pct_is_none",
          parse_acceptance("progress 50.0% done\n")
          is None)

    # -- device evidence (the item 2 scenarios) --
    pin = [("-dev", "ROCm1", "9070")]
    ok, _ = check_device_evidence(
        "Device: AMD Radeon RX 9070 XT", [], ["9070"], pin)
    check("evidence_banner_trusted", ok)
    ok, _ = check_device_evidence(
        "no card named here",
        ["-m", "x", "-dev", "ROCm1"], ["9070"], pin)
    check("evidence_pinned_trusted", ok)
    ok, _ = check_device_evidence(
        "AMD Radeon RX 5700 XT",
        ["-m", "x", "-dev", "ROCm1"], ["9070"], pin)
    check("evidence_wrong_card_discarded", not ok)
    ok, _ = check_device_evidence(
        "no card named here", ["-m", "x"], ["9070"], pin)
    check("evidence_pin_missing_discarded", not ok)
    ok, _ = check_device_evidence(
        "no card named here",
        ["-m", "x", "-dev", "ROCm1"], ["9070"], ())
    check("evidence_no_pin_discarded", not ok)

    failed = [n for (n, ok, _d) in results if not ok]
    log("SELFTEST SUMMARY: %d/%d passed%s"
        % (len(results) - len(failed), len(results),
           ("; FAILED: %s" % failed) if failed else ""))
    return 1 if failed else 0


# ---------------- main ----------------

def fmt(v):
    return "%.2f" % v if v is not None else "  --  "


def main():
    log("=== MTP FIT-CRASH PIVOT (item 3c) ===")
    log("  hypothesis: item 3b's rc=%d crash is the "
        "fit path (common_fit_params); this bench "
        "disables fit and passes explicit memory "
        "parameters instead" % CRASH_RC)

    # ---- target model (existence only) ----
    target = None
    for cand in (TARGET_PREFERRED, TARGET_FALLBACK):
        if cand.is_file():
            target = cand
            break
        log("  target candidate missing: %s" % cand)

    print_env_header(target)
    progress("setup", 0, 5, "env")

    # ---- LM Studio gate (fail-closed) ----
    lm_status, lm_detail = lm_loaded_models()
    if lm_status == "loaded":
        log("ABORT (clean negative): LM Studio has "
            "loaded models %s -- bench will not "
            "compete for VRAM." % (lm_detail,))
        log("=== MTP FIT-CRASH PIVOT DONE (aborted) ===")
        return 0
    if lm_status == "indeterminate":
        log("ABORT (blocked, gate indeterminate): LM "
            "Studio model state could not be "
            "established -- %s. Bench not run."
            % (lm_detail,))
        log("=== MTP FIT-CRASH PIVOT DONE "
            "(blocked: LM Studio gate indeterminate) "
            "===")
        return 0
    log("  LM Studio loaded models: none "
        "(gate positively clear)")
    progress("setup", 1, 5, "gate")

    if target is None:
        log("ABORT (clean negative): no target GGUF "
            "exists. Nothing benched.")
        log("=== MTP FIT-CRASH PIVOT DONE (no target) "
            "===")
        return 0
    log("  target: %s" % target)

    gpu_start = log_gpu_state("start")

    # ---- stage 1: sidecar re-verification ----
    sidecar, sidecar_detail = verify_on_disk_sidecar()
    progress("setup", 2, 5, "sidecar")
    fit_info = {"mode": "not-run", "args": None,
                "how": "stage 2 not reached"}
    if sidecar is None:
        result = not_run_result(
            "stage 1 failed closed: %s" % sidecar_detail)
        summary = {"item": "3c",
                   "target": str(target),
                   "target_size": file_size_or_none(target),
                   "sidecar": str(SIDECAR_PATH),
                   "sidecar_size": file_size_or_none(
                       SIDECAR_PATH),
                   "sidecar_detail": sidecar_detail,
                   "stage1": "failed",
                   "fit": fit_info,
                   "baseline_tg": BASELINE_TG,
                   "gpu_state_start": gpu_start,
                   "gpu_state_end": None,
                   "bench": result}
        log("RESULT_JSON " + json.dumps(summary))
        log("=== MTP FIT-CRASH PIVOT DONE "
            "(stage 1 failed) ===")
        return 0
    log("  sidecar: %s (re-verified on disk; not "
        "downloaded, not modified)" % sidecar)

    # ---- stage 2 setup: binary, help, fit, devices ----
    log("=== STAGE 2: draft-mtp bench, fit disabled "
        "+ explicit parameters ===")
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
    omitted = []
    fit_args = None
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
                "draft device (explicit param)"),
            "ngl": pick_flag(spec_help,
                             ["-ngl", "--gpu-layers",
                              "--n-gpu-layers"],
                             "gpu layers (explicit param)"),
            "ctx": pick_flag(spec_help,
                             ["-c", "--ctx-size"],
                             "context size (explicit "
                             "param)"),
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
        # The fit decision, from --help alone, with
        # every fit-related help line on the record.
        lines = fit_help_lines(spec_help)
        log("  fit-related --help lines (%d):"
            % len(lines))
        for ln in lines:
            log("    help| %s" % ln)
        fit_args, fit_how = fit_off_args(spec_help)
        if fit_args is not None:
            fit_info = {"mode": "fit-off",
                        "args": fit_args, "how": fit_how}
            log("  FIT: disabled via %s -- %s"
                % (fit_args, fit_how))
        else:
            fit_info = {"mode": "explicit-only",
                        "args": None, "how": fit_how}
            log("  FIT: NO fit-off flag verified -- %s. "
                "Recording that fact explicitly and "
                "running the explicit-parameters-only "
                "variant, as the item 3c spec directs."
                % fit_how)
        # Explicit-parameter omissions are logged, per
        # spec (only the core flags above fail closed).
        for key, label in (("ngl", "-ngl gpu layers"),
                           ("ctx", "-c context size"),
                           ("devd", "--device-draft")):
            if flags[key] is None:
                omitted.append(label)
                log("  explicit parameter OMITTED "
                    "(flag spelling unverifiable in "
                    "--help): %s" % label)
        progress("setup", 3, 5, "flags+fit")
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
    gpu_end = None
    if bench is None:
        progress("setup", 4, 5, "devices")
        verbose = pick_flag(spec_help,
                            VERBOSITY_CANDIDATES,
                            "llama-speculative verbosity "
                            "(optional)")
        base_args = [flags["model"], str(target),
                     flags["md"], str(sidecar),
                     flags["spec"], "draft-mtp",
                     flags["n"], str(N_PREDICT)]
        # The pivot itself: fit off (when verified),
        # then the explicit memory parameters.
        if fit_args:
            base_args += fit_args
        if flags["ctx"]:
            base_args += [flags["ctx"], str(CTX)]
        if flags["ngl"]:
            base_args += [flags["ngl"], NGL]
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
        log("  run command template: %s %s"
            % (SPEC_EXE.name, " ".join(base_args)))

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
    progress("setup", 5, 5, "runs-done")
    gpu_end = log_gpu_state("end")

    # ---- verdict ----
    runs = bench.get("runs", [])
    crash_runs = [r for r in runs
                  if r.get("rc") == CRASH_RC]
    fit_trace_runs = [r for r in runs if r.get("fit_trace")]
    log("=== RESULT (mean tg tok/s over %d prompts x "
        "%d tokens) ===" % (len(PROMPTS), N_PREDICT))
    log("  mtp draft-mtp (fit mode: %s)  tg=%s  "
        "accept=%s  %s"
        % (fit_info["mode"], fmt(bench["tg_mean"]),
           ("%.1f%%" % bench["accept_mean"])
           if bench["accept_mean"] is not None
           else " -- ",
           bench["status"]))
    if bench["status"] == "ok" and bench["tg_mean"]:
        # run_bench only returns ok with all runs ok
        # AND a non-None acceptance mean, so the
        # acceptance gate is satisfied here.
        ratio = bench["tg_mean"] / BASELINE_TG
        log("VERDICT mtp-fit: %.2f tok/s vs item-2 "
            "baseline %.2f tok/s = %.2fx %s "
            "(acceptance %.1f%%)"
            % (bench["tg_mean"], BASELINE_TG, ratio,
               "(FASTER)" if bench["tg_mean"]
               > BASELINE_TG else "(not faster)",
               bench["accept_mean"]))
    elif bench["accept_mean"] is None \
            and bench["tg_mean"] is not None:
        log("VERDICT mtp-fit: no speedup claimed -- "
            "no acceptance stats, speculative "
            "engagement unverified (%s)"
            % bench["status"])
    else:
        log("VERDICT mtp-fit: no verdict -- bench did "
            "not complete (%s); no speedup claimed."
            % bench["status"])
    # Hypothesis verdict (fit path or not).
    if bench["status"] == "ok":
        if fit_info["mode"] == "fit-off":
            log("HYPOTHESIS: SUPPORTED -- with fit "
                "disabled via %s plus explicit "
                "parameters, draft-mtp completed all "
                "3 runs; item 3b's crash is consistent "
                "with the fit path (common_fit_params)."
                % (fit_info["args"],))
        else:
            log("HYPOTHESIS: SUPPORTED (explicit-only "
                "variant) -- no fit-off flag verified, "
                "but with explicit memory parameters "
                "only, draft-mtp completed all 3 runs; "
                "item 3b's crash did not recur.")
    elif crash_runs:
        log("HYPOTHESIS: REJECTED -- the access "
            "violation rc=%d recurred on %d/%d runs "
            "with fit mode '%s' (fit path named in "
            "%d run outputs); the crash is NOT (only) "
            "the fit pass -- the binary's draft-mtp "
            "path is dead on this build."
            % (CRASH_RC, len(crash_runs), len(runs),
               fit_info["mode"], len(fit_trace_runs)))
    elif runs:
        log("HYPOTHESIS: INCONCLUSIVE -- no run "
            "completed and none reproduced the exact "
            "rc=%d crash; see run statuses above."
            % CRASH_RC)
    else:
        log("HYPOTHESIS: NOT TESTED -- stage 2 did "
            "not run (%s)." % bench["status"])
    summary = {"item": "3c",
               "target": str(target),
               "target_size": file_size_or_none(target),
               "sidecar": str(sidecar),
               "sidecar_size": file_size_or_none(sidecar),
               "sidecar_detail": sidecar_detail,
               "stage1": "ok",
               "spec_binary": str(SPEC_EXE),
               "fit": fit_info,
               "explicit_omitted": omitted,
               "devices": {"9070": [dev_9070, name_9070]},
               "baseline_tg": BASELINE_TG,
               "gpu_state_start": gpu_start,
               "gpu_state_end": gpu_end,
               "bench": bench}
    log("RESULT_JSON " + json.dumps(summary))
    log("=== MTP FIT-CRASH PIVOT DONE ===")
    return 0


if __name__ == "__main__":
    if "--self-test" in sys.argv[1:]:
        sys.exit(self_test())
    sys.exit(main())
