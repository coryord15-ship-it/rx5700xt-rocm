# model-blender.py
#
# Joe Link job: RX 5700 XT rolling queue, OFF-LABEL
# item E8 -- MODEL BLENDER (Cory's pick, Dec 9,
# 2026, 18:06 EST).
#
# QUESTION: take two compatible fine-tunes of the
# same base model, average their weights (a
# "model soup"), and GRADE the blend against BOTH
# parents on a fixed deterministic prompt battery.
# The deliverable is the graded comparison, not
# the blend itself. There is no ship path and no
# catalog entry: ship / catalog = None, always.
#
# WHAT THIS JOB DOES, in stages:
#   Stage 1: inventory every on-disk GGUF (LM
#     Studio models folders + the Hugging Face hub
#     cache, GGUF_ROOTS below), each recorded with
#     its size. NO downloads are attempted by this
#     script at all (judgment call, stated here:
#     a compatible pair means TWO fine-tunes of
#     the same base; downloading a speculative
#     pair would be large and ungrounded, and the
#     spec's honest no-pair verdict below is the
#     designed outcome when disk has no pair).
#   Stage 2: parse every inventoried GGUF's
#     header / metadata / tensor directory with a
#     stdlib parser (parent, no tensor data read)
#     and find TWO compatible fine-tunes.
#     Compatible means ALL of the following,
#     verified per pair, fail closed on any
#     mismatch:
#       * same general.architecture;
#       * same tensor directory: identical set of
#         tensor names, and for every name the
#         same dims and the same ggml dtype;
#       * same vocab: tokenizer.ggml.model equal,
#         tokenizer.ggml.tokens identical (count +
#         SHA-256 digest of the token list, computed
#         while parsing), and the token_embd tensor
#         shape equal (implied by the directory
#         check, recorded separately anyway);
#       * architecture-defining metadata equal
#         where present in both (embedding_length,
#         block_count, context_length,
#         feed_forward_length, head counts, vocab
#         size keys, bos/eos ids -- the compared
#         key list is in COMPARE_KEY_SUFFIXES /
#         COMPARE_KEYS below);
#       * every tensor's dtype is in the child's
#         SUPPORTED blend set (below): a pair whose
#         tensors use a dtype the blender cannot
#         dequantize exactly is NOT blendable and
#         is recorded as such, never approximated.
#     Non-standalone fragments (name/path markers
#     mtp-, -carved, sidecar, mmproj-, copied from
#     item E6) are excluded before pairing.
#     Pair selection is mechanical: among all
#     blendable compatible pairs with combined
#     size <= MAX_PAIR_BYTES, the SMALLEST combined
#     size wins (small models blend and grade
#     fastest; the comparison, not the model size,
#     is the deliverable). Every candidate group
#     is recorded as evidence. If NO compatible
#     blendable pair exists on disk, the verdict
#     is "walled: no compatible pair on disk" WITH
#     the full inventory + parse evidence -- an
#     honest designed outcome, never a forced
#     blend of incompatible models.
#   Stage 3: blend, computed ON the RX 5700 XT.
#     A torch child running inside the gfx1010
#     venv (CHILD_CODE below, written to the run
#     folder) verifies the device BY NAME (name
#     contains "5700 XT") AND arch (gcnArchName
#     gfx1010, optionally with a :feature suffix)
#     before any GPU work, then for every tensor:
#     reads both parents' raw tensor bytes,
#     dequantizes them to float32 (numpy, ggml
#     block layouts), moves the values to the
#     verified gfx1010 device, computes the
#     weighted average IN TORCH ON THE DEVICE,
#     and requantizes back to the tensor's own
#     dtype for storage. The averaging -- the
#     blend itself -- is the on-device step;
#     dequantize / requantize are storage-format
#     conversions done host-side and are recorded
#     as such, never dressed up as GPU work.
#     Alpha convention, stated up front: alpha is
#     the weight of parent B:
#       blend = (1 - alpha) * A + alpha * B.
#     HEADLINE alpha = 0.5. Extra candidates
#     alpha = 0.25 and alpha = 0.75 are produced
#     in the same pass and recorded; grading
#     covers them after the headline comparison
#     if the deadline allows.
#     Each blended GGUF is written into the job's
#     run folder ONLY, as a byte copy of parent
#     A's file with its tensor-data regions
#     replaced by the blended bytes (identical
#     header, identical layout, identical file
#     size -- requantized data has the same byte
#     count per tensor by construction). An
#     original is NEVER overwritten and nothing
#     is written outside the run folder.
#     Provenance lives in RESULT_JSON and in
#     blend-manifest.json in the run folder (the
#     blended file's header is byte-identical to
#     parent A's by design, so the manifest is
#     the provenance record).
#   Stage 4: the parent re-parses every blended
#     GGUF with the same stdlib parser and
#     requires: parse OK, tensor directory
#     identical to the parents', file size equal
#     to parent A's. Any failure discards that
#     blend (recorded); a failed headline blend
#     means no grading and a walled verdict.
#   Stage 5: grading (below).
#
# SUPPORTED BLEND DTYPES (child dequantize /
# requantize, ggml block layouts from
# ggml-quants.c; the project's verified
# GGML_TYPES geometry table is copied in the
# parent for byte counts):
#   F32 (0), F16 (1), BF16 (30): exact float
#     paths (BF16 averaged in float32, stored
#     back as BF16 with round-to-nearest-even
#     truncation of the float32 result).
#   Q4_0 (2), Q4_1 (3), Q5_0 (6), Q5_1 (7),
#     Q8_0 (8): legacy block quants, dequantized
#     exactly per ggml, requantized with the
#     standard reference rules (per-block scale
#     from the block's own range / amax).
#   Q4_K (12), Q5_K (13), Q6_K (14): K-quants,
#     dequantized exactly per ggml (super-block
#     scale/min unpacking), requantized with a
#     SIMPLIFIED reference rule stated here so
#     nobody mistakes it for ggml's optimized
#     quantizer: per sub-block, effective scale
#     a = (max - min) / (2^b - 1) and effective
#     offset b = -min are factored into the
#     super-block d / dmin and the 6-bit (Q4_K /
#     Q5_K) sub-scales, resp. the signed 8-bit
#     sub-scales and shared d for Q6_K, then each
#     value is rounded against the FACTORED
#     (stored) scale/offset, so the stored file
#     decodes as close to the true average as
#     the format allows under this rule. The
#     blend is an average of two quantized
#     models stored in a lossy format; the
#     requantization error is part of what the
#     grading battery measures end-to-end.
#   Any other dtype in either parent makes the
#   pair not blendable (fail closed at pairing).
#
# GRADING (the deliverable):
#   Route: one-shot llama-cli invocations via
#   subprocess.run ONLY (no server, no standing
#   service, nothing left running). The binary is
#   discovered fork-tree first, then the official
#   Vulkan tree (the item 5 / E6 order), and a
#   candidate counts ONLY if its own
#   --list-devices shows a Vulkan device whose
#   name contains "5700 XT"; the device
#   id used on the command line is parsed from
#   that same output in this same run (indexes
#   never assumed), the required flags are
#   verified from that binary's own --help
#   (model, device, prompt, n-predict, temp,
#   seed, ctx, gpu layers, and a single-turn /
#   no-conversation flag), and generation runs
#   pinned to that one Vulkan device. If no
#   candidate verifies, grading is not-run WITH
#   the searched evidence and the verdict is
#   walled (the blends still exist in the run
#   folder, ungraded -- recorded, never hidden).
#   Which device/binary graded is stated in
#   RESULT_JSON (grading_binary, grading_device).
#   NOTE, stated honestly: grading runs on the
#   5700 XT's Vulkan route because that is this
#   project's proven serving route for gfx1010
#   (item 3: the ROCm llama.cpp build cannot
#   launch a gfx1010 kernel at all); the BLEND
#   was computed on the same card via ROCm/torch.
#   The 9070 XT is never touched by this job.
#
# FIXED PROMPT BATTERY (stated here, BEFORE any
# measuring; raw-completion prompts, greedy --
# temperature 0, seed 42, ctx 1024, n_predict 24;
# every prompt run TWICE per model):
#   1. "The capital of France is"
#      expect any of: ["paris"]
#   2. "The capital of Japan is"
#      expect any of: ["tokyo"]
#   3. "Water is made of hydrogen and"
#      expect any of: ["oxygen"]
#   4. "The first president of the United States
#       was George"
#      expect any of: ["washington"]
#   5. "The largest planet in our solar system is"
#      expect any of: ["jupiter"]
#   6. "The opposite of hot is"
#      expect any of: ["cold"]
#   7. "One plus one equals"
#      expect any of: ["two", "2"]
#   8. "Barack Obama served as the"
#      expect any of: ["president"]
#   Per prompt per model, three checks:
#     (a) non-empty: the generated continuation
#         (output with the echoed prompt stripped)
#         is non-empty after stripping whitespace;
#     (b) deterministic: the two runs' stripped
#         continuations are byte-identical;
#     (c) expected-substring: at least one of the
#         prompt's expected strings appears in the
#         continuation, case-insensitive.
#   A prompt PASSES only if all three checks
#   pass. A model's SCORE = prompts passed / 8.
#   A run that errors / times out / exits nonzero
#   fails that prompt's checks (recorded with
#   its rc), never retried silently.
#   Grading order: parent A, parent B, blend
#   alpha 0.5 FIRST (the headline comparison is
#   always attempted); blends 0.25 / 0.75 are
#   graded afterwards only if the soft deadline
#   allows, else recorded not-run (deadline).
#   Caveat, stated up front: the battery uses raw
#   completion, so chat-tuned fine-tunes are
#   graded outside their chat template; both
#   parents and every blend get the IDENTICAL
#   treatment, so the comparison is fair even
#   where absolute scores are low.
#
# VERDICT CATEGORIES (stated here, BEFORE any
# measuring; applied mechanically to the
# headline alpha-0.5 blend):
#   "blend >= both parents": blend score >=
#     parent A score AND >= parent B score (and
#     grading actually ran for all three).
#   "blend between parents": blend score is
#     strictly below the better parent's score
#     and strictly above the worse parent's
#     score, OR equal to exactly one parent's
#     score while strictly between-or-equal on
#     the other side in a way the first category
#     does not cover (ties are resolved toward
#     the plainer reading and the three scores
#     are always reported side by side, so the
#     category never hides a tie).
#   "blend below both": blend score < parent A
#     score AND < parent B score.
#   "walled": anything else -- no compatible
#     pair on disk, blend failure, verification
#     failure, no verified grading route, or a
#     grading failure for any of the three
#     headline models -- with the reason and
#     evidence recorded.
# Extra-alpha scores, when graded, are reported
# as candidates alongside, never as the verdict.
#
# LM STUDIO GATE (fail-closed, copied from
# igpu-inference-seat.py / second-seat-serving.py
# patterns): clear ONLY on a well-formed HTTP
# 200 (status exactly 200) from 127.0.0.1:1298
# /api/v0/models listing no loaded model, OR a
# definitive connection-refused on that loopback
# port; a loaded model aborts, and anything else
# (status None, HTTP error, timeout, malformed
# body) is indeterminate and aborts. This job
# does NOT touch LM Studio state -- the gate is
# a read-only GET, and per the task spec the
# gate is applied as copied even though the
# blend itself runs on the 5700 XT: a loaded LM
# model means the PC is busy and this job does
# not compete. (Flagged as a judgment call in
# the builder report: the E8 seed says the 9070
# XT "keeps serving" during the blend; the
# copied gate is the stricter reading and it is
# the one the house rules prescribe.)
#
# House rules: stdlib-only parent (torch / numpy
# are imported ONLY by the child, inside the
# gfx1010 venv); children ONLY via subprocess.run
# (argv form, stdin DEVNULL, bounded timeouts) --
# this file starts NO server and contains no
# other child-process mechanism, so nothing can
# be left running on any exit path; pure ASCII;
# environment header (versions, driver, venv,
# GPU names + archs, input file names AND
# sizes); GPU clock / power sampled at start and
# end with explicit unavailable-with-reason
# strings on EVERY exit path including the LM
# abort and the crash handler (never a bare
# None in RESULT_JSON state fields); PROGRESS
# lines (label/done/total/value); RESULT_JSON on
# every exit path; soft deadline 5400 s, well
# under the 7200 s agent hard cap, with per-call
# timeouts (child 3300 s, grading call 300 s);
# writes confined to the job's own run folder;
# network is the localhost LM gate check ONLY
# (no downloads, see Stage 1); LM Studio and
# Unsloth state is never touched.
import errno
import hashlib
import json
import os
import platform
import re
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

LM_BASE = "http://127.0.0.1:1298"
TOTAL_STAGES = 8
SOFT_DEADLINE_S = 5400
CHILD_TIMEOUT_S = 3300
START = time.time()
GPU_STATE_START = ("unavailable: GPU clock/power "
                   "not sampled yet (initial state; "
                   "no sample taken)")
GPU_UNAVAILABLE_EARLY = (
    "unavailable: GPU clock/power state was not "
    "sampled on this exit path (see verdict)")

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
TEST_ROOT = BASE / "gfx1010-test"
TEST_VENV = TEST_ROOT / "venv-gfx1010"
RUN_DIR = TEST_ROOT / ("run-model-blender-"
                       + time.strftime("%Y%m%d-%H%M%S"))

CANDIDATE_VENVS = [
    TEST_VENV,
    BASE / "venv-rocm10",
    BASE / "igpu-test" / "venv-igpu",
]

# GGUF inventory roots: LM Studio models folders
# plus the Hugging Face hub cache. Existence is
# checked at runtime; missing roots are recorded.
GGUF_ROOTS = [
    Path(r"C:\Users\coryo\.lmstudio\models"),
    Path(r"C:\Users\coryo\.cache\lm-studio\models"),
    Path(r"C:\Users\coryo\.cache\huggingface\hub"),
]

# Non-standalone fragment markers (name or path,
# lower-cased), copied from item E6: a file
# carrying any of these is a sidecar / MTP /
# projector fragment, never a blend parent.
FRAGMENT_MARKERS = ("mtp-", "-carved", "sidecar",
                    "mmproj-")

# Pair bound: combined parent size cap. Blending
# streams tensor-by-tensor so memory is not the
# constraint; grading time on the 5700 XT is.
# 12 GiB combined keeps five model loads x the
# battery inside the soft deadline for the model
# class this project serves on the card.
MAX_PAIR_BYTES = 12 * 1024 ** 3
MAX_INVENTORY = 120
MAX_PARSE = 80

# llama.cpp trees inventoried for a Vulkan
# llama-cli, in search order (item 5 / E6 order:
# fork tree first, then the official Vulkan
# tree). A ROCm binary is NEVER substituted for
# grading (item 3 evidence: the ROCm llama.cpp
# build cannot launch a gfx1010 kernel).
LLAMA_TREES = [
    Path(r"D:\YourProject\moe-arm2\fork"),
    Path(r"D:\YourProject\moe-arm2"
         r"\vulkan-official\b12843"),
]

ALPHAS_HEADLINE = 0.5
ALPHAS_EXTRA = [0.25, 0.75]
ALPHAS_ALL = [0.5, 0.25, 0.75]

# The fixed grading battery (see header). Each
# entry: (prompt, [expected substrings]).
BATTERY = [
    ("The capital of France is", ["paris"]),
    ("The capital of Japan is", ["tokyo"]),
    ("Water is made of hydrogen and", ["oxygen"]),
    ("The first president of the United States "
     "was George", ["washington"]),
    ("The largest planet in our solar system is",
     ["jupiter"]),
    ("The opposite of hot is", ["cold"]),
    ("One plus one equals", ["two", "2"]),
    ("Barack Obama served as the", ["president"]),
]
N_PREDICT = 24
SEED = 42
CTX_SIZE = 1024

GEN_TIMEOUT_S = 300
LISTDEV_TIMEOUT_S = 120
HELP_TIMEOUT_S = 60
PROBE_TIMEOUT_S = 300


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=model-blender done=%d "
          "total=%d value=%s"
          % (done, total, value), flush=True)


def deadline_hit():
    return time.time() - START > SOFT_DEADLINE_S


def file_size_or_none(path):
    try:
        return Path(path).stat().st_size
    except Exception:
        return None


def run_capture(exe, args, timeout_s, cwd=None):
    """argv-form only; stdin DEVNULL; bounded
    timeout via subprocess.run (the only child
    mechanism in this job). Returns (rc, output).
    subprocess.run's own timeout handling applies
    to that exact child only."""
    try:
        p = subprocess.run(
            [str(exe)] + list(args), capture_output=True,
            text=True, stdin=subprocess.DEVNULL,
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


# ---------------- redirect safety ----------------
# Copied from igpu-inference-seat.py (the B1
# pattern): the LM gate's fetches go through a
# loopback-only redirect handler and the final
# response URL is re-validated before the body
# is read. BlockedRedirectError is a URLError
# subclass, so a blocked redirect flows through
# the gate's normal indeterminate path.

class BlockedRedirectError(urllib.error.URLError):
    pass


def _loopback_url_allowed(url):
    try:
        parts = urllib.parse.urlsplit(url)
    except Exception:
        return False
    if parts.scheme != "http":
        return False
    if parts.username or parts.password:
        return False
    host = (parts.hostname or "").lower()
    try:
        port = parts.port
    except Exception:
        return False
    return host == "127.0.0.1" and port == 1298


def _check_loopback_url(url, what):
    if not _loopback_url_allowed(url):
        raise BlockedRedirectError(
            "%s blocked: URL %r is not the LM "
            "Studio loopback origin %s"
            % (what, url, LM_BASE))


class LoopbackRedirectHandler(
        urllib.request.HTTPRedirectHandler):
    max_redirections = 10
    max_repeats = 4

    def redirect_request(self, req, fp, code, msg,
                         headers, newurl):
        _check_loopback_url(newurl, "LM redirect")
        return super().redirect_request(
            req, fp, code, msg, headers, newurl)


def lm_opener():
    return urllib.request.build_opener(
        LoopbackRedirectHandler())


# ---------------- LM Studio gate ----------------
# Fail-closed gate, copied from
# igpu-inference-seat.py / non-graphics-compute.py.
# Clear ONLY on a well-formed HTTP 200 (status
# exactly 200; a status of None is indeterminate)
# with no loaded model, or a definitive
# connection-refused on 127.0.0.1:1298.

def lm_loaded_models():
    """Returns (status, detail): "loaded" / "clear"
    / "indeterminate". Connection-refused on the
    loopback port counts as "clear" (LM Studio not
    running); every other failure is
    "indeterminate" and callers MUST abort on it."""
    try:
        req = urllib.request.Request(
            LM_BASE + "/api/v0/models",
            headers={"Accept": "application/json"})
        with lm_opener().open(req, timeout=5) as r:
            _check_loopback_url(
                r.geturl(), "LM Studio final URL")
            status_code = getattr(r, "status", None)
            if status_code != 200:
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
        log("  LM Studio API check failed: %r" % (e,))
        return "indeterminate", (
            "LM Studio API HTTP error: %r" % (e,))
    except urllib.error.URLError as e:
        reason = getattr(e, "reason", None)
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


# ---------------- environment header ----------------

def registry_display_adapters():
    adapters = []
    try:
        import winreg
    except Exception as e:
        log("  registry adapters: winreg unavailable: %r"
            % (e,))
        return adapters
    try:
        base = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\Class"
            r"\{4d36e968-e325-11ce-bfc1-08002be10318}")
    except Exception as e:
        log("  registry adapters: class key unavailable: "
            "%r" % (e,))
        return adapters
    i = 0
    try:
        while len(adapters) < 32:
            try:
                sub = winreg.EnumKey(base, i)
            except OSError:
                break
            i += 1
            try:
                sk = winreg.OpenKey(base, sub)
                try:
                    desc = winreg.QueryValueEx(
                        sk, "DriverDesc")[0]
                    ver = winreg.QueryValueEx(
                        sk, "DriverVersion")[0]
                finally:
                    winreg.CloseKey(sk)
            except Exception:
                continue
            adapters.append({"name": str(desc),
                             "driver": str(ver)})
    finally:
        try:
            winreg.CloseKey(base)
        except Exception:
            pass
    return adapters


def driver_via_cim():
    ps = ("Get-CimInstance Win32_VideoController | "
          "Select-Object Name,DriverVersion,"
          "AdapterRAM,VideoProcessor | Format-List")
    rc, out = run_capture("powershell",
                          ["-NoProfile", "-Command", ps],
                          60)
    body = (out or "").strip()
    if rc is None or not body or body.startswith("ERROR"):
        return [], ("unavailable (rc=%s): %s"
                    % (rc, body[:200] if body
                       else "no output"))
    return [ln.rstrip() for ln in body.splitlines()
            if ln.strip()], "ok"


def print_env_header(adapters, cim_lines, cim_detail):
    log("=== ENVIRONMENT ===")
    log("  os: %s" % platform.platform())
    try:
        log("  win32_ver: %s" % (platform.win32_ver(),))
    except Exception as e:
        log("  win32_ver: unavailable: %r" % (e,))
    log("  python (parent, stdlib only): %s (%s)"
        % (sys.version.split()[0], sys.executable))
    log("  script (input file): %s (%s bytes)"
        % (os.path.abspath(__file__),
           file_size_or_none(__file__)))
    log("  ROCm/torch/numpy versions are reported "
        "by the blend child from inside the gfx1010 "
        "venv (the parent never imports torch).")
    log("  candidate venvs (existence only):")
    for v in CANDIDATE_VENVS:
        py = v / "Scripts" / "python.exe"
        log("    venv: %s (present=%s, python=%s)"
            % (v, v.is_dir(),
               py if py.is_file() else "missing"))
    log("  venv under test (blend child): %s"
        % TEST_VENV)
    log("  llama trees searched for grading: %s"
        % [str(t) for t in LLAMA_TREES])
    log("  GGUF roots searched: %s"
        % [str(t) for t in GGUF_ROOTS])
    if adapters:
        for a in adapters:
            log("  driver (registry): %s | driver %s"
                % (a["name"], a["driver"]))
    else:
        log("  driver (registry): no adapters read")
    if cim_lines:
        for ln in cim_lines:
            log("  driver (CIM): %s" % ln)
    else:
        log("  driver (CIM): %s" % cim_detail)
    log("  blend device: AMD Radeon RX 5700 XT "
        "(gfx1010, RDNA1), verified BY NAME + "
        "gcnArchName by the child before any GPU "
        "work; indexes are never assumed and no "
        "other card is ever blended on.")
    log("  grading device: the same 5700 XT, via a "
        "Vulkan llama-cli whose own --list-devices "
        "names it; binary + device recorded in "
        "RESULT_JSON.")
    log("  alphas (weight of parent B): headline "
        "%s; extra candidates %s"
        % (ALPHAS_HEADLINE, ALPHAS_EXTRA))
    log("  battery (input spec): %d prompts, each "
        "run twice per model, greedy (temp 0), "
        "seed %d, ctx %d, n_predict %d; per-prompt "
        "pass = non-empty + deterministic + "
        "expected-substring (see header)"
        % (len(BATTERY), SEED, CTX_SIZE, N_PREDICT))
    log("  verdict categories (set before "
        "measuring): blend >= both parents / blend "
        "between parents / blend below both / "
        "walled (see header)")
    log("  run dir (the only writable location): %s"
        % RUN_DIR)
    return {"registry_adapters": adapters,
            "cim_lines": cim_lines}


# ---------------- GPU clock / power ----------------

def find_smi_exes():
    found = []
    for v in CANDIDATE_VENVS:
        for rel in (r"Lib\site-packages\_rocm_sdk_core"
                    r"\bin\amdsmi.exe",
                    r"Lib\site-packages\_rocm_sdk_core"
                    r"\bin\rocm-smi.exe",
                    r"Scripts\amdsmi.exe",
                    r"Scripts\rocm-smi.exe"):
            p = os.path.join(str(v), rel)
            if os.path.exists(p):
                found.append(p)
    return found


def log_gpu_state(tag):
    log("--- GPU clock/power state (%s) ---" % tag)
    exes = find_smi_exes()
    if not exes:
        msg = ("unavailable: no amdsmi/rocm-smi "
               "executable found in the project venvs; "
               "clock + power state cannot be sampled "
               "on this run")
        log("  GPU clock/power: %s" % msg)
        return msg
    captured = []
    for exe in exes:
        for sub in ("showclocks", "metric"):
            rc, out = run_capture(exe, [sub], 60)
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


def emit_result(summary):
    """Emit RESULT_JSON; on serialise failure fall
    back to a minimal line so this job never dies
    silently. Clock/power fields are explicit
    unavailable-with-reason strings, never None."""
    summary.setdefault("ship", None)
    summary.setdefault("catalog_entry", None)
    summary.setdefault("catalog_candidate", None)
    if not summary.get("gpu_state_start"):
        summary["gpu_state_start"] = (
            "unavailable: parent crashed before the "
            "start GPU clock/power state could be "
            "sampled")
    if not summary.get("gpu_state_end"):
        summary["gpu_state_end"] = (
            "unavailable: end GPU clock/power state "
            "not sampled")
    try:
        log("RESULT_JSON " + json.dumps(summary))
        return
    except Exception as e:
        log("  emit_result: full summary failed to "
            "serialise: %r" % (e,))
    try:
        log("RESULT_JSON " + json.dumps({
            "item": "E8",
            "status": "blocked",
            "ship": None,
            "catalog_entry": None,
            "catalog_candidate": None,
            "gpu_state_start":
                summary.get("gpu_state_start")
                or GPU_UNAVAILABLE_EARLY,
            "gpu_state_end":
                summary.get("gpu_state_end")
                or GPU_UNAVAILABLE_EARLY,
            "verdict": ("walled: RESULT_JSON serialise "
                        "error in parent")}))
    except Exception:
        print("RESULT_JSON status=blocked "
              "verdict=walled: emit_result failed",
              flush=True)


# ---------------- GGUF parsing (stdlib only) ----------------
# GGUF layout: magic "GGUF", u32 version, u64 tensor
# count, u64 metadata kv count, then metadata KVs
# (string key, u32 value type, value), then tensor
# infos (string name, u32 n_dims, u64 dims[], u32
# ggml type, u64 offset relative to the aligned
# data section), padding to general.alignment
# (default 32), then tensor data. Pattern copied
# from mtp-sidecar-bench.py's stdlib GGUF parser
# (the project's verified geometry table below),
# with one change: metadata VALUES are summarised,
# not stored -- scalars and short strings are kept
# verbatim; arrays and long strings become
# (count, SHA-256 digest) summaries computed while
# parsing, so two files' vocabs can be proven
# identical without holding a 250k-token list in
# memory twice. Every count/length is capped so a
# corrupt file fails closed instead of stalling.

GGUF_MAGIC = b"GGUF"
_T_UINT8, _T_INT8, _T_UINT16, _T_INT16 = 0, 1, 2, 3
_T_UINT32, _T_INT32, _T_FLOAT32, _T_BOOL = 4, 5, 6, 7
_T_STRING, _T_ARRAY, _T_UINT64 = 8, 9, 10
_T_INT64, _T_FLOAT64 = 11, 12
_SCALAR_FMT = {
    _T_UINT8: ("<B", 1), _T_INT8: ("<b", 1),
    _T_UINT16: ("<H", 2), _T_INT16: ("<h", 2),
    _T_UINT32: ("<I", 4), _T_INT32: ("<i", 4),
    _T_FLOAT32: ("<f", 4), _T_BOOL: ("<B", 1),
    _T_UINT64: ("<Q", 8), _T_INT64: ("<q", 8),
    _T_FLOAT64: ("<d", 8),
}
_GGUF_MAX_COUNT = 100000
_GGUF_MAX_STRING = 100000000
_GGUF_MAX_ARRAY = 100000000

# ggml type -> (elements per block, bytes per
# block). Copied from mtp-sidecar-bench.py (the
# project's verified table, dual-review PASS):
# types whose block geometry is not listed (16-19,
# 21, 22, 29 and any other unlisted id) are
# deliberately OMITTED so tensor_nbytes fails
# closed on them rather than guessing a size.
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
GGML_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1",
    6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
    10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 20: "IQ4_NL",
    23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32",
    27: "I64", 28: "F64", 30: "BF16",
}
# Dtypes the blend child can dequantize /
# requantize (see header). A pair using any other
# dtype is not blendable, fail closed at pairing.
SUPPORTED_BLEND_TYPES = frozenset(
    [0, 1, 2, 3, 6, 7, 8, 12, 13, 14, 30])


class GGUFError(Exception):
    pass


def _gguf_read_exact(f, n):
    data = f.read(n)
    if len(data) != n:
        raise GGUFError("short read: wanted %d, got %d"
                        % (n, len(data)))
    return data


def _gguf_read_string_raw(f):
    n = struct.unpack(
        "<Q", _gguf_read_exact(f, 8))[0]
    if n > _GGUF_MAX_STRING:
        raise GGUFError("implausible string length %d" % n)
    return _gguf_read_exact(f, n)


def _gguf_read_string(f):
    return _gguf_read_string_raw(f).decode(
        "utf-8", "replace")


def _gguf_value_summary(f, vtype, depth=0):
    """Read one metadata value and return a
    COMPARABLE summary (never the raw bulk):
      scalar -> the value itself;
      string -> the string if short, else
        ("str", length, sha256 hex);
      array  -> ("array", elem_type, count,
        sha256 hex of the length-prefixed element
        encodings).
    Two files' values are compatible iff their
    summaries are equal."""
    if vtype == _T_STRING:
        raw = _gguf_read_string_raw(f)
        if len(raw) <= 256:
            return raw.decode("utf-8", "replace")
        h = hashlib.sha256()
        h.update(struct.pack("<Q", len(raw)))
        h.update(raw)
        return ("str", len(raw), h.hexdigest())
    if vtype == _T_ARRAY:
        if depth > 4:
            raise GGUFError("array nesting too deep")
        etype = struct.unpack(
            "<I", _gguf_read_exact(f, 4))[0]
        n = struct.unpack(
            "<Q", _gguf_read_exact(f, 8))[0]
        if n > _GGUF_MAX_ARRAY:
            raise GGUFError("implausible array length %d"
                            % n)
        h = hashlib.sha256()
        if etype in _SCALAR_FMT:
            # Fixed-size elements: hash in bulk
            # chunks (a large token-type array must
            # not be walked element by element).
            fmt, size = _SCALAR_FMT[etype]
            remaining = size * n
            while remaining > 0:
                chunk = _gguf_read_exact(
                    f, min(remaining, 1 << 20))
                h.update(chunk)
                remaining -= len(chunk)
            return ("array", etype, n, h.hexdigest())
        for _ in range(n):
            sub = _gguf_value_summary(f, etype,
                                      depth + 1)
            enc = json.dumps(
                sub, sort_keys=True, default=str
            ).encode("utf-8", "replace")
            h.update(struct.pack("<Q", len(enc)))
            h.update(enc)
        return ("array", etype, n, h.hexdigest())
    if vtype in _SCALAR_FMT:
        fmt, _size = _SCALAR_FMT[vtype]
        return struct.unpack(
            fmt, _gguf_read_exact(f, _size))[0]
    raise GGUFError("unknown metadata value type %d"
                    % vtype)


def parse_gguf(path):
    """Parse a GGUF header + metadata summaries +
    tensor directory. Returns a dict; raises
    GGUFError on any structural problem (bad
    magic included). Tensor data is never read."""
    info = {"path": str(path)}
    with open(path, "rb") as f:
        magic = _gguf_read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise GGUFError("bad magic %r (not GGUF)"
                            % (magic,))
        info["magic_ok"] = True
        version = struct.unpack(
            "<I", _gguf_read_exact(f, 4))[0]
        if version not in (2, 3):
            raise GGUFError("unsupported GGUF version %d"
                            % version)
        info["version"] = version
        tensor_count = struct.unpack(
            "<Q", _gguf_read_exact(f, 8))[0]
        kv_count = struct.unpack(
            "<Q", _gguf_read_exact(f, 8))[0]
        if tensor_count > _GGUF_MAX_COUNT \
                or kv_count > _GGUF_MAX_COUNT:
            raise GGUFError(
                "implausible counts: tensors=%d kv=%d"
                % (tensor_count, kv_count))
        meta = {}
        for _ in range(kv_count):
            key = _gguf_read_string(f)
            vtype = struct.unpack(
                "<I", _gguf_read_exact(f, 4))[0]
            meta[key] = _gguf_value_summary(f, vtype)
        tensors = []
        for _ in range(tensor_count):
            name = _gguf_read_string(f)
            n_dims = struct.unpack(
                "<I", _gguf_read_exact(f, 4))[0]
            if n_dims > 8:
                raise GGUFError("tensor %s: n_dims %d"
                                % (name, n_dims))
            dims = []
            for _ in range(n_dims):
                dims.append(struct.unpack(
                    "<Q", _gguf_read_exact(f, 8))[0])
            dtype = struct.unpack(
                "<I", _gguf_read_exact(f, 4))[0]
            offset = struct.unpack(
                "<Q", _gguf_read_exact(f, 8))[0]
            tensors.append({"name": name,
                            "dims": dims,
                            "type": dtype,
                            "offset": offset})
        header_end = f.tell()
    alignment = meta.get("general.alignment", 32)
    if not isinstance(alignment, int) \
            or isinstance(alignment, bool) \
            or alignment <= 0:
        alignment = 32
    data_start = (header_end + alignment - 1) \
        // alignment * alignment
    info["tensor_count"] = tensor_count
    info["meta"] = meta
    info["tensors"] = tensors
    info["alignment"] = alignment
    info["data_start"] = data_start
    info["file_size"] = file_size_or_none(path)
    info["arch"] = meta.get("general.architecture")
    return info


def tensor_nbytes(tensor):
    """Exact byte size of one tensor from its dims
    and ggml type. Raises GGUFError on an unknown
    type or a non-divisible element count."""
    dtype = tensor["type"]
    if dtype not in GGML_TYPES:
        raise GGUFError(
            "tensor %s: unknown ggml type %d; size "
            "cannot be computed"
            % (tensor["name"], dtype))
    block_elems, block_bytes = GGML_TYPES[dtype]
    n = 1
    for d in tensor["dims"]:
        n *= d
    if n % block_elems != 0:
        raise GGUFError(
            "tensor %s: %d elements not divisible "
            "by block %d"
            % (tensor["name"], n, block_elems))
    return n // block_elems * block_bytes


def tensor_directory_ok(info):
    """(ok, detail): every tensor's data range
    inside the file, computed from the verified
    geometry table. Fail closed on any tensor
    whose size cannot be computed."""
    for t in info["tensors"]:
        try:
            nbytes = tensor_nbytes(t)
        except GGUFError as e:
            return False, str(e)
        end = info["data_start"] + t["offset"] + nbytes
        if end > (info["file_size"] or 0):
            return False, (
                "tensor %s data out of bounds: "
                "data_start %d + offset %d + %d bytes "
                "> file size %s"
                % (t["name"], info["data_start"],
                   t["offset"], nbytes,
                   info["file_size"]))
    return True, "all %d tensor data ranges in bounds" \
        % len(info["tensors"])


def signature_of(info):
    """The compatibility signature: (arch, sorted
    (name, dims, dtype) tuples). Two files are
    directory-compatible iff their signatures are
    equal."""
    entries = tuple(sorted(
        (t["name"], tuple(t["dims"]), t["type"])
        for t in info["tensors"]))
    return (info["arch"], entries)


def signature_hash(sig):
    return hashlib.sha256(
        repr(sig).encode("utf-8", "replace")
    ).hexdigest()[:16]


# Metadata keys compared verbatim (summaries) when
# present in both parents, beyond arch + vocab.
COMPARE_KEYS = (
    "tokenizer.ggml.model",
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.padding_token_id",
)
COMPARE_KEY_SUFFIXES = (
    ".vocab_size", ".embedding_length",
    ".block_count", ".context_length",
    ".feed_forward_length",
    ".attention.head_count",
    ".attention.head_count_kv",
)


def vocab_evidence(info):
    """The vocab evidence record for one file:
    tokenizer model, token-list summary (count +
    digest), and the token_embd tensor shape."""
    meta = info["meta"]
    embd = None
    for t in info["tensors"]:
        if t["name"] == "token_embd.weight" \
                or t["name"].endswith(
                    ".token_embd.weight"):
            embd = {"name": t["name"],
                    "dims": t["dims"],
                    "type": t["type"]}
            break
    return {
        "tokenizer_model": meta.get(
            "tokenizer.ggml.model"),
        "tokens_summary": _jsonable(
            meta.get("tokenizer.ggml.tokens")),
        "token_embd": embd,
    }


def _jsonable(value):
    """Convert a metadata summary (tuples nested)
    into JSON-safe lists/values."""
    if isinstance(value, tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v)
                for k, v in value.items()}
    return value


def pair_compatibility(a, b):
    """(ok, evidence): the full fail-closed
    compatibility check for one ordered pair.
    Evidence lists every check and its outcome;
    ok is True only if EVERY check passes."""
    checks = []

    def chk(name, ok, detail):
        checks.append({"check": name, "ok": bool(ok),
                       "detail": detail})
        return ok

    all_ok = True
    all_ok &= chk(
        "architecture",
        a["arch"] is not None and a["arch"] == b["arch"],
        "A arch=%r, B arch=%r" % (a["arch"], b["arch"]))
    sig_a, sig_b = signature_of(a), signature_of(b)
    all_ok &= chk(
        "tensor directory (names + dims + dtypes)",
        sig_a == sig_b,
        "A: %d tensors, signature %s; B: %d tensors, "
        "signature %s"
        % (len(a["tensors"]), signature_hash(sig_a),
           len(b["tensors"]), signature_hash(sig_b)))
    va, vb = vocab_evidence(a), vocab_evidence(b)
    all_ok &= chk(
        "vocab: tokenizer model",
        va["tokenizer_model"] is not None
        and va["tokenizer_model"] == vb["tokenizer_model"],
        "A=%r, B=%r" % (va["tokenizer_model"],
                        vb["tokenizer_model"]))
    all_ok &= chk(
        "vocab: token list (count + sha256 digest)",
        va["tokens_summary"] is not None
        and va["tokens_summary"] == vb["tokens_summary"],
        "A=%s, B=%s" % (va["tokens_summary"],
                        vb["tokens_summary"]))
    all_ok &= chk(
        "vocab: token_embd tensor present, same shape",
        va["token_embd"] is not None
        and vb["token_embd"] is not None
        and va["token_embd"]["dims"]
        == vb["token_embd"]["dims"],
        "A=%s, B=%s" % (va["token_embd"],
                        vb["token_embd"]))
    compared = []
    meta_ok = True
    for key in sorted(set(a["meta"]) & set(b["meta"])):
        if key in COMPARE_KEYS or key.endswith(
                COMPARE_KEY_SUFFIXES):
            compared.append(key)
            if a["meta"][key] != b["meta"][key]:
                meta_ok = False
                compared.append(
                    "MISMATCH on %s: A=%s B=%s"
                    % (key, _jsonable(a["meta"][key]),
                       _jsonable(b["meta"][key])))
    all_ok &= chk(
        "architecture-defining metadata (%d keys "
        "present in both)" % len(
            [k for k in compared
             if not k.startswith("MISMATCH")]),
        meta_ok, "; ".join(compared) or "none compared")
    unsupported = sorted({
        t["type"] for t in a["tensors"]
        if t["type"] not in SUPPORTED_BLEND_TYPES})
    all_ok &= chk(
        "all tensor dtypes in the supported blend set",
        not unsupported,
        "unsupported dtype ids: %s (names: %s)"
        % (unsupported,
           [GGML_TYPE_NAMES.get(u, "id-%d" % u)
            for u in unsupported])
        if unsupported else
        "dtypes present: %s"
        % sorted({GGML_TYPE_NAMES.get(t["type"],
                                      "id-%d" % t["type"])
                  for t in a["tensors"]}))
    return bool(all_ok), {
        "checks": checks,
        "vocab_a": va, "vocab_b": vb}


# ---------------- inventories ----------------

def inventory_ggufs():
    """Every on-disk GGUF under GGUF_ROOTS, with
    sizes, sorted ascending by size. Bounded walk
    (depth and count caps) so a huge cache cannot
    stall the job past its soft deadline."""
    found = []
    searched = []
    for root in GGUF_ROOTS:
        searched.append({"root": str(root),
                         "present": root.is_dir()})
        if not root.is_dir():
            continue
        count = 0
        for dirpath, dirnames, filenames in os.walk(
                str(root)):
            depth = len(Path(dirpath).relative_to(
                root).parts) if Path(dirpath) != root else 0
            if depth > 8:
                dirnames[:] = []
                continue
            for fn in filenames:
                if fn.lower().endswith(".gguf"):
                    p = Path(dirpath) / fn
                    found.append({
                        "path": str(p), "name": fn,
                        "bytes": file_size_or_none(p)})
                    count += 1
                    if count > MAX_INVENTORY:
                        break
            if count > MAX_INVENTORY:
                break
    found.sort(key=lambda d: (d["bytes"] is None,
                              d["bytes"] or 0))
    for f in found:
        log("  GGUF: %s (%s bytes)"
            % (f["path"], f["bytes"]))
    return found, searched


def fragment_marker_hit(entry):
    """The FRAGMENT_MARKERS marker found in this
    GGUF's name or path (lower-cased), or None."""
    hay = (entry["name"] + " " + entry["path"]).lower()
    for m in FRAGMENT_MARKERS:
        if m in hay:
            return m
    return None


# ---------------- the blend child ----------------
# Runs INSIDE the gfx1010 venv (torch + numpy
# available). Written by the parent into the run
# folder and run ONCE via subprocess.run. Verifies
# the 5700 XT by name + arch, then streams every
# tensor: dequantize (numpy) -> average in torch
# ON the verified device -> requantize (numpy) ->
# write into byte copies of parent A held in the
# run folder. Prints a CHILD_RESULT_JSON line
# on stdout (it writes no child_result.json
# file) and prints PROGRESS lines through.

CHILD_CODE = r"""
# blend_child.py -- child of model-blender.py
# (item E8). Runs inside the gfx1010 venv.
# Reads blend_spec.json (argv[1]): parent paths,
# data starts, per-tensor name/type/dims/offset/
# nbytes for parent A (parent B's directory was
# proven identical by the parent), the alphas,
# and the output paths (all inside the run
# folder). The weighted average is computed in
# torch on the verified gfx1010 device; the
# dequantize / requantize steps are host-side
# storage-format conversions (numpy, ggml block
# layouts) and are recorded as such.
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SOFT_DEADLINE_S = 3000
CHUNK_ELEMS = 1 << 22
T0 = time.time()

# ggml type id -> (elements per block, bytes per
# block) for the SUPPORTED blend set only. The
# parent fails a pair closed at pairing time if
# any tensor uses a type outside this set.
GEOM = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    30: (1, 2),     # BF16
}


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=model-blender done=%d "
          "total=%d value=%s" % (done, total, value),
          flush=True)


def deadline_hit():
    return time.time() - T0 > SOFT_DEADLINE_S


# ---------------- dequantize (numpy) ----------------
# Each function takes one chunk of raw bytes for
# ONE tensor (a whole number of blocks) and
# returns a float32 numpy array of the decoded
# values, in ggml element order.

def dq_f32(raw, np):
    return np.frombuffer(raw, dtype="<f4").astype(
        np.float32, copy=True)


def dq_f16(raw, np):
    return np.frombuffer(raw, dtype="<f2").astype(
        np.float32)


def dq_bf16(raw, np):
    u = np.frombuffer(raw, dtype="<u2").astype(
        np.uint32)
    return (u << 16).view("<f4").astype(np.float32)


def _blocks(raw, np, block_bytes):
    arr = np.frombuffer(raw, dtype=np.uint8)
    nb = arr.size // block_bytes
    return arr.reshape(nb, block_bytes), nb


def _f16_at(arr, np, lo):
    return arr[:, lo:lo + 2].copy().view(
        "<f2").reshape(-1).astype(np.float32)


def dq_q4_0(raw, np):
    arr, nb = _blocks(raw, np, 18)
    d = _f16_at(arr, np, 0)
    qs = arr[:, 2:18].astype(np.int32)
    out = np.empty((nb, 32), dtype=np.float32)
    out[:, :16] = (qs & 0xF) - 8
    out[:, 16:] = (qs >> 4) - 8
    out *= d[:, None]
    return out.reshape(-1)


def dq_q4_1(raw, np):
    arr, nb = _blocks(raw, np, 20)
    d = _f16_at(arr, np, 0)
    m = _f16_at(arr, np, 2)
    qs = arr[:, 4:20].astype(np.float32)
    out = np.empty((nb, 32), dtype=np.float32)
    out[:, :16] = qs % 16
    out[:, 16:] = qs // 16
    return (out * d[:, None] + m[:, None]).reshape(-1)


def dq_q5_0(raw, np):
    arr, nb = _blocks(raw, np, 22)
    d = _f16_at(arr, np, 0)
    qh = arr[:, 2:6].copy().view("<u4").reshape(-1)
    qs = arr[:, 6:22].astype(np.int32)
    idx = np.arange(16)
    lo = (qs & 0xF) + (((qh[:, None] >> idx) & 1) << 4)
    hi = (qs >> 4) + (((qh[:, None] >> (idx + 16)) & 1)
                      << 4)
    out = np.empty((nb, 32), dtype=np.float32)
    out[:, :16] = lo - 16
    out[:, 16:] = hi - 16
    out *= d[:, None]
    return out.reshape(-1)


def dq_q5_1(raw, np):
    arr, nb = _blocks(raw, np, 24)
    d = _f16_at(arr, np, 0)
    m = _f16_at(arr, np, 2)
    qh = arr[:, 4:8].copy().view("<u4").reshape(-1)
    qs = arr[:, 8:24].astype(np.int32)
    idx = np.arange(16)
    lo = (qs & 0xF) + (((qh[:, None] >> idx) & 1) << 4)
    hi = (qs >> 4) + (((qh[:, None] >> (idx + 16)) & 1)
                      << 4)
    out = np.empty((nb, 32), dtype=np.float32)
    out[:, :16] = lo
    out[:, 16:] = hi
    return (out * d[:, None] + m[:, None]).reshape(-1)


def dq_q8_0(raw, np):
    arr, nb = _blocks(raw, np, 34)
    d = _f16_at(arr, np, 0)
    qs = arr[:, 2:34].copy().view(np.int8).astype(
        np.float32)
    return (qs * d[:, None]).reshape(-1)


def _k_scales(arr, np):
    # Super-block scale/min unpacking for Q4_K /
    # Q5_K, per ggml's get_scale_min_k4.
    s = arr[:, 4:16].astype(np.int32)
    sc = np.empty((arr.shape[0], 8), dtype=np.float32)
    mn = np.empty((arr.shape[0], 8), dtype=np.float32)
    sc[:, 0:4] = s[:, 0:4] & 63
    mn[:, 0:4] = s[:, 4:8] & 63
    sc[:, 4:8] = (s[:, 8:12] & 0xF) \
        | ((s[:, 0:4] >> 6) << 4)
    mn[:, 4:8] = (s[:, 8:12] >> 4) \
        | ((s[:, 4:8] >> 6) << 4)
    return sc, mn


def dq_q4_k(raw, np):
    arr, nb = _blocks(raw, np, 144)
    d = _f16_at(arr, np, 0)
    dmin = _f16_at(arr, np, 2)
    sc, mn = _k_scales(arr, np)
    qs = arr[:, 16:144].reshape(nb, 4, 32).astype(
        np.int32)
    q = np.empty((nb, 8, 32), dtype=np.float32)
    q[:, 0::2, :] = qs & 0xF
    q[:, 1::2, :] = qs >> 4
    out = q * (d[:, None, None] * sc[:, :, None]) \
        - (dmin[:, None, None] * mn[:, :, None])
    return out.reshape(-1)


def dq_q5_k(raw, np):
    arr, nb = _blocks(raw, np, 176)
    d = _f16_at(arr, np, 0)
    dmin = _f16_at(arr, np, 2)
    sc, mn = _k_scales(arr, np)
    qh = arr[:, 16:48].astype(np.int32)
    ql = arr[:, 48:176].reshape(nb, 4, 32).astype(
        np.int32)
    q = np.empty((nb, 8, 32), dtype=np.float32)
    lo = ql & 0xF
    hi = ql >> 4
    for g in range(4):
        lo[:, g, :] += ((qh >> (2 * g)) & 1) << 4
        hi[:, g, :] += ((qh >> (2 * g + 1)) & 1) << 4
    q[:, 0::2, :] = lo
    q[:, 1::2, :] = hi
    out = q * (d[:, None, None] * sc[:, :, None]) \
        - (dmin[:, None, None] * mn[:, :, None])
    return out.reshape(-1)


def dq_q6_k(raw, np):
    arr, nb = _blocks(raw, np, 210)
    ql = arr[:, 0:128].astype(np.int32)
    qh = arr[:, 128:192].astype(np.int32)
    s = arr[:, 192:208].copy().view(np.int8).astype(
        np.float32)
    d = _f16_at(arr, np, 208)
    out = np.empty((nb, 256), dtype=np.float32)
    idx16 = np.arange(32) // 16
    for h in range(2):
        qa = ql[:, h * 64:h * 64 + 32]
        qb = ql[:, h * 64 + 32:h * 64 + 64]
        qhh = qh[:, h * 32:(h + 1) * 32]
        q1 = (qa & 0xF) | ((qhh & 3) << 4)
        q2 = (qb & 0xF) | (((qhh >> 2) & 3) << 4)
        q3 = (qa >> 4) | (((qhh >> 4) & 3) << 4)
        q4 = (qb >> 4) | (((qhh >> 6) & 3) << 4)
        base = h * 128
        sb = h * 8
        out[:, base:base + 32] = d[:, None] \
            * s[:, sb + idx16] * (q1 - 32)
        out[:, base + 32:base + 64] = d[:, None] \
            * s[:, sb + 2 + idx16] * (q2 - 32)
        out[:, base + 64:base + 96] = d[:, None] \
            * s[:, sb + 4 + idx16] * (q3 - 32)
        out[:, base + 96:base + 128] = d[:, None] \
            * s[:, sb + 6 + idx16] * (q4 - 32)
    return out.reshape(-1)


DEQUANT = {
    0: dq_f32, 1: dq_f16, 30: dq_bf16,
    2: dq_q4_0, 3: dq_q4_1, 6: dq_q5_0,
    7: dq_q5_1, 8: dq_q8_0, 12: dq_q4_k,
    13: dq_q5_k, 14: dq_q6_k,
}


# ---------------- requantize (numpy) ----------------
# Standard reference rules (see the parent
# header): per-block scales from the block's own
# values; K-quants use the simplified factored
# scale/min rule stated in the parent header.
# Every function takes a float32 chunk (a whole
# number of blocks) and returns raw bytes of
# exactly the input format's size.

def rq_f32(vals, np):
    return np.ascontiguousarray(
        vals, dtype="<f4").tobytes()


def rq_f16(vals, np):
    return vals.astype("<f2").tobytes()


def rq_bf16(vals, np):
    u = np.ascontiguousarray(
        vals, dtype="<f4").view("<u4").astype(np.uint32)
    rounded = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return rounded.astype("<u2").tobytes()


def _pack_blocks(np, nb, block_bytes, d, extra_cols):
    arr = np.zeros((nb, block_bytes), dtype=np.uint8)
    arr[:, 0:2] = np.ascontiguousarray(
        d, dtype="<f2").view(np.uint8).reshape(nb, 2)
    for lo, col in extra_cols:
        arr[:, lo:lo + col.shape[1]] = col
    return arr.tobytes()


def rq_q4_0(vals, np):
    v = vals.reshape(-1, 32)
    nb = v.shape[0]
    amax = np.max(np.abs(v), axis=1)
    d = np.where(amax > 0, amax / 7.0, 1.0)
    d = d.astype(np.float16).astype(np.float32)
    q = np.clip(np.round(
        v / np.where(d > 0, d, 1.0)[:, None]) + 8,
        0, 15).astype(np.uint8)
    qs = q[:, :16] | (q[:, 16:] << 4)
    return _pack_blocks(np, nb, 18, d, [(2, qs)])


def rq_q4_1(vals, np):
    v = vals.reshape(-1, 32)
    nb = v.shape[0]
    mn = np.min(v, axis=1)
    mx = np.max(v, axis=1)
    d = np.where(mx > mn, (mx - mn) / 15.0, 1.0)
    d = d.astype(np.float16).astype(np.float32)
    m16 = mn.astype(np.float16).astype(np.float32)
    q = np.clip(np.round(
        (v - m16[:, None])
        / np.where(d > 0, d, 1.0)[:, None]),
        0, 15).astype(np.uint8)
    qs = q[:, :16] | (q[:, 16:] << 4)
    arr = np.zeros((nb, 20), dtype=np.uint8)
    arr[:, 0:2] = np.ascontiguousarray(
        d, dtype="<f2").view(np.uint8).reshape(nb, 2)
    arr[:, 2:4] = np.ascontiguousarray(
        m16, dtype="<f2").view(np.uint8).reshape(nb, 2)
    arr[:, 4:20] = qs
    return arr.tobytes()


def rq_q5_0(vals, np):
    v = vals.reshape(-1, 32)
    nb = v.shape[0]
    amax = np.max(np.abs(v), axis=1)
    d = np.where(amax > 0, amax / 15.0, 1.0)
    d = d.astype(np.float16).astype(np.float32)
    q = np.clip(np.round(
        v / np.where(d > 0, d, 1.0)[:, None]) + 16,
        0, 31).astype(np.uint8)
    idx = np.arange(16)
    qh = (((q[:, :16] >> 4) & 1).astype(np.int64)
          << idx) \
        | (((q[:, 16:] >> 4) & 1).astype(np.int64)
           << (idx + 16))
    qh = np.sum(qh, axis=1).astype("<u4")
    qs = (q[:, :16] & 0xF) | ((q[:, 16:] & 0xF) << 4)
    arr = np.zeros((nb, 22), dtype=np.uint8)
    arr[:, 0:2] = np.ascontiguousarray(
        d, dtype="<f2").view(np.uint8).reshape(nb, 2)
    arr[:, 2:6] = qh.view(np.uint8).reshape(nb, 4)
    arr[:, 6:22] = qs
    return arr.tobytes()


def rq_q5_1(vals, np):
    v = vals.reshape(-1, 32)
    nb = v.shape[0]
    mn = np.min(v, axis=1)
    mx = np.max(v, axis=1)
    d = np.where(mx > mn, (mx - mn) / 31.0, 1.0)
    d = d.astype(np.float16).astype(np.float32)
    m16 = mn.astype(np.float16).astype(np.float32)
    q = np.clip(np.round(
        (v - m16[:, None])
        / np.where(d > 0, d, 1.0)[:, None]),
        0, 31).astype(np.uint8)
    idx = np.arange(16)
    qh = (((q[:, :16] >> 4) & 1).astype(np.int64)
          << idx) \
        | (((q[:, 16:] >> 4) & 1).astype(np.int64)
           << (idx + 16))
    qh = np.sum(qh, axis=1).astype("<u4")
    qs = (q[:, :16] & 0xF) | ((q[:, 16:] & 0xF) << 4)
    arr = np.zeros((nb, 24), dtype=np.uint8)
    arr[:, 0:2] = np.ascontiguousarray(
        d, dtype="<f2").view(np.uint8).reshape(nb, 2)
    arr[:, 2:4] = np.ascontiguousarray(
        m16, dtype="<f2").view(np.uint8).reshape(nb, 2)
    arr[:, 4:8] = qh.view(np.uint8).reshape(nb, 4)
    arr[:, 8:24] = qs
    return arr.tobytes()


def rq_q8_0(vals, np):
    v = vals.reshape(-1, 32)
    nb = v.shape[0]
    amax = np.max(np.abs(v), axis=1)
    d = np.where(amax > 0, amax / 127.0, 1.0)
    d = d.astype(np.float16).astype(np.float32)
    q = np.clip(np.round(
        v / np.where(d > 0, d, 1.0)[:, None]),
        -127, 127).astype(np.int8)
    arr = np.zeros((nb, 34), dtype=np.uint8)
    arr[:, 0:2] = np.ascontiguousarray(
        d, dtype="<f2").view(np.uint8).reshape(nb, 2)
    arr[:, 2:34] = q.view(np.uint8).reshape(nb, 32)
    return arr.tobytes()


def _k_factor(v, np, qmax):
    # v: (nb, 8, 32) sub-blocked values. Returns
    # (d, dmin, sc, mn, q) under the simplified
    # factored rule from the parent header:
    # per sub-block a = (max - min') / qmax with
    # offset b = max(0, -min); a and b are factored
    # into super-block d / dmin (stored as float16
    # FIRST, then the factored integers are taken
    # against the rounded values) and 6-bit
    # sub-scales; q is rounded against the factored
    # (actually stored) scale/offset.
    mn_v = np.min(v, axis=2)
    mx_v = np.max(v, axis=2)
    b = np.maximum(0.0, -mn_v)
    a = (mx_v + b) / float(qmax)
    amax = np.max(a, axis=1)
    bmax = np.max(b, axis=1)
    d = np.where(amax > 0, amax / 63.0, 1.0)
    dmin = np.where(bmax > 0, bmax / 63.0, 1.0)
    d = d.astype(np.float16).astype(np.float32)
    dmin = dmin.astype(np.float16).astype(np.float32)
    sc = np.clip(np.round(
        a / np.where(d > 0, d, 1.0)[:, None]), 0, 63)
    sc = np.where((a > 0) & (sc < 1), 1.0, sc)
    mnq = np.clip(np.round(
        b / np.where(dmin > 0, dmin, 1.0)[:, None]),
        0, 63)
    a_eff = d[:, None] * sc
    b_eff = dmin[:, None] * mnq
    q = np.clip(np.round(
        (v + b_eff[:, :, None])
        / np.where(a_eff > 0, a_eff, 1.0)[:, :, None]),
        0, qmax)
    return d, dmin, sc.astype(np.uint8), \
        mnq.astype(np.uint8), q.astype(np.uint8)


def _k_pack_scales(sc, mnq, np):
    s = np.zeros((sc.shape[0], 12), dtype=np.uint8)
    s[:, 0:4] = (sc[:, 0:4] & 63) \
        | ((sc[:, 4:8] >> 4) << 6)
    s[:, 4:8] = (mnq[:, 0:4] & 63) \
        | ((mnq[:, 4:8] >> 4) << 6)
    s[:, 8:12] = (sc[:, 4:8] & 0xF) \
        | ((mnq[:, 4:8] & 0xF) << 4)
    return s


def rq_q4_k(vals, np):
    v = vals.reshape(-1, 8, 32).astype(np.float32)
    nb = v.shape[0]
    d, dmin, sc, mnq, q = _k_factor(v, np, 15)
    arr = np.zeros((nb, 144), dtype=np.uint8)
    arr[:, 0:2] = np.ascontiguousarray(
        d, dtype="<f2").view(np.uint8).reshape(nb, 2)
    arr[:, 2:4] = np.ascontiguousarray(
        dmin, dtype="<f2").view(np.uint8).reshape(nb, 2)
    arr[:, 4:16] = _k_pack_scales(sc, mnq, np)
    qq = q.reshape(nb, 4, 2, 32)
    arr[:, 16:144] = (qq[:, :, 0, :]
                      | (qq[:, :, 1, :] << 4)).reshape(
                          nb, 128)
    return arr.tobytes()


def rq_q5_k(vals, np):
    v = vals.reshape(-1, 8, 32).astype(np.float32)
    nb = v.shape[0]
    d, dmin, sc, mnq, q = _k_factor(v, np, 31)
    arr = np.zeros((nb, 176), dtype=np.uint8)
    arr[:, 0:2] = np.ascontiguousarray(
        d, dtype="<f2").view(np.uint8).reshape(nb, 2)
    arr[:, 2:4] = np.ascontiguousarray(
        dmin, dtype="<f2").view(np.uint8).reshape(nb, 2)
    arr[:, 4:16] = _k_pack_scales(sc, mnq, np)
    qq = q.reshape(nb, 4, 2, 32)
    lo = qq[:, :, 0, :]
    hi = qq[:, :, 1, :]
    qh = np.zeros((nb, 32), dtype=np.uint8)
    for g in range(4):
        qh |= (((lo[:, g, :] >> 4) & 1)
               << (2 * g)).astype(np.uint8)
        qh |= (((hi[:, g, :] >> 4) & 1)
               << (2 * g + 1)).astype(np.uint8)
    arr[:, 16:48] = qh
    arr[:, 48:176] = ((lo & 0xF)
                      | ((hi & 0xF) << 4)).reshape(
                          nb, 128)
    return arr.tobytes()


def rq_q6_k(vals, np):
    v = vals.reshape(-1, 256).astype(np.float32)
    nb = v.shape[0]
    groups = v.reshape(nb, 16, 16)
    amax = np.max(np.abs(groups), axis=2)
    a = amax / 31.0
    gmax = np.max(a, axis=1)
    d = np.where(gmax > 0, gmax / 127.0, 1.0)
    d = d.astype(np.float16).astype(np.float32)
    s = np.clip(np.round(
        a / np.where(d > 0, d, 1.0)[:, None]), 0, 127)
    s = np.where((a > 0) & (s < 1), 1.0, s)
    a_eff = d[:, None] * s
    q = np.clip(np.round(
        groups / np.where(a_eff > 0, a_eff,
                          1.0)[:, :, None]) + 32,
        0, 63).astype(np.uint8).reshape(nb, 256)
    arr = np.zeros((nb, 210), dtype=np.uint8)
    ql = np.zeros((nb, 128), dtype=np.uint8)
    qh = np.zeros((nb, 64), dtype=np.uint8)
    for h in range(2):
        base = h * 128
        q1 = q[:, base:base + 32]
        q2 = q[:, base + 32:base + 64]
        q3 = q[:, base + 64:base + 96]
        q4 = q[:, base + 96:base + 128]
        ql[:, h * 64:h * 64 + 32] = \
            (q1 & 0xF) | ((q3 & 0xF) << 4)
        ql[:, h * 64 + 32:h * 64 + 64] = \
            (q2 & 0xF) | ((q4 & 0xF) << 4)
        qh[:, h * 32:(h + 1) * 32] = \
            ((q1 >> 4) & 3) | (((q2 >> 4) & 3) << 2) \
            | (((q3 >> 4) & 3) << 4) \
            | (((q4 >> 4) & 3) << 6)
    arr[:, 0:128] = ql
    arr[:, 128:192] = qh
    arr[:, 192:208] = s.astype(np.int8).view(
        np.uint8).reshape(nb, 16)
    arr[:, 208:210] = np.ascontiguousarray(
        d, dtype="<f2").view(np.uint8).reshape(nb, 2)
    return arr.tobytes()


REQUANT = {
    0: rq_f32, 1: rq_f16, 30: rq_bf16,
    2: rq_q4_0, 3: rq_q4_1, 6: rq_q5_0,
    7: rq_q5_1, 8: rq_q8_0, 12: rq_q4_k,
    13: rq_q5_k, 14: rq_q6_k,
}


# ---------------- main ----------------

def main():
    import numpy as np
    result = {
        "status": "not-run",
        "device": None, "device_name": None,
        "arch": None, "devices_seen": [],
        "torch_version": None, "numpy_version": None,
        "tensors_done": 0, "tensors_total": 0,
        "elements_total": 0,
        "dtype_counts": {},
        "outputs": {},
        "blend_abs_mean": {},
        "error": None,
    }
    spec_path = Path(sys.argv[1])
    try:
        spec = json.loads(spec_path.read_text(
            encoding="utf-8"))
    except Exception as e:
        result["error"] = "spec unreadable: %r" % (e,)
        log("RESULT child: %s" % result["error"])
        print("CHILD_RESULT_JSON " + json.dumps(result),
              flush=True)
        return 1
    run_dir = Path(spec["run_dir"])
    result["tensors_total"] = len(spec["tensors"])
    try:
        import torch
    except Exception as e:
        result["error"] = "torch import failed: %r" % (e,)
        print("CHILD_RESULT_JSON " + json.dumps(result),
              flush=True)
        return 1
    result["torch_version"] = str(
        getattr(torch, "__version__", "unknown"))
    result["numpy_version"] = str(np.__version__)
    log("  child: torch %s, numpy %s"
        % (result["torch_version"],
           result["numpy_version"]))
    # --- device gate (name + arch, fail closed) ---
    if not torch.cuda.is_available():
        result["error"] = ("torch reports no HIP/CUDA "
                           "device; refusing to run")
        print("CHILD_RESULT_JSON " + json.dumps(result),
              flush=True)
        return 1
    dev_idx = None
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        arch = getattr(props, "gcnArchName", None)
        result["devices_seen"].append(
            {"index": i, "name": props.name,
             "arch": arch})
        log("  child device %d: %s (arch %s)"
            % (i, props.name, arch))
        if "5700 XT" in props.name and (
                arch == "gfx1010"
                or (isinstance(arch, str)
                    and arch.startswith("gfx1010:"))):
            dev_idx = i
            result["device_name"] = props.name
            result["arch"] = arch
    if dev_idx is None:
        result["error"] = (
            "no HIP device named 5700 XT with arch "
            "gfx1010 (or gfx1010:<features>); refusing "
            "to use any other card (saw: %s)"
            % (result["devices_seen"],))
        print("CHILD_RESULT_JSON " + json.dumps(result),
              flush=True)
        return 1
    result["device"] = dev_idx
    device = torch.device("cuda", dev_idx)
    log("  child: blend device pinned: index %d, "
        "%s, arch %s"
        % (dev_idx, result["device_name"],
           result["arch"]))
    progress(1, 3, "device-verified")
    # --- outputs: byte copies of parent A ---
    alphas = [float(a) for a in spec["alphas"]]
    out_paths = {}
    handles = {}
    try:
        for alpha in alphas:
            key = "%.2f" % alpha
            dst = run_dir / spec["outputs"][key]
            shutil.copyfile(spec["parent_a"], dst)
            out_paths[key] = dst
            handles[key] = open(dst, "r+b")
            result["outputs"][key] = str(dst)
        log("  child: %d output copies created from "
            "parent A in the run folder"
            % len(out_paths))
        fa = open(spec["parent_a"], "rb")
        fb = open(spec["parent_b"], "rb")
        abs_sums = {("%.2f" % a): 0.0 for a in alphas}
        abs_counts = {("%.2f" % a): 0 for a in alphas}
        total = len(spec["tensors"])
        for ti, t in enumerate(spec["tensors"]):
            if deadline_hit():
                result["error"] = (
                    "child soft deadline (%ds) hit "
                    "after %d/%d tensors"
                    % (SOFT_DEADLINE_S, ti, total))
                print("CHILD_RESULT_JSON "
                      + json.dumps(result), flush=True)
                return 1
            dtype = int(t["type"])
            if dtype not in DEQUANT:
                result["error"] = (
                    "tensor %s: dtype id %d outside "
                    "the supported blend set (the "
                    "parent should have failed this "
                    "pair closed at pairing)"
                    % (t["name"], dtype))
                print("CHILD_RESULT_JSON "
                      + json.dumps(result), flush=True)
                return 1
            block_elems, block_bytes = GEOM[dtype]
            n_elems = 1
            for dim in t["dims"]:
                n_elems *= int(dim)
            nbytes = int(t["nbytes"])
            result["dtype_counts"][str(dtype)] = \
                result["dtype_counts"].get(
                    str(dtype), 0) + 1
            done_elems = 0
            while done_elems < n_elems:
                chunk_elems = min(CHUNK_ELEMS,
                                  n_elems - done_elems)
                chunk_elems -= chunk_elems % block_elems
                if chunk_elems <= 0:
                    result["error"] = (
                        "tensor %s: chunk sizing "
                        "failed at element %d of %d"
                        % (t["name"], done_elems,
                           n_elems))
                    print("CHILD_RESULT_JSON "
                          + json.dumps(result),
                          flush=True)
                    return 1
                chunk_bytes = chunk_elems \
                    // block_elems * block_bytes
                byte_off = done_elems // block_elems \
                    * block_bytes
                fa.seek(int(spec["data_start_a"])
                        + int(t["offset"]) + byte_off)
                raw_a = fa.read(chunk_bytes)
                fb.seek(int(spec["data_start_b"])
                        + int(t["offset"]) + byte_off)
                raw_b = fb.read(chunk_bytes)
                if len(raw_a) != chunk_bytes \
                        or len(raw_b) != chunk_bytes:
                    result["error"] = (
                        "tensor %s: short read "
                        "(A %d, B %d, wanted %d)"
                        % (t["name"], len(raw_a),
                           len(raw_b), chunk_bytes))
                    print("CHILD_RESULT_JSON "
                          + json.dumps(result),
                          flush=True)
                    return 1
                va = DEQUANT[dtype](raw_a, np)
                vb = DEQUANT[dtype](raw_b, np)
                if va.shape[0] != chunk_elems \
                        or vb.shape[0] != chunk_elems:
                    result["error"] = (
                        "tensor %s: dequant element "
                        "count mismatch (A %s, B %s, "
                        "wanted %d)"
                        % (t["name"], va.shape,
                           vb.shape, chunk_elems))
                    print("CHILD_RESULT_JSON "
                          + json.dumps(result),
                          flush=True)
                    return 1
                # THE BLEND: the weighted average
                # itself, in torch, ON the verified
                # gfx1010 device.
                ta = torch.from_numpy(
                    np.ascontiguousarray(va)).to(device)
                tb = torch.from_numpy(
                    np.ascontiguousarray(vb)).to(device)
                for alpha in alphas:
                    key = "%.2f" % alpha
                    blended = (1.0 - alpha) * ta \
                        + alpha * tb
                    out_np = blended.cpu().numpy()
                    del blended
                    abs_sums[key] += float(
                        np.sum(np.abs(
                            out_np.astype(np.float64))))
                    abs_counts[key] += int(
                        out_np.shape[0])
                    raw_out = REQUANT[dtype](out_np, np)
                    if len(raw_out) != chunk_bytes:
                        result["error"] = (
                            "tensor %s alpha %s: "
                            "requant produced %d bytes, "
                            "wanted %d (layout would "
                            "shift; failing closed)"
                            % (t["name"], key,
                               len(raw_out), chunk_bytes))
                        print("CHILD_RESULT_JSON "
                              + json.dumps(result),
                              flush=True)
                        return 1
                    h = handles[key]
                    h.seek(int(spec["data_start_a"])
                           + int(t["offset"]) + byte_off)
                    h.write(raw_out)
                del ta, tb
                done_elems += chunk_elems
            result["tensors_done"] = ti + 1
            result["elements_total"] += n_elems
            if (ti + 1) % 10 == 0 or ti + 1 == total:
                progress(1 + ti, total,
                         "tensor-%s" % t["name"])
        for key in handles:
            handles[key].flush()
        for key, dst in out_paths.items():
            result["outputs"][key] = (
                "%s (%d bytes)"
                % (dst, dst.stat().st_size))
        for key in abs_sums:
            if abs_counts[key]:
                result["blend_abs_mean"][key] = \
                    abs_sums[key] / abs_counts[key]
        result["status"] = "ok"
        progress(3, 3, "blend-complete")
    except Exception as e:
        result["error"] = "blend failed: %r" % (e,)
        print("CHILD_RESULT_JSON " + json.dumps(result),
              flush=True)
        return 1
    finally:
        for h in handles.values():
            try:
                h.close()
            except Exception:
                pass
    print("CHILD_RESULT_JSON " + json.dumps(result),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""


# ---------------- pair selection ----------------

def files_identical(path_a, path_b):
    """Byte-for-byte comparison, streamed. Two
    copies of the SAME model are not a fine-tune
    pair (blending a model with itself proves
    nothing), so the chosen pair must differ."""
    if file_size_or_none(path_a) != file_size_or_none(path_b):
        return False
    with open(path_a, "rb") as fa, open(path_b, "rb") as fb:
        while True:
            ca = fa.read(1 << 23)
            cb = fb.read(1 << 23)
            if ca != cb:
                return False
            if not ca:
                return True


def select_pair(inventory):
    """The mechanical selection rule from the
    header. Returns (pair_or_None, evidence):
    pair is (entry_a, info_a, entry_b, info_b,
    compat_evidence). Every exclusion, parse
    failure, group, and rejected candidate pair
    is recorded in the evidence."""
    evidence = {"exclusions": [], "parse_failures": [],
                "groups": [], "rejected_pairs": []}
    parsed = []
    for entry in inventory:
        if len(parsed) >= MAX_PARSE:
            evidence["exclusions"].append(dict(
                entry, reason="inventory parse cap "
                "(%d) reached; not parsed" % MAX_PARSE))
            continue
        marker = fragment_marker_hit(entry)
        if marker is not None:
            reason = ("name/path carries the "
                      "non-standalone fragment marker "
                      "%r (sidecar / MTP / projector "
                      "fragment; never a blend parent)"
                      % marker)
            evidence["exclusions"].append(
                dict(entry, reason=reason))
            log("  GGUF EXCLUDED: %s -- %s"
                % (entry["path"], reason))
            continue
        if deadline_hit():
            evidence["exclusions"].append(dict(
                entry, reason="soft deadline hit "
                "before this file could be parsed; "
                "fail closed, not considered"))
            continue
        try:
            info = parse_gguf(entry["path"])
        except Exception as e:
            evidence["parse_failures"].append(
                dict(entry, reason="GGUF parse "
                     "failed: %r" % (e,)))
            log("  GGUF parse failed: %s -- %r"
                % (entry["path"], e))
            continue
        ok, detail = tensor_directory_ok(info)
        if not ok:
            evidence["parse_failures"].append(
                dict(entry, reason=detail))
            log("  GGUF directory rejected: %s -- %s"
                % (entry["path"], detail))
            continue
        info["entry"] = entry
        parsed.append(info)
        log("  GGUF parsed: %s (arch=%s, %d tensors, "
            "%s bytes)"
            % (entry["path"], info["arch"],
               info["tensor_count"], entry["bytes"]))
    groups = {}
    for info in parsed:
        sig = signature_of(info)
        groups.setdefault(sig, []).append(info)
    candidates = []
    for sig, members in groups.items():
        members.sort(
            key=lambda i: i["entry"]["bytes"] or 0)
        grec = {
            "arch": sig[0],
            "signature": signature_hash(sig),
            "tensor_count": len(sig[1]),
            "files": [{"path": m["entry"]["path"],
                       "bytes": m["entry"]["bytes"]}
                      for m in members],
            "outcome": None}
        if len(members) < 2:
            grec["outcome"] = ("single file with this "
                               "signature; no pair")
            evidence["groups"].append(grec)
            continue
        group_candidates = []
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a, b = members[i], members[j]
                combined = (a["entry"]["bytes"] or 0) \
                    + (b["entry"]["bytes"] or 0)
                if combined > MAX_PAIR_BYTES:
                    evidence["rejected_pairs"].append({
                        "a": a["entry"]["path"],
                        "b": b["entry"]["path"],
                        "reason": "combined size %d "
                        "exceeds the pair cap %d"
                        % (combined, MAX_PAIR_BYTES)})
                    continue
                ok, compat = pair_compatibility(a, b)
                if not ok:
                    failed = [c["check"]
                              for c in compat["checks"]
                              if not c["ok"]]
                    evidence["rejected_pairs"].append({
                        "a": a["entry"]["path"],
                        "b": b["entry"]["path"],
                        "reason": "compatibility checks "
                        "failed: %s" % failed,
                        "compat": _jsonable(compat)})
                    continue
                group_candidates.append(
                    (combined, a, b, compat))
        if not group_candidates:
            grec["outcome"] = (
                "no compatible blendable pair in this "
                "group (see rejected_pairs)")
        else:
            grec["outcome"] = (
                "%d compatible candidate pair(s)"
                % len(group_candidates))
            candidates.extend(group_candidates)
        evidence["groups"].append(grec)
    candidates.sort(key=lambda c: c[0])
    for combined, a, b, compat in candidates:
        if deadline_hit():
            evidence["rejected_pairs"].append({
                "a": a["entry"]["path"],
                "b": b["entry"]["path"],
                "reason": "soft deadline hit before "
                "the identical-content check could "
                "run; fail closed"})
            continue
        try:
            identical = files_identical(
                a["entry"]["path"], b["entry"]["path"])
        except Exception as e:
            evidence["rejected_pairs"].append({
                "a": a["entry"]["path"],
                "b": b["entry"]["path"],
                "reason": "identical-content check "
                "failed: %r" % (e,)})
            continue
        if identical:
            evidence["rejected_pairs"].append({
                "a": a["entry"]["path"],
                "b": b["entry"]["path"],
                "reason": "the two files are "
                "byte-identical copies of the same "
                "model, not two fine-tunes; blending "
                "a model with itself proves nothing"})
            continue
        log("  PAIR SELECTED: A=%s (%s bytes), "
            "B=%s (%s bytes), combined %d bytes, "
            "signature %s"
            % (a["entry"]["path"], a["entry"]["bytes"],
               b["entry"]["path"], b["entry"]["bytes"],
               combined, signature_hash(
                   signature_of(a))))
        return (a["entry"], a, b["entry"], b,
                compat), evidence
    return None, evidence


# ---------------- grading route ----------------

def flag_in_help(help_text, spelling):
    """True if `spelling` appears in the help text
    as a standalone token, so '-m' does not match
    inside '--model'."""
    pat = r"(?<![\w-])" + re.escape(spelling) \
        + r"(?![\w-])"
    return re.search(pat, help_text) is not None


def pick_flag(help_text, candidates, what):
    """First candidate spelling verified in the
    help text, or None (caller fails closed)."""
    for cand in candidates:
        if flag_in_help(help_text, cand):
            log("  flag verified: %s -> %s"
                % (what, cand))
            return cand
    log("  flag NOT verified for %s (tried %s)"
        % (what, ", ".join(candidates)))
    return None


def fetch_help(exe):
    rc, out = run_capture(exe, ["--help"],
                          HELP_TIMEOUT_S, cwd=exe.parent)
    log("--- %s --help rc=%s (%d chars)"
        % (exe.name, rc, len(out)))
    if rc is None:
        log("  %s --help failed/timed out; treating "
            "as no help text" % exe.name)
        return ""
    return out


def list_devices(exe):
    """Parse the binary's --list-devices into
    {device_id_token: name}. Same by-name standard
    as second-seat-serving.py."""
    rc, out = run_capture(exe, ["--list-devices"],
                          LISTDEV_TIMEOUT_S,
                          cwd=exe.parent)
    log("--- %s --list-devices rc=%s"
        % (exe.name, rc))
    devs = {}
    for line in out.splitlines():
        if line.strip():
            log("    %s" % line.rstrip())
        m = re.match(r"\s*([A-Za-z]+\d+):\s*(.+)", line)
        if m and ("Radeon" in m.group(2)
                  or "Graphics" in m.group(2)):
            devs[m.group(1)] = m.group(2).strip()
    return devs


def discover_grading_cli(searched):
    """Return (exe, dev_id, dev_name, note) for
    the first llama-cli candidate that verifies
    for grading on the 5700 XT, else (None, None,
    None, reason). A candidate verifies ONLY if
    its own --list-devices shows a Vulkan device
    whose name contains "5700 XT". Every
    location tried is appended to `searched`."""
    candidates = []
    for tree in LLAMA_TREES:
        exe = tree / "llama-cli.exe"
        searched.append(str(exe))
        if exe.is_file():
            candidates.append((exe, "tree %s" % tree))
    for exe, where in candidates:
        if deadline_hit():
            return None, None, None, (
                "soft deadline reached during "
                "grading-binary discovery")
        log("--- candidate llama-cli: %s (%s)"
            % (exe, where))
        devs = list_devices(exe)
        vulkan = {d: n for d, n in devs.items()
                  if d.startswith("Vulkan")}
        if not vulkan:
            log("  candidate rejected: --list-devices "
                "shows no Vulkan devices (%s)" % (devs,))
            continue
        dev_id, dev_name = None, None
        for d, n in vulkan.items():
            if "5700 XT" in n:
                dev_id, dev_name = d, n
                break
        if dev_id is None:
            log("  candidate rejected: no Vulkan "
                "device name contains \"5700 XT\" in "
                "%s" % (devs,))
            continue
        note = ("binary=%s via %s; Vulkan devices "
                "%s; device name containing \"5700 XT\" "
                "matched as %s: %s"
                % (exe, where, sorted(vulkan),
                   dev_id, dev_name))
        log("  candidate VERIFIED: %s" % note)
        return exe, dev_id, dev_name, note
    return None, None, None, (
        "no llama-cli candidate verified; searched: "
        "%s" % "; ".join(searched))


def extract_continuation(out, prompt):
    """The generated continuation from one
    llama-cli run's combined output: the text
    after the LAST occurrence of the echoed
    prompt, with llama-cli's own status / timing
    lines cut. Empty when the prompt is not found
    (the prompt check then fails closed)."""
    if not out:
        return ""
    idx = out.rfind(prompt)
    if idx < 0:
        return ""
    text = out[idx + len(prompt):]
    cut = len(text)
    for marker in ("\nllama_perf", "llama_perf:",
                   "\nllama_print_timings",
                   "\n> Exiting", "\nmain: "):
        pos = text.find(marker)
        if 0 <= pos < cut:
            cut = pos
    return text[:cut].strip()


def grade_model(exe, flags, dev_id, label, model_path):
    """Grade one model on the fixed battery.
    Returns a record dict; score is None if the
    model could not be graded at all (every run
    errored), else prompts_passed / total."""
    f_model, f_dev, f_prompt, f_n, f_temp, f_seed, \
        f_ctx, f_ngl, f_single = flags
    record = {"label": label, "model": str(model_path),
              "prompts": [], "passed": 0,
              "total": len(BATTERY), "score": None,
              "error": None}
    for pi, (prompt, expects) in enumerate(BATTERY):
        if deadline_hit():
            record["error"] = (
                "soft deadline hit during grading "
                "of %s at prompt %d/%d"
                % (label, pi + 1, len(BATTERY)))
            log("  grade %s: %s"
                % (label, record["error"]))
            return record
        args = [f_model, str(model_path),
                f_dev, dev_id,
                f_prompt, prompt,
                f_n, str(N_PREDICT),
                f_temp, "0",
                f_seed, str(SEED)]
        if f_ctx is not None:
            args += [f_ctx, str(CTX_SIZE)]
        if f_ngl is not None:
            args += [f_ngl, "99"]
        if f_single is not None:
            args += [f_single]
        runs = []
        for run_no in (1, 2):
            rc, out = run_capture(
                exe, args, GEN_TIMEOUT_S,
                cwd=exe.parent)
            cont = extract_continuation(out, prompt) \
                if rc == 0 else ""
            runs.append({"rc": rc,
                         "continuation": cont[:400]})
            log("  grade %s prompt %d/%d run %d: "
                "rc=%s, continuation %r"
                % (label, pi + 1, len(BATTERY), run_no,
                   rc, cont[:120]))
        conts = [r["continuation"] for r in runs]
        chk_nonempty = bool(conts[0]) and bool(conts[1])
        chk_deterministic = conts[0] == conts[1] \
            and runs[0]["rc"] == 0 and runs[1]["rc"] == 0
        low = conts[0].lower()
        chk_expect = any(e.lower() in low
                         for e in expects)
        passed = chk_nonempty and chk_deterministic \
            and chk_expect
        record["prompts"].append({
            "prompt": prompt, "expect_any": expects,
            "runs": runs,
            "checks": {"non_empty": chk_nonempty,
                       "deterministic": chk_deterministic,
                       "expected_substring": chk_expect},
            "passed": passed})
        if passed:
            record["passed"] += 1
        progress(6, TOTAL_STAGES,
                 "graded-%s-%d/%d"
                 % (label, pi + 1, len(BATTERY)))
    record["score"] = record["passed"] / float(
        len(BATTERY))
    return record


# ---------------- main ----------------

def main():
    summary = {
        "item": "E8",
        "status": "not-run",
        "verdict": None,
        "ship": None,
        "catalog_entry": None,
        "catalog_candidate": None,
        "lm_gate": None,
        "gpu_state_start": GPU_STATE_START,
        "gpu_state_end": GPU_UNAVAILABLE_EARLY,
        "env": None,
        "inventory": None,
        "pair": None,
        "pair_evidence": None,
        "blend": None,
        "grading_binary": None,
        "grading_device": None,
        "grades": None,
        "scores": None,
        "run_dir": str(RUN_DIR),
        "elapsed_s": None,
    }
    try:
        log("=== MODEL BLENDER (E8): model-soup "
            "weight averaging of two compatible "
            "fine-tunes, blended on the 5700 XT, "
            "graded against both parents ===")
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        adapters = registry_display_adapters()
        cim_lines, cim_detail = driver_via_cim()
        summary["env"] = print_env_header(
            adapters, cim_lines, cim_detail)
        progress(1, TOTAL_STAGES, "env-header")

        # --- LM Studio gate (fail-closed) ---
        lm_status, lm_detail = lm_loaded_models()
        summary["lm_gate"] = "%s: %s" % (lm_status,
                                         lm_detail)
        log("  LM Studio gate: %s (%s)"
            % (lm_status, lm_detail))
        if lm_status == "loaded":
            summary["status"] = "walled"
            summary["verdict"] = (
                "walled: LM Studio has a loaded model "
                "%s -- the PC is busy; this job does "
                "not compete (gate is read-only; LM "
                "Studio state untouched)."
                % (lm_detail,))
            log(summary["verdict"])
            return summary
        if lm_status == "indeterminate":
            summary["status"] = "walled"
            summary["verdict"] = (
                "walled: LM Studio gate indeterminate "
                "-- state could not be established: "
                "%s" % (lm_detail,))
            log(summary["verdict"])
            return summary
        progress(2, TOTAL_STAGES, "lm-gate-clear")

        summary["gpu_state_start"] = log_gpu_state(
            "start")

        # --- Stage 1+2: inventory + pair selection ---
        inventory, searched = inventory_ggufs()
        summary["inventory"] = {
            "roots": searched,
            "count": len(inventory),
            "files": inventory}
        log("  inventoried %d GGUF(s) under %d root(s)"
            % (len(inventory), len(searched)))
        progress(3, TOTAL_STAGES,
                 "inventory-%d" % len(inventory))
        pair, pair_evidence = select_pair(inventory)
        summary["pair_evidence"] = _jsonable(
            pair_evidence)
        if pair is None:
            summary["status"] = "walled"
            summary["verdict"] = (
                "walled: no compatible pair on disk "
                "-- no two on-disk GGUFs passed every "
                "compatibility check (same arch, "
                "identical tensor directory, same "
                "vocab, supported dtypes, distinct "
                "files, within the size cap). The "
                "blend was never forced; the full "
                "inventory, exclusions, groups, and "
                "rejected pairs are the evidence in "
                "RESULT_JSON (inventory / "
                "pair_evidence).")
            log(summary["verdict"])
            return summary
        entry_a, info_a, entry_b, info_b, compat = pair
        summary["pair"] = {
            "parent_a": {"path": entry_a["path"],
                         "bytes": entry_a["bytes"],
                         "arch": info_a["arch"],
                         "tensors": info_a[
                             "tensor_count"]},
            "parent_b": {"path": entry_b["path"],
                         "bytes": entry_b["bytes"],
                         "arch": info_b["arch"],
                         "tensors": info_b[
                             "tensor_count"]},
            "signature": signature_hash(
                signature_of(info_a)),
            "compatibility": _jsonable(compat)}
        progress(4, TOTAL_STAGES, "pair-selected")

        # --- Stage 3: blend child on the 5700 XT ---
        venv_py = TEST_VENV / "Scripts" / "python.exe"
        if not venv_py.is_file():
            summary["status"] = "walled"
            summary["verdict"] = (
                "walled: the gfx1010 venv python is "
                "missing at %s; the blend child "
                "cannot run and no other venv is "
                "substituted silently." % venv_py)
            log(summary["verdict"])
            return summary
        child_path = RUN_DIR / "blend_child.py"
        child_path.write_text(CHILD_CODE,
                              encoding="utf-8")
        out_names = {}
        for alpha in ALPHAS_ALL:
            out_names["%.2f" % alpha] = (
                "blend-alpha%s.gguf" % ("%.2f" % alpha))
        spec = {
            "run_dir": str(RUN_DIR),
            "parent_a": entry_a["path"],
            "parent_b": entry_b["path"],
            "data_start_a": info_a["data_start"],
            "data_start_b": info_b["data_start"],
            "alphas": ALPHAS_ALL,
            "outputs": out_names,
            "tensors": [
                {"name": t["name"], "dims": t["dims"],
                 "type": t["type"],
                 "offset": t["offset"],
                 "nbytes": tensor_nbytes(t)}
                for t in info_a["tensors"]],
        }
        spec_path = RUN_DIR / "blend_spec.json"
        spec_path.write_text(json.dumps(spec, indent=1),
                             encoding="utf-8")
        log("  blend child: %s (spec %s, %d tensors)"
            % (child_path, spec_path,
               len(spec["tensors"])))
        rc, child_out = run_capture(
            venv_py, [child_path, spec_path],
            CHILD_TIMEOUT_S, cwd=RUN_DIR)
        for ln in (child_out or "").splitlines():
            log("  child: %s" % ln.rstrip())
        log("  blend child rc=%s" % rc)
        child_result = None
        cr_path = RUN_DIR / "child_result.json"
        for ln in (child_out or "").splitlines():
            if ln.startswith("CHILD_RESULT_JSON "):
                try:
                    child_result = json.loads(
                        ln[len("CHILD_RESULT_JSON "):])
                except Exception:
                    child_result = None
        if child_result is None and cr_path.is_file():
            try:
                child_result = json.loads(
                    cr_path.read_text(encoding="utf-8"))
            except Exception:
                child_result = None
        summary["blend"] = {"child_rc": rc,
                            "child": child_result}
        if rc != 0 or not child_result \
                or child_result.get("status") != "ok":
            summary["status"] = "walled"
            summary["verdict"] = (
                "walled: the blend child did not "
                "complete (rc=%s, child status=%s, "
                "error=%s). No grading was attempted "
                "on a partial blend."
                % (rc,
                   child_result.get("status")
                   if child_result else None,
                   child_result.get("error")
                   if child_result else
                   "no child result parsed"))
            log(summary["verdict"])
            return summary
        progress(5, TOTAL_STAGES, "blend-complete")

        # --- Stage 4: verify the blended GGUFs ---
        blend_paths = {}
        verify = {}
        verify_ok = True
        for alpha in ALPHAS_ALL:
            key = "%.2f" % alpha
            p = RUN_DIR / out_names[key]
            blend_paths[key] = p
            rec = {"path": str(p),
                   "bytes": file_size_or_none(p)}
            try:
                vinfo = parse_gguf(p)
                same_dir = signature_of(vinfo) \
                    == signature_of(info_a)
                same_size = rec["bytes"] \
                    == entry_a["bytes"]
                rec["parse_ok"] = True
                rec["directory_matches_parents"] = \
                    same_dir
                rec["size_matches_parent_a"] = same_size
                if not (same_dir and same_size):
                    verify_ok = False
            except Exception as e:
                rec["parse_ok"] = False
                rec["error"] = "%r" % (e,)
                verify_ok = False
            verify[key] = rec
            log("  blend verify alpha %s: %s"
                % (key, rec))
        summary["blend"]["verification"] = verify
        manifest = {
            "item": "E8",
            "parents": summary["pair"],
            "alphas": ALPHAS_ALL,
            "alpha_convention": "blend = (1-alpha) * "
            "parent A + alpha * parent B",
            "child": child_result,
            "verification": verify,
            "battery": [{"prompt": p, "expect_any": e}
                        for p, e in BATTERY],
        }
        try:
            (RUN_DIR / "blend-manifest.json").write_text(
                json.dumps(manifest, indent=1),
                encoding="utf-8")
        except Exception as e:
            log("  could not write blend-manifest.json: "
                "%r" % (e,))
        if not verify_ok:
            summary["status"] = "walled"
            summary["verdict"] = (
                "walled: a blended GGUF failed "
                "verification (re-parse / tensor "
                "directory / file size vs parent A; "
                "see blend.verification). No grading "
                "was attempted on an unverified "
                "blend.")
            log(summary["verdict"])
            return summary
        progress(6, TOTAL_STAGES, "blend-verified")

        # --- Stage 5: grading ---
        searched_cli = []
        exe, dev_id, dev_name, note = \
            discover_grading_cli(searched_cli)
        summary["grading_binary"] = (
            "%s (%s)" % (exe, note) if exe else None)
        summary["grading_device"] = (
            "%s: %s" % (dev_id, dev_name)
            if dev_id else None)
        if exe is None:
            summary["status"] = "walled"
            summary["verdict"] = (
                "walled: the blends were built and "
                "verified on the 5700 XT, but grading "
                "is not-run: %s. The graded comparison "
                "is the deliverable, so no verdict "
                "beyond walled is claimed; the blends "
                "remain in the run folder, ungraded, "
                "recorded here." % note)
            log(summary["verdict"])
            return summary
        help_text = fetch_help(exe)
        if not help_text:
            summary["status"] = "walled"
            summary["verdict"] = (
                "walled: grading is not-run: %s "
                "--help produced no usable help text; "
                "flags cannot be verified, failing "
                "closed." % exe)
            log(summary["verdict"])
            return summary
        f_model = pick_flag(help_text,
                            ["--model", "-m"], "model")
        f_dev = pick_flag(help_text,
                          ["--device", "-dev"], "device")
        f_prompt = pick_flag(help_text,
                             ["--prompt", "-p"], "prompt")
        f_n = pick_flag(help_text,
                        ["-n", "--n-predict"], "n-predict")
        f_temp = pick_flag(help_text,
                           ["--temp", "--temperature"],
                           "temperature")
        f_seed = pick_flag(help_text, ["--seed"],
                           "seed")
        f_ctx = pick_flag(help_text,
                          ["--ctx-size", "-c"], "ctx size")
        f_ngl = pick_flag(help_text,
                          ["--n-gpu-layers", "-ngl",
                           "--gpu-layers"], "gpu layers")
        f_single = pick_flag(
            help_text,
            ["--single-turn", "-st",
             "--no-conversation", "-no-cnv",
             "--no-cnv"],
            "single-turn / no-conversation")
        missing = [name for name, f in (
            ("model", f_model), ("device", f_dev),
            ("prompt", f_prompt),
            ("n-predict", f_n), ("temperature", f_temp),
            ("seed", f_seed),
            ("single-turn", f_single)) if f is None]
        if missing:
            summary["status"] = "walled"
            summary["verdict"] = (
                "walled: grading is not-run: required "
                "llama-cli flag(s) not verified in "
                "%s --help: %s. Flags are never "
                "guessed." % (exe.name,
                              ", ".join(missing)))
            log(summary["verdict"])
            return summary
        flags = (f_model, f_dev, f_prompt, f_n,
                 f_temp, f_seed, f_ctx, f_ngl, f_single)
        grades = {}
        grades["parent_a"] = grade_model(
            exe, flags, dev_id, "parent_a",
            entry_a["path"])
        grades["parent_b"] = grade_model(
            exe, flags, dev_id, "parent_b",
            entry_b["path"])
        grades["blend_0.50"] = grade_model(
            exe, flags, dev_id, "blend_0.50",
            blend_paths["0.50"])
        for alpha in ALPHAS_EXTRA:
            key = "%.2f" % alpha
            label = "blend_%s" % key
            if deadline_hit():
                grades[label] = {
                    "label": label,
                    "model": str(blend_paths[key]),
                    "score": None,
                    "error": "not-run: soft deadline "
                    "reached before the extra-alpha "
                    "grading could start (the headline "
                    "comparison was graded first, by "
                    "design)"}
                continue
            grades[label] = grade_model(
                exe, flags, dev_id, label,
                blend_paths[key])
        summary["grades"] = grades
        scores = {k: (v.get("score")
                      if isinstance(v, dict) else None)
                  for k, v in grades.items()}
        summary["scores"] = scores
        progress(7, TOTAL_STAGES, "grading-complete")

        # --- Verdict (categories stated in header) ---
        sa = scores.get("parent_a")
        sb = scores.get("parent_b")
        sblend = scores.get("blend_0.50")
        if sa is None or sb is None or sblend is None:
            summary["status"] = "walled"
            summary["verdict"] = (
                "walled: grading did not produce a "
                "score for every headline model "
                "(parent A=%s, parent B=%s, blend "
                "0.50=%s; see grades for the per-model "
                "errors). No comparative verdict is "
                "claimed on partial grading."
                % (sa, sb, sblend))
            log(summary["verdict"])
            return summary
        summary["status"] = "ok"
        if sblend >= sa and sblend >= sb:
            category = "blend >= both parents"
        elif sblend < sa and sblend < sb:
            category = "blend below both"
        else:
            category = "blend between parents"
        summary["verdict"] = (
            "%s: battery scores (prompts passed / "
            "%d) -- parent A %s: %.3f (%s/%d), "
            "parent B %s: %.3f (%s/%d), blend "
            "alpha 0.50: %.3f (%s/%d). Extra "
            "candidates: alpha 0.25 score %s, alpha "
            "0.75 score %s (recorded, not the "
            "verdict). Blend computed on the 5700 XT "
            "(%s, %s) via the gfx1010 venv child; "
            "graded via %s on %s."
            % (category, len(BATTERY),
               entry_a["name"], sa,
               grades["parent_a"]["passed"],
               len(BATTERY),
               entry_b["name"], sb,
               grades["parent_b"]["passed"],
               len(BATTERY), sblend,
               grades["blend_0.50"]["passed"],
               len(BATTERY),
               scores.get("blend_0.25"),
               scores.get("blend_0.75"),
               child_result.get("device_name"),
               child_result.get("arch"),
               exe, summary["grading_device"]))
        log(summary["verdict"])
        progress(8, TOTAL_STAGES, "verdict")
        return summary
    except Exception as e:
        summary["status"] = "blocked"
        summary["verdict"] = (
            "walled: parent crashed: %r" % (e,))
        log(summary["verdict"])
        return summary


if __name__ == "__main__":
    _summary = None
    try:
        _summary = main()
    except Exception as _e:
        _summary = {
            "item": "E8", "status": "blocked",
            "ship": None, "catalog_entry": None,
            "catalog_candidate": None,
            "gpu_state_start": GPU_STATE_START,
            "gpu_state_end": GPU_UNAVAILABLE_EARLY,
            "verdict": ("walled: parent crashed "
                        "outside main(): %r" % (_e,)),
            "run_dir": str(RUN_DIR)}
        log(_summary["verdict"])
    if _summary is not None:
        if deadline_hit():
            _summary["gpu_state_end"] = (
                "unavailable: soft deadline reached "
                "before the end GPU clock/power state "
                "could be sampled")
        else:
            try:
                _summary["gpu_state_end"] = \
                    log_gpu_state("end")
            except Exception as _e:
                _summary["gpu_state_end"] = (
                    "unavailable: end GPU clock/power "
                    "sampling failed: %r" % (_e,))
        _summary["elapsed_s"] = round(
            time.time() - START, 1)
        try:
            RUN_DIR.mkdir(parents=True, exist_ok=True)
            with open(RUN_DIR / "result.json", "w",
                      encoding="utf-8") as _f:
                json.dump(_summary, _f, indent=1)
        except Exception as _e:
            log("  could not write result.json: %r"
                % (_e,))
        emit_result(_summary)
    sys.exit(0)
