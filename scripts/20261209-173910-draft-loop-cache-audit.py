# draft-loop-cache-audit.py
#
# Joe Link job: DRAFT-LOOP CACHE AUDIT for the RX
# 5700 XT rolling queue, PANEL TEST item P3.
#
# Why this item exists: item 10c (self-driven draft
# loop, job 20261209-152025) proved token-level
# speculative acceptance works (28-47%) but the loop
# ran about 6.6x SLOWER than baseline, because every
# round appeared to re-evaluate the full context on
# both llama-servers via stateless HTTP /completion
# calls (draft about 13-17 s + verify about 13-20 s
# per 128 tokens). Item 10c's request shape was:
# prompt as a TOKEN ID array, "cache_prompt": False
# sent explicitly, NO id_slot, n_probs set. P3 asks
# whether that full re-evaluation was a prompt-CACHE
# MISS caused by the request shape, rather than an
# inherent limit of the HTTP / llama-server route.
#
# THIS IS AN AUDIT ONLY. Report-only. No loop is
# rebuilt, no speedup is claimed or measured, and no
# tok/s figure in this job is a performance claim.
# The only question answered is whether prompt
# caching / prefix reuse demonstrably happens on
# each server, and under which request shape.
#
# SERVERS (the proven routes from item 10c, reused
# unchanged in discipline):
#   DRAFT server : Qwen3.5-4B-UD-Q4_K_XL on the RX
#                  5700 XT, via the fork llama-server
#                  Vulkan route proven by item 5
#                  (5700 XT matched BY NAME, Vulkan),
#                  port 18174.
#   TARGET server: Qwen3.8-27B IQ4_XS on the RX 9070
#                  XT, via OUR from-source
#                  llama-server.exe (D:\YourProject\
#                  llama-cpp-build\build-rocm-hip-
#                  fwd1\bin) launched only under
#                  item 10's ROCm SDK verify env
#                  (never bare), 9070 XT matched BY
#                  NAME, port 18175.
#
# AUDIT TESTS, run independently on EACH server.
# Every call's RAW timings dict is recorded verbatim
# in RESULT_JSON; the cache figure is extracted from
# whichever of these fields the server actually
# returns: cache_n, prompt_n_cached, cached_n,
# prompt_cached_n, n_cached (first present wins;
# the field NAME found is recorded per call, and a
# server that never returns any such field is
# recorded as field-absent, which is itself
# evidence). prompt_n is read from timings
# ("prompt_n", falling back to "prompt_n_processed"
# / top-level fields) and recorded per call.
#   (a) REPEAT, 10c SHAPE: the SAME prompt sent
#       twice via /completion in item 10c's exact
#       request shape (prompt = token ID array,
#       cache_prompt False, no id_slot, greedy,
#       small n_predict). A second call with
#       cache_n > 0 proves cache hits occur even
#       under the shape item 10c used.
#   (b) CACHE_PROMPT TRUE: the same prompt sent
#       twice with "cache_prompt": true added (all
#       else identical). Records whether the field
#       is accepted (HTTP 200 vs error), ignored, or
#       changes cache_n versus test (a).
#   (c) ID_SLOT PINNING + PREFIX EXTENSION: a call
#       with an explicit id_slot, then a follow-up
#       with the SAME id_slot and an EXTENDED prompt
#       (original token ids followed by the token
#       ids of a continuation -- concatenated as ID
#       lists, so the follow-up's prefix is EXACTLY
#       the first call's prompt by construction).
#       A large cache_n on the extension call proves
#       prefix reuse on the pinned slot. Both calls
#       also carry cache_prompt true (pinning and
#       caching are used together in practice; this
#       is a stated judgment call for the reviewers:
#       test (c) measures the COMBINED pinned-slot
#       shape, and test (b) already isolates
#       cache_prompt alone).
#   (d) TOKEN-ID ARRAY CONFIRMATION: the prompt is
#       also sent as a plain TEXT string (greedy,
#       cache_prompt False, no id_slot) and compared
#       against test (a)'s first token-array call:
#       same prompt_n and same generated content
#       prove the token-array form is accepted and
#       behaves identically to the text form.
#   Plus a read-only server-info probe per server:
#   GET /props and GET /slots outcomes are recorded
#   verbatim (status + a bounded key summary) as
#   evidence of what the server exposes about slots
#   / caching. A failed probe is recorded, never
#   fatal.
#
# VERDICT CATEGORIES -- STATED HERE, BEFORE ANY
# MEASUREMENT, and applied mechanically:
#   CACHE WORKS: cache hits (cache_n > 0) proven on
#     BOTH servers under the 10c-style request shape
#     (test (a) second call) -- meaning item 10c's
#     re-evaluation was NOT a request-shape cache
#     problem on this evidence (the cache was
#     already working in that shape).
#   CACHE PARTIAL: hits proven on ONE server only,
#     OR on a server only with cache_prompt true
#     and/or id_slot pinning added (tests (b)/(c))
#     but not under the 10c shape -- the verdict
#     names which server(s) and which shape(s) hit.
#     Meaning: item 10c's re-evaluation WAS (at
#     least partly) a request-shape problem.
#   CACHE ABSENT: no cache_n > 0 on either server
#     under ANY tested shape (including the case
#     where no cache field is ever returned) --
#     the re-evaluation is inherent to this
#     server/API route as tested.
#   If either server cannot be started, fails its
#   device evidence, or a test series cannot
#   complete, the verdict is NOT-RUN / INCOMPLETE
#   with the reason recorded and NO cache verdict
#   is claimed. Per-server, per-test evidence is
#   reported either way; no speedup claims, ever.
#
# SERVER LIFECYCLE (item 5 / 10c precedent, applied
# to BOTH servers): each server is THIS script's
# own Popen child ONLY, started in its own process
# group (Windows) with stdin DEVNULL, output to its
# own log inside this job's run folder. Stop runs
# in a finally block on EVERY exit path, per
# server, through its own handle only: graceful
# signal (CTRL_BREAK_EVENT to its own group on
# Windows, terminate() on POSIX) -> terminate() ->
# kill() as documented last resort, each step waited
# bounded; then the server's port must prove closed
# (connection refused) before a clean stop is
# claimed. No process enumeration, no taskkill, no
# kill-by-name, ever. Ports 18174 / 18175 are
# refused if already occupied before start --
# whatever is listening there is never touched.
# All OTHER child processes (binary --help /
# --list-devices probes, smi tools, torch probes)
# run via subprocess.run only, argv form, stdin
# DEVNULL, bounded timeouts.
#
# GATES / HOUSE RULES: LM Studio gate FAIL-CLOSED
# (item 3b's fixed version: clear only on a
# well-formed 200 with no loaded model, or a
# definitive connection-refused on 127.0.0.1:1298;
# loaded or indeterminate aborts; read-only GET,
# LM Studio is never touched beyond it). Devices by
# name only, indexes never assumed; per-server
# device evidence follows item 2's three-rule
# standard (banner names expected card -> trusted;
# names a wrong known card -> discarded; no banner
# -> trusted only via the by-name pin on the real
# command line). Flag spellings verified from each
# binary's own --help with token-boundary matching;
# unverifiable core flags fail closed. Environment
# header + GPU clock/power attempts at start and
# end (unavailable logged as an explicit string,
# never a bare None in RESULT_JSON). PROGRESS
# lines throughout. RESULT_JSON on every exit path.
# Soft deadline 5400 s under the 7200 s agent hard
# cap, re-checked between test series. All HTTP is
# localhost only, per-request timeouts bounded.
# Writes ONLY inside this job's own run folder.
# No downloads. No ship, no catalog (both None).
# Stdlib only. ASCII only.
import json
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

START = time.time()

# ---------------- constants ----------------

N_PREDICT = 8
CTX_SIZE = 4096
ID_SLOT = 0

HOST = "127.0.0.1"
DRAFT_PORT = 18174
TARGET_PORT = 18175
DRAFT_BASE = "http://%s:%d" % (HOST, DRAFT_PORT)
TARGET_BASE = "http://%s:%d" % (HOST, TARGET_PORT)
LM_BASE = "http://127.0.0.1:1298"

# Target: our from-source binaries (item 10).
BUILD_OURS = Path(
    r"D:\YourProject\llama-cpp-build"
    r"\build-rocm-hip-fwd1\bin")
TARGET_SERVER_EXE = BUILD_OURS / "llama-server.exe"
TARGET_PREFERRED = Path(
    r"C:\Users\coryo\.cache\huggingface\hub"
    r"\models--unsloth--Qwen3.8-27B-GGUF\snapshots"
    r"\4ca720788d1e01f1bff70c033e0d0028fd02e502"
    r"\Qwen3.8-27B-UD-IQ4_XS.gguf")
TARGET_SNAPSHOTS = Path(
    r"C:\Users\coryo\.cache\huggingface\hub"
    r"\models--unsloth--Qwen3.8-27B-GGUF\snapshots")
TARGET_NAME = "Qwen3.8-27B-UD-IQ4_XS.gguf"
TARGET_FALLBACK = Path(
    r"C:\Users\coryo\.lmstudio\models\unsloth"
    r"\Qwen3.8-27B-GGUF\Qwen3.8-27B-UD-Q4_K_M.gguf")

# Draft: discovered at runtime by bounded search of
# the snapshots dir -- the snapshot hash is NEVER
# hardcoded (item 5's path carried one; item 10c
# re-derives it every run, and so does this audit).
DRAFT_SNAPSHOTS = Path(
    r"C:\Users\coryo\.cache\huggingface\hub"
    r"\models--unsloth--Qwen3.5-4B-MTP-GGUF"
    r"\snapshots")
DRAFT_NAME = "Qwen3.5-4B-UD-Q4_K_XL.gguf"
DRAFT_SIZE_MIN = 2000000000
DRAFT_SIZE_MAX = 4000000000
MAX_SNAPSHOT_DIRS = 8

# Draft server: item 5's Vulkan fork route.
FORK = Path(r"D:\YourProject\moe-arm2\fork")
ALT_TREE = Path(r"D:\YourProject\moe-arm2"
                r"\vulkan-official\b12843")

RUN_DIR = FORK.parent / (
    "run-draft-loop-cache-audit-"
    + time.strftime("%Y%m%d-%H%M%S"))
RESULT_FILE = RUN_DIR / "result.json"

SOFT_DEADLINE_S = 5400
PROBE_TIMEOUT_S = 60
HEALTH_DEADLINE_S = 300
HEALTH_POLL_S = 2
TOKENIZE_TIMEOUT_S = 30
DRAFT_REQ_TIMEOUT_S = 300
TARGET_REQ_TIMEOUT_S = 600
INFO_REQ_TIMEOUT_S = 30
GRACEFUL_WAIT_S = 20
TERMINATE_WAIT_S = 10
KILL_WAIT_S = 10
PORT_CLOSE_WAIT_S = 15
GPU_STATE_BUDGET_S = 120
GPU_STATE_CMD_TIMEOUT_S = 60

KNOWN_CARD_NEEDLES = ("9070", "5700")

# Cache figure field names, in preference order.
# The first one PRESENT in a call's timings dict is
# that call's cache figure; the name found is
# recorded per call. Absence of all of them is
# recorded as field-absent evidence.
CACHE_FIELD_NAMES = ("cache_n", "prompt_n_cached",
                     "cached_n", "prompt_cached_n",
                     "n_cached")
PROMPT_FIELD_NAMES = ("prompt_n", "prompt_n_processed",
                      "prompt_n_eval")

# ROCm SDK discovery (item 10's approach, copied
# from item 10c): candidate venvs whose
# site-packages may carry the _rocm_sdk_* trees.
SDK_BASE = Path(
    r"D:\YourProject\gpu-driver-research\windows")
CANDIDATE_VENVS = [
    SDK_BASE / "venv-rocm10",
    SDK_BASE / "gfx1010-test" / "venv-gfx1010",
    SDK_BASE / "igpu-test" / "venv-igpu",
]
SDK_TREES = ["_rocm_sdk_devel", "_rocm_sdk_libraries",
             "_rocm_sdk_libraries_custom",
             "_rocm_sdk_core"]
SMI_ROOTS = (
    r"D:\YourProject\gpu-driver-research\windows"
    r"\gfx1010-test\venv-gfx1010",
    r"D:\YourProject\gpu-driver-research\windows"
    r"\venv-rocm10",
)

# The audit prompt: item 10c's "code" prompt,
# verbatim, so prompt sizes are comparable with the
# 10c evidence. The continuation extends it for the
# test (c) prefix-extension call.
AUDIT_PROMPT_TEXT = (
    "Write a Python function that computes the nth "
    "Fibonacci number iteratively, then explain its "
    "time and space complexity step by step:")
AUDIT_CONTINUATION_TEXT = (
    " Also give a short worked example for n = 10 "
    "and state the final result.")

TOTAL_STEPS = 12
STEP = [0]

# The ROCm verify env, built once before the target
# binary is launched in any form and passed to every
# child of that binary. VERIFY_ENV stays None until
# built; the target binary is NEVER launched bare.
VERIFY_ENV = [None]
VERIFY_ENV_INFO = [None]


def log(msg):
    print(msg, flush=True)


def progress(label, value):
    STEP[0] += 1
    print("PROGRESS label=%s done=%d total=%d value=%s"
          % (label, STEP[0], TOTAL_STEPS, value),
          flush=True)


def progress_at(label, done, total, value):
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


# ---------------- LM Studio gate ----------------
# Item 3b's fixed fail-closed gate (also in items 5
# and 10c): clear ONLY on a well-formed 200 listing
# no loaded model OR a definitive connection-refused
# on 127.0.0.1:1298 (LM Studio serves its API from
# that exact loopback port, so a refusal means
# nothing is listening there and no model can be
# loaded). Anything else is indeterminate and the
# caller MUST abort. Read-only.

def lm_loaded_models():
    import errno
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


# ---------------- subprocess helpers ----------------

def run_capture(exe, args, timeout_s, cwd=None,
                env=None):
    """Run one short-lived child this script spawned
    and capture combined output. Used ONLY for probes
    (--help, --list-devices, smi tools) -- never for
    the servers (they are Popen children, see
    ServerHandle). subprocess.run's timeout kills
    only that child. stdin is DEVNULL for every
    child."""
    try:
        p = subprocess.run([str(exe)] + args,
                           capture_output=True, text=True,
                           stdin=subprocess.DEVNULL,
                           timeout=timeout_s,
                           cwd=str(cwd) if cwd else None,
                           env=env)
        return p.returncode, (p.stdout or "") \
            + (p.stderr or "")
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


def run_our(exe, args, timeout_s):
    """run_capture for OUR ROCm binary: always under
    the constructed SDK verify env, cwd = the binary's
    own bin dir (sibling DLLs). Callers must have built
    VERIFY_ENV first; if it is None this fails closed
    instead of launching bare."""
    if VERIFY_ENV[0] is None:
        return None, ("ERROR: ROCm verify env not "
                      "constructed; refusing to launch "
                      "%s bare" % exe)
    return run_capture(exe, args, timeout_s,
                       cwd=exe.parent, env=VERIFY_ENV[0])


def flag_in_help(help_text, spelling):
    """True if `spelling` appears as a standalone
    token (token-boundary match), so '-m' does not
    match inside '--model'. Also used for values."""
    pat = r"(?<![\w-])" + re.escape(spelling) + r"(?![\w-])"
    return re.search(pat, help_text) is not None


def pick_flag(help_text, candidates, what):
    """First candidate spelling verified in the help
    text, or None (caller fails closed)."""
    for cand in candidates:
        if flag_in_help(help_text, cand):
            log("  flag verified: %s -> %s" % (what, cand))
            return cand
    log("  flag NOT verified for %s (tried %s)"
        % (what, ", ".join(candidates)))
    return None


def fetch_help(exe, runner):
    rc, out = runner(exe, ["--help"], PROBE_TIMEOUT_S)
    log("--- %s --help rc=%s (%d chars)"
        % (exe.name, rc, len(out)))
    if rc is None:
        log("  %s --help failed/timed out; treating "
            "as no help text" % exe.name)
        return ""
    return out


def list_devices(exe, runner):
    """Parse the binary's --list-devices into
    {device_id_token: name}, matched BY NAME by the
    caller; indexes are never assumed."""
    rc, out = runner(exe, ["--list-devices"],
                     PROBE_TIMEOUT_S)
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


# ---------------- ROCm SDK verify env ----------------
# Item 10's build_verify_env approach, as replicated
# in item 10c: discover _rocm_sdk_* trees in the
# candidate venvs' site-packages, prepend (build bin
# dir, each root's bin and lib/llvm/bin, and the bin
# and lib/llvm/bin of every sibling _rocm_sdk_* tree)
# to PATH, set HIP_PATH / ROCM_PATH to the primary
# root (the _rocm_sdk_devel tree when present). No
# SDK tree found = fail closed: our binaries are
# never launched in a bare environment (item 10
# attempt 12 hung without it).

def discover_site_packages():
    found = []
    seen = set()

    def _add(sp):
        key = str(sp).lower()
        if key in seen:
            return
        seen.add(key)
        found.append(Path(sp))

    for v in CANDIDATE_VENVS:
        _add(v / "Lib" / "site-packages")
    for root in (SDK_BASE, Path(r"D:\YourProject")):
        if not root.is_dir():
            continue
        try:
            hits = list(root.glob("venv-rocm10")) \
                + list(root.glob("*/venv-rocm10"))
        except Exception as e:
            log("  venv glob in %s failed: %r" % (root, e))
            continue
        for h in hits:
            _add(h / "Lib" / "site-packages")
    return found


def discover_sdk_roots():
    roots = []
    seen = set()
    scanned = []
    for sp in discover_site_packages():
        scanned.append(str(sp))
        if not sp.is_dir():
            continue
        trees = []
        for name in SDK_TREES:
            if (sp / name).is_dir():
                trees.append(sp / name)
        try:
            for child in sorted(sp.iterdir()):
                if child.is_dir() \
                        and child.name.startswith(
                            "_rocm_sdk") \
                        and child not in trees:
                    trees.append(child)
        except Exception as e:
            log("  site-packages scan of %s failed: %r"
                % (sp, e))
        for t in trees:
            key = str(t).lower()
            if key not in seen:
                seen.add(key)
                roots.append(str(t))
    return roots, scanned


def build_verify_env(bin_dir):
    info = {"candidates": [], "path_prepend": [],
            "sdk_roots": [], "site_packages": [],
            "hip_path_set": None, "rocm_path_set": None,
            "ok": False, "reason": None}
    roots, scanned = discover_sdk_roots()
    info["sdk_roots"] = roots
    info["site_packages"] = scanned
    log("  SDK discovery: site-packages scanned: %s"
        % (scanned,))
    log("  SDK discovery: roots found: %s" % (roots,))
    if not roots:
        info["reason"] = (
            "no _rocm_sdk_* tree found in any "
            "discovered venv-rocm10 site-packages "
            "(scanned: %s); the ROCm SDK env cannot "
            "be constructed and our binaries cannot "
            "launch without it (item 10 attempt 12)"
            % (scanned,))
        log("  verify env FAILED: %s" % info["reason"])
        return None, info
    primary = roots[0]
    for r in roots:
        if Path(r).name == "_rocm_sdk_devel":
            primary = r
            break
    ordered = [primary] + [r for r in roots
                           if r != primary]
    candidates = []
    seen = set()

    def _add(path, origin):
        if path is None:
            return
        text = str(path)
        key = text.lower()
        if key in seen:
            return
        seen.add(key)
        candidates.append((text, origin))

    _add(bin_dir, "build-bin-dir")
    for root in ordered:
        rpath = Path(root)
        _add(rpath / "bin", "sdk-root-bin")
        _add(rpath / "lib" / "llvm" / "bin",
             "sdk-root-llvm-bin")
        for tree in SDK_TREES:
            sibling = rpath.parent / tree
            _add(sibling / "bin",
                 "sdk-sibling-bin:" + tree)
            _add(sibling / "lib" / "llvm" / "bin",
                 "sdk-sibling-llvm-bin:" + tree)
    prepend = []
    for text, origin in candidates:
        present = Path(text).is_dir()
        info["candidates"].append(
            {"dir": text, "origin": origin,
             "present": bool(present)})
        if present:
            prepend.append(text)
    info["path_prepend"] = prepend
    env = dict(os.environ)
    old_path = env.get("PATH", "")
    env["PATH"] = ";".join(
        prepend + ([old_path] if old_path else []))
    info["hip_path_set"] = primary
    info["rocm_path_set"] = primary
    env["HIP_PATH"] = primary
    env["ROCM_PATH"] = primary
    info["ok"] = True
    log("  verify env PATH prepend (%d of %d "
        "candidates present): %s"
        % (len(prepend), len(candidates), prepend))
    log("  verify env HIP_PATH/ROCM_PATH set to: %s"
        % primary)
    return env, info


# ---------------- environment header ----------------

def registry_display_adapters():
    adapters = []
    try:
        import winreg
    except Exception as e:
        log("  registry adapters: winreg unavailable: "
            "%r" % (e,))
        return adapters
    try:
        base = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\Class"
            r"\{4d36e968-e325-11ce-bfc1-08002be10318}")
    except Exception as e:
        log("  registry adapters: class key "
            "unavailable: %r" % (e,))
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
    rc, out = run_capture(
        "powershell", ["-NoProfile", "-Command", ps],
        PROBE_TIMEOUT_S)
    body = (out or "").strip()
    if rc is None or not body or body.startswith("ERROR"):
        return [], ("unavailable (rc=%s): %s"
                    % (rc, body[:200] if body
                       else "no output"))
    return [ln.rstrip() for ln in body.splitlines()
            if ln.strip()], "ok"


def torch_probe_for(python_exe, label):
    if python_exe is None \
            or not Path(python_exe).is_file():
        return {"label": label, "python": None,
                "torch": None, "hip": None,
                "detail": "interpreter not present"}
    rc, out = run_capture(
        python_exe,
        ["-c",
         "import torch; print(torch.__version__); "
         "print(getattr(torch.version, 'hip', None)); "
         "print(torch.cuda.is_available() "
         "if hasattr(torch, 'cuda') else 'n/a')"],
        PROBE_TIMEOUT_S)
    lines = [ln.strip() for ln in (out or "").splitlines()
             if ln.strip()]
    if rc == 0 and lines:
        return {"label": label, "python": str(python_exe),
                "torch": lines[0],
                "hip": lines[1] if len(lines) > 1 else None,
                "detail": "ok (rc=0)"}
    return {"label": label, "python": str(python_exe),
            "torch": None, "hip": None,
            "detail": ("unavailable (rc=%s): %s"
                       % (rc, (out or "").strip()[:200]))}


def print_env_header(adapters, draft_path, target_path):
    log("=== ENVIRONMENT ===")
    log("  os: %s" % platform.platform())
    try:
        log("  win32_ver: %s" % (platform.win32_ver(),))
    except Exception as e:
        log("  win32_ver: unavailable: %r" % (e,))
    log("  python (this script, stdlib only): %s (%s)"
        % (sys.version.split()[0], sys.executable))
    log("  script (input file): %s (%s bytes)"
        % (os.path.abspath(__file__),
           file_size_or_none(__file__)))
    log("  HIP_PATH env (agent, pre-construction): %s"
        % os.environ.get("HIP_PATH"))
    log("  ROCM_PATH env (agent, pre-construction): %s"
        % os.environ.get("ROCM_PATH"))
    log("  hipcc on PATH (agent env): %s"
        % shutil.which("hipcc"))
    log("  target server binary: %s (present=%s, "
        "%s bytes)"
        % (TARGET_SERVER_EXE, TARGET_SERVER_EXE.is_file(),
           file_size_or_none(TARGET_SERVER_EXE)))
    log("  fork tree: %s" % FORK)
    log("  alt Vulkan tree: %s" % ALT_TREE)
    torch_probes = []
    for v in CANDIDATE_VENVS:
        py = v / "Scripts" / "python.exe"
        log("    venv: %s (present=%s)" % (v, v.is_dir()))
        probe = torch_probe_for(
            py if py.is_file() else None, str(v))
        torch_probes.append(probe)
        log("    torch probe [%s]: torch=%s hip=%s (%s)"
            % (probe["label"], probe["torch"],
               probe["hip"], probe["detail"]))
    if adapters:
        for a in adapters:
            log("  GPU (registry): %s | driver %s"
                % (a["name"], a["driver"]))
    else:
        log("  GPU (registry): no adapters read")
    cim_lines, cim_detail = driver_via_cim()
    if cim_lines:
        for ln in cim_lines:
            log("  driver (CIM): %s" % ln)
    else:
        log("  driver (CIM): %s" % cim_detail)
    log("  input draft: %s (%s bytes)"
        % (draft_path, file_size_or_none(draft_path)
           if draft_path else None))
    log("  input target: %s (%s bytes)"
        % (target_path, file_size_or_none(target_path)
           if target_path else None))
    try:
        usage = shutil.disk_usage("D:\\")
        log("  disk D:: %.1f GB free of %.1f GB"
            % (usage.free / 1e9, usage.total / 1e9))
    except Exception as e:
        log("  disk D:: unavailable: %r" % (e,))
    log("  CPU logical cores (os.cpu_count): %s"
        % os.cpu_count())
    return {"torch_probes": torch_probes,
            "cim_lines": cim_lines,
            "adapters": adapters}


# ---------------- GPU clock / power ----------------

def find_smi_exes():
    found = []
    for root in SMI_ROOTS:
        for rel in (r"Lib\site-packages\_rocm_sdk_core"
                    r"\bin\amdsmi.exe",
                    r"Lib\site-packages\_rocm_sdk_core"
                    r"\bin\rocm-smi.exe",
                    r"Scripts\amdsmi.exe",
                    r"Scripts\rocm-smi.exe"):
            p = os.path.join(root, rel)
            if os.path.exists(p):
                found.append(p)
    for v in CANDIDATE_VENVS:
        for rel in (
                r"Lib\site-packages\_rocm_sdk_core"
                r"\bin\amdsmi.exe",
                r"Lib\site-packages\_rocm_sdk_core"
                r"\bin\rocm-smi.exe",
                r"Scripts\amdsmi.exe",
                r"Scripts\rocm-smi.exe"):
            p = v / rel
            if p.is_file() and str(p) not in found:
                found.append(str(p))
    return found


def log_gpu_state(tag):
    log("--- GPU clock/power state (%s) ---" % tag)
    exes = find_smi_exes()
    if not exes:
        msg = ("unavailable: no amdsmi/rocm-smi "
               "executable found in the candidate "
               "venvs; clock + power state cannot be "
               "sampled on this run")
        log("  GPU clock/power: %s" % msg)
        return msg
    sample_start = time.time()
    captured = []
    for exe in exes:
        for sub in ("showclocks", "metric"):
            remaining = GPU_STATE_BUDGET_S - (
                time.time() - sample_start)
            if remaining < 1:
                log("  GPU clock/power: aggregate "
                    "budget %ds exhausted; remaining "
                    "samples skipped"
                    % GPU_STATE_BUDGET_S)
                return "partial (budget exhausted)"
            rc, out = run_capture(
                exe, [sub],
                int(min(GPU_STATE_CMD_TIMEOUT_S,
                        remaining)))
            body = (out or "").strip()
            log("  [%s %s rc=%s]" % (exe, sub, rc))
            if body:
                for ln in body.splitlines()[:40]:
                    log("    %s" % ln.rstrip())
                captured.append("%s %s" % (exe, sub))
    if captured:
        return "captured via " + "; ".join(captured)
    msg = ("unavailable: amdsmi/rocm-smi executables "
           "were found but produced no clock/power "
           "output")
    log("  GPU clock/power: %s" % msg)
    return msg


# ---------------- model discovery ----------------

def discover_draft_model():
    """Bounded runtime discovery of the draft GGUF:
    scan at most MAX_SNAPSHOT_DIRS snapshot dirs
    under DRAFT_SNAPSHOTS for DRAFT_NAME; the snapshot
    hash is never hardcoded. A candidate must exist
    and fall in the expected size band (the proven
    file is 2.99 GB). Returns (path_or_None, detail).
    """
    searched = []
    if not DRAFT_SNAPSHOTS.is_dir():
        return None, ("draft snapshots dir missing: %s"
                      % DRAFT_SNAPSHOTS)
    try:
        snaps = sorted(
            (p for p in DRAFT_SNAPSHOTS.iterdir()
             if p.is_dir()),
            key=lambda p: p.name)
    except Exception as e:
        return None, ("draft snapshots scan failed: %r"
                      % (e,))
    for snap in snaps[:MAX_SNAPSHOT_DIRS]:
        cand = snap / DRAFT_NAME
        searched.append(str(cand))
        if not cand.is_file():
            continue
        size = cand.stat().st_size
        log("  draft candidate: %s (%d bytes)"
            % (cand, size))
        if not (DRAFT_SIZE_MIN <= size <= DRAFT_SIZE_MAX):
            log("  draft candidate rejected: size %d "
                "outside the expected band [%d, %d]"
                % (size, DRAFT_SIZE_MIN, DRAFT_SIZE_MAX))
            continue
        return cand, ("discovered under snapshot %s; "
                      "%d bytes" % (snap.name, size))
    return None, ("draft GGUF %s not found in any of "
                  "the %d snapshot dir(s) scanned "
                  "under %s (searched: %s)"
                  % (DRAFT_NAME, len(snaps[:MAX_SNAPSHOT_DIRS]),
                     DRAFT_SNAPSHOTS, "; ".join(searched)))


def discover_target_model():
    """Target GGUF: the item-2 preferred path first,
    then a bounded snapshot scan for the same file
    name, then the LM Studio Q4_K_M fallback (existence
    only -- the same order item 10c used)."""
    if TARGET_PREFERRED.is_file():
        return TARGET_PREFERRED, "preferred IQ4_XS path"
    if TARGET_SNAPSHOTS.is_dir():
        try:
            snaps = sorted(
                (p for p in TARGET_SNAPSHOTS.iterdir()
                 if p.is_dir()), key=lambda p: p.name)
        except Exception as e:
            snaps = []
            log("  target snapshots scan failed: %r" % (e,))
        for snap in snaps[:MAX_SNAPSHOT_DIRS]:
            cand = snap / TARGET_NAME
            if cand.is_file():
                return cand, ("discovered under "
                              "snapshot %s" % snap.name)
    if TARGET_FALLBACK.is_file():
        return TARGET_FALLBACK, ("fallback Q4_K_M in "
                                 "the LM Studio folder")
    return None, ("no target GGUF found (preferred, "
                  "snapshot scan, and fallback all "
                  "missing)")


# ---------------- draft server discovery ----------------

def discover_draft_server(searched):
    """Item 5's route, unchanged in discipline: the
    fork tree first (top level, then a bounded
    recursive search), then the vulkan-official
    fallback tree. A candidate verifies ONLY if its
    own --list-devices shows Vulkan devices AND the
    5700 XT matches BY NAME. A ROCm llama-server is
    never substituted. Returns (exe, route_note) or
    (None, reason)."""
    candidates = []
    fork_top = FORK / "llama-server.exe"
    searched.append(str(fork_top))
    if fork_top.is_file():
        candidates.append((fork_top,
                           "fork tree (top level)"))
    else:
        try:
            hits = sorted(FORK.rglob("llama-server.exe"))
        except Exception as e:
            hits = []
            log("  fork tree search failed: %r" % (e,))
        for h in hits[:4]:
            searched.append(str(h))
            candidates.append(
                (h, "fork tree (recursive find)"))
        if not hits:
            log("  no llama-server.exe anywhere in "
                "the fork tree %s" % FORK)
    alt = ALT_TREE / "llama-server.exe"
    searched.append(str(alt))
    if alt.is_file():
        candidates.append(
            (alt, "fallback Vulkan tree "
                  "(vulkan-official b12843)"))
    for exe, where in candidates:
        if deadline_hit():
            return None, ("soft deadline reached "
                          "during draft server "
                          "discovery")
        log("--- candidate draft llama-server: %s (%s)"
            % (exe, where))
        devs = list_devices(
            exe,
            lambda e, a, t: run_capture(
                e, a, t, cwd=e.parent))
        vulkan = {d: n for d, n in devs.items()
                  if d.startswith("Vulkan")}
        if not vulkan:
            log("  candidate rejected: --list-devices "
                "shows no Vulkan devices (%s)" % (devs,))
            continue
        dev_id, name = find_device(devs, "5700")
        if dev_id is None:
            log("  candidate rejected: no device name "
                "matches the 5700 XT in %s" % (devs,))
            continue
        note = ("binary=%s via %s; Vulkan devices %s; "
                "5700 XT matched BY NAME as %s: %s"
                % (exe, where, sorted(vulkan),
                   dev_id, name))
        log("  candidate VERIFIED: %s" % note)
        return exe, note
    return None, ("no draft llama-server candidate "
                  "verified; searched: %s"
                  % "; ".join(searched))


# ---------------- HTTP helpers (localhost only) ----------------

def http_get_json(url, timeout_s):
    req = urllib.request.Request(
        url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        return getattr(r, "status", 200), \
            json.loads(r.read().decode("utf-8"))


def http_get_raw(url, timeout_s):
    """GET returning (status, parsed_json_or_text).
    Used for the read-only /props and /slots probes,
    whose body shape is not assumed."""
    req = urllib.request.Request(
        url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(
                req, timeout=timeout_s) as r:
            status = getattr(r, "status", 200)
            raw = r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        try:
            raw = e.read().decode("utf-8", "replace")
        except Exception:
            raw = ""
        return e.code, raw[:2000]
    try:
        return status, json.loads(raw)
    except Exception:
        return status, raw[:2000]


def http_post_json(url, payload, timeout_s):
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": "application/json",
                 "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        return getattr(r, "status", 200), \
            json.loads(r.read().decode("utf-8"))


def port_is_open(port):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(2)
    try:
        return s.connect_ex((HOST, port)) == 0
    except Exception:
        return False
    finally:
        s.close()


# ---------------- device evidence ----------------

def check_device_evidence(log_text, args, pinned,
                          expected_needle):
    """Item 2's three-rule standard, per server.
    `pinned` is (device_flag, device_id): the id THIS
    job mapped BY NAME from the server binary's own
    --list-devices to the expected card, via that
    binary's --help-verified device flag.
      1. Log names the expected card: trusted.
      2. Log names a known card that is NOT the
         expected one (and not it): NOT trusted.
      3. Log names no known card: trusted ONLY if the
         (flag, id) pair is present, flag immediately
         followed by its id, on the real command line.
    """
    if expected_needle in log_text:
        return True, ("server log names the expected "
                      "card (%s)" % expected_needle)
    named = [n for n in KNOWN_CARD_NEEDLES
             if n in log_text]
    if named:
        return False, ("server log names unexpected "
                       "card(s) %s and not the %s; "
                       "contradicts the pinned device"
                       % (", ".join(named),
                          expected_needle))
    flag, dev_id = pinned
    if flag is None or dev_id is None:
        return False, ("server log names no card and "
                       "pinned-device evidence is "
                       "incomplete (flag=%s, device=%s)"
                       % (flag, dev_id))
    try:
        idx = args.index(flag)
    except ValueError:
        return False, ("device flag %s is not on the "
                       "server command line" % flag)
    if idx + 1 >= len(args) or args[idx + 1] != dev_id:
        return False, ("device flag %s on the server "
                       "command line is not followed "
                       "by the by-name device id %s"
                       % (flag, dev_id))
    return True, ("no card named in server log; "
                  "trusted via setup pinning: %s %s "
                  "(by-name device for the %s card)"
                  % (flag, dev_id, expected_needle))


# ---------------- server lifecycle ----------------

class ServerHandle(object):
    """One server child this script started. Tracks
    ONLY its own Popen object; the stop ladder acts
    on that handle and nothing else (item 5 / 10c)."""

    def __init__(self, name, port, base, log_path):
        self.name = name
        self.port = port
        self.base = base
        self.log_path = log_path
        self.proc = None
        self.log_file = None
        self.args = None
        self.stop_report = None

    def start(self, exe, args, env=None):
        self.args = list(args)
        self.log_file = open(self.log_path, "w",
                             encoding="utf-8",
                             errors="replace")
        popen_kw = {}
        if os.name == "nt":
            popen_kw["creationflags"] = \
                subprocess.CREATE_NEW_PROCESS_GROUP
        self.proc = subprocess.Popen(
            [str(exe)] + list(args),
            cwd=str(exe.parent),
            stdin=subprocess.DEVNULL,
            stdout=self.log_file,
            stderr=subprocess.STDOUT,
            env=env, **popen_kw)
        log("  %s server child pid=%s (this script's "
            "own child; the only %s process it may "
            "ever stop)"
            % (self.name, self.proc.pid, self.name))
        return self.proc

    def read_log(self):
        try:
            if self.log_file is not None:
                self.log_file.flush()
        except Exception:
            pass
        try:
            return self.log_path.read_text(
                encoding="utf-8", errors="replace")
        except Exception as e:
            log("  could not read %s server log: %r"
                % (self.name, e))
            return ""

    def wait_health(self, deadline_s):
        t0 = time.time()
        last = "no answer yet"
        while time.time() - t0 < deadline_s:
            if deadline_hit():
                return False, ("soft deadline reached "
                               "while waiting for %s "
                               "health" % self.name)
            rc = self.proc.poll()
            if rc is not None:
                return False, ("%s server child exited "
                               "early with rc=%s"
                               % (self.name, rc))
            try:
                status, _ = http_get_json(
                    self.base + "/health", 5)
                if status == 200:
                    return True, ("health 200 after "
                                  "%.1fs"
                                  % (time.time() - t0))
                last = "health HTTP %s" % status
            except Exception as e:
                last = "%r" % (e,)
            time.sleep(HEALTH_POLL_S)
        return False, ("%s health endpoint never "
                       "answered 200 within %ds (last: "
                       "%s)"
                       % (self.name, deadline_s, last))

    def stop(self):
        """Item 5's escalation ladder, on this
        handle's own child only. Never raises; the
        report is part of RESULT_JSON."""
        proc = self.proc
        report = {"server": self.name,
                  "child_pid": proc.pid if proc else None,
                  "how": None, "child_rc": None,
                  "port_closed": None}
        if proc is None:
            report["how"] = "never-started"
            report["port_closed"] = \
                not port_is_open(self.port)
            self.stop_report = report
            return report
        rc = proc.poll()
        if rc is not None:
            report["how"] = "already-exited"
            report["child_rc"] = rc
        else:
            try:
                if os.name == "nt":
                    proc.send_signal(
                        signal.CTRL_BREAK_EVENT)
                else:
                    proc.terminate()
            except Exception as e:
                log("  %s graceful signal failed: %r"
                    % (self.name, e))
            try:
                rc = proc.wait(timeout=GRACEFUL_WAIT_S)
                report["how"] = "graceful-signal"
                report["child_rc"] = rc
            except subprocess.TimeoutExpired:
                pass
            if report["how"] is None:
                try:
                    proc.terminate()
                except Exception as e:
                    log("  %s terminate failed: %r"
                        % (self.name, e))
                try:
                    rc = proc.wait(
                        timeout=TERMINATE_WAIT_S)
                    report["how"] = "terminated-by-script"
                    report["child_rc"] = rc
                except subprocess.TimeoutExpired:
                    pass
            if report["how"] is None:
                try:
                    proc.kill()
                except Exception as e:
                    log("  %s kill failed: %r"
                        % (self.name, e))
                try:
                    rc = proc.wait(timeout=KILL_WAIT_S)
                    report["how"] = "killed-by-script"
                    report["child_rc"] = rc
                except subprocess.TimeoutExpired:
                    report["how"] = "FAILED-still-running"
                    report["child_rc"] = proc.poll()
        t0 = time.time()
        closed = False
        while time.time() - t0 < PORT_CLOSE_WAIT_S:
            if not port_is_open(self.port):
                closed = True
                break
            time.sleep(1)
        report["port_closed"] = closed
        log("  %s stop report: how=%s child_rc=%s "
            "port_closed=%s"
            % (self.name, report["how"],
               report["child_rc"], closed))
        self.stop_report = report
        if self.log_file is not None:
            try:
                self.log_file.close()
            except Exception:
                pass
            self.log_file = None
        return report


# ---------------- tokenizer / completion ----------------

def tokenize(base, text):
    """POST /tokenize; returns the int id list or
    None. add_special is False everywhere in this
    audit so the prompt treatment is identical on
    every call."""
    try:
        status, resp = http_post_json(
            base + "/tokenize",
            {"content": text, "add_special": False},
            TOKENIZE_TIMEOUT_S)
    except Exception as e:
        log("  tokenize failed on %s: %r" % (base, e))
        return None
    if status != 200 or not isinstance(resp, dict):
        log("  tokenize on %s: HTTP %s, body not an "
            "object" % (base, status))
        return None
    toks = resp.get("tokens")
    if not isinstance(toks, list) \
            or not all(isinstance(t, int)
                       and not isinstance(t, bool)
                       for t in toks):
        log("  tokenize on %s: 'tokens' is not an int "
            "list: %r" % (base, str(resp)[:200]))
        return None
    return toks


def _num(value):
    """int/float (not bool) -> float; else None."""
    if isinstance(value, (int, float)) \
            and not isinstance(value, bool):
        return float(value)
    return None


def extract_cache_fields(resp):
    """Pull (cache_n, cache_field, prompt_n,
    prompt_field) out of a /completion response.
    Sources, in order: the timings dict, then the
    response top level. cache_field / prompt_field
    record WHICH field name carried the figure, or
    None when no known field was present anywhere
    (field-absent is recorded evidence, not an
    error)."""
    sources = []
    t = resp.get("timings") if isinstance(resp, dict) \
        else None
    if isinstance(t, dict):
        sources.append(t)
    if isinstance(resp, dict):
        sources.append(resp)
    cache_n = None
    cache_field = None
    prompt_n = None
    prompt_field = None
    for src in sources:
        if cache_n is None:
            for name in CACHE_FIELD_NAMES:
                v = _num(src.get(name))
                if v is not None:
                    cache_n = int(v)
                    cache_field = name
                    break
        if prompt_n is None:
            for name in PROMPT_FIELD_NAMES:
                v = _num(src.get(name))
                if v is not None:
                    prompt_n = int(v)
                    prompt_field = name
                    break
        if cache_n is not None and prompt_n is not None:
            break
    return cache_n, cache_field, prompt_n, prompt_field


def audit_completion(base, label, payload, timeout_s):
    """One /completion call for the audit. Returns a
    record dict that ALWAYS carries the raw timings
    dict verbatim (or the verbatim error), the
    extracted cache/prompt figures, the wall time,
    and a bounded content snippet. An HTTP error
    status is recorded as evidence (e.g. a rejected
    cache_prompt / id_slot field), never raised."""
    rec = {"label": label, "ok": False, "http": None,
           "wall_s": None, "timings_raw": None,
           "cache_n": None, "cache_field": None,
           "prompt_n": None, "prompt_field": None,
           "tokens_predicted": None,
           "content": None, "error": None,
           "request_shape": {
               "prompt_form": (
                   "token-ids(%d)" % len(payload["prompt"])
                   if isinstance(payload.get("prompt"),
                                 list)
                   else "text"),
               "cache_prompt": payload.get(
                   "cache_prompt", "absent"),
               "id_slot": payload.get(
                   "id_slot", "absent"),
               "n_predict": payload.get("n_predict"),
               "temperature": payload.get("temperature")}}
    t0 = time.time()
    try:
        status, resp = http_post_json(
            base + "/completion", payload, timeout_s)
    except urllib.error.HTTPError as e:
        rec["wall_s"] = round(time.time() - t0, 3)
        rec["http"] = e.code
        try:
            body = e.read().decode("utf-8", "replace")
        except Exception:
            body = ""
        rec["error"] = ("HTTP %s: %s"
                        % (e.code, body[:500]))
        log("  [%s] HTTP %s (recorded): %s"
            % (label, e.code, rec["error"][:200]))
        return rec
    except Exception as e:
        rec["wall_s"] = round(time.time() - t0, 3)
        rec["error"] = "request failed: %r" % (e,)
        log("  [%s] failed (recorded): %r" % (label, e))
        return rec
    rec["wall_s"] = round(time.time() - t0, 3)
    rec["http"] = status
    if status != 200 or not isinstance(resp, dict):
        rec["error"] = ("HTTP %s / non-object body: %s"
                        % (status, str(resp)[:500]))
        log("  [%s] HTTP %s non-object (recorded)"
            % (label, status))
        return rec
    rec["ok"] = True
    t = resp.get("timings")
    rec["timings_raw"] = t if isinstance(t, dict) \
        else {"_timings_not_an_object": str(t)[:200]}
    cache_n, cache_field, prompt_n, prompt_field = \
        extract_cache_fields(resp)
    rec["cache_n"] = cache_n
    rec["cache_field"] = cache_field
    rec["prompt_n"] = prompt_n
    rec["prompt_field"] = prompt_field
    n = resp.get("tokens_predicted")
    if isinstance(n, int) and not isinstance(n, bool):
        rec["tokens_predicted"] = n
    content = resp.get("content")
    if isinstance(content, str):
        rec["content"] = content[:200]
    log("  [%s] wall=%.3fs prompt_n=%s (%s) "
        "cache_n=%s (%s) predicted=%s"
        % (label, rec["wall_s"], prompt_n, prompt_field,
           cache_n, cache_field,
           rec["tokens_predicted"]))
    return rec


def completion_payload(prompt, cache_prompt, id_slot):
    """Build one audit /completion payload. `prompt`
    is a token ID list or a text string.
    cache_prompt: True/False to send the field, or
    None to omit it. id_slot: an int to send, or None
    to omit it."""
    payload = {"prompt": prompt,
               "n_predict": N_PREDICT,
               "temperature": 0}
    if cache_prompt is not None:
        payload["cache_prompt"] = bool(cache_prompt)
    if id_slot is not None:
        payload["id_slot"] = int(id_slot)
    return payload


def probe_server_info(base, label):
    """Read-only /props + /slots probe. Records the
    HTTP status and a bounded summary: for /props,
    the sorted key list plus any key whose name
    mentions cache/slot/parallel; for /slots, the
    slot count and each slot's id + a bounded key
    summary (including any cache-related keys and
    the slot's current prompt length when present).
    Failures are recorded verbatim, never fatal."""
    info = {"props": None, "slots": None}
    try:
        status, body = http_get_raw(
            base + "/props", INFO_REQ_TIMEOUT_S)
        if isinstance(body, dict):
            keys = sorted(body.keys())
            interesting = {}
            for k in keys:
                lk = k.lower()
                if "cache" in lk or "slot" in lk \
                        or "parallel" in lk:
                    interesting[k] = body[k]
            info["props"] = {
                "http": status, "keys": keys[:60],
                "cache_slot_keys": interesting}
        else:
            info["props"] = {"http": status,
                             "body": str(body)[:500]}
    except Exception as e:
        info["props"] = {"error": "probe failed: %r"
                         % (e,)}
    log("  [%s] /props probe: %s"
        % (label, str(info["props"])[:300]))
    try:
        status, body = http_get_raw(
            base + "/slots", INFO_REQ_TIMEOUT_S)
        if isinstance(body, list):
            slots = []
            for s in body[:8]:
                if isinstance(s, dict):
                    entry = {"keys": sorted(s.keys())[:30]}
                    for k in ("id", "id_slot", "n_ctx",
                              "is_processing"):
                        if k in s:
                            entry[k] = s[k]
                    nxt = s.get("next_token")
                    if isinstance(nxt, dict):
                        entry["next_token_keys"] = \
                            sorted(nxt.keys())[:20]
                    slots.append(entry)
                else:
                    slots.append({"raw": str(s)[:200]})
            info["slots"] = {"http": status,
                             "slot_count": len(body),
                             "slots": slots}
        else:
            info["slots"] = {"http": status,
                             "body": str(body)[:500]}
    except Exception as e:
        info["slots"] = {"error": "probe failed: %r"
                         % (e,)}
    log("  [%s] /slots probe: %s"
        % (label, str(info["slots"])[:300]))
    return info


# ---------------- per-server audit ----------------

def audit_server(label, base, timeout_s):
    """Run tests (a)-(d) plus the info probe on ONE
    server. Returns a result dict with every call
    record (raw timings verbatim) and the per-test
    hit booleans the verdict is computed from. A
    failed call is recorded and the series continues
    where it safely can; `complete` is True only
    when every test produced both of its calls."""
    res = {"server": label, "complete": False,
           "prompt_token_count": None,
           "extended_token_count": None,
           "info_probe": None, "calls": {},
           "hit_10c_shape": False,
           "hit_cache_prompt": False,
           "hit_id_slot": False,
           "hit_any": False,
           "cache_field_seen": False,
           "token_array_check": None,
           "detail": None}
    base_ids = tokenize(base, AUDIT_PROMPT_TEXT)
    cont_ids = tokenize(base, AUDIT_CONTINUATION_TEXT)
    if base_ids is None or cont_ids is None:
        res["detail"] = (
            "/tokenize did not yield int token ids "
            "on this server (base=%s, continuation=%s); "
            "the audit works in token ids and cannot "
            "run here" % (base_ids is not None,
                          cont_ids is not None))
        log("  [%s] %s" % (label, res["detail"]))
        return res
    ext_ids = list(base_ids) + list(cont_ids)
    res["prompt_token_count"] = len(base_ids)
    res["extended_token_count"] = len(ext_ids)
    log("  [%s] audit prompt: %d tokens; extended: "
        "%d tokens" % (label, len(base_ids), len(ext_ids)))

    res["info_probe"] = probe_server_info(base, label)

    def _call(key, payload):
        rec = audit_completion(base, "%s/%s" % (label, key),
                               payload, timeout_s)
        res["calls"][key] = rec
        if rec.get("cache_field") is not None:
            res["cache_field_seen"] = True
        progress_at("audit-" + label,
                    len(res["calls"]), 7, key)
        return rec

    # (a) REPEAT, 10c shape: token IDs,
    # cache_prompt False, no id_slot.
    a1 = _call("a1_repeat_10c_shape", completion_payload(
        list(base_ids), False, None))
    a2 = _call("a2_repeat_10c_shape", completion_payload(
        list(base_ids), False, None))
    res["hit_10c_shape"] = bool(
        a2.get("ok") and (a2.get("cache_n") or 0) > 0)

    # (b) CACHE_PROMPT TRUE: same prompt twice, only
    # the cache_prompt field changes.
    b1 = _call("b1_cache_prompt_true",
               completion_payload(
                   list(base_ids), True, None))
    b2 = _call("b2_cache_prompt_true",
               completion_payload(
                   list(base_ids), True, None))
    res["hit_cache_prompt"] = bool(
        (b1.get("ok") and (b1.get("cache_n") or 0) > 0)
        or (b2.get("ok") and (b2.get("cache_n") or 0) > 0))

    # (c) ID_SLOT PINNING + PREFIX EXTENSION: same
    # explicit slot, second prompt = first prompt's
    # ids + continuation ids (exact prefix by
    # construction). cache_prompt true on both (see
    # header judgment call).
    c1 = _call("c1_id_slot_base", completion_payload(
        list(base_ids), True, ID_SLOT))
    c2 = _call("c2_id_slot_extended",
               completion_payload(
                   list(ext_ids), True, ID_SLOT))
    res["hit_id_slot"] = bool(
        c2.get("ok") and (c2.get("cache_n") or 0) > 0)

    # (d) TOKEN-ID ARRAY CONFIRMATION: the same
    # prompt as a TEXT string, 10c caching shape;
    # compared against a1 (the token-array form).
    d1 = _call("d1_text_form", completion_payload(
        AUDIT_PROMPT_TEXT, False, None))
    same_prompt_n = bool(
        d1.get("ok") and a1.get("ok")
        and d1.get("prompt_n") is not None
        and d1.get("prompt_n") == a1.get("prompt_n"))
    same_content = bool(
        d1.get("ok") and a1.get("ok")
        and d1.get("content") is not None
        and d1.get("content") == a1.get("content"))
    res["token_array_check"] = {
        "text_prompt_n": d1.get("prompt_n"),
        "array_prompt_n": a1.get("prompt_n"),
        "same_prompt_n": same_prompt_n,
        "same_content_greedy": same_content,
        "verdict": (
            "token-ID array accepted and identical "
            "(same prompt_n, same greedy content)"
            if (same_prompt_n and same_content) else
            "token-ID array NOT proven identical: "
            "same_prompt_n=%s, same_content=%s "
            "(per-call records carry the evidence)"
            % (same_prompt_n, same_content))}

    res["hit_any"] = bool(res["hit_10c_shape"]
                          or res["hit_cache_prompt"]
                          or res["hit_id_slot"])
    expected = ("a1_repeat_10c_shape",
                "a2_repeat_10c_shape",
                "b1_cache_prompt_true",
                "b2_cache_prompt_true",
                "c1_id_slot_base",
                "c2_id_slot_extended",
                "d1_text_form")
    res["complete"] = all(
        res["calls"].get(k, {}).get("ok")
        for k in expected)
    res["detail"] = (
        "hits: 10c_shape=%s cache_prompt=%s "
        "id_slot=%s; cache field seen=%s; complete=%s"
        % (res["hit_10c_shape"], res["hit_cache_prompt"],
           res["hit_id_slot"], res["cache_field_seen"],
           res["complete"]))
    log("  [%s] audit done: %s" % (label, res["detail"]))
    return res


def cache_verdict(draft_res, target_res):
    """Apply the header's pre-stated categories
    mechanically. Returns (category, sentence)."""
    d = draft_res or {}
    t = target_res or {}
    if not d.get("complete") or not t.get("complete"):
        return "INCOMPLETE", (
            "no cache verdict claimed: a test series "
            "did not complete (draft complete=%s, "
            "target complete=%s)"
            % (d.get("complete"), t.get("complete")))
    if d.get("hit_10c_shape") and t.get("hit_10c_shape"):
        return "CACHE WORKS", (
            "cache hits (cache_n > 0 on the repeat "
            "call) proven on BOTH servers under the "
            "10c-style request shape (token-ID array, "
            "cache_prompt False, no id_slot) -- item "
            "10c's re-evaluation was NOT a request-"
            "shape cache problem on this evidence")
    if d.get("hit_any") or t.get("hit_any"):
        parts = []
        for name, r in (("draft/5700 XT", d),
                        ("target/9070 XT", t)):
            shapes = []
            if r.get("hit_10c_shape"):
                shapes.append("10c shape")
            if r.get("hit_cache_prompt"):
                shapes.append("cache_prompt true")
            if r.get("hit_id_slot"):
                shapes.append("id_slot pinned prefix")
            parts.append("%s hits via: %s"
                         % (name, ", ".join(shapes)
                            if shapes else "none"))
        return "CACHE PARTIAL", (
            "cache hits proven on one server only, "
            "and/or only with cache_prompt / id_slot "
            "added -- " + "; ".join(parts) + " -- so "
            "item 10c's re-evaluation was at least "
            "partly a request-shape problem")
    return "CACHE ABSENT", (
        "no cache_n > 0 on either server under any "
        "tested shape (10c shape, cache_prompt true, "
        "id_slot pinned prefix; draft cache field "
        "seen=%s, target cache field seen=%s) -- the "
        "re-evaluation is inherent to this "
        "server/API route as tested"
        % (d.get("cache_field_seen"),
           t.get("cache_field_seen")))


# ---------------- server setup ----------------

def server_flags(help_text, label):
    return {
        "model": pick_flag(help_text,
                           ["--model", "-m"],
                           label + " model"),
        "dev": pick_flag(help_text,
                         ["--device", "-dev"],
                         label + " device"),
        "ngl": pick_flag(help_text,
                         ["--n-gpu-layers", "-ngl",
                          "--gpu-layers"],
                         label + " gpu layers"),
        "host": pick_flag(help_text, ["--host"],
                          label + " host"),
        "port": pick_flag(help_text, ["--port"],
                          label + " port"),
        "sm": pick_flag(help_text,
                        ["--split-mode", "-sm"],
                        label + " split mode"),
        "ctx": pick_flag(help_text,
                         ["--ctx-size", "-c"],
                         label + " ctx size"),
    }


def build_server_args(flags, model_path, dev_id, port):
    args = [flags["model"], str(model_path),
            flags["dev"], dev_id,
            flags["ngl"], "99",
            flags["host"], HOST,
            flags["port"], str(port)]
    if flags["sm"] is not None:
        args += [flags["sm"], "none"]
    if flags["ctx"] is not None:
        args += [flags["ctx"], str(CTX_SIZE)]
    return args


# ---------------- main ----------------

def main():
    summary = {
        "item": "P3-draft-loop-cache-audit",
        "status": "not-run",
        "verdict": None,
        "verdict_category": None,
        "n_predict": N_PREDICT,
        "id_slot_tested": ID_SLOT,
        "audit_prompt": AUDIT_PROMPT_TEXT,
        "audit_continuation": AUDIT_CONTINUATION_TEXT,
        "draft_model": None, "draft_model_size": None,
        "draft_discovery": None,
        "target_model": None, "target_model_size": None,
        "draft_binary": None, "draft_binary_route": None,
        "target_binary": str(TARGET_SERVER_EXE),
        "target_binary_size": file_size_or_none(
            TARGET_SERVER_EXE),
        "verify_env": None,
        "draft_device": None, "target_device": None,
        "draft_device_evidence": None,
        "target_device_evidence": None,
        "audit": {"draft": None, "target": None},
        "stop_reports": {},
        "gpu_clock_power_start":
            "not sampled (run has not reached sampling)",
        "gpu_clock_power_end":
            "not sampled (run has not reached sampling)",
        "lm_gate": None,
        "ship": None,
        "catalog": None,
        "run_dir": str(RUN_DIR),
        "elapsed_s": None,
    }
    draft_srv = ServerHandle("draft", DRAFT_PORT,
                             DRAFT_BASE,
                             RUN_DIR / "draft-server.log")
    target_srv = ServerHandle("target", TARGET_PORT,
                              TARGET_BASE,
                              RUN_DIR / "target-server.log")
    try:
        log("=== DRAFT-LOOP CACHE AUDIT (item P3) ===")
        log("  audit only, report only: does prompt "
            "caching / prefix reuse happen on each "
            "llama-server, and under which request "
            "shape? Draft: Qwen3.5-4B on 5700 XT "
            "(Vulkan fork); target: Qwen3.8-27B IQ4_XS "
            "on 9070 XT (our llama-server, ROCm). No "
            "loop rebuild, no speedup claims.")
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        log("  run dir (ONLY writable location): %s"
            % RUN_DIR)
        progress("setup", "env-header")

        # --- LM Studio gate (fail-closed) ---
        lm_status, lm_detail = lm_loaded_models()
        summary["lm_gate"] = "%s: %s" % (lm_status,
                                         lm_detail)
        log("  LM Studio gate: %s (%s)"
            % (lm_status, lm_detail))
        if lm_status == "loaded":
            summary["verdict"] = (
                "ABORT (clean negative): LM Studio has "
                "a loaded model %s -- the PC is busy; "
                "the audit does not compete for VRAM."
                % (lm_detail,))
            log(summary["verdict"])
            return summary
        if lm_status == "indeterminate":
            summary["verdict"] = (
                "ABORT (blocked, gate indeterminate): "
                "LM Studio state could not be "
                "established: %s" % (lm_detail,))
            log(summary["verdict"])
            return summary
        progress("lm-gate", "clear")

        summary["gpu_clock_power_start"] = \
            log_gpu_state("start")

        # --- models ---
        draft_path, draft_how = discover_draft_model()
        summary["draft_discovery"] = draft_how
        if draft_path is not None:
            summary["draft_model"] = str(draft_path)
            summary["draft_model_size"] = \
                draft_path.stat().st_size
        log("  draft model: %s (%s)"
            % (draft_path, draft_how))
        target_path, target_how = discover_target_model()
        if target_path is not None:
            summary["target_model"] = str(target_path)
            summary["target_model_size"] = \
                target_path.stat().st_size
        log("  target model: %s (%s; %s bytes)"
            % (target_path, target_how,
               summary["target_model_size"]))
        adapters = registry_display_adapters()
        hdr = print_env_header(adapters, draft_path,
                               target_path)
        summary["env_header"] = hdr
        if draft_path is None:
            summary["verdict"] = (
                "NOT-RUN: draft GGUF not discovered: %s"
                % draft_how)
            log(summary["verdict"])
            return summary
        if target_path is None:
            summary["verdict"] = (
                "NOT-RUN: target GGUF not found: %s"
                % target_how)
            log(summary["verdict"])
            return summary
        progress("models", "found")

        # --- ROCm verify env (before ANY target
        # binary launch; no env = not-run) ---
        env, env_info = build_verify_env(BUILD_OURS)
        VERIFY_ENV[0] = env
        VERIFY_ENV_INFO[0] = env_info
        summary["verify_env"] = env_info
        if env is None:
            summary["verdict"] = (
                "NOT-RUN: ROCm SDK verify env could "
                "not be constructed: %s -- our "
                "binaries are never launched bare."
                % env_info["reason"])
            log(summary["verdict"])
            return summary
        if not TARGET_SERVER_EXE.is_file():
            summary["verdict"] = (
                "NOT-RUN: our llama-server.exe missing: "
                "%s" % TARGET_SERVER_EXE)
            log(summary["verdict"])
            return summary
        progress("verify-env", "built")

        # --- draft server discovery (Vulkan, by name) ---
        searched = []
        draft_exe, draft_route = \
            discover_draft_server(searched)
        if draft_exe is None:
            summary["verdict"] = (
                "NOT-RUN: no usable Vulkan llama-server "
                "for the draft seat. %s" % draft_route)
            log(summary["verdict"])
            return summary
        summary["draft_binary"] = str(draft_exe)
        summary["draft_binary_size"] = \
            file_size_or_none(draft_exe)
        summary["draft_binary_route"] = draft_route
        progress("draft-discovery", draft_exe.name)

        # --- per-binary help / flags / devices ---
        draft_help = fetch_help(
            draft_exe,
            lambda e, a, t: run_capture(
                e, a, t, cwd=e.parent))
        target_help = fetch_help(
            TARGET_SERVER_EXE, run_our)
        if not draft_help or not target_help:
            summary["verdict"] = (
                "NOT-RUN: a server binary produced no "
                "usable --help text (draft=%s chars, "
                "target=%s chars); flags cannot be "
                "verified, failing closed."
                % (len(draft_help), len(target_help)))
            log(summary["verdict"])
            return summary
        dflags = server_flags(draft_help, "draft")
        tflags = server_flags(target_help, "target")
        missing = []
        for label, fl in (("draft", dflags),
                          ("target", tflags)):
            for name in ("model", "dev", "ngl",
                         "host", "port"):
                if fl[name] is None:
                    missing.append("%s:%s" % (label, name))
        if missing:
            summary["verdict"] = (
                "NOT-RUN: required server flag(s) not "
                "verified in --help: %s. Flags are "
                "never guessed." % ", ".join(missing))
            log(summary["verdict"])
            return summary
        ddevs = list_devices(
            draft_exe,
            lambda e, a, t: run_capture(
                e, a, t, cwd=e.parent))
        d_id, d_name = find_device(ddevs, "5700")
        if d_id is None or not d_id.startswith("Vulkan"):
            summary["verdict"] = (
                "NOT-RUN: 5700 XT not matched BY NAME "
                "as a Vulkan device in draft binary "
                "--list-devices: %s" % (ddevs,))
            log(summary["verdict"])
            return summary
        summary["draft_device"] = "%s (%s)" % (d_id,
                                               d_name)
        tdevs = list_devices(TARGET_SERVER_EXE, run_our)
        t_id, t_name = find_device(tdevs, "9070")
        if t_id is None or not t_id.startswith("ROCm"):
            summary["verdict"] = (
                "NOT-RUN: 9070 XT not matched BY NAME "
                "as a ROCm device in our llama-server "
                "--list-devices: %s" % (tdevs,))
            log(summary["verdict"])
            return summary
        summary["target_device"] = "%s (%s)" % (t_id,
                                                t_name)
        log("  draft device BY NAME: %s -> %s"
            % (d_id, d_name))
        log("  target device BY NAME: %s -> %s"
            % (t_id, t_name))
        progress("devices", "%s/%s" % (d_id, t_id))

        # --- port refusal, then start both servers ---
        for srv in (draft_srv, target_srv):
            if port_is_open(srv.port):
                summary["verdict"] = (
                    "NOT-RUN: port %d (%s) is already "
                    "in use before its server starts; "
                    "refusing to touch whatever is "
                    "listening there."
                    % (srv.port, srv.name))
                log(summary["verdict"])
                return summary
        dargs = build_server_args(dflags, draft_path,
                                  d_id, DRAFT_PORT)
        targs = build_server_args(tflags, target_path,
                                  t_id, TARGET_PORT)
        log("--- starting draft server: %s %s"
            % (draft_exe, " ".join(dargs)))
        draft_srv.start(draft_exe, dargs)
        log("--- starting target server: %s %s"
            % (TARGET_SERVER_EXE, " ".join(targs)))
        target_srv.start(TARGET_SERVER_EXE, targs,
                         env=VERIFY_ENV[0])
        progress("servers-start", "both")
        for srv in (draft_srv, target_srv):
            ok, detail = srv.wait_health(
                HEALTH_DEADLINE_S)
            log("  %s health: ok=%s (%s)"
                % (srv.name, ok, detail))
            if not ok:
                summary["status"] = "server-failed"
                summary["verdict"] = (
                    "%s SERVER DID NOT COME UP: %s. "
                    "Its log tail is in the job output "
                    "and its run-folder log."
                    % (srv.name.upper(), detail))
                log(summary["verdict"])
                for line in srv.read_log() \
                        .strip().splitlines()[-30:]:
                    log("    %s" % line.rstrip())
                return summary
        progress("servers-health", "200/200")

        # --- device evidence from each server log ---
        d_trusted, d_ev = check_device_evidence(
            draft_srv.read_log(), dargs,
            (dflags["dev"], d_id), "5700")
        t_trusted, t_ev = check_device_evidence(
            target_srv.read_log(), targs,
            (tflags["dev"], t_id), "9070")
        summary["draft_device_evidence"] = d_ev
        summary["target_device_evidence"] = t_ev
        log("  draft device evidence: trusted=%s (%s)"
            % (d_trusted, d_ev))
        log("  target device evidence: trusted=%s (%s)"
            % (t_trusted, t_ev))
        if not d_trusted or not t_trusted:
            summary["status"] = "discarded"
            summary["verdict"] = (
                "DISCARDED: device evidence failed "
                "(draft: %s; target: %s). No audit "
                "evidence from this run is trusted."
                % (d_ev, t_ev))
            log(summary["verdict"])
            return summary
        progress("device-evidence", "trusted/trusted")

        # --- the audit: draft server, then target ---
        if deadline_hit():
            summary["verdict"] = (
                "NOT-RUN: soft deadline reached before "
                "the audit series could start.")
            log(summary["verdict"])
            return summary
        draft_res = audit_server(
            "draft", DRAFT_BASE, DRAFT_REQ_TIMEOUT_S)
        summary["audit"]["draft"] = draft_res
        progress("audit-draft", draft_res["detail"][:60])
        if deadline_hit():
            summary["audit"]["target"] = {
                "server": "target", "complete": False,
                "detail": ("not audited: soft deadline "
                           "reached after the draft "
                           "series")}
            category, sentence = cache_verdict(
                draft_res, summary["audit"]["target"])
            summary["status"] = "incomplete"
            summary["verdict_category"] = category
            summary["verdict"] = (
                "AUDIT INCOMPLETE: %s. Draft evidence: "
                "%s" % (sentence, draft_res["detail"]))
            log(summary["verdict"])
            return summary
        target_res = audit_server(
            "target", TARGET_BASE, TARGET_REQ_TIMEOUT_S)
        summary["audit"]["target"] = target_res
        progress("audit-target", target_res["detail"][:60])

        # --- verdict (pre-stated categories) ---
        category, sentence = cache_verdict(
            draft_res, target_res)
        summary["verdict_category"] = category
        if category == "INCOMPLETE":
            summary["status"] = "incomplete"
            summary["verdict"] = (
                "AUDIT INCOMPLETE -- %s. Draft: %s. "
                "Target: %s."
                % (sentence, draft_res["detail"],
                   target_res["detail"]))
        else:
            summary["status"] = "ok"
            summary["verdict"] = (
                "%s: %s. Draft per-test hits -- 10c "
                "shape=%s, cache_prompt=%s, id_slot=%s "
                "(cache field seen=%s). Target per-test "
                "hits -- 10c shape=%s, cache_prompt=%s, "
                "id_slot=%s (cache field seen=%s). "
                "Token-ID array check -- draft: %s; "
                "target: %s. Report only; no speedup "
                "claimed; a loop rebuild decision "
                "needs this audit's answer first."
                % (category, sentence,
                   draft_res["hit_10c_shape"],
                   draft_res["hit_cache_prompt"],
                   draft_res["hit_id_slot"],
                   draft_res["cache_field_seen"],
                   target_res["hit_10c_shape"],
                   target_res["hit_cache_prompt"],
                   target_res["hit_id_slot"],
                   target_res["cache_field_seen"],
                   (draft_res["token_array_check"]
                    or {}).get("verdict"),
                   (target_res["token_array_check"]
                    or {}).get("verdict")))
        log(summary["verdict"])
        progress("verdict", category)
        return summary
    finally:
        # Both servers are stopped on EVERY path,
        # target first (it holds the big model), each
        # through its own handle only.
        for srv in (target_srv, draft_srv):
            if srv.proc is not None:
                summary["stop_reports"][srv.name] = \
                    srv.stop()
        for name, rep in summary["stop_reports"].items():
            if rep.get("how") == "FAILED-still-running" \
                    or not rep.get("port_closed"):
                if summary["verdict"]:
                    summary["verdict"] += (
                        " CAVEAT: %s server clean stop "
                        "NOT proven (how=%s, "
                        "port_closed=%s)."
                        % (name, rep.get("how"),
                           rep.get("port_closed")))
        summary["gpu_clock_power_end"] = \
            log_gpu_state("end")
        summary["elapsed_s"] = round(elapsed(), 1)
        try:
            RUN_DIR.mkdir(parents=True, exist_ok=True)
            with open(RESULT_FILE, "w",
                      encoding="utf-8") as f:
                json.dump(summary, f, indent=1)
        except Exception as e:
            log("  could not write result.json: %r" % (e,))
        log("RESULT_JSON " + json.dumps(summary))
        log("=== DRAFT-LOOP CACHE AUDIT DONE "
            "(status=%s) ===" % summary["status"])


if __name__ == "__main__":
    main()
    sys.exit(0)
