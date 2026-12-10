# self-driven-draft-loop.py
#
# Joe Link job: SELF-DRIVEN DRAFT LOOP for the RX
# 5700 XT rolling queue, item 10c.
#
# Why this item exists: llama-speculative's built-in
# draft-mtp path access-violates (rc=3221225477) on
# BOTH the lemonade prebuilt AND our own from-source
# build (item 10b, job 20261209-145239), with a
# verified official MTP sidecar. Built-in speculative
# decoding is dead on this stack. Item 10's spec named
# the pivot: drive speculation OURSELVES. This script
# does exactly that -- a stdlib harness running two
# llama-server processes and implementing the
# speculative loop itself over localhost HTTP:
#
#   DRAFT server : Qwen3.5-4B-UD-Q4_K_XL on the RX
#                  5700 XT, via the fork llama-server
#                  Vulkan route proven by item 5
#                  (5700 XT matched BY NAME, Vulkan).
#   TARGET server: Qwen3.8-27B IQ4_XS on the RX 9070
#                  XT, via OUR from-source
#                  llama-server.exe (ROCm, device
#                  pinned BY NAME), launched only
#                  under the item-10 ROCm SDK verify
#                  env (never bare).
#   HARNESS      : for each of item 2's 3 fixed
#                  prompts, loop: ask the draft for a
#                  block of K greedy tokens, verify
#                  the block against the target, accept
#                  the longest agreeing prefix plus
#                  one bonus target token, append,
#                  repeat to 128 generated tokens.
#
# Draft block size: K_PRIMARY = 4, stated here up
# front. K_SECONDARY = 8 runs as a second config ONLY
# if the soft-deadline budget clearly allows it after
# the K=4 config completes. K is never tuned mid-run.
#
# VERIFICATION ROUTE (the crux -- decided at RUNTIME
# from the live servers' own responses, never
# assumed):
#   Greedy (temperature 0) speculative acceptance has
#   an exact token-level form: the target's greedy
#   token at each position depends only on the
#   accepted prefix, so if every earlier draft token
#   matched, the target's own greedy continuation IS
#   its per-position verdict. The harness therefore
#   verifies a draft block D against the target's
#   greedy continuation T of the SAME context, both
#   obtained as TOKEN ID sequences:
#     accept n = length of the longest common prefix
#     of D and T; append D[:n]; if n < K append the
#     bonus token T[n]; if n == K append bonus T[K]
#     (when the target produced it).
#   Token ids are extracted from a /completion
#   response ONLY by a route that validates on a live
#   probe in this job, in this order:
#     (1) a direct integer token list in the response
#         ("tokens" / "token_ids");
#     (2) per-token ids in completion_probabilities
#         (id / token_id fields, or the argmax-prob
#         entry of each token's probs list);
#     (3) the server's own /tokenize applied to the
#         response content, accepted ONLY if
#         /detokenize(ids) reproduces the content
#         EXACTLY and len(ids) equals the response's
#         own tokens_predicted count. Route (3) is
#         PROBE / EVIDENCE ONLY, never claim-grade:
#         re-tokenizing response text yields the
#         canonical segmentation of that text, NOT
#         proof of the token sequence the sampler
#         actually emitted (different segmentations
#         can share text and count), so ids from
#         route (3) are text-derived and can never
#         underwrite acceptance or a speedup claim.
#         A run may CLAIM a speedup only when BOTH
#         servers' ids come from route (1) or (2);
#         if either server is available ONLY via
#         route (3), that server's runs are NOT-RUN
#         (no-claim) with the reason recorded
#         (route-3-only = token-level route not
#         proven). The per-server route is PINNED at
#         probe time: every loop extraction must use
#         that same pinned route, any different route
#         on any round fails that prompt closed, and
#         the per-server route history is recorded
#         in RESULT_JSON.
#   Every comparison in the loop is on integer token
#   ids. Generated TEXT is never compared for
#   acceptance. A pre-loop cross-check requires both
#   servers' /tokenize to produce IDENTICAL ids for
#   a probe string and for every fixed prompt (same
#   vocab/tokenizer family, proven by item 2b); a
#   mismatch fails closed. If NO route validates on
#   the live servers, the bench is NOT-RUN with the
#   probe evidence recorded verbatim in the verdict
#   and RESULT_JSON -- acceptance is never faked.
#   The probe also tries, and records the outcome of,
#   an OpenAI-style /v1/completions echo+logprobs
#   request (per-token logprobs over a supplied
#   sequence) as an alternative verification route;
#   it is used only if its token alignment validates
#   exactly, and the verdict names the route used.
#
# HONEST REPORTING: per prompt and per K config --
# proposed / accepted counts and acceptance rate,
# end-to-end loop tok/s (wall clock, generated tokens
# / loop wall time), draft time vs verify time split
# (round-trip overhead = wall - draft - verify), and
# the target-alone baseline RE-MEASURED in this same
# job through the target server (same prompts, greedy,
# 128 tokens). A speedup is claimed ONLY when real
# token-level acceptance was measured on EVERY prompt
# of the config AND the baseline completed AND both
# servers' pinned routes are claim-grade (route (1)
# or (2) on every round, per the recorded route
# history); otherwise the verdict says no speedup
# claimed, and why.
# Item 2's established baseline (38.09 tok/s, item
# 10b re-ran 38.61 mean on our llama-cli) is recorded
# for context only -- the claim compares against the
# in-job server baseline.
#
# SERVER LIFECYCLE (item 5's recorded precedent,
# applied to BOTH servers): each server is THIS
# script's own Popen child ONLY, started in its own
# process group (Windows) with stdin DEVNULL, output
# to its own log inside this job's run folder. Stop
# runs in a finally block on EVERY exit path, per
# server, through its own handle only: graceful
# signal (CTRL_BREAK_EVENT to its own group on
# Windows, terminate() on POSIX) -> terminate() ->
# kill() as documented last resort, each step waited
# bounded; then the server's port must prove closed
# (connection refused) before a clean stop is
# claimed. No process enumeration, no taskkill, no
# kill-by-name, ever. Ports 18174 (draft) / 18175
# (target) are refused if already occupied before
# start -- whatever is listening there is never
# touched.
#
# GATES / HOUSE RULES: LM Studio gate FAIL-CLOSED
# (item 3b's fixed version: clear only on a
# well-formed 200 with no loaded model, or a
# definitive connection-refused on 127.0.0.1:1298;
# loaded or indeterminate aborts; read-only GET,
# LM Studio is never touched beyond it). Devices by
# name only, indexes never assumed; per-server device
# evidence follows item 2's three-rule standard
# (banner names expected card -> trusted; names a
# wrong known card -> discarded; no banner -> trusted
# only via the by-name pin on the real command line).
# Flag spellings verified from each binary's own
# --help with token-boundary matching; unverifiable
# core flags fail closed. Environment header + GPU
# clock/power attempts at start and end (unavailable
# logged in-band, never faked). PROGRESS lines
# throughout. RESULT_JSON on every exit path. Soft
# deadline 6000 s under the 7200 s agent hard cap,
# re-checked in every loop. All HTTP is localhost
# only, per-request timeouts bounded. Writes ONLY
# inside this job's own run folder. Stdlib only.
# ASCII only.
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

K_PRIMARY = 4
K_SECONDARY = 8
N_GENERATE = 128
CTX_SIZE = 4096
N_PROBS = 5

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
BASELINE_TG_ITEM2 = 38.09   # item 2, llama-cli
BASELINE_TG_ITEM10B = 38.61  # item 10b, our llama-cli

# Draft: discovered at runtime by bounded search of
# the snapshots dir -- the snapshot hash is NEVER
# hardcoded (item 5's path carried one; this script
# re-derives it every run).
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
    "run-self-driven-draft-loop-"
    + time.strftime("%Y%m%d-%H%M%S"))
RESULT_FILE = RUN_DIR / "result.json"

SOFT_DEADLINE_S = 6000
SECONDARY_MIN_REMAINING_S = 1200
PROBE_TIMEOUT_S = 60
HEALTH_DEADLINE_S = 300
HEALTH_POLL_S = 2
TOKENIZE_TIMEOUT_S = 30
DRAFT_REQ_TIMEOUT_S = 300
TARGET_REQ_TIMEOUT_S = 600
BASELINE_REQ_TIMEOUT_S = 900
GRACEFUL_WAIT_S = 20
TERMINATE_WAIT_S = 10
KILL_WAIT_S = 10
PORT_CLOSE_WAIT_S = 15
SMI_TIMEOUT_S = 30
GPU_STATE_BUDGET_S = 120
GPU_STATE_CMD_TIMEOUT_S = 60
MAX_ROUNDS_PER_PROMPT = 256

KNOWN_CARD_NEEDLES = ("9070", "5700")

# ROCm SDK discovery (item 10's approach, copied
# from mtp-ourbin-bench.py): candidate venvs whose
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

# Item 2's 3 fixed prompts, copied verbatim from
# speculative-bench.py.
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

TOTAL_STEPS = 14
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
# Item 3b's fixed fail-closed gate (also in item 5 /
# mtp-ourbin-bench.py): clear ONLY on a well-formed
# 200 listing no loaded model OR a definitive
# connection-refused on 127.0.0.1:1298 (LM Studio
# serves its API from that exact loopback port, so a
# refusal means nothing is listening there and no
# model can be loaded). Anything else is
# indeterminate and the caller MUST abort. Read-only.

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
    the servers. subprocess.run's timeout kills only
    that child. stdin is DEVNULL for every child."""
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
# in mtp-ourbin-bench.py: discover _rocm_sdk_* trees
# in the candidate venvs' site-packages, prepend
# (build bin dir, each root's bin and lib/llvm/bin,
# and the bin and lib/llvm/bin of every sibling
# _rocm_sdk_* tree) to PATH, set HIP_PATH / ROCM_PATH
# to the primary root (the _rocm_sdk_devel tree when
# present). No SDK tree found = fail closed: our
# binaries are never launched in a bare environment
# (item 10 attempt 12 hung without it).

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
    only -- the same order speculative-bench used)."""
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
    on that handle and nothing else (item 5)."""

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
    bench (loop and baseline alike) so the prompt
    treatment is identical on every call."""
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


def detokenize(base, ids):
    """POST /detokenize; returns the text or None."""
    try:
        status, resp = http_post_json(
            base + "/detokenize",
            {"tokens": [int(t) for t in ids]},
            TOKENIZE_TIMEOUT_S)
    except Exception as e:
        log("  detokenize failed on %s: %r" % (base, e))
        return None
    if status != 200 or not isinstance(resp, dict):
        return None
    content = resp.get("content")
    return content if isinstance(content, str) else None


def completion(base, prompt_ids, n_predict, timeout_s):
    """One greedy /completion with the prompt as a
    TOKEN ID LIST (never re-tokenized server-side
    from text). Returns (resp_dict, wall_seconds) or
    (None, wall_seconds) on any HTTP failure."""
    payload = {"prompt": [int(t) for t in prompt_ids],
               "n_predict": int(n_predict),
               "temperature": 0,
               "cache_prompt": False,
               "n_probs": N_PROBS}
    t0 = time.time()
    try:
        status, resp = http_post_json(
            base + "/completion", payload, timeout_s)
    except Exception as e:
        log("  completion on %s failed: %r" % (base, e))
        return None, time.time() - t0
    wall = time.time() - t0
    if status != 200 or not isinstance(resp, dict):
        log("  completion on %s: HTTP %s / non-object "
            "body" % (base, status))
        return None, wall
    return resp, wall


def resp_tokens_predicted(resp):
    n = resp.get("tokens_predicted")
    if isinstance(n, int) and not isinstance(n, bool):
        return n
    t = resp.get("timings")
    if isinstance(t, dict):
        n = t.get("predicted_n")
        if isinstance(n, (int, float)) \
                and not isinstance(n, bool):
            return int(n)
    return None


def _ids_from_probs(resp):
    """Route (2): per-token ids from
    completion_probabilities. Each entry may carry
    the selected id directly (id / token_id), or a
    probs list whose argmax entry carries it. Returns
    the id list only if EVERY generated token yields
    exactly one id; else None (fail closed)."""
    probs = resp.get("completion_probabilities")
    if not isinstance(probs, list) or not probs:
        return None
    ids = []
    for entry in probs:
        if not isinstance(entry, dict):
            return None
        tid = entry.get("token_id")
        if not isinstance(tid, int) \
                or isinstance(tid, bool):
            tid = entry.get("id")
        if not isinstance(tid, int) \
                or isinstance(tid, bool):
            plist = entry.get("probs")
            if not isinstance(plist, list) or not plist:
                return None
            best = None
            best_p = None
            for p in plist:
                if not isinstance(p, dict):
                    return None
                pid = p.get("token_id")
                if not isinstance(pid, int) \
                        or isinstance(pid, bool):
                    pid = p.get("id")
                pv = p.get("prob")
                if not isinstance(pid, int) \
                        or isinstance(pid, bool) \
                        or not isinstance(
                            pv, (int, float)) \
                        or isinstance(pv, bool):
                    return None
                if best_p is None or pv > best_p:
                    best_p = pv
                    best = pid
            tid = best
        if tid is None:
            return None
        ids.append(tid)
    n = resp_tokens_predicted(resp)
    if n is None or len(ids) != n:
        # Fail closed: an uncounted id list is never
        # trusted -- the server's own token count
        # must be present and must match exactly.
        return None
    return ids


def route_is_claim_grade(route):
    """True only for routes (1)/(2): a direct integer
    token list, or per-token ids from
    completion_probabilities. Route (3)
    (tokenize-roundtrip) is text-derived and is
    NEVER claim-grade (see header)."""
    return isinstance(route, str) and (
        route.startswith("direct:")
        or route == "completion_probabilities")


def extract_token_ids(resp, base):
    """Extract the generated TOKEN IDS from a
    /completion response via the first route that
    validates (see header). Returns (ids, route) or
    (None, reason). Text is never compared here --
    route (3) compares tokenize/detokenize
    round-trip integrity and the server's own
    tokens_predicted count, and yields IDS. Routes
    (1)/(2) fail closed when tokens_predicted is
    absent: no uncounted id list is ever trusted."""
    if not isinstance(resp, dict):
        return None, "response is not an object"
    # Route (1): direct token list.
    for key in ("tokens", "token_ids"):
        v = resp.get(key)
        if isinstance(v, list) and v and all(
                isinstance(t, int)
                and not isinstance(t, bool) for t in v):
            n = resp_tokens_predicted(resp)
            if n is not None and len(v) == n:
                return list(v), "direct:" + key
    # Route (2): completion_probabilities ids.
    ids = _ids_from_probs(resp)
    if ids:
        return ids, "completion_probabilities"
    # Route (3): server tokenizer round-trip.
    content = resp.get("content")
    n = resp_tokens_predicted(resp)
    if isinstance(content, str) and content \
            and n is not None:
        ids = tokenize(base, content)
        if ids is not None and len(ids) == n:
            back = detokenize(base, ids)
            if back is not None and back == content:
                return ids, "tokenize-roundtrip"
            return None, ("tokenize round-trip failed: "
                          "detokenize(tokenize(content)) "
                          "!= content")
        return None, ("tokenize(content) yielded %s "
                      "ids, response tokens_predicted "
                      "is %s"
                      % (None if ids is None
                         else len(ids), n))
    return None, ("no token-id route available: "
                  "response keys=%s, tokens_predicted=%s"
                  % (sorted(resp.keys()), n))


def probe_echo_route(prompt_ids):
    """Alternative verification route probe:
    OpenAI-style /v1/completions with echo + logprobs
    over a supplied token sequence. Returns a detail
    string. The route is marked usable ONLY if the
    response's logprobs token sequence aligns EXACTLY
    (position-for-position, same length, same token
    strings re-tokenizing to the supplied ids) with
    the supplied sequence -- anything less is
    recorded as unusable and never used. This probe
    is evidence; the greedy-continuation route is
    the primary route (see header)."""
    payload = {"prompt": [int(t) for t in prompt_ids],
               "max_tokens": 1, "temperature": 0,
               "echo": True, "logprobs": 1}
    try:
        status, resp = http_post_json(
            TARGET_BASE + "/v1/completions", payload,
            TARGET_REQ_TIMEOUT_S)
    except Exception as e:
        return "unusable: request failed: %r" % (e,)
    if status != 200 or not isinstance(resp, dict):
        return "unusable: HTTP %s" % status
    try:
        choice = resp["choices"][0]
        lp = choice["logprobs"]
        toks = lp["tokens"]
    except Exception:
        return ("unusable: response carries no "
                "choices[0].logprobs.tokens (keys=%s)"
                % sorted(resp.keys()))
    if not isinstance(toks, list) \
            or len(toks) != len(prompt_ids) + 1:
        return ("unusable: logprobs token count %s "
                "does not align with supplied %d ids "
                "+ 1 generated"
                % (None if not isinstance(toks, list)
                   else len(toks), len(prompt_ids)))
    # Alignment check: the echoed token strings, fed
    # back through the target's own tokenizer one
    # position at a time is not well-defined for
    # subword pieces, so alignment additionally
    # requires the joined echoed prompt text to
    # re-tokenize to exactly the supplied ids.
    joined = "".join(
        t for t in toks[:len(prompt_ids)]
        if isinstance(t, str))
    re_ids = tokenize(TARGET_BASE, joined)
    if re_ids != list(prompt_ids):
        return ("unusable: echoed prompt tokens do "
                "not re-tokenize to the supplied ids")
    return ("usable: echo+logprobs aligned over %d "
            "supplied tokens (recorded; the greedy-"
            "continuation route remains primary)"
            % len(prompt_ids))


# ---------------- the self-driven loop ----------------

def run_spec_prompt(prompt_ids, k, route_state):
    """One prompt through the self-driven loop.
    route_state carries the token-id route PINNED
    for each server at probe time; it is never
    overwritten here. Extraction is re-validated on
    EVERY call and must return the pinned route --
    a different route on any round (including a
    downgrade to route (3)) fails the prompt closed,
    and a pinned route that is not claim-grade
    (route (1)/(2) only) fails the prompt before it
    starts. The per-server route history for this
    prompt is recorded in the result dict (and
    accumulated into route_state["history"]) so the
    claim's evidence is fully traceable.
    Returns a result dict. Counts/timings are only
    claimed when status == 'ok'."""
    res = {"status": "not-run", "generated": 0,
           "proposed": 0, "accepted": 0,
           "accept_rate": None, "rounds": 0,
           "wall_s": None, "tok_s": None,
           "draft_s": 0.0, "verify_s": 0.0,
           "overhead_s": None, "detail": None,
           "generated_ids_tail": None,
           "route_history": {"draft": [],
                             "target": []}}
    expected_draft = route_state.get("draft")
    expected_target = route_state.get("target")
    for srv_label, exp_route in (
            ("draft", expected_draft),
            ("target", expected_target)):
        if not route_is_claim_grade(exp_route):
            res["status"] = "not-run"
            res["detail"] = (
                "%s server has no claim-grade pinned "
                "route (pinned=%r; route-3-only = "
                "token-level route not proven)"
                % (srv_label, exp_route))
            return res
    hist = route_state.setdefault(
        "history", {"draft": [], "target": []})
    context = list(prompt_ids)
    generated = []
    draft_s = 0.0
    verify_s = 0.0
    t0 = time.time()
    stop_reason = "target count reached"
    while len(generated) < N_GENERATE:
        if deadline_hit():
            res["status"] = "deadline"
            res["detail"] = ("soft deadline reached "
                             "mid-prompt after %d "
                             "tokens" % len(generated))
            return res
        if res["rounds"] >= MAX_ROUNDS_PER_PROMPT:
            res["status"] = "failed"
            res["detail"] = ("round cap %d reached "
                             "after %d tokens"
                             % (MAX_ROUNDS_PER_PROMPT,
                                len(generated)))
            return res
        res["rounds"] += 1
        want = min(k, N_GENERATE - len(generated))
        # --- draft proposes a block of `want` tokens ---
        dresp, dwall = completion(
            DRAFT_BASE, context, want, DRAFT_REQ_TIMEOUT_S)
        draft_s += dwall
        if dresp is None:
            res["status"] = "failed"
            res["detail"] = ("draft completion failed "
                             "in round %d" % res["rounds"])
            return res
        draft_ids, droute = extract_token_ids(
            dresp, DRAFT_BASE)
        if draft_ids is None:
            res["status"] = "failed"
            res["detail"] = ("draft token ids not "
                             "extractable in round %d: "
                             "%s" % (res["rounds"], droute))
            return res
        res["route_history"]["draft"].append(droute)
        hist["draft"].append(droute)
        if droute != expected_draft:
            res["status"] = "failed"
            res["detail"] = (
                "draft route changed in round %d: "
                "pinned=%r, got=%r -- route downgrade "
                "/ change fails this prompt closed; "
                "no speedup may be claimed from it"
                % (res["rounds"], expected_draft,
                   droute))
            return res
        draft_ids = draft_ids[:want]
        if not draft_ids:
            res["status"] = "failed"
            res["detail"] = ("draft produced zero "
                             "tokens in round %d"
                             % res["rounds"])
            return res
        res["proposed"] += len(draft_ids)
        # --- target verifies in ONE greedy pass ---
        # Ask for len(draft)+1: the extra token is the
        # bonus when the whole block accepts, and the
        # token at the first mismatch otherwise.
        tresp, twall = completion(
            TARGET_BASE, context, len(draft_ids) + 1,
            TARGET_REQ_TIMEOUT_S)
        verify_s += twall
        if tresp is None:
            res["status"] = "failed"
            res["detail"] = ("target verify completion "
                             "failed in round %d"
                             % res["rounds"])
            return res
        target_ids, troute = extract_token_ids(
            tresp, TARGET_BASE)
        if target_ids is None:
            res["status"] = "failed"
            res["detail"] = ("target token ids not "
                             "extractable in round %d: "
                             "%s" % (res["rounds"], troute))
            return res
        res["route_history"]["target"].append(troute)
        hist["target"].append(troute)
        if troute != expected_target:
            res["status"] = "failed"
            res["detail"] = (
                "target route changed in round %d: "
                "pinned=%r, got=%r -- route downgrade "
                "/ change fails this prompt closed; "
                "no speedup may be claimed from it"
                % (res["rounds"], expected_target,
                   troute))
            return res
        # --- accept the longest agreeing prefix ---
        n_accept = 0
        while n_accept < len(draft_ids) \
                and n_accept < len(target_ids) \
                and draft_ids[n_accept] \
                == target_ids[n_accept]:
            n_accept += 1
        res["accepted"] += n_accept
        append_ids = list(draft_ids[:n_accept])
        bonus = None
        if n_accept < len(target_ids):
            bonus = target_ids[n_accept]
            append_ids.append(bonus)
        if not append_ids:
            res["status"] = "failed"
            res["detail"] = ("round %d appended zero "
                             "tokens (target returned "
                             "%d ids)"
                             % (res["rounds"],
                                len(target_ids)))
            return res
        room = N_GENERATE - len(generated)
        # EOS / early stop. Appended tokens always
        # come from the accepted draft prefix (each
        # accepted token equals the target's token at
        # that position) plus the target bonus token.
        # An EOS ends this prompt ONLY when the EOS
        # token itself is among the tokens appended
        # this round:
        #  - target: tresp says stopped_eos, so the
        #    LAST target id is the EOS token; it is
        #    appended iff the appended sequence
        #    reaches it -- i.e. the whole target
        #    sequence was taken (all draft tokens
        #    accepted and the bonus is that last
        #    token, or the accepted prefix covers
        #    it). This includes EOS as the last of
        #    the requested tokens (len(target_ids)
        #    == len(draft_ids) + 1, all accepted):
        #    the old check required strictly fewer
        #    ids than requested and missed that
        #    case, generating past an in-context
        #    EOS and diverging from target-alone
        #    greedy.
        #  - draft: dresp's stopped_eos IS read here;
        #    the draft's last id is its EOS token,
        #    and it is appended iff every draft token
        #    was accepted (n_accept == len(draft_ids))
        #    -- in which case that token also equals
        #    the target's token at the same position,
        #    so target-alone greedy stops there too.
        t_stopped_eos = bool(tresp.get("stopped_eos")) \
            if isinstance(tresp, dict) else False
        d_stopped_eos = bool(dresp.get("stopped_eos")) \
            if isinstance(dresp, dict) else False
        eos_pos = None
        eos_who = None
        if t_stopped_eos and target_ids \
                and len(append_ids) >= len(target_ids):
            eos_pos = len(target_ids) - 1
            eos_who = "target"
        elif d_stopped_eos and draft_ids \
                and n_accept == len(draft_ids):
            eos_pos = len(draft_ids) - 1
            eos_who = "draft"
        append_ids = append_ids[:room]
        generated.extend(append_ids)
        context.extend(append_ids)
        if eos_pos is not None and eos_pos < len(
                append_ids):
            stop_reason = ("%s stopped_eos: EOS token "
                           "appended in verify round %d"
                           % (eos_who, res["rounds"]))
            break
    res["wall_s"] = round(time.time() - t0, 3)
    res["draft_s"] = round(draft_s, 3)
    res["verify_s"] = round(verify_s, 3)
    res["overhead_s"] = round(
        res["wall_s"] - draft_s - verify_s, 3)
    res["generated"] = len(generated)
    res["generated_ids_tail"] = generated[-8:]
    if res["proposed"] > 0:
        res["accept_rate"] = round(
            100.0 * res["accepted"] / res["proposed"], 2)
    if res["wall_s"] and res["wall_s"] > 0:
        res["tok_s"] = round(
            len(generated) / res["wall_s"], 2)
    res["status"] = "ok"
    res["detail"] = stop_reason
    return res


def run_baseline_prompt(prompt_ids,
                        expected_route=None):
    """Target-alone baseline through the TARGET
    SERVER (same prompts, greedy, N_GENERATE tokens):
    the apples-to-apples comparator for this job.
    tok/s is wall-clock AND the server's own timings
    figure is recorded alongside. When
    expected_route is given (the probe-pinned target
    route), an extraction via any other route fails
    the baseline closed -- no mid-run route change
    is invisible."""
    res = {"status": "not-run", "generated": None,
           "wall_s": None, "tok_s_wall": None,
           "tg_server": None, "detail": None}
    resp, wall = completion(
        TARGET_BASE, list(prompt_ids), N_GENERATE,
        BASELINE_REQ_TIMEOUT_S)
    if resp is None:
        res["status"] = "failed"
        res["detail"] = "baseline completion failed"
        return res
    ids, route = extract_token_ids(resp, TARGET_BASE)
    n = resp_tokens_predicted(resp)
    if ids is not None and expected_route is not None \
            and route != expected_route:
        res["status"] = "failed"
        res["detail"] = (
            "baseline target route changed: pinned=%r, "
            "got=%r -- route downgrade / change fails "
            "the baseline closed"
            % (expected_route, route))
        return res
    if ids is None and n is None:
        res["status"] = "failed"
        res["detail"] = ("baseline response carried "
                         "neither extractable token "
                         "ids (%s) nor tokens_predicted"
                         % (route,))
        return res
    res["generated"] = len(ids) if ids is not None else n
    res["wall_s"] = round(wall, 3)
    if wall > 0 and res["generated"]:
        res["tok_s_wall"] = round(
            res["generated"] / wall, 2)
    t = resp.get("timings")
    if isinstance(t, dict):
        tg = t.get("predicted_per_second")
        if isinstance(tg, (int, float)) \
                and not isinstance(tg, bool):
            res["tg_server"] = float(tg)
    res["status"] = "ok"
    res["detail"] = "token route: %s" % route
    return res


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
        "item": "10c-self-driven-draft-loop",
        "status": "not-run",
        "verdict": None,
        "k_primary": K_PRIMARY,
        "k_secondary": K_SECONDARY,
        "n_generate": N_GENERATE,
        "draft_model": None, "draft_model_size": None,
        "draft_discovery": None,
        "target_model": None, "target_model_size": None,
        "draft_binary": None, "draft_binary_route": None,
        "target_binary": str(TARGET_SERVER_EXE),
        "verify_env": None,
        "draft_device": None, "target_device": None,
        "draft_device_evidence": None,
        "target_device_evidence": None,
        "tokenizer_crosscheck": None,
        "token_id_route": None,
        "echo_route_probe": None,
        "baseline": None,
        "configs": {},
        "speedup_claimed": {},
        "stop_reports": {},
        "gpu_clock_power_start": None,
        "gpu_clock_power_end": None,
        "lm_gate": None,
        "run_dir": str(RUN_DIR),
        "elapsed_s": None,
        "item2_baseline_context": {
            "item2_tok_s": BASELINE_TG_ITEM2,
            "item10b_tok_s": BASELINE_TG_ITEM10B},
    }
    draft_srv = ServerHandle("draft", DRAFT_PORT,
                             DRAFT_BASE,
                             RUN_DIR / "draft-server.log")
    target_srv = ServerHandle("target", TARGET_PORT,
                              TARGET_BASE,
                              RUN_DIR / "target-server.log")
    try:
        log("=== SELF-DRIVEN DRAFT LOOP (item 10c) ===")
        log("  draft: Qwen3.5-4B on 5700 XT (Vulkan "
            "fork llama-server); target: Qwen3.8-27B "
            "IQ4_XS on 9070 XT (our llama-server, "
            "ROCm); K=%d primary, K=%d secondary if "
            "budget allows; %d tokens/prompt"
            % (K_PRIMARY, K_SECONDARY, N_GENERATE))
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
                "the loop does not compete for VRAM."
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
                "(draft: %s; target: %s). No numbers "
                "from this run are trusted."
                % (d_ev, t_ev))
            log(summary["verdict"])
            return summary

        # --- tokenizer cross-check (same family) ---
        probe_text = "The quick brown fox 5700 9070."
        d_probe = tokenize(DRAFT_BASE, probe_text)
        t_probe = tokenize(TARGET_BASE, probe_text)
        if d_probe is None or t_probe is None:
            summary["tokenizer_crosscheck"] = (
                "tokenize probe failed (draft=%s, "
                "target=%s)"
                % (d_probe is not None,
                   t_probe is not None))
            summary["verdict"] = (
                "NOT-RUN: /tokenize did not yield int "
                "token ids on both servers; the loop "
                "works in token ids and cannot start. "
                "%s" % summary["tokenizer_crosscheck"])
            log(summary["verdict"])
            return summary
        if d_probe != t_probe:
            summary["tokenizer_crosscheck"] = (
                "MISMATCH on probe text: draft %s vs "
                "target %s" % (d_probe, t_probe))
            summary["verdict"] = (
                "NOT-RUN: draft and target tokenizers "
                "DISAGREE on the probe text -- token "
                "ids are not interchangeable, so "
                "token-level acceptance is impossible "
                "with this pair. %s"
                % summary["tokenizer_crosscheck"])
            log(summary["verdict"])
            return summary
        prompt_ids = {}
        cross_ok = True
        for pname, ptext in PROMPTS:
            di = tokenize(DRAFT_BASE, ptext)
            ti = tokenize(TARGET_BASE, ptext)
            if di is None or ti is None or di != ti:
                cross_ok = False
                log("  tokenizer cross-check FAILED "
                    "for prompt %s" % pname)
                break
            prompt_ids[pname] = ti
        summary["tokenizer_crosscheck"] = (
            "identical token ids on probe text and "
            "all %d prompts" % len(PROMPTS)) if cross_ok \
            else "prompt-level mismatch (see log)"
        if not cross_ok:
            summary["verdict"] = (
                "NOT-RUN: draft/target tokenizers "
                "disagree on a fixed prompt; token-"
                "level acceptance is impossible with "
                "this pair.")
            log(summary["verdict"])
            return summary
        log("  tokenizer cross-check: %s"
            % summary["tokenizer_crosscheck"])
        progress("tokenizer", "identical")

        # --- token-id route probe (the crux) ---
        # A short greedy completion on EACH server;
        # ids must extract by a validated route, and
        # detokenize(ids) must reproduce the content.
        route_state = {"draft": None, "target": None,
                       "history": {"draft": [],
                                   "target": []}}
        probe_fail = None
        for label, base in (("draft", DRAFT_BASE),
                            ("target", TARGET_BASE)):
            presp, _w = completion(
                base, prompt_ids["code"][:16], 4,
                TARGET_REQ_TIMEOUT_S)
            if presp is None:
                probe_fail = ("%s probe completion "
                              "failed" % label)
                break
            pids, proute = extract_token_ids(presp, base)
            if pids is None:
                probe_fail = ("%s server: %s"
                              % (label, proute))
                break
            back = detokenize(base, pids)
            content = presp.get("content")
            if back is None \
                    or not isinstance(content, str) \
                    or not content \
                    or back != content:
                # Fail closed: an empty or absent
                # content makes the detokenize
                # cross-check vacuous, so such a probe
                # response cannot validate any route.
                probe_fail = (
                    "%s server: route %s extracted ids "
                    "but the detokenize cross-check "
                    "cannot validate them (content "
                    "empty/absent or detokenize(ids) "
                    "does not reproduce the response "
                    "content)"
                    % (label, proute))
                break
            if not route_is_claim_grade(proute):
                # Route (3) only: re-tokenized text
                # does not prove the sampler's emitted
                # token sequence. Recorded as evidence;
                # this server's runs are NOT-RUN /
                # no-claim.
                probe_fail = (
                    "%s server: ids available ONLY via "
                    "route (3) tokenize-roundtrip -- "
                    "route-3-only = token-level route "
                    "not proven (re-tokenization yields "
                    "the canonical segmentation, not "
                    "necessarily the sampler's emitted "
                    "sequence); no claim-grade route "
                    "(1)/(2) validated"
                    % label)
                break
            route_state[label] = proute
            log("  %s token-id route validated: %s "
                "(probe ids=%s)" % (label, proute, pids))
        summary["token_id_route"] = dict(route_state)
        if probe_fail is not None:
            summary["verdict"] = (
                "NOT-RUN: no token-level verification "
                "route verified on the live servers. "
                "Probe evidence: %s. Acceptance is "
                "never faked from generated text, so "
                "the loop does not run."
                % probe_fail)
            log(summary["verdict"])
            return summary
        # Alternative route evidence (recorded; the
        # greedy-continuation route above is primary).
        summary["echo_route_probe"] = probe_echo_route(
            prompt_ids["code"][:16])
        log("  echo+logprobs route probe: %s"
            % summary["echo_route_probe"])
        progress("route-probe",
                 "%s/%s" % (route_state["draft"],
                            route_state["target"]))

        # --- baseline: target alone, same job ---
        baseline = {}
        base_ok = True
        for pname, _pt in PROMPTS:
            if deadline_hit():
                base_ok = False
                baseline[pname] = {
                    "status": "not-run: soft deadline"}
                continue
            r = run_baseline_prompt(
                prompt_ids[pname],
                expected_route=route_state["target"])
            baseline[pname] = r
            log("  [baseline/%s] generated=%s wall=%ss "
                "tok/s(wall)=%s tg(server)=%s status=%s"
                % (pname, r["generated"], r["wall_s"],
                   r["tok_s_wall"], r["tg_server"],
                   r["status"]))
            if r["status"] != "ok":
                base_ok = False
            progress_at("baseline", len(baseline),
                        len(PROMPTS), pname)
        base_toks = [r["tok_s_wall"] for r in
                     baseline.values()
                     if r.get("tok_s_wall")]
        base_mean = round(sum(base_toks) / len(base_toks),
                          2) if base_toks else None
        summary["baseline"] = {
            "prompts": baseline,
            "mean_tok_s_wall": base_mean,
            "complete": bool(base_ok and base_mean)}
        progress("baseline-done", str(base_mean))

        # --- speculative configs: K=4 first. The
        # K=8 budget decision is taken ONLY after
        # the K=4 config has run, inside its loop
        # iteration below (see the end of the loop
        # body): K=8 is appended to configs_to_run
        # only if >= SECONDARY_MIN_REMAINING_S of
        # soft-deadline budget remains AT THAT
        # POINT. Nothing about K=8 is decided here,
        # before K=4 has run. ---
        configs_to_run = [K_PRIMARY]
        for k in configs_to_run:
            cfg = {"k": k, "prompts": {},
                   "status": "not-run",
                   "mean_tok_s": None,
                   "total_proposed": 0,
                   "total_accepted": 0,
                   "accept_rate": None}
            all_ok = True
            for pname, _pt in PROMPTS:
                if deadline_hit():
                    cfg["prompts"][pname] = {
                        "status": "not-run: soft "
                                  "deadline"}
                    all_ok = False
                    continue
                r = run_spec_prompt(prompt_ids[pname],
                                    k, route_state)
                cfg["prompts"][pname] = r
                cfg["total_proposed"] += r["proposed"]
                cfg["total_accepted"] += r["accepted"]
                log("  [K=%d/%s] generated=%s "
                    "accepted=%s/%s (%s%%) tok/s=%s "
                    "draft=%ss verify=%ss overhead=%ss "
                    "status=%s (%s)"
                    % (k, pname, r["generated"],
                       r["accepted"], r["proposed"],
                       r["accept_rate"], r["tok_s"],
                       r["draft_s"], r["verify_s"],
                       r["overhead_s"], r["status"],
                       r["detail"]))
                if r["status"] != "ok":
                    all_ok = False
                progress_at("loop-K%d" % k,
                            len(cfg["prompts"]),
                            len(PROMPTS), pname)
            toks = [r["tok_s"] for r in
                    cfg["prompts"].values()
                    if r.get("tok_s")]
            if toks:
                cfg["mean_tok_s"] = round(
                    sum(toks) / len(toks), 2)
            if cfg["total_proposed"] > 0:
                cfg["accept_rate"] = round(
                    100.0 * cfg["total_accepted"]
                    / cfg["total_proposed"], 2)
            cfg["status"] = "ok" if all_ok else "incomplete"
            cfg["token_id_route"] = {
                "draft": route_state.get("draft"),
                "target": route_state.get("target")}
            cfg["route_history"] = {
                srv: list(routes) for srv, routes in
                route_state.get("history", {}).items()}
            summary["configs"][str(k)] = cfg
            # Speedup gate: real token-level acceptance
            # on EVERY prompt + completed baseline +
            # claim-grade pinned routes with a route
            # history that never deviates from them
            # (route (3) anywhere = no claim, ever).
            routes_ok = (
                route_is_claim_grade(
                    route_state.get("draft"))
                and route_is_claim_grade(
                    route_state.get("target"))
                and all(
                    r == route_state.get("draft")
                    for r in cfg["route_history"].get(
                        "draft", []))
                and all(
                    r == route_state.get("target")
                    for r in cfg["route_history"].get(
                        "target", []))
                and all(
                    r.get("route_history", {}).get(
                        "draft")
                    and r.get("route_history", {}).get(
                        "target")
                    for r in cfg["prompts"].values()
                    if isinstance(r, dict)
                    and r.get("status") == "ok"))
            claimed = False
            ratio = None
            if cfg["status"] == "ok" \
                    and summary["baseline"]["complete"] \
                    and cfg["mean_tok_s"] \
                    and base_mean \
                    and routes_ok:
                claimed = True
                ratio = round(
                    cfg["mean_tok_s"] / base_mean, 3)
            summary["speedup_claimed"][str(k)] = {
                "claimed": claimed,
                "ratio_vs_injob_baseline": ratio,
                "reason": None if claimed else (
                    "config status=%s, baseline "
                    "complete=%s, claim-grade pinned "
                    "routes held on every round=%s -- "
                    "no speedup claimed"
                    % (cfg["status"],
                       summary["baseline"]["complete"],
                       routes_ok))}
            progress("config-K%d" % k,
                     "claimed=%s" % claimed)
            # K=8 budget decision, taken HERE -- after
            # the K=4 config has completed -- by
            # re-checking the remaining soft-deadline
            # budget at this moment. Appending to
            # configs_to_run while iterating extends
            # this loop to the K=8 config.
            if k == K_PRIMARY:
                remaining_now = (
                    SOFT_DEADLINE_S - elapsed())
                if not deadline_hit() and remaining_now \
                        >= SECONDARY_MIN_REMAINING_S:
                    configs_to_run.append(K_SECONDARY)
                    log("  K=%d decision (taken after "
                        "the K=%d config completed): "
                        "remaining budget %.0fs >= %ds "
                        "reserve -- K=%d will run"
                        % (K_SECONDARY, K_PRIMARY,
                           remaining_now,
                           SECONDARY_MIN_REMAINING_S,
                           K_SECONDARY))
                else:
                    log("  K=%d decision (taken after "
                        "the K=%d config completed): "
                        "remaining budget %.0fs < %ds "
                        "reserve -- K=%d skipped"
                        % (K_SECONDARY, K_PRIMARY,
                           remaining_now,
                           SECONDARY_MIN_REMAINING_S,
                           K_SECONDARY))
                    summary["configs"][
                        str(K_SECONDARY)] = {
                        "status": (
                            "not-run: insufficient "
                            "soft-deadline budget, "
                            "decided after the K=%d "
                            "config completed "
                            "(remaining %.0fs < %ds "
                            "reserve at decision time)"
                            % (K_PRIMARY, remaining_now,
                               SECONDARY_MIN_REMAINING_S))}

        # --- verdict ---
        k4 = summary["configs"].get(str(K_PRIMARY), {})
        sp4 = summary["speedup_claimed"].get(
            str(K_PRIMARY), {})
        if k4.get("status") == "ok" and sp4.get("claimed"):
            summary["status"] = "ok"
            summary["verdict"] = (
                "SELF-DRIVEN LOOP MEASURED (K=%d): "
                "mean %.2f tok/s vs in-job target-alone "
                "server baseline %.2f tok/s = %.3fx; "
                "token-level acceptance %.2f%% "
                "(%d/%d draft tokens) measured on "
                "every prompt via token-id route "
                "draft=%s target=%s. %s"
                % (K_PRIMARY, k4["mean_tok_s"], base_mean,
                   sp4["ratio_vs_injob_baseline"],
                   k4["accept_rate"],
                   k4["total_accepted"],
                   k4["total_proposed"],
                   route_state["draft"],
                   route_state["target"],
                   "FASTER than baseline."
                   if sp4["ratio_vs_injob_baseline"] > 1
                   else "NOT faster than baseline -- "
                        "the loop works, the win does "
                        "not (reported honestly)."))
        elif k4.get("status") == "ok":
            summary["status"] = "ok-no-claim"
            summary["verdict"] = (
                "LOOP RAN (K=%d) with token-level "
                "acceptance measured on every prompt "
                "(rate %s%%), but NO SPEEDUP CLAIMED: "
                "%s. Loop mean tok/s=%s, in-job "
                "baseline mean tok/s=%s."
                % (K_PRIMARY, k4.get("accept_rate"),
                   sp4.get("reason"),
                   k4.get("mean_tok_s"), base_mean))
        else:
            summary["status"] = "incomplete"
            summary["verdict"] = (
                "NO SPEEDUP CLAIMED: the K=%d config "
                "did not complete on every prompt "
                "(status=%s); per-prompt detail is in "
                "RESULT_JSON. Baseline mean tok/s=%s."
                % (K_PRIMARY, k4.get("status"),
                   base_mean))
        log(summary["verdict"])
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
        log("=== SELF-DRIVEN DRAFT LOOP DONE "
            "(status=%s) ===" % summary["status"])


if __name__ == "__main__":
    main()
    sys.exit(0)
