# crash-diagnostics-r2.py
#
# Joe Link job: CRASH DIAGNOSTICS ROUND 2 for the
# RX 5700 XT rolling queue, PANEL TEST item P2.
#
# DIAGNOSIS ONLY. This script makes NO bench
# verdict and NO speedup claim. Its only job is to
# isolate WHICH init call crashes when
# llama-speculative loads the official MTP draft
# sidecar with --spec-type draft-mtp.
#
# Established evidence (not re-litigated here):
#   - llama-speculative (lemonade-b1392 build AND
#     our own from-source build) crashes with
#     rc=3221225477 (access violation 0xC0000005)
#     in llama.dll via llama_init_from_model /
#     common_fit_params when loading the official
#     MTP draft sidecar (mtp-Qwen3.8-27B-Q4_0.gguf,
#     1,369,590,656 bytes, 18 tensors incl. 4 nextn,
#     vocab 248320, arch qwen35) with
#     --spec-type draft-mtp. Items 3b/3c and test 45
#     of the goal Test Record document this.
#   - Target = Qwen3.8-27B IQ4_XS on the 9070 XT;
#     baseline target-alone via llama-cli = 38.09
#     tok/s (item 2) and works fine.
#   - The fit-off hypothesis was REJECTED (item
#     3c): the crash persists with --fit off, so
#     no fit flag is varied here.
#
# ARMS (each a separate bounded subprocess run
# with its own captured output + rc; every flag
# spelling is runtime-verified from the binary's
# own --help with token-boundary matching, and an
# arm whose flags cannot be verified is not-run
# with the reason recorded -- never guessed):
#   1 cpu-spec : llama-speculative, -ngl 0 (no GPU
#                layers), target + MTP sidecar +
#                --spec-type draft-mtp (only if
#                verified), ONE short prompt,
#                -n 16. If this does NOT crash, the
#                crash is GPU-path-specific; if it
#                crashes identically, the crash is
#                in model init logic.
#   2 gpu-verbose : the GPU draft-mtp run most
#                likely to reproduce the known
#                crash (target + sidecar, both on
#                the 9070 XT), with the most
#                verbose logging the binary's
#                --help verifies, so the output
#                names the last successful init
#                step before the crash.
#   3 sidecar-alone : the sidecar GGUF as the MAIN
#                model in llama-cli (single-turn,
#                non-interactive flag verified
#                from --help), tiny -n. Does the
#                sidecar file itself load at all
#                outside the draft path?
#   4 classic-draft : llama-speculative, target +
#                Qwen3.5-4B-UD-Q4_K_XL.gguf as a
#                classic (non-MTP) draft, WITHOUT
#                draft-mtp. Does the classic
#                speculative path init without
#                crashing? (Judgment call: if the
#                value draft-simple verifies in
#                --help it is passed explicitly;
#                otherwise --spec-type is omitted
#                entirely, which is the classic
#                default. draft-mtp is never passed
#                on this arm either way. Draft and
#                target both pin to the 9070 XT:
#                this arm isolates init, it is not
#                a cross-card bench.)
#
# VERDICT CATEGORIES (stated BEFORE any run; the
# verdict follows mechanically from the arm
# records by the decision table in verdict_for(),
# first matching rule wins):
#   - "crash isolated to draft init"
#   - "crash isolated to target init"
#   - "crash is GPU-path-only (CPU arm survives)"
#   - "crash reproduces in all speculative arms
#      incl. classic draft"
#   - "sidecar itself unloadable"
#   - "indeterminate" (with the reasons recorded)
# Decision table (arm status words: ok = rc 0,
# crash = rc carries the 0xC0000005 signature,
# failed = any other non-zero rc, timeout,
# not-run = never launched, reason recorded):
#   R1 arm 3 ran and did not complete (crash /
#      failed / timeout)
#        -> sidecar itself unloadable
#   R2 arm 1 is ok AND any GPU speculative arm
#      (2 or 4) crashed
#        -> crash is GPU-path-only (CPU arm
#           survives)
#   R3 arms 1, 2 and 4 all crashed
#        -> crash reproduces in all speculative
#           arms incl. classic draft
#   R4 arms 1 and 2 crashed, arm 4 is ok, and
#      arm 3 is ok
#        -> crash isolated to draft init (the
#           MTP draft path: target init and
#           classic draft init both completed in
#           arm 4, and arm 3 showed the sidecar
#           file itself loads as a main model)
#   R5 a crashing speculative arm's output shows
#      a completed draft-init marker (see
#      draft_init_completed) and an init line
#      positioned AFTER that marker explicitly
#      naming the target / main model stage (an
#      explicit target or main-model token is
#      required; a generic llama_init or
#      llama_context mention alone does NOT
#      qualify, as those entry points serve
#      both models)
#        -> crash isolated to target init
#   R6 anything else (incl. any arm not-run, any
#      timeout without the crash signature, or a
#      pattern no rule above matches)
#        -> indeterminate, reasons recorded
#
# House rules honoured:
#   - LM Studio gate FAIL-CLOSED (proven gate
#     copied from mtp-sidecar-bench.py): clear
#     only on a well-formed 200 with no model
#     loaded, OR a definitive connection-refused
#     on 127.0.0.1:1298 (LM Studio not running).
#     Loaded OR indeterminate aborts clean
#     (exit 0, RESULT_JSON, verdict not-run)
#     before any child run. Nothing in LM Studio
#     or Unsloth is ever touched.
#   - Devices verified BY NAME from each binary's
#     own --list-devices; indexes are never
#     assumed. GPU arms pin the 9070 XT by the
#     device id mapped by name in THIS run.
#   - Environment header: versions, binary paths,
#     file names AND sizes.
#   - GPU clock/power at start AND end, with an
#     explicit "unavailable: ..." string when no
#     SMI route exists -- never a bare None in
#     RESULT_JSON.
#   - RESULT_JSON emitted on EVERY path,
#     including the top-level crash guard.
#   - Per-arm records carry rc, the crash
#     signature flag (rc == 3221225477 /
#     0xC0000005), and the extracted last-init-
#     step evidence (tail lines + last init-stage
#     lines, for target and draft init alike).
#   - PROGRESS lines throughout.
#   - subprocess.run only, argv form, stdin
#     DEVNULL for every child; only children this
#     script spawns are ever waited on (via the
#     run timeout). No process control of any
#     other process, ever.
#   - Soft deadline 3600 s; per-run timeout
#     600 s -- both well under the Joe Link
#     agent's 7200 s hard cap.
#   - Writes confined to this job's own run
#     folder (RUN_DIR: a timestamped folder
#     beside this script, which Joe Link places
#     in the job's own staging/output area): the
#     single summary JSON mirror of RESULT_JSON.
#     No downloads, no installs, no ship path,
#     catalog value None.
#   - Parent is stdlib only. ASCII only.
import errno
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BUILD = Path(r"D:\YourProject\moe-arm2\lemonade-b1392\build")
SPEC_EXE = BUILD / "llama-speculative.exe"
CLI_EXE = BUILD / "llama-cli.exe"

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

# The official MTP sidecar is already on disk in
# the LM Studio Qwen3.8-27B-GGUF folder (the
# TARGET_FALLBACK folder). This script never
# downloads or writes it; it only reads its size
# for the env header and passes its path.
SIDECAR_NAME = "mtp-Qwen3.8-27B-Q4_0.gguf"
SIDECAR_PATH = TARGET_FALLBACK.parent / SIDECAR_NAME
SIDECAR_EXPECTED_SIZE = 1369590656

# Classic draft: the file item 2b found on disk,
# at the exact path speculative-bench.py uses.
DRAFT_MODEL = Path(
    r"C:\Users\coryo\.cache\huggingface\hub"
    r"\models--unsloth--Qwen3.5-4B-MTP-GGUF\snapshots"
    r"\86835bf9949e4d14d6860f7910b1340ad4f271a9"
    r"\Qwen3.5-4B-UD-Q4_K_XL.gguf")

LM_BASE = "http://127.0.0.1:1298"
CRASH_RC = 3221225477          # 0xC0000005
CRASH_RC_SIGNED = -1073741819  # same code, signed
N_CPU = 16
N_GPU = 16
N_ALONE = 8
CTX = 4096
RUN_TIMEOUT = 600
HELP_TIMEOUT = 60
SOFT_DEADLINE_S = 3600
START = time.time()

RUN_DIR = Path(__file__).resolve().parent / (
    "run-crash-diagnostics-r2-"
    + time.strftime("%Y%m%d-%H%M%S"))

PROMPT = ("Write a Python function that computes "
          "the nth Fibonacci number iteratively:")

# Non-interactive flag spellings for llama-cli, in
# preference order (copied from
# speculative-bench.py). NONE is assumed: a
# spelling is used only if pick_flag verifies it
# (token-boundary match) in llama-cli's --help.
NONINTERACTIVE_CANDIDATES = [
    "--no-conversation", "-no-cnv",
    "--single-turn", "-st", "--no-cnv"]
# Verbosity spellings, boolean only, preference
# order (same candidates as the prior items).
VERBOSITY_CANDIDATES = ["--verbose", "-v"]

TOTAL_ARMS = 4
ARM_COUNTER = [0]

# Global summary, mutated as the run proceeds and
# emitted as RESULT_JSON on EVERY path (incl. the
# crash guard in __main__).
SUMMARY = {
    "item": "P2-crash-diagnostics-r2",
    "diagnosis_only": True,
    "catalog": None,
    "env": {},
    "lm_gate": "not-checked",
    "gpu_clock_power_start": "not-sampled",
    "gpu_clock_power_end": "not-sampled",
    "arms": [],
    "verdict": "not-run",
    "verdict_rule": "none",
    "verdict_reasons": [],
}


def log(msg=""):
    print(msg, flush=True)


def progress(label, done, total, value):
    print("PROGRESS label=%s done=%d total=%d value=%s"
          % (label, done, total, value), flush=True)


def elapsed():
    return time.time() - START


def deadline_hit():
    return elapsed() > SOFT_DEADLINE_S


def emit_result():
    """Emit RESULT_JSON; on serialise failure fall
    back to a minimal line so this job never ends
    silently."""
    try:
        log("RESULT_JSON " + json.dumps(SUMMARY))
        return
    except Exception as e:
        log("  emit_result: summary failed to "
            "serialise: %r" % (e,))
    try:
        log("RESULT_JSON " + json.dumps({
            "item": "P2-crash-diagnostics-r2",
            "verdict": "indeterminate",
            "verdict_reasons": [
                "RESULT_JSON serialise error in "
                "parent"]}))
    except Exception:
        print("RESULT_JSON verdict=indeterminate",
              flush=True)


def write_summary_mirror():
    """The script's only write: a JSON mirror of
    RESULT_JSON inside its own run folder."""
    try:
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        path = RUN_DIR / "summary.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(SUMMARY, f, indent=2)
        log("  summary mirror written: %s" % path)
    except Exception as e:
        log("  summary mirror write failed: %r" % (e,))


# ---------------- LM Studio gate ----------------

def lm_loaded_models():
    """Fail-closed LM Studio gate check (copied
    from mtp-sidecar-bench.py).

    Returns (status, detail), status one of:
      "loaded"        -- a model is loaded; detail
                         is the list of loaded ids.
      "clear"         -- positively established
                         that no model is loaded
                         (well-formed 200 with no
                         loaded model, or LM Studio
                         definitively not running).
      "indeterminate" -- state cannot be
                         established; callers MUST
                         abort on this.

    A connection-refused error on the LM Studio
    port counts as "clear" (not running): LM
    Studio serves its API from that exact loopback
    port, so a refusal means no process is
    listening there at all, hence no LM Studio
    model can be loaded. Every other failure --
    any HTTP error status, a timeout, a malformed
    or structurally unexpected response, or any
    other exception -- is ambiguous and therefore
    "indeterminate", never "clear".
    """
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
            "LM Studio API unreachable, state "
            "unknown: %r" % (e,))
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
    """Run one child process this script spawned
    and capture combined output. subprocess.run's
    timeout ends only that child -- nothing else
    on the machine is ever touched. stdin is
    DEVNULL for every child, so no child can
    block on console input."""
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
    """True if `spelling` appears in the help text
    as a standalone token (start-of-token boundary
    on the left, non-word char or end on the
    right), so e.g. '-m' does not match inside
    '--model'. Copied from speculative-bench.py."""
    pat = r"(?<![\w-])" + re.escape(spelling) + r"(?![\w-])"
    return re.search(pat, help_text) is not None


def pick_flag(help_text, candidates, what):
    """Return the first candidate spelling verified
    in the help text, or None (caller fails
    closed)."""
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


def verify_flags(help_text, label, keys):
    """Verify the flag spellings named in `keys`
    from ONE binary's own --help (fail-closed: an
    unverifiable spelling comes back None)."""
    table = {
        "model": (["-m", "--model"], "target model"),
        "md": (["-md", "--model-draft"], "draft model"),
        "prompt": (["-p", "--prompt"], "prompt"),
        "n": (["-n", "--n-predict", "--predict"],
              "n-predict"),
        "dev": (["-dev", "--device"], "target device"),
        "devd": (["--device-draft", "-devd",
                  "--draft-device",
                  "--spec-draft-device",
                  "--spec-device-draft"],
                 "draft device"),
        "ngl": (["-ngl", "--gpu-layers",
                 "--n-gpu-layers"], "gpu layers"),
        "ctx": (["-c", "--ctx-size"], "context size"),
        "sm": (["-sm", "--split-mode"], "split mode"),
        "spec": (["--spec-type"], "spec type"),
    }
    out = {}
    for key in keys:
        cands, what = table[key]
        out[key] = pick_flag(help_text, cands,
                             label + " " + what)
    return out


# ---------------- device enumeration ----------------

def list_devices(exe):
    """Parse the binary's --list-devices into
    {device_id_token: name}. Lines look like
    'ROCm0: AMD Radeon RX 9070 XT (16304 MiB)'.
    Devices are matched BY NAME by the caller;
    indexes are never assumed."""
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


# ---------------- GPU clock / power ----------------

def find_smi_exes():
    """SMI executables, best first: PATH first,
    then the known project venv locations (the
    pattern from canary-rescore.py)."""
    found = []
    for name in ("amdsmi.exe", "rocm-smi.exe",
                 "amdsmi", "rocm-smi"):
        w = shutil.which(name)
        if w and w not in found:
            found.append(w)
    for root in (r"D:\YourProject\gpu-driver-research"
                 r"\windows\gfx1010-test\venv-gfx1010",
                 r"D:\YourProject\moe-arm2\venv-rocm10"):
        for rel in (r"Lib\site-packages\_rocm_sdk_core"
                    r"\bin\amdsmi.exe",
                    r"Lib\site-packages\_rocm_sdk_core"
                    r"\bin\rocm-smi.exe",
                    r"Scripts\amdsmi.exe",
                    r"Scripts\rocm-smi.exe"):
            p = os.path.join(root, rel)
            if os.path.exists(p) and p not in found:
                found.append(p)
    return found


def sample_gpu_state(tag):
    """GPU clock/power snapshot as a STRING --
    always an explicit value, never None."""
    log("--- GPU clock/power state (%s) ---" % tag)
    exes = find_smi_exes()
    if not exes:
        msg = ("unavailable: no amdsmi/rocm-smi "
               "executable found on PATH or in the "
               "known project venvs; clock + power "
               "state cannot be sampled on this run")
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
                captured.append("%s %s rc=%s: %s"
                                % (exe, sub, rc,
                                   body[:400]))
            else:
                log("    (no output)")
    if captured:
        return "captured: " + " | ".join(captured)
    msg = ("unavailable: amdsmi/rocm-smi executables "
           "were found but produced no clock/power "
           "output")
    log("  GPU clock/power: %s" % msg)
    return msg


# ---------------- env header ----------------

def file_record(path):
    try:
        if path.is_file():
            return {"path": str(path),
                    "name": path.name,
                    "size": path.stat().st_size,
                    "exists": True}
    except Exception as e:
        return {"path": str(path), "name": path.name,
                "size": "unavailable: stat failed: %r"
                % (e,), "exists": False}
    return {"path": str(path), "name": path.name,
            "size": "unavailable: file not present",
            "exists": False}


def log_env_header(target):
    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "script": Path(__file__).name,
        "build_dir": str(BUILD),
        "spec_binary": file_record(SPEC_EXE),
        "cli_binary": file_record(CLI_EXE),
        "target": file_record(target)
        if target is not None else {
            "path": "none found", "name": "none",
            "size": "unavailable: no target GGUF "
                    "exists", "exists": False},
        "sidecar": file_record(SIDECAR_PATH),
        "sidecar_expected_size": SIDECAR_EXPECTED_SIZE,
        "classic_draft": file_record(DRAFT_MODEL),
        "run_dir": str(RUN_DIR),
        "soft_deadline_s": SOFT_DEADLINE_S,
        "run_timeout_s": RUN_TIMEOUT,
        "crash_rc_expected": CRASH_RC,
    }
    SUMMARY["env"] = env
    log("=== ENV HEADER ===")
    log("  python %s on %s"
        % (env["python"], env["platform"]))
    for key in ("spec_binary", "cli_binary", "target",
                "sidecar", "classic_draft"):
        rec = env[key]
        log("  %s: %s (name=%s, size=%s, exists=%s)"
            % (key, rec["path"], rec["name"],
               rec["size"], rec["exists"]))
    if env["sidecar"]["exists"] and isinstance(
            env["sidecar"]["size"], int) and \
            env["sidecar"]["size"] != SIDECAR_EXPECTED_SIZE:
        log("  NOTE: sidecar size %d differs from "
            "the established %d bytes; the actual "
            "size is recorded and the arms still "
            "run against the file as found."
            % (env["sidecar"]["size"],
               SIDECAR_EXPECTED_SIZE))
    log("  run dir (the only writable location): %s"
        % RUN_DIR)
    return env


# ---------------- crash / init evidence ----------------

def is_crash_rc(rc):
    """True if rc carries the 0xC0000005 access-
    violation signature (either signedness)."""
    if rc is None:
        return False
    if rc in (CRASH_RC, CRASH_RC_SIGNED):
        return True
    try:
        return (rc & 0xFFFFFFFF) == 0xC0000005
    except Exception:
        return False


# Init-stage needles: a line naming any of these
# is an init-stage line for evidence extraction.
INIT_NEEDLES = ("llama_model", "llama_context",
                "llama_init", "common_fit_params",
                "fit_params", "load", "init",
                "draft", "spec", "mtp", "nextn",
                "tensor", "vocab", "token_embd",
                "kv cache", "kv_cache", "context",
                "model:")


def extract_init_evidence(out):
    """Extract the last-init-step evidence from one
    arm's captured output: the overall tail lines
    plus the last init-stage lines (the lines that
    name a load/init/draft/target stage). This is
    what arm 2's verbose logging exists to
    produce: the last successful init step before
    the crash point, for target and draft init
    alike."""
    lines = [ln.rstrip() for ln in out.splitlines()
             if ln.strip()]
    init_lines = [ln for ln in lines
                  if any(n in ln.lower()
                         for n in INIT_NEEDLES)]
    return {
        "tail_lines": lines[-15:],
        "last_init_lines": init_lines[-10:],
        "last_init_line": init_lines[-1]
        if init_lines else "unavailable: no "
        "init-stage line in the captured output",
    }


def draft_init_completed_pos(out):
    """Character offset just past the end of an
    explicit draft-init completion marker in the
    output, or -1 when no such marker is present
    (used by verdict rule R5). Absence is -1,
    never guessed. The position lets R5 require
    that a target-stage init line occur AFTER
    the draft stage completed, not merely
    somewhere in the whole output."""
    pats = (r"draft[^\n]{0,60}(loaded|ready|"
            r"initialized|init done|context created)",
            r"(loaded|ready)[^\n]{0,40}draft")
    for pat in pats:
        m = re.search(pat, out, re.IGNORECASE)
        if m:
            return m.end()
    return -1


def draft_init_completed(out):
    """True only on an explicit draft-init
    completion marker in the output (used by
    verdict rule R5). Absence is False, never
    guessed."""
    return draft_init_completed_pos(out) >= 0


# Explicit target / main-model stage tokens for
# R5. Generic entry-point names such as
# llama_init or llama_context are deliberately
# NOT in this list: they serve both the draft
# and the target model, so they cannot name
# the target stage on their own.
TARGET_STAGE_TOKENS = ("target", "main model",
                       "main-model", "main_model")


def target_init_line_after_draft(out):
    """Return the first init-stage line that
    occurs AFTER the draft-init completion
    marker and explicitly names the target /
    main model stage (a TARGET_STAGE_TOKENS
    token), or an empty string when there is no
    such line. Lines at or before the marker,
    and lines naming only the draft stage, do
    not qualify."""
    pos = draft_init_completed_pos(out)
    if pos < 0:
        return ""
    # Start on the next line after the marker,
    # so the remainder of the marker's own line
    # is never mistaken for a later init line.
    nl = out.find("\n", pos)
    after = out[nl + 1:] if nl >= 0 else ""
    for line in after.splitlines():
        low = line.lower()
        if not any(n in low for n in INIT_NEEDLES):
            continue
        if "draft" in low:
            continue
        if any(tok in low
               for tok in TARGET_STAGE_TOKENS):
            return line.strip()
    return ""


# ---------------- one diagnostic arm ----------------

def not_run_arm(arm_id, label, reason):
    log("=== ARM %s not-run: %s" % (arm_id, reason))
    rec = {"arm": arm_id, "label": label,
           "status": "not-run", "rc": "not-run",
           "crash_signature": False,
           "reason": reason,
           "draft_init_completed": False,
           "draft_init_completed_pos": -1,
           "target_init_line_after_draft": "",
           "init_evidence": {
               "tail_lines": [],
               "last_init_lines": [],
               "last_init_line": "unavailable: "
               "arm not run"}}
    SUMMARY["arms"].append(rec)
    return rec


def run_arm(arm_id, label, exe, args):
    """Run ONE diagnostic arm as a single bounded
    subprocess and record rc, the crash signature,
    and the extracted last-init-step evidence."""
    ARM_COUNTER[0] += 1
    progress("arms", ARM_COUNTER[0], TOTAL_ARMS,
             arm_id)
    log("=== ARM %s: %s ===" % (arm_id, label))
    log("  cmd: %s %s" % (exe.name, " ".join(args)))
    rec = {"arm": arm_id, "label": label,
           "status": "not-run", "rc": "not-run",
           "crash_signature": False, "reason": "",
           "draft_init_completed": False,
           "draft_init_completed_pos": -1,
           "target_init_line_after_draft": "",
           "init_evidence": {}}
    if deadline_hit():
        rec["reason"] = ("soft deadline %ds reached "
                         "before this arm"
                         % SOFT_DEADLINE_S)
        rec["init_evidence"] = {
            "tail_lines": [], "last_init_lines": [],
            "last_init_line": "unavailable: arm not "
            "run (deadline)"}
        log("  %s" % rec["reason"])
        SUMMARY["arms"].append(rec)
        return rec
    rc, out = run_capture(exe, args, RUN_TIMEOUT,
                          cwd=exe.parent)
    log_tail(out, 30)
    log("    arm %s rc=%s" % (arm_id, rc))
    rec["rc"] = rc if rc is not None else "timeout"
    rec["crash_signature"] = is_crash_rc(rc)
    rec["init_evidence"] = extract_init_evidence(out)
    rec["draft_init_completed"] = \
        draft_init_completed(out)
    rec["draft_init_completed_pos"] = \
        draft_init_completed_pos(out)
    rec["target_init_line_after_draft"] = \
        target_init_line_after_draft(out)
    log("  last init line: %s"
        % rec["init_evidence"]["last_init_line"])
    if rc is None:
        rec["status"] = "timeout"
        rec["reason"] = ("timed out after %ds"
                         % RUN_TIMEOUT)
    elif rc == 0:
        rec["status"] = "ok"
        rec["reason"] = "completed rc=0"
    elif rec["crash_signature"]:
        rec["status"] = "crash"
        rec["reason"] = ("crashed with the "
                          "0xC0000005 signature "
                          "(rc=%s)" % rc)
    else:
        rec["status"] = "failed"
        rec["reason"] = "exited rc=%s" % rc
    SUMMARY["arms"].append(rec)
    return rec


# ---------------- verdict (mechanical) ----------------

def verdict_for(arms):
    """Apply the decision table stated in the
    header, first matching rule wins. `arms` maps
    arm id -> record. Returns (verdict, rule,
    reasons)."""
    by = {a["arm"]: a for a in arms}
    reasons = ["arm %s: %s (%s)"
               % (a["arm"], a["status"], a["reason"])
               for a in arms]
    a1 = by.get("1", {}).get("status", "missing")
    a2 = by.get("2", {}).get("status", "missing")
    a3 = by.get("3", {}).get("status", "missing")
    a4 = by.get("4", {}).get("status", "missing")
    # R1: the sidecar file itself does not load.
    if a3 in ("crash", "failed", "timeout"):
        return ("sidecar itself unloadable", "R1",
                reasons)
    # R2: CPU arm survives, a GPU arm crashes.
    if a1 == "ok" and (a2 == "crash" or a4 == "crash"):
        return ("crash is GPU-path-only "
                "(CPU arm survives)", "R2", reasons)
    # R3: every speculative arm crashes.
    if a1 == "crash" and a2 == "crash" \
            and a4 == "crash":
        return ("crash reproduces in all "
                "speculative arms incl. classic "
                "draft", "R3", reasons)
    # R4: only the MTP draft arms crash. The
    # stated basis also requires arm 3 to have
    # shown the sidecar loads as a main model,
    # so arm 3 must be ok; patterns without
    # a3 == "ok" fall through to R6.
    if a1 == "crash" and a2 == "crash" \
            and a4 == "ok" and a3 == "ok":
        return ("crash isolated to draft init",
                "R4", reasons)
    # R5: draft init completed, and an init line
    # positioned AFTER the draft-completion
    # marker explicitly names the target / main
    # model stage (see
    # target_init_line_after_draft, computed at
    # run time from the marker's position in the
    # full output; generic llama_init /
    # llama_context mentions do not qualify).
    for a in arms:
        if a["status"] != "crash":
            continue
        if not a.get("draft_init_completed"):
            continue
        if a.get("target_init_line_after_draft"):
            return ("crash isolated to target init",
                    "R5", reasons)
    # R6: no rule matched.
    reasons.append(
        "no decision-table rule matched the arm "
        "pattern (1=%s, 2=%s, 3=%s, 4=%s); any "
        "not-run / timeout / non-crash failure "
        "also lands here by rule R6"
        % (a1, a2, a3, a4))
    return ("indeterminate", "R6", reasons)


# ---------------- main ----------------

def main():
    log("=== CRASH DIAGNOSTICS R2 (item P2) ===")
    log("DIAGNOSIS ONLY: no bench verdict, no "
        "speedup claim. Goal: isolate which init "
        "call crashes.")
    progress("setup", 0, 4, "gate")

    # ---- LM Studio gate (fail closed) ----
    lm_status, lm_detail = lm_loaded_models()
    SUMMARY["lm_gate"] = "%s: %s" % (lm_status,
                                     lm_detail)
    if lm_status == "loaded":
        log("ABORT (clean negative): LM Studio has "
            "loaded models %s -- diagnostics will "
            "not compete for VRAM." % (lm_detail,))
        SUMMARY["verdict"] = "not-run"
        SUMMARY["verdict_rule"] = "gate"
        SUMMARY["verdict_reasons"] = [
            "LM Studio gate: model loaded %s"
            % (lm_detail,)]
        return
    if lm_status == "indeterminate":
        log("ABORT (blocked, gate indeterminate): "
            "LM Studio model state could not be "
            "established -- %s. Not run."
            % (lm_detail,))
        SUMMARY["verdict"] = "not-run"
        SUMMARY["verdict_rule"] = "gate"
        SUMMARY["verdict_reasons"] = [
            "LM Studio gate indeterminate: %s"
            % (lm_detail,)]
        return
    log("  LM Studio gate: positively clear "
        "(no model loaded)")

    # ---- model files (existence + sizes only) ----
    target = None
    for cand in (TARGET_PREFERRED, TARGET_FALLBACK):
        if cand.is_file():
            target = cand
            break
        log("  target candidate missing: %s" % cand)
    log_env_header(target)
    progress("setup", 1, 4, "env")

    SUMMARY["gpu_clock_power_start"] = \
        sample_gpu_state("start")
    progress("setup", 2, 4, "gpu-state")

    if target is None:
        SUMMARY["verdict"] = "indeterminate"
        SUMMARY["verdict_rule"] = "setup"
        SUMMARY["verdict_reasons"] = [
            "no target GGUF exists on disk; no "
            "arm can run"]
        for arm_id, label in (
                ("1", "cpu speculative draft-mtp"),
                ("2", "gpu verbose draft-mtp"),
                ("3", "sidecar alone in llama-cli"),
                ("4", "classic draft speculative")):
            not_run_arm(arm_id, label,
                        "no target GGUF exists")
        return

    sidecar_ok = SIDECAR_PATH.is_file()
    draft_ok = DRAFT_MODEL.is_file()
    if not sidecar_ok:
        log("  sidecar MISSING: %s" % SIDECAR_PATH)
    if not draft_ok:
        log("  classic draft MISSING: %s"
            % DRAFT_MODEL)

    # ---- binaries + per-binary help/devices ----
    # Each binary's flags and devices are verified
    # from ITS OWN --help / --list-devices.
    spec_help = fetch_help(SPEC_EXE) \
        if SPEC_EXE.is_file() else ""
    if not SPEC_EXE.is_file():
        log("  binary missing: %s" % SPEC_EXE)
    cli_help = fetch_help(CLI_EXE) \
        if CLI_EXE.is_file() else ""
    if not CLI_EXE.is_file():
        log("  binary missing: %s" % CLI_EXE)
    progress("setup", 3, 4, "help")

    spec_flags = verify_flags(
        spec_help, "llama-speculative",
        ["model", "md", "prompt", "n", "dev",
         "devd", "ngl", "ctx", "sm", "spec"]) \
        if spec_help else {}
    spec_devs = list_devices(SPEC_EXE) \
        if spec_help else {}
    spec_9070, spec_9070_name = find_device(
        spec_devs, "9070")
    log("  llama-speculative 9070 XT device: %s "
        "(%s)" % (spec_9070, spec_9070_name))
    spec_verbose = pick_flag(
        spec_help, VERBOSITY_CANDIDATES,
        "llama-speculative verbosity") \
        if spec_help else None
    mtp_verified = bool(
        spec_flags.get("spec")
        and flag_in_help(spec_help, "draft-mtp"))
    log("  draft-mtp verified in llama-speculative "
        "--help: %s" % mtp_verified)
    # Split-mode VALUE verification (arms 2 and
    # 4): the -sm/--split-mode spelling verifying
    # is not enough -- the value "none" must also
    # verify, via the same token-boundary check,
    # against this binary's --help. When it does
    # not, the flag is omitted entirely.
    spec_sm_none_verified = bool(
        spec_flags.get("sm")
        and flag_in_help(spec_help, "none"))
    log("  split-mode value 'none' verified in "
        "llama-speculative --help: %s"
        % spec_sm_none_verified)

    cli_flags = verify_flags(
        cli_help, "llama-cli",
        ["model", "prompt", "n", "dev", "ngl",
         "ctx"]) if cli_help else {}
    cli_devs = list_devices(CLI_EXE) \
        if cli_help else {}
    cli_9070, cli_9070_name = find_device(
        cli_devs, "9070")
    log("  llama-cli 9070 XT device: %s (%s)"
        % (cli_9070, cli_9070_name))
    progress("setup", 4, 4, "devices")

    def spec_core_missing(keys):
        return [k for k in keys
                if not spec_flags.get(k)]

    # ---- ARM 1: CPU-only speculative ----
    label1 = ("cpu-only speculative: target + MTP "
              "sidecar, draft-mtp, -ngl 0")
    miss1 = spec_core_missing(
        ["model", "md", "prompt", "n", "ngl"])
    if not spec_help:
        not_run_arm("1", label1,
                    "llama-speculative missing or "
                    "its --help produced nothing")
    elif miss1:
        not_run_arm("1", label1,
                    "core flags unverified in "
                    "llama-speculative --help: %s"
                    % ", ".join(miss1))
    elif not mtp_verified:
        not_run_arm("1", label1,
                    "--spec-type / draft-mtp not "
                    "verified in llama-speculative "
                    "--help; refusing to guess")
    elif not sidecar_ok:
        not_run_arm("1", label1,
                    "sidecar file missing: %s"
                    % SIDECAR_PATH)
    else:
        args1 = [spec_flags["model"], str(target),
                 spec_flags["md"], str(SIDECAR_PATH),
                 spec_flags["spec"], "draft-mtp",
                 spec_flags["ngl"], "0",
                 spec_flags["n"], str(N_CPU),
                 spec_flags["prompt"], PROMPT]
        if spec_flags.get("ctx"):
            args1 += [spec_flags["ctx"], str(CTX)]
        if spec_verbose is not None:
            args1 += [spec_verbose]
        run_arm("1", label1, SPEC_EXE, args1)

    # ---- ARM 2: GPU verbose draft-mtp ----
    label2 = ("gpu verbose speculative: target + "
              "MTP sidecar, draft-mtp, 9070 XT, "
              "most verbose logging verified")
    miss2 = spec_core_missing(
        ["model", "md", "prompt", "n", "dev"])
    if not spec_help:
        not_run_arm("2", label2,
                    "llama-speculative missing or "
                    "its --help produced nothing")
    elif miss2:
        not_run_arm("2", label2,
                    "core flags unverified in "
                    "llama-speculative --help: %s"
                    % ", ".join(miss2))
    elif not mtp_verified:
        not_run_arm("2", label2,
                    "--spec-type / draft-mtp not "
                    "verified in llama-speculative "
                    "--help; refusing to guess")
    elif spec_verbose is None:
        not_run_arm("2", label2,
                    "no verbosity flag verified in "
                    "llama-speculative --help "
                    "(tried %s); this arm exists to "
                    "capture verbose init logging, "
                    "so it fails closed"
                    % ", ".join(VERBOSITY_CANDIDATES))
    elif not sidecar_ok:
        not_run_arm("2", label2,
                    "sidecar file missing: %s"
                    % SIDECAR_PATH)
    elif spec_9070 is None:
        not_run_arm("2", label2,
                    "9070 XT not found by name in "
                    "llama-speculative "
                    "--list-devices %s -- refusing "
                    "to run on an unverified card"
                    % (spec_devs,))
    else:
        args2 = [spec_flags["model"], str(target),
                 spec_flags["md"], str(SIDECAR_PATH),
                 spec_flags["spec"], "draft-mtp",
                 spec_flags["n"], str(N_GPU),
                 spec_flags["dev"], spec_9070]
        if spec_flags.get("ctx"):
            args2 += [spec_flags["ctx"], str(CTX)]
        if spec_flags.get("ngl"):
            args2 += [spec_flags["ngl"], "99"]
        if spec_flags.get("devd"):
            # Draft on the SAME card (9070 XT),
            # mirroring item 3b: the ROCm build
            # has no valid gfx1010 kernel.
            args2 += [spec_flags["devd"], spec_9070]
        if spec_flags.get("sm") \
                and spec_sm_none_verified:
            args2 += [spec_flags["sm"], "none"]
        elif spec_flags.get("sm"):
            log("  arm 2: split-mode flag verified "
                "but value 'none' NOT verified in "
                "llama-speculative --help; omitting "
                "the split-mode flag entirely")
        args2 += [spec_verbose,
                  spec_flags["prompt"], PROMPT]
        run_arm("2", label2, SPEC_EXE, args2)

    # ---- ARM 3: sidecar alone in llama-cli ----
    label3 = ("sidecar alone as main model in "
              "llama-cli (non-interactive, tiny -n)")
    miss3 = [k for k in ("model", "prompt", "n")
             if not cli_flags.get(k)]
    cli_nonint = pick_flag(
        cli_help, NONINTERACTIVE_CANDIDATES,
        "llama-cli non-interactive (arm 3)") \
        if cli_help else None
    if not cli_help:
        not_run_arm("3", label3,
                    "llama-cli missing or its "
                    "--help produced nothing")
    elif miss3:
        not_run_arm("3", label3,
                    "core flags unverified in "
                    "llama-cli --help: %s"
                    % ", ".join(miss3))
    elif cli_nonint is None:
        not_run_arm("3", label3,
                    "no verified non-interactive "
                    "flag in llama-cli --help; the "
                    "arm is never run interactively")
    elif not sidecar_ok:
        not_run_arm("3", label3,
                    "sidecar file missing: %s"
                    % SIDECAR_PATH)
    elif not cli_flags.get("dev"):
        not_run_arm("3", label3,
                    "device flag (-dev/--device) "
                    "not verified in llama-cli "
                    "--help -- refusing to run "
                    "this GPU load test unpinned "
                    "with -ngl 99 on an unverified "
                    "default device")
    elif cli_9070 is None:
        not_run_arm("3", label3,
                    "9070 XT was not found by name "
                    "in llama-cli --list-devices %s "
                    "-- refusing to load on an "
                    "unverified card" % (cli_devs,))
    else:
        args3 = [cli_flags["model"],
                 str(SIDECAR_PATH),
                 cli_flags["n"], str(N_ALONE),
                 cli_nonint]
        if cli_flags.get("ctx"):
            args3 += [cli_flags["ctx"], str(CTX)]
        if cli_flags.get("ngl"):
            args3 += [cli_flags["ngl"], "99"]
        if cli_flags.get("dev"):
            args3 += [cli_flags["dev"], cli_9070]
        cli_verbose = pick_flag(
            cli_help, VERBOSITY_CANDIDATES,
            "llama-cli verbosity (arm 3)")
        if cli_verbose is not None:
            args3 += [cli_verbose]
        args3 += [cli_flags["prompt"], PROMPT]
        run_arm("3", label3, CLI_EXE, args3)

    # ---- ARM 4: classic (non-MTP) draft ----
    label4 = ("classic speculative: target + "
              "Qwen3.5-4B classic draft, WITHOUT "
              "draft-mtp, 9070 XT")
    miss4 = spec_core_missing(
        ["model", "md", "prompt", "n", "dev"])
    if not spec_help:
        not_run_arm("4", label4,
                    "llama-speculative missing or "
                    "its --help produced nothing")
    elif miss4:
        not_run_arm("4", label4,
                    "core flags unverified in "
                    "llama-speculative --help: %s"
                    % ", ".join(miss4))
    elif not draft_ok:
        not_run_arm("4", label4,
                    "classic draft file missing: %s"
                    % DRAFT_MODEL)
    elif spec_9070 is None:
        not_run_arm("4", label4,
                    "9070 XT not found by name in "
                    "llama-speculative "
                    "--list-devices %s -- refusing "
                    "to run on an unverified card"
                    % (spec_devs,))
    else:
        args4 = [spec_flags["model"], str(target),
                 spec_flags["md"], str(DRAFT_MODEL),
                 spec_flags["n"], str(N_GPU),
                 spec_flags["dev"], spec_9070]
        if spec_flags.get("ctx"):
            args4 += [spec_flags["ctx"], str(CTX)]
        if spec_flags.get("ngl"):
            args4 += [spec_flags["ngl"], "99"]
        if spec_flags.get("devd"):
            args4 += [spec_flags["devd"], spec_9070]
        if spec_flags.get("sm") \
                and spec_sm_none_verified:
            args4 += [spec_flags["sm"], "none"]
        elif spec_flags.get("sm"):
            log("  arm 4: split-mode flag verified "
                "but value 'none' NOT verified in "
                "llama-speculative --help; omitting "
                "the split-mode flag entirely")
        # Classic path: draft-simple ONLY if that
        # value verifies in --help; otherwise no
        # --spec-type at all. draft-mtp is never
        # passed on this arm.
        if spec_flags.get("spec") and flag_in_help(
                spec_help, "draft-simple"):
            args4 += [spec_flags["spec"],
                      "draft-simple"]
            log("  arm 4: draft-simple verified in "
                "--help; passing it explicitly "
                "(classic path)")
        else:
            log("  arm 4: no --spec-type passed "
                "(classic default); draft-mtp is "
                "not used on this arm")
        if spec_verbose is not None:
            args4 += [spec_verbose]
        args4 += [spec_flags["prompt"], PROMPT]
        run_arm("4", label4, SPEC_EXE, args4)

    # ---- verdict (mechanical) ----
    SUMMARY["gpu_clock_power_end"] = \
        sample_gpu_state("end")
    verdict, rule, reasons = verdict_for(
        SUMMARY["arms"])
    SUMMARY["verdict"] = verdict
    SUMMARY["verdict_rule"] = rule
    SUMMARY["verdict_reasons"] = reasons
    log("=== DIAGNOSIS ===")
    for a in SUMMARY["arms"]:
        log("  arm %s  %-28s status=%s rc=%s "
            "crash_signature=%s"
            % (a["arm"], a["label"][:28],
               a["status"], a["rc"],
               a["crash_signature"]))
        log("      last init line: %s"
            % a["init_evidence"].get(
                "last_init_line", "unavailable"))
    log("VERDICT (rule %s): %s" % (rule, verdict))
    log("NOTE: diagnosis only -- no bench verdict, "
        "no speedup claim is made by this job.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        # Crash guard: RESULT_JSON on EVERY path.
        log("CRASH GUARD: parent raised %r" % (e,))
        if SUMMARY.get("verdict") in (None, "not-run"):
            SUMMARY["verdict"] = "indeterminate"
            SUMMARY["verdict_rule"] = "crash-guard"
        SUMMARY.setdefault("verdict_reasons", [])
        SUMMARY["verdict_reasons"] = list(
            SUMMARY["verdict_reasons"]) + [
            "parent crash guard caught: %r" % (e,)]
        try:
            SUMMARY["gpu_clock_power_end"] = \
                sample_gpu_state("end-crash-guard")
        except Exception as e2:
            SUMMARY["gpu_clock_power_end"] = (
                "unavailable: SMI sampling failed "
                "in the crash guard: %r" % (e2,))
    finally:
        write_summary_mirror()
        emit_result()
        log("=== CRASH DIAGNOSTICS R2 DONE ===")
    sys.exit(0)
