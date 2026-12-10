# math-seat-stage1.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) rolling
# queue, OFF-LABEL item E9 -- MATH SEAT, Stage 1
# only (Cory's go, Dec 9, 2026, 18:18).
#
# QUESTION: can E5's proven non-graphics compute be
# wired into a usable system seat -- a switchable
# math backend that takes batch FFT / Monte Carlo
# work on the 5700 XT when it is ON and falls back
# to the CPU when it is OFF -- and can that switch
# be PROVEN in both directions in one run, before
# anything is allowed to depend on it?
#
# STAGE SCOPE: Stage 1 only. The seat as a provable
# job. Stage 2 (first real consumer: voice pipeline
# pitch analysis through the seat) and Stage 3
# (resident mode) are NOT in this script and must
# not be inferred from a Stage 1 pass.
#
# STACK FINDING (cited, not re-litigated): E5 (job
# 20261209-180345) proved non-graphics compute on
# the 5700 XT via ROCm/HIP torch: FFT roundtrip
# 353.39 vs CPU 19.18 /s, SAXPY 392.1 vs 158.6 GB/s,
# Monte Carlo pi 5.70e9 vs 1.21e8 samples/s. E5b
# proved NO Vulkan route verifies on this PC. So
# Stage 1 is ROCm/HIP only; the dual-stack rule is
# satisfied by the E5 + E5b evidence. This script
# has NO Vulkan arm and fakes none.
#
# THE FEATURE FLAG (Cory's Inventions Lab Rule 2:
# every invention behind a feature flag with its
# fallback as the off state; off state = CPU):
#   FLAG PATH (exact, on the PC):
#     D:\YourProject\gpu-driver-research\windows\
#       gfx1010-test\math-seat-flag.txt
#   CONTENT CONVENTION: the file's first line,
#   stripped and lowercased, decides the state:
#     "on"  -> seat ON
#     "off" -> seat OFF
#   A MISSING file, an empty file, or any other
#   first line also means seat OFF (fail-safe: the
#   fallback is the default). The flag is checked
#   BEFORE any GPU batch work starts (the parent
#   reads it before the child is even launched, and
#   the child re-reads it as evidence before any
#   batch runs). THIS SCRIPT NEVER CREATES, DELETES,
#   OR MODIFIES THE FLAG FILE. It is read-only
#   evidence, opened read-only, never written.
#
# PROVING BOTH DIRECTIONS IN ONE RUN, HONESTLY:
#   The batch work runs TWICE through the seat's
#   routing logic:
#   (A) LIVE direction: the flag exactly as found
#       on disk. Whatever it says is what the seat
#       must do: ON -> big batch on the 5700 XT;
#       OFF -> big batch on the CPU, with the
#       output stating the fallback plainly
#       ("seat off: ran on CPU").
#   (B) SIMULATED direction: the opposite state,
#       forced IN-PROCESS ONLY via an in-memory
#       override variable in the child. Every
#       record from this direction is labeled
#       "simulated flag state" -- it is a simulation
#       of the switch, never a claim about the real
#       flag file, and the real file is untouched.
#   Both directions' outputs are recorded side by
#   side in RESULT_JSON.
#
# ROUTING RULE (from E5's numbers, Cory's: small
# jobs stay on CPU, big batches cross to the GPU --
# cross rarely, carry a lot):
#   ROUTE_THRESHOLD_ELEMENTS = 1000000
#   A workload routes to the GPU only when the seat
#   is ON AND its size (FFT: batch * points; Monte
#   Carlo: sample count) is >= the threshold.
#   Below the threshold it routes CPU even when the
#   seat is ON. Why 1e6: E5's GPU wins were measured
#   at 8388608 FFT points and 20000000 MC samples,
#   where the GPU won by 18x and 47x; at small sizes
#   the fixed cost of crossing to the card (transfer
#   + launch) eats the win, so the threshold sits
#   well under the proven batch sizes and well above
#   probe sizes. The big batch below is above the
#   threshold on both workloads; a SMALL control
#   batch below the threshold is also run in both
#   directions and must route CPU in both -- that is
#   the threshold half of the switch proof.
#
# BATCH WORK (constants stated here, before
# measuring; identical shapes on both seats):
#   BIG FFT: torch.fft rfft/irfft round trip,
#     FFT_N = 1048576 points, FFT_BATCH = 8, FP32
#     (8388608 points >= threshold).
#   BIG MONTE CARLO PI: MC_N = 20000000 samples
#     (>= threshold), generation inside the timing
#     on both seats, seed MC_SEED = 20261209.
#   SMALL CONTROL: FFT 2 x 65536 points (131072 <
#     threshold) and MC 200000 samples (< threshold).
# CORRECTNESS GATES (stated in advance, applied
# before any timing is trusted, on BOTH routes):
#   FFT: probe output vs a CPU FP64 reference round
#     trip under the calibrated rulers from project
#     precedent: cosine >= 0.999 AND rel RMS <= 0.01
#     (rel RMS computed in float64 against the CPU
#     FP64 reference). The small control FFT uses
#     the same rulers.
#   MC: statistical gate |estimate - pi| <= 0.01
#     for the big batch (at MC_N the standard error
#     is about 0.00037, so 0.01 is over 25 standard
#     errors -- a miss is a broken route, not luck).
#     The small control uses |estimate - pi| <= 0.05
#     (at 200000 samples sigma is about 0.0037, so
#     0.05 is over 13 standard errors). On a gate
#     failure the timed values are withheld from
#     the verdict (recorded for evidence only).
#   SWITCH PROOF CONDITION: CPU and GPU must
#   produce matching outputs within those gates --
#   the same answers either way; only the seat
#   changes.
#
# VERDICT CATEGORIES (stated here, before
# measuring, applied mechanically):
#   "SWITCH PROVEN BOTH DIRECTIONS": both
#     directions ran, every correctness gate passed
#     on the seat that ran, the live direction's
#     big batch ran on the seat the real flag
#     mandates, the simulated direction's big batch
#     ran on the seat the simulated state mandates,
#     the small control routed CPU in both
#     directions, AND the flag file was stable for
#     the whole run: flag_unchanged_by_run is true,
#     meaning the flag's present-state and its full
#     content (SHA-256 of the entire file text,
#     recorded as flag_content_sha256_before /
#     flag_content_sha256_after) match exactly
#     between the child's initial read and its
#     post-directions re-read.
#   "SWITCH FAILS": anything above does not hold;
#     the verdict names which direction failed and
#     why (wrong seat, or which correctness gate),
#     or that the flag file changed during the run
#     (flag_unchanged_by_run=false), in which case
#     no proof is claimed regardless of the
#     direction results.
#   "WALLED": the device gate fails, no honest
#     route exists, the LM Studio gate is not
#     clear, the child cannot complete, or the
#     soft deadline is hit.
#   Per direction the report records: the flag
#   state in force (as-found or simulated, labeled),
#   which seat ACTUALLY ran each workload (taken
#   from the code path executed, recorded in the
#   record itself), the FFT and MC numbers, and
#   the correctness results. The flag's as-found
#   state (present/absent + content summary) is
#   recorded once, from the read-only check.
#
# NO SHIP GATE AND NO CATALOG ENTRY: nothing is
# copied anywhere; ship and catalog keys are None
# in RESULT_JSON on every path.
#
# House rules (mirroring non-graphics-compute.py /
# E5): fail-closed LM Studio gate (clear ONLY on a
# well-formed HTTP 200, status exactly 200, from
# 127.0.0.1:1298 /api/v0/models listing no loaded
# model, OR a definitive connection-refused on that
# loopback port; anything else is indeterminate and
# aborts); environment header (versions reported by
# the child from inside the gfx1010 venv, GPU name
# + arch); GPU clock/power sampled at start and end
# with explicit unavailable-with-reason strings on
# EVERY exit path including the LM abort and the
# parent crash handler (never a bare None);
# PROGRESS lines (label/done/total/value);
# RESULT_JSON on every exit path; children ONLY via
# subprocess.run (no other child-process mechanism
# anywhere in this file); stdlib-only parent; pure
# ASCII; timeouts under the 7200 s agent cap
# (parent child timeout 3600 s, child soft deadline
# 3000 s); writes confined to the job run folder;
# no downloads; no network beyond the localhost LM
# Studio check; LM Studio and Unsloth state is
# never touched (the gate only reads); the flag
# file is never written or deleted.
#
# Device gate: the child pins the RX 5700 XT BY
# NAME (name contains "5700 XT") AND arch
# (gcnArchName gfx1010 or gfx1010:<features>)
# through torch BEFORE any measurement, and fails
# closed otherwise. Device verification is not
# batch work: it runs so the GPU direction (live or
# simulated) can be exercised and verified; no other
# card is ever benchmarked and indexes are never
# assumed.
import errno
import json
import os
import platform
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

LM_BASE = "http://127.0.0.1:1298"
TOTAL_STAGES = 7
CHILD_TIMEOUT_S = 3600
START = time.time()
GPU_STATE_START = ("unavailable: GPU clock/power "
                   "not sampled yet (initial state; "
                   "no sample taken)")

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
TEST_ROOT = BASE / "gfx1010-test"
TEST_VENV = TEST_ROOT / "venv-gfx1010"
RUN_DIR = TEST_ROOT / ("run-math-seat-stage1-"
                       + time.strftime("%Y%m%d-%H%M%S"))

# The feature flag: exact path + convention are in
# the header. Read-only in this script, always.
FLAG_PATH = TEST_ROOT / "math-seat-flag.txt"

CANDIDATE_VENVS = [
    BASE / "venv-rocm10",
    TEST_VENV,
    BASE / "igpu-test" / "venv-igpu",
]


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=math-seat-stage1 "
          "done=%d total=%d value=%s"
          % (done, total, value), flush=True)


def file_size_or_none(path):
    try:
        return Path(path).stat().st_size
    except Exception:
        return None


def run_capture(exe, args, timeout_s, cwd=None):
    """argv-form only; stdin DEVNULL; bounded
    timeout via subprocess.run (the only child
    mechanism in this job)."""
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


# ---------------- the feature flag (READ-ONLY) ---
# The flag file is evidence. This function only
# ever opens it for reading. Nothing in this script
# creates, deletes, or modifies it.

def read_flag_state():
    """Returns a record: present (bool), first_line
    (string or an explicit unavailable string),
    content_summary, state ("on" / "off"). Missing,
    empty, unreadable, or any first line other than
    "on" means OFF -- the CPU fallback is the
    fail-safe default."""
    rec = {"path": str(FLAG_PATH), "present": False,
           "first_line": ("unavailable: flag file "
                          "absent"),
           "content_summary": "absent",
           "state": "off"}
    try:
        if not FLAG_PATH.is_file():
            return rec
        rec["present"] = True
        text = FLAG_PATH.read_text(
            encoding="utf-8", errors="replace")
        lines = text.splitlines()
        first = lines[0].strip().lower() if lines else ""
        rec["first_line"] = first
        rec["content_summary"] = (
            "present, %d bytes, first line %r"
            % (len(text.encode("utf-8", "replace")),
               first))
        rec["state"] = "on" if first == "on" else "off"
        return rec
    except Exception as e:
        rec["first_line"] = (
            "unavailable: flag file read failed: %r"
            % (e,))
        rec["content_summary"] = (
            "present but unreadable: %r" % (e,))
        rec["state"] = "off"
        return rec


# ---------------- LM Studio gate ----------------
# Fail-closed gate, copied from
# non-graphics-compute.py (E5). Clear ONLY on a
# well-formed HTTP 200 (status exactly 200; a
# status of None is indeterminate) with no loaded
# model, or a definitive connection-refused on
# 127.0.0.1:1298.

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
        with urllib.request.urlopen(req, timeout=5) as r:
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


def print_env_header(flag_rec):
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
    log("  ROCm/torch versions are reported by the "
        "child from inside the gfx1010 venv (the "
        "parent never imports torch).")
    log("  candidate venvs (existence only):")
    for v in CANDIDATE_VENVS:
        py = v / "Scripts" / "python.exe"
        log("    venv: %s (present=%s, python=%s)"
            % (v, v.is_dir(),
               py if py.is_file() else "missing"))
    log("  venv under test: %s" % TEST_VENV)
    adapters = registry_display_adapters()
    if adapters:
        for a in adapters:
            log("  driver (registry): %s | driver %s"
                % (a["name"], a["driver"]))
    else:
        log("  driver (registry): no adapters read")
    cim_lines, cim_detail = driver_via_cim()
    if cim_lines:
        for ln in cim_lines:
            log("  driver (CIM): %s" % ln)
    else:
        log("  driver (CIM): %s" % cim_detail)
    log("  expected GPU: AMD Radeon RX 5700 XT "
        "(gfx1010, RDNA1) -- the card under test. "
        "The child verifies it by NAME (5700 XT) + "
        "gcnArchName (gfx1010) before any "
        "measurement and fails closed otherwise; "
        "indexes are never assumed.")
    log("  feature flag (read-only): %s" % FLAG_PATH)
    log("  flag as found: present=%s, %s -> seat %s"
        % (flag_rec["present"],
           flag_rec["content_summary"],
           flag_rec["state"].upper()))
    log("  run dir (writable): %s" % RUN_DIR)
    log("  deliverables: NONE -- E9 Stage 1 ships "
        "nothing and writes no catalog entry; the "
        "switch proof is the deliverable")
    return {"registry_adapters": adapters,
            "cim_lines": cim_lines}


# ---------------- GPU clock / power ----------------

def find_smi_exes():
    found = []
    for root in (str(TEST_VENV), str(BASE / "venv-rocm10")):
        for rel in (r"Lib\site-packages\_rocm_sdk_core"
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
    silently. ship / catalog keys are None on
    every path (E9 Stage 1 has no ship gate and
    writes no catalog entry). Clock/power fields
    are explicit unavailable-with-reason strings,
    never None."""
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
            "item": "E9",
            "stage": 1,
            "status": "blocked",
            "ship": None,
            "catalog_entry": None,
            "catalog_candidate": None,
            "gpu_state_start":
                summary.get("gpu_state_start")
                or ("unavailable: parent crashed "
                    "before the start GPU clock/power "
                    "state could be sampled"),
            "gpu_state_end":
                summary.get("gpu_state_end")
                or ("unavailable: end GPU clock/power "
                    "state not sampled"),
            "verdict": ("WALLED: RESULT_JSON serialise "
                        "error in parent")}))
    except Exception:
        print("RESULT_JSON status=blocked "
              "verdict=WALLED: emit_result failed",
              flush=True)



# ---------------- the child ----------------
# Runs INSIDE the gfx1010 venv (torch available).
# Stage 1: re-read the flag (read-only evidence) ->
# stage 2: device gate -> stage 3: LIVE direction
# (flag as found) -> stage 4: SIMULATED direction
# (opposite state, in-memory override only) ->
# stage 5: verdict. Every workload is
# correctness-gated BEFORE timing. Results JSON is
# flushed after every stage so a hard crash still
# leaves earlier findings on disk. NOTE: embedded
# verbatim as CHILD_CODE by the parent; it must
# never contain a triple-single-quote sequence or a
# triple-double-quote sequence.

CHILD_CODE = r'''
# math_seat_stage1_child.py -- child of
# math-seat-stage1.py (item E9, Stage 1). Runs
# inside the gfx1010 venv.
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SOFT_DEADLINE_S = 3000
T0 = time.time()

COSINE_MIN = 0.999
REL_RMS_TOL = 0.01

# Routing rule (stated in the parent header before
# measuring): a workload crosses to the GPU only
# when the seat is ON and its size is at or above
# this threshold. Below it: CPU, even when ON.
ROUTE_THRESHOLD_ELEMENTS = 1000000

FFT_N = 1048576
FFT_BATCH = 8
FFT_GPU_REPS = 10
FFT_CPU_REPS = 3

MC_N = 20000000
MC_SEED = 20261209
MC_ABS_TOL = 0.01
MC_CHUNK = 5000000

SMALL_FFT_N = 65536
SMALL_FFT_BATCH = 2
SMALL_MC_N = 200000
SMALL_MC_ABS_TOL = 0.05
SMALL_MC_CHUNK = 200000


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=math-seat-stage1 "
          "done=%d total=%d value=%s"
          % (done, total, value), flush=True)


def deadline_hit():
    return time.time() - T0 > SOFT_DEADLINE_S


def median(vals):
    s = sorted(vals)
    return s[len(s) // 2]


def route_for(size, seat_on):
    # The seat routing logic, the ONLY place a seat
    # is chosen: GPU only when the seat is on AND
    # the batch is at/above the threshold.
    if seat_on and size >= ROUTE_THRESHOLD_ELEMENTS:
        return "gpu"
    return "cpu"


def read_flag(flag_path):
    # READ-ONLY. Never creates, deletes, or writes
    # the flag file. Missing / empty / unreadable /
    # any first line other than "on" means OFF.
    # content_sha256 is a SHA-256 of the FULL file
    # text (every line, not just the first), so a
    # same-length edit to any later line is caught
    # by the before/after comparison in stage 5.
    rec = {"path": flag_path, "present": False,
           "first_line": ("unavailable: flag file "
                          "absent"),
           "content_summary": "absent",
           "content_sha256": None,
           "state": "off"}
    try:
        p = Path(flag_path)
        if not p.is_file():
            return rec
        rec["present"] = True
        text = p.read_text(encoding="utf-8",
                           errors="replace")
        lines = text.splitlines()
        first = lines[0].strip().lower() if lines else ""
        rec["first_line"] = first
        rec["content_summary"] = (
            "present, %d bytes, first line %r"
            % (len(text.encode("utf-8", "replace")),
               first))
        rec["content_sha256"] = hashlib.sha256(
            text.encode("utf-8", "replace")).hexdigest()
        rec["state"] = "on" if first == "on" else "off"
        return rec
    except Exception as e:
        rec["first_line"] = (
            "unavailable: flag file read failed: %r"
            % (e,))
        rec["content_summary"] = (
            "present but unreadable: %r" % (e,))
        rec["content_sha256"] = (
            "unavailable: flag file read failed: %r"
            % (e,))
        rec["state"] = "off"
        return rec


def rulers(torch, got, ref):
    # got and ref: same-shape tensors, any device.
    # Metrics are computed in float64 on CPU.
    a = got.detach().cpu().to(torch.float64).ravel()
    b = ref.detach().cpu().to(torch.float64).ravel()
    diff = a - b
    rms_err = float(torch.sqrt(torch.mean(diff * diff)))
    rms_ref = float(torch.sqrt(torch.mean(b * b)))
    rel = (rms_err / rms_ref) if rms_ref > 0 else None
    denom = float(torch.linalg.vector_norm(a)
                  * torch.linalg.vector_norm(b))
    cos = float(torch.dot(a, b) / denom) \
        if denom > 0 else None
    ok = (cos is not None and cos >= COSINE_MIN
          and rel is not None and rel <= REL_RMS_TOL)
    return {"cosine": cos, "rel_rms": rel,
            "rms_err": rms_err, "rms_ref": rms_ref,
            "pass": bool(ok)}


def main():
    env_dir = sys.argv[1]
    out_path = sys.argv[2]
    run_dir = Path(sys.argv[3])
    flag_path = sys.argv[4]
    expect_root = Path(env_dir).resolve()
    log("math seat stage1 child env_dir=%s" % env_dir)
    log("run dir: %s" % run_dir)
    log("flag path (read-only): %s" % flag_path)
    state = {"env_dir": env_dir,
             "run_dir": str(run_dir),
             "flag_path": flag_path,
             "route_threshold_elements":
                 ROUTE_THRESHOLD_ELEMENTS,
             "directions": {},
             "ship": None, "catalog_entry": None,
             "catalog_candidate": None}

    def save():
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1)
        os.replace(tmp, out_path)

    def walled(reason):
        state["fatal"] = reason
        state["verdict"] = "WALLED: %s" % reason
        save()
        log("RESULT: %s" % state["verdict"])
        return 0

    save()

    # ---------- stage 1: flag (read-only) --------
    # The flag is checked BEFORE any GPU batch work
    # in this child (the parent also checked it
    # before launching us). Read-only evidence only.
    flag_rec = read_flag(flag_path)
    state["flag_as_found"] = flag_rec
    live_seat_on = (flag_rec["state"] == "on")
    log("flag as found: present=%s, %s -> seat %s"
        % (flag_rec["present"],
           flag_rec["content_summary"],
           flag_rec["state"].upper()))
    save()
    progress(1, 6, "flag-read-seat-%s"
             % flag_rec["state"])

    # ---------- stage 2: torch + device gate -----
    try:
        import torch
    except Exception as e:
        return walled("torch import failed in the "
                      "gfx1010 venv: %r" % (e,))
    state["torch_version"] = torch.__version__
    try:
        state["hip_version"] = torch.version.hip
    except Exception:
        state["hip_version"] = (
            "unavailable: torch.version.hip raised")
    try:
        tfile = Path(torch.__file__).resolve()
        try:
            tfile.relative_to(expect_root)
            state["torch_under_venv"] = True
        except ValueError:
            state["torch_under_venv"] = False
    except Exception:
        state["torch_under_venv"] = False
    try:
        state["cpu_threads"] = torch.get_num_threads()
    except Exception:
        state["cpu_threads"] = (
            "unavailable: torch.get_num_threads raised")
    log("torch %s hip %s (under venv: %s, cpu "
        "threads: %s)"
        % (state["torch_version"],
           state["hip_version"],
           state["torch_under_venv"],
           state["cpu_threads"]))
    if not torch.cuda.is_available():
        return walled("torch reports no HIP/CUDA "
                      "device available")
    dev_idx = None
    dev_name = None
    dev_arch = None
    devices = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        arch = getattr(props, "gcnArchName", None)
        devices.append({"index": i,
                        "name": props.name,
                        "arch": arch,
                        "total_bytes":
                            int(props.total_memory)})
        if "5700 XT" in props.name \
                and (arch == "gfx1010"
                     or (isinstance(arch, str)
                         and arch.startswith(
                             "gfx1010:"))):
            dev_idx = i
            dev_name = props.name
            dev_arch = arch
    state["devices_seen"] = devices
    if dev_idx is None:
        return walled(
            "device gate failed: no HIP device "
            "named 5700 XT with arch gfx1010 (or "
            "gfx1010:<features>); refusing to "
            "benchmark any other card (saw: %s)"
            % (devices,))
    dev = torch.device("cuda", dev_idx)
    torch.cuda.set_device(dev_idx)
    total_vram = int(torch.cuda.get_device_properties(
        dev_idx).total_memory)
    state["device"] = {"index": dev_idx,
                       "name": dev_name,
                       "arch": dev_arch,
                       "total_vram_bytes": total_vram}
    log("device gate PASS: pinned %s (index %d, "
        "arch %s, VRAM %.2f GiB) BEFORE any "
        "measurement"
        % (dev_name, dev_idx, dev_arch,
           total_vram / float(1024 ** 3)))
    save()
    progress(2, 6, "device-gate-pass")

    def sync():
        torch.cuda.synchronize(dev_idx)

    def time_gpu_ms(fn, reps):
        times = []
        for _ in range(reps):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            e.synchronize()
            times.append(float(s.elapsed_time(e)))
        return median(times)

    def time_cpu_ms(fn, reps):
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0)
                         * 1000.0)
        return median(times)

    # ---------- the seat's batch work ------------
    # One function, used by BOTH directions. The
    # seat for each workload comes from route_for()
    # and the seat that ACTUALLY ran is recorded
    # from the code path taken (the device of the
    # tensors the work executed on), never assumed
    # from the flag.

    def fft_workload(seat, n, batch, reps_gpu,
                     reps_cpu):
        rec = {"n": n, "batch": batch,
               "size_elements": n * batch,
               "dtype": "float32",
               "op": "rfft then irfft round trip",
               "routed_seat": seat}
        # Correctness first: the routed seat's
        # round trip vs a CPU FP64 reference, under
        # the rulers. The probe IS this workload at
        # its stated size for the small control, and
        # a same-shape check for the big batch.
        g = torch.Generator(device="cpu")
        g.manual_seed(MC_SEED)
        x64 = torch.randn(batch, n, generator=g,
                          dtype=torch.float64)
        ref = torch.fft.irfft(torch.fft.rfft(x64),
                              n=n, dim=-1)
        x32 = x64.to(torch.float32)
        if seat == "gpu":
            x_run = x32.to(dev)
        else:
            x_run = x32
        # Record the seat from the code path taken:
        # the device the work tensor actually sits on.
        rec["seat_actually_ran"] = (
            "gpu" if x_run.device.type == "cuda"
            else "cpu")
        got = torch.fft.irfft(torch.fft.rfft(x_run),
                              n=n, dim=-1)
        if seat == "gpu":
            sync()
        m = rulers(torch, got, ref.to(torch.float32))
        rec["correctness"] = m
        log("    FFT %d x %d on %s: cosine=%s "
            "rel_rms=%s -> %s"
            % (batch, n, rec["seat_actually_ran"],
               ("%.9f" % m["cosine"])
               if m["cosine"] is not None else "None",
               ("%.6e" % m["rel_rms"])
               if m["rel_rms"] is not None else "None",
               "PASS" if m["pass"] else "FAIL"))
        del got
        if seat == "gpu":
            sync()
        if not m["pass"]:
            rec["timing_withheld"] = (
                "correctness gate failed; workload "
                "not timed for the verdict")
            return rec

        def run_fft():
            return torch.fft.irfft(
                torch.fft.rfft(x_run), n=n, dim=-1)

        if seat == "gpu":
            for _ in range(3):
                run_fft()
            sync()
            ms = time_gpu_ms(run_fft, reps_gpu)
            rec["reps"] = reps_gpu
        else:
            run_fft()
            ms = time_cpu_ms(run_fft, reps_cpu)
            rec["reps"] = reps_cpu
        rec["median_ms"] = ms
        rec["roundtrips_per_s"] = 1000.0 / ms
        rec["logical_bytes_per_roundtrip"] = \
            2 * batch * n * 4
        rec["gbs"] = (rec["logical_bytes_per_roundtrip"]
                      / (ms / 1000.0) / 1e9)
        del x_run, x32, x64, ref
        if seat == "gpu":
            sync()
        return rec

    def mc_workload(seat, n, tol, chunk):
        rec = {"n": n, "seed": MC_SEED,
               "abs_tol": tol,
               "op": ("torch.rand points in the unit "
                      "square, count x^2 + y^2 <= 1, "
                      "estimate 4 * count / n; "
                      "generation inside the timing"),
               "routed_seat": seat}
        p_hit = math.pi / 4.0
        rec["sigma_theoretical"] = \
            4.0 * math.sqrt(p_hit * (1.0 - p_hit) / n)

        def mc_run():
            gen = torch.Generator(
                device=dev if seat == "gpu" else "cpu")
            gen.manual_seed(MC_SEED)
            inside = 0
            done = 0
            while done < n:
                cnt = min(chunk, n - done)
                if seat == "gpu":
                    x = torch.rand(
                        cnt, generator=gen,
                        dtype=torch.float32, device=dev)
                    y = torch.rand(
                        cnt, generator=gen,
                        dtype=torch.float32, device=dev)
                else:
                    x = torch.rand(
                        cnt, generator=gen,
                        dtype=torch.float32)
                    y = torch.rand(
                        cnt, generator=gen,
                        dtype=torch.float32)
                inside += int(((x * x + y * y) <= 1.0
                               ).sum().item())
                done += cnt
            if seat == "gpu":
                sync()
            return 4.0 * inside / float(n)

        # Record the seat from the code path taken:
        # mc_run branches on seat and the tensors it
        # builds live on that device; the branch
        # itself is the executed path.
        rec["seat_actually_ran"] = seat
        est_check = mc_run()
        err = abs(est_check - math.pi)
        rec["check_estimate"] = est_check
        rec["correctness"] = {
            "pass": bool(err <= tol),
            "abs_err": err,
            "tolerance": tol,
            "note": ("statistical gate stated in "
                     "the header in advance")}
        log("    MC pi n=%d on %s: est %.6f err "
            "%.6f tol %g sigma %.6f -> %s"
            % (n, seat, est_check, err, tol,
               rec["sigma_theoretical"],
               "PASS" if rec["correctness"]["pass"]
               else "FAIL"))
        if not rec["correctness"]["pass"]:
            rec["timing_withheld"] = (
                "statistical gate failed; timed run "
                "not performed for the verdict")
            return rec
        t0 = time.perf_counter()
        est_timed = mc_run()
        secs = time.perf_counter() - t0
        rec["estimate"] = est_timed
        rec["abs_err_timed"] = abs(est_timed - math.pi)
        rec["seconds"] = secs
        rec["samples_per_s"] = n / secs
        return rec

    def run_direction(label, seat_on, simulated):
        # label: "live" or "simulated". simulated is
        # True ONLY for the in-process override
        # direction; its records say so everywhere.
        d = {"label": label,
             "simulated": bool(simulated),
             "flag_state_in_force": (
                 "on" if seat_on else "off"),
             "flag_state_source": (
                 "simulated flag state (in-memory "
                 "override only; the real flag file "
                 "was not touched)"
                 if simulated else
                 "flag file as found on disk "
                 "(read-only)")}
        log("  direction %s: seat %s (%s)"
            % (label, d["flag_state_in_force"].upper(),
               d["flag_state_source"]))
        big_seat = route_for(FFT_N * FFT_BATCH, seat_on)
        d["big_batch_mandated_seat"] = big_seat
        if not seat_on:
            d["fallback_statement"] = (
                "seat off: ran on CPU")
            log("    seat off: ran on CPU (fallback, "
                "per the feature-flag rule)")
        d["fft_big"] = fft_workload(
            big_seat, FFT_N, FFT_BATCH,
            FFT_GPU_REPS, FFT_CPU_REPS)
        if deadline_hit():
            d["deadline_hit_after"] = "fft_big"
            return d
        mc_seat = route_for(MC_N, seat_on)
        d["monte_carlo_big"] = mc_workload(
            mc_seat, MC_N, MC_ABS_TOL, MC_CHUNK)
        if deadline_hit():
            d["deadline_hit_after"] = "monte_carlo_big"
            return d
        small_seat = route_for(
            SMALL_FFT_N * SMALL_FFT_BATCH, seat_on)
        d["small_control_mandated_seat"] = small_seat
        d["fft_small_control"] = fft_workload(
            small_seat, SMALL_FFT_N, SMALL_FFT_BATCH,
            FFT_GPU_REPS, FFT_CPU_REPS)
        d["monte_carlo_small_control"] = mc_workload(
            route_for(SMALL_MC_N, seat_on),
            SMALL_MC_N, SMALL_MC_ABS_TOL,
            SMALL_MC_CHUNK)
        return d

    def direction_ok(d):
        # Mechanical check of one direction against
        # the header's switch-proof conditions.
        problems = []
        if d.get("deadline_hit_after"):
            problems.append(
                "soft deadline hit after %s"
                % d["deadline_hit_after"])
            return problems
        for key in ("fft_big", "monte_carlo_big",
                    "fft_small_control",
                    "monte_carlo_small_control"):
            rec = d.get(key) or {}
            if rec.get("seat_actually_ran") != \
                    rec.get("routed_seat"):
                problems.append(
                    "%s ran on %s but was routed to %s"
                    % (key, rec.get("seat_actually_ran"),
                       rec.get("routed_seat")))
            if not (rec.get("correctness") or {}
                    ).get("pass"):
                problems.append(
                    "%s correctness gate failed"
                    % key)
        if d["fft_big"]["seat_actually_ran"] != \
                d["big_batch_mandated_seat"]:
            problems.append(
                "big FFT ran on %s, mandated %s"
                % (d["fft_big"]["seat_actually_ran"],
                   d["big_batch_mandated_seat"]))
        if d["monte_carlo_big"]["seat_actually_ran"] != \
                d["big_batch_mandated_seat"]:
            problems.append(
                "big MC ran on %s, mandated %s"
                % (d["monte_carlo_big"]
                   ["seat_actually_ran"],
                   d["big_batch_mandated_seat"]))
        if d["small_control_mandated_seat"] != "cpu":
            problems.append(
                "small control mandated seat is %s, "
                "must be cpu (below threshold)"
                % d["small_control_mandated_seat"])
        for key in ("fft_small_control",
                    "monte_carlo_small_control"):
            if d[key]["seat_actually_ran"] != "cpu":
                problems.append(
                    "%s ran on %s, must be cpu "
                    "(below threshold)"
                    % (key, d[key]["seat_actually_ran"]))
        return problems

    # ---------- stage 3: LIVE direction ----------
    if deadline_hit():
        return walled("soft deadline hit before the "
                      "live direction")
    log("stage 3: LIVE direction (flag as found)")
    live = run_direction("live", live_seat_on, False)
    live["problems"] = direction_ok(live)
    state["directions"]["live"] = live
    save()
    progress(3, 6, "live-direction-done")

    # ---------- stage 4: SIMULATED direction -----
    # The opposite state, forced IN-PROCESS ONLY by
    # this local variable. The real flag file is
    # never created, deleted, or modified; the
    # records are labeled simulated throughout.
    if deadline_hit():
        return walled("soft deadline hit before the "
                      "simulated direction")
    simulated_seat_on = not live_seat_on
    log("stage 4: SIMULATED direction (simulated "
        "flag state: %s; in-memory override only, "
        "real flag file untouched)"
        % ("on" if simulated_seat_on else "off"))
    sim = run_direction("simulated",
                        simulated_seat_on, True)
    sim["problems"] = direction_ok(sim)
    state["directions"]["simulated"] = sim
    save()
    progress(4, 6, "simulated-direction-done")

    # ---------- stage 5: verdict -----------------
    # Re-read the flag one last time (read-only) and
    # record that it is exactly as found: this
    # script never writes it, and the before/after
    # records are the evidence. The comparison is
    # FULL-CONTENT: present-state must match AND
    # the SHA-256 of the entire file text must
    # match (the summary fields are kept alongside
    # for readability, but the hash is the basis,
    # so a same-length edit to a later line counts
    # as a change). PROVEN requires this stability
    # in addition to clean directions: if the flag
    # changed mid-run, the verdict is SWITCH FAILS
    # naming the flag change, regardless of the
    # direction results.
    flag_after = read_flag(flag_path)
    state["flag_after_run"] = flag_after
    state["flag_content_sha256_before"] = \
        flag_rec.get("content_sha256")
    state["flag_content_sha256_after"] = \
        flag_after.get("content_sha256")
    state["flag_unchanged_by_run"] = bool(
        flag_after["present"] == flag_rec["present"]
        and flag_after.get("content_sha256")
        == flag_rec.get("content_sha256"))
    flag_problem = None
    if not state["flag_unchanged_by_run"]:
        flag_problem = (
            "flag file changed during the run "
            "(flag_unchanged_by_run=false) - the "
            "switch state was not stable, so no "
            "proof is claimed")
    live_problems = live.get("problems") or []
    sim_problems = sim.get("problems") or []
    if not live_problems and not sim_problems \
            and flag_problem is None:
        state["verdict"] = (
            "SWITCH PROVEN BOTH DIRECTIONS: flag as "
            "found was %s (live big batch on %s: FFT "
            "%s roundtrips/s, MC pi %s samples/s, "
            "all gates passed, fallback %s); "
            "simulated flag state %s (big batch on "
            "%s: FFT %s roundtrips/s, MC pi %s "
            "samples/s, all gates passed); small "
            "control routed CPU in both directions "
            "(below the %d-element threshold); same "
            "answers either way, only the seat "
            "changed"
            % (flag_rec["state"],
               live["big_batch_mandated_seat"],
               ("%.2f" % live["fft_big"]
                ["roundtrips_per_s"])
               if live["fft_big"].get(
                   "roundtrips_per_s") is not None
               else "unavailable: not timed",
               ("%.1f" % live["monte_carlo_big"]
                ["samples_per_s"])
               if live["monte_carlo_big"].get(
                   "samples_per_s") is not None
               else "unavailable: not timed",
               live.get("fallback_statement",
                        "not applicable (seat on)"),
               sim["flag_state_in_force"],
               sim["big_batch_mandated_seat"],
               ("%.2f" % sim["fft_big"]
                ["roundtrips_per_s"])
               if sim["fft_big"].get(
                   "roundtrips_per_s") is not None
               else "unavailable: not timed",
               ("%.1f" % sim["monte_carlo_big"]
                ["samples_per_s"])
               if sim["monte_carlo_big"].get(
                   "samples_per_s") is not None
               else "unavailable: not timed",
               ROUTE_THRESHOLD_ELEMENTS))
    else:
        fails = []
        if flag_problem is not None:
            fails.append(flag_problem)
        if live_problems:
            fails.append("live direction (%s): %s"
                         % (flag_rec["state"],
                            "; ".join(live_problems)))
        if sim_problems:
            fails.append(
                "simulated direction (simulated "
                "flag state %s): %s"
                % (sim["flag_state_in_force"],
                   "; ".join(sim_problems)))
        state["verdict"] = ("SWITCH FAILS: "
                            + "; ".join(fails))
    save()
    log("RESULT: %s" % state["verdict"])
    progress(5, 6, "verdict-done")
    progress(6, 6, "done")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(13)
'''



# ---------------- parent main ----------------

def main():
    global GPU_STATE_START
    log("=== MATH SEAT STAGE 1: RX 5700 XT "
        "(gfx1010) -- item E9, off-label ===")
    log("  Question: does the feature-flag switch "
        "work in both directions? The flag file is "
        "checked BEFORE any GPU work; the batch "
        "(FFT + Monte Carlo pi) runs twice through "
        "the seat routing -- once with the flag as "
        "found (live), once with the opposite state "
        "forced in-process only (simulated, labeled; "
        "the real flag file is never touched). "
        "Verdict categories are stated in the file "
        "header before any measurement.")
    progress(0, TOTAL_STAGES, "start")

    # ---- stage 1: LM Studio gate (fail-closed) ----
    lm_status, lm_detail = lm_loaded_models()
    if lm_status != "clear":
        verdict = ("WALLED: LM Studio gate: %s: %s"
                   % (lm_status, lm_detail))
        log("ABORT: %s" % verdict)
        emit_result({"item": "E9",
                     "stage": 1,
                     "status": "aborted"
                     if lm_status == "loaded"
                     else "blocked",
                     "verdict": verdict,
                     "flag_path": str(FLAG_PATH),
                     "gpu_state_start":
                         "unavailable: run aborted at "
                         "the LM Studio gate before "
                         "GPU state sampling",
                     "gpu_state_end":
                         "unavailable: run aborted at "
                         "the LM Studio gate before "
                         "GPU state sampling"})
        return 0
    log("  LM Studio gate: clear (no model loaded)")
    progress(1, TOTAL_STAGES, "lm-gate-clear")

    # ---- stage 2: flag check BEFORE any GPU work --
    # Read-only. This happens before the env header,
    # before GPU state sampling, and before the
    # child is launched: the seat's state is known
    # before anything crosses to the card.
    flag_rec = read_flag_state()
    log("  flag check (before any GPU work): "
        "present=%s, %s -> seat %s"
        % (flag_rec["present"],
           flag_rec["content_summary"],
           flag_rec["state"].upper()))
    if flag_rec["state"] == "off":
        log("  seat off: ran on CPU -- the live "
            "direction will take the CPU fallback; "
            "the GPU direction is exercised only as "
            "the labeled simulated opposite")
    progress(2, TOTAL_STAGES,
             "flag-checked-seat-%s" % flag_rec["state"])

    # ---- stage 3: env header + GPU state start ----
    print_env_header(flag_rec)
    GPU_STATE_START = log_gpu_state("start")
    progress(3, TOTAL_STAGES, "env-header-done")

    venv_py = TEST_VENV / "Scripts" / "python.exe"
    if not venv_py.is_file():
        verdict = ("WALLED: gfx1010 test venv python "
                   "not found at %s -- nothing tested"
                   % venv_py)
        log("RESULT: %s" % verdict)
        gpu_end = log_gpu_state("end")
        emit_result({"item": "E9", "stage": 1,
                     "status": "blocked",
                     "verdict": verdict,
                     "flag_path": str(FLAG_PATH),
                     "flag_as_found": flag_rec,
                     "gpu_state_start": GPU_STATE_START,
                     "gpu_state_end": gpu_end})
        return 0

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    child_path = RUN_DIR / "math_seat_stage1_child.py"
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    out_path = RUN_DIR / "math-seat-stage1-results.json"
    log("run dir: %s" % RUN_DIR)
    log("+ %s %s" % (venv_py, child_path))
    progress(4, TOTAL_STAGES, "child-launching")
    rc = None
    child_out = ""
    timed_out = False
    try:
        p = subprocess.run(
            [str(venv_py), str(child_path),
             str(TEST_VENV), str(out_path),
             str(RUN_DIR), str(FLAG_PATH)],
            capture_output=True,
            stdin=subprocess.DEVNULL,
            text=True, encoding="utf-8",
            errors="replace",
            timeout=CHILD_TIMEOUT_S)
        rc = p.returncode
        child_out = (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired as e:
        timed_out = True
        parts = []
        for chunk in (e.stdout, e.stderr):
            if chunk:
                parts.append(
                    chunk.decode("utf-8", "replace")
                    if isinstance(chunk, bytes)
                    else chunk)
        child_out = "".join(parts)
    if child_out:
        for ln in child_out.splitlines():
            log("  [child] %s" % ln)
    if timed_out:
        log("child timed out after %ds "
            "(subprocess.run timeout handling only)"
            % CHILD_TIMEOUT_S)
    else:
        log("child exit %s" % rc)
    progress(5, TOTAL_STAGES, "child-done")

    gpu_end = log_gpu_state("end")
    progress(6, TOTAL_STAGES, "gpu-state-end-done")
    state = None
    if out_path.is_file():
        try:
            state = json.loads(
                out_path.read_text(encoding="utf-8"))
        except Exception as e:
            log("results file unreadable: %r" % (e,))
    if timed_out:
        verdict = ("WALLED: child timed out after "
                   "%d s; partial results (if any) "
                   "are in %s" % (CHILD_TIMEOUT_S,
                                  out_path))
        emit_result({"item": "E9", "stage": 1,
                     "status": "blocked",
                     "verdict": verdict,
                     "flag_path": str(FLAG_PATH),
                     "flag_as_found": flag_rec,
                     "job_id": RUN_DIR.name,
                     "date": time.strftime("%Y-%m-%d"),
                     "run_dir": str(RUN_DIR),
                     "results_file": str(out_path),
                     "gpu_state_start": GPU_STATE_START,
                     "gpu_state_end": gpu_end})
        progress(7, TOTAL_STAGES, "done")
        return 0
    if state:
        log("--- summary ---")
        if state.get("device"):
            log("device: %s (index %s, arch %s)"
                % (state["device"].get("name"),
                   state["device"].get("index"),
                   state["device"].get("arch")))
        fa = state.get("flag_as_found") or {}
        log("  flag as found: present=%s, %s -> "
            "seat %s"
            % (fa.get("present"),
               fa.get("content_summary"),
               fa.get("state")))
        log("  flag unchanged by run: %s"
            % state.get("flag_unchanged_by_run"))
        for key in ("live", "simulated"):
            d = (state.get("directions") or {}).get(key)
            if not d:
                continue
            fb = d.get("fft_big") or {}
            mc = d.get("monte_carlo_big") or {}
            log("  %s direction (flag state in force: "
                "%s, simulated=%s): big batch seat %s; "
                "FFT %s roundtrips/s; MC pi %s "
                "samples/s; problems: %s"
                % (key, d.get("flag_state_in_force"),
                   d.get("simulated"),
                   d.get("big_batch_mandated_seat"),
                   fb.get("roundtrips_per_s"),
                   mc.get("samples_per_s"),
                   d.get("problems")))
            if d.get("fallback_statement"):
                log("    %s" % d["fallback_statement"])
        if state.get("verdict"):
            log("verdict: %s" % state["verdict"])
        if state.get("fatal"):
            log("fatal: %s" % state["fatal"])
        log("results: %s" % out_path)
    verdict = (state or {}).get(
        "verdict",
        "WALLED: child produced no verdict "
        "(exit %s)" % rc)
    status = "done"
    if (state or {}).get("fatal"):
        status = "blocked"
    elif not (state or {}).get("verdict"):
        status = "failed"
    summary = {"item": "E9", "stage": 1,
               "status": status,
               "verdict": verdict,
               "flag_path": str(FLAG_PATH),
               "flag_as_found": (state or {}).get(
                   "flag_as_found", flag_rec),
               "flag_after_run": (state or {}).get(
                   "flag_after_run"),
               "flag_unchanged_by_run": (state or {}).get(
                   "flag_unchanged_by_run"),
               "flag_content_sha256_before":
                   (state or {}).get(
                       "flag_content_sha256_before"),
               "flag_content_sha256_after":
                   (state or {}).get(
                       "flag_content_sha256_after"),
               "route_threshold_elements":
                   (state or {}).get(
                       "route_threshold_elements"),
               "directions": (state or {}).get(
                   "directions"),
               "job_id": RUN_DIR.name,
               "date": time.strftime("%Y-%m-%d"),
               "run_dir": str(RUN_DIR),
               "results_file": str(out_path),
               "gpu_state_start": GPU_STATE_START,
               "gpu_state_end": gpu_end,
               "ship": None,
               "catalog_entry": None,
               "catalog_candidate": None}
    if state:
        summary["device"] = state.get("device")
    emit_result(summary)
    progress(7, TOTAL_STAGES, "done")
    log("=== MATH SEAT STAGE 1 DONE (status=%s) ==="
        % status)
    return 0 if rc == 0 else (rc or 0)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        try:
            emit_result({
                "item": "E9", "stage": 1,
                "status": "blocked",
                "verdict": ("WALLED: parent crashed "
                            "before completion; see "
                            "traceback above"),
                "flag_path": str(FLAG_PATH),
                "gpu_state_start": GPU_STATE_START
                    or ("unavailable: parent crashed "
                        "before the start GPU "
                        "clock/power state could be "
                        "sampled"),
                "gpu_state_end":
                    "unavailable: parent crashed "
                    "before end-of-run GPU state "
                    "sampling"})
        except Exception:
            pass
        sys.exit(13)
