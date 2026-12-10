# math-seat-stage2.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) rolling
# queue, OFF-LABEL item E9 -- MATH SEAT, Stage 2
# (Cory's go, Dec 9, 2026, 18:18; Stage 1 PASSED:
# switch proven both directions, job
# 20261209-191815-math-seat-stage1).
#
# QUESTION: Stage 1 proved the seat as a switch.
# Stage 2 is the seat's first REAL consumer: the
# voice pipeline's pitch analysis, run through the
# seat vs the standing CPU route, on the SAME
# frames with the SAME algorithm. Do the outputs
# match, and does the seat WIN ON TIME on a real
# workload? One real end-to-end task, per Cory's
# rule that nothing is ready until one has run.
#
# THE WORKLOAD: harmonic-product-spectrum (HPS)
# pitch estimation -- the method this project
# actually uses for pitch verification of TTS
# audio. Plain autocorrelation locks onto
# harmonics / subharmonics; HPS is the standing
# method (project rule, Oct 16, 2026 TTS work).
# Algorithm, identical on both routes:
#   frames -> periodic Hann window -> FFT
#   magnitude spectrum -> harmonic product over
#   HARMONICS = 5 harmonics (magnitude at f times
#   magnitude at 2f, 3f, 4f, 5f, by decimation) ->
#   peak pick restricted to the plausible pitch
#   band 50-400 Hz -> parabolic interpolation on
#   the log HPS around the peak bin -> pitch in
#   Hz per frame.
# Peak picking + interpolation run through ONE
# shared CPU code path on the HPS product array
# for BOTH routes (stated judgment call: the peak
# pick is a few hundred bins per frame and is not
# the seat's question; the FFT + HPS product --
# the heavy math -- is what crosses to the card.
# The seat route's timing INCLUDES host->device
# transfer of the frames and device->host transfer
# of the HPS product, reported separately).
#
# INPUT (honest provenance, stated in the record):
#   PREFERRED: a REAL audio file found on the PC
#   in bounded, named search locations (see
#   AUDIO_SEARCH_ROOTS in the child): .wav files
#   only (stdlib wave decoding; no codec gamble),
#   read-only, single-level / depth-capped walks
#   with a hard cap on entries examined, venv and
#   site-packages folders skipped. Every location
#   searched, every candidate (name + size), and
#   the chosen file (name + size) are logged and
#   recorded. A usable real file needs >= 64 full
#   frames after decoding; if it yields fewer than
#   the big-batch frame count its frames are TILED
#   CYCLICALLY to fill the batch (judgment call,
#   stated here: tiling repeats identical pitch
#   content, so agreement and timing stay honest;
#   the tiling is recorded, never hidden).
#   FALLBACK (only if no usable real .wav is
#   found, and stated as synthetic in the record --
#   never dressed up as a real file): synthetic
#   harmonic tones with KNOWN ground-truth pitch:
#   fundamentals 75, 87, 120, 200 Hz (spanning
#   the band; 75/87 Hz are the project's deep TTS
#   voice range), 6 harmonics with amplitudes
#   0.7^(k-1), sample rate 24000 Hz (the TTS
#   output rate), generated frame by frame so
#   every frame is a pure single-pitch frame.
#   Synthetic ground truth lets the job ALSO
#   verify absolute pitch accuracy of BOTH
#   routes, not just CPU/GPU agreement.
#
# BATCH GEOMETRY (stated here, before measuring):
#   FRAME_LEN = 8192 samples (freq resolution
#     24000/8192 = 2.93 Hz/bin at 24 kHz; chosen
#     over 4096 so parabolic interpolation has a
#     fighting chance at the stated ground-truth
#     tolerances -- judgment call, stated here).
#   BIG batch: 4096 frames x 8192 = 33,554,432
#     elements >> ROUTE_THRESHOLD_ELEMENTS =
#     1,000,000 (the Stage 1 routing threshold,
#     unchanged). Hop = FRAME_LEN (non-
#     overlapping frames).
#   SMALL control: 32 frames x 8192 = 262,144
#     elements < threshold -> must route CPU in
#     BOTH directions (the threshold half of the
#     switch proof, as Stage 1 did).
#   Timing: 1 warmup + 3 timed reps per route,
#   median reported, all reps recorded. Frame
#   generation / file decoding is NOT timed (it
#   builds the shared input, identical for both
#   routes); per-route totals DO include the
#   window, FFT, HPS product, all transfers, and
#   the shared peak pick.
#
# THE FEATURE FLAG (unchanged from Stage 1;
# Cory's Inventions Lab Rule 2: every invention
# behind a feature flag with its fallback as the
# off state; off state = CPU):
#   FLAG PATH (exact, on the PC):
#     D:\YourProject\gpu-driver-research\windows\
#       gfx1010-test\math-seat-flag.txt
#   First line stripped + lowercased: "on" = seat
#   ON; off / missing / empty / unreadable / any
#   other first line = OFF (CPU fallback is the
#   fail-safe default). Read BEFORE any GPU batch
#   work (parent before launch, child before any
#   batch). THIS SCRIPT NEVER CREATES, DELETES,
#   OR MODIFIES THE FLAG FILE -- read-only, and
#   stability is proven by a full-content SHA-256
#   before/after comparison, exactly as Stage 1.
#
# PROVING BOTH DIRECTIONS IN ONE RUN, HONESTLY
# (Stage 1's design, unchanged):
#   (A) LIVE direction: the flag exactly as found.
#   (B) SIMULATED direction: the opposite state,
#       forced IN-PROCESS ONLY via an in-memory
#       override; every record labeled
#       simulated:true / "simulated flag state";
#       the real file is untouched.
#   Whichever direction is ON runs the DUAL
#   comparison: the big batch through the seat
#   route (5700 XT) AND through the standing CPU
#   route, same frames, same algorithm. Whichever
#   direction is OFF runs the big batch on CPU
#   only and states the fallback in-band ("seat
#   off: ran on CPU"); its pitches must match the
#   ON direction's CPU pitches (same answers
#   either way; only the seat changes).
#
# PASS GATES (stated here, in advance, ALL must
# hold for a PASS verdict; applied mechanically):
#   (1) PITCH AGREEMENT (ON direction): seat-route
#       per-frame pitch vs CPU-route per-frame
#       pitch on the same frames: median abs
#       difference <= 1.0 Hz AND >= 99% of frames
#       within 2.0 Hz. (Both routes run identical
#       math; FFT float differences are tiny, so
#       these bars should be met by a wide margin
#       -- a miss means a real divergence.)
#   (2) GROUND TRUTH (synthetic input only; if a
#       real file is used this gate is recorded
#       NOT APPLICABLE, never silently passed):
#       on steady frames (all frames except the
#       first frame of each pitch block), BOTH
#       routes recover the known pitch with
#       median abs error <= 2.0 Hz AND >= 95% of
#       steady frames within 3.0 Hz. (Bars set
#       from the 2.93 Hz bin width: interpolation
#       must beat one bin on the median frame.)
#   (3) SEAT WINS ON TIME (ON direction): seat
#       route median total time for the big batch
#       (transfers included) is STRICTLY FASTER
#       than the CPU route median total on the
#       same batch. If it does not win, the
#       verdict is an honest FAIL with the
#       numbers -- never a tuned re-run.
#   (4) ROUTING RULE HONORED: big batch element
#       count vs the 1,000,000 threshold stated
#       in the record; the small control batch
#       routes CPU in BOTH directions; the OFF
#       direction's big batch ran on CPU with the
#       fallback stated; the flag file is stable
#       for the whole run (full-content SHA-256
#       before == after, flag_unchanged_by_run).
# VERDICT CATEGORIES (stated in advance):
#   "PASS": all applicable gates hold.
#   "FAIL": any gate above does not hold; the
#     verdict names the gate and the numbers.
#   "WALLED": the device gate fails, the LM
#     Studio gate is not clear, no honest input
#     exists (no real file AND synthetic build
#     failed), the child cannot complete, or the
#     soft deadline is hit.
#
# JUDGMENT CALLS (all flagged here, up front):
#   - .wav-only real-file search (stdlib decode;
#     mp3/flac would need a codec this venv is
#     not proven to have).
#   - Real frames tiled cyclically to fill the
#     big batch when the file is short (above).
#   - Peak pick + interpolation shared on CPU
#     for both routes (above); the seat's claim
#     rests on FFT + HPS product + transfers.
#   - CPU route uses numpy when importable
#     (the standing route: numpy is what the
#     project's pitch checks run on), else
#     torch-CPU with identical math; which one
#     ran is recorded in-band.
#   - FRAME_LEN 8192 over 4096 for pitch
#     accuracy at the stated tolerances (above).
#   - Ground-truth steady-frame definition:
#     first frame of each pitch block excluded
#     even though frames are generated pure --
#     conservative, costs nothing.
#
# NO SHIP GATE AND NO CATALOG ENTRY: nothing is
# copied anywhere; ship and catalog keys are
# None in RESULT_JSON on every path.
#
# House rules (mirroring math-seat-stage1.py):
# fail-closed LM Studio gate (clear ONLY on a
# well-formed HTTP 200, status exactly 200, from
# 127.0.0.1:1298 /api/v0/models listing no loaded
# model, OR a definitive connection-refused on
# that loopback port; anything else indeterminate
# aborts); environment header (versions reported
# by the child from inside the gfx1010 venv, GPU
# name + arch, input file names AND sizes); GPU
# clock/power sampled at start and end with
# explicit unavailable-with-reason strings on
# EVERY exit path (never a bare None); PROGRESS
# lines (label/done/total/value); RESULT_JSON on
# every exit path; children ONLY via
# subprocess.run (argv-form, stdin DEVNULL,
# bounded timeouts); stdlib-only parent; pure
# ASCII; writes confined to the job run folder;
# the flag file and any input audio are
# READ-ONLY; no downloads; no network beyond the
# localhost LM Studio check; LM Studio and
# Unsloth state never touched (the gate only
# reads).
#
# DEADLINE ARITHMETIC (agent hard cap 7200 s):
# parent child timeout 2400 s; child soft
# deadline 1800 s; parent-side bounded extras:
# LM gate ~5 s, CIM driver query 60 s, GPU state
# sampling 4 calls x 60 s x 2 (start+end) = 480 s
# worst case, plus result handling -- total worst
# case ~2950 s, well under the 7200 s cap.
#
# Device gate: the child pins the RX 5700 XT BY
# NAME (name contains "5700 XT") AND arch
# (gcnArchName gfx1010 or gfx1010:<features>)
# through torch BEFORE any measurement, and
# fails closed otherwise. No other card is ever
# benchmarked; indexes are never assumed.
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
CHILD_TIMEOUT_S = 2400
START = time.time()
GPU_STATE_START = ("unavailable: GPU clock/power "
                   "not sampled yet (initial state; "
                   "no sample taken)")

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
TEST_ROOT = BASE / "gfx1010-test"
TEST_VENV = TEST_ROOT / "venv-gfx1010"
RUN_DIR = TEST_ROOT / ("run-math-seat-stage2-"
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
    print("PROGRESS label=math-seat-stage2 "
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
# math-seat-stage1.py / non-graphics-compute.py
# (E5). Clear ONLY on a well-formed HTTP 200
# (status exactly 200; a status of None is
# indeterminate) with no loaded model, or a
# definitive connection-refused on 127.0.0.1:1298.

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
    log("  deliverables: NONE -- E9 Stage 2 ships "
        "nothing and writes no catalog entry; the "
        "real-consumer proof is the deliverable")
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
    every path (E9 Stage 2 has no ship gate and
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
            "stage": 2,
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
# stage 2: device gate -> stage 3: input (bounded
# real .wav search, else honest synthetic fallback
# with known ground truth) -> stage 4: LIVE
# direction -> stage 5: SIMULATED direction
# (opposite state, in-memory override only) ->
# stage 6: verdict. The direction that is ON runs
# the dual CPU-vs-seat comparison; the direction
# that is OFF runs CPU only and states the
# fallback. Results JSON is flushed after every
# stage so a hard crash still leaves earlier
# findings on disk. NOTE: embedded verbatim as
# CHILD_CODE by the parent; it must never contain
# a triple-single-quote sequence or a
# triple-double-quote sequence.

CHILD_CODE = r'''
# math_seat_stage2_child.py -- child of
# math-seat-stage2.py (item E9, Stage 2). Runs
# inside the gfx1010 venv.
import hashlib
import json
import math
import os
import sys
import time
import wave
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SOFT_DEADLINE_S = 1800
T0 = time.time()

# Routing rule (Stage 1, unchanged): a workload
# crosses to the GPU only when the seat is ON and
# its size is at or above this threshold.
ROUTE_THRESHOLD_ELEMENTS = 1000000

# Batch geometry (stated in the parent header
# before measuring).
SAMPLE_RATE = 24000
FRAME_LEN = 8192
BIG_FRAMES = 4096
SMALL_FRAMES = 32
HARMONICS = 5
BAND_LO_HZ = 50.0
BAND_HI_HZ = 400.0
TIMING_REPS = 3

# Synthetic ground truth (fallback input only).
SYNTH_PITCHES_HZ = [75.0, 87.0, 120.0, 200.0]
SYNTH_HARMONICS = 6
SYNTH_DECAY = 0.7

# PASS gates (stated in the parent header in
# advance; applied mechanically in stage 6).
AGREE_MEDIAN_TOL_HZ = 1.0
AGREE_WITHIN_HZ = 2.0
AGREE_WITHIN_PCT = 99.0
GT_MEDIAN_TOL_HZ = 2.0
GT_WITHIN_HZ = 3.0
GT_WITHIN_PCT = 95.0

# Bounded real-audio search: named roots, .wav
# only, depth-capped walks, hard cap on entries
# examined, venv / site-packages skipped. Paths
# are built from the run arguments + home, never
# scanned drive-wide.
SEARCH_MAX_ENTRIES_PER_ROOT = 4000
SEARCH_MAX_DEPTH = 4
SEARCH_MIN_WAV_BYTES = 10000
SEARCH_MAX_WAV_BYTES = 200 * 1024 * 1024
MIN_REAL_FRAMES = 64
MAX_WAV_TRIES = 5
SKIP_DIR_NAMES = ("venv", "venv-rocm10",
                  "venv-gfx1010", "venv-igpu",
                  "site-packages", "__pycache__",
                  ".git", "node_modules")


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=math-seat-stage2 "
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
    # text, so a same-length edit to any later line
    # is caught by the before/after comparison.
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


def search_real_wavs(roots):
    # Bounded, read-only search. Returns (searched,
    # candidates): searched records each root, how
    # many entries were examined, and how many .wav
    # candidates were seen; candidates is a list of
    # {"path", "size_bytes"} sorted largest first
    # (deterministic choice: most audio wins).
    searched = []
    candidates = []
    for root in roots:
        rec = {"root": root, "exists": False,
               "entries_examined": 0,
               "wav_candidates": 0,
               "capped": False}
        base = Path(root)
        if not base.is_dir():
            searched.append(rec)
            continue
        rec["exists"] = True
        base_depth = len(base.parts)
        examined = 0
        capped = False
        for dirpath, dirnames, filenames in os.walk(
                str(base)):
            depth = len(Path(dirpath).parts) - base_depth
            dirnames[:] = [
                d for d in dirnames
                if d.lower() not in SKIP_DIR_NAMES
                and not d.lower().startswith("venv")]
            if depth >= SEARCH_MAX_DEPTH:
                dirnames[:] = []
            for fn in filenames:
                examined += 1
                if examined > SEARCH_MAX_ENTRIES_PER_ROOT:
                    capped = True
                    break
                if not fn.lower().endswith(".wav"):
                    continue
                fp = Path(dirpath) / fn
                try:
                    size = fp.stat().st_size
                except Exception:
                    continue
                if size < SEARCH_MIN_WAV_BYTES \
                        or size > SEARCH_MAX_WAV_BYTES:
                    continue
                rec["wav_candidates"] += 1
                candidates.append(
                    {"path": str(fp), "size_bytes": size})
            if capped:
                break
        rec["entries_examined"] = examined
        rec["capped"] = capped
        searched.append(rec)
        log("  audio search: %s exists=%s examined=%d "
            "wav_candidates=%d capped=%s"
            % (root, rec["exists"], examined,
               rec["wav_candidates"], capped))
    candidates.sort(key=lambda c: -c["size_bytes"])
    return searched, candidates


def load_wav_frames(np, path):
    # Decode a .wav with stdlib wave -> mono float32
    # in [-1, 1], then slice non-overlapping frames.
    # Returns (frames_np, sample_rate, n_samples) or
    # raises. The file is opened read-only.
    with wave.open(path, "rb") as w:
        nch = w.getnchannels()
        sw = w.getsampwidth()
        sr = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)
    if sw == 1:
        a = np.frombuffer(raw, dtype=np.uint8)
        a = (a.astype(np.float32) - 128.0) / 128.0
    elif sw == 2:
        a = np.frombuffer(
            raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        a = np.frombuffer(
            raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError("unsupported sample width %d" % sw)
    if nch > 1:
        a = a[: (len(a) // nch) * nch].reshape(-1, nch)
        a = a.mean(axis=1)
    nframes = len(a) // FRAME_LEN
    a = a[: nframes * FRAME_LEN].reshape(nframes, FRAME_LEN)
    return np.ascontiguousarray(a, dtype=np.float32), sr, len(a)


def tile_to_big(frames_np, np):
    # Cyclically tile (or truncate) a frame array to
    # exactly BIG_FRAMES frames. Returns (array,
    # source_frames, tiled_bool). Tiling repeats
    # identical pitch content; it is recorded by the
    # caller, never hidden.
    src = frames_np.shape[0]
    if src == BIG_FRAMES:
        return frames_np, src, False
    if src > BIG_FRAMES:
        return np.ascontiguousarray(frames_np[:BIG_FRAMES]), src, False
    reps = (BIG_FRAMES + src - 1) // src
    tiled = np.tile(frames_np, (reps, 1))[:BIG_FRAMES]
    return np.ascontiguousarray(tiled), src, True


def build_synthetic(np):
    # Frame-by-frame harmonic tones with KNOWN
    # ground-truth pitch. BIG_FRAMES split into
    # len(SYNTH_PITCHES_HZ) equal blocks; every
    # frame is a pure single-pitch frame (frame-
    # local phase), fundamental + SYNTH_HARMONICS
    # harmonics at SYNTH_DECAY^(k-1) amplitude.
    # Returns (frames_np float32, ground_truth list,
    # steady_mask list). Steady = every frame
    # except the first frame of each pitch block
    # (conservative; stated in the header).
    per_block = BIG_FRAMES // len(SYNTH_PITCHES_HZ)
    t = np.arange(FRAME_LEN, dtype=np.float64) / float(SAMPLE_RATE)
    frames = np.empty((BIG_FRAMES, FRAME_LEN),
                      dtype=np.float32)
    gt = [0.0] * BIG_FRAMES
    steady = [True] * BIG_FRAMES
    chunk = 256
    for start in range(0, BIG_FRAMES, chunk):
        stop = min(start + chunk, BIG_FRAMES)
        for i in range(start, stop):
            block = min(i // per_block,
                        len(SYNTH_PITCHES_HZ) - 1)
            f0 = SYNTH_PITCHES_HZ[block]
            gt[i] = f0
            if i % per_block == 0:
                steady[i] = False
            sig = np.zeros(FRAME_LEN, dtype=np.float64)
            for k in range(1, SYNTH_HARMONICS + 1):
                sig += (SYNTH_DECAY ** (k - 1)) * np.sin(
                    2.0 * math.pi * k * f0 * t)
            frames[i] = (0.5 * sig).astype(np.float32)
        log("  synthetic build: frames %d/%d"
            % (stop, BIG_FRAMES))
    return frames, gt, steady


def hps_product_np(np, mag):
    # Harmonic product over HARMONICS harmonics by
    # decimation of the magnitude spectrum. mag:
    # (frames, FRAME_LEN//2 + 1). Output length is
    # ceil(nbins / HARMONICS).
    nbins = mag.shape[1]
    out_len = (nbins + HARMONICS - 1) // HARMONICS
    prod = mag[:, :out_len].copy()
    for h in range(2, HARMONICS + 1):
        dec = mag[:, ::h]
        prod = prod * dec[:, :out_len]
    return prod


def hps_product_torch(torch, mag):
    nbins = mag.shape[1]
    out_len = (nbins + HARMONICS - 1) // HARMONICS
    prod = mag[:, :out_len].clone()
    for h in range(2, HARMONICS + 1):
        dec = mag[:, ::h]
        prod = prod * dec[:, :out_len]
    return prod


def peak_pick(np, prod, sample_rate):
    # ONE shared code path for both routes: peak in
    # the 50-400 Hz band of the HPS product, then
    # parabolic interpolation on log values.
    # prod: numpy (frames, out_len). Returns a list
    # of pitch Hz per frame.
    bin_hz = float(sample_rate) / float(FRAME_LEN)
    kmin = int(math.ceil(BAND_LO_HZ / bin_hz))
    kmax = int(math.floor(BAND_HI_HZ / bin_hz))
    kmax = min(kmax, prod.shape[1] - 2)
    kmin = max(kmin, 1)
    band = prod[:, kmin:kmax + 1]
    peak_rel = np.argmax(band, axis=1)
    pitches = []
    for i in range(prod.shape[0]):
        k = kmin + int(peak_rel[i])
        delta = 0.0
        if 1 <= k < prod.shape[1] - 1:
            a = math.log(max(float(prod[i, k - 1]), 1e-30))
            b = math.log(max(float(prod[i, k]), 1e-30))
            c = math.log(max(float(prod[i, k + 1]), 1e-30))
            denom = a - 2.0 * b + c
            if denom != 0.0:
                delta = 0.5 * (a - c) / denom
                if delta > 1.0:
                    delta = 1.0
                if delta < -1.0:
                    delta = -1.0
        pitches.append((k + delta) * bin_hz)
    return pitches


def diff_stats(np, a, b):
    # Agreement stats between two pitch lists.
    d = np.abs(np.asarray(a, dtype=np.float64)
               - np.asarray(b, dtype=np.float64))
    return {"median_abs_hz": float(np.median(d)),
            "mean_abs_hz": float(np.mean(d)),
            "max_abs_hz": float(np.max(d)),
            "pct_within_2hz": float(
                100.0 * np.mean(d <= AGREE_WITHIN_HZ)),
            "n_frames": int(len(d))}


def gt_stats(np, pitches, gt, steady):
    # Ground-truth stats on steady frames only.
    errs = [abs(p - g) for p, g, s
            in zip(pitches, gt, steady) if s]
    d = np.asarray(errs, dtype=np.float64)
    return {"median_abs_err_hz": float(np.median(d)),
            "mean_abs_err_hz": float(np.mean(d)),
            "max_abs_err_hz": float(np.max(d)),
            "pct_within_3hz": float(
                100.0 * np.mean(d <= GT_WITHIN_HZ)),
            "n_steady_frames": int(len(d))}


def main():
    env_dir = sys.argv[1]
    out_path = sys.argv[2]
    run_dir = Path(sys.argv[3])
    flag_path = sys.argv[4]
    test_root = str(Path(flag_path).parent)
    expect_root = Path(env_dir).resolve()
    log("math seat stage2 child env_dir=%s" % env_dir)
    log("run dir: %s" % run_dir)
    log("flag path (read-only): %s" % flag_path)
    state = {"env_dir": env_dir,
             "run_dir": str(run_dir),
             "flag_path": flag_path,
             "route_threshold_elements":
                 ROUTE_THRESHOLD_ELEMENTS,
             "batch": {"frame_len": FRAME_LEN,
                       "big_frames": BIG_FRAMES,
                       "big_elements":
                           FRAME_LEN * BIG_FRAMES,
                       "small_frames": SMALL_FRAMES,
                       "small_elements":
                           FRAME_LEN * SMALL_FRAMES,
                       "harmonics": HARMONICS,
                       "band_hz": [BAND_LO_HZ, BAND_HI_HZ]},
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
    flag_rec = read_flag(flag_path)
    state["flag_as_found"] = flag_rec
    live_seat_on = (flag_rec["state"] == "on")
    log("flag as found: present=%s, %s -> seat %s"
        % (flag_rec["present"],
           flag_rec["content_summary"],
           flag_rec["state"].upper()))
    save()
    progress(1, 7, "flag-read-seat-%s"
             % flag_rec["state"])

    # ---------- stage 2: torch + device gate -----
    try:
        import torch
    except Exception as e:
        return walled("torch import failed in the "
                      "gfx1010 venv: %r" % (e,))
    try:
        import numpy as np
        numpy_ok = True
        numpy_version = np.__version__
    except Exception as e:
        np = None
        numpy_ok = False
        numpy_version = ("unavailable: numpy import "
                         "failed: %r" % (e,))
    state["torch_version"] = torch.__version__
    state["numpy_version"] = numpy_version
    state["cpu_route_impl"] = (
        "numpy" if numpy_ok else "torch-cpu (numpy "
        "unavailable; identical math, recorded)")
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
    log("torch %s hip %s numpy %s (under venv: %s, "
        "cpu threads: %s)"
        % (state["torch_version"],
           state["hip_version"], numpy_version,
           state["torch_under_venv"],
           state["cpu_threads"]))
    if not numpy_ok:
        # Synthetic build, wav decode and stats are
        # written against numpy; torch can stand in
        # for arrays via its numpy bridge only when
        # numpy exists. Without numpy there is no
        # honest input path in this child.
        return walled("numpy unavailable in the "
                      "gfx1010 venv: no honest input "
                      "or CPU-route path")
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
    progress(2, 7, "device-gate-pass")

    def sync():
        torch.cuda.synchronize(dev_idx)

    # Periodic Hann window from the formula, built
    # identically for both routes (np.hanning is
    # symmetric; torch hann_window defaults to
    # periodic -- the formula removes the doubt).
    n_idx = np.arange(FRAME_LEN, dtype=np.float64)
    window_np = (0.5 - 0.5 * np.cos(
        2.0 * math.pi * n_idx / float(FRAME_LEN))
        ).astype(np.float32)
    window_t = torch.from_numpy(window_np)

    # ---------- stage 3: input -------------------
    # Bounded real .wav search first (read-only);
    # honest synthetic fallback with ground truth.
    if deadline_hit():
        return walled("soft deadline hit before "
                      "input build")
    home = str(Path.home())
    search_roots = [
        test_root,
        str(Path(test_root).parent),
        str(Path(test_root).parent.parent),
        os.path.join(home, "Music"),
        os.path.join(home, "Documents"),
        os.path.join(home, "Downloads"),
    ]
    log("stage 3: bounded real-audio search (.wav "
        "only, read-only) in %d named roots"
        % len(search_roots))
    searched, candidates = search_real_wavs(search_roots)
    input_rec = {"searched": searched,
                 "candidates_found": candidates[:20],
                 "source": None}
    frames_np = None
    sample_rate = SAMPLE_RATE
    ground_truth = None
    steady_mask = None
    tries = 0
    for cand in candidates:
        if tries >= MAX_WAV_TRIES or frames_np is not None:
            break
        tries += 1
        try:
            fr, sr, _ns = load_wav_frames(np, cand["path"])
        except Exception as e:
            log("  wav candidate unusable: %s (%r)"
                % (cand["path"], e))
            continue
        if fr.shape[0] < MIN_REAL_FRAMES:
            log("  wav candidate too short: %s "
                "(%d frames < %d)"
                % (cand["path"], fr.shape[0],
                   MIN_REAL_FRAMES))
            continue
        if sr < 8000 or sr > 48000:
            log("  wav candidate sample rate out of "
                "range: %s (%d Hz)" % (cand["path"], sr))
            continue
        frames_np, src_frames, tiled = tile_to_big(fr, np)
        sample_rate = sr
        input_rec["source"] = "real_file"
        input_rec["chosen_file"] = cand["path"]
        input_rec["chosen_file_size_bytes"] = \
            cand["size_bytes"]
        input_rec["real_sample_rate_hz"] = sr
        input_rec["real_source_frames"] = src_frames
        input_rec["tiled_cyclically"] = tiled
        log("  input: REAL file %s (%d bytes, %d Hz, "
            "%d source frames, tiled=%s)"
            % (cand["path"], cand["size_bytes"], sr,
               src_frames, tiled))
    if frames_np is None:
        log("  input: no usable real .wav found in "
            "the bounded search -- falling back to "
            "SYNTHETIC harmonic tones with known "
            "ground-truth pitches (stated honestly; "
            "no real file is claimed)")
        frames_np, ground_truth, steady_mask = \
            build_synthetic(np)
        sample_rate = SAMPLE_RATE
        input_rec["source"] = "synthetic"
        input_rec["synthetic"] = {
            "pitches_hz": SYNTH_PITCHES_HZ,
            "harmonics": SYNTH_HARMONICS,
            "decay": SYNTH_DECAY,
            "sample_rate_hz": SAMPLE_RATE,
            "note": ("synthetic fallback: no usable "
                     "real .wav was found in the "
                     "bounded named search locations "
                     "recorded above")}
    state["input"] = input_rec
    state["sample_rate_hz"] = sample_rate
    state["batch"]["freq_resolution_hz"] = \
        float(sample_rate) / float(FRAME_LEN)
    log("  batch: %d frames x %d samples = %d "
        "elements (threshold %d); sample rate %d Hz"
        % (BIG_FRAMES, FRAME_LEN,
           BIG_FRAMES * FRAME_LEN,
           ROUTE_THRESHOLD_ELEMENTS, sample_rate))
    save()
    progress(3, 7, "input-ready-%s"
             % input_rec["source"])

    frames_t = torch.from_numpy(frames_np)
    small_np = np.ascontiguousarray(frames_np[:SMALL_FRAMES])
    small_t = torch.from_numpy(small_np)

    # ---------- the two routes -------------------
    # Same frames, same algorithm. CPU route:
    # numpy (or torch-CPU) FFT + HPS product, then
    # the shared peak pick. Seat route: frames to
    # the verified 5700 XT, torch FFT + HPS
    # product there, HPS product back, then the
    # SAME shared peak pick. Seat timing includes
    # both transfers, broken out in the record.

    def cpu_route(frames, reps):
        totals = []
        last = None
        for _ in range(reps):
            t0 = time.perf_counter()
            if numpy_ok:
                mag = np.abs(np.fft.rfft(
                    frames * window_np, axis=1))
                prod = hps_product_np(np, mag)
            else:
                ft = torch.from_numpy(frames)
                mag = torch.abs(torch.fft.rfft(
                    ft * window_t, dim=1)).numpy()
                prod = hps_product_np(np, mag)
            pitches = peak_pick(np, prod, sample_rate)
            totals.append(time.perf_counter() - t0)
            last = pitches
        return last, totals

    def seat_route(frames_t_in, reps):
        totals = []
        h2d_list = []
        compute_list = []
        d2h_list = []
        last = None
        for _ in range(reps):
            t_all = time.perf_counter()
            t0 = time.perf_counter()
            x = frames_t_in.to(dev)
            sync()
            h2d = time.perf_counter() - t0
            t1 = time.perf_counter()
            mag = torch.abs(torch.fft.rfft(
                x * window_t.to(dev), dim=1))
            prod_t = hps_product_torch(torch, mag)
            sync()
            compute = time.perf_counter() - t1
            t2 = time.perf_counter()
            prod = prod_t.detach().cpu().numpy()
            sync()
            d2h = time.perf_counter() - t2
            pitches = peak_pick(np, prod, sample_rate)
            totals.append(time.perf_counter() - t_all)
            h2d_list.append(h2d)
            compute_list.append(compute)
            d2h_list.append(d2h)
            last = pitches
            del x, mag, prod_t
        return last, totals, h2d_list, compute_list, d2h_list

    def run_direction(label, seat_on, simulated):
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
        big_seat = route_for(FRAME_LEN * BIG_FRAMES,
                             seat_on)
        d["big_batch_mandated_seat"] = big_seat
        d["big_batch_elements"] = FRAME_LEN * BIG_FRAMES
        # CPU route always runs on the big batch in
        # the ON direction (it is the standing route
        # the seat must match and beat); in the OFF
        # direction the CPU run IS the direction run.
        cpu_pitches, cpu_totals = cpu_route(
            frames_np, TIMING_REPS + 1)
        cpu_median = median(cpu_totals[1:])
        d["cpu_route"] = {
            "seat_actually_ran": "cpu",
            "impl": state["cpu_route_impl"],
            "reps_seconds": cpu_totals[1:],
            "median_seconds": cpu_median,
            "frames_per_s": BIG_FRAMES / cpu_median}
        log("    CPU route: median %.4f s over %d "
            "reps (%.1f frames/s)"
            % (cpu_median, TIMING_REPS,
               BIG_FRAMES / cpu_median))
        if big_seat == "gpu":
            seat_pitches, seat_totals, h2d, comp, d2h = \
                seat_route(frames_t, TIMING_REPS + 1)
            seat_median = median(seat_totals[1:])
            d["seat_route"] = {
                "seat_actually_ran": "gpu",
                "reps_seconds": seat_totals[1:],
                "median_seconds": seat_median,
                "frames_per_s": BIG_FRAMES / seat_median,
                "transfer_in_median_s": median(h2d[1:]),
                "compute_median_s": median(comp[1:]),
                "transfer_out_median_s": median(d2h[1:]),
                "includes_transfers": True}
            log("    seat route (5700 XT): median "
                "%.4f s over %d reps (%.1f frames/s; "
                "H2D %.4f + compute %.4f + D2H %.4f)"
                % (seat_median, TIMING_REPS,
                   BIG_FRAMES / seat_median,
                   median(h2d[1:]), median(comp[1:]),
                   median(d2h[1:])))
            d["agreement"] = diff_stats(
                np, seat_pitches, cpu_pitches)
            log("    agreement: median abs diff "
                "%.4f Hz, %.2f%% within %.1f Hz"
                % (d["agreement"]["median_abs_hz"],
                   d["agreement"]["pct_within_2hz"],
                   AGREE_WITHIN_HZ))
            d["seat_wins_on_time"] = bool(
                seat_median < cpu_median)
            d["speedup_vs_cpu"] = cpu_median / seat_median
            if ground_truth is not None:
                d["ground_truth_cpu"] = gt_stats(
                    np, cpu_pitches, ground_truth,
                    steady_mask)
                d["ground_truth_seat"] = gt_stats(
                    np, seat_pitches, ground_truth,
                    steady_mask)
                log("    ground truth (steady "
                    "frames): CPU median err %.4f Hz; "
                    "seat median err %.4f Hz"
                    % (d["ground_truth_cpu"]
                       ["median_abs_err_hz"],
                       d["ground_truth_seat"]
                       ["median_abs_err_hz"]))
            d["_seat_pitches"] = seat_pitches
        else:
            d["fallback_statement"] = (
                "seat off: ran on CPU")
            log("    seat off: ran on CPU (fallback, "
                "per the feature-flag rule)")
        d["_cpu_pitches"] = cpu_pitches
        # Small control: below threshold, must
        # route CPU in both directions.
        small_seat = route_for(
            FRAME_LEN * SMALL_FRAMES, seat_on)
        d["small_control_mandated_seat"] = small_seat
        sc_pitches, sc_totals = cpu_route(small_np, 1)
        d["small_control"] = {
            "elements": FRAME_LEN * SMALL_FRAMES,
            "routed_seat": small_seat,
            "seat_actually_ran": "cpu",
            "seconds": sc_totals[0],
            "pitch_first_frame_hz": sc_pitches[0]}
        log("    small control: %d elements routed "
            "%s, ran on cpu (%.4f s)"
            % (FRAME_LEN * SMALL_FRAMES, small_seat,
               sc_totals[0]))
        return d

    # ---------- stage 4: LIVE direction ----------
    if deadline_hit():
        return walled("soft deadline hit before the "
                      "live direction")
    log("stage 4: LIVE direction (flag as found)")
    live = run_direction("live", live_seat_on, False)
    state["directions"]["live"] = {
        k: v for k, v in live.items()
        if not k.startswith("_")}
    save()
    progress(4, 7, "live-direction-done")

    # ---------- stage 5: SIMULATED direction -----
    if deadline_hit():
        return walled("soft deadline hit before the "
                      "simulated direction")
    simulated_seat_on = not live_seat_on
    log("stage 5: SIMULATED direction (simulated "
        "flag state: %s; in-memory override only, "
        "real flag file untouched)"
        % ("on" if simulated_seat_on else "off"))
    sim = run_direction("simulated",
                        simulated_seat_on, True)
    state["directions"]["simulated"] = {
        k: v for k, v in sim.items()
        if not k.startswith("_")}
    save()
    progress(5, 7, "simulated-direction-done")

    # ---------- stage 6: verdict -----------------
    # Mechanical application of the header gates.
    # The ON direction (whichever it was) carries
    # gates 1-3; gate 4 spans both directions plus
    # flag stability (full-content SHA-256).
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
    on_dir = live if live_seat_on else sim
    off_dir = sim if live_seat_on else live
    on_rec = state["directions"][
        "live" if live_seat_on else "simulated"]
    off_rec = state["directions"][
        "simulated" if live_seat_on else "live"]
    gates = {}
    # Gate 1: pitch agreement (ON direction).
    ag = on_rec.get("agreement") or {}
    gates["gate1_agreement"] = bool(
        ag.get("median_abs_hz") is not None
        and ag["median_abs_hz"] <= AGREE_MEDIAN_TOL_HZ
        and ag.get("pct_within_2hz") is not None
        and ag["pct_within_2hz"] >= AGREE_WITHIN_PCT)
    # Gate 2: ground truth (synthetic only).
    if ground_truth is not None:
        gt_ok = True
        for key in ("ground_truth_cpu",
                    "ground_truth_seat"):
            g = on_rec.get(key) or {}
            if not (g.get("median_abs_err_hz")
                    is not None
                    and g["median_abs_err_hz"]
                    <= GT_MEDIAN_TOL_HZ
                    and g.get("pct_within_3hz")
                    is not None
                    and g["pct_within_3hz"]
                    >= GT_WITHIN_PCT):
                gt_ok = False
        gates["gate2_ground_truth"] = gt_ok
        gates["gate2_applicable"] = True
    else:
        gates["gate2_ground_truth"] = None
        gates["gate2_applicable"] = False
        gates["gate2_note"] = (
            "not applicable: a real audio file was "
            "used, so no ground-truth pitch exists; "
            "recorded, never silently passed")
    # Gate 3: seat wins on time (ON direction).
    gates["gate3_seat_wins_on_time"] = bool(
        on_rec.get("seat_wins_on_time"))
    # Gate 4: routing honored + flag stable + the
    # OFF direction answers match the ON CPU route.
    off_vs_on = diff_stats(
        np, off_dir["_cpu_pitches"],
        on_dir["_cpu_pitches"])
    state["off_vs_on_cpu_agreement"] = off_vs_on
    gates["gate4_routing"] = bool(
        on_rec.get("big_batch_mandated_seat") == "gpu"
        and off_rec.get("big_batch_mandated_seat")
        == "cpu"
        and off_rec.get("fallback_statement")
        == "seat off: ran on CPU"
        and on_rec.get("small_control_mandated_seat")
        == "cpu"
        and off_rec.get("small_control_mandated_seat")
        == "cpu"
        and (on_rec.get("small_control") or {})
        .get("seat_actually_ran") == "cpu"
        and (off_rec.get("small_control") or {})
        .get("seat_actually_ran") == "cpu"
        and off_vs_on["median_abs_hz"]
        <= AGREE_MEDIAN_TOL_HZ
        and state["flag_unchanged_by_run"])
    state["gates"] = gates
    applicable = [gates["gate1_agreement"],
                  gates["gate3_seat_wins_on_time"],
                  gates["gate4_routing"]]
    if gates["gate2_applicable"]:
        applicable.append(gates["gate2_ground_truth"])
    seat_rec = on_rec.get("seat_route") or {}
    cpu_rec = on_rec.get("cpu_route") or {}
    if all(applicable):
        state["verdict"] = (
            "PASS: HPS pitch analysis through the "
            "math seat matches the standing CPU "
            "route and beats it on time. Input: %s. "
            "ON direction (%s): agreement median "
            "abs diff %s Hz, %s%% of frames within "
            "%.1f Hz; seat median %s s vs CPU "
            "median %s s (speedup %s, transfers "
            "included: H2D %s s, compute %s s, D2H "
            "%s s); ground truth %s; small control "
            "(%d elements) routed CPU in both "
            "directions; OFF direction ran on CPU "
            "with the fallback stated and matching "
            "answers; flag stable all run "
            "(flag_unchanged_by_run=true)"
            % (input_rec["source"],
               on_rec["label"],
               ("%.4f" % ag["median_abs_hz"])
               if ag.get("median_abs_hz") is not None
               else "unavailable",
               ("%.2f" % ag["pct_within_2hz"])
               if ag.get("pct_within_2hz") is not None
               else "unavailable",
               AGREE_WITHIN_HZ,
               ("%.4f" % seat_rec["median_seconds"])
               if seat_rec.get("median_seconds")
               is not None else "unavailable",
               ("%.4f" % cpu_rec["median_seconds"])
               if cpu_rec.get("median_seconds")
               is not None else "unavailable",
               ("%.2fx" % on_rec["speedup_vs_cpu"])
               if on_rec.get("speedup_vs_cpu")
               is not None else "unavailable",
               ("%.4f" % seat_rec[
                   "transfer_in_median_s"])
               if seat_rec.get("transfer_in_median_s")
               is not None else "unavailable",
               ("%.4f" % seat_rec["compute_median_s"])
               if seat_rec.get("compute_median_s")
               is not None else "unavailable",
               ("%.4f" % seat_rec[
                   "transfer_out_median_s"])
               if seat_rec.get("transfer_out_median_s")
               is not None else "unavailable",
               ("gate passed (synthetic known "
                "pitches, both routes)"
                if gates["gate2_applicable"] else
                "not applicable (real file, no "
                "ground truth)"),
               FRAME_LEN * SMALL_FRAMES))
    else:
        fails = []
        if not gates["gate1_agreement"]:
            fails.append(
                "gate 1 agreement (median abs diff "
                "%s Hz vs tol %.1f; %s%% within "
                "%.1f Hz vs %.1f%%)"
                % (ag.get("median_abs_hz"),
                   AGREE_MEDIAN_TOL_HZ,
                   ag.get("pct_within_2hz"),
                   AGREE_WITHIN_HZ, AGREE_WITHIN_PCT))
        if gates["gate2_applicable"] and not gates[
                "gate2_ground_truth"]:
            fails.append(
                "gate 2 ground truth (CPU %s; seat "
                "%s; bars: median err <= %.1f Hz "
                "and >= %.1f%% within %.1f Hz)"
                % (on_rec.get("ground_truth_cpu"),
                   on_rec.get("ground_truth_seat"),
                   GT_MEDIAN_TOL_HZ, GT_WITHIN_PCT,
                   GT_WITHIN_HZ))
        if not gates["gate3_seat_wins_on_time"]:
            fails.append(
                "gate 3 seat wins on time (seat "
                "median %s s vs CPU median %s s, "
                "transfers included -- honest "
                "numbers, no tuned re-run)"
                % (seat_rec.get("median_seconds"),
                   cpu_rec.get("median_seconds")))
        if not gates["gate4_routing"]:
            fails.append(
                "gate 4 routing (on mandated %s, "
                "off mandated %s, small control on "
                "%s / off %s, off-vs-on CPU median "
                "abs diff %s Hz, "
                "flag_unchanged_by_run=%s)"
                % (on_rec.get("big_batch_mandated_seat"),
                   off_rec.get(
                       "big_batch_mandated_seat"),
                   (on_rec.get("small_control") or {})
                   .get("seat_actually_ran"),
                   (off_rec.get("small_control") or {})
                   .get("seat_actually_ran"),
                   off_vs_on["median_abs_hz"],
                   state["flag_unchanged_by_run"]))
        state["verdict"] = "FAIL: " + "; ".join(fails)
    save()
    log("RESULT: %s" % state["verdict"])
    progress(6, 7, "verdict-done")
    progress(7, 7, "done")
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
    log("=== MATH SEAT STAGE 2: RX 5700 XT "
        "(gfx1010) -- item E9, off-label ===")
    log("  Question: does the seat's first real "
        "consumer -- HPS pitch analysis from the "
        "voice pipeline -- match the standing CPU "
        "route and beat it on time? The flag file "
        "is checked BEFORE any GPU work; the batch "
        "runs twice through the seat routing -- "
        "once with the flag as found (live), once "
        "with the opposite state forced in-process "
        "only (simulated, labeled; the real flag "
        "file is never touched). Verdict gates are "
        "stated in the file header before any "
        "measurement.")
    progress(0, TOTAL_STAGES, "start")

    # ---- stage 1: LM Studio gate (fail-closed) ----
    lm_status, lm_detail = lm_loaded_models()
    if lm_status != "clear":
        verdict = ("WALLED: LM Studio gate: %s: %s"
                   % (lm_status, lm_detail))
        log("ABORT: %s" % verdict)
        emit_result({"item": "E9",
                     "stage": 2,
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
        emit_result({"item": "E9", "stage": 2,
                     "status": "blocked",
                     "verdict": verdict,
                     "flag_path": str(FLAG_PATH),
                     "flag_as_found": flag_rec,
                     "gpu_state_start": GPU_STATE_START,
                     "gpu_state_end": gpu_end})
        return 0

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    child_path = RUN_DIR / "math_seat_stage2_child.py"
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    out_path = RUN_DIR / "math-seat-stage2-results.json"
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
        emit_result({"item": "E9", "stage": 2,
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
        inp = state.get("input") or {}
        log("  input source: %s (chosen file: %s, "
            "%s bytes)"
            % (inp.get("source"),
               inp.get("chosen_file"),
               inp.get("chosen_file_size_bytes")))
        fa = state.get("flag_as_found") or {}
        log("  flag as found: present=%s, %s -> "
            "seat %s"
            % (fa.get("present"),
               fa.get("content_summary"),
               fa.get("state")))
        log("  flag unchanged by run: %s"
            % state.get("flag_unchanged_by_run"))
        log("  gates: %s" % state.get("gates"))
        for key in ("live", "simulated"):
            d = (state.get("directions") or {}).get(key)
            if not d:
                continue
            cpu = d.get("cpu_route") or {}
            seat = d.get("seat_route") or {}
            ag = d.get("agreement") or {}
            log("  %s direction (flag state in "
                "force: %s, simulated=%s): big "
                "batch seat %s; CPU median %s s; "
                "seat median %s s; speedup %s; "
                "agreement median abs diff %s Hz"
                % (key, d.get("flag_state_in_force"),
                   d.get("simulated"),
                   d.get("big_batch_mandated_seat"),
                   cpu.get("median_seconds"),
                   seat.get("median_seconds"),
                   d.get("speedup_vs_cpu"),
                   ag.get("median_abs_hz")))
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
    summary = {"item": "E9", "stage": 2,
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
               "batch": (state or {}).get("batch"),
               "input": (state or {}).get("input"),
               "sample_rate_hz": (state or {}).get(
                   "sample_rate_hz"),
               "gates": (state or {}).get("gates"),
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
    log("=== MATH SEAT STAGE 2 DONE (status=%s) ==="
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
                "item": "E9", "stage": 2,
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
