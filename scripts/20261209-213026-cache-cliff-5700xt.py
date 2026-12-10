# cache-cliff-5700xt.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) rolling
# queue, item E12 -- 5700 XT ON-CHIP CACHE PROBE.
# Seeded by Cory Dec 9, 2026, 19:55 ("Sure").
#
# QUESTION: what does the 5700 XT's measured cache
# map look like under Cory's own Nov 26, 2026
# cache-cliff method -- a device-to-device copy-
# bandwidth sweep across buffer sizes -- the
# method that mapped the 9070 XT's Infinity Cache
# but was never run on this card?
#
# THE METHOD (Cory's Nov 26, 2026 cache-cliff
# method, as run on the 9070 XT): sweep a
# device-to-device copy across buffer sizes from
# small to large and watch for the LEDGE where
# bandwidth falls off a plateau: while the
# working set fits in a fast on-chip cache tier,
# copies run at cache bandwidth; once it spills,
# copies fall to the next tier down.
#
# REFERENCE -- THE 9070 XT MAP (Nov 26, 2026 run,
# recorded here BEFORE measuring so the two maps
# sit side by side in the record): the 9070 XT
# held ~1,250-1,314 GB/s inside a 64 MB COMBINED
# working set (its 64 MB Infinity Cache) and fell
# to ~556-585 GB/s past it, a drop of ~2.3x. Its
# copy test showed NO L2 ledge. "Combined working
# set" for a copy of buffer size N is 2N (source +
# destination); every point in this sweep records
# BOTH the buffer size and the combined footprint
# so the comparison is in the same terms.
#
# HONEST EXPECTATIONS FOR THIS CARD, STATED
# BEFORE MEASURING: RDNA1 has NO Infinity Cache.
# The 5700 XT carries ~4 MB of L2 (published RDNA1
# figure) and nothing larger on chip. So the
# expectations are: (a) a small ledge near the L2
# size -- the copy working set leaves a ~4 MiB L2
# when the combined footprint passes ~4 MiB, i.e.
# at buffer sizes around 2 MiB -- or (b) NO
# visible ledge at all in the copy test, exactly
# as the 9070 XT's copy test showed no L2 ledge
# either (a copy streams; it may never reuse
# lines enough for L2 residency to show). EITHER
# result is the answer. The deliverable is the
# card's measured cache map, recorded beside the
# 9070's for the published record -- not a pass/
# fail against the 9070's numbers.
#
# SIZES: all sizes are MiB (1 MiB = 2^20 bytes),
# stated once here and used consistently. The
# spec's "4 MB through 1 GB" range is swept as
# buffer sizes 1, 2, 3, 4, 6, 8, 12, 16, 24, 32,
# 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024
# MiB -- fine-grained at the small end to catch a
# ~4 MiB L2 ledge, and the top point is 1024 MiB
# = 1 GiB (the spec's "1 GB" endpoint, labeled
# honestly as GiB). Buffers are torch float32;
# a copy moves bytes, so the dtype changes
# nothing but the element count (bytes / 4).
#
# BANDWIDTH CONVENTION (stated before measuring):
# a copy_ of N bytes reads N bytes and writes N
# bytes, so copy bandwidth = 2N / time (the
# STREAM copy convention), reported as
# bandwidth_gbs. The 1N figure (buffer bytes /
# time, "copy throughput") is recorded alongside
# per size so a reader can convert. The headline
# per-size number is the MEDIAN wall-clock
# bandwidth over REPEATS repeats (synchronised
# wall clock, the house convention from the prior
# queue scripts); per-repeat wall AND CUDA/HIP
# event bandwidths are all recorded.
#
# TIMING GEOMETRY (stated before measuring):
# per size -- allocate the pair, run the
# correctness gate (below), WARMUP_COPIES = 3
# untimed copies, then a 10-copy probe that
# estimates the single-copy time; each timed
# repeat then runs K copies back-to-back with
# K = ceil(0.25 s / probe per-copy time), clamped
# to [1, 200000], so every timed repeat spans
# ~0.25 s of copying. REPEATS = 7 (>= the 5 the
# spec requires). K and the probe estimate are
# recorded per size. Tensors are freed (del +
# empty_cache) before the next size, so during
# timing one size's pair is live (2 GiB at the
# top point). The pattern build peaks higher,
# briefly: the int64 index array is 2x the
# buffer bytes, so at the top point the index
# (2 GiB) and the source (1 GiB) coexist --
# ~3 GiB transient -- before the index is
# freed and the destination is allocated. All
# of it sits well inside the 8 GB card.
#
# CORRECTNESS GATE (per size, BEFORE any timing
# credit): destination is zeroed, one copy_ runs,
# the pair is synchronised, and the destination
# is compared against the source with an EXACT
# FULL-BUFFER compare (torch.equal over every
# element -- full, not sampled; the compare is
# untimed, so its cost buys certainty). A size
# whose copy does not verify gets NO timing
# credit, is recorded as failed, and is excluded
# from the ledge analysis.
#
# THE LEDGE RULE -- MECHANICAL, PRE-STATED HERE
# BEFORE ANY DATA EXISTS. Reviewers: hold the
# verdict to exactly this rule.
#   Points: the credited sizes in ascending
#   order, each with its median bandwidth.
#   A LEDGE is recorded at the first size S
#   (after at least one smaller credited size)
#   where BOTH hold:
#     (1) median(S) < 0.80 x PLATEAU, where
#         PLATEAU is the maximum median over all
#         credited sizes smaller than S; and
#     (2) the median at EVERY larger credited
#         size is < 0.85 x PLATEAU (the drop
#         STAYS down; a one-point dip that
#         recovers is noise, not a ledge).
#   The ledge record carries: the buffer size,
#   the combined footprint (2N), the plateau
#   bandwidth and the size it was set at, the
#   first-below median, the post-ledge maximum
#   median (over sizes >= S), and the drop
#   factor PLATEAU / post-ledge maximum.
#   After a ledge is recorded, scanning resumes
#   past the post-ledge maximum's size with that
#   maximum as the new plateau, so a second,
#   deeper ledge can be recorded by the same
#   rule. The 0.80 / 0.85 thresholds are house
#   choices: the 9070 XT's Infinity Cache ledge
#   was a ~2.3x drop (post/pre ~0.44), far past
#   either threshold, so the rule detects the
#   reference-class ledge with wide margin while
#   ignoring sub-20% drift.
#   The raw per-size table is reported in full
#   regardless, so any reader can judge the map
#   without this rule.
#
# VERDICT CATEGORIES (stated here, before
# measuring, applied mechanically):
#   "CACHE MAP MEASURED -- ledge(s) found":
#     the device gate passed, at least one size
#     was credited, and the pre-stated rule found
#     >= 1 ledge. The verdict names each ledge's
#     combined footprint, plateau, post-ledge
#     level, and drop factor, and says whether
#     the first ledge sits at the ~4 MiB L2 scale
#     (combined footprint <= 8 MiB) or well above
#     it (not an L2 ledge).
#   "CACHE MAP MEASURED -- NO LEDGE (honest
#     null)": the device gate passed, sizes were
#     credited, and the rule found no ledge in
#     1 MiB - 1 GiB. The verdict reports the
#     observed bandwidth range and repeats the
#     stated expectation: this is a legitimate
#     answer for a card with ~4 MB L2 and no
#     Infinity Cache, and matches the 9070 XT
#     copy test showing no L2 ledge either.
#   "MEASURED WITH FAILURES": the device gate
#     passed and >= 1 size was credited, but >= 1
#     size failed its correctness gate; the
#     verdict names the failed sizes and the
#     ledge analysis covers credited sizes only.
#   "WALLED": the device gate fails, the LM
#     Studio gate is not clear, no size could be
#     credited, the child cannot complete, or
#     the soft deadline is hit.
#   Both MEASURED verdicts are successful
#   measurements. There is no speed gate and no
#   comparison gate against the 9070 XT.
#
# JUDGMENT CALLS FLAGGED FOR THE REVIEWERS:
#   (1) Sizes are MiB; the spec's "1 GB" endpoint
#       is implemented as 1024 MiB = 1 GiB and
#       labeled as such everywhere.
#   (2) Bandwidth is 2N traffic (STREAM copy
#       convention); the 1N throughput is
#       recorded beside it per size.
#   (3) The correctness compare is FULL-buffer
#       exact (torch.equal), not sampled.
#   (4) The timed-batch size K is adaptive
#       (probe-estimated, ~0.25 s per repeat,
#       clamped); REPEATS = 7, warmups = 3. The
#       probe itself earns no timing credit.
#   (5) Ledge thresholds 0.80 (drop) / 0.85
#       (stays-down) and the plateau-reset scan
#       for further ledges are house choices,
#       pre-stated above.
#   (6) FEATURE FLAG: NONE, deliberately. This
#       is a one-shot measurement probe: there
#       is no runtime routing decision to switch
#       and no fallback route an off state would
#       select. (Same reasoning as E10 Leg D's
#       recorded call; flag it if you read the
#       item differently.)
#   (7) The headline median is wall-clock based
#       (synchronised), matching the prior queue
#       scripts; event timings ride along per
#       repeat.
#
# SHIP / CATALOG: this probe ships NOTHING to
# site-packages (ship is None on every path). On
# a MEASURED verdict (ledges or honest null),
# RESULT_JSON carries a catalog_entry CANDIDATE
# (the measured cache map: per-size medians,
# ledges or the null, beside the 9070 XT
# reference) for the project's library catalog;
# on any other verdict catalog_entry is None.
#
# TIME BUDGET (honest bound, stated before the
# run): per size the timed work is 7 repeats x
# ~0.25 s = ~1.75 s plus warmup, probe, the
# untimed full compare, and allocation; 20 sizes
# lands in the low minutes even with slow
# allocations. Child soft deadline 1800 s,
# parent child timeout 2400 s, agent hard cap
# 7200 s. Deadline checks run between sizes; a
# hit is WALLED, never a silent partial pass.
#
# House rules (mirroring slow-tier-raytrace.py /
# the E10 legs): fail-closed LM Studio gate
# (clear ONLY on a well-formed HTTP 200, status
# exactly 200, from 127.0.0.1:1298 /api/v0/models
# listing no loaded model, OR a definitive
# connection-refused on that loopback port;
# anything else is indeterminate and aborts);
# environment header (versions reported by the
# child from inside the gfx1010 venv, GPU name +
# arch); GPU clock/power sampled at start and
# end with explicit unavailable-with-reason
# strings on EVERY exit path including the LM
# abort and the parent crash handler (never a
# bare None); PROGRESS lines (label/done/total/
# value); RESULT_JSON on every exit path;
# children ONLY via subprocess.run (no other
# child-process mechanism anywhere in this
# file); stdlib-only parent; pure ASCII;
# timeouts under the 7200 s agent cap (parent
# child timeout 2400 s, child soft deadline
# 1800 s); writes confined to the job run
# folder; no downloads; no network beyond the
# localhost LM Studio check; LM Studio and
# Unsloth state is never touched (the gate only
# reads).
#
# Device gate: the child pins the RX 5700 XT BY
# NAME (device name contains the full string
# "AMD Radeon RX 5700 XT" -- never a bare "5700"
# match) AND arch (gcnArchName gfx1010 or
# gfx1010:<features>) through torch BEFORE any
# measurement, and fails closed otherwise. No
# other card is ever benchmarked and indexes are
# never assumed.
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
TOTAL_STAGES = 6
CHILD_TIMEOUT_S = 2400
START = time.time()
GPU_STATE_START = ("unavailable: GPU clock/power "
                   "not sampled yet (initial state; "
                   "no sample taken)")

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
TEST_ROOT = BASE / "gfx1010-test"
TEST_VENV = TEST_ROOT / "venv-gfx1010"
RUN_DIR = TEST_ROOT / ("run-cache-cliff-5700xt-"
                       + time.strftime("%Y%m%d-%H%M%S"))

CANDIDATE_VENVS = [
    BASE / "venv-rocm10",
    TEST_VENV,
    BASE / "igpu-test" / "venv-igpu",
]


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=cache-cliff-5700xt "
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


# ---------------- LM Studio gate ----------------
# Fail-closed gate, copied in behaviour from
# slow-tier-raytrace.py. Clear ONLY on a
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


def print_env_header():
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
        "The child verifies it by NAME (full "
        "string AMD Radeon RX 5700 XT) + "
        "gcnArchName (gfx1010) before any "
        "measurement and fails closed otherwise; "
        "indexes are never assumed.")
    log("  feature flag: NONE -- one-shot "
        "measurement probe; no runtime routing "
        "exists to switch (see file header, "
        "judgment call 6).")
    log("  run dir (writable): %s" % RUN_DIR)
    log("  deliverables: NO ship -- this probe "
        "copies nothing to site-packages; a "
        "catalog_entry candidate (the measured "
        "cache map) is emitted in RESULT_JSON "
        "only on a MEASURED verdict")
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
    silently. ship is None on every path (this
    probe ships nothing). catalog_entry is None
    unless the caller passes a measured-map
    candidate. Clock/power fields are explicit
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
            "item": "E12",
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
# Stage 1: device gate -> stage 2: per-size
# correctness gate + copy-bandwidth sweep ->
# stage 3: mechanical ledge analysis + verdict.
# Results JSON is flushed after every stage so a
# hard crash still leaves earlier findings on
# disk. NOTE: embedded verbatim as CHILD_CODE by
# the parent; it must never contain a
# triple-single-quote sequence or a
# triple-double-quote sequence.

CHILD_CODE = r'''
# cache_cliff_5700xt_child.py -- child of
# cache-cliff-5700xt.py (item E12). Runs inside
# the gfx1010 venv.
import json
import math
import os
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SOFT_DEADLINE_S = 1800
T0 = time.time()

# Sweep sizes in MiB (1 MiB = 2^20 bytes),
# ascending, fine-grained at the small end to
# catch a ~4 MiB L2 ledge; the top point is
# 1024 MiB = 1 GiB (the spec 1 GB endpoint,
# labeled honestly). Stated in the parent
# header before measuring.
SIZES_MIB = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32,
             48, 64, 96, 128, 192, 256, 384, 512,
             768, 1024]
DTYPE_NAME = "float32"
BYTES_PER_ELEM = 4
WARMUP_COPIES = 3
PROBE_COPIES = 10
REPEATS = 7
TARGET_BATCH_S = 0.25
BATCH_K_MIN = 1
BATCH_K_MAX = 200000

# Ledge rule thresholds (house choices,
# pre-stated in the parent header): a ledge at
# size S needs median(S) < LEDGE_DROP x PLATEAU
# and every larger credited median <
# LEDGE_STAY x PLATEAU, PLATEAU being the max
# median over smaller credited sizes.
LEDGE_DROP = 0.80
LEDGE_STAY = 0.85
# A first ledge whose combined footprint is at
# or below this many MiB sits at the ~4 MiB L2
# scale (the copy working set is 2N, so the L2
# boundary itself is expected near a combined
# 4 MiB; 8 MiB allows one size step of slack).
L2_SCALE_COMBINED_MIB = 8

# Reference map: the 9070 XT under the same
# method (Cory, Nov 26, 2026). Recorded beside
# this card's map for the published record;
# there is NO comparison gate against it.
REFERENCE_9070XT = {
    "card": "AMD Radeon RX 9070 XT",
    "method": "same cache-cliff copy sweep "
              "(Nov 26, 2026)",
    "inside_combined_mib": 64,
    "inside_bandwidth_gbs_range": [1250, 1314],
    "past_bandwidth_gbs_range": [556, 585],
    "drop_factor_approx": 2.3,
    "cache_tier": "64 MB Infinity Cache",
    "l2_ledge_seen_in_copy_test": False}

EXPECTATION = (
    "RDNA1 has NO Infinity Cache; the 5700 XT "
    "carries ~4 MB of L2 only. Expected: a small "
    "ledge near the L2 size (combined footprint "
    "~4 MiB, buffer ~2 MiB), or NO visible ledge "
    "at all in the copy test (the 9070 XT copy "
    "test showed no L2 ledge either). Either "
    "result is the answer.")

TOTAL_WORK = len(SIZES_MIB)


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=cache-cliff-5700xt "
          "done=%d total=%d value=%s"
          % (done, total, value), flush=True)


def deadline_hit():
    return time.time() - T0 > SOFT_DEADLINE_S


def median(vals):
    if not vals:
        return None
    s = sorted(vals)
    n = len(s)
    if n % 2 == 1:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def analyse_ledges(points):
    # Mechanical ledge analysis under the
    # pre-stated rule (parent header). points:
    # list of (size_mib, median_bandwidth_gbs)
    # for CREDITED sizes only, ascending. After
    # a ledge, scanning resumes past the
    # post-ledge maximum's size with that maximum
    # as the new plateau, so a deeper second
    # ledge can be recorded by the same rule.
    ledges = []
    if len(points) < 2:
        return ledges
    start = 0
    seed_plateau = None
    seed_plateau_size = None
    while start < len(points) - 1:
        plateau = seed_plateau
        plateau_size = seed_plateau_size
        found = None
        i = start
        while i < len(points):
            size, bw = points[i]
            if plateau is None or bw >= plateau:
                plateau = bw
                plateau_size = size
                i += 1
                continue
            if bw < LEDGE_DROP * plateau and all(
                    b < LEDGE_STAY * plateau
                    for (_s, b) in points[i + 1:]):
                found = i
                break
            i += 1
        if found is None:
            break
        size, bw = points[found]
        post = max(b for (_s, b) in points[found:])
        post_size = None
        for (s2, b2) in points[found:]:
            if b2 == post:
                post_size = s2
                break
        ledges.append({
            "at_buffer_mib": size,
            "at_combined_mib": 2 * size,
            "plateau_gbs": plateau,
            "plateau_at_buffer_mib": plateau_size,
            "first_below_gbs": bw,
            "post_ledge_max_gbs": post,
            "post_ledge_max_at_buffer_mib":
                post_size,
            "drop_factor": (plateau / post)
                if post else None,
            "at_l2_scale": (2 * size)
                <= L2_SCALE_COMBINED_MIB})
        # The resumed segment's plateau IS this
        # ledge's post-ledge maximum (pre-stated
        # rule), set at the size where that
        # maximum occurred.
        seed_plateau = post
        seed_plateau_size = post_size
        # Resume past the post-ledge maximum.
        nxt = None
        for j in range(found, len(points)):
            if points[j][0] == post_size:
                nxt = j + 1
                break
        if nxt is None or nxt >= len(points):
            break
        start = nxt
    return ledges


def main():
    env_dir = sys.argv[1]
    out_path = sys.argv[2]
    run_dir = Path(sys.argv[3])
    expect_root = Path(env_dir).resolve()
    log("cache cliff 5700xt child env_dir=%s"
        % env_dir)
    log("run dir: %s" % run_dir)
    log("EXPECTATION (stated before measuring): "
        "%s" % EXPECTATION)
    state = {"env_dir": env_dir,
             "run_dir": str(run_dir),
             "python_version":
                 sys.version.split()[0],
             "python_executable": sys.executable,
             "expectation": EXPECTATION,
             "method": {
                 "kind": "device-to-device copy_ "
                         "bandwidth sweep "
                         "(cache-cliff method, "
                         "Nov 26, 2026)",
                 "sizes_unit": "MiB (2^20 bytes)",
                 "sizes_mib": SIZES_MIB,
                 "dtype": DTYPE_NAME,
                 "bandwidth_convention":
                     "2N traffic (read + write, "
                     "STREAM copy convention); "
                     "1N copy throughput recorded "
                     "alongside",
                 "combined_footprint": "2 x buffer "
                     "size (source + destination)",
                 "correctness_gate": "EXACT "
                     "FULL-BUFFER compare "
                     "(torch.equal) after a "
                     "zeroed-destination copy, "
                     "before any timing credit",
                 "warmup_copies": WARMUP_COPIES,
                 "probe_copies": PROBE_COPIES,
                 "repeats": REPEATS,
                 "target_batch_s": TARGET_BATCH_S,
                 "headline_statistic": "median "
                     "synchronised wall-clock "
                     "bandwidth over repeats; "
                     "per-repeat wall + event "
                     "bandwidths recorded"},
             "ledge_rule": {
                 "drop_fraction": LEDGE_DROP,
                 "stay_fraction": LEDGE_STAY,
                 "definition": "first size S with "
                     "median(S) < drop x PLATEAU "
                     "(max median over smaller "
                     "credited sizes) AND every "
                     "larger credited median < "
                     "stay x PLATEAU; scanning "
                     "resumes past the post-ledge "
                     "maximum for further ledges",
                 "l2_scale_combined_mib":
                     L2_SCALE_COMBINED_MIB},
             "reference_9070xt": REFERENCE_9070XT,
             "per_size": [],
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

    # ---------- stage 1: torch + device gate ---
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
    log("torch %s hip %s (under venv: %s)"
        % (state["torch_version"],
           state["hip_version"],
           state["torch_under_venv"]))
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
        if "AMD Radeon RX 5700 XT" in props.name \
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
            "named AMD Radeon RX 5700 XT with arch "
            "gfx1010 (or gfx1010:<features>); "
            "refusing to benchmark any other card "
            "(saw: %s)" % (devices,))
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
    progress(1, TOTAL_WORK + 2, "device-gate-pass")

    def sync():
        torch.cuda.synchronize(dev_idx)

    # ---------- stage 2: the sweep -------------
    credited = []
    failed_sizes = []
    for si, size_mib in enumerate(SIZES_MIB):
        if deadline_hit():
            return walled(
                "soft deadline hit before size "
                "%d MiB" % size_mib)
        nbytes = size_mib * 1024 * 1024
        nelem = nbytes // BYTES_PER_ELEM
        rec = {"size_mib": size_mib,
               "buffer_bytes": nbytes,
               "combined_mib": 2 * size_mib,
               "combined_bytes": 2 * nbytes,
               "elements": nelem}
        src = None
        dst = None
        try:
            # Deterministic non-trivial pattern:
            # sawtooth over [-128, 127.75] in
            # 0.25 steps. Exact in float32.
            idx = torch.arange(
                nelem, dtype=torch.int64, device=dev)
            src = ((idx % 1024) - 512).to(
                torch.float32) * 0.25
            del idx
            dst = torch.zeros(
                nelem, dtype=torch.float32,
                device=dev)
            sync()
            # -- correctness gate (untimed) --
            dst.copy_(src)
            sync()
            ok = bool(torch.equal(dst, src))
            rec["correctness"] = (
                "pass (exact full-buffer compare)"
                if ok else
                "FAIL (exact full-buffer compare)")
            rec["timing_credited"] = ok
            if not ok:
                failed_sizes.append(size_mib)
                state["per_size"].append(rec)
                save()
                log("size %d MiB: CORRECTNESS "
                    "FAIL -- no timing credit"
                    % size_mib)
                progress(si + 2, TOTAL_WORK + 2,
                         "%dMiB-failed" % size_mib)
                continue
            # -- warmup (untimed) --
            for _ in range(WARMUP_COPIES):
                dst.copy_(src)
            sync()
            # -- probe: estimate one copy --
            sync()
            p0 = time.perf_counter()
            for _ in range(PROBE_COPIES):
                dst.copy_(src)
            sync()
            probe_s = time.perf_counter() - p0
            per_copy = probe_s / float(PROBE_COPIES)
            rec["probe_seconds_per_copy"] = per_copy
            if per_copy > 0.0:
                k = int(math.ceil(
                    TARGET_BATCH_S / per_copy))
            else:
                k = BATCH_K_MAX
            k = max(BATCH_K_MIN,
                    min(BATCH_K_MAX, k))
            rec["batch_copies"] = k
            # -- timed repeats --
            reps = []
            for r in range(REPEATS):
                ev_s = torch.cuda.Event(
                    enable_timing=True)
                ev_e = torch.cuda.Event(
                    enable_timing=True)
                sync()
                w0 = time.perf_counter()
                ev_s.record()
                for _ in range(k):
                    dst.copy_(src)
                ev_e.record()
                ev_e.synchronize()
                wall = time.perf_counter() - w0
                ev_s = float(
                    ev_s.elapsed_time(ev_e)) / 1000.0
                traffic = float(k) * 2.0 * nbytes
                reps.append({
                    "repeat": r,
                    "wall_seconds": wall,
                    "event_seconds": ev_s,
                    "bandwidth_gbs_wall":
                        traffic / wall / 1.0e9
                        if wall > 0 else None,
                    "bandwidth_gbs_event":
                        traffic / ev_s / 1.0e9
                        if ev_s > 0 else None})
            rec["repeats"] = reps
            wall_bws = [x["bandwidth_gbs_wall"]
                        for x in reps
                        if x["bandwidth_gbs_wall"]
                        is not None]
            ev_bws = [x["bandwidth_gbs_event"]
                      for x in reps
                      if x["bandwidth_gbs_event"]
                      is not None]
            rec["median_bandwidth_gbs"] = median(
                wall_bws)
            rec["median_bandwidth_gbs_event"] = \
                median(ev_bws)
            rec["min_bandwidth_gbs"] = (
                min(wall_bws) if wall_bws else None)
            rec["max_bandwidth_gbs"] = (
                max(wall_bws) if wall_bws else None)
            med = rec["median_bandwidth_gbs"]
            rec["median_copy_throughput_gbs"] = (
                med / 2.0) if med else None
            try:
                rec["max_allocated_bytes"] = int(
                    torch.cuda.max_memory_allocated(
                        dev_idx))
                torch.cuda.reset_peak_memory_stats(
                    dev_idx)
            except Exception as e:
                rec["max_allocated_bytes"] = (
                    "unavailable: %r" % (e,))
            credited.append(
                (size_mib, med))
            state["per_size"].append(rec)
            save()
            log("size %d MiB (combined %d MiB): "
                "median %.1f GB/s (event %.1f), "
                "K=%d, repeats %s"
                % (size_mib, 2 * size_mib,
                   med if med else -1.0,
                   rec["median_bandwidth_gbs_event"]
                   if rec["median_bandwidth_gbs_event"]
                   else -1.0,
                   k,
                   ["%.0f" % x for x in wall_bws]))
            progress(si + 2, TOTAL_WORK + 2,
                     "%dMiB-%.0fGBs"
                     % (size_mib, med if med else 0))
        except Exception as e:
            rec["error"] = "exception: %r" % (e,)
            rec["timing_credited"] = False
            failed_sizes.append(size_mib)
            state["per_size"].append(rec)
            save()
            log("size %d MiB: EXCEPTION %r -- "
                "recorded, sweep continues"
                % (size_mib, e))
            progress(si + 2, TOTAL_WORK + 2,
                     "%dMiB-error" % size_mib)
        finally:
            # Free this size's tensors before
            # the next size so allocations do
            # not accumulate across sizes.
            try:
                del src
            except Exception:
                pass
            try:
                del dst
            except Exception:
                pass
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    # ---------- stage 3: ledges + verdict ------
    if not credited:
        return walled(
            "no size earned timing credit "
            "(correctness failures: %s); no cache "
            "map can be drawn" % (failed_sizes,))
    ledges = analyse_ledges(credited)
    state["ledges"] = ledges
    medians = [b for (_s, b) in credited]
    peak = max(medians)
    peak_size = None
    for (s2, b2) in credited:
        if b2 == peak:
            peak_size = s2
            break
    state["summary_numbers"] = {
        "credited_sizes_mib":
            [s for (s, _b) in credited],
        "failed_sizes_mib": failed_sizes,
        "peak_median_bandwidth_gbs": peak,
        "peak_at_buffer_mib": peak_size,
        "largest_size_median_gbs":
            credited[-1][1],
        "bandwidth_range_gbs": [min(medians),
                                peak]}
    if ledges:
        parts = []
        for lg in ledges:
            parts.append(
                "ledge at combined %d MiB "
                "(buffer %d MiB): plateau %.0f "
                "GB/s (set at buffer %d MiB) "
                "falling to a post-ledge max of "
                "%.0f GB/s, drop factor %.2fx"
                % (lg["at_combined_mib"],
                   lg["at_buffer_mib"],
                   lg["plateau_gbs"],
                   lg["plateau_at_buffer_mib"],
                   lg["post_ledge_max_gbs"],
                   lg["drop_factor"]
                   if lg["drop_factor"] else -1.0))
        first = ledges[0]
        if first["at_l2_scale"]:
            scale_note = (
                "The first ledge sits at the "
                "~4 MiB L2 scale (combined "
                "footprint <= 8 MiB).")
        else:
            scale_note = (
                "The first ledge's combined "
                "footprint (%d MiB) is well above "
                "the ~4 MiB L2 scale -- it is not "
                "an L2 ledge."
                % first["at_combined_mib"])
        verdict = (
            "CACHE MAP MEASURED -- ledge(s) "
            "found under the pre-stated rule: "
            + "; ".join(parts) + ". " + scale_note
            + " Map recorded beside the 9070 XT "
            "reference (9070 XT: ~1250-1314 GB/s "
            "inside a 64 MB combined working "
            "set, ~556-585 GB/s past it).")
        if failed_sizes:
            verdict = (
                "MEASURED WITH FAILURES -- "
                "correctness gate failed at "
                "sizes %s MiB (no timing credit); "
                "over the credited sizes: %s"
                % (failed_sizes,
                   "ledge(s) found under the "
                   "pre-stated rule: "
                   + "; ".join(parts) + ". "
                   + scale_note))
        status_word = "measured"
    else:
        verdict = (
            "CACHE MAP MEASURED -- NO LEDGE "
            "(honest null): no ledge in buffer "
            "sizes 1 MiB - 1 GiB under the "
            "pre-stated rule (drop < 0.80 x "
            "plateau that stays below 0.85 x "
            "plateau). Median copy bandwidth "
            "ranged %.0f-%.0f GB/s across the "
            "credited sizes (peak at buffer %d "
            "MiB; largest size %.0f GB/s). This "
            "is a legitimate answer for a card "
            "with ~4 MB L2 and no Infinity "
            "Cache, and matches the 9070 XT copy "
            "test showing no L2 ledge either."
            % (min(medians), peak, peak_size,
               credited[-1][1]))
        if failed_sizes:
            verdict = (
                "MEASURED WITH FAILURES -- "
                "correctness gate failed at "
                "sizes %s MiB (no timing credit); "
                "over the credited sizes: NO "
                "LEDGE (honest null) under the "
                "pre-stated rule; median copy "
                "bandwidth ranged %.0f-%.0f GB/s."
                % (failed_sizes, min(medians),
                   peak))
        status_word = "measured"
    state["verdict"] = verdict
    state["status"] = status_word
    # Catalog candidate on a MEASURED verdict
    # only: the measured cache map itself.
    entry = {"item": "E12",
             "kind": "measured cache map "
                     "(cache-cliff copy sweep)",
             "device": state.get("device"),
             "sizes_mib": SIZES_MIB,
             "per_size_medians_gbs": [
                 {"size_mib": r["size_mib"],
                  "combined_mib":
                      r["combined_mib"],
                  "median_bandwidth_gbs":
                      r.get(
                          "median_bandwidth_gbs"),
                  "median_copy_throughput_gbs":
                      r.get(
                          "median_copy_throughput_gbs")}
                 for r in state["per_size"]],
             "ledges": ledges,
             "failed_sizes_mib": failed_sizes,
             "summary_numbers":
                 state["summary_numbers"],
             "reference_9070xt": REFERENCE_9070XT,
             "expectation": EXPECTATION,
             "verdict": verdict}
    state["catalog_entry"] = entry
    state["catalog_candidate"] = entry
    save()
    log("RESULT: %s" % verdict)
    progress(TOTAL_WORK + 2, TOTAL_WORK + 2, "done")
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
    log("=== CACHE CLIFF: RX 5700 XT (gfx1010) "
        "ON-CHIP CACHE PROBE -- item E12 ===")
    log("  Cory's Nov 26, 2026 cache-cliff method "
        "(device-to-device copy-bandwidth sweep, "
        "4 MB through 1 GB class sizes) run on the "
        "card it never ran on. Honest expectations "
        "stated in the file header before "
        "measuring: a small ledge near the ~4 MiB "
        "L2, or no visible ledge at all. The "
        "deliverable is the measured cache map, "
        "recorded beside the 9070 XT's. Verdict "
        "categories and the mechanical ledge rule "
        "are stated in the file header before any "
        "measurement.")
    progress(0, TOTAL_STAGES, "start")

    # ---- stage 1: LM Studio gate (fail-closed) ----
    lm_status, lm_detail = lm_loaded_models()
    if lm_status != "clear":
        verdict = ("WALLED: LM Studio gate: %s: %s"
                   % (lm_status, lm_detail))
        log("ABORT: %s" % verdict)
        emit_result({"item": "E12",
                     "status": "aborted"
                     if lm_status == "loaded"
                     else "blocked",
                     "verdict": verdict,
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

    # ---- stage 2: env header + GPU state start ----
    print_env_header()
    GPU_STATE_START = log_gpu_state("start")
    progress(2, TOTAL_STAGES, "env-header-done")

    venv_py = TEST_VENV / "Scripts" / "python.exe"
    if not venv_py.is_file():
        verdict = ("WALLED: gfx1010 test venv python "
                   "not found at %s -- nothing tested"
                   % venv_py)
        log("RESULT: %s" % verdict)
        gpu_end = log_gpu_state("end")
        emit_result({"item": "E12",
                     "status": "blocked",
                     "verdict": verdict,
                     "gpu_state_start": GPU_STATE_START,
                     "gpu_state_end": gpu_end})
        return 0

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    child_path = RUN_DIR / "cache_cliff_5700xt_child.py"
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    out_path = RUN_DIR / "cache-cliff-5700xt-results.json"
    log("run dir: %s" % RUN_DIR)
    log("+ %s %s" % (venv_py, child_path))
    progress(3, TOTAL_STAGES, "child-launching")
    rc = None
    child_out = ""
    timed_out = False
    try:
        p = subprocess.run(
            [str(venv_py), str(child_path),
             str(TEST_VENV), str(out_path),
             str(RUN_DIR)],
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
    progress(4, TOTAL_STAGES, "child-done")

    gpu_end = log_gpu_state("end")
    progress(5, TOTAL_STAGES, "gpu-state-end-done")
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
        emit_result({"item": "E12",
                     "status": "blocked",
                     "verdict": verdict,
                     "job_id": RUN_DIR.name,
                     "date": time.strftime("%Y-%m-%d"),
                     "run_dir": str(RUN_DIR),
                     "results_file": str(out_path),
                     "gpu_state_start": GPU_STATE_START,
                     "gpu_state_end": gpu_end})
        progress(6, TOTAL_STAGES, "done")
        return 0
    if state:
        log("--- summary ---")
        if state.get("device"):
            log("device: %s (index %s, arch %s)"
                % (state["device"].get("name"),
                   state["device"].get("index"),
                   state["device"].get("arch")))
        log("  cache map (buffer MiB -> combined "
            "MiB: median copy GB/s):")
        for rec in (state.get("per_size") or []):
            log("    %5d MiB -> %5d MiB: %s"
                % (rec.get("size_mib"),
                   rec.get("combined_mib"),
                   ("%.1f GB/s (event %.1f)"
                    % (rec["median_bandwidth_gbs"],
                       rec["median_bandwidth_gbs_event"]))
                   if rec.get("median_bandwidth_gbs")
                   else ("no credit: %s"
                         % (rec.get("correctness")
                            or rec.get("error")))))
        for lg in (state.get("ledges") or []):
            log("  ledge: combined %d MiB, plateau "
                "%.0f GB/s -> post-ledge max %.0f "
                "GB/s (drop %.2fx)"
                % (lg["at_combined_mib"],
                   lg["plateau_gbs"],
                   lg["post_ledge_max_gbs"],
                   lg["drop_factor"]
                   if lg["drop_factor"] else -1.0))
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
    summary = {"item": "E12",
               "status": status,
               "verdict": verdict,
               "per_size": (state or {}).get(
                   "per_size"),
               "ledges": (state or {}).get(
                   "ledges"),
               "summary_numbers": (state or {}).get(
                   "summary_numbers"),
               "reference_9070xt": (state or {}).get(
                   "reference_9070xt"),
               "job_id": RUN_DIR.name,
               "date": time.strftime("%Y-%m-%d"),
               "run_dir": str(RUN_DIR),
               "results_file": str(out_path),
               "gpu_state_start": GPU_STATE_START,
               "gpu_state_end": gpu_end,
               "ship": None,
               "catalog_entry": (state or {}).get(
                   "catalog_entry"),
               "catalog_candidate": (state or {}).get(
                   "catalog_entry")}
    if state:
        summary["device"] = state.get("device")
    emit_result(summary)
    progress(6, TOTAL_STAGES, "done")
    log("=== CACHE CLIFF 5700XT DONE (status=%s) ==="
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
                "item": "E12",
                "status": "blocked",
                "verdict": ("WALLED: parent crashed "
                            "before completion; see "
                            "traceback above"),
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
