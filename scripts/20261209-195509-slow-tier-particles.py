# slow-tier-particles.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) rolling
# queue, OFF-LABEL item E10 -- SLOW-TIER PHYSICS +
# AUDIO SEAT, Leg A ONLY (weighted particles).
# Cory's idea, Dec 9, 2026: work that does not
# update as often could run on the 5700 XT -- "a
# hardware accelerator but tuned to a spare card."
# Draft: e10-slow-tier-physics-audio-seat-DRAFT.md.
# Legs B (volumetric dust), C (audio propagation)
# and D (path tracing exhibit) are NOT in this
# script and must not be inferred from a Leg A pass.
#
# QUESTION: can the 5700 XT step Cory's verlet-style
# weighted-particle system at a slow-tier cadence
# (~5 Hz) with main-side interpolation, inside a
# measured envelope -- scene size x step rate x
# error drift vs a full-rate reference -- and can
# the feature-flag switch that routes that work to
# the card (ON) or home to the CPU (OFF) be PROVEN
# in both directions in one run, before anything is
# allowed to depend on it?
#
# SCOPE: the job proves the ENVELOPE, not engine
# integration. No engine is touched, nothing is
# integrated into Portal Squad or any other build.
#
# THE PARTICLE SYSTEM (Cory's, stated here in full
# before measuring; this simplified model IS the
# system under test):
#   Each particle carries ONE weight number (its
#   mass, used as the single weight term in the
#   math). State is position + previous position
#   (verlet-style: velocity is implicit in the
#   position difference). Per step:
#     - gravity: constant downward acceleration.
#     - mass-dependent drag: the verlet velocity
#       term is scaled by exp(-DRAG * dt / mass), so
#       light particles are damped harder, build
#       speed slower, and settle later than heavy
#       ones (published-style drag behaviour, house
#       tuning constants below).
#     - cell segregation (buoyancy-style, house
#       model): space is divided into a coarse grid;
#       a particle feels a vertical acceleration
#       K_SEG * (mean mass of its cell - its own
#       mass). Heavier than its neighbours: pushed
#       down. Lighter: pushed up. This is the
#       density-segregation term that makes a mixed
#       pile sort itself -- heavy sinks, light rides
#       on top.
#     - cell crowding lift: a cell holding more
#       particles than CELL_CAP pushes its occupants
#       up with acceleration proportional to the
#       excess and to 1/mass, so a pile stacks in
#       layers instead of collapsing to one plane,
#       and light particles are lifted more.
#     - floor and walls: position clamped to the
#       box; a floor hit zeroes the vertical velocity
#       term and damps the horizontal terms
#       (friction), so particles come to rest.
#   Two weight classes in the test scenes (house
#   choice for a measurable sorting gate): heavy
#   MASS_HEAVY = 2.0, light MASS_LIGHT = 0.5, mixed
#   50/50 by a seeded shuffle. The system itself
#   takes any per-particle weight; the two-class
#   scene is the measurement instrument.
#
# SORTING-GATE DIAGNOSIS AND APPLICABILITY RULE
# (revision after job 20261209-194842-slow-tier-
# particles, which exited 0 with drift and sanity
# PASS at all four scenes but the sorting gate
# FAIL at 4096 particles in both repeats, both
# directions -- including in the full-rate
# REFERENCE itself: heavy_mean_y 0.0630 vs
# light_mean_y 0.0397, separation -0.0233):
#   Diagnosis (verified by the builder with an
#   independent replica of the model above, which
#   reproduced the job's 4096 and 65536 numbers
#   to 4 decimals): this is a pile-formation /
#   cell-density artifact, NOT a timescale issue
#   and NOT a model bug.
#   - At 4096 particles the settled pile cannot
#     form. Spread over the GRID_X * GRID_Z = 400
#     floor cells, the mean floor-cell occupancy
#     is 4096 / 400 = 10.24 (replica max 23),
#     everywhere BELOW CELL_CAP = 24, so the
#     crowding-lift excess term is identically
#     zero and nothing stacks. Every particle
#     comes to rest in a floor MONOLAYER at
#     y = its own radius (replica: 100% of both
#     classes exactly at radius height).
#   - Radius grows with mass, r = 0.05 * m^(1/3):
#     r(2.0) = 0.06300, r(0.5) = 0.03969. In a
#     monolayer the heavy class therefore sits
#     HIGHER by exactly r(2.0) - r(0.5) =
#     +0.02331 -- the observed separation of
#     -0.0233 to rounding. In a monolayer, mass
#     segregation cannot express itself in mean
#     height at all, and the radius term reverses
#     the sign the gate asserts.
#   - Not a timescale issue: the replica at a
#     10x horizon (24 s instead of 2.4 s) reaches
#     the identical final state; the monolayer is
#     a fixed point (floor contact zeroes the
#     vertical velocity), so more simulated time
#     changes nothing.
#   - Not a model bug: the identical code at
#     65536+ particles, where the mean floor-cell
#     occupancy is 163.84+ (far above CELL_CAP),
#     engages the lift, lifts the light class off
#     the floor, and separates strongly
#     (separation about +1.4).
#   APPLICABILITY RULE (stated here, before any
#   run of this revision, and applied
#   mechanically from scene constants only --
#   never from measured outcomes): the sorting
#   gate APPLIES at a scene only where a settled
#   pile must form, i.e. where the predicted
#   mean floor-cell occupancy n / (GRID_X *
#   GRID_Z) STRICTLY EXCEEDS CELL_CAP. Values:
#   4096 -> 10.24 (does NOT apply); 65536 ->
#   163.84, 262144 -> 655.36, 1048576 -> 2621.44
#   (applies). Where the gate does not apply, the
#   measured sorting values are still reported
#   exactly as measured, but the gate result is
#   recorded as not-applicable-with-reason --
#   neither a pass nor a fail -- for BOTH the
#   slow tier and the reference. Where it does
#   apply, slow and reference are held to the
#   identical gate, as before. Measured final
#   floor-cell occupancy is recorded per repeat
#   as supporting evidence only; it is never a
#   gate input.
#
# SCENES AND CADENCES (constants stated here,
# before measuring):
#   Box: BOX_X = 10, BOX_Z = 10, BOX_Y = 6 world
#   units. Initial slab: x,z uniform in [0.5, 9.5],
#   y uniform in [2.5, 5.5], zero initial velocity,
#   seed SCENE_SEED = 20261209 (same seed on both
#   seats and both cadences, so slow and reference
#   runs start from the identical scene).
#   Simulated time per run: T_SIM_S = 2.4 s.
#   Slow tier: DT_SLOW = 0.2 s (5 Hz), 12 steps.
#   Full-rate reference: DT_REF = 1/60 s, 144 steps
#   (12 substeps per slow step).
#   Scene sizes (particles): 4096 (small control),
#   65536, 262144, 1048576.
#   REPEATS = 2 full trajectory repeats per scene
#   per direction; reported step times and drift
#   are medians across repeats (per-step times are
#   also repeated measurements inside each repeat).
#   Warmup: the first 2 slow steps and the first
#   slow-interval of reference substeps in each
#   repeat are excluded from all timing medians.
#
# ERROR DRIFT METRIC (defined up front): the slow
# trajectory is stored at its 13 step boundaries.
# The reference runs at 12 substeps per slow step.
# Main-side interpolation is LINEAR between slow
# boundaries (that is the interpolation the hot
# side would actually use). Two RMS position errors
# vs the reference, in world units, accumulated
# over every particle and every sample:
#   drift_boundary_rms: at slow-step boundaries,
#     slow position vs reference position at the
#     same simulated time (pure integration drift
#     of the coarse step).
#   drift_midpoint_rms: at each interval midpoint,
#     linearly interpolated slow position vs the
#     reference position at that time (the error a
#     viewer of the interpolated motion would
#     actually see, worst-case phase).
#   Also reported: final-boundary RMS (the last
#   boundary term alone).
#
# CORRECTNESS GATES (stated in advance, applied
# before any timing is trusted; drift numbers are
# reported as measured regardless of pass/fail):
#   SORTING GATE: where it APPLIES (see the
#     applicability rule in the diagnosis above:
#     predicted mean floor-cell occupancy
#     n / (GRID_X * GRID_Z) strictly exceeds
#     CELL_CAP), in BOTH the slow final state and
#     the reference final state, mean height of
#     the heavy half must end BELOW mean height
#     of the light half (strict: heavy_mean_y <
#     light_mean_y). The separation is reported.
#     Where the rule is not met (the 4096-particle
#     scene), the gate result is recorded as
#     not-applicable-with-reason for both seats'
#     states -- never as a pass, never as a fail.
#   SANITY GATE: no NaN or infinite positions or
#     velocities at any final state; every position
#     inside the box (within 1e-3 tolerance).
#   DRIFT GATE: drift_boundary_rms <= 0.75 AND
#     drift_midpoint_rms <= 0.75 world units (7.5%
#     of the box width; house tuning bound, stated
#     here before measuring, not fitted after).
#   A scene passes only if, in every repeat, the
#   sanity and drift gates pass AND the sorting
#   gate passes wherever it applies. A
#   not-applicable sorting gate neither passes
#   nor fails the scene, and no verdict or
#   catalog text may claim sorting passed at a
#   scene where it did not apply.
#
# THE FEATURE FLAG (Cory's Inventions Lab Rule 2:
# every invention behind a feature flag with its
# fallback as the off state; off state = CPU):
#   FLAG PATH (exact, on the PC):
#     D:\YourProject\gpu-driver-research\windows\
#       gfx1010-test\slow-tier-flag.txt
#   CONTENT CONVENTION: the file's first line,
#   stripped and lowercased, decides the state:
#     "on"  -> slow seat ON (5700 XT)
#     "off" -> slow seat OFF (CPU fallback)
#   A MISSING file, an empty file, or any other
#   first line also means seat OFF (fail-safe: the
#   fallback is the default). The flag is checked
#   BEFORE any GPU batch work starts (the parent
#   reads it before the child is even launched, and
#   the child re-reads it as evidence before any
#   batch runs). THIS SCRIPT NEVER CREATES, DELETES,
#   OR MODIFIES THE FLAG FILE. It is read-only
#   evidence, opened read-only, never written.
#   (Judgment call for reviewers: E9 used its own
#   math-seat-flag.txt; Leg A gets its own flag file
#   name, slow-tier-flag.txt, because the slow-tier
#   seat is a separate invention from the math seat
#   and Cory's rule is one flag per invention.)
#
# PROVING BOTH DIRECTIONS IN ONE RUN, HONESTLY:
#   The envelope runs TWICE through the seat's
#   routing logic:
#   (A) LIVE direction: the flag exactly as found
#       on disk. Whatever it says is what the seat
#       must do: ON -> big scenes on the 5700 XT;
#       OFF -> big scenes on the CPU, with the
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
#   side in RESULT_JSON, and the run records
#   flag_unchanged_by_run with a full-content
#   SHA-256 comparison (before vs after), exactly
#   as E9 Stage 1 did.
#
# ROUTING RULE (tier rule, same shape as E9: small
# jobs stay on CPU, big batches cross to the GPU --
# cross rarely, carry a lot):
#   ROUTE_THRESHOLD_PARTICLES = 50000
#   A scene routes to the GPU only when the seat is
#   ON AND its particle count is >= the threshold.
#   Below the threshold it routes CPU even when the
#   seat is ON. The 4096-particle small control
#   scene is run in both directions and must route
#   CPU in both -- that is the threshold half of
#   the switch proof. (House tuning: 50000 sits
#   well above the control size and below the
#   smallest envelope scene, 65536.)
#
# TIMING DISCIPLINE: warmup excluded (above);
# per-step times collected for every step and the
# median reported, across REPEATS = 2 repeats;
# host-side overhead reported SEPARATELY from step
# time: for GPU scenes, step time is the CUDA-event
# kernel time and host overhead is the synchronised
# wall time minus event time, plus the measured
# scene setup (tensor creation + host-to-device
# transfer) reported as its own number; for CPU
# scenes, step time is wall time and host overhead
# is the setup number only (stated as such). No
# speed claim is made beyond what is measured: the
# verdict reports step rates and drift, and claims
# no frame savings (the draft's honest ceiling:
# the seat can only hand back the simulation slice,
# and this job measures that slice's cost, not a
# game's frame time).
#
# VERDICT CATEGORIES (stated here, before
# measuring, applied mechanically):
#   "ENVELOPE PROVEN BOTH DIRECTIONS": both
#     directions ran, every scene passed the
#     sanity and drift gates and, at every scene
#     where it applies, the sorting gate, on the
#     seat that ran (scenes where the sorting
#     gate does not apply are recorded
#     not-applicable-with-reason, not as passes),
#     the live direction's big scenes ran on the seat
#     the real flag mandates, the simulated
#     direction's big scenes ran on the seat the
#     simulated state mandates, the small control
#     routed CPU in both directions, AND the flag
#     file was stable for the whole run
#     (flag_unchanged_by_run is true: present-state
#     and full-content SHA-256 match between the
#     child's initial read and its post-directions
#     re-read).
#   "ENVELOPE FAILS": anything above does not hold;
#     the verdict names which direction and which
#     scene/gate failed, or that the flag file
#     changed during the run
#     (flag_unchanged_by_run=false), in which case
#     no proof is claimed regardless of the scene
#     results.
#   "WALLED": the device gate fails, no honest
#     route exists, the LM Studio gate is not
#     clear, the child cannot complete, or the
#     soft deadline is hit.
#
# SHIP / CATALOG: Leg A v1 ships NOTHING to
# site-packages (ship is None on every path). If
# and only if the verdict is ENVELOPE PROVEN BOTH
# DIRECTIONS, RESULT_JSON carries a catalog_entry
# (a catalog CANDIDATE record of the envelope:
# scenes, step rates, drift, gates) for the
# project's library catalog; on any other verdict
# catalog_entry is None. Emitting the candidate
# copies no files anywhere.
#
# TIME BUDGET (honest bound, stated before the
# run): per direction, per repeat, the step count
# is (12 slow + 144 reference) = 156 steps per
# scene, 4 scenes, 2 repeats, 2 directions =
# 4992 steps total, of which the particle-heavy
# steps are bounded by the 1048576-particle scene:
# 2 directions x 2 repeats x 156 steps = 624 steps
# at 1M particles. At a pessimistic 2 s per 1M
# step (CPU seat, far above the expected ~0.1-0.3
# s) that scene alone bounds at ~1250 s; the
# three smaller scenes add at most the same again
# in aggregate (their combined particle count is
# under a third of 1M). Worst-case total ~2500 s.
# Child soft deadline 4800 s (> the bound, < the
# parent timeout), parent child timeout 6000 s,
# agent hard cap 7200 s: 4800 + parent overhead
# stays inside 6000, and 6000 leaves a 1200 s
# margin under the cap. Deadline checks run
# between scenes and repeats; a hit is WALLED,
# never a silent partial pass.
#
# House rules (mirroring math-seat-stage1.py / E9):
# fail-closed LM Studio gate (clear ONLY on a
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
# (parent child timeout 6000 s, child soft deadline
# 4800 s); writes confined to the job run folder;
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
CHILD_TIMEOUT_S = 6000
START = time.time()
GPU_STATE_START = ("unavailable: GPU clock/power "
                   "not sampled yet (initial state; "
                   "no sample taken)")

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
TEST_ROOT = BASE / "gfx1010-test"
TEST_VENV = TEST_ROOT / "venv-gfx1010"
RUN_DIR = TEST_ROOT / ("run-slow-tier-particles-"
                       + time.strftime("%Y%m%d-%H%M%S"))

# The feature flag: exact path + convention are in
# the header. Read-only in this script, always.
FLAG_PATH = TEST_ROOT / "slow-tier-flag.txt"

CANDIDATE_VENVS = [
    BASE / "venv-rocm10",
    TEST_VENV,
    BASE / "igpu-test" / "venv-igpu",
]


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=slow-tier-particles "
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
# math-seat-stage1.py (E9). Clear ONLY on a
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
    log("  deliverables: NO ship -- Leg A v1 copies "
        "nothing to site-packages; a catalog_entry "
        "candidate is emitted in RESULT_JSON only "
        "if the envelope gates pass in both "
        "directions")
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
    silently. ship is None on every path (Leg A v1
    ships nothing). catalog_entry is None unless
    the caller passes a proven-envelope candidate.
    Clock/power fields are explicit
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
            "item": "E10",
            "leg": "A",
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
# stage 5: verdict. Every scene is correctness-
# gated BEFORE its timing is trusted. Results JSON
# is flushed after every stage so a hard crash still
# leaves earlier findings on disk. NOTE: embedded
# verbatim as CHILD_CODE by the parent; it must
# never contain a triple-single-quote sequence or a
# triple-double-quote sequence.

CHILD_CODE = r'''
# slow_tier_particles_child.py -- child of
# slow-tier-particles.py (item E10, Leg A only).
# Runs inside the gfx1010 venv.
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SOFT_DEADLINE_S = 4800
T0 = time.time()

# Routing rule (stated in the parent header before
# measuring): a scene crosses to the GPU only when
# the seat is on AND its particle count is at or
# above this threshold. Below it: CPU, even when ON.
ROUTE_THRESHOLD_PARTICLES = 50000

# The particle system (constants stated in the
# parent header before measuring; house tuning
# unless labeled otherwise).
BOX_X = 10.0
BOX_Y = 6.0
BOX_Z = 10.0
GRAV = 9.8
DRAG_COEF = 0.9
K_SEG = 6.0
K_LIFT = 4.0
GRID_X = 20
GRID_Y = 10
GRID_Z = 20
GRID_CELLS = GRID_X * GRID_Y * GRID_Z
CELL_CAP = 24.0
FLOOR_CELLS = GRID_X * GRID_Z
# Sorting-gate applicability rule (stated in the
# parent header before measuring; see the
# diagnosis there): the sorting gate applies only
# where a settled pile must form, i.e. where the
# predicted mean floor-cell occupancy
# n / FLOOR_CELLS strictly exceeds CELL_CAP, so
# the crowding-lift term can engage. At 4096
# particles the prediction is 10.24 <= 24, so the
# gate does not apply there; at 65536+ it does.
MASS_HEAVY = 2.0
MASS_LIGHT = 0.5
SCENE_SEED = 20261209

DT_SLOW = 0.2
DT_REF = 1.0 / 60.0
T_SIM_S = 2.4
SLOW_STEPS = 12
REF_SUBSTEPS = 12
REPEATS = 2
WARMUP_SLOW_STEPS = 2

DRIFT_GATE_RMS = 0.75
BOX_TOL = 1e-3

SMALL_N = 4096
SCENE_SIZES = [4096, 65536, 262144, 1048576]


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=slow-tier-particles "
          "done=%d total=%d value=%s"
          % (done, total, value), flush=True)


def deadline_hit():
    return time.time() - T0 > SOFT_DEADLINE_S


def median(vals):
    if not vals:
        return None
    s = sorted(vals)
    return s[len(s) // 2]


def sorting_applicable(n):
    # Mechanical, from scene constants only; never
    # from measured outcomes. See the parent
    # header diagnosis for why this rule exists.
    return (n / float(FLOOR_CELLS)) > CELL_CAP


def route_for(size, seat_on):
    # The seat routing logic, the ONLY place a seat
    # is chosen: GPU only when the seat is on AND
    # the scene is at/above the threshold.
    if seat_on and size >= ROUTE_THRESHOLD_PARTICLES:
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


def main():
    env_dir = sys.argv[1]
    out_path = sys.argv[2]
    run_dir = Path(sys.argv[3])
    flag_path = sys.argv[4]
    expect_root = Path(env_dir).resolve()
    log("slow tier particles child env_dir=%s" % env_dir)
    log("run dir: %s" % run_dir)
    log("flag path (read-only): %s" % flag_path)
    state = {"env_dir": env_dir,
             "run_dir": str(run_dir),
             "flag_path": flag_path,
             "route_threshold_particles":
                 ROUTE_THRESHOLD_PARTICLES,
             "scene_sizes": SCENE_SIZES,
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

    # ---------- the particle system --------------
    # One step function, used by BOTH cadences and
    # BOTH seats. The physics is identical; only dt
    # and the device change. All constants are the
    # header constants above.

    def make_scene(n, device):
        # Seeded on CPU so the identical scene is
        # built on either seat, then moved.
        g = torch.Generator(device="cpu")
        g.manual_seed(SCENE_SEED)
        pos = torch.empty(n, 3, dtype=torch.float32)
        pos[:, 0] = torch.rand(
            n, generator=g) * 9.0 + 0.5
        pos[:, 1] = torch.rand(
            n, generator=g) * 3.0 + 2.5
        pos[:, 2] = torch.rand(
            n, generator=g) * 9.0 + 0.5
        heavy = torch.rand(n, generator=g) < 0.5
        mass = torch.where(
            heavy,
            torch.full((n,), MASS_HEAVY),
            torch.full((n,), MASS_LIGHT))
        radius = 0.05 * torch.pow(
            mass, 1.0 / 3.0)
        pos = pos.to(device)
        mass = mass.to(device)
        heavy = heavy.to(device)
        radius = radius.to(device)
        prev = pos.clone()
        return pos, prev, mass, heavy, radius

    def step_particles(pos, prev, mass, inv_mass,
                       radius, damp, dt):
        # Grid cell per particle.
        cx = torch.clamp(
            (pos[:, 0] / BOX_X * GRID_X).to(
                torch.int64), 0, GRID_X - 1)
        cy = torch.clamp(
            (pos[:, 1] / BOX_Y * GRID_Y).to(
                torch.int64), 0, GRID_Y - 1)
        cz = torch.clamp(
            (pos[:, 2] / BOX_Z * GRID_Z).to(
                torch.int64), 0, GRID_Z - 1)
        cell = (cy * GRID_Z + cz) * GRID_X + cx
        ones = torch.ones_like(mass)
        count = torch.zeros(
            GRID_CELLS, dtype=torch.float32,
            device=pos.device)
        count.scatter_add_(0, cell, ones)
        msum = torch.zeros(
            GRID_CELLS, dtype=torch.float32,
            device=pos.device)
        msum.scatter_add_(0, cell, mass)
        avg_mass = msum / torch.clamp(count, min=1.0)
        local_count = count[cell]
        local_avg = avg_mass[cell]
        # Verlet velocity term with mass drag.
        vel = (pos - prev) * damp
        # Vertical acceleration: gravity +
        # segregation (buoyancy-style) + crowding
        # lift. Horizontal: no applied force.
        excess = torch.clamp(
            local_count - CELL_CAP, min=0.0) / CELL_CAP
        ay = (-GRAV
              + K_SEG * (local_avg - mass)
              + K_LIFT * excess * inv_mass)
        accel = torch.zeros_like(pos)
        accel[:, 1] = ay
        new = pos + vel + accel * (dt * dt)
        new_prev = pos.clone()
        # Floor: rest on the particle radius, zero
        # the vertical velocity term, damp the
        # horizontal terms (friction).
        floor_hit = new[:, 1] < radius
        if bool(floor_hit.any()):
            new[floor_hit, 1] = radius[floor_hit]
            new_prev[floor_hit, 1] = \
                new[floor_hit, 1]
            new_prev[floor_hit, 0] = (
                new[floor_hit, 0]
                - vel[floor_hit, 0] * 0.3)
            new_prev[floor_hit, 2] = (
                new[floor_hit, 2]
                - vel[floor_hit, 2] * 0.3)
        # Walls and ceiling: clamp, and zero the
        # velocity term on any clamped axis.
        for axis, hi in ((0, BOX_X), (1, BOX_Y),
                         (2, BOX_Z)):
            lo_hit = new[:, axis] < 0.0
            if bool(lo_hit.any()):
                new[lo_hit, axis] = 0.0
                new_prev[lo_hit, axis] = 0.0
            hi_hit = new[:, axis] > hi
            if bool(hi_hit.any()):
                new[hi_hit, axis] = hi
                new_prev[hi_hit, axis] = hi
        return new, new_prev

    def sorting_record(pos, heavy, applicable):
        # Mean heights of the two weight classes.
        # "pass" is the raw measured inequality
        # (a fact, reported at every scene);
        # "gate_result" is the gate outcome under
        # the applicability rule stated in the
        # header: at a scene where the gate does
        # not apply it is "not_applicable" for
        # BOTH the slow tier and the reference --
        # never a pass, never a fail.
        y = pos[:, 1]
        heavy_mean = float(y[heavy].mean().item())
        light_mean = float(y[~heavy].mean().item())
        raw_pass = bool(heavy_mean < light_mean)
        return {
            "heavy_mean_y": heavy_mean,
            "light_mean_y": light_mean,
            "separation_light_minus_heavy":
                light_mean - heavy_mean,
            "pass": raw_pass,
            "applicable": bool(applicable),
            "gate_result": (
                ("pass" if raw_pass else "fail")
                if applicable else "not_applicable")}

    def floor_occupancy_record(pos):
        # Evidence only -- NEVER a gate input.
        # Final-state occupancy of the bottom grid
        # layer (y-cell 0) over the floor cells,
        # recorded so a reader can see the
        # applicability rule's premise held: at
        # 4096 every particle rests in that layer
        # and no floor cell reaches CELL_CAP (no
        # pile forms, crowding lift never engages);
        # at applicable scenes the layer is packed
        # far above CELL_CAP under a formed pile.
        cx = torch.clamp(
            (pos[:, 0] / BOX_X * GRID_X).to(
                torch.int64), 0, GRID_X - 1)
        cy = torch.clamp(
            (pos[:, 1] / BOX_Y * GRID_Y).to(
                torch.int64), 0, GRID_Y - 1)
        cz = torch.clamp(
            (pos[:, 2] / BOX_Z * GRID_Z).to(
                torch.int64), 0, GRID_Z - 1)
        fcell = cz * GRID_X + cx
        count = torch.zeros(
            FLOOR_CELLS, dtype=torch.float32,
            device=pos.device)
        in_layer = (cy == 0)
        count.scatter_add_(
            0, fcell[in_layer],
            torch.ones(int(in_layer.sum().item()),
                       dtype=torch.float32,
                       device=pos.device))
        return {
            "floor_cells": FLOOR_CELLS,
            "mean_occupancy": float(
                count.mean().item()),
            "max_occupancy": float(
                count.max().item()),
            "frac_cells_over_cap": float(
                (count > CELL_CAP).float().mean()
                .item())}

    def sanity_record(pos, prev):
        finite = bool(torch.isfinite(pos).all()) \
            and bool(torch.isfinite(prev).all())
        in_box = bool(
            (pos[:, 0] >= -BOX_TOL).all()
            and (pos[:, 0] <= BOX_X + BOX_TOL).all()
            and (pos[:, 1] >= -BOX_TOL).all()
            and (pos[:, 1] <= BOX_Y + BOX_TOL).all()
            and (pos[:, 2] >= -BOX_TOL).all()
            and (pos[:, 2] <= BOX_Z + BOX_TOL).all())
        return {"finite": finite, "in_box": in_box,
                "pass": bool(finite and in_box)}

    def run_scene(seat, n):
        # Runs ONE scene (slow trajectory + full-
        # rate reference) on the routed seat,
        # REPEATS times, and returns the envelope
        # record with medians. The seat that
        # ACTUALLY ran is recorded from the device
        # of the tensors the work executed on.
        on_gpu = (seat == "gpu")
        device = dev if on_gpu else torch.device("cpu")
        rec = {"particles": n,
               "sorting_applicable":
                   sorting_applicable(n),
               "predicted_mean_floor_occupancy":
                   n / float(FLOOR_CELLS),
               "routed_seat": seat,
               "t_sim_s": T_SIM_S,
               "dt_slow": DT_SLOW,
               "dt_ref": DT_REF,
               "slow_steps": SLOW_STEPS,
               "ref_steps": SLOW_STEPS * REF_SUBSTEPS,
               "repeats": REPEATS}
        rep_records = []
        for rep in range(REPEATS):
            if deadline_hit():
                rec["deadline_hit_in_repeat"] = rep
                rep_records.append(
                    {"repeat": rep,
                     "deadline_hit": True})
                break
            r = {"repeat": rep}
            t_setup0 = time.perf_counter()
            pos0, prev0, mass, heavy, radius = \
                make_scene(n, device)
            inv_mass = 1.0 / mass
            damp_slow = torch.exp(
                -DRAG_COEF * inv_mass * DT_SLOW
                ).unsqueeze(1)
            damp_ref = torch.exp(
                -DRAG_COEF * inv_mass * DT_REF
                ).unsqueeze(1)
            if on_gpu:
                sync()
            r["host_setup_ms"] = (
                time.perf_counter() - t_setup0) * 1000.0
            r["seat_actually_ran"] = (
                "gpu" if pos0.device.type == "cuda"
                else "cpu")
            # ---- slow trajectory (5 Hz) ----
            pos = pos0.clone()
            prev = prev0.clone()
            bounds = [pos.detach().cpu().clone()]
            slow_wall = []
            slow_kernel = []
            slow_wall_all = 0.0
            for s in range(SLOW_STEPS):
                if on_gpu:
                    ev_s = torch.cuda.Event(
                        enable_timing=True)
                    ev_e = torch.cuda.Event(
                        enable_timing=True)
                    w0 = time.perf_counter()
                    ev_s.record()
                    pos, prev = step_particles(
                        pos, prev, mass, inv_mass,
                        radius, damp_slow, DT_SLOW)
                    ev_e.record()
                    ev_e.synchronize()
                    wall_ms = (time.perf_counter()
                               - w0) * 1000.0
                    kern_ms = float(
                        ev_s.elapsed_time(ev_e))
                else:
                    w0 = time.perf_counter()
                    pos, prev = step_particles(
                        pos, prev, mass, inv_mass,
                        radius, damp_slow, DT_SLOW)
                    wall_ms = (time.perf_counter()
                               - w0) * 1000.0
                    kern_ms = wall_ms
                slow_wall_all += wall_ms
                if s >= WARMUP_SLOW_STEPS:
                    slow_wall.append(wall_ms)
                    slow_kernel.append(kern_ms)
                bounds.append(
                    pos.detach().cpu().clone())
                progress(
                    3, 6,
                    "scene-%d-rep-%d-slow-%d"
                    % (n, rep, s + 1))
            slow_final = pos.clone()
            slow_prev_final = prev.clone()
            # ---- full-rate reference (60 Hz) ----
            # Starts from the identical initial
            # state; drift vs the stored slow
            # boundaries is accumulated on the fly.
            rpos = pos0.clone()
            rprev = prev0.clone()
            ref_wall = []
            ref_kernel = []
            mid_sumsq = 0.0
            mid_count = 0
            bnd_sumsq = 0.0
            bnd_count = 0
            final_sumsq = 0.0
            for k in range(SLOW_STEPS):
                b_lo = bounds[k].to(device)
                b_hi = bounds[k + 1].to(device)
                for sub in range(REF_SUBSTEPS):
                    if on_gpu:
                        ev_s = torch.cuda.Event(
                            enable_timing=True)
                        ev_e = torch.cuda.Event(
                            enable_timing=True)
                        w0 = time.perf_counter()
                        ev_s.record()
                        rpos, rprev = step_particles(
                            rpos, rprev, mass,
                            inv_mass, radius,
                            damp_ref, DT_REF)
                        ev_e.record()
                        ev_e.synchronize()
                        wall_ms = (
                            time.perf_counter()
                            - w0) * 1000.0
                        kern_ms = float(
                            ev_s.elapsed_time(ev_e))
                    else:
                        w0 = time.perf_counter()
                        rpos, rprev = step_particles(
                            rpos, rprev, mass,
                            inv_mass, radius,
                            damp_ref, DT_REF)
                        wall_ms = (
                            time.perf_counter()
                            - w0) * 1000.0
                        kern_ms = wall_ms
                    if k >= 1:
                        ref_wall.append(wall_ms)
                        ref_kernel.append(kern_ms)
                    if sub == REF_SUBSTEPS // 2 - 1:
                        interp = 0.5 * (b_lo + b_hi)
                        d = interp - rpos
                        mid_sumsq += float(
                            (d * d).sum().item())
                        mid_count += n
                    if sub == REF_SUBSTEPS - 1:
                        d = b_hi - rpos
                        ssq = float((d * d).sum().item())
                        bnd_sumsq += ssq
                        bnd_count += n
                        if k == SLOW_STEPS - 1:
                            final_sumsq = ssq
                progress(
                    3, 6,
                    "scene-%d-rep-%d-ref-%d"
                    % (n, rep, k + 1))
            r["drift_midpoint_rms"] = math.sqrt(
                mid_sumsq / (3.0 * mid_count)) \
                if mid_count else None
            r["drift_boundary_rms"] = math.sqrt(
                bnd_sumsq / (3.0 * bnd_count)) \
                if bnd_count else None
            r["drift_final_rms"] = math.sqrt(
                final_sumsq / (3.0 * n))
            r["slow_step_wall_ms_median"] = median(
                slow_wall)
            r["slow_step_kernel_ms_median"] = median(
                slow_kernel)
            r["slow_host_overhead_ms_median"] = (
                (median(slow_wall) - median(slow_kernel))
                if (slow_wall and slow_kernel)
                else None)
            r["slow_steps_per_s"] = (
                1000.0 / median(slow_kernel)
                if slow_kernel and median(slow_kernel)
                else None)
            r["ref_step_wall_ms_median"] = median(
                ref_wall)
            r["ref_step_kernel_ms_median"] = median(
                ref_kernel)
            applicable = sorting_applicable(n)
            r["sorting_slow"] = sorting_record(
                slow_final, heavy, applicable)
            r["sorting_ref"] = sorting_record(
                rpos, heavy, applicable)
            r["floor_occupancy_slow"] = \
                floor_occupancy_record(slow_final)
            r["floor_occupancy_ref"] = \
                floor_occupancy_record(rpos)
            r["sanity_slow"] = sanity_record(
                slow_final, slow_prev_final)
            r["sanity_ref"] = sanity_record(
                rpos, rprev)
            gates = {
                "sorting_applicable": bool(applicable),
                "sorting_pass": (bool(
                    r["sorting_slow"]["pass"]
                    and r["sorting_ref"]["pass"])
                    if applicable else None),
                "sanity_pass": bool(
                    r["sanity_slow"]["pass"]
                    and r["sanity_ref"]["pass"]),
                "drift_pass": bool(
                    r["drift_boundary_rms"] is not None
                    and r["drift_boundary_rms"]
                    <= DRIFT_GATE_RMS
                    and r["drift_midpoint_rms"]
                    is not None
                    and r["drift_midpoint_rms"]
                    <= DRIFT_GATE_RMS)}
            gates["pass"] = bool(
                (gates["sorting_pass"] is True
                 or not applicable)
                and gates["sanity_pass"]
                and gates["drift_pass"])
            r["gates"] = gates
            rep_records.append(r)
            log("    scene n=%d seat=%s rep=%d: "
                "slow step kernel %s ms (%s steps/s), "
                "drift boundary %s midpoint %s "
                "final %s, sorting slow sep %s ref "
                "sep %s -> gates %s"
                % (n, r["seat_actually_ran"], rep,
                   ("%.3f" % r["slow_step_kernel_ms_median"])
                   if r["slow_step_kernel_ms_median"]
                   is not None else "None",
                   ("%.1f" % r["slow_steps_per_s"])
                   if r["slow_steps_per_s"] is not None
                   else "None",
                   ("%.4f" % r["drift_boundary_rms"])
                   if r["drift_boundary_rms"] is not None
                   else "None",
                   ("%.4f" % r["drift_midpoint_rms"])
                   if r["drift_midpoint_rms"] is not None
                   else "None",
                   "%.4f" % r["drift_final_rms"],
                   ("%.4f" % r["sorting_slow"]
                    ["separation_light_minus_heavy"]),
                   ("%.4f" % r["sorting_ref"]
                    ["separation_light_minus_heavy"]),
                   "PASS" if gates["pass"] else "FAIL")
                + " sorting-gate=%s"
                % r["sorting_slow"]["gate_result"])
            del pos0, prev0, pos, prev, rpos, rprev
            del bounds, mass, heavy, radius
            if on_gpu:
                sync()
        rec["repeat_records"] = rep_records
        full = [r for r in rep_records
                if not r.get("deadline_hit")]
        rec["all_repeats_completed"] = bool(
            len(full) == REPEATS)
        if full:
            rec["drift_boundary_rms_median"] = median(
                [r["drift_boundary_rms"] for r in full])
            rec["drift_midpoint_rms_median"] = median(
                [r["drift_midpoint_rms"] for r in full])
            rec["slow_step_kernel_ms_median"] = median(
                [r["slow_step_kernel_ms_median"]
                 for r in full])
            rec["slow_steps_per_s_median"] = median(
                [r["slow_steps_per_s"] for r in full])
            rec["host_setup_ms_median"] = median(
                [r["host_setup_ms"] for r in full])
            rec["slow_host_overhead_ms_median"] = \
                median([r["slow_host_overhead_ms_median"]
                        for r in full])
            rec["seat_actually_ran"] = \
                full[0]["seat_actually_ran"]
            rec["gates_pass_all_repeats"] = bool(
                all(r["gates"]["pass"] for r in full))
            if not sorting_applicable(n):
                rec["sorting_gate_status"] = (
                    "not_applicable_with_reason")
                rec["sorting_not_applicable_reason"] = (
                    "predicted mean floor-cell "
                    "occupancy %.2f <= CELL_CAP %.0f: "
                    "no settled pile forms at this "
                    "scene size, so mass segregation "
                    "cannot express itself in mean "
                    "height (see header diagnosis); "
                    "sorting values are reported as "
                    "measured but the gate is neither "
                    "passed nor failed here"
                    % (n / float(FLOOR_CELLS),
                       CELL_CAP))
            else:
                rec["sorting_gate_status"] = (
                    "pass" if all(
                        r["gates"]["sorting_pass"]
                        for r in full) else "fail")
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
        if not seat_on:
            d["fallback_statement"] = (
                "seat off: ran on CPU")
            log("    seat off: ran on CPU (fallback, "
                "per the feature-flag rule)")
        scenes = {}
        for n in SCENE_SIZES:
            if deadline_hit():
                d["deadline_hit_before_scene"] = n
                break
            seat = route_for(n, seat_on)
            log("    scene n=%d routed to %s"
                % (n, seat))
            scenes[str(n)] = run_scene(seat, n)
            save_partial = dict(state)
            save_partial["directions"] = dict(
                state["directions"])
            save_partial["directions"][label] = dict(d)
            save_partial["directions"][label][
                "scenes"] = scenes
            tmp_state = state["directions"]
            state["directions"] = save_partial[
                "directions"]
            save()
            state["directions"] = tmp_state
        d["scenes"] = scenes
        small = scenes.get(str(SMALL_N)) or {}
        d["small_control_mandated_seat"] = route_for(
            SMALL_N, seat_on)
        d["small_control_actually_ran"] = small.get(
            "seat_actually_ran")
        return d

    def direction_ok(d):
        # Mechanical check of one direction against
        # the header's envelope-proof conditions.
        problems = []
        if d.get("deadline_hit_before_scene"):
            problems.append(
                "soft deadline hit before scene %s"
                % d["deadline_hit_before_scene"])
            return problems
        scenes = d.get("scenes") or {}
        for n in SCENE_SIZES:
            rec = scenes.get(str(n))
            if rec is None:
                problems.append(
                    "scene %d missing" % n)
                continue
            if rec.get("deadline_hit_in_repeat") \
                    is not None:
                problems.append(
                    "scene %d hit the soft deadline "
                    "in repeat %s"
                    % (n, rec["deadline_hit_in_repeat"]))
            if not rec.get("all_repeats_completed"):
                problems.append(
                    "scene %d did not complete all "
                    "repeats" % n)
            if rec.get("seat_actually_ran") != \
                    rec.get("routed_seat"):
                problems.append(
                    "scene %d ran on %s but was "
                    "routed to %s"
                    % (n, rec.get("seat_actually_ran"),
                       rec.get("routed_seat")))
            if not rec.get("gates_pass_all_repeats"):
                bad = []
                for r in rec.get("repeat_records") \
                        or []:
                    g = r.get("gates") or {}
                    for gname in ("sorting_pass",
                                  "sanity_pass",
                                  "drift_pass"):
                        if gname == "sorting_pass" \
                                and g.get(
                                    "sorting_applicable"
                                ) is False:
                            # Not applicable at this
                            # scene (stated rule, see
                            # header): recorded as
                            # not-applicable-with-
                            # reason, never counted
                            # as a failure -- and
                            # never as a pass either.
                            continue
                        if g and not g.get(gname):
                            bad.append(
                                "repeat %s %s"
                                % (r.get("repeat"),
                                   gname))
                problems.append(
                    "scene %d correctness gates "
                    "failed (%s)"
                    % (n, "; ".join(bad)
                       if bad else "see records"))
        if d.get("small_control_mandated_seat") != "cpu":
            problems.append(
                "small control mandated seat is %s, "
                "must be cpu (below threshold)"
                % d.get("small_control_mandated_seat"))
        if d.get("small_control_actually_ran") \
                not in (None, "cpu"):
            problems.append(
                "small control ran on %s, must be "
                "cpu (below threshold)"
                % d.get("small_control_actually_ran"))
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
    # changed mid-run, the verdict is ENVELOPE
    # FAILS naming the flag change, regardless of
    # the direction results.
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
    proven = (not live_problems and not sim_problems
              and flag_problem is None)
    if proven:
        app_sizes = [n for n in SCENE_SIZES
                     if sorting_applicable(n)]
        na_sizes = [n for n in SCENE_SIZES
                    if not sorting_applicable(n)]
        env_scenes = {}
        for key in ("live", "simulated"):
            dd = live if key == "live" else sim
            for n in SCENE_SIZES:
                rec = (dd.get("scenes") or {}).get(
                    str(n)) or {}
                env_scenes["%s_%d" % (key, n)] = {
                    "seat": rec.get(
                        "seat_actually_ran"),
                    "slow_steps_per_s_median":
                        rec.get(
                            "slow_steps_per_s_median"),
                    "drift_boundary_rms_median":
                        rec.get(
                            "drift_boundary_rms_median"),
                    "drift_midpoint_rms_median":
                        rec.get(
                            "drift_midpoint_rms_median")}
        state["catalog_entry"] = {
            "item": "E10", "leg": "A",
            "kind": ("slow-tier weighted particles "
                     "seat (catalog candidate; "
                     "nothing shipped)"),
            "device": state.get("device"),
            "route_threshold_particles":
                ROUTE_THRESHOLD_PARTICLES,
            "dt_slow": DT_SLOW, "dt_ref": DT_REF,
            "drift_gate_rms": DRIFT_GATE_RMS,
            "sorting_rule": (
                "sorting gate applies only where "
                "n / (GRID_X * GRID_Z) > CELL_CAP "
                "(a settled pile must form; see the "
                "script header diagnosis)"),
            "sorting_applicable_scenes": app_sizes,
            "sorting_not_applicable_scenes":
                na_sizes,
            "envelope": env_scenes}
        state["verdict"] = (
            "ENVELOPE PROVEN BOTH DIRECTIONS: flag "
            "as found was %s; every scene (%s "
            "particles) passed the sanity and drift "
            "gates in both directions and the "
            "sorting gate at every scene where it "
            "applies (%s particles); at %s "
            "particles the sorting gate is not "
            "applicable under the stated pile-"
            "formation rule (predicted mean floor-"
            "cell occupancy at or below CELL_CAP; "
            "see the header diagnosis) and is "
            "recorded there as not-applicable-"
            "with-reason, not as a pass; live big "
            "scenes on %s, simulated big scenes on "
            "%s; small control (%d) routed CPU in "
            "both directions (below the %d-particle "
            "threshold); flag unchanged by the run; "
            "per-scene step rates and drift are in "
            "the direction records"
            % (flag_rec["state"],
               ", ".join(str(x) for x in SCENE_SIZES),
               ", ".join(str(x) for x in app_sizes),
               ", ".join(str(x) for x in na_sizes),
               live["scenes"][str(SCENE_SIZES[-1])]
               .get("seat_actually_ran"),
               sim["scenes"][str(SCENE_SIZES[-1])]
               .get("seat_actually_ran"),
               SMALL_N, ROUTE_THRESHOLD_PARTICLES))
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
        state["verdict"] = ("ENVELOPE FAILS: "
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
    log("=== SLOW-TIER PARTICLES LEG A: RX 5700 XT "
        "(gfx1010) -- item E10, off-label ===")
    log("  Question: can the 5700 XT step Cory's "
        "weighted particles at the slow-tier 5 Hz "
        "cadence inside a measured envelope, and "
        "does the feature-flag switch work in both "
        "directions? The flag file is checked BEFORE "
        "any GPU work; the envelope (scene sizes x "
        "step rate x drift vs a 60 Hz reference) "
        "runs twice through the seat routing -- once "
        "with the flag as found (live), once with "
        "the opposite state forced in-process only "
        "(simulated, labeled; the real flag file is "
        "never touched). Verdict categories are "
        "stated in the file header before any "
        "measurement.")
    progress(0, TOTAL_STAGES, "start")

    # ---- stage 1: LM Studio gate (fail-closed) ----
    lm_status, lm_detail = lm_loaded_models()
    if lm_status != "clear":
        verdict = ("WALLED: LM Studio gate: %s: %s"
                   % (lm_status, lm_detail))
        log("ABORT: %s" % verdict)
        emit_result({"item": "E10",
                     "leg": "A",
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
        emit_result({"item": "E10", "leg": "A",
                     "status": "blocked",
                     "verdict": verdict,
                     "flag_path": str(FLAG_PATH),
                     "flag_as_found": flag_rec,
                     "gpu_state_start": GPU_STATE_START,
                     "gpu_state_end": gpu_end})
        return 0

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    child_path = RUN_DIR / "slow_tier_particles_child.py"
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    out_path = RUN_DIR / "slow-tier-particles-results.json"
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
        emit_result({"item": "E10", "leg": "A",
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
            log("  %s direction (flag state in force: "
                "%s, simulated=%s): problems: %s"
                % (key, d.get("flag_state_in_force"),
                   d.get("simulated"),
                   d.get("problems")))
            if d.get("fallback_statement"):
                log("    %s" % d["fallback_statement"])
            for n, rec in (d.get("scenes") or {}).items():
                log("    scene %s particles: seat %s; "
                    "slow steps/s (median) %s; drift "
                    "boundary %s midpoint %s; gates "
                    "pass all repeats: %s; sorting "
                    "gate status: %s"
                    % (n, rec.get("seat_actually_ran"),
                       rec.get("slow_steps_per_s_median"),
                       rec.get("drift_boundary_rms_median"),
                       rec.get("drift_midpoint_rms_median"),
                       rec.get("gates_pass_all_repeats"),
                       rec.get("sorting_gate_status")))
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
    summary = {"item": "E10", "leg": "A",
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
               "route_threshold_particles":
                   (state or {}).get(
                       "route_threshold_particles"),
               "directions": (state or {}).get(
                   "directions"),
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
    progress(7, TOTAL_STAGES, "done")
    log("=== SLOW-TIER PARTICLES LEG A DONE "
        "(status=%s) ===" % status)
    return 0 if rc == 0 else (rc or 0)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        try:
            emit_result({
                "item": "E10", "leg": "A",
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
