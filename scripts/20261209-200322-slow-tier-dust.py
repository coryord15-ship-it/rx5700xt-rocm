# slow-tier-dust.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) rolling
# queue, OFF-LABEL item E10 -- SLOW-TIER PHYSICS +
# AUDIO SEAT, Leg B ONLY (volumetric dust).
# Cory's idea, Dec 9, 2026: work that does not
# update as often could run on the 5700 XT -- "a
# hardware accelerator but tuned to a spare card."
# Draft: e10-slow-tier-physics-audio-seat-DRAFT.md.
# Leg A (weighted particles) is a separate script
# (slow-tier-particles.py) and finished PROVEN.
# Legs C (audio propagation) and D (path tracing
# exhibit) are NOT in this script and must not be
# inferred from a Leg B pass.
#
# QUESTION: can the 5700 XT step a volumetric-dust
# scene at a slow-tier cadence (~5 Hz) with
# main-side interpolation, inside a measured
# envelope -- scene size x step rate x error drift
# vs a full-rate reference -- such that the
# dust-reacts-to-people effect still HAPPENS at
# 5 Hz and happens THE SAME as at full rate, and
# can the feature-flag switch that routes that
# work to the card (ON) or home to the CPU (OFF)
# be PROVEN in both directions in one run, before
# anything is allowed to depend on it?
#
# SCOPE: the job proves the ENVELOPE, not engine
# integration. No engine is touched, nothing is
# integrated into Portal Squad or any other build.
#
# THE DUST SYSTEM (stated here in full before
# measuring; this simplified model IS the system
# under test):
#   Dust particles are suspended in a LIGHT SHAFT:
#   a bounded sub-volume of the box (constants
#   below). Each particle carries an ANCHOR -- its
#   initial position, i.e. its place in the rest
#   distribution -- and state is position +
#   previous position (verlet-style: velocity is
#   implicit in the position difference). Dust
#   mass is uniform (one value, absorbed into the
#   constants); there are no weight classes in
#   this leg. Per step:
#     - anchor spring (house model): acceleration
#       -K_ANCHOR * (pos - anchor). Suspended dust
#       drifts back toward its rest distribution
#       after a disturbance; this spring IS the
#       settling mechanism and is what the
#       settling gate measures.
#     - gentle gravity: constant downward
#       acceleration GRAV_DUST (small: dust is
#       near neutrally buoyant in the shaft; the
#       spring absorbs the sag, equilibrium offset
#       GRAV_DUST / K_ANCHOR = 0.2 / 3.0 = 0.067
#       world units, identical at both cadences).
#     - drag: the verlet velocity term is scaled
#       by exp(-DRAG * dt), DRAG = 1.8 / s (house
#       tuning), so wake motion decays instead of
#       oscillating forever.
#     - floor and walls: position clamped to the
#       box; a floor hit zeroes the vertical
#       velocity term and damps the horizontal
#       terms (friction), as in Leg A.
#   Stability note (checked before measuring):
#   K_ANCHOR * DT_SLOW^2 = 3.0 * 0.04 = 0.12, far
#   inside the verlet spring stability bound, so
#   the 5 Hz step integrates the spring stably.
#
# THE PERSON AND THE DISPLACEMENT RULE (house
# model, disclosed here in full, like Leg A's
# buoyancy term -- this is a stated model, not a
# claim about real dust aerodynamics):
#   The person is a SPHERE of radius R_PERSON =
#   1.0 world units (a body-volume proxy; a
#   capsule would be the engine refinement and is
#   out of scope for the envelope question). Its
#   center follows a stated deterministic path:
#   a straight line at constant speed,
#     center(t) = (PERSON_X0 + PERSON_V * t,
#                  PERSON_Y, PERSON_Z)
#   with PERSON_X0 = -2.0, PERSON_V = 4.0 units/s,
#   PERSON_Y = 1.7 (torso height), PERSON_Z = 5.0
#   (the shaft center plane). The sphere starts
#   fully outside the box, crosses the whole
#   shaft, and is fully out of the box at
#   T_EXIT_S = (BOX_X + R_PERSON - PERSON_X0) /
#   PERSON_V = 13.0 / 4.0 = 3.25 s, leaving
#   T_SIM_S - T_EXIT_S = 1.75 s of settling time.
#   Per slow step the center advances 0.8 units,
#   strictly less than the sphere diameter (2.0),
#   so the body cannot tunnel past a particle
#   between slow steps.
#   DISPLACEMENT RULE: after the verlet
#   integration of each step, any particle whose
#   distance to the center at the NEW time is
#   less than R_PERSON is pushed out along the
#   radial direction (center -> particle) to
#   exactly R_PERSON from the center, and its
#   previous position is set so its implicit
#   velocity is WAKE_SPEED = 0.6 units/s along
#   that same radial direction (the wake shove).
#   A particle exactly at the center (distance
#   below 1e-6) is pushed along +x by convention.
#   The identical rule, with the identical path,
#   is applied at both cadences and both seats;
#   only dt and the device change.
#
# SCENES AND CADENCES (constants stated here,
# before measuring):
#   Box: BOX_X = 10, BOX_Z = 10, BOX_Y = 6 world
#   units. Light shaft: x in [2.0, 8.0], y in
#   [0.3, 5.7], z in [4.0, 6.0]. Initial dust:
#   uniform in the shaft, zero initial velocity,
#   seed SCENE_SEED = 20261209 (same seed on both
#   seats and both cadences, so slow and reference
#   runs start from the identical scene).
#   Simulated time per run: T_SIM_S = 5.0 s.
#   Slow tier: DT_SLOW = 0.2 s (5 Hz), 25 steps.
#   Full-rate reference: DT_REF = 1/60 s, 300 steps
#   (12 substeps per slow step).
#   Scene sizes (particles): 4096 (small control),
#   65536, 262144, 1048576 -- Leg A's sizes.
#   REPEATS = 2 full trajectory repeats per scene
#   per direction; reported step times and drift
#   are medians across repeats (per-step times are
#   also repeated measurements inside each repeat).
#   Warmup: the first 2 slow steps and the first
#   slow-interval of reference substeps in each
#   repeat are excluded from all timing medians.
#
# ERROR DRIFT METRIC (defined up front, identical
# to Leg A): the slow trajectory is stored at its
# 26 step boundaries. Main-side interpolation is
# LINEAR between slow boundaries. Two RMS position
# errors vs the reference, in world units,
# accumulated over every particle and every sample:
#   drift_boundary_rms: at slow-step boundaries,
#     slow position vs reference position at the
#     same simulated time.
#   drift_midpoint_rms: at each interval midpoint,
#     linearly interpolated slow position vs the
#     reference position at that time.
#   Also reported: final-boundary RMS.
#
# REACTION METRIC (defined up front -- the effect
# must actually happen, and happen the same, at
# 5 Hz): displacement of a particle is its
# distance from its anchor. A particle is
# DISPLACED at a sample when that distance exceeds
# DISPLACE_EPS = 0.15 world units (above the 0.067
# gravity-sag offset, so sag alone never counts).
# Samples are the slow-step boundaries for BOTH
# trajectories (the reference is sampled at the
# same simulated times, at the end of each block
# of 12 substeps), so the comparison is
# like-for-like. Per trajectory, per repeat:
#   ever_displaced_count: particles displaced at
#     any boundary sample during the whole run.
#   peak_displaced_count: the largest displaced
#     count at any boundary sample at or before
#     T_EXIT_S (the passage window).
#   mean_disp_at_peak: mean displacement among
#     the displaced particles at that peak sample.
#
# SETTLING METRIC (defined up front): per
# trajectory, anchor_rms(t) = RMS distance from
# anchor over all particles at a boundary sample.
#   peak_anchor_rms: the largest anchor_rms over
#     all boundary samples.
#   final_anchor_rms: anchor_rms at T_SIM_S.
#   settling_recovery = 1 - final / peak (1.0 =
#     fully back to the rest distribution).
#
# CORRECTNESS GATES (stated in advance, applied
# before any timing is trusted; all numbers are
# reported as measured regardless of pass/fail):
#   SANITY GATE: no NaN or infinite positions or
#     velocities at any final state; every position
#     inside the box (within 1e-3 tolerance).
#   DRIFT GATE: drift_boundary_rms <= 0.75 AND
#     drift_midpoint_rms <= 0.75 world units --
#     Leg A's bar, reused unchanged (7.5% of the
#     box width; house tuning bound, stated here
#     before measuring, not fitted after).
#   REACTION GATE (slow vs reference, per repeat):
#     relative difference of ever_displaced_count
#     <= 0.30 AND relative difference of
#     peak_displaced_count <= 0.30 AND absolute
#     difference of mean_disp_at_peak <= 0.30
#     world units. Relative difference is
#     |slow - ref| / max(ref, 1). (House tolerance,
#     stated before measuring: the cadences sample
#     a moving-boundary push-out at different
#     phases, so exact counts cannot match; 30%
#     is the bound inside which the effect is
#     honestly "the same effect". The gate also
#     fails by construction if the reference
#     itself displaces nothing -- a zero reference
#     ever_displaced_count makes the relative
#     difference meaningless, so that case is
#     recorded as a reaction-gate failure with
#     reason, never a vacuous pass.)
#   SETTLING GATE (per repeat): settling_recovery
#     of BOTH trajectories >= 0.35 AND absolute
#     difference of final_anchor_rms (slow vs
#     reference) <= 0.30 world units. (House
#     bounds, stated before measuring: with
#     DRAG = 1.8 and 1.75 s of post-exit time the
#     wake amplitude should decay well past a
#     third; 0.35 is the floor for claiming the
#     dust visibly settles at the slow cadence.)
#   A scene passes only if, in every repeat, the
#   sanity, drift, reaction, and settling gates
#   all pass.
#
# THE FEATURE FLAG (Cory's Inventions Lab Rule 2:
# every invention behind a feature flag with its
# fallback as the off state; off state = CPU):
#   FLAG PATH (exact, on the PC):
#     D:\YourProject\gpu-driver-research\windows\
#       gfx1010-test\slow-tier-flag.txt
#   The SAME flag file as Leg A: the slow-tier
#   seat is one invention with several legs, and
#   Cory's rule is one flag per invention.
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
#   as E9 Stage 1 and Leg A did.
#
# ROUTING RULE (tier rule, same shape as E9 and
# Leg A: small jobs stay on CPU, big batches cross
# to the GPU -- cross rarely, carry a lot):
#   ROUTE_THRESHOLD_PARTICLES = 50000
#   A scene routes to the GPU only when the seat is
#   ON AND its particle count is >= the threshold.
#   Below the threshold it routes CPU even when the
#   seat is ON. The 4096-particle small control
#   scene is run in both directions and must route
#   CPU in both -- that is the threshold half of
#   the switch proof.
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
# verdict reports step rates, drift, reaction, and
# settling, and claims no frame savings.
#
# VERDICT CATEGORIES (stated here, before
# measuring, applied mechanically):
#   "PROVEN BOTH DIRECTIONS": both directions ran,
#     every scene passed the sanity, drift,
#     reaction, and settling gates on the seat that
#     ran, the live direction's big scenes ran on
#     the seat the real flag mandates, the
#     simulated direction's big scenes ran on the
#     seat the simulated state mandates, the small
#     control routed CPU in both directions, AND
#     the flag file was stable for the whole run
#     (flag_unchanged_by_run is true: present-state
#     and full-content SHA-256 match between the
#     child's initial read and its post-directions
#     re-read).
#   "NOT PROVEN": anything above does not hold;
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
# SHIP / CATALOG: Leg B v1 ships NOTHING to
# site-packages (ship is None on every path). If
# and only if the verdict is PROVEN BOTH
# DIRECTIONS, RESULT_JSON carries a catalog_entry
# (a catalog CANDIDATE record of the envelope:
# scenes, step rates, drift, reaction, settling,
# gates) for the project's library catalog; on any
# other verdict catalog_entry is None. Emitting
# the candidate copies no files anywhere.
#
# TIME BUDGET (honest bound, stated before the
# run): per direction, per repeat, the step count
# is (25 slow + 300 reference) = 325 steps per
# scene, 4 scenes, 2 repeats, 2 directions =
# 5200 steps total, of which the particle-heavy
# steps are bounded by the 1048576-particle scene:
# 2 directions x 2 repeats x 325 steps = 1300 steps
# at 1M particles. At a pessimistic 2 s per 1M
# step (CPU seat, far above the expected ~0.1-0.3
# s) that scene alone bounds at ~2600 s; the
# three smaller scenes add at most ~800 s in
# aggregate at the same pessimistic rate (their
# combined particle count is about a third of 1M).
# Worst-case total ~3400 s. Child soft deadline
# 4800 s (> the bound, < the parent timeout),
# parent child timeout 6000 s, agent hard cap
# 7200 s: 4800 + parent overhead stays inside
# 6000, and 6000 leaves a 1200 s margin under the
# cap. Deadline checks run between scenes and
# repeats; a hit is WALLED, never a silent partial
# pass.
#
# House rules (mirroring slow-tier-particles.py /
# Leg A and math-seat-stage1.py / E9):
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
RUN_DIR = TEST_ROOT / ("run-slow-tier-dust-"
                       + time.strftime("%Y%m%d-%H%M%S"))

# The feature flag: exact path + convention are in
# the header. Read-only in this script, always.
# Same file as Leg A: one flag per invention, and
# the slow-tier seat is one invention.
FLAG_PATH = TEST_ROOT / "slow-tier-flag.txt"

CANDIDATE_VENVS = [
    BASE / "venv-rocm10",
    TEST_VENV,
    BASE / "igpu-test" / "venv-igpu",
]


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=slow-tier-dust "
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
# slow-tier-particles.py (Leg A). Clear ONLY on a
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
    log("  deliverables: NO ship -- Leg B v1 copies "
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
    silently. ship is None on every path (Leg B v1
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
            "leg": "B",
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
# slow_tier_dust_child.py -- child of
# slow-tier-dust.py (item E10, Leg B only).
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

# The dust system (constants stated in the parent
# header before measuring; house tuning unless
# labeled otherwise).
BOX_X = 10.0
BOX_Y = 6.0
BOX_Z = 10.0
SHAFT_X0 = 2.0
SHAFT_X1 = 8.0
SHAFT_Y0 = 0.3
SHAFT_Y1 = 5.7
SHAFT_Z0 = 4.0
SHAFT_Z1 = 6.0
K_ANCHOR = 3.0
GRAV_DUST = 0.2
DRAG = 1.8
SCENE_SEED = 20261209

# The person (house model, stated in the header):
# a sphere on a straight constant-speed path.
R_PERSON = 1.0
PERSON_X0 = -2.0
PERSON_V = 4.0
PERSON_Y = 1.7
PERSON_Z = 5.0
WAKE_SPEED = 0.6
T_EXIT_S = (BOX_X + R_PERSON - PERSON_X0) / PERSON_V

DT_SLOW = 0.2
DT_REF = 1.0 / 60.0
T_SIM_S = 5.0
SLOW_STEPS = 25
REF_SUBSTEPS = 12
REPEATS = 2
WARMUP_SLOW_STEPS = 2

DRIFT_GATE_RMS = 0.75
BOX_TOL = 1e-3
DISPLACE_EPS = 0.15
REACTION_REL_TOL = 0.30
REACTION_MEAN_ABS_TOL = 0.30
SETTLING_RECOVERY_MIN = 0.35
SETTLING_FINAL_ABS_TOL = 0.30

SMALL_N = 4096
SCENE_SIZES = [4096, 65536, 262144, 1048576]


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=slow-tier-dust "
          "done=%d total=%d value=%s"
          % (done, total, value), flush=True)


def deadline_hit():
    return time.time() - T0 > SOFT_DEADLINE_S


def median(vals):
    if not vals:
        return None
    s = sorted(vals)
    return s[len(s) // 2]


def route_for(size, seat_on):
    # The seat routing logic, the ONLY place a seat
    # is chosen: GPU only when the seat is on AND
    # the scene is at/above the threshold.
    if seat_on and size >= ROUTE_THRESHOLD_PARTICLES:
        return "gpu"
    return "cpu"


def person_center(t):
    # The stated deterministic path (header): a
    # straight line at constant speed.
    return (PERSON_X0 + PERSON_V * t,
            PERSON_Y, PERSON_Z)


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
    log("slow tier dust child env_dir=%s" % env_dir)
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

    # ---------- the dust system ------------------
    # One step function, used by BOTH cadences and
    # BOTH seats. The physics is identical; only dt
    # and the device change. All constants are the
    # header constants above.

    def make_scene(n, device):
        # Seeded on CPU so the identical scene is
        # built on either seat, then moved. The
        # anchor IS the initial position (the rest
        # distribution the settling gate refers to).
        g = torch.Generator(device="cpu")
        g.manual_seed(SCENE_SEED)
        pos = torch.empty(n, 3, dtype=torch.float32)
        pos[:, 0] = torch.rand(
            n, generator=g) * (SHAFT_X1 - SHAFT_X0) \
            + SHAFT_X0
        pos[:, 1] = torch.rand(
            n, generator=g) * (SHAFT_Y1 - SHAFT_Y0) \
            + SHAFT_Y0
        pos[:, 2] = torch.rand(
            n, generator=g) * (SHAFT_Z1 - SHAFT_Z0) \
            + SHAFT_Z0
        pos = pos.to(device)
        anchor = pos.clone()
        prev = pos.clone()
        return pos, prev, anchor

    def step_dust(pos, prev, anchor, damp, dt, t_new):
        # Verlet velocity term with drag.
        vel = (pos - prev) * damp
        # Acceleration: anchor spring + gentle
        # gravity (house model, header).
        accel = -K_ANCHOR * (pos - anchor)
        accel[:, 1] = accel[:, 1] - GRAV_DUST
        new = pos + vel + accel * (dt * dt)
        new_prev = pos.clone()
        # Person displacement (house rule, header):
        # push any particle inside the sphere at
        # the NEW time out radially to the surface,
        # with an implicit WAKE_SPEED velocity along
        # the same radial direction.
        cx, cy, cz = person_center(t_new)
        center = torch.tensor(
            [cx, cy, cz], dtype=new.dtype,
            device=new.device)
        d = new - center
        dist = torch.sqrt((d * d).sum(dim=1))
        inside = dist < R_PERSON
        if bool(inside.any()):
            safe = torch.clamp(dist, min=1e-6)
            direction = d / safe.unsqueeze(1)
            # A particle (numerically) at the center
            # has no radial direction; push it +x by
            # the stated convention.
            at_center = (dist < 1e-6).unsqueeze(1)
            fallback = torch.zeros_like(direction)
            fallback[:, 0] = 1.0
            direction = torch.where(
                at_center, fallback, direction)
            pushed = center + direction * R_PERSON
            new[inside] = pushed[inside]
            new_prev[inside] = (
                pushed[inside]
                - direction[inside] * (WAKE_SPEED * dt))
        # Floor: rest at y = 0 (dust has no radius
        # term in this leg), zero the vertical
        # velocity term, damp the horizontal terms
        # (friction) -- same treatment as Leg A.
        floor_hit = new[:, 1] < 0.0
        if bool(floor_hit.any()):
            new[floor_hit, 1] = 0.0
            new_prev[floor_hit, 1] = 0.0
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

    def new_tracker(n, device):
        # Reaction + settling tracker, sampled at
        # slow-step boundaries for BOTH trajectories
        # (header: like-for-like sampling).
        return {"ever": torch.zeros(
                    n, dtype=torch.bool, device=device),
                "peak_displaced_count": 0,
                "mean_disp_at_peak": 0.0,
                "peak_anchor_rms": 0.0}

    def update_tracker(tr, pos, anchor, t_sample):
        disp = torch.sqrt(
            ((pos - anchor) ** 2).sum(dim=1))
        displaced = disp > DISPLACE_EPS
        tr["ever"] = tr["ever"] | displaced
        anchor_rms = float(torch.sqrt(
            (disp * disp).mean()).item())
        if anchor_rms > tr["peak_anchor_rms"]:
            tr["peak_anchor_rms"] = anchor_rms
        if t_sample <= T_EXIT_S + 1e-9:
            count = int(displaced.sum().item())
            if count > tr["peak_displaced_count"]:
                tr["peak_displaced_count"] = count
                if count > 0:
                    tr["mean_disp_at_peak"] = float(
                        disp[displaced].mean().item())
                else:
                    tr["mean_disp_at_peak"] = 0.0
        return anchor_rms

    def tracker_record(tr, final_anchor_rms):
        peak = tr["peak_anchor_rms"]
        recovery = (1.0 - final_anchor_rms / peak) \
            if peak > 0.0 else 0.0
        return {
            "ever_displaced_count": int(
                tr["ever"].sum().item()),
            "peak_displaced_count":
                tr["peak_displaced_count"],
            "mean_disp_at_peak":
                tr["mean_disp_at_peak"],
            "peak_anchor_rms": peak,
            "final_anchor_rms": final_anchor_rms,
            "settling_recovery": recovery}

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

    def rel_diff(a, b):
        return abs(a - b) / max(float(b), 1.0)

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
               "routed_seat": seat,
               "t_sim_s": T_SIM_S,
               "dt_slow": DT_SLOW,
               "dt_ref": DT_REF,
               "slow_steps": SLOW_STEPS,
               "ref_steps": SLOW_STEPS * REF_SUBSTEPS,
               "t_exit_s": T_EXIT_S,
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
            pos0, prev0, anchor = make_scene(n, device)
            damp_slow = math.exp(-DRAG * DT_SLOW)
            damp_ref = math.exp(-DRAG * DT_REF)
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
            tr_slow = new_tracker(n, device)
            slow_wall = []
            slow_kernel = []
            for s in range(SLOW_STEPS):
                t_new = (s + 1) * DT_SLOW
                if on_gpu:
                    ev_s = torch.cuda.Event(
                        enable_timing=True)
                    ev_e = torch.cuda.Event(
                        enable_timing=True)
                    w0 = time.perf_counter()
                    ev_s.record()
                    pos, prev = step_dust(
                        pos, prev, anchor, damp_slow,
                        DT_SLOW, t_new)
                    ev_e.record()
                    ev_e.synchronize()
                    wall_ms = (time.perf_counter()
                               - w0) * 1000.0
                    kern_ms = float(
                        ev_s.elapsed_time(ev_e))
                else:
                    w0 = time.perf_counter()
                    pos, prev = step_dust(
                        pos, prev, anchor, damp_slow,
                        DT_SLOW, t_new)
                    wall_ms = (time.perf_counter()
                               - w0) * 1000.0
                    kern_ms = wall_ms
                if s >= WARMUP_SLOW_STEPS:
                    slow_wall.append(wall_ms)
                    slow_kernel.append(kern_ms)
                bounds.append(
                    pos.detach().cpu().clone())
                slow_final_rms = update_tracker(
                    tr_slow, pos, anchor, t_new)
                progress(
                    3, 6,
                    "scene-%d-rep-%d-slow-%d"
                    % (n, rep, s + 1))
            slow_final = pos.clone()
            slow_prev_final = prev.clone()
            # ---- full-rate reference (60 Hz) ----
            # Starts from the identical initial
            # state; drift vs the stored slow
            # boundaries is accumulated on the fly,
            # and the reference tracker is sampled
            # at the same boundary times as the slow
            # tracker (like-for-like, per the header).
            rpos = pos0.clone()
            rprev = prev0.clone()
            tr_ref = new_tracker(n, device)
            ref_wall = []
            ref_kernel = []
            mid_sumsq = 0.0
            mid_count = 0
            bnd_sumsq = 0.0
            bnd_count = 0
            final_sumsq = 0.0
            ref_final_rms = 0.0
            for k in range(SLOW_STEPS):
                b_lo = bounds[k].to(device)
                b_hi = bounds[k + 1].to(device)
                for sub in range(REF_SUBSTEPS):
                    t_new = (k * REF_SUBSTEPS + sub + 1) \
                        * DT_REF
                    if on_gpu:
                        ev_s = torch.cuda.Event(
                            enable_timing=True)
                        ev_e = torch.cuda.Event(
                            enable_timing=True)
                        w0 = time.perf_counter()
                        ev_s.record()
                        rpos, rprev = step_dust(
                            rpos, rprev, anchor,
                            damp_ref, DT_REF, t_new)
                        ev_e.record()
                        ev_e.synchronize()
                        wall_ms = (
                            time.perf_counter()
                            - w0) * 1000.0
                        kern_ms = float(
                            ev_s.elapsed_time(ev_e))
                    else:
                        w0 = time.perf_counter()
                        rpos, rprev = step_dust(
                            rpos, rprev, anchor,
                            damp_ref, DT_REF, t_new)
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
                        ref_final_rms = update_tracker(
                            tr_ref, rpos, anchor,
                            (k + 1) * DT_SLOW)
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
            r["reaction_slow"] = tracker_record(
                tr_slow, slow_final_rms)
            r["reaction_ref"] = tracker_record(
                tr_ref, ref_final_rms)
            r["sanity_slow"] = sanity_record(
                slow_final, slow_prev_final)
            r["sanity_ref"] = sanity_record(
                rpos, rprev)
            rs = r["reaction_slow"]
            rr = r["reaction_ref"]
            if rr["ever_displaced_count"] <= 0:
                reaction_pass = False
                reaction_reason = (
                    "reference displaced no dust at "
                    "all: the effect did not happen "
                    "in the reference, so no match "
                    "can be claimed")
            else:
                reaction_pass = bool(
                    rel_diff(
                        rs["ever_displaced_count"],
                        rr["ever_displaced_count"])
                    <= REACTION_REL_TOL
                    and rel_diff(
                        rs["peak_displaced_count"],
                        rr["peak_displaced_count"])
                    <= REACTION_REL_TOL
                    and abs(rs["mean_disp_at_peak"]
                            - rr["mean_disp_at_peak"])
                    <= REACTION_MEAN_ABS_TOL)
                reaction_reason = None
            settling_pass = bool(
                rs["settling_recovery"]
                >= SETTLING_RECOVERY_MIN
                and rr["settling_recovery"]
                >= SETTLING_RECOVERY_MIN
                and abs(rs["final_anchor_rms"]
                        - rr["final_anchor_rms"])
                <= SETTLING_FINAL_ABS_TOL)
            gates = {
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
                    <= DRIFT_GATE_RMS),
                "reaction_pass": bool(reaction_pass),
                "reaction_reason": reaction_reason,
                "settling_pass": bool(settling_pass)}
            gates["pass"] = bool(
                gates["sanity_pass"]
                and gates["drift_pass"]
                and gates["reaction_pass"]
                and gates["settling_pass"])
            r["gates"] = gates
            rep_records.append(r)
            log("    scene n=%d seat=%s rep=%d: "
                "slow step kernel %s ms (%s steps/s), "
                "drift boundary %s midpoint %s "
                "final %s, ever displaced slow %d "
                "ref %d, peak slow %d ref %d, "
                "settling recovery slow %s ref %s "
                "-> gates %s"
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
                   rs["ever_displaced_count"],
                   rr["ever_displaced_count"],
                   rs["peak_displaced_count"],
                   rr["peak_displaced_count"],
                   "%.3f" % rs["settling_recovery"],
                   "%.3f" % rr["settling_recovery"],
                   "PASS" if gates["pass"] else "FAIL"))
            del pos0, prev0, anchor, pos, prev
            del rpos, rprev, bounds
            del tr_slow, tr_ref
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
            rec["ever_displaced_slow_median"] = median(
                [r["reaction_slow"]
                 ["ever_displaced_count"] for r in full])
            rec["ever_displaced_ref_median"] = median(
                [r["reaction_ref"]
                 ["ever_displaced_count"] for r in full])
            rec["settling_recovery_slow_median"] = \
                median([r["reaction_slow"]
                        ["settling_recovery"]
                        for r in full])
            rec["settling_recovery_ref_median"] = \
                median([r["reaction_ref"]
                        ["settling_recovery"]
                        for r in full])
            rec["seat_actually_ran"] = \
                full[0]["seat_actually_ran"]
            rec["gates_pass_all_repeats"] = bool(
                all(r["gates"]["pass"] for r in full))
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
        # the header's proof conditions.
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
                    for gname in ("sanity_pass",
                                  "drift_pass",
                                  "reaction_pass",
                                  "settling_pass"):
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
    # changed mid-run, the verdict is NOT PROVEN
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
    proven = (not live_problems and not sim_problems
              and flag_problem is None)
    if proven:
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
                            "drift_midpoint_rms_median"),
                    "ever_displaced_slow_median":
                        rec.get(
                            "ever_displaced_slow_median"),
                    "ever_displaced_ref_median":
                        rec.get(
                            "ever_displaced_ref_median"),
                    "settling_recovery_slow_median":
                        rec.get(
                        "settling_recovery_slow_median"),
                    "settling_recovery_ref_median":
                        rec.get(
                        "settling_recovery_ref_median")}
        state["catalog_entry"] = {
            "item": "E10", "leg": "B",
            "kind": ("slow-tier volumetric dust "
                     "seat (catalog candidate; "
                     "nothing shipped)"),
            "device": state.get("device"),
            "route_threshold_particles":
                ROUTE_THRESHOLD_PARTICLES,
            "dt_slow": DT_SLOW, "dt_ref": DT_REF,
            "drift_gate_rms": DRIFT_GATE_RMS,
            "reaction_rel_tol": REACTION_REL_TOL,
            "reaction_mean_abs_tol":
                REACTION_MEAN_ABS_TOL,
            "settling_recovery_min":
                SETTLING_RECOVERY_MIN,
            "person_path": {
                "x0": PERSON_X0, "v": PERSON_V,
                "y": PERSON_Y, "z": PERSON_Z,
                "radius": R_PERSON,
                "t_exit_s": T_EXIT_S},
            "envelope": env_scenes}
        state["verdict"] = (
            "PROVEN BOTH DIRECTIONS: flag as found "
            "was %s; every scene (%s particles) "
            "passed the sanity, drift, reaction, "
            "and settling gates in both directions; "
            "live big scenes on %s, simulated big "
            "scenes on %s; small control (%d) "
            "routed CPU in both directions (below "
            "the %d-particle threshold); flag "
            "unchanged by the run; per-scene step "
            "rates, drift, reaction, and settling "
            "are in the direction records"
            % (flag_rec["state"],
               ", ".join(str(x) for x in SCENE_SIZES),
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
        state["verdict"] = ("NOT PROVEN: "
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
    log("=== SLOW-TIER DUST LEG B: RX 5700 XT "
        "(gfx1010) -- item E10, off-label ===")
    log("  Question: can the 5700 XT step a "
        "volumetric-dust scene at the slow-tier "
        "5 Hz cadence inside a measured envelope, "
        "with the dust-reacts-to-people effect "
        "happening the same as at full rate, and "
        "does the feature-flag switch work in both "
        "directions? The flag file is checked BEFORE "
        "any GPU work; the envelope (scene sizes x "
        "step rate x drift / reaction / settling vs "
        "a 60 Hz reference) runs twice through the "
        "seat routing -- once with the flag as found "
        "(live), once with the opposite state forced "
        "in-process only (simulated, labeled; the "
        "real flag file is never touched). Verdict "
        "categories are stated in the file header "
        "before any measurement.")
    progress(0, TOTAL_STAGES, "start")

    # ---- stage 1: LM Studio gate (fail-closed) ----
    lm_status, lm_detail = lm_loaded_models()
    if lm_status != "clear":
        verdict = ("WALLED: LM Studio gate: %s: %s"
                   % (lm_status, lm_detail))
        log("ABORT: %s" % verdict)
        emit_result({"item": "E10",
                     "leg": "B",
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
        emit_result({"item": "E10", "leg": "B",
                     "status": "blocked",
                     "verdict": verdict,
                     "flag_path": str(FLAG_PATH),
                     "flag_as_found": flag_rec,
                     "gpu_state_start": GPU_STATE_START,
                     "gpu_state_end": gpu_end})
        return 0

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    child_path = RUN_DIR / "slow_tier_dust_child.py"
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    out_path = RUN_DIR / "slow-tier-dust-results.json"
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
        emit_result({"item": "E10", "leg": "B",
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
                    "boundary %s midpoint %s; ever "
                    "displaced slow %s ref %s; settling "
                    "recovery slow %s ref %s; gates "
                    "pass all repeats: %s"
                    % (n, rec.get("seat_actually_ran"),
                       rec.get("slow_steps_per_s_median"),
                       rec.get("drift_boundary_rms_median"),
                       rec.get("drift_midpoint_rms_median"),
                       rec.get("ever_displaced_slow_median"),
                       rec.get("ever_displaced_ref_median"),
                       rec.get("settling_recovery_slow_median"),
                       rec.get("settling_recovery_ref_median"),
                       rec.get("gates_pass_all_repeats")))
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
    summary = {"item": "E10", "leg": "B",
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
    log("=== SLOW-TIER DUST LEG B DONE "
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
                "item": "E10", "leg": "B",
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
