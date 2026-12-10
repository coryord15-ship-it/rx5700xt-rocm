# slow-tier-audio.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) rolling
# queue, OFF-LABEL item E10 -- SLOW-TIER PHYSICS +
# AUDIO SEAT, Leg C ONLY (audio propagation).
# Cory's idea, Dec 9, 2026: work that does not
# update as often could run on the 5700 XT -- "a
# hardware accelerator but tuned to a spare card."
# Draft: e10-slow-tier-physics-audio-seat-DRAFT.md.
# Leg A (weighted particles, slow-tier-particles.py)
# finished PROVEN and Leg B (volumetric dust,
# slow-tier-dust.py) is a separate script. Leg D
# (path tracing exhibit) is NOT in this script and
# must not be inferred from a Leg C pass.
#
# QUESTION: can the 5700 XT run the AUDIO
# PROPAGATION math for far sound sources -- per-
# source impulse-response convolution (distance
# delay, distance + occlusion-wall attenuation,
# occlusion lowpass smearing) computed with torch
# FFT, the approach proven for this card in E5/E9 --
# at a slow-tier parameter-refresh cadence (5 Hz),
# while the audio MIX stays on the hot tier (CPU,
# latency-critical, NOT part of this claim), such
# that the propagated far-source audio matches a
# full-rate (60 Hz parameter refresh) CPU reference
# inside stated error gates, and can the feature-
# flag switch that routes that work to the card
# (ON) or home to the CPU (OFF) be PROVEN in both
# directions in one run, before anything is allowed
# to depend on it?
#
# SCOPE: the job proves the propagation-math
# envelope, not engine integration and not the mix.
# No engine is touched, no audio is played, nothing
# is integrated into Portal Squad or any other
# build. The mix (summing sources into the output
# stream at audio rate) is hot-tier CPU work by
# design and is explicitly OUT of the claim: this
# leg measures only whether the per-source
# propagation FILTERS (delay / gain / occlusion
# impulse responses and their convolution with a
# short footstep impulse signal) can be refreshed
# on the slow tier at 5 Hz without the audible
# parameters drifting outside the gates below.
#
# ROUTING SPLIT BY DISTANCE (part of the design,
# exercised and recorded, not an implementation
# detail): a source nearer than NEAR_SPLIT_M =
# 10.0 m (house choice) is NEAR: its propagation
# is latency-critical, stays on the hot tier
# (CPU) at full rate in BOTH flag directions, and
# is never routed to the card. A source at or
# beyond NEAR_SPLIT_M is FAR: its propagation
# parameters refresh at the slow-tier cadence and
# it routes to the 5700 XT when the seat is ON,
# or to the CPU fallback when the seat is OFF.
# Every scene below carries both kinds (except the
# all-near control), and the seat each group
# ACTUALLY ran on is recorded from the device of
# the tensors the work executed on, never from
# routing intent.
#
# THE PROPAGATION MODEL (stated here in full
# before measuring; this simplified model IS the
# system under test; constants are house choices
# unless labeled otherwise):
#   Sample rate SAMPLE_RATE = 16000 Hz. Each source
#   emits the same kind of short FOOTSTEP IMPULSE
#   signal: SIGNAL_LEN = 4096 samples (256 ms) --
#   a decaying tonal burst plus a seeded noise
#   component, generated per source from the scene
#   seed (identical signal on both seats and both
#   cadences). Per source, with distance d (m) and
#   occlusion wall count w (integer >= 0):
#     - delay: round(d / SPEED_OF_SOUND *
#       SAMPLE_RATE) samples, SPEED_OF_SOUND =
#       343.0 m/s (published value for air at
#       ~20 C).
#     - gain: 1 / (1 + d) * WALL_GAIN ** w, with
#       WALL_GAIN = 0.55 per wall (about -5.2 dB
#       per wall; house tuning).
#     - occlusion smearing: the impulse response
#       is the delayed delta convolved with a
#       one-sided exponential kernel of time
#       constant TAU0 + TAU_PER_WALL * w samples
#       (TAU0 = 24, TAU_PER_WALL = 40; house
#       tuning: more walls = longer smear = duller
#       sound), the kernel normalised to unit sum
#       so the stated gain is the gain, and the
#       response truncated to IR_LEN = 1024
#       samples.
#     - output: the source signal convolved with
#       its impulse response via torch FFT
#       (rfft / irfft, FFT_LEN = SIGNAL_LEN +
#       IR_LEN rounded up to 8192), truncated back
#       to SIGNAL_LEN samples.
#   Sources MOVE slowly: each far source has a
#   constant radial velocity in [-0.3, +0.3] m/s
#   (seeded; a walker drifting toward or away).
#   Its distance at time t is d0 + v * t, clamped
#   to stay >= NEAR_SPLIT_M for far sources (the
#   clamp is part of the model: a source that
#   reaches the split would be reclassified near
#   by the engine; here the scenes are seeded so
#   the clamp never engages inside T_SIM_S, and
#   the run records the minimum far distance seen
#   as evidence). Wall counts are constant per
#   source over the run (walls do not move).
#   The ONLY difference between the slow tier and
#   the reference is HOW OFTEN the parameters
#   (distance, hence delay / gain / smear) are
#   refreshed: slow tier every 0.2 s (5 Hz),
#   reference every 1/60 s. Between refreshes the
#   main side HOLDS the last propagated result
#   (zero-order hold -- the honest slow-tier
#   behaviour for a parameter-refresh seat; audio
#   waveforms are not interpolated).
#
# SCENES AND CADENCES (constants stated here,
# before measuring):
#   Simulated time per run: T_SIM_S = 2.0 s.
#   Slow tier: refresh DT_SLOW = 0.2 s (5 Hz),
#   SLOW_STEPS = 10 refreshes.
#   Full-rate reference: DT_REF = 1/60 s,
#   120 refreshes (REF_SUBSTEPS = 12 per slow
#   interval).
#   Scenes (far-source counts, the routed group):
#   16, 64, 256 simultaneous far sources, each
#   ALSO carrying NEAR_PER_SCENE = 4 near sources
#   (distance 2..9 m) that stay CPU in both
#   directions. Plus one CONTROL scene: 8 near
#   sources and ZERO far sources -- it stays CPU
#   in both directions by construction and is the
#   routing control (the distance-split half of
#   the switch proof, replacing Leg A/B's size
#   threshold: here the split is by distance, so
#   the control is a scene with nothing to route).
#   Far distances: uniform in [12, 60] m; far wall
#   counts: uniform integer in [0, 3]; near
#   distances uniform in [2, 9] m, near walls in
#   [0, 1]. Seed SCENE_SEED = 20261209 (same seed
#   on both seats and both cadences, so slow and
#   reference runs start from identical scenes).
#   REPEATS = 2 full repeats per scene per
#   direction; reported rates and errors are
#   medians across repeats.
#   Warmup: the first 2 slow refreshes and the
#   first slow-interval of reference refreshes in
#   each repeat are excluded from all timing
#   medians (error metrics are NOT warmed up --
#   they accumulate over every interval).
#
# ERROR METRICS (defined up front; computed over
# the FAR group only -- near sources run the
# identical full-rate CPU path in both the slow
# and reference trajectories, so their error is
# zero by construction and including them would
# dilute the measurement):
#   err_boundary_rel_rms: at each slow-refresh
#     boundary, slow propagated output vs reference
#     output at the same simulated time, RMS over
#     every far source and sample, divided by the
#     reference RMS (a relative RMS error).
#   err_hold_rel_rms: at each interval midpoint,
#     the HELD slow output (the propagation result
#     from the start of the interval, which is what
#     a listener's mix would still be using) vs the
#     reference output at that time, same relative
#     RMS definition (the error actually heard
#     mid-interval, worst-case phase).
#   corr_final: mean per-source waveform
#     correlation (Pearson, over samples) between
#     slow and reference outputs at the final
#     boundary, with the attempt-2 degenerate-case
#     handling stated in the ATTEMPT 2 section
#     below: a source whose outputs are BOTH
#     zero-variance (in this model: identically
#     zero on both sides, because its delay falls
#     outside the IR window -- see the diagnosis)
#     scores 1.0 when the two outputs agree
#     sample-for-sample (max abs difference
#     <= 1e-6) and 0.0 when they do not; a source
#     silent on exactly one side scores 0.0. No
#     source is excluded from the mean.
#   corr_final_legacy: the attempt-1 metric,
#     computed and recorded alongside corr_final
#     on every scene/repeat for comparability:
#     identical Pearson mean except that EVERY
#     zero-variance pair scored 0.0, including
#     pairs in perfect agreement. This is the
#     number that read 0.375 / 0.265625 /
#     0.234375 on attempt 1.
#   corr_final_live_mean: mean Pearson over only
#     the sources with non-zero variance on both
#     sides (diagnostic, not gated).
#   corr_degenerate_both_count /
#   corr_one_silent_count: per-repeat counts of
#     the degenerate cases above (diagnostics,
#     recorded, not gated).
#   corr_ref_self_final: the SAME correlation
#     function applied to the reference against
#     itself at the final boundary (diagnostic,
#     recorded, not gated): the reference is held
#     to the identical gate definition, and this
#     value is the evidence -- it must read 1.0,
#     and any future change to the metric changes
#     both numbers together because both come
#     from the one per_source_corr function.
#   delay_err_final_samples: at the final boundary,
#     the largest absolute difference, over far
#     sources, between the delay the slow tier
#     applied and the delay the reference applied
#     (both derived from the distances each used).
#   gain_err_final_db: same, for applied gain,
#     expressed as 20 * log10(gain_slow /
#     gain_ref), largest absolute value.
#
# CORRECTNESS GATES (stated in advance, applied
# before any timing is trusted; all numbers are
# reported as measured regardless of pass/fail;
# every gate value below is a HOUSE gate, stated
# here before measuring, not fitted after):
#   SANITY GATE: every output finite (no NaN or
#     infinite samples) and exactly SIGNAL_LEN
#     samples long, on both trajectories.
#   WAVEFORM GATE: err_boundary_rel_rms <= 0.30
#     AND err_hold_rel_rms <= 0.35.
#   CORRELATION GATE: corr_final >= 0.90 (the
#     attempt-2 definition above; the bar itself
#     is unchanged from attempt 1).
#   DELAY GATE: delay_err_final_samples <= 8
#     samples (0.5 ms at 16 kHz).
#   GAIN GATE: gain_err_final_db <= 1.5 dB.
#   A scene passes only if, in every repeat, the
#   sanity, waveform, correlation, delay, and gain
#   gates all pass, AND the routing held: the far
#   group actually ran on the mandated seat and
#   the near group actually ran on CPU. The
#   control scene passes only if its sanity gates
#   pass and every source actually ran on CPU.
#   Each repeat record carries a problems list,
#   empty ([]) on success, naming each failed gate
#   otherwise.
#
# ATTEMPT 2 -- CORRELATION GATE DIAGNOSIS AND FIX
# (added after attempt 1, job
# 20261209-201612-slow-tier-audio, exit 0, verdict
# NOT PROVEN on the correlation gate alone):
#   Attempt-1 facts: every far scene failed ONLY
#   the correlation gate, in both directions and
#   both repeats, with CPU and GPU numbers
#   identical: corr_final 0.375 (far16), 0.265625
#   (far64), 0.234375 (far256) vs the 0.90 bar --
#   while err_boundary_rel_rms was exactly 0.0
#   (CPU) / ~1.7e-07 (GPU), delay and gain errors
#   were exactly 0, and every other gate passed.
#   A boundary RMS of zero means the slow and
#   reference waveforms are sample-for-sample
#   IDENTICAL at the final boundary, so a true
#   Pearson correlation between them is 1.0; the
#   reported values were therefore a defect in
#   the metric, not in the card or the routing.
#   DIAGNOSIS (code evidence, in the child):
#   (1) The impulse response is built on an index
#       range of IR_LEN = 1024 samples and is
#       non-zero only where idx >= delay, with
#       delay = round(d / 343.0 * 16000). Any
#       source farther than 1023 * 343.0 / 16000
#       = ~21.9 m has delay >= 1024, so its kernel
#       is all-zero, its IR is identically zero,
#       and its propagated output is identically
#       zero -- on BOTH trajectories, because both
#       use the same stated model. Far distances
#       are uniform in [12, 60] m, so only the
#       fraction (21.9 - 12) / 48 = ~0.207 of far
#       sources are expected to produce any
#       waveform at all.
#   (2) The attempt-1 correlation code computed
#       Pearson per source and then applied
#       torch.where(denom > 0, numer / denom, 0):
#       a zero-variance pair (both outputs
#       identically zero -- perfect agreement)
#       has denom == 0 and was scored 0.0, the
#       worst possible value, instead of 1.0.
#   (3) The attempt-1 numbers are exactly the
#       live-source fractions this predicts:
#       0.375 = 6/16, 0.265625 = 17/64,
#       0.234375 = 60/256 -- an integer count of
#       sources over the scene size in every
#       scene, identical across seats and repeats
#       (the scenes are seeded), and converging
#       toward the ~0.207 expectation as the
#       source count grows. Every live source
#       scored ~1.0; every both-silent source
#       scored 0.0; the mean was the fraction.
#   THE FIX (metric only; the propagation model,
#   scenes, routing, flag mechanics, device gate,
#   and every other gate are unchanged): the
#   per-source correlation is now computed by one
#   function, per_source_corr, used for both the
#   slow-vs-reference number and the recorded
#   reference-vs-itself number, so the reference
#   is held to the identical gate. Pearson is
#   unchanged for sources with variance on both
#   sides. A both-zero-variance pair scores 1.0
#   if the outputs agree sample-for-sample (max
#   abs diff <= 1e-6) and 0.0 if they do not; a
#   source silent on exactly one side scores 0.0.
#   No source is dropped from the mean, and the
#   attempt-1 metric is still computed and
#   recorded per scene/repeat as
#   corr_final_legacy, so attempt-1 and attempt-2
#   numbers remain directly comparable.
#   FAIRNESS -- WHAT WOULD STILL FAIL THIS GATE:
#   the corrected gate keeps its full intent
#   (the slow-tier waveform must match the
#   reference waveform, per source). It fails,
#   by construction, if: a live source's slow
#   output is decorrelated from the reference
#   (wrong delay beyond the delay gate, wrong
#   smear, wrong signal, a dropped, duplicated,
#   or misrouted source, or wrong math on either
#   seat) -- with the mean taken over ALL far
#   sources, fully decorrelating about a tenth
#   of a scene's sources pulls the mean under
#   0.90; or a source is silent on one side and
#   live on the other (scores 0.0); or both sides
#   are flat but disagree (scores 0.0). The only
#   behaviour that changed is that perfect
#   agreement on a silent source is no longer
#   scored as total disagreement.
#   DISCLOSED MODEL LIMIT (not changed by this
#   fix, and not a slow-tier error): under the
#   stated model, a far source beyond ~21.9 m is
#   silent on BOTH trajectories because its
#   delay falls outside the 1024-sample IR
#   window. Both sides share the limit exactly,
#   the delay and gain gates still compare the
#   applied parameters for those sources, and
#   the per-repeat degenerate-source counts are
#   recorded so the size of the effect is never
#   hidden. Widening IR_LEN would change the
#   stated model and the timing envelope; that
#   is a separate decision, not part of this
#   metric fix.
#
# THE FEATURE FLAG (Cory's Inventions Lab Rule 2:
# every invention behind a feature flag with its
# fallback as the off state; off state = CPU):
#   FLAG PATH (exact, on the PC):
#     D:\YourProject\gpu-driver-research\windows\
#       gfx1010-test\slow-tier-flag.txt
#   The SAME flag file as Legs A and B: the
#   slow-tier seat is one invention with several
#   legs, and Cory's rule is one flag per
#   invention.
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
#   evidence, opened read-only, never written. If
#   the flag file CHANGES mid-run (full-content
#   SHA-256 before vs after differs), the verdict
#   is NOT PROVEN regardless of the scene results:
#   the switch state was not stable, so no proof
#   is claimed.
#
# PROVING BOTH DIRECTIONS IN ONE RUN, HONESTLY:
#   The envelope runs TWICE through the seat's
#   routing logic:
#   (A) LIVE direction: the flag exactly as found
#       on disk. Whatever it says is what the seat
#       must do: ON -> far groups on the 5700 XT;
#       OFF -> far groups on the CPU, with the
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
#   as E9 Stage 1 and Legs A/B did.
#
# ROUTING RULE (distance split, stated above):
#   NEAR_SPLIT_M = 10.0
#   A source routes to the GPU only when the seat
#   is ON AND its distance is >= NEAR_SPLIT_M.
#   Nearer sources route CPU even when the seat is
#   ON. The all-near control scene is run in both
#   directions and must route CPU in both -- that
#   is the split half of the switch proof.
#
# TIMING DISCIPLINE: warmup excluded (above);
# per-refresh times collected for every refresh
# and the median reported, across REPEATS = 2
# repeats; host-side overhead reported SEPARATELY
# from compute time: for GPU scenes, compute time
# is the CUDA-event kernel time and host overhead
# is the synchronised wall time minus event time,
# plus the measured scene setup (tensor creation +
# host-to-device transfer) reported as its own
# number; for CPU scenes, compute time is wall
# time and host overhead is the setup number only
# (stated as such). No speed claim is made beyond
# what is measured: the verdict reports refresh
# rates and error metrics, and claims nothing
# about the mix or a game's frame time.
#
# VERDICT CATEGORIES (stated here, before
# measuring, applied mechanically):
#   "PROVEN BOTH DIRECTIONS": both directions ran,
#     every scene passed every gate on the seat
#     that ran, the live direction's far groups ran
#     on the seat the real flag mandates, the
#     simulated direction's far groups ran on the
#     seat the simulated state mandates, near
#     groups ran CPU in both directions, the
#     control scene ran CPU in both directions,
#     AND the flag file was stable for the whole
#     run (flag_unchanged_by_run is true:
#     present-state and full-content SHA-256 match
#     between the child's initial read and its
#     post-directions re-read).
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
# SHIP / CATALOG: Leg C v1 ships NOTHING to
# site-packages (ship is None on every path). If
# and only if the verdict is PROVEN BOTH
# DIRECTIONS, RESULT_JSON carries a catalog_entry
# (a catalog CANDIDATE record of the envelope:
# scenes, refresh rates, error metrics, gates) for
# the project's library catalog; on any other
# verdict catalog_entry is None. Emitting the
# candidate copies no files anywhere.
#
# TIME BUDGET (honest bound, stated before the
# run): per direction, per repeat, the refresh
# count is (10 slow + 120 reference) = 130
# refreshes per scene, each refresh convolving at
# most 256 far + 4 near sources with an 8192-point
# FFT. Scene-steps total: 4 scenes x 2 repeats x
# 2 directions x 130 = 2080 refreshes, of which
# the heaviest (256-source) scene accounts for
# 2 x 2 x 130 = 520 refreshes. At a pessimistic
# 1 s per 256-source refresh (CPU seat, far above
# the expected ~0.01-0.05 s for a batched 8192-
# point FFT convolution) that scene alone bounds
# at ~520 s; the three smaller scenes add at most
# ~200 s at the same pessimistic rate. Worst-case
# total ~720 s, plus per-source impulse-response
# construction (a Python loop over at most 260
# sources per refresh, bounded by the same
# pessimistic rate). Child soft deadline 4800 s
# (> the bound, < the parent timeout), parent
# child timeout 6000 s, agent hard cap 7200 s:
# 4800 + parent overhead stays inside 6000, and
# 6000 leaves a 1200 s margin under the cap.
# Deadline checks run between scenes and repeats;
# a hit is WALLED, never a silent partial pass.
#
# House rules (mirroring slow-tier-dust.py / Leg B
# and slow-tier-particles.py / Leg A):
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
RUN_DIR = TEST_ROOT / ("run-slow-tier-audio-"
                       + time.strftime("%Y%m%d-%H%M%S"))

# The feature flag: exact path + convention are in
# the header. Read-only in this script, always.
# Same file as Legs A and B: one flag per
# invention, and the slow-tier seat is one
# invention.
FLAG_PATH = TEST_ROOT / "slow-tier-flag.txt"

CANDIDATE_VENVS = [
    BASE / "venv-rocm10",
    TEST_VENV,
    BASE / "igpu-test" / "venv-igpu",
]


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=slow-tier-audio "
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
# slow-tier-dust.py (Leg B). Clear ONLY on a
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
    log("  deliverables: NO ship -- Leg C v1 copies "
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
    silently. ship is None on every path (Leg C v1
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
            "leg": "C",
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
# slow_tier_audio_child.py -- child of
# slow-tier-audio.py (item E10, Leg C only).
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

# Routing split (stated in the parent header
# before measuring): a source at or beyond this
# distance is FAR and may cross to the GPU when
# the seat is on; nearer sources are NEAR and
# stay on the CPU hot tier in both directions.
NEAR_SPLIT_M = 10.0

# The propagation model (constants stated in the
# parent header before measuring; house tuning
# unless labeled otherwise).
SAMPLE_RATE = 16000
SIGNAL_LEN = 4096
IR_LEN = 1024
FFT_LEN = 8192
SPEED_OF_SOUND = 343.0
WALL_GAIN = 0.55
TAU0 = 24.0
TAU_PER_WALL = 40.0
SCENE_SEED = 20261209

DT_SLOW = 0.2
DT_REF = 1.0 / 60.0
T_SIM_S = 2.0
SLOW_STEPS = 10
REF_SUBSTEPS = 12
REPEATS = 2
WARMUP_SLOW_STEPS = 2

# House gates (stated in the parent header before
# measuring, not fitted after).
GATE_BOUNDARY_REL_RMS = 0.30
GATE_HOLD_REL_RMS = 0.35
GATE_CORR_MIN = 0.90
GATE_DELAY_SAMPLES = 8
GATE_GAIN_DB = 1.5

NEAR_PER_SCENE = 4
CONTROL_NEAR = 8
# Scenes are (label, far_count, near_count). The
# control scene has zero far sources: nothing to
# route, CPU in both directions by construction.
SCENES = [("control", 0, CONTROL_NEAR),
          ("far16", 16, NEAR_PER_SCENE),
          ("far64", 64, NEAR_PER_SCENE),
          ("far256", 256, NEAR_PER_SCENE)]


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=slow-tier-audio "
          "done=%d total=%d value=%s"
          % (done, total, value), flush=True)


def deadline_hit():
    return time.time() - T0 > SOFT_DEADLINE_S


def median(vals):
    if not vals:
        return None
    s = sorted(vals)
    return s[len(s) // 2]


def far_seat_for(seat_on):
    # The seat routing logic for the FAR group, the
    # ONLY place that seat is chosen: GPU only when
    # the seat is on. The NEAR group never routes:
    # it is CPU in both directions by design.
    return "gpu" if seat_on else "cpu"


def applied_params(distances, walls):
    # The stated propagation model (header):
    # delay from distance, gain from distance and
    # wall count. Returns (delays, gains) as CPU
    # lists so the delay / gain error gates compare
    # the parameters each trajectory APPLIED.
    delays = []
    gains = []
    for d, w in zip(distances, walls):
        delays.append(int(round(
            float(d) / SPEED_OF_SOUND * SAMPLE_RATE)))
        gains.append(
            (1.0 / (1.0 + float(d)))
            * (WALL_GAIN ** int(w)))
    return delays, gains


def per_source_corr(x, y):
    # Per-source Pearson correlation (over
    # samples) between two [N, SIGNAL_LEN] output
    # tensors, attempt-2 definition (full diagnosis
    # in the parent header): Pearson where both
    # sides have variance; a both-zero-variance
    # pair scores 1.0 when the outputs agree
    # sample-for-sample (max abs diff <= 1e-6) and
    # 0.0 when they do not; a source silent on
    # exactly one side scores 0.0. Symmetric in
    # (x, y) and used for BOTH the slow-vs-
    # reference gate number and the recorded
    # reference-vs-itself number, so the reference
    # is held to the identical gate. Also returns
    # the attempt-1 (legacy) mean, in which every
    # zero-variance pair scored 0.0, so attempt-1
    # values remain reproducible from attempt-2
    # records. No source is excluded from either
    # mean.
    # Local import: this helper is module-level,
    # so the import torch inside main() is not in
    # its scope (job 20261209-202425 crashed with
    # NameError on the first far scene). Importing
    # here, not at child top level, keeps stage
    # 2's handled torch-import failure intact.
    import torch
    xc = x - x.mean(dim=1, keepdim=True)
    yc = y - y.mean(dim=1, keepdim=True)
    vx = (xc * xc).sum(dim=1)
    vy = (yc * yc).sum(dim=1)
    denom = torch.sqrt(vx * vy)
    numer = (xc * yc).sum(dim=1)
    pearson = torch.where(
        denom > 0.0, numer / denom,
        torch.zeros_like(denom))
    legacy = pearson
    both_flat = (vx <= 0.0) & (vy <= 0.0)
    maxdiff = (x - y).abs().max(dim=1).values
    flat_score = torch.where(
        maxdiff <= 1e-6,
        torch.ones_like(pearson),
        torch.zeros_like(pearson))
    corrected = torch.where(
        denom > 0.0, pearson,
        torch.where(both_flat, flat_score,
                    torch.zeros_like(pearson)))
    live = denom > 0.0
    return {
        "mean": float(corrected.mean().item()),
        "legacy_mean": float(legacy.mean().item()),
        "live_mean": (float(
            pearson[live].mean().item())
            if bool(live.any()) else None),
        "n_sources": int(x.shape[0]),
        "n_both_flat": int(both_flat.sum().item()),
        "n_one_silent": int(
            ((vx <= 0.0) ^ (vy <= 0.0))
            .sum().item())}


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
    log("slow tier audio child env_dir=%s" % env_dir)
    log("run dir: %s" % run_dir)
    log("flag path (read-only): %s" % flag_path)
    state = {"env_dir": env_dir,
             "run_dir": str(run_dir),
             "flag_path": flag_path,
             "near_split_m": NEAR_SPLIT_M,
             "sample_rate": SAMPLE_RATE,
             "signal_len": SIGNAL_LEN,
             "ir_len": IR_LEN,
             "dt_slow": DT_SLOW,
             "dt_ref": DT_REF,
             "scenes": [s[0] for s in SCENES],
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

    # ---------- the propagation system -----------
    # One propagate function, used by BOTH cadences
    # and BOTH seats. The math is identical; only
    # the parameter refresh times and the device
    # change. All constants are the header
    # constants above.

    def make_scene(n_far, n_near):
        # Seeded on CPU so the identical scene is
        # built on either seat. Returns CPU tensors
        # and lists; callers move what they need.
        # Layout: far sources first, then near.
        g = torch.Generator(device="cpu")
        g.manual_seed(SCENE_SEED)
        n = n_far + n_near
        d0 = torch.empty(n, dtype=torch.float32)
        walls = torch.zeros(n, dtype=torch.int64)
        vel = torch.zeros(n, dtype=torch.float32)
        if n_far > 0:
            d0[:n_far] = torch.rand(
                n_far, generator=g) * 48.0 + 12.0
            walls[:n_far] = torch.randint(
                0, 4, (n_far,), generator=g)
            vel[:n_far] = torch.rand(
                n_far, generator=g) * 0.6 - 0.3
        if n_near > 0:
            d0[n_far:] = torch.rand(
                n_near, generator=g) * 7.0 + 2.0
            walls[n_far:] = torch.randint(
                0, 2, (n_near,), generator=g)
            # Near sources are refreshed at full
            # rate on the hot tier in both
            # trajectories, so their velocity never
            # enters the slow-tier error metrics;
            # they still move, for realism of the
            # setup cost.
            vel[n_far:] = torch.rand(
                n_near, generator=g) * 0.6 - 0.3
        # Footstep impulse signals: a decaying
        # tonal burst (per-source frequency from
        # the seed) plus a seeded decaying noise
        # component. Identical on both seats.
        t = torch.arange(
            SIGNAL_LEN, dtype=torch.float32) \
            / float(SAMPLE_RATE)
        freq = 140.0 + 120.0 * torch.rand(
            n, generator=g)
        phase = 6.2831853 * torch.rand(
            n, generator=g)
        env = torch.exp(-t * 28.0)
        tone = torch.sin(
            6.2831853 * freq.unsqueeze(1)
            * t.unsqueeze(0) + phase.unsqueeze(1))
        noise = torch.randn(
            n, SIGNAL_LEN, generator=g) \
            * torch.exp(-t * 40.0).unsqueeze(0)
        signals = (tone * env.unsqueeze(0)
                   + 0.35 * noise)
        return {"n_far": n_far, "n_near": n_near,
                "d0": d0, "walls": walls, "vel": vel,
                "signals": signals}

    def build_irs(distances, walls_list, device):
        # Impulse responses [N, IR_LEN] on device:
        # delayed delta convolved with a one-sided
        # exponential smear kernel (tau grows with
        # wall count), kernel normalised to unit
        # sum, scaled by the stated gain. Built with
        # a per-source Python loop (N <= 260);
        # delays / gains come from applied_params
        # so the gate values and the built IRs can
        # never disagree.
        delays, gains = applied_params(
            distances, walls_list)
        irs = torch.zeros(
            len(distances), IR_LEN,
            dtype=torch.float32, device=device)
        idx = torch.arange(
            IR_LEN, dtype=torch.float32,
            device=device)
        for i in range(len(distances)):
            tau = TAU0 + TAU_PER_WALL \
                * float(walls_list[i])
            rel = idx - float(delays[i])
            kern = torch.where(
                rel >= 0.0,
                torch.exp(-torch.clamp(rel, min=0.0)
                          / tau),
                torch.zeros_like(rel))
            s = float(kern.sum().item())
            if s > 0.0:
                kern = kern / s
            irs[i] = kern * float(gains[i])
        return irs, delays, gains

    def propagate(signals, distances, walls_list,
                  device):
        # FFT convolution (the E5/E9 approach):
        # per-source IR built at the given
        # parameters, convolved via rfft / irfft,
        # truncated to SIGNAL_LEN. Returns the
        # output tensor ON device (callers read its
        # device as the seat that actually ran),
        # plus the applied delays / gains.
        sig = signals.to(device)
        irs, delays, gains = build_irs(
            distances, walls_list, device)
        spec_s = torch.fft.rfft(sig, n=FFT_LEN)
        spec_h = torch.fft.rfft(irs, n=FFT_LEN)
        out = torch.fft.irfft(
            spec_s * spec_h, n=FFT_LEN)[:, :SIGNAL_LEN]
        return out, delays, gains

    def distances_at(scene, t, lo, hi):
        # Distance of sources in slice [lo, hi) at
        # time t. Far distances are clamped at the
        # split (part of the stated model); the
        # scenes are seeded so the clamp does not
        # engage for far sources inside T_SIM_S.
        d = scene["d0"][lo:hi] \
            + scene["vel"][lo:hi] * float(t)
        if lo == 0:
            d = torch.clamp(d, min=NEAR_SPLIT_M)
        return [float(x) for x in d.tolist()]

    def sanity_record(out_slow, out_ref):
        def one(o):
            return bool(
                o is not None
                and o.shape[1] == SIGNAL_LEN
                and bool(torch.isfinite(o).all()))
        return {"finite_and_length_ok": bool(
                    one(out_slow) and one(out_ref)),
                "signal_len": SIGNAL_LEN,
                "pass": bool(one(out_slow)
                             and one(out_ref))}

    def run_scene(seat_on, label, n_far, n_near):
        # Runs ONE scene (slow-refresh trajectory +
        # full-rate reference) with the far group on
        # the mandated seat and the near group on
        # CPU, REPEATS times. Seats actually ran are
        # recorded from the devices of the tensors
        # the work executed on.
        far_seat = far_seat_for(seat_on) \
            if n_far > 0 else "cpu"
        far_device = dev if far_seat == "gpu" \
            else torch.device("cpu")
        cpu = torch.device("cpu")
        rec = {"scene": label,
               "far_sources": n_far,
               "near_sources": n_near,
               "routed_far_seat": far_seat,
               "routed_near_seat": "cpu",
               "t_sim_s": T_SIM_S,
               "dt_slow": DT_SLOW,
               "dt_ref": DT_REF,
               "slow_refresh_steps": SLOW_STEPS,
               "ref_refresh_steps":
                   SLOW_STEPS * REF_SUBSTEPS,
               "repeats": REPEATS}
        rep_records = []
        for rep in range(REPEATS):
            if deadline_hit():
                rec["deadline_hit_in_repeat"] = rep
                rep_records.append(
                    {"repeat": rep,
                     "deadline_hit": True,
                     "problems": [
                         "soft deadline hit"]})
                break
            r = {"repeat": rep}
            scene = make_scene(n_far, n_near)
            walls_far = [int(x) for x in
                         scene["walls"][:n_far]
                         .tolist()]
            walls_near = [int(x) for x in
                          scene["walls"][n_far:]
                          .tolist()]
            sig_far = scene["signals"][:n_far]
            sig_near = scene["signals"][n_far:]
            t_setup0 = time.perf_counter()
            if n_far > 0:
                _ = sig_far.to(far_device)
                if far_seat == "gpu":
                    sync()
            r["host_setup_ms"] = (
                time.perf_counter() - t_setup0) * 1000.0
            min_far_dist = None
            # ---- slow trajectory (5 Hz refresh) --
            # Far group on the mandated seat, near
            # group full-rate CPU (its outputs are
            # not part of the error metrics; it is
            # run so the split is exercised, and its
            # seat is recorded).
            slow_bounds = []
            slow_wall = []
            slow_kernel = []
            # With zero far sources there is no far
            # work at all: the scene ran on CPU by
            # construction (the control proof).
            far_dev_seen = "cpu" if n_far == 0 \
                else None
            near_dev_seen = None
            hold0 = None
            if n_far > 0:
                # The propagation result in force at
                # t = 0, before the first refresh:
                # the zero-order-hold value for the
                # first interval. Untimed (setup).
                d_far0 = distances_at(
                    scene, 0.0, 0, n_far)
                hold0, _, _ = propagate(
                    sig_far, d_far0, walls_far,
                    far_device)
                hold0 = hold0.detach().cpu().clone()
            slow_delays = None
            slow_gains = None
            near_out = None
            for s in range(SLOW_STEPS):
                t_new = (s + 1) * DT_SLOW
                if n_far > 0:
                    d_far = distances_at(
                        scene, t_new, 0, n_far)
                    md = min(d_far)
                    min_far_dist = md \
                        if min_far_dist is None \
                        else min(min_far_dist, md)
                    if far_seat == "gpu":
                        ev_s = torch.cuda.Event(
                            enable_timing=True)
                        ev_e = torch.cuda.Event(
                            enable_timing=True)
                        w0 = time.perf_counter()
                        ev_s.record()
                        out_f, slow_delays, \
                            slow_gains = propagate(
                                sig_far, d_far,
                                walls_far, far_device)
                        ev_e.record()
                        ev_e.synchronize()
                        wall_ms = (
                            time.perf_counter()
                            - w0) * 1000.0
                        kern_ms = float(
                            ev_s.elapsed_time(ev_e))
                    else:
                        w0 = time.perf_counter()
                        out_f, slow_delays, \
                            slow_gains = propagate(
                                sig_far, d_far,
                                walls_far, far_device)
                        wall_ms = (
                            time.perf_counter()
                            - w0) * 1000.0
                        kern_ms = wall_ms
                    far_dev_seen = (
                        "gpu" if out_f.device.type
                        == "cuda" else "cpu")
                    if s >= WARMUP_SLOW_STEPS:
                        slow_wall.append(wall_ms)
                        slow_kernel.append(kern_ms)
                    slow_bounds.append(
                        out_f.detach().cpu().clone())
                # Near group: full-rate CPU refresh
                # happens inside the reference loop
                # below; here one refresh per slow
                # interval stands in for the hot
                # tier keeping it current, and its
                # seat is recorded.
                if n_near > 0:
                    d_near = distances_at(
                        scene, t_new, n_far,
                        n_far + n_near)
                    near_out, _, _ = propagate(
                        sig_near, d_near, walls_near,
                        cpu)
                    near_dev_seen = (
                        "gpu" if near_out.device.type
                        == "cuda" else "cpu")
                progress(
                    3, 6,
                    "scene-%s-rep-%d-slow-%d"
                    % (label, rep, s + 1))
            r["far_seat_actually_ran"] = far_dev_seen
            r["near_seat_actually_ran"] = \
                near_dev_seen
            r["min_far_distance_m"] = min_far_dist
            # ---- full-rate reference (60 Hz) ----
            # Identical math, parameters refreshed
            # every 1/60 s, on CPU (the reference is
            # the hot-side truth by definition).
            # Boundary errors accumulate at slow
            # boundaries; hold errors at interval
            # midpoints use the slow output from the
            # START of the interval (zero-order
            # hold, per the header).
            bnd_num = 0.0
            bnd_den = 0.0
            hold_num = 0.0
            hold_den = 0.0
            final_slow = None
            final_ref = None
            ref_delays = None
            ref_gains = None
            ref_wall = []
            ref_kernel = []
            if n_far > 0:
                for k in range(SLOW_STEPS):
                    held = slow_bounds[k - 1] \
                        if k >= 1 else hold0
                    for sub in range(REF_SUBSTEPS):
                        t_new = (k * REF_SUBSTEPS
                                 + sub + 1) * DT_REF
                        d_far = distances_at(
                            scene, t_new, 0, n_far)
                        w0 = time.perf_counter()
                        out_r, ref_delays, \
                            ref_gains = propagate(
                                sig_far, d_far,
                                walls_far, cpu)
                        wall_ms = (
                            time.perf_counter()
                            - w0) * 1000.0
                        if k >= 1:
                            ref_wall.append(wall_ms)
                            ref_kernel.append(wall_ms)
                        if sub == REF_SUBSTEPS // 2 - 1:
                            dd = held - out_r
                            hold_num += float(
                                (dd * dd).sum().item())
                            hold_den += float(
                                (out_r * out_r)
                                .sum().item())
                        if sub == REF_SUBSTEPS - 1:
                            bb = slow_bounds[k]
                            dd = bb - out_r
                            bnd_num += float(
                                (dd * dd).sum().item())
                            bnd_den += float(
                                (out_r * out_r)
                                .sum().item())
                            if k == SLOW_STEPS - 1:
                                final_slow = bb
                                final_ref = out_r
                    progress(
                        3, 6,
                        "scene-%s-rep-%d-ref-%d"
                        % (label, rep, k + 1))
                r["err_boundary_rel_rms"] = math.sqrt(
                    bnd_num / bnd_den) \
                    if bnd_den > 0.0 else None
                r["err_hold_rel_rms"] = math.sqrt(
                    hold_num / hold_den) \
                    if hold_den > 0.0 else None
                # Final-boundary per-source
                # correlation, attempt-2 definition
                # (per_source_corr; diagnosis in the
                # parent header). corr_final is the
                # corrected, gated number;
                # corr_final_legacy reproduces the
                # attempt-1 metric for comparison;
                # corr_ref_self_final applies the
                # SAME function to the reference
                # against itself (the reference held
                # to the identical gate).
                corr_rec = per_source_corr(
                    final_slow, final_ref)
                r["corr_final"] = corr_rec["mean"]
                r["corr_final_legacy"] = \
                    corr_rec["legacy_mean"]
                r["corr_final_live_mean"] = \
                    corr_rec["live_mean"]
                r["corr_degenerate_both_count"] = \
                    corr_rec["n_both_flat"]
                r["corr_one_silent_count"] = \
                    corr_rec["n_one_silent"]
                r["corr_ref_self_final"] = \
                    per_source_corr(
                        final_ref, final_ref)["mean"]
                r["delay_err_final_samples"] = max(
                    abs(int(a_) - int(b_))
                    for a_, b_ in zip(
                        slow_delays, ref_delays))
                r["gain_err_final_db"] = max(
                    abs(20.0 * math.log10(
                        float(a_) / float(b_)))
                    for a_, b_ in zip(
                        slow_gains, ref_gains))
                r["sanity"] = sanity_record(
                    final_slow, final_ref)
            else:
                # Control scene: no far sources, so
                # there is no slow-tier error to
                # measure. Sanity is checked on the
                # near (only) group, which ran CPU.
                r["err_boundary_rel_rms"] = None
                r["err_hold_rel_rms"] = None
                r["corr_final"] = None
                r["corr_final_legacy"] = None
                r["corr_final_live_mean"] = None
                r["corr_degenerate_both_count"] = None
                r["corr_one_silent_count"] = None
                r["corr_ref_self_final"] = None
                r["delay_err_final_samples"] = None
                r["gain_err_final_db"] = None
                r["sanity"] = sanity_record(
                    near_out, near_out)
                ref_kernel = []
            r["slow_refresh_wall_ms_median"] = \
                median(slow_wall)
            r["slow_refresh_kernel_ms_median"] = \
                median(slow_kernel)
            r["slow_host_overhead_ms_median"] = (
                (median(slow_wall) - median(slow_kernel))
                if (slow_wall and slow_kernel)
                else None)
            r["slow_refreshes_per_s"] = (
                1000.0 / median(slow_kernel)
                if slow_kernel and median(slow_kernel)
                else None)
            r["ref_refresh_kernel_ms_median"] = \
                median(ref_kernel)
            # ---- gates + problems list ----------
            problems = []
            if not r["sanity"]["pass"]:
                problems.append("sanity gate failed")
            if n_far > 0:
                if r["err_boundary_rel_rms"] is None \
                        or r["err_boundary_rel_rms"] \
                        > GATE_BOUNDARY_REL_RMS:
                    problems.append(
                        "waveform gate: boundary rel "
                        "RMS %s > %s"
                        % (r["err_boundary_rel_rms"],
                           GATE_BOUNDARY_REL_RMS))
                if r["err_hold_rel_rms"] is None \
                        or r["err_hold_rel_rms"] \
                        > GATE_HOLD_REL_RMS:
                    problems.append(
                        "waveform gate: hold rel RMS "
                        "%s > %s"
                        % (r["err_hold_rel_rms"],
                           GATE_HOLD_REL_RMS))
                if r["corr_final"] is None \
                        or r["corr_final"] \
                        < GATE_CORR_MIN:
                    problems.append(
                        "correlation gate: %s < %s"
                        % (r["corr_final"],
                           GATE_CORR_MIN))
                if r["delay_err_final_samples"] \
                        is None \
                        or r["delay_err_final_samples"] \
                        > GATE_DELAY_SAMPLES:
                    problems.append(
                        "delay gate: %s samples > %s"
                        % (r["delay_err_final_samples"],
                           GATE_DELAY_SAMPLES))
                if r["gain_err_final_db"] is None \
                        or r["gain_err_final_db"] \
                        > GATE_GAIN_DB:
                    problems.append(
                        "gain gate: %s dB > %s"
                        % (r["gain_err_final_db"],
                           GATE_GAIN_DB))
                if r["far_seat_actually_ran"] \
                        != far_seat:
                    problems.append(
                        "far group ran on %s, routed "
                        "to %s"
                        % (r["far_seat_actually_ran"],
                           far_seat))
            if n_near > 0 \
                    and r["near_seat_actually_ran"] \
                    != "cpu":
                problems.append(
                    "near group ran on %s, must be "
                    "cpu (hot tier)"
                    % r["near_seat_actually_ran"])
            gates = {
                "sanity_pass": bool(
                    r["sanity"]["pass"]),
                "waveform_pass": bool(
                    n_far == 0 or (
                        r["err_boundary_rel_rms"]
                        is not None
                        and r["err_boundary_rel_rms"]
                        <= GATE_BOUNDARY_REL_RMS
                        and r["err_hold_rel_rms"]
                        is not None
                        and r["err_hold_rel_rms"]
                        <= GATE_HOLD_REL_RMS)),
                "correlation_pass": bool(
                    n_far == 0 or (
                        r["corr_final"] is not None
                        and r["corr_final"]
                        >= GATE_CORR_MIN)),
                "delay_pass": bool(
                    n_far == 0 or (
                        r["delay_err_final_samples"]
                        is not None
                        and r["delay_err_final_samples"]
                        <= GATE_DELAY_SAMPLES)),
                "gain_pass": bool(
                    n_far == 0 or (
                        r["gain_err_final_db"]
                        is not None
                        and r["gain_err_final_db"]
                        <= GATE_GAIN_DB)),
                "routing_pass": bool(
                    not any(p.startswith(
                        ("far group", "near group"))
                        for p in problems))}
            gates["pass"] = bool(
                gates["sanity_pass"]
                and gates["waveform_pass"]
                and gates["correlation_pass"]
                and gates["delay_pass"]
                and gates["gain_pass"]
                and gates["routing_pass"])
            if not gates["pass"] and not problems:
                problems.append(
                    "gate failure (see gates record)")
            r["gates"] = gates
            r["problems"] = problems
            rep_records.append(r)
            log("    scene %s seat(far)=%s rep=%d: "
                "slow refresh kernel %s ms "
                "(%s refreshes/s), boundary rel RMS "
                "%s, hold rel RMS %s, corr %s "
                "(legacy %s, ref-self %s, both-flat "
                "%s, one-silent %s), delay "
                "err %s samples, gain err %s dB -> "
                "gates %s"
                % (label, r["far_seat_actually_ran"],
                   rep,
                   ("%.3f"
                    % r["slow_refresh_kernel_ms_median"])
                   if r["slow_refresh_kernel_ms_median"]
                   is not None else "None",
                   ("%.1f" % r["slow_refreshes_per_s"])
                   if r["slow_refreshes_per_s"]
                   is not None else "None",
                   ("%.4f" % r["err_boundary_rel_rms"])
                   if r["err_boundary_rel_rms"]
                   is not None else "None",
                   ("%.4f" % r["err_hold_rel_rms"])
                   if r["err_hold_rel_rms"]
                   is not None else "None",
                   ("%.4f" % r["corr_final"])
                   if r["corr_final"] is not None
                   else "None",
                   ("%.4f" % r["corr_final_legacy"])
                   if r.get("corr_final_legacy")
                   is not None else "None",
                   ("%.4f" % r["corr_ref_self_final"])
                   if r.get("corr_ref_self_final")
                   is not None else "None",
                   r.get("corr_degenerate_both_count"),
                   r.get("corr_one_silent_count"),
                   r["delay_err_final_samples"],
                   ("%.3f" % r["gain_err_final_db"])
                   if r["gain_err_final_db"]
                   is not None else "None",
                   "PASS" if gates["pass"]
                   else "FAIL"))
            if far_seat == "gpu":
                sync()
        rec["repeat_records"] = rep_records
        full = [r for r in rep_records
                if not r.get("deadline_hit")]
        rec["all_repeats_completed"] = bool(
            len(full) == REPEATS)
        if full:
            rec["err_boundary_rel_rms_median"] = \
                median([r["err_boundary_rel_rms"]
                        for r in full
                        if r["err_boundary_rel_rms"]
                        is not None]) \
                if n_far > 0 else None
            rec["err_hold_rel_rms_median"] = median(
                [r["err_hold_rel_rms"] for r in full
                 if r["err_hold_rel_rms"] is not None]) \
                if n_far > 0 else None
            rec["corr_final_median"] = median(
                [r["corr_final"] for r in full
                 if r["corr_final"] is not None]) \
                if n_far > 0 else None
            rec["corr_final_legacy_median"] = median(
                [r["corr_final_legacy"] for r in full
                 if r.get("corr_final_legacy")
                 is not None]) \
                if n_far > 0 else None
            rec["slow_refresh_kernel_ms_median"] = \
                median([r["slow_refresh_kernel_ms_median"]
                        for r in full
                        if r["slow_refresh_kernel_ms_median"]
                        is not None])
            rec["slow_refreshes_per_s_median"] = \
                median([r["slow_refreshes_per_s"]
                        for r in full
                        if r["slow_refreshes_per_s"]
                        is not None])
            rec["host_setup_ms_median"] = median(
                [r["host_setup_ms"] for r in full])
            rec["slow_host_overhead_ms_median"] = \
                median([r["slow_host_overhead_ms_median"]
                        for r in full
                        if r["slow_host_overhead_ms_median"]
                        is not None])
            rec["far_seat_actually_ran"] = \
                full[0]["far_seat_actually_ran"]
            rec["near_seat_actually_ran"] = \
                full[0]["near_seat_actually_ran"]
            rec["gates_pass_all_repeats"] = bool(
                all(r["gates"]["pass"] for r in full))
            rec["problems"] = [
                p for r in full for p in r["problems"]]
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
        for (slabel, n_far, n_near) in SCENES:
            if deadline_hit():
                d["deadline_hit_before_scene"] = slabel
                break
            log("    scene %s: %d far routed to %s, "
                "%d near on cpu"
                % (slabel, n_far,
                   far_seat_for(seat_on)
                   if n_far > 0 else "cpu", n_near))
            scenes[slabel] = run_scene(
                seat_on, slabel, n_far, n_near)
            state["directions"][label] = dict(d)
            state["directions"][label]["scenes"] = \
                scenes
            save()
        d["scenes"] = scenes
        ctrl = scenes.get("control") or {}
        d["control_mandated_seat"] = "cpu"
        d["control_far_actually_ran"] = ctrl.get(
            "far_seat_actually_ran")
        d["control_near_actually_ran"] = ctrl.get(
            "near_seat_actually_ran")
        return d

    def direction_ok(d):
        # Mechanical check of one direction against
        # the header's proof conditions. Returns a
        # problems list ([] when the direction is
        # clean).
        problems = []
        if d.get("deadline_hit_before_scene"):
            problems.append(
                "soft deadline hit before scene %s"
                % d["deadline_hit_before_scene"])
            return problems
        scenes = d.get("scenes") or {}
        seat_on = (d.get("flag_state_in_force")
                   == "on")
        for (slabel, n_far, n_near) in SCENES:
            rec = scenes.get(slabel)
            if rec is None:
                problems.append(
                    "scene %s missing" % slabel)
                continue
            if rec.get("deadline_hit_in_repeat") \
                    is not None:
                problems.append(
                    "scene %s hit the soft deadline "
                    "in repeat %s"
                    % (slabel,
                       rec["deadline_hit_in_repeat"]))
            if not rec.get("all_repeats_completed"):
                problems.append(
                    "scene %s did not complete all "
                    "repeats" % slabel)
            mandated_far = far_seat_for(seat_on) \
                if n_far > 0 else "cpu"
            if rec.get("far_seat_actually_ran") \
                    != mandated_far:
                problems.append(
                    "scene %s far group ran on %s, "
                    "mandated %s"
                    % (slabel,
                       rec.get("far_seat_actually_ran"),
                       mandated_far))
            if rec.get("near_seat_actually_ran") \
                    != "cpu":
                problems.append(
                    "scene %s near group ran on %s, "
                    "must be cpu"
                    % (slabel,
                       rec.get("near_seat_actually_ran")))
            if not rec.get("gates_pass_all_repeats"):
                bad = []
                for r in rec.get("repeat_records") \
                        or []:
                    for p in r.get("problems") or []:
                        bad.append(
                            "repeat %s %s"
                            % (r.get("repeat"), p))
                problems.append(
                    "scene %s correctness gates "
                    "failed (%s)"
                    % (slabel, "; ".join(bad)
                       if bad else "see records"))
        if d.get("control_far_actually_ran") \
                not in (None, "cpu"):
            problems.append(
                "control scene far seat is %s, must "
                "be cpu (no far sources to route)"
                % d.get("control_far_actually_ran"))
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
            for (slabel, n_far, n_near) in SCENES:
                rec = (dd.get("scenes") or {}).get(
                    slabel) or {}
                env_scenes["%s_%s" % (key, slabel)] = {
                    "far_sources": n_far,
                    "near_sources": n_near,
                    "far_seat": rec.get(
                        "far_seat_actually_ran"),
                    "near_seat": rec.get(
                        "near_seat_actually_ran"),
                    "slow_refreshes_per_s_median":
                        rec.get(
                        "slow_refreshes_per_s_median"),
                    "err_boundary_rel_rms_median":
                        rec.get(
                        "err_boundary_rel_rms_median"),
                    "err_hold_rel_rms_median":
                        rec.get(
                            "err_hold_rel_rms_median"),
                    "corr_final_median": rec.get(
                        "corr_final_median"),
                    "corr_final_legacy_median":
                        rec.get(
                        "corr_final_legacy_median")}
        state["catalog_entry"] = {
            "item": "E10", "leg": "C",
            "kind": ("slow-tier audio propagation "
                     "seat (catalog candidate; "
                     "nothing shipped; the audio "
                     "mix is not part of the claim)"),
            "device": state.get("device"),
            "near_split_m": NEAR_SPLIT_M,
            "sample_rate": SAMPLE_RATE,
            "signal_len": SIGNAL_LEN,
            "ir_len": IR_LEN,
            "dt_slow": DT_SLOW, "dt_ref": DT_REF,
            "gates": {
                "boundary_rel_rms":
                    GATE_BOUNDARY_REL_RMS,
                "hold_rel_rms": GATE_HOLD_REL_RMS,
                "corr_min": GATE_CORR_MIN,
                "delay_samples": GATE_DELAY_SAMPLES,
                "gain_db": GATE_GAIN_DB},
            "envelope": env_scenes}
        state["verdict"] = (
            "PROVEN BOTH DIRECTIONS: flag as found "
            "was %s; every scene passed the sanity, "
            "waveform, correlation, delay, gain, "
            "and routing gates in both directions; "
            "live far groups on %s, simulated far "
            "groups on %s; near groups and the "
            "all-near control ran CPU in both "
            "directions (distance split at %.1f m); "
            "flag unchanged by the run; per-scene "
            "refresh rates and error metrics are "
            "in the direction records"
            % (flag_rec["state"],
               live["scenes"]["far256"].get(
                   "far_seat_actually_ran"),
               sim["scenes"]["far256"].get(
                   "far_seat_actually_ran"),
               NEAR_SPLIT_M))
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
    log("=== SLOW-TIER AUDIO LEG C: RX 5700 XT "
        "(gfx1010) -- item E10, off-label ===")
    log("  Question: can the 5700 XT refresh the "
        "audio propagation math (FFT impulse-"
        "response convolution: distance delay, "
        "distance + wall gain, occlusion smear) for "
        "FAR sources at the slow-tier 5 Hz cadence "
        "inside stated error gates vs a 60 Hz CPU "
        "reference, while NEAR sources and the mix "
        "stay on the CPU hot tier, and does the "
        "feature-flag switch work in both "
        "directions? The flag file is checked BEFORE "
        "any GPU work; the envelope runs twice "
        "through the seat routing -- once with the "
        "flag as found (live), once with the "
        "opposite state forced in-process only "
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
                     "leg": "C",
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
        emit_result({"item": "E10", "leg": "C",
                     "status": "blocked",
                     "verdict": verdict,
                     "flag_path": str(FLAG_PATH),
                     "flag_as_found": flag_rec,
                     "gpu_state_start": GPU_STATE_START,
                     "gpu_state_end": gpu_end})
        return 0

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    child_path = RUN_DIR / "slow_tier_audio_child.py"
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    out_path = RUN_DIR / "slow-tier-audio-results.json"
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
        emit_result({"item": "E10", "leg": "C",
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
            for slabel, rec in (d.get("scenes")
                                or {}).items():
                log("    scene %s: far seat %s, near "
                    "seat %s; slow refreshes/s "
                    "(median) %s; boundary rel RMS "
                    "%s; hold rel RMS %s; corr %s "
                    "(legacy %s); "
                    "gates pass all repeats: %s"
                    % (slabel,
                       rec.get("far_seat_actually_ran"),
                       rec.get("near_seat_actually_ran"),
                       rec.get(
                           "slow_refreshes_per_s_median"),
                       rec.get(
                           "err_boundary_rel_rms_median"),
                       rec.get("err_hold_rel_rms_median"),
                       rec.get("corr_final_median"),
                       rec.get(
                           "corr_final_legacy_median"),
                       rec.get(
                           "gates_pass_all_repeats")))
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
    summary = {"item": "E10", "leg": "C",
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
               "near_split_m": (state or {}).get(
                   "near_split_m"),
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
    log("=== SLOW-TIER AUDIO LEG C DONE "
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
                "item": "E10", "leg": "C",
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
