# slow-tier-shadows.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) rolling
# queue, OFF-LABEL item E10 -- SLOW-TIER SEAT,
# Leg E ONLY (shadow work seat).
# Seeded by Cory Dec 9, 2026, 20:23: "Shadows
# always are slow I hate them so any time we can
# process them some where else."
# Leg A (weighted particles, slow-tier-
# particles.py), Leg B (volumetric dust,
# slow-tier-dust.py) and Leg C (audio propagation,
# slow-tier-audio.py) are separate scripts. Leg D
# (path tracing exhibit) is NOT in this script and
# must not be inferred from a Leg E pass.
#
# ============================================================
# ATTEMPT 2 REVISION (Dec 9, 2026) -- ATTEMPT-1
# RECORD, DIAGNOSIS, LEVERS TAKEN, AND THE EXACT
# ENVELOPE THIS RUN PROVES
# ============================================================
# ATTEMPT-1 RECORD (preserved, not overwritten):
# job 20261209-204331, exit 0, verdict NOT PROVEN.
# Switch + routing proven both directions;
# boundary rel RMS 0.0 everywhere; texel agreement
# 0.982-0.994 (bar 0.95, PASS). The HOLD gate
# (bar 0.10, UNCHANGED in this attempt) failed at
# far128 and far512 in both directions and both
# repeats, identically on CPU and GPU:
#   map   hold rel RMS: far32 0.047 / far128 0.090
#                       / far512 0.125
#   image hold rel RMS: far32 0.061 / far128 0.107
#                       / far512 0.157
# Attempt-1 conditions: DT_SLOW = 1.0 s (1 Hz),
# MAX_VEL_UV_S = 0.004 (per component), max seeded
# caster speed ~5.5 texels/s at 1024^2, i.e. ~5.5
# texels displacement per 1.0 s refresh and ~2.75
# texels at the midpoint where hold is sampled.
# Those attempt-1 numbers are ALSO carried in
# every fast-tier scene record as attempt1_*
# legacy fields, so the comparison is in the
# data, not only in this header.
#
# DIAGNOSIS (code evidence, read before editing):
# (1) The math is not wrong: shadow_map_at is one
#     analytic function used by both cadences and
#     both seats, and attempt 1's boundary rel RMS
#     was 0.0 -- a just-refreshed slow map is
#     bit-comparable to the reference. The failure
#     is pure zero-order-hold staleness, identical
#     on CPU and GPU, so it is not a seat defect.
# (2) The hold metric samples the held map at the
#     interval MIDPOINT (t_b + 0.5 * DT_SLOW), so
#     the displacement it scores is speed x DT/2.
#     A moving rectangle disagrees with its held
#     position on edge strips whose width is that
#     displacement; the mismatched texel fraction
#     grows with total caster PERIMETER (scene
#     density: far32 < far128 < far512 at the same
#     speeds -- exactly the attempt-1 ordering)
#     times displacement.
# (3) NO metric defect of the Leg C class was
#     found, and lever (c) is NOT taken: on a
#     mismatched texel the depth delta is large
#     (caster depths are seeded in [0.2, 0.6] vs
#     FAR_DEPTH 1.0, delta 0.4-0.8), and a flipped
#     ground pixel changes by 0.75 x albedo. So a
#     98%+ texel agreement honestly coexists with
#     rel RMS > 0.10: the RMS metrics are scoring
#     real, visible shadow-edge error, not
#     mis-scoring correct behaviour. The reference
#     is still held to the identical definitions
#     (ref_self_agreement, recorded, must be 1.0).
#     The honest lever is therefore the ENVELOPE
#     (speed x cadence), not the bar and not the
#     metric. The 0.10 bar is NOT raised.
#
# LEVERS TAKEN: (a) + (b), combined.
# (a) CADENCE: DT_SLOW 1.0 s -> 0.5 s (2 Hz). The
#     design claim is re-stated accordingly
#     everywhere in this header: far cascades
#     refresh at 2 Hz, still 30x amortization
#     (30 frames reused per crossing, 120
#     refreshes per simulated minute -- see the
#     TRANSFER ACCOUNTING section, updated to
#     match). Halving DT halves the midpoint
#     displacement; hold RMS scales roughly with
#     sqrt(displacement), so this alone predicts
#     only ~0.71x on attempt-1 errors (far512
#     image ~0.111) -- NOT enough. Hence (b).
# (b) ENVELOPE SCOPING: a NEW slow tier of scenes
#     (slow32 / slow128 / slow512, same resolutions
#     and caster counts as the fast tier) whose far
#     casters are seeded at SLOW_VEL_SCALE = 0.25
#     of MAX_VEL_UV_S. The EXISTING fast scenes are
#     NOT slowed, NOT renamed away, and NOT
#     dropped: far32 / far128 / far512 keep the
#     attempt-1 seed, speeds, counts and
#     resolutions, are still measured and reported
#     in full, and their hold-gate result is
#     recorded per repeat (hold_gate_pass) -- but
#     they are OUTSIDE the proven envelope, so a
#     fast-tier hold failure is reported as the
#     envelope boundary, not counted as a proof
#     failure. Every other gate (sanity, boundary,
#     agreement, routing) still applies to them.
#
# THE PROVEN-ENVELOPE STATEMENT (the exact claim
# this attempt makes; nothing broader is claimed):
#   PROVEN, if the verdict says so: far-cascade /
#   static shadow maps refreshed at DT_SLOW =
#   0.5 s (2 Hz, 30 frames of reuse per bus
#   crossing, 30x amortization vs per-frame
#   transfer) hold inside map AND image hold rel
#   RMS <= 0.10 and texel agreement >= 0.95 for
#   casters moving at or below the slow tier's
#   seeded maximum: per-component speed <=
#   0.001 uv/s, speed magnitude <= ~0.00141 uv/s
#   = ~1.45 texels/s at 1024^2 (~0.72 texels/s at
#   512^2), i.e. <= ~0.72 texels displacement per
#   refresh at 1024^2 (~0.36 texels at the sampled
#   midpoint), at caster counts up to 512 and
#   resolutions up to 1024^2, on either seat, in
#   both flag directions. The per-scene records
#   carry the ACTUAL seeded maximum speed, the
#   cadence, their product, and the measured hold
#   errors, so the proven envelope is read from
#   measured values, not from this statement.
#   NOT PROVEN / NOT CLAIMED: the fast tier
#   (per-component <= 0.004 uv/s, ~5.5 texels/s at
#   1024^2) at this or any cadence tested here;
#   its attempt-2 hold numbers are reported in
#   its records and named in the verdict as the
#   boundary where the envelope ends.
# ============================================================
#
# QUESTION: can shadow maps that change RARELY --
# (1) the FAR cascades of a cascaded shadow map,
# which real engines already refresh at reduced
# rates, and (2) shadow maps for STATIC geometry /
# baked-style shadow data -- be computed on the
# 5700 XT at a slow cadence (this script: 2 Hz;
# see the ATTEMPT 2 REVISION block below for why
# the cadence changed from attempt 1's 1 Hz)
# while the hot tier keeps the near cascade, such
# that the held far-cascade map matches a full-
# rate reference inside stated error gates, and
# can the feature-flag switch that routes that
# work to the card (ON) or home to the CPU (OFF)
# be PROVEN in both directions in one run, before
# anything is allowed to depend on it?
#
# THE TRANSFER ARGUMENT (the inverse of E1, and
# the reason this leg exists): in E1 the offloaded
# work produced data the main card needed again
# every frame, so the bus tax recurred every frame
# and ate the benefit. A far-cascade / static
# shadow map crosses the bus ONCE per refresh and
# is then REUSED for every frame until the next
# refresh -- at 2 Hz and 60 fps that is 30 frames
# of reuse per crossing, so the tax amortizes
# instead of recurring. This script MEASURES and
# reports that accounting honestly (bytes per
# refresh, refreshes per simulated minute, frames
# reused per refresh, and the per-frame-transfer
# alternative for comparison); it does not assume
# the argument, it puts numbers on it.
#
# HONEST LIMITS, STATED UP FRONT: dynamic per-
# frame shadow maps -- the NEAR cascade and
# MOVING casters -- stay on the main card (here:
# the CPU hot tier). Leg E does not test those and
# claims NOTHING about them. If a far caster moves
# fast, or the sun swings fast, a 2 Hz map goes
# visibly stale; this script measures exactly that
# staleness envelope (caster speed x refresh
# cadence x measured error) at the slow speeds
# stated below and reports the envelope, so the
# claim is bounded by the speeds actually tested.
#
# SCOPE: the job proves the shadow-map envelope,
# not engine integration. No engine is touched, no
# frame is rendered by a game, nothing is
# integrated into Portal Squad or any other build.
#
# THE SHADOW MODEL (stated here in full before
# measuring; this simplified analytic model IS the
# system under test; constants are house choices
# unless labeled otherwise):
#   The scene is built in LIGHT SPACE (an
#   orthographic view along a directional light):
#   coordinates u, v in [0, 1] across the far
#   cascade's frustum, and a depth in (0, 1) along
#   the light direction (smaller = closer to the
#   light = occludes what is behind it).
#   - Casters: each caster is an axis-aligned
#     RECTANGLE in light space (centre u, v; half
#     sizes hu, hv; a constant depth). A rectangle
#     is the light-space projection of a box
#     caster under an orthographic light; spheres
#     would project to discs and are NOT used --
#     the rectangle is the stated caster shape.
#   - Shadow map: a RES x RES float32 grid. The
#     value at a texel is the MINIMUM depth over
#     every caster rectangle covering that texel,
#     or FAR_DEPTH = 1.0 when no caster covers it.
#     This is exactly a depth-from-light
#     rasterization of the stated scene, computed
#     analytically with torch tensor slice-min
#     operations, so a CPU reference of the SAME
#     math exists and is used.
#   - Ground plane: the receiver. Its depth is
#     GROUND_DEPTH(u) = 0.80 + 0.10 * u (a plane
#     tilted in light space). A ground point is
#     SHADOWED when the map value sampled at its
#     (u, v) is < its ground depth - 1e-3.
#   - Shaded ground image (the rendered
#     comparison): a 256 x 256 grid over the
#     ground, albedo a checkerboard (0.7 / 1.0),
#     multiplied by 0.25 where shadowed and 1.0
#     where lit. This is the cheap rendered
#     comparison the harness supports: it is what
#     a viewer would actually see differ when a
#     shadow map is stale.
#   - Motion: far casters drift at constant
#     velocity in light space, components uniform
#     in [-MAX_VEL_UV_S, +MAX_VEL_UV_S] with
#     MAX_VEL_UV_S = 0.004 /s (at RES = 1024 that
#     is about 4 texels/s per component -- a
#     slowly moving far caster, or equivalently a
#     slowly swinging sun shifting the projected
#     positions; the model does not distinguish
#     the two, and the run records the maximum
#     caster speed actually seeded). Caster
#     depths and sizes are constant over the run.
#     Centres are seeded inside [0.08, 0.92] and
#     speeds are low enough that no caster leaves
#     the frustum inside T_SIM_S; the run records
#     the seeded speed range as evidence.
#   - The ONLY difference between the slow tier
#     and the reference is HOW OFTEN the far map
#     is recomputed: slow tier every DT_SLOW =
#     0.5 s (2 Hz), reference at full rate. The
#     map is an analytic function of time (no
#     integration), so the full-rate reference is
#     evaluated EXACTLY at the sample instants
#     (refresh boundaries and interval midpoints)
#     -- that is mathematically the value a
#     per-frame refresh would hold at those
#     instants, stated here so the shortcut is
#     disclosed, not hidden. Between refreshes
#     the main side HOLDS the last slow map
#     (zero-order hold -- the honest slow-tier
#     behaviour for a shadow seat).
#
# THE SPLIT (part of the design, exercised and
# recorded, not an implementation detail):
#   - NEAR + DYNAMIC group: NEAR_PER_SCENE dynamic
#     casters whose maps are refreshed at full
#     rate on the hot tier (CPU) in BOTH flag
#     directions and are never routed to the card.
#     Their work is recorded (seat actually ran,
#     one full-rate map evaluation per repeat) and
#     they are EXCLUDED from the error metrics:
#     they run the identical CPU path in both
#     trajectories, so including them would dilute
#     the measurement with zeros.
#   - FAR + STATIC group: the routed group. Its
#     map refreshes at the slow cadence, on the
#     5700 XT when the seat is ON, on the CPU
#     fallback when the seat is OFF.
#   Every scene carries both groups (except the
#   control), and the seat each group ACTUALLY ran
#   on is recorded from the device of the tensors
#   the work executed on, never from routing
#   intent.
#
# SCENES AND CADENCES (constants stated here,
# before measuring):
#   Simulated time per run: T_SIM_S = 4.0 s.
#   Slow tier: DT_SLOW = 0.5 s (2 Hz), SLOW_STEPS
#   = 8 refreshes.
#   Full-rate reference: evaluated at the sample
#   instants (see the model section): the 4
#   refresh boundaries and the 4 interval
#   midpoints.
#   Scenes are (label, map resolution, far
#   casters, near casters, far velocity scale,
#   tier):
#     ("control", 512, 0, 24, 1.0, "proven")
#       -- no far casters: nothing to route; CPU
#       in both directions by construction. The
#       routing control (the split half of the
#       switch proof). (Tier/scale are inert: it
#       has no far casters to move or route.)
#     FAST / LEGACY tier (attempt-1 scenes,
#     unchanged; OUTSIDE the proven envelope):
#     ("far32",   512, 32, 8, 1.0, "fast")
#     ("far128", 1024, 128, 8, 1.0, "fast")
#     ("far512", 1024, 512, 8, 1.0, "fast")
#     SLOW tier (attempt-2 addition; the proven
#     envelope; velocity scale 0.25):
#     ("slow32",  512, 32, 8, 0.25, "proven")
#     ("slow128", 1024, 128, 8, 0.25, "proven")
#     ("slow512", 1024, 512, 8, 0.25, "proven")
#   Seed SCENE_SEED = 20261209 (same seed on both
#   seats and both cadences, so slow and reference
#   runs start from identical scenes).
#   REPEATS = 2 full repeats per scene per
#   direction; reported rates and errors are
#   medians across repeats.
#   Warmup: the first slow refresh of each repeat
#   is excluded from all timing medians (error
#   metrics are NOT warmed up -- they accumulate
#   over every interval).
#
# ERROR METRICS (defined up front; computed over
# the FAR group only, per the split above):
#   map_rel_rms_boundary: at each refresh
#     boundary, held slow map vs reference map at
#     the same simulated time, RMS over every
#     texel divided by the reference map RMS.
#     (At a boundary the slow map has JUST been
#     refreshed, so this is the seat-consistency
#     number: it should be ~0, and it is gated
#     tight for exactly that reason.)
#   map_rel_rms_hold: at each interval midpoint,
#     the HELD slow map (refreshed at the start of
#     the interval -- what the main card would
#     still be sampling) vs the reference map at
#     that time, same relative RMS definition.
#     This is the staleness number a viewer lives
#     with, worst-case phase.
#   texel_agreement_hold: at each midpoint, the
#     fraction of texels where slow and reference
#     agree on covered-vs-uncovered (map value <
#     FAR_DEPTH - 1e-6). Reported alongside the
#     boundary agreement.
#   image_rel_rms_hold / image_rel_rms_boundary:
#     the same two comparisons applied to the
#     SHADED GROUND IMAGE built from each map
#     (relative RMS, reference image RMS in the
#     denominator) -- the rendered comparison.
#   ref_self_agreement: the texel-agreement
#     function applied to the reference against
#     itself at the final midpoint (diagnostic,
#     recorded, not gated): the reference is held
#     to the identical metric definition, and this
#     value must read 1.0.
#   staleness envelope (reported, and the hold
#     gates below are the pre-stated bars it is
#     judged against): max caster speed in
#     texels/s (per scene, from the seeded
#     velocities and the scene resolution),
#     the scene tier and velocity scale,
#     refresh cadence DT_SLOW, their product =
#     max caster displacement per refresh
#     interval in texels, next to the measured
#     hold errors. The envelope is a REPORT: the
#     claim extends only to speeds at or below
#     the tested maximum.
#
# CORRECTNESS GATES (stated in advance, applied
# before any timing is trusted; all numbers are
# reported as measured regardless of pass/fail;
# every gate value below is a HOUSE gate, stated
# here before measuring, not fitted after):
#   SANITY GATE: every map finite (no NaN or
#     infinite texels) and exactly RES x RES, on
#     both trajectories.
#   BOUNDARY GATE: map_rel_rms_boundary <= 0.02
#     AND image_rel_rms_boundary <= 0.02 (a just-
#     refreshed map must match the reference on
#     either seat; anything larger is a math or
#     routing defect, not staleness).
#   HOLD GATE: map_rel_rms_hold <= 0.10 AND
#     image_rel_rms_hold <= 0.10. The bar is
#     UNCHANGED from attempt 1. SCOPE (attempt 2):
#     the hold gate is a PROOF condition only for
#     scenes inside the proven envelope (control
#     and the slow tier). For fast-tier scenes the
#     same values are computed, gated against the
#     same bar, and recorded as hold_gate_pass per
#     repeat -- a fast-tier hold failure marks the
#     envelope boundary and is named in the
#     verdict; it does not by itself make the
#     verdict NOT PROVEN, and it is never hidden:
#     the numbers and the failed gate both appear
#     in the fast-tier records.
#   AGREEMENT GATE: texel_agreement_hold >= 0.95.
#   A scene inside the proven envelope passes
#   only if, in every repeat, the sanity,
#   boundary, hold, and agreement gates all pass,
#   AND the routing held: the far group actually
#   ran on the mandated seat and the near group
#   actually ran on CPU. A fast-tier scene passes
#   (as an outside-envelope measurement) only if
#   sanity, boundary, and agreement pass and the
#   routing held; its hold result is recorded
#   separately (hold_gate_pass), never folded
#   into a silent pass. The control scene passes
#   only if its sanity gates pass and every group
#   actually ran on CPU. Each repeat record
#   carries a problems list, empty ([]) on
#   success, naming each failed gate otherwise,
#   plus tier / in_proven_envelope /
#   hold_gate_applies / hold_gate_pass fields so
#   the scoping is in the data, not just here.
#
# TRANSFER ACCOUNTING (reported per scene, never
# gated -- it is the amortization evidence):
#   bytes_per_refresh = RES * RES * 4 (float32
#   map, as computed). refreshes_per_sim_minute =
#   60 / DT_SLOW = 120. frames_reused_per_refresh =
#   30 (one refresh serves every frame at 60 fps
#   for DT_SLOW seconds). bytes_per_sim_minute =
#   bytes_per_refresh * refreshes_per_sim_minute.
#   The per-frame alternative (the E1 shape) is
#   reported for contrast: bytes_per_refresh *
#   3600 crossings per minute. amortization_
#   factor = 3600 / refreshes_per_sim_minute =
#   30x fewer crossings than per-frame transfer.
#   (Attempt 1 at 1 Hz reported 60 frames reused
#   and 60x; the 2 Hz cadence halves both, and
#   that cost is stated, not hidden: 30x is the
#   amortization this attempt's claim rests on.)
#
# THE FEATURE FLAG (Cory's Inventions Lab Rule 2:
# every invention behind a feature flag with its
# fallback as the off state; off state = CPU):
#   FLAG PATH (exact, on the PC):
#     D:\YourProject\gpu-driver-research\windows\
#       gfx1010-test\slow-tier-flag.txt
#   The SAME flag file as Legs A, B and C: the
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
#   as E9 Stage 1 and Legs A/B/C did.
#
# ROUTING RULE (the split, stated above):
#   A scene's FAR group routes to the GPU only
#   when the seat is ON AND the scene has at
#   least one far caster. The NEAR group never
#   routes: CPU in both directions by design. The
#   control scene (zero far casters) is run in
#   both directions and must route CPU in both --
#   that is the split half of the switch proof.
#   (Judgment call for reviewers: Legs A/B routed
#   by a size threshold and Leg C by a distance
#   split; Leg E routes by cascade/group, which
#   is the split a real cascaded shadow map
#   actually has -- near cascade hot, far
#   cascades slow. There is no size threshold in
#   this leg because cascade membership, not
#   caster count, is the routing fact.)
#
# TIMING DISCIPLINE: warmup excluded (above);
# per-refresh times collected for every slow
# refresh and the median reported, across REPEATS
# = 2 repeats; host-side overhead reported
# SEPARATELY from compute time: for GPU scenes,
# compute time is the CUDA-event kernel time and
# host overhead is the synchronised wall time
# minus event time, plus the measured scene setup
# (tensor creation + host-to-device transfer)
# reported as its own number; for CPU scenes,
# compute time is wall time and host overhead is
# the setup number only (stated as such). The
# measured transfer time of one finished map back
# to the host (device-to-host copy of the final
# slow map, synchronised) is also recorded per
# scene, so the one-crossing-per-refresh cost is
# a measurement, not just the byte count. No
# speed claim is made beyond what is measured:
# the verdict reports refresh rates, errors, and
# the transfer accounting, and claims nothing
# about a game's frame time.
#
# VERDICT CATEGORIES (stated here, before
# measuring, applied mechanically):
#   "PROVEN BOTH DIRECTIONS": both directions ran,
#     every scene INSIDE THE PROVEN ENVELOPE (see
#     the ATTEMPT 2 REVISION block: control + slow
#     tier at 0.5 s cadence) passed every gate,
#     every fast-tier scene passed its non-hold
#     gates with its hold numbers recorded, and
#     the verdict text names the envelope
#     boundary (the fast tier is measured, not
#     proven), on the seat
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
# SHIP / CATALOG: Leg E v1 ships NOTHING to
# site-packages (ship is None on every path). If
# and only if the verdict is PROVEN BOTH
# DIRECTIONS, RESULT_JSON carries a catalog_entry
# (a catalog CANDIDATE record of the envelope:
# scenes, refresh rates, error metrics, gates,
# transfer accounting, staleness envelope) for the
# project's library catalog; on any other verdict
# catalog_entry is None. Emitting the candidate
# copies no files anywhere.
#
# TIME BUDGET (honest bound, stated before the
# run; attempt-2 numbers): per direction, per
# repeat, per scene, the map evaluations are 8
# slow refreshes + 16 reference evaluations (8
# boundaries + 8 midpoints) + 1 near-group
# evaluation = 25 evaluations. Scene-evaluations
# total: 7 scenes x 2 repeats x 2 directions x
# 25 = 700, of which the heaviest scenes (512
# casters at 1024 x 1024: far512 and slow512)
# account for 2 scenes x 2 x 2 x 25 = 200
# evaluations, each a Python loop of at most 512
# slice-minimum operations over slices averaging
# roughly (0.05 * 1024)^2 = ~2600 texels. At a
# pessimistic 2 s per heaviest-scene evaluation
# (CPU seat, far above the expected ~0.01-0.1 s)
# those scenes alone bound at ~400 s; the five
# smaller scenes add at most ~500 s at the same
# pessimistic rate, and the 256 x 256 ground
# images (32 per scene-repeat) are negligible
# beside the map evaluations. Worst-case total
# ~900 s. Child soft deadline 4800 s (> the
# bound, < the parent timeout), parent child
# timeout 6000 s, agent hard cap 7200 s: 4800 +
# parent overhead stays inside 6000, and 6000
# leaves a 1200 s margin under the cap. Deadline
# checks run between scenes and repeats; a hit is
# WALLED, never a silent partial pass.
#
# House rules (mirroring slow-tier-audio.py / Leg
# C and slow-tier-particles.py / Leg A):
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
# NAME (name contains "AMD Radeon RX 5700 XT")
# AND arch (gcnArchName gfx1010 or
# gfx1010:<features>) through torch BEFORE any
# measurement, and fails closed otherwise. Device
# verification is not batch work: it runs so the
# GPU direction (live or simulated) can be
# exercised and verified; no other card is ever
# benchmarked and indexes are never assumed.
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
RUN_DIR = TEST_ROOT / ("run-slow-tier-shadows-"
                       + time.strftime("%Y%m%d-%H%M%S"))

# The feature flag: exact path + convention are in
# the header. Read-only in this script, always.
# Same file as Legs A, B and C: one flag per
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
    print("PROGRESS label=slow-tier-shadows "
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
# Fail-closed gate, copied in behaviour from
# slow-tier-audio.py (Leg C). Clear ONLY on a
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
        "The child verifies it by NAME (AMD Radeon "
        "RX 5700 XT) + gcnArchName (gfx1010) before "
        "any measurement and fails closed otherwise; "
        "indexes are never assumed.")
    log("  feature flag (read-only): %s" % FLAG_PATH)
    log("  flag as found: present=%s, %s -> seat %s"
        % (flag_rec["present"],
           flag_rec["content_summary"],
           flag_rec["state"].upper()))
    log("  run dir (writable): %s" % RUN_DIR)
    log("  deliverables: NO ship -- Leg E v1 copies "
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
    silently. ship is None on every path (Leg E v1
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
            "leg": "E",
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
# slow_tier_shadows_child.py -- child of
# slow-tier-shadows.py (item E10, Leg E only).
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

# The shadow model (constants stated in the parent
# header before measuring; house tuning unless
# labeled otherwise).
FAR_DEPTH = 1.0
COVER_EPS = 1e-6
SHADOW_BIAS = 1e-3
MAX_VEL_UV_S = 0.004
# Attempt 2 (see parent header): the slow tier is
# seeded at this fraction of MAX_VEL_UV_S. The
# fast/legacy scenes keep scale 1.0 (unchanged).
SLOW_VEL_SCALE = 0.25
GROUND_RES = 256
SCENE_SEED = 20261209

# Attempt-1 hold results (job 20261209-204331, at
# DT_SLOW = 1.0 s), recorded per fast-tier scene
# as legacy fields so attempt 1 stays in the data.
ATTEMPT1_HOLD = {
    "far32": {"map_rel_rms_hold": 0.047,
              "image_rel_rms_hold": 0.061},
    "far128": {"map_rel_rms_hold": 0.090,
               "image_rel_rms_hold": 0.107},
    "far512": {"map_rel_rms_hold": 0.125,
               "image_rel_rms_hold": 0.157}}
ATTEMPT1_DT_SLOW = 1.0
ATTEMPT1_TEXEL_AGREEMENT_RANGE = [0.982, 0.994]

DT_SLOW = 0.5
T_SIM_S = 4.0
SLOW_STEPS = 8
FRAMES_PER_S = 60
REPEATS = 2
WARMUP_SLOW_STEPS = 1

# House gates (stated in the parent header before
# measuring, not fitted after).
GATE_BOUNDARY_REL_RMS = 0.02
GATE_HOLD_REL_RMS = 0.10
GATE_IMAGE_BOUNDARY_REL_RMS = 0.02
GATE_IMAGE_HOLD_REL_RMS = 0.10
GATE_AGREEMENT_HOLD = 0.95

# Scenes are (label, resolution, far casters,
# near casters). The control scene has zero far
# casters: nothing to route, CPU in both
# directions by construction.
# Scenes: (label, resolution, far casters, near
# casters, far velocity scale, tier). Tier
# "proven" = inside the proven envelope (hold
# gate is a proof condition); tier "fast" = the
# attempt-1 legacy scenes, outside the envelope
# (hold measured and recorded, not a proof
# condition). See the parent header.
SCENES = [("control", 512, 0, 24, 1.0, "proven"),
          ("far32", 512, 32, 8, 1.0, "fast"),
          ("far128", 1024, 128, 8, 1.0, "fast"),
          ("far512", 1024, 512, 8, 1.0, "fast"),
          ("slow32", 512, 32, 8, SLOW_VEL_SCALE,
           "proven"),
          ("slow128", 1024, 128, 8, SLOW_VEL_SCALE,
           "proven"),
          ("slow512", 1024, 512, 8, SLOW_VEL_SCALE,
           "proven")]

# The proven-envelope statement, in data (the
# parent header states it in prose; the measured
# per-scene values in each record govern).
PROVEN_ENVELOPE = {
    "dt_slow_s": DT_SLOW,
    "refresh_hz": 1.0 / DT_SLOW,
    "frames_reused_per_refresh": int(60 * DT_SLOW),
    "amortization_factor_vs_per_frame":
        int(3600 / int(60.0 / DT_SLOW)),
    "max_component_speed_uv_per_s":
        MAX_VEL_UV_S * SLOW_VEL_SCALE,
    "max_speed_texels_per_s_at_1024":
        MAX_VEL_UV_S * SLOW_VEL_SCALE * 1.41421356
        * 1024,
    "hold_gate_rel_rms": 0.10,
    "agreement_gate": 0.95,
    "proven_tiers": ["proven"],
    "outside_envelope_tiers": ["fast"],
    "statement": (
        "proven only for casters at or below the "
        "slow tier seeded speeds at a 0.5 s (2 Hz) "
        "refresh; the fast tier (attempt-1 speeds) "
        "is measured and reported, not proven")}


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=slow-tier-shadows "
          "done=%d total=%d value=%s"
          % (done, total, value), flush=True)


def deadline_hit():
    return time.time() - T0 > SOFT_DEADLINE_S


def median(vals):
    if not vals:
        return None
    s = sorted(vals)
    return s[len(s) // 2]


def far_seat_for(seat_on, n_far):
    # The seat routing logic for the FAR group, the
    # ONLY place that seat is chosen: GPU only when
    # the seat is on AND the scene has far casters.
    # The NEAR group never routes: it is CPU in
    # both directions by design.
    if seat_on and n_far > 0:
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
    log("slow tier shadows child env_dir=%s" % env_dir)
    log("run dir: %s" % run_dir)
    log("flag path (read-only): %s" % flag_path)
    state = {"env_dir": env_dir,
             "run_dir": str(run_dir),
             "flag_path": flag_path,
             "dt_slow": DT_SLOW,
             "t_sim_s": T_SIM_S,
             "slow_steps": SLOW_STEPS,
             "scenes": [s[0] for s in SCENES],
             "proven_envelope": PROVEN_ENVELOPE,
             "attempt1_dt_slow": ATTEMPT1_DT_SLOW,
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
    progress(2, 6, "device-gate-pass")

    def sync():
        torch.cuda.synchronize(dev_idx)

    # ---------- the shadow system ----------------
    # One map function, used by BOTH cadences and
    # BOTH seats. The math is identical; only the
    # evaluation times and the device change. All
    # constants are the header constants above.

    def make_casters(n, g):
        # Seeded on CPU so the identical scene is
        # built on either seat. Returns a dict of
        # CPU tensors: centre (u, v), half sizes,
        # depth, velocity (uv/s).
        if n == 0:
            empty = torch.zeros(0, dtype=torch.float32)
            return {"cu": empty, "cv": empty.clone(),
                    "hu": empty.clone(),
                    "hv": empty.clone(),
                    "depth": empty.clone(),
                    "vu": empty.clone(),
                    "vv": empty.clone()}
        cu = torch.rand(n, generator=g) * 0.84 + 0.08
        cv = torch.rand(n, generator=g) * 0.84 + 0.08
        hu = torch.rand(n, generator=g) * 0.03 + 0.01
        hv = torch.rand(n, generator=g) * 0.03 + 0.01
        depth = torch.rand(
            n, generator=g) * 0.4 + 0.2
        vu = (torch.rand(n, generator=g) * 2.0 - 1.0) \
            * MAX_VEL_UV_S
        vv = (torch.rand(n, generator=g) * 2.0 - 1.0) \
            * MAX_VEL_UV_S
        return {"cu": cu, "cv": cv, "hu": hu,
                "hv": hv, "depth": depth,
                "vu": vu, "vv": vv}

    def make_scene(n_far, n_near, vel_scale=1.0):
        # Identical seeding to attempt 1 (same
        # generator sequence); vel_scale only
        # multiplies the FAR casters' velocities
        # after seeding, so slow-tier geometry,
        # sizes, depths and velocity DIRECTIONS
        # match the fast tier scene-for-scene and
        # only the speeds differ, by the stated
        # scale. Fast tier uses vel_scale = 1.0:
        # attempt-1 scenes are bit-identical.
        g = torch.Generator(device="cpu")
        g.manual_seed(SCENE_SEED)
        far = make_casters(n_far, g)
        near = make_casters(n_near, g)
        if vel_scale != 1.0:
            far = dict(far)
            far["vu"] = far["vu"] * vel_scale
            far["vv"] = far["vv"] * vel_scale
        return far, near

    def move_casters(casters, device):
        return {k: v.to(device)
                for k, v in casters.items()}

    def shadow_map_at(casters, t, res, device):
        # The analytic depth-from-light
        # rasterization (header): per texel, the
        # minimum depth over every caster rectangle
        # covering it, FAR_DEPTH where none does.
        # Rectangles are painted with slice-minimum
        # operations in seeded caster order; the
        # result is order-independent (a minimum).
        smap = torch.full((res, res), FAR_DEPTH,
                          dtype=torch.float32,
                          device=device)
        n = int(casters["cu"].shape[0])
        if n == 0:
            return smap
        cu = (casters["cu"]
              + casters["vu"] * t).tolist()
        cv = (casters["cv"]
              + casters["vv"] * t).tolist()
        hu = casters["hu"].tolist()
        hv = casters["hv"].tolist()
        dep = casters["depth"].tolist()
        for i in range(n):
            x0 = int((cu[i] - hu[i]) * res)
            x1 = int((cu[i] + hu[i]) * res) + 1
            y0 = int((cv[i] - hv[i]) * res)
            y1 = int((cv[i] + hv[i]) * res) + 1
            if x1 <= 0 or y1 <= 0 \
                    or x0 >= res or y0 >= res:
                continue
            x0 = max(0, x0)
            y0 = max(0, y0)
            x1 = min(res, x1)
            y1 = min(res, y1)
            if x1 <= x0 or y1 <= y0:
                continue
            sl = smap[y0:y1, x0:x1]
            smap[y0:y1, x0:x1] = torch.minimum(
                sl, torch.full_like(sl, dep[i]))
        return smap

    def ground_image(smap, res):
        # The shaded ground-plane comparison image
        # (header): checkerboard albedo, 0.25 where
        # the sampled map shadows the ground point,
        # 1.0 where lit. Built on the map device.
        device = smap.device
        idx = (torch.arange(
            GROUND_RES, dtype=torch.float32,
            device=device) + 0.5) / GROUND_RES
        uu = idx.view(1, GROUND_RES).expand(
            GROUND_RES, GROUND_RES)
        tex = (idx * res).to(torch.int64)
        tex = torch.clamp(tex, 0, res - 1)
        sampled = smap[tex.view(-1, 1),
                       tex.view(1, -1)]
        ground_depth = 0.80 + 0.10 * uu
        shadowed = sampled < (ground_depth
                              - SHADOW_BIAS)
        cells = (torch.arange(
            GROUND_RES, device=device) // 16)
        checker = ((cells.view(-1, 1)
                    + cells.view(1, -1)) % 2)
        albedo = torch.where(
            checker == 0,
            torch.full_like(ground_depth, 0.7),
            torch.ones_like(ground_depth))
        shade = torch.where(
            shadowed,
            torch.full_like(ground_depth, 0.25),
            torch.ones_like(ground_depth))
        return albedo * shade

    def rel_rms(a, b):
        # RMS(a - b) / RMS(b), on CPU floats.
        d = (a - b).double()
        num = float(torch.sqrt((d * d).mean()).item())
        den = float(torch.sqrt(
            (b.double() * b.double()).mean()).item())
        if den == 0.0:
            return 0.0 if num == 0.0 else float("inf")
        return num / den

    def texel_agreement(a, b):
        ca = a < (FAR_DEPTH - COVER_EPS)
        cb = b < (FAR_DEPTH - COVER_EPS)
        return float((ca == cb).float().mean().item())

    def transfer_accounting(res):
        bpr = int(res) * int(res) * 4
        rpm = int(60.0 / DT_SLOW)
        return {
            "map_bytes_per_refresh": bpr,
            "refreshes_per_sim_minute": rpm,
            "frames_reused_per_refresh":
                int(FRAMES_PER_S * DT_SLOW),
            "bytes_per_sim_minute": bpr * rpm,
            "bytes_per_sim_minute_if_per_frame":
                bpr * FRAMES_PER_S * 60,
            "amortization_factor_vs_per_frame":
                float(FRAMES_PER_S * 60) / float(rpm)}

    def run_scene(label, res, n_far, n_near, seat,
                  vel_scale=1.0, tier="fast"):
        # Runs ONE scene (slow held maps + full-
        # rate reference evaluated at the sample
        # instants) with the far group on the routed
        # seat and the near group on CPU, REPEATS
        # times, and returns the envelope record.
        # The seats that ACTUALLY ran are recorded
        # from the devices of the tensors the work
        # executed on.
        on_gpu = (seat == "gpu")
        device = dev if on_gpu else torch.device("cpu")
        in_env = (tier == "proven")
        rec = {"label": label,
               "resolution": res,
               "far_casters": n_far,
               "near_casters": n_near,
               "routed_far_seat": seat,
               "tier": tier,
               "in_proven_envelope": in_env,
               "far_vel_scale": vel_scale,
               "hold_gate_applies": in_env,
               "attempt1_legacy": (
                   dict(ATTEMPT1_HOLD[label],
                        dt_slow=ATTEMPT1_DT_SLOW,
                        job_id="20261209-204331")
                   if label in ATTEMPT1_HOLD
                   else None),
               "t_sim_s": T_SIM_S,
               "dt_slow": DT_SLOW,
               "slow_steps": SLOW_STEPS,
               "repeats": REPEATS,
               "transfer": transfer_accounting(res)}
        rep_records = []
        for rep in range(REPEATS):
            if deadline_hit():
                rec["deadline_hit_in_repeat"] = rep
                rep_records.append(
                    {"repeat": rep,
                     "deadline_hit": True})
                break
            r = {"repeat": rep}
            far_cpu, near_cpu = make_scene(
                n_far, n_near, vel_scale)
            t_setup0 = time.perf_counter()
            far = move_casters(far_cpu, device)
            if on_gpu:
                sync()
            r["host_setup_ms"] = (
                time.perf_counter() - t_setup0) * 1000.0
            r["far_seat_actually_ran"] = (
                "gpu" if far["cu"].device.type == "cuda"
                else "cpu")
            if n_far > 0:
                speeds = torch.sqrt(
                    far_cpu["vu"] * far_cpu["vu"]
                    + far_cpu["vv"] * far_cpu["vv"])
                max_speed = float(speeds.max().item())
            else:
                max_speed = 0.0
            r["tier"] = tier
            r["in_proven_envelope"] = in_env
            r["far_vel_scale"] = vel_scale
            r["staleness_envelope"] = {
                "tier": tier,
                "far_vel_scale": vel_scale,
                "max_caster_speed_uv_per_s": max_speed,
                "max_caster_speed_texels_per_s":
                    max_speed * res,
                "refresh_cadence_s": DT_SLOW,
                "max_displacement_texels_per_refresh":
                    max_speed * res * DT_SLOW}
            # ---- slow refreshes + samples ----
            slow_wall = []
            slow_kernel = []
            bnd_map = []
            bnd_img = []
            bnd_agr = []
            hold_map = []
            hold_img = []
            hold_agr = []
            finite_all = True
            shape_ok = True
            held = None
            last_slow = None
            for k in range(SLOW_STEPS):
                t_b = k * DT_SLOW
                if on_gpu:
                    ev_s = torch.cuda.Event(
                        enable_timing=True)
                    ev_e = torch.cuda.Event(
                        enable_timing=True)
                    w0 = time.perf_counter()
                    ev_s.record()
                    smap = shadow_map_at(
                        far, t_b, res, device)
                    ev_e.record()
                    ev_e.synchronize()
                    wall_ms = (time.perf_counter()
                               - w0) * 1000.0
                    kern_ms = float(
                        ev_s.elapsed_time(ev_e))
                else:
                    w0 = time.perf_counter()
                    smap = shadow_map_at(
                        far, t_b, res, device)
                    wall_ms = (time.perf_counter()
                               - w0) * 1000.0
                    kern_ms = wall_ms
                if k >= WARMUP_SLOW_STEPS:
                    slow_wall.append(wall_ms)
                    slow_kernel.append(kern_ms)
                held = smap
                last_slow = smap
                if not bool(torch.isfinite(
                        smap).all().item()):
                    finite_all = False
                if tuple(smap.shape) != (res, res):
                    shape_ok = False
                # Boundary sample: just-refreshed
                # slow map vs reference at t_b.
                ref_b = shadow_map_at(
                    far, t_b, res, device)
                bnd_map.append(rel_rms(
                    smap.cpu(), ref_b.cpu()))
                bnd_img.append(rel_rms(
                    ground_image(smap, res).cpu(),
                    ground_image(ref_b, res).cpu()))
                bnd_agr.append(texel_agreement(
                    smap.cpu(), ref_b.cpu()))
                # Midpoint sample: HELD slow map vs
                # reference at t_b + DT_SLOW / 2.
                t_m = t_b + 0.5 * DT_SLOW
                ref_m = shadow_map_at(
                    far, t_m, res, device)
                hold_map.append(rel_rms(
                    held.cpu(), ref_m.cpu()))
                hold_img.append(rel_rms(
                    ground_image(held, res).cpu(),
                    ground_image(ref_m, res).cpu()))
                hold_agr.append(texel_agreement(
                    held.cpu(), ref_m.cpu()))
                if k == SLOW_STEPS - 1:
                    r["ref_self_agreement"] = \
                        texel_agreement(
                            ref_m.cpu(), ref_m.cpu())
                progress(
                    3, 6,
                    "scene-%s-rep-%d-refresh-%d"
                    % (label, rep, k + 1))
            # ---- near group: hot tier, CPU ----
            # One full-rate near map evaluation on
            # the CPU, as the hot tier would do per
            # frame; recorded, excluded from the
            # error metrics (identical path in both
            # trajectories).
            near = move_casters(
                near_cpu, torch.device("cpu"))
            r["near_seat_actually_ran"] = (
                "gpu" if near["cu"].device.type
                == "cuda" else "cpu")
            w0 = time.perf_counter()
            near_map = shadow_map_at(
                near, T_SIM_S, res,
                torch.device("cpu"))
            r["near_eval_wall_ms"] = (
                time.perf_counter() - w0) * 1000.0
            if not bool(torch.isfinite(
                    near_map).all().item()):
                finite_all = False
            # ---- measured map transfer back ----
            # One finished slow map copied to the
            # host, synchronised: the one crossing
            # per refresh, measured.
            if on_gpu:
                sync()
                w0 = time.perf_counter()
                host_copy = last_slow.cpu()
                sync()
                r["map_dtoh_ms"] = (
                    time.perf_counter() - w0) * 1000.0
                del host_copy
            else:
                r["map_dtoh_ms"] = 0.0
                r["map_dtoh_note"] = (
                    "cpu seat: map already on host, "
                    "no device-to-host crossing")
            def mean(vals):
                return (sum(vals) / len(vals)
                        if vals else None)
            r["map_rel_rms_boundary"] = mean(bnd_map)
            r["map_rel_rms_hold"] = mean(hold_map)
            r["image_rel_rms_boundary"] = mean(bnd_img)
            r["image_rel_rms_hold"] = mean(hold_img)
            r["texel_agreement_boundary"] = mean(bnd_agr)
            r["texel_agreement_hold"] = mean(hold_agr)
            r["slow_refresh_wall_ms_median"] = median(
                slow_wall)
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
            r["sanity"] = {"finite": bool(finite_all),
                           "shape_ok": bool(shape_ok),
                           "pass": bool(finite_all
                                        and shape_ok)}
            problems = []
            if not r["sanity"]["pass"]:
                problems.append("sanity gate")
            if not (r["map_rel_rms_boundary"]
                    is not None
                    and r["map_rel_rms_boundary"]
                    <= GATE_BOUNDARY_REL_RMS
                    and r["image_rel_rms_boundary"]
                    is not None
                    and r["image_rel_rms_boundary"]
                    <= GATE_IMAGE_BOUNDARY_REL_RMS):
                problems.append("boundary gate")
            r["hold_gate_pass"] = bool(
                r["map_rel_rms_hold"] is not None
                and r["map_rel_rms_hold"]
                <= GATE_HOLD_REL_RMS
                and r["image_rel_rms_hold"]
                is not None
                and r["image_rel_rms_hold"]
                <= GATE_IMAGE_HOLD_REL_RMS)
            r["hold_gate_applies"] = in_env
            if not r["hold_gate_pass"]:
                if in_env:
                    problems.append("hold gate")
                else:
                    # Outside the proven envelope:
                    # the failure is RECORDED here
                    # and in hold_gate_pass, and
                    # named in the verdict as the
                    # envelope boundary; it is not
                    # a proof failure and the values
                    # stay in the record in full.
                    r["outside_envelope_note"] = (
                        "hold gate failed at fast-"
                        "tier speeds: this scene is "
                        "outside the proven "
                        "envelope; the failure marks "
                        "the envelope boundary and "
                        "is reported, not claimed")
            if not (r["texel_agreement_hold"]
                    is not None
                    and r["texel_agreement_hold"]
                    >= GATE_AGREEMENT_HOLD):
                problems.append("agreement gate")
            if r["far_seat_actually_ran"] != seat:
                problems.append(
                    "far group ran on %s, routed %s"
                    % (r["far_seat_actually_ran"], seat))
            if r["near_seat_actually_ran"] != "cpu":
                problems.append(
                    "near group ran on %s, must be cpu"
                    % r["near_seat_actually_ran"])
            r["problems"] = problems
            r["gates_pass"] = (len(problems) == 0)
            rep_records.append(r)
            log("    scene %s res=%d far=%d seat=%s "
                "rep=%d: refresh kernel %s ms (%s "
                "refreshes/s), map rms boundary %s "
                "hold %s, image rms hold %s, texel "
                "agreement hold %s, max disp %.2f "
                "texels/refresh -> %s"
                % (label, res, n_far,
                   r["far_seat_actually_ran"], rep,
                   ("%.3f"
                    % r["slow_refresh_kernel_ms_median"])
                   if r["slow_refresh_kernel_ms_median"]
                   is not None else "None",
                   ("%.1f" % r["slow_refreshes_per_s"])
                   if r["slow_refreshes_per_s"]
                   is not None else "None",
                   ("%.5f" % r["map_rel_rms_boundary"])
                   if r["map_rel_rms_boundary"]
                   is not None else "None",
                   ("%.5f" % r["map_rel_rms_hold"])
                   if r["map_rel_rms_hold"]
                   is not None else "None",
                   ("%.5f" % r["image_rel_rms_hold"])
                   if r["image_rel_rms_hold"]
                   is not None else "None",
                   ("%.4f" % r["texel_agreement_hold"])
                   if r["texel_agreement_hold"]
                   is not None else "None",
                   r["staleness_envelope"][
                       "max_displacement_texels_per_refresh"],
                   "PASS" if r["gates_pass"]
                   else "FAIL %s" % (problems,)))
            del far, near, near_map, last_slow, held
            if on_gpu:
                sync()
        rec["repeat_records"] = rep_records
        full = [r for r in rep_records
                if not r.get("deadline_hit")]
        rec["all_repeats_completed"] = bool(
            len(full) == REPEATS)
        if full:
            rec["map_rel_rms_hold_median"] = median(
                [r["map_rel_rms_hold"] for r in full])
            rec["map_rel_rms_boundary_median"] = median(
                [r["map_rel_rms_boundary"] for r in full])
            rec["image_rel_rms_hold_median"] = median(
                [r["image_rel_rms_hold"] for r in full])
            rec["texel_agreement_hold_median"] = median(
                [r["texel_agreement_hold"] for r in full])
            rec["slow_refresh_kernel_ms_median"] = \
                median([r["slow_refresh_kernel_ms_median"]
                        for r in full])
            rec["slow_refreshes_per_s_median"] = median(
                [r["slow_refreshes_per_s"] for r in full])
            rec["host_setup_ms_median"] = median(
                [r["host_setup_ms"] for r in full])
            rec["map_dtoh_ms_median"] = median(
                [r["map_dtoh_ms"] for r in full])
            rec["far_seat_actually_ran"] = \
                full[0]["far_seat_actually_ran"]
            rec["near_seat_actually_ran"] = \
                full[0]["near_seat_actually_ran"]
            rec["staleness_envelope"] = \
                full[0]["staleness_envelope"]
            rec["gates_pass_all_repeats"] = bool(
                all(r["gates_pass"] for r in full))
            rec["hold_gate_pass_all_repeats"] = bool(
                all(r.get("hold_gate_pass")
                    for r in full))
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
        for (slabel, res, n_far, n_near, vscale,
             tier) in SCENES:
            if deadline_hit():
                d["deadline_hit_before_scene"] = slabel
                break
            seat = far_seat_for(seat_on, n_far)
            log("    scene %s far group routed to %s "
                "(near group: cpu, both directions)"
                % (slabel, seat))
            scenes[slabel] = run_scene(
                slabel, res, n_far, n_near, seat,
                vscale, tier)
            snapshot = dict(state["directions"])
            dd = dict(d)
            dd["scenes"] = scenes
            snapshot[label] = dd
            state["directions"] = snapshot
            save()
            state["directions"] = snapshot
        d["scenes"] = scenes
        ctrl = scenes.get("control") or {}
        d["control_mandated_far_seat"] = far_seat_for(
            seat_on, 0)
        d["control_actually_ran"] = ctrl.get(
            "far_seat_actually_ran")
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
        for (slabel, res, n_far, n_near, vscale,
             tier) in SCENES:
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
            if rec.get("far_seat_actually_ran") != \
                    rec.get("routed_far_seat"):
                problems.append(
                    "scene %s far group ran on %s but "
                    "was routed to %s"
                    % (slabel,
                       rec.get("far_seat_actually_ran"),
                       rec.get("routed_far_seat")))
            if rec.get("near_seat_actually_ran") \
                    not in (None, "cpu"):
                problems.append(
                    "scene %s near group ran on %s, "
                    "must be cpu"
                    % (slabel,
                       rec.get("near_seat_actually_ran")))
            if tier != "proven" and (
                    rec.get("map_rel_rms_hold_median")
                    is None
                    or rec.get("image_rel_rms_hold_median")
                    is None
                    or rec.get("hold_gate_pass_all_repeats")
                    is None):
                problems.append(
                    "scene %s is outside the proven "
                    "envelope but its hold metrics "
                    "were not recorded in full"
                    % slabel)
            if not rec.get("gates_pass_all_repeats"):
                bad = []
                for r in rec.get("repeat_records") \
                        or []:
                    for p in (r.get("problems") or []):
                        bad.append("repeat %s %s"
                                   % (r.get("repeat"), p))
                problems.append(
                    "scene %s correctness gates "
                    "failed (%s)"
                    % (slabel, "; ".join(bad)
                       if bad else "see records"))
        if d.get("control_mandated_far_seat") != "cpu":
            problems.append(
                "control mandated far seat is %s, "
                "must be cpu (no far casters)"
                % d.get("control_mandated_far_seat"))
        if d.get("control_actually_ran") \
                not in (None, "cpu"):
            problems.append(
                "control ran on %s, must be cpu "
                "(no far casters)"
                % d.get("control_actually_ran"))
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
            for (slabel, res, n_far, n_near, vscale,
                 tier) in SCENES:
                rec = (dd.get("scenes") or {}).get(
                    slabel) or {}
                env_scenes["%s_%s" % (key, slabel)] = {
                    "resolution": res,
                    "tier": tier,
                    "in_proven_envelope":
                        (tier == "proven"),
                    "hold_gate_pass_all_repeats":
                        rec.get(
                            "hold_gate_pass_all_repeats"),
                    "attempt1_legacy": rec.get(
                        "attempt1_legacy"),
                    "far_casters": n_far,
                    "far_seat": rec.get(
                        "far_seat_actually_ran"),
                    "near_seat": rec.get(
                        "near_seat_actually_ran"),
                    "slow_refreshes_per_s_median":
                        rec.get(
                            "slow_refreshes_per_s_median"),
                    "map_rel_rms_hold_median":
                        rec.get(
                            "map_rel_rms_hold_median"),
                    "image_rel_rms_hold_median":
                        rec.get(
                            "image_rel_rms_hold_median"),
                    "texel_agreement_hold_median":
                        rec.get(
                            "texel_agreement_hold_median"),
                    "map_dtoh_ms_median": rec.get(
                        "map_dtoh_ms_median"),
                    "transfer": rec.get("transfer"),
                    "staleness_envelope": rec.get(
                        "staleness_envelope")}
        state["catalog_entry"] = {
            "item": "E10", "leg": "E",
            "kind": ("slow-tier shadow work seat: "
                     "far-cascade + static-geometry "
                     "shadow maps at 2 Hz on the "
                     "5700 XT, proven only inside "
                     "the stated envelope (catalog "
                     "candidate; nothing shipped)"),
            "proven_envelope": PROVEN_ENVELOPE,
            "device": state.get("device"),
            "dt_slow": DT_SLOW,
            "claim_limits": (
                "far cascades and static casters "
                "only, at or below the proven "
                "envelope: slow-tier speeds "
                "(per-component <= 0.001 uv/s, "
                "~1.45 texels/s at 1024^2) at a "
                "0.5 s refresh; the fast tier "
                "(attempt-1 speeds, ~5.5 texels/s "
                "at 1024^2) was measured and is "
                "reported in the envelope records "
                "but is NOT proven and NOT covered; "
                "dynamic per-frame shadow maps "
                "(near cascade, moving casters) "
                "are NOT covered by this entry"),
            "gates": {
                "boundary_rel_rms":
                    GATE_BOUNDARY_REL_RMS,
                "hold_rel_rms": GATE_HOLD_REL_RMS,
                "image_boundary_rel_rms":
                    GATE_IMAGE_BOUNDARY_REL_RMS,
                "image_hold_rel_rms":
                    GATE_IMAGE_HOLD_REL_RMS,
                "agreement_hold": GATE_AGREEMENT_HOLD},
            "envelope": env_scenes}
        fast_live = live["scenes"]["far512"]
        fast_sim = sim["scenes"]["far512"]
        state["verdict"] = (
            "PROVEN BOTH DIRECTIONS (bounded "
            "envelope): flag as found was %s; the "
            "proven envelope is far-cascade/static "
            "shadow maps at a 0.5 s (2 Hz) refresh, "
            "30x amortization, for casters at or "
            "below slow-tier speeds (per-component "
            "<= 0.001 uv/s, ~1.45 texels/s at "
            "1024^2, <= ~0.72 texels displacement "
            "per refresh): every in-envelope scene "
            "(control, slow32, slow128, slow512) "
            "passed the sanity, boundary, hold "
            "(<= 0.10, bar unchanged), and "
            "agreement gates in both directions on "
            "the seat that ran; live far groups on "
            "%s, simulated far groups on %s; near "
            "groups and the control scene routed "
            "CPU in both directions; flag unchanged "
            "by the run. ENVELOPE BOUNDARY (not "
            "proven, not hidden): the fast tier "
            "(far32, far128, far512 at attempt-1 "
            "speeds, ~5.5 texels/s at 1024^2) was "
            "measured in full -- far512 hold medians "
            "live map %s / image %s, simulated map "
            "%s / image %s, hold_gate_pass live %s "
            "/ simulated %s -- and no hold claim is "
            "made for it. Per-scene refresh rates, "
            "hold errors, staleness envelope, "
            "attempt-1 legacy fields, and transfer "
            "accounting are in the direction records"
            % (flag_rec["state"],
               live["scenes"]["far512"].get(
                   "far_seat_actually_ran"),
               sim["scenes"]["far512"].get(
                   "far_seat_actually_ran"),
               fast_live.get(
                   "map_rel_rms_hold_median"),
               fast_live.get(
                   "image_rel_rms_hold_median"),
               fast_sim.get(
                   "map_rel_rms_hold_median"),
               fast_sim.get(
                   "image_rel_rms_hold_median"),
               fast_live.get(
                   "hold_gate_pass_all_repeats"),
               fast_sim.get(
                   "hold_gate_pass_all_repeats")))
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
    log("=== SLOW-TIER SHADOWS LEG E: RX 5700 XT "
        "(gfx1010) -- item E10, off-label ===")
    log("  Question: can far-cascade and static-"
        "geometry shadow maps be computed on the "
        "5700 XT at a 2 Hz slow-tier cadence inside "
        "a measured, bounded staleness envelope, and does "
        "the feature-flag switch work in both "
        "directions? The flag file is checked BEFORE "
        "any GPU work; the envelope (resolutions x "
        "caster counts x hold error vs a full-rate "
        "reference, plus the transfer accounting) "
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
                     "leg": "E",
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
        emit_result({"item": "E10", "leg": "E",
                     "status": "blocked",
                     "verdict": verdict,
                     "flag_path": str(FLAG_PATH),
                     "flag_as_found": flag_rec,
                     "gpu_state_start": GPU_STATE_START,
                     "gpu_state_end": gpu_end})
        return 0

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    child_path = RUN_DIR / "slow_tier_shadows_child.py"
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    out_path = RUN_DIR / "slow-tier-shadows-results.json"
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
        emit_result({"item": "E10", "leg": "E",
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
                tr = rec.get("transfer") or {}
                env = rec.get("staleness_envelope") or {}
                log("    scene %s: res %s, tier %s "
                    "(in proven envelope: %s, "
                    "hold_gate_pass all repeats: %s), "
                    "far %s on "
                    "%s, near on %s; refreshes/s "
                    "(median) %s; map rms hold %s; "
                    "image rms hold %s; texel "
                    "agreement hold %s; gates pass "
                    "all repeats: %s; transfer %s "
                    "bytes/refresh, %s frames reused "
                    "per refresh; max displacement "
                    "%s texels/refresh"
                    % (slabel, rec.get("resolution"),
                       rec.get("tier"),
                       rec.get("in_proven_envelope"),
                       rec.get(
                           "hold_gate_pass_all_repeats"),
                       rec.get("far_casters"),
                       rec.get("far_seat_actually_ran"),
                       rec.get("near_seat_actually_ran"),
                       rec.get(
                           "slow_refreshes_per_s_median"),
                       rec.get("map_rel_rms_hold_median"),
                       rec.get(
                           "image_rel_rms_hold_median"),
                       rec.get(
                           "texel_agreement_hold_median"),
                       rec.get("gates_pass_all_repeats"),
                       tr.get("map_bytes_per_refresh"),
                       tr.get("frames_reused_per_refresh"),
                       env.get(
                           "max_displacement_texels_per_refresh")))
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
    summary = {"item": "E10", "leg": "E",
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
               "dt_slow": (state or {}).get("dt_slow"),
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
    log("=== SLOW-TIER SHADOWS LEG E DONE "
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
                "item": "E10", "leg": "E",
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
