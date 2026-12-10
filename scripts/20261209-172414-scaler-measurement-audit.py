# scaler-measurement-audit.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) rolling
# queue, PANEL TEST item P1b -- SCALER MEASUREMENT
# AUDIT. SYNTHETIC HARNESS ONLY (same ruling as
# S4/S4d/P1a: no game host, no interactive host;
# procedural frames, analytic ground truth,
# headless). REPORT-ONLY: this job has NO ship
# path, NO catalog candidate, and changes NO gate.
# Nothing is copied anywhere; the harness module
# and DLL live only in the job run folder.
#
# WHY THIS AUDIT EXISTS: the Syophyte Scaler line
# (items S4-S4d) and the P1a blend sweep all used
# ONE analytic procedural scene, with low-res
# inputs produced by POINT-SAMPLING (rendering the
# closed-form scene directly at the input
# resolution, i.e. nearest/point sampling of the
# underlying continuous image), and scored PSNR +
# block-SSIM against closed-form ground truth at
# 540p->1080p and 720p->1440p. Across runs the
# BILINEAR BASELINE at 540p moved slightly for no
# recorded reason: 25.29 dB in v3's job (item S4c)
# vs 25.31 dB in v4's job (item S4d) -- a 0.02 dB
# move. P1a just passed the original gate with the
# alpha-0.85 blend, but P1b is independent of that
# result: it audits the MEASUREMENT itself.
#
# HELD-OUT IMAGE SET (the point of the audit): the
# scored images are a DIFFERENT set of analytic
# procedural scenes than the v4 selection scene --
# these scenes are HELD OUT relative to S4-S4d and
# P1a: no configuration was ever selected or tuned
# on them, so selection bias toward the one tuned
# scene is measurable. Five held-out still scenes
# (frame fixed; see the child for the closed-form
# definitions), chosen for different structure:
#   H1 rings   -- concentric radial rings (radial
#                 frequency content, curved edges)
#   H2 plaid   -- two crossing diagonal stripe
#                 fields (oriented frequencies,
#                 moire-prone)
#   H3 dotgrid -- a regular grid of discs (small
#                 repeated curved features)
#   H4 hbars   -- horizontal text-like bar rows
#                 (glyph-ish strokes rotated 90
#                 degrees vs the v4 scene's band,
#                 different row/stroke geometry)
#   H5 steps   -- quadrant step edges (one
#                 vertical, one horizontal) over a
#                 low-frequency sine field, with a
#                 fine checker in one quadrant
# The ORIGINAL v4 scene is ALSO rendered, but ONLY
# as a clearly-labeled REPLICATION leg for the
# baseline-move question (frames t=0/t=1, exactly
# as v3/v4 averaged); it is not part of the
# held-out set and no held-out conclusion uses it.
#
# TWO INPUT-GENERATION METHODS: every held-out
# image's low-res input is produced BOTH ways --
#   (a) point: the original method -- render the
#       closed-form scene directly at the input
#       resolution (point sampling);
#   (b) box: render the closed-form ground truth
#       at the OUTPUT resolution and BOX
#       (area-average) downsample it by the exact
#       factor 2 (2x2 block mean) to the input
#       resolution.
# Every route is scored under BOTH methods.
#
# ROUTES (all scored against the closed-form
# ground truth at the output resolution, with the
# SAME PSNR + 8x8 block-SSIM implementations as
# v4, so numbers stay comparable):
#   bilinear  -- torch bilinear upsample of the
#                low-res input (the baseline);
#   syophyte  -- the Syophyte v4 per-scale winners
#                (540p: EASU + RCAS sharpness 0.125;
#                720p: EASU + RCAS sharpness 0.5),
#                using the proven S4d/v4 EASU+RCAS
#                HIP kernels + harness structure;
#   blend085  -- the P1a winning blend: 0.85 * EASU
#                (at the same per-scale winning
#                sharpness) + 0.15 * bilinear.
#
# PAIRED DIFFERENCES: for each held-out image,
# scale and input method, the audit reports each
# route's PSNR/SSIM MINUS bilinear's on the SAME
# image and input method (paired deltas), then
# aggregates those deltas (mean, std, min, max, n)
# per scale and method -- not just pooled
# averages, which can hide per-image reversals.
#
# PER-PIXEL ERROR MAP AT 540p: for bilinear vs
# syophyte vs blend085, the per-pixel |error|
# (mean over channels of |got - ground truth|) is
# split into FLAT vs EDGE regions. The split is
# defined from the GROUND TRUTH alone: luma =
# mean(R,G,B) of the ground truth; gradient
# g = |dL/dx| + |dL/dy| (forward differences, last
# row/column zero-padded); a pixel is EDGE iff
# g >= 0.10 (EDGE_GRAD_THRESHOLD), else FLAT.
# Reported per image and pooled: mean and p95
# |error| in each region, plus the edge-pixel
# fraction -- i.e. where each route's error is
# concentrated.
#
# THE HEADLINE QUESTION, with the decision rule
# stated HERE, before any run: does the bilinear
# 540p baseline move (25.29 -> 25.31 dB, a move of
# 0.02 dB) reproduce across input-generation
# methods / held-out images (i.e. is it method /
# image noise), or does something systematic
# explain it? The audit computes:
#   R_point -- bilinear 540p PSNR on the ORIGINAL
#     v4 scene under the ORIGINAL point method,
#     averaged over frames t=0/t=1 (the exact
#     quantity v3 and v4 reported);
#   image spread -- std and range of bilinear
#     540p PSNR across the five held-out scenes
#     (per input method);
#   method delta -- |mean bilinear 540p PSNR
#     (point) - mean bilinear 540p PSNR (box)|
#     across the held-out scenes.
# VERDICT RULE (fixed in advance):
#   * "noise" -- R_point lands inside the
#     historical band [25.29, 25.31] widened by
#     0.03 dB on each side, AND at least one of
#     {image spread std, image range, method
#     delta} is >= 0.02 dB: baseline moves of the
#     observed size arise from image/method choice
#     alone, so the 0.02 dB move needs no other
#     explanation. The verdict reports the
#     measured spread.
#   * "systematic" -- R_point lands OUTSIDE the
#     widened band by more than 0.03 dB while the
#     measured image/method spreads are all below
#     0.02 dB: the same scene, method and metric
#     code no longer reproduces the historical
#     numbers, so a code/environment change
#     between the v3 and v4 jobs is the named
#     cause.
#   * "indeterminate" -- anything else, with the
#     reason spelled out from the measured values.
# The verdict changes NOTHING: no gate, catalog
# or library file is touched by this item.
#
# JUDGMENT CALLS (builder's, flagged for the
# reviewers): (1) the second downsample kernel is
# BOX (area-average); Lanczos was the other
# option in the spec and box was chosen because
# at the exact integer factor 2 it is the exact
# area average of the ground truth, with no
# ringing and no extra kernel constants to
# dispute. (2) Held-out scenes are stills (one
# frame): the audit question is per-image
# measurement variation, and the replication leg
# keeps the two-frame averaging v3/v4 used.
# (3) No timing stage: P1b is a measurement
# audit; route speed is already recorded by
# S4d/P1a and timing decides nothing here.
#
# House rules (mirror S4d/P1a): device verified
# by NAME (contains 5700 XT) AND arch (gcnArchName
# gfx1010, accepting the gfx1010:<features>
# suffix) in child AND harness module before
# measuring; LM Studio gate fail-closed (clear
# only on a well-formed HTTP 200 with no model
# loaded OR a definitive connection-refused on
# 127.0.0.1:1298; indeterminate aborts);
# environment header + GPU clock/power at start
# and end (explicit unavailable strings, never a
# bare None in RESULT_JSON, including the
# serialise-fallback path); PROGRESS lines
# (label/done/total/value); RESULT_JSON on every
# exit path; hipcc toolchain/compile/load stages
# mirroring S4d/P1a; children ONLY via
# subprocess.run; timeouts well under the 7200 s
# agent cap (parent soft deadline ~5400 s via
# CHILD_TIMEOUT_S = 5400, child soft deadline
# 4800 s, compile 900 s); stdlib-only parent;
# ASCII only; writes confined to the job run
# folder.
import hashlib
import json
import os
import platform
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
CHILD_TIMEOUT_S = 5400
START = time.time()
GPU_STATE_START = None

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
TEST_ROOT = BASE / "gfx1010-test"
TEST_VENV = TEST_ROOT / "venv-gfx1010"
RUN_DIR = TEST_ROOT / ("run-scaler-audit-" + time.strftime("%Y%m%d-%H%M%S"))
MODULE_NAME = "gfx1010_syophyte_audit.py"
KERNEL_NAME = "gfx1010_syophyte_audit.hip.cpp"
DLL_NAME = "gfx1010_syophyte_audit.dll"

CANDIDATE_VENVS = [
    BASE / "venv-rocm10",
    TEST_VENV,
    BASE / "igpu-test" / "venv-igpu",
]

HIPCC_CANDIDATE_RELS = [
    r"Lib\site-packages\_rocm_sdk_core\bin\hipcc.exe",
    r"Lib\site-packages\_rocm_sdk_core\bin\hipcc.bat",
    r"Scripts\hipcc.exe",
    r"Scripts\hipcc.bat",
]


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=scaler-measurement-audit done=%d "
          "total=%d value=%s" % (done, total, value),
          flush=True)


def file_size_or_none(path):
    try:
        return Path(path).stat().st_size
    except Exception:
        return None


def sha256_of_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(262144)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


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
# Copied from int8-speed-pass.py, which carries the
# fixed fail-closed version (same as S4d/P1a).

def lm_loaded_models():
    """Fail-closed LM Studio gate check. Returns
    (status, detail): "loaded" / "clear" /
    "indeterminate". Connection-refused on the
    loopback port counts as "clear" (LM Studio not
    running); every other failure is "indeterminate"
    and callers MUST abort on it."""
    import errno
    import socket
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


def hipcc_existence_probe():
    lines = []
    for v in CANDIDATE_VENVS:
        for rel in HIPCC_CANDIDATE_RELS:
            p = v / rel
            lines.append("    hipcc candidate: %s "
                         "(present=%s)"
                         % (p, p.is_file()))
    return lines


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
    log("  hipcc existence probe (bounded, "
        "parent-side; the child's stage 0 records "
        "--version + compiler evidence):")
    for ln in hipcc_existence_probe():
        log(ln)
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
        "The child verifies it by NAME + gcnArchName "
        "before any measurement and fails closed "
        "otherwise; indexes are never assumed.")
    log("  run dir (writable): %s" % RUN_DIR)
    log("  inputs: five HELD-OUT analytic procedural "
        "scenes (rings / plaid / dotgrid / hbars / "
        "steps), rendered closed-form at each "
        "resolution; low-res inputs by point "
        "sampling AND by box (area-average) "
        "downsampling of the ground truth; plus the "
        "original v4 scene as a labeled replication "
        "leg only. Scales: 960x540->1920x1080 and "
        "1280x720->2560x1440.")
    log("  ship targets: NONE -- P1b is report-only "
        "(no ship path, no catalog candidate, no "
        "gate changes). Harness module/DLL names: "
        "%s / %s" % (MODULE_NAME, DLL_NAME))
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
    silently. GPU state fields in the fallback are
    explicit unavailable strings, never bare None."""
    try:
        log("RESULT_JSON " + json.dumps(summary))
        return
    except Exception as e:
        log("  emit_result: full summary failed to "
            "serialise: %r" % (e,))
    try:
        log("RESULT_JSON " + json.dumps({
            "item": "P1b",
            "status": "blocked",
            "verdict": ("not-run: RESULT_JSON serialise "
                        "error in parent"),
            "gpu_state_start": (
                GPU_STATE_START or
                "unavailable: serialise fallback "
                "reached before the start GPU state "
                "was sampled"),
            "gpu_state_end": (
                "unavailable: serialise fallback "
                "reached before the end GPU state "
                "could be sampled")}))
    except Exception:
        print("RESULT_JSON status=blocked "
              "verdict=not-run: emit_result failed",
              flush=True)


# ---------------- the kernel source ----------------
# This exact text is written by the parent into the
# job run folder as gfx1010_syophyte_audit.hip.cpp,
# compiled there by the child with hipcc
# --offload-arch=gfx1010 into
# gfx1010_syophyte_audit.dll. The kernel math is
# v4's, byte-for-byte apart from symbol names and
# the ABI number (6): pass 1 FSR1 EASU with the
# EXACT published math (see the kernel comment);
# pass 2 RCAS per AMD's published ffx_fsr1.h.
# Images are interleaved FP32 RGB, row-major,
# values nominally in [0, 1].

KERNEL_CODE = r"""
// gfx1010_syophyte_audit.hip.cpp -- Syophyte Scaler v4
// v4 for the RX 5700 XT (gfx1010, RDNA1): an
// FSR-1-style spatial upscaler in two passes.
//
// Pass 1 (syophyte_audit_easu_kernel): FSR1 EASU
// with the EXACT published math of AMD's
// ffx_fsr1.h (FsrEasuF / FsrEasuTap /
// FsrEasuSet), transcribed for this item from
// the FidelityFX SDK / GPUOpen source and
// cross-checked against two independent ports
// of the same published code (full disclosure
// in the parent script header):
//   - 12 taps, published layout/naming:
//       b=( 0,-1)  c=( 1,-1)
//       e=(-1, 0)  f=( 0, 0)  g=( 1, 0)  h=( 2, 0)
//       i=(-1, 1)  j=( 0, 1)  k=( 1, 1)  l=( 2, 1)
//       n=( 0, 2)  o=( 1, 2)
//     f, g, j, k are the central 2x2.
//   - Per-tap luma L = g + 0.5 * (r + b).
//   - Direction/length via the four published
//     FsrEasuSet accumulations (bilinear
//     weights of the sub-pixel position; per
//     axis lenX = max(|lD-lC|, |lC-lB|),
//     dirX = lD-lB, ratio clamp(|dirX|/lenX,
//     0, 1) squared, weighted into len).
//   - len = (len * 0.5)^2; stretch =
//     dot(dir, dir) / max(|dir.x|, |dir.y|);
//     len2 = (1 + (stretch-1)*len, 1 - 0.5*len);
//     lob = 0.5 + ((1/4 - 0.04) - 0.5) * len;
//     clp = 1 / lob. ALL constants published.
//   - Tap weight: the published Lanczos-2
//     approximation wB = 0.4*d2 - 1,
//     wA = lob*d2 - 1, squares, wB =
//     1.5625*wB - 0.5625, w = wB * wA, with
//     d2 = min(dot(v, v), clp) after v is
//     rotated by dir and scaled by len2.
//   - Output aC / aW clamped per channel to
//     the min/max of f, g, j, k (dering).
//   - Only deviation: APrxLoRcpF1 /
//     APrxLoRsqF1 bit-trick approximations are
//     evaluated exactly (1/x, 1/sqrt(x)); the
//     quantities and constants are unchanged.
//     Zero-denominator / aW == 0 guards are
//     safety-only. No bilinear fallback: the
//     published code has none.
// Pass 2 (syophyte_audit_rcas_kernel): RCAS,
// UNCHANGED from v1 / S4 (the corrected stage
// math): per AMD's published ffx_fsr1.h
// (FsrRcas), per channel, RING taps only
// (b, d, f, h; centre excluded): hitMin /
// hitMax limiters (peakC = (10, -40) form),
// lobeRGB = max(-hitMin, hitMax), scalar lobe
// = max over channels, clamped to
// [-0.1875, 0]; ww = fmaxf(lobe * sharp_gain,
// -0.1875f) with sharp_gain = sharpness * 2
// (host launcher; default sharpness 0.5 ->
// gain 1.0), so denom = 4*ww + 1 >= 0.25;
// out = (ww*(b+d+f+h) + e) / (4*ww + 1),
// clamped to the per-channel ring min/max,
// then to [0, 1].
// Both kernels: one thread per output pixel,
// no shared memory, no wave intrinsics.
#include <hip/hip_runtime.h>
#include <math.h>

#ifdef _WIN32
#define SYO_EXPORT __declspec(dllexport)
#else
#define SYO_EXPORT
#endif

__device__ __forceinline__ int syo_clampi(int v,
        int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ float syo_px(
        const float* img, int w, int h, int x, int y,
        int c) {
    x = syo_clampi(x, 0, w - 1);
    y = syo_clampi(y, 0, h - 1);
    return img[((size_t)y * (size_t)w + (size_t)x)
               * 3 + c];
}

__device__ __forceinline__ float syo_luma12(
        const float* img, int w, int h, int x, int y) {
    // Published FsrEasuF cheap luma for the
    // direction work: L = g + 0.5 * (r + b).
    return syo_px(img, w, h, x, y, 1)
         + 0.5f * (syo_px(img, w, h, x, y, 0)
                 + syo_px(img, w, h, x, y, 2));
}

__device__ __forceinline__ void syo_easu_set(
        float* dirx, float* diry, float* len,
        float w, float lA, float lB, float lC,
        float lD, float lE) {
    // Published FsrEasuSet (ffx_fsr1.h), exact
    // constants: direction is the '+' diff;
    // length converts gradient reversal to 0,
    // smoothly to non-reversal at 1, shaped by
    // squaring, weighted by the bilinear weight
    // w of the sub-position. The published code
    // uses APrxLoRcpF1 (a low-precision
    // reciprocal approximation) for the two
    // divisions; v4 uses the exact 1/x of the
    // same quantities (see header disclosure).
    float lenX = fmaxf(fabsf(lD - lC),
                       fabsf(lC - lB));
    const float dirX = lD - lB;
    *dirx += dirX * w;
    float rX = 0.0f;
    if (lenX > 0.0f) {
        rX = fabsf(dirX) / lenX;
        rX = fminf(fmaxf(rX, 0.0f), 1.0f);
    }
    rX *= rX;
    *len += rX * w;
    float lenY = fmaxf(fabsf(lE - lC),
                       fabsf(lC - lA));
    const float dirY = lE - lA;
    *diry += dirY * w;
    float rY = 0.0f;
    if (lenY > 0.0f) {
        rY = fabsf(dirY) / lenY;
        rY = fminf(fmaxf(rY, 0.0f), 1.0f);
    }
    rY *= rY;
    *len += rY * w;
}

__device__ __forceinline__ float syo_tap_w(
        float ox, float oy, float dirx, float diry,
        float len2x, float len2y, float lob,
        float clp) {
    // Published FsrEasuTap (ffx_fsr1.h), exact
    // constants: rotate offset by direction,
    // anisotropy v *= len (component-wise),
    // d2 = min(dot(v, v), clp), then the
    // Lanczos-2 approximation without sin/rcp/
    // sqrt: (25/16 * (2/5 * x^2 - 1)^2 -
    // (25/16 - 1)) * (lob * x^2 - 1)^2, i.e.
    // wB = 0.4*d2 - 1; wA = lob*d2 - 1;
    // wB *= wB; wA *= wA;
    // wB = 1.5625*wB - 0.5625; w = wB * wA.
    const float vx0 = ox * dirx + oy * diry;
    const float vy0 = -ox * diry + oy * dirx;
    const float vx = vx0 * len2x;
    const float vy = vy0 * len2y;
    float d2 = vx * vx + vy * vy;
    d2 = fminf(d2, clp);
    float wB = 0.4f * d2 - 1.0f;
    float wA = lob * d2 - 1.0f;
    wB *= wB;
    wA *= wA;
    wB = 1.5625f * wB - 0.5625f;
    return wB * wA;
}

__global__ void syophyte_audit_easu_kernel(
        const float* __restrict__ In,
        float* __restrict__ Out,
        int iw, int ih, int ow, int oh, float scale) {
    const int ox = (int)(blockIdx.x * blockDim.x
                         + threadIdx.x);
    const int oy = (int)(blockIdx.y * blockDim.y
                         + threadIdx.y);
    if (ox >= ow || oy >= oh) return;
    // Published position mapping (FsrEasuCon +
    // FsrEasuF): pp = ip * (in/out) +
    // 0.5*(in/out) - 0.5; fp = floor(pp);
    // pp -= fp (sub-pixel position).
    const float fx = ((float)ox + 0.5f) / scale - 0.5f;
    const float fy = ((float)oy + 0.5f) / scale - 0.5f;
    const int bx = (int)floorf(fx);
    const int by = (int)floorf(fy);
    const float ppx = fx - (float)bx;
    const float ppy = fy - (float)by;
    // 12 taps, published layout/naming:
    //   b=( 0,-1)  c=( 1,-1)
    //   e=(-1, 0)  f=( 0, 0)  g=( 1, 0)  h=( 2, 0)
    //   i=(-1, 1)  j=( 0, 1)  k=( 1, 1)  l=( 2, 1)
    //   n=( 0, 2)  o=( 1, 2)
    const int txs[12] = {0, 1, -1, 0, 1, 2,
                         -1, 0, 1, 2, 0, 1};
    const int tys[12] = {-1, -1, 0, 0, 0, 0,
                         1, 1, 1, 1, 2, 2};
    float L[12];
    for (int t = 0; t < 12; t++) {
        L[t] = syo_luma12(In, iw, ih,
                          bx + txs[t], by + tys[t]);
    }
    const float Lb = L[0], Lc = L[1], Le = L[2];
    const float Lf = L[3], Lg = L[4], Lh = L[5];
    const float Li = L[6], Lj = L[7], Lk = L[8];
    const float Ll = L[9], Ln = L[10], Lo = L[11];
    // Direction + length: the four published
    // FsrEasuSet accumulations, weighted by the
    // bilinear weights of the sub-position.
    float dirx = 0.0f, diry = 0.0f, len = 0.0f;
    syo_easu_set(&dirx, &diry, &len,
                 (1.0f - ppx) * (1.0f - ppy),
                 Lb, Le, Lf, Lg, Lj);
    syo_easu_set(&dirx, &diry, &len,
                 ppx * (1.0f - ppy),
                 Lc, Lf, Lg, Lh, Lk);
    syo_easu_set(&dirx, &diry, &len,
                 (1.0f - ppx) * ppy,
                 Lf, Li, Lj, Lk, Ln);
    syo_easu_set(&dirx, &diry, &len,
                 ppx * ppy,
                 Lg, Lj, Lk, Ll, Lo);
    // Normalize with cleanup close to zero
    // (published: dirR < 1/32768 -> dir = (1,0);
    // published uses APrxLoRsqF1, v4 uses the
    // exact 1/sqrt of the same quantity).
    float dirR = dirx * dirx + diry * diry;
    if (dirR < (1.0f / 32768.0f)) {
        dirx = 1.0f;
        diry = 0.0f;
    } else {
        const float rsq = 1.0f / sqrtf(dirR);
        dirx *= rsq;
        diry *= rsq;
    }
    // Transform from {0 to 2} to {0 to 1} range,
    // and shape with square (published, exact).
    len = len * 0.5f;
    len *= len;
    // Stretch kernel {1.0 vert|horz, to
    // sqrt(2.0) on diagonal} (published, exact;
    // APrxLoRcpF1 replaced by exact division):
    // stretch = dot(dir, dir) /
    //           max(abs(dir.x), abs(dir.y)).
    const float mxd = fmaxf(fabsf(dirx),
                            fabsf(diry));
    float stretch = 1.0f;
    if (mxd > 0.0f) {
        stretch = (dirx * dirx + diry * diry) / mxd;
    }
    // Anisotropic length after rotation (published):
    // x := 1.0 lerp to 'stretch' on edges;
    // y := 1.0 lerp to 2x on edges.
    const float len2x = 1.0f + (stretch - 1.0f) * len;
    const float len2y = 1.0f + (-0.5f) * len;
    // Negative lobe (published, exact form):
    // lob = 0.5 + ((1/4 - 0.04) - 0.5) * len
    //     = 0.5 - 0.29 * len.
    const float lob = 0.5f
        + ((1.0f / 4.0f - 0.04f) - 0.5f) * len;
    // Clipping point = end of adjustable window.
    const float clp = 1.0f / lob;
    float aW = 0.0f;
    float aC[3] = {0.0f, 0.0f, 0.0f};
    for (int t = 0; t < 12; t++) {
        const float ofx = (float)txs[t] - ppx;
        const float ofy = (float)tys[t] - ppy;
        const float wgt = syo_tap_w(
            ofx, ofy, dirx, diry, len2x, len2y,
            lob, clp);
        aW += wgt;
        for (int c = 0; c < 3; c++) {
            aC[c] += wgt * syo_px(
                In, iw, ih, bx + txs[t],
                by + tys[t], c);
        }
    }
    float outv[3];
    for (int c = 0; c < 3; c++) {
        // Published dering clamp: min/max of the
        // 4 nearest taps f, g, j, k (positions
        // (0,0), (1,0), (0,1), (1,1)).
        const float f_ = syo_px(In, iw, ih, bx, by, c);
        const float g_ = syo_px(In, iw, ih, bx + 1, by, c);
        const float j_ = syo_px(In, iw, ih, bx, by + 1, c);
        const float k_ = syo_px(In, iw, ih, bx + 1, by + 1, c);
        const float mn = fminf(fminf(f_, g_),
                               fminf(j_, k_));
        const float mx = fmaxf(fmaxf(f_, g_),
                               fmaxf(j_, k_));
        // Safety guard only (never taken in the
        // published math, where aW > 0): if aW
        // were exactly 0, fall back to tap f.
        float v = (aW != 0.0f) ? (aC[c] / aW) : f_;
        outv[c] = fminf(fmaxf(v, mn), mx);
    }
    for (int c = 0; c < 3; c++) {
        Out[((size_t)oy * (size_t)ow + (size_t)ox)
            * 3 + c] = outv[c];
    }
}

__global__ void syophyte_audit_rcas_kernel(
        const float* __restrict__ In,
        float* __restrict__ Out,
        int w, int h, float sharp_gain) {
    const int x = (int)(blockIdx.x * blockDim.x
                        + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y
                        + threadIdx.y);
    if (x >= w || y >= h) return;
    float b[3], d[3], e[3], f[3], hh[3];
    for (int c = 0; c < 3; c++) {
        b[c] = syo_px(In, w, h, x, y - 1, c);
        d[c] = syo_px(In, w, h, x - 1, y, c);
        e[c] = syo_px(In, w, h, x, y, c);
        f[c] = syo_px(In, w, h, x + 1, y, c);
        hh[c] = syo_px(In, w, h, x, y + 1, c);
    }
    // RCAS per AMD's published ffx_fsr1.h
    // (FsrRcas), per channel, RING taps only
    // (b, d, f, hh): the centre e is excluded
    // from the limiters. mn4/mx4 are kept per
    // channel for the final ring clamp.
    // UNCHANGED from v1 (S4) -- the corrected
    // stage math.
    float mn4[3], mx4[3];
    float lobe = 0.0f;
    for (int c = 0; c < 3; c++) {
        mn4[c] = fminf(fminf(b[c], d[c]),
                       fminf(f[c], hh[c]));
        mx4[c] = fmaxf(fmaxf(b[c], d[c]),
                       fmaxf(f[c], hh[c]));
        const float hitMin = (mx4[c] > 0.0f)
            ? mn4[c] / (4.0f * mx4[c]) : 0.0f;
        const float hitMax = (10.0f - mx4[c])
            / (-40.0f + 4.0f * mn4[c]);
        const float lobeRGB = fmaxf(-hitMin, hitMax);
        if (c == 0 || lobeRGB > lobe) lobe = lobeRGB;
    }
    lobe = fminf(fmaxf(lobe, -0.1875f), 0.0f);
    const float ww = fmaxf(lobe * sharp_gain, -0.1875f);
    const float denom = 4.0f * ww + 1.0f;
    for (int c = 0; c < 3; c++) {
        float v = (ww * (b[c] + d[c] + f[c] + hh[c])
                   + e[c]) / denom;
        v = fminf(fmaxf(v, mn4[c]), mx4[c]);
        v = fminf(fmaxf(v, 0.0f), 1.0f);
        Out[((size_t)y * (size_t)w + (size_t)x)
            * 3 + c] = v;
    }
}

extern "C" SYO_EXPORT int gfx1010_syophyte_audit_abi(void) {
    return 6;
}

extern "C" SYO_EXPORT const char*
gfx1010_syophyte_audit_error_string(int code) {
    return hipGetErrorString((hipError_t)code);
}

// Host launcher. All pointers are HIP device
// pointers owned by the caller (torch tensors).
// stage 0 = EASU pass (In is iw x ih, Out is
// ow x oh, param = scale factor); stage 1 = RCAS
// pass (In and Out both w x h taken from iw/ih,
// param = sharpness in [0,1], host-mapped to a
// gain by the ONE mapping used everywhere in
// this file: gain = sharpness * 2, so the
// default sharpness 0.5 applies gain 1.0).
// stream is the caller's HIP stream.
extern "C" SYO_EXPORT int gfx1010_syophyte_audit_launch(
        int device, const void* in_ptr, void* out_ptr,
        int iw, int ih, int ow, int oh, int stage,
        float param, void* stream) {
    if (iw < 1 || ih < 1 || ow < 1 || oh < 1)
        return (int)hipErrorInvalidValue;
    hipError_t e = hipSetDevice(device);
    if (e != hipSuccess) return (int)e;
    hipStream_t st = (hipStream_t)stream;
    dim3 block(16, 16);
    if (stage == 0) {
        if (param <= 0.0f)
            return (int)hipErrorInvalidValue;
        dim3 grid((unsigned)((ow + 15) / 16),
                  (unsigned)((oh + 15) / 16));
        syophyte_audit_easu_kernel<<<grid, block, 0, st>>>(
            (const float*)in_ptr, (float*)out_ptr,
            iw, ih, ow, oh, param);
    } else if (stage == 1) {
        float sharp = param;
        if (sharp < 0.0f) sharp = 0.0f;
        if (sharp > 1.0f) sharp = 1.0f;
        const float gain = sharp * 2.0f;
        dim3 grid((unsigned)((iw + 15) / 16),
                  (unsigned)((ih + 15) / 16));
        syophyte_audit_rcas_kernel<<<grid, block, 0, st>>>(
            (const float*)in_ptr, (float*)out_ptr,
            iw, ih, gain);
    } else {
        return (int)hipErrorInvalidValue;
    }
    return (int)hipGetLastError();
}
"""


# ---------------- the deliverable module ----------------
# This exact text is written by the parent into the
# job run folder as gfx1010_syophyte_audit.py and
# imported from there for the tests. It is NEVER
# copied into site-packages by this job (P1b has
# no ship path).

MODULE_CODE = r"""
# gfx1010_syophyte_audit.py -- Syophyte Scaler blend harness for
# the RX 5700 XT (gfx1010, RDNA1), via the hand-
# written HIP kernels in gfx1010_syophyte_audit.dll
# (compiled by hipcc --offload-arch=gfx1010 from
# gfx1010_syophyte_audit.hip.cpp; kernel source + build
# log live in the job run folder that produced
# this module).
#
# Project library candidate for Cory's RX 5700 XT
# ROCm project (rolling queue PANEL TEST item P1b).
# An FSR-1-style spatial upscaler: pass 1 is a
# FSR1 EASU with the EXACT published math
# (12-tap gather, four FsrEasuSet direction/
# length accumulations, published stretch /
# len2 / lob / clp constants, Lanczos-2 tap
# weights, f/g/j/k dering clamp; only the
# APrxLo bit-trick reciprocals are evaluated
# exactly -- see scaler-measurement-audit.py);
# pass 2 is an RCAS contrast-adaptive sharpen
# per AMD's published ffx_fsr1.h (ring taps
# b/d/f/h only, per channel: negative lobe from
# the hitMin/hitMax limiters, clamped to
# [-0.1875, 0], scaled by gain = sharpness * 2
# -- at the default sharpness 0.5 the applied
# gain is 1.0 -- with the applied weight W
# bounded below at -0.1875 (W in [-0.1875, 0],
# denom = 4*W + 1 >= 0.25; the gain mapping
# itself does not change, only the applied
# weight is bounded, so at sharpness > 0.5
# the effective weight saturates at the RCAS
# limit), output clamped to the per-channel
# ring min/max, no new extrema).
# Proven in the harness job that built
# it against procedurally rendered ground truth
# at 960x540 -> 1920x1080 and 1280x720 ->
# 2560x1440; the measured PSNR / SSIM / timing
# numbers are in the catalog entry.
#
# Interface:
#   scaler = Gfx1010SyophyteAudit()  # verifies the
#       device by NAME (contains 5700) AND arch
#       (gcnArchName is gfx1010, optionally with
#       a :feature suffix, e.g. gfx1010:xnack-)
#       via torch, loads the DLL, checks its ABI;
#       fails closed otherwise, before any launch.
#   out = scaler.upscale(img, scale=2.0,
#       sharpness=0.5)
#       img: [H, W, 3] FP32 on the pinned device,
#       interleaved RGB, values in [0, 1].
#       Returns [H*scale, W*scale, 3] FP32 on the
#       same device. scale must be a positive
#       integer-valued factor the output dims
#       divide exactly (the harness proves 2.0).
#
# Requires: torch (the venv's ROCm build) and
# gfx1010_syophyte_audit.dll beside this module (or at
# an explicit dll_path).
import ctypes
import glob
import os
import site as _site

import torch

_DLL_NAME = "gfx1010_syophyte_audit.dll"
_ABI_EXPECTED = 6

# Per-scale winning configuration, keyed by
# OUTPUT resolution (width, height); the value
# is the RCAS sharpness for that scale, or None
# for EASU-only (RCAS off). This table is the
# v4 harness's PLACEHOLDER (the v3 default,
# sharpness 0.5 at both scales): when the v4
# job ships, its child REWRITES this exact
# line with the per-scale configurations its
# in-job selection measured and selected, so
# the shipped module encodes the winners. An
# explicit sharpness argument to upscale()
# always overrides this table.
_SCALE_CONFIG = {(1920, 1080): 0.5, (2560, 1440): 0.5}


def _register_sdk_bin_dirs():
    roots = []
    try:
        roots += _site.getsitepackages()
    except Exception:
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    roots.append(os.path.dirname(here))
    for r in roots:
        if not r:
            continue
        for d in glob.glob(
                os.path.join(r, "_rocm_sdk*", "bin")):
            if os.path.isdir(d):
                try:
                    os.add_dll_directory(d)
                except Exception:
                    pass


def _find_dll():
    here = os.path.dirname(os.path.abspath(__file__))
    p = os.path.join(here, _DLL_NAME)
    if os.path.isfile(p):
        return p
    try:
        roots = _site.getsitepackages()
    except Exception:
        roots = []
    for r in roots:
        p = os.path.join(r, _DLL_NAME)
        if os.path.isfile(p):
            return p
    return None


class Gfx1010SyophyteAudit:
    # Verified context: the HIP device is pinned
    # by name (contains 5700) AND arch (gfx1010)
    # through torch BEFORE the DLL is loaded, and
    # the DLL's ABI is checked before any launch.
    # Any failure raises; there is no fallback
    # device and no torch-ops re-implementation.

    def __init__(self, dll_path=None):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "torch reports no HIP/CUDA device; "
                "refusing to run")
        self.device_index = None
        self.device_name = None
        self.arch = None
        self.devices = []
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            arch = getattr(props, "gcnArchName", None)
            self.devices.append(
                {"index": i, "name": props.name,
                 "arch": arch})
            if "5700 XT" in props.name \
                    and (arch == "gfx1010"
                         or (isinstance(arch, str)
                             and arch.startswith(
                                 "gfx1010:"))):
                self.device_index = i
                self.device_name = props.name
                self.arch = arch
        if self.device_index is None:
            raise RuntimeError(
                "no HIP device named 5700 with arch "
                "gfx1010 (or gfx1010:<features>); "
                "refusing to use any other "
                "card (saw: %s)" % (self.devices,))
        _register_sdk_bin_dirs()
        path = dll_path or _find_dll()
        if not path or not os.path.isfile(path):
            raise RuntimeError(
                "%s not found beside the module or "
                "in site-packages" % _DLL_NAME)
        self.dll_path = os.path.abspath(path)
        lib = ctypes.CDLL(self.dll_path)
        VP = ctypes.c_void_p
        lib.gfx1010_syophyte_audit_abi.restype = ctypes.c_int
        lib.gfx1010_syophyte_audit_abi.argtypes = []
        lib.gfx1010_syophyte_audit_error_string.restype = \
            ctypes.c_char_p
        lib.gfx1010_syophyte_audit_error_string.argtypes = \
            [ctypes.c_int]
        lib.gfx1010_syophyte_audit_launch.restype = \
            ctypes.c_int
        lib.gfx1010_syophyte_audit_launch.argtypes = [
            ctypes.c_int, VP, VP,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_float, VP]
        self._lib = lib
        abi = lib.gfx1010_syophyte_audit_abi()
        if abi != _ABI_EXPECTED:
            raise RuntimeError(
                "gfx1010_syophyte_audit.dll ABI %s, "
                "expected %s" % (abi, _ABI_EXPECTED))
        self.abi = abi

    def _err(self, rc):
        try:
            s = self._lib.gfx1010_syophyte_audit_error_string(
                rc)
            return s.decode("utf-8", "replace") \
                if s else "unknown"
        except Exception:
            return "unknown"

    def _launch(self, src, dst, iw, ih, ow, oh,
                stage, param, stream):
        rc = self._lib.gfx1010_syophyte_audit_launch(
            self.device_index,
            ctypes.c_void_p(src.data_ptr()),
            ctypes.c_void_p(dst.data_ptr()),
            iw, ih, ow, oh, stage, float(param),
            ctypes.c_void_p(int(stream)))
        if rc != 0:
            raise RuntimeError(
                "gfx1010_syophyte_audit_launch stage=%d "
                "rc=%d (%s)" % (stage, rc,
                                self._err(rc)))

    def upscale(self, img, scale=2.0, sharpness=None):
        if not isinstance(img, torch.Tensor):
            raise TypeError("img is not a torch tensor")
        if img.dtype != torch.float32:
            raise TypeError(
                "img must be FP32, got %s" % img.dtype)
        if not img.is_cuda:
            raise TypeError("img is not on a HIP device")
        idx = img.device.index
        if idx is None:
            idx = torch.cuda.current_device()
        if idx != self.device_index:
            raise RuntimeError(
                "img is on device %s, not the pinned "
                "gfx1010 device %s"
                % (idx, self.device_index))
        if img.dim() != 3 or int(img.shape[2]) != 3:
            raise ValueError(
                "img must be [H, W, 3], got shape %s"
                % (tuple(img.shape),))
        ih, iw = int(img.shape[0]), int(img.shape[1])
        owf, ohf = iw * float(scale), ih * float(scale)
        if owf != int(owf) or ohf != int(ohf) \
                or int(owf) < 1 or int(ohf) < 1:
            raise ValueError(
                "scale %s does not give integer "
                "output dims for %dx%d"
                % (scale, iw, ih))
        ow, oh = int(owf), int(ohf)
        if sharpness is None:
            # v4 per-scale selection: the winning
            # configuration for this OUTPUT
            # resolution (None = EASU-only).
            sharpness = _SCALE_CONFIG.get(
                (ow, oh), 0.5)
        dev = torch.device("cuda", self.device_index)
        img = img.contiguous()
        stream = torch.cuda.current_stream(
            self.device_index).cuda_stream
        mid = torch.empty((oh, ow, 3),
                          dtype=torch.float32, device=dev)
        out = torch.empty((oh, ow, 3),
                          dtype=torch.float32, device=dev)
        self._launch(img, mid, iw, ih, ow, oh, 0,
                     float(scale), stream)
        if sharpness is None:
            return mid
        self._launch(mid, out, ow, oh, ow, oh, 1,
                     float(sharpness), stream)
        return out

    def upscale_easu_only(self, img, scale=2.0,
                          _timing=False):
        # EASU pass ONLY (no RCAS): returns the
        # remap output, for stage attribution in
        # the v4 harness (quality records carry
        # EASU-only metrics per scale/frame).
        # _timing=True is the internal timing
        # route ONLY: it skips the validation
        # upscale below (whose full EASU+RCAS
        # pass would otherwise be timed and then
        # discarded) and validates the input and
        # output dims directly, so the timed work
        # is exactly the stage-0 launch. The
        # default quality path is unchanged.
        if _timing:
            if not isinstance(img, torch.Tensor):
                raise TypeError(
                    "img is not a torch tensor")
            if img.dtype != torch.float32:
                raise TypeError(
                    "img must be FP32, got %s"
                    % img.dtype)
            if not img.is_cuda:
                raise TypeError(
                    "img is not on a HIP device")
            idx = img.device.index
            if idx is None:
                idx = torch.cuda.current_device()
            if idx != self.device_index:
                raise RuntimeError(
                    "img is on device %s, not the "
                    "pinned gfx1010 device %s"
                    % (idx, self.device_index))
            if img.dim() != 3 \
                    or int(img.shape[2]) != 3:
                raise ValueError(
                    "img must be [H, W, 3], got "
                    "shape %s"
                    % (tuple(img.shape),))
            ih, iw = int(img.shape[0]), \
                int(img.shape[1])
            owf, ohf = iw * float(scale), \
                ih * float(scale)
            if owf != int(owf) or ohf != int(ohf) \
                    or int(owf) < 1 or int(ohf) < 1:
                raise ValueError(
                    "scale %s does not give integer "
                    "output dims for %dx%d"
                    % (scale, iw, ih))
            ow, oh = int(owf), int(ohf)
        else:
            full = self.upscale(img, scale=scale,
                                sharpness=0.5)
            # Re-run stage 0 alone into a fresh
            # tensor (upscale() above validates
            # the input; this second launch is
            # the EASU output).
            ih, iw = int(img.shape[0]), \
                int(img.shape[1])
            ow, oh = int(full.shape[1]), \
                int(full.shape[0])
        dev = torch.device("cuda", self.device_index)
        stream = torch.cuda.current_stream(
            self.device_index).cuda_stream
        mid = torch.empty((oh, ow, 3),
                          dtype=torch.float32, device=dev)
        self._launch(img.contiguous(), mid, iw, ih,
                     ow, oh, 0, float(scale), stream)
        return mid
"""




# ---------------- the child ----------------
# Runs INSIDE the gfx1010 venv (torch + numpy
# available). Stage 0 toolchain -> stage 1 compile
# -> stage 1b load + smoke -> stage 2 AUDIT:
# held-out scenes x both input methods x routes,
# paired deltas, 540p flat/edge error split, and
# the baseline-move analysis (replication leg on
# the original v4 scene). NO timing stage, NO
# ship, NO catalog. Writes its results JSON after
# every stage; verdicts on every exit path.

CHILD_CODE = r"""
# scaler_audit_child.py -- child of
# scaler-measurement-audit.py (item P1b). Runs
# inside the gfx1010 venv (torch + numpy
# available). Report-only measurement audit.
import hashlib
import importlib.util
import json
import math
import os
import shutil
import site
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SEED = 20261209
SOFT_DEADLINE_S = 4800
COMPILE_TIMEOUT_S = 900
TOOL_TIMEOUT_S = 120

# Scales: (label, in_w, in_h, out_w, out_h).
SCALES = [
    ("540p-to-1080p", 960, 540, 1920, 1080),
    ("720p-to-1440p", 1280, 720, 2560, 1440),
]
SCALE_FACTOR = 2.0

# v4's per-scale WINNING configurations (item
# S4d selection): the Syophyte route and the EASU
# side of the blend use exactly these.
WINNING_SHARPNESS = {
    "540p-to-1080p": 0.125,
    "720p-to-1440p": 0.5,
}

# The P1a winning blend: alpha * EASU + (1-alpha)
# * bilinear, alpha = 0.85 (P1a catalog candidate,
# recorded under the ORIGINAL gate in P1a's job).
BLEND_ALPHA = 0.85

ROUTES = ["bilinear", "syophyte", "blend085"]
INPUT_METHODS = ["point", "box"]

# Flat/edge split for the 540p error map, defined
# from the ground truth alone (parent header):
# luma = mean(R,G,B); g = |dL/dx| + |dL/dy|
# (forward differences, last row/column zero);
# EDGE iff g >= EDGE_GRAD_THRESHOLD.
EDGE_GRAD_THRESHOLD = 0.10

# The historical bilinear 540p baseline values
# whose 0.02 dB move this audit explains (parent
# header): v3's job (S4c) reported 25.29 dB, v4's
# job (S4d) reported 25.31 dB, each the bilinear
# PSNR on the original scene averaged over
# frames t=0/t=1 under the point method.
HIST_BILINEAR_540P = {"v3_db": 25.29, "v4_db": 25.31,
                      "move_db": 0.02, "band_pad_db": 0.03}

HELDOUT_SCENES = ["rings", "plaid", "dotgrid",
                  "hbars", "steps"]

T0 = time.time()


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=scaler-measurement-audit "
          "done=%d total=%d value=%s"
          % (done, total, value), flush=True)


def deadline_hit():
    return time.time() - T0 > SOFT_DEADLINE_S


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_capture(exe, args, timeout_s, cwd=None):
    # argv-form only; stdin DEVNULL; bounded
    # timeout via subprocess.run.
    try:
        p = subprocess.run(
            [str(exe)] + list(args), capture_output=True,
            text=True, stdin=subprocess.DEVNULL,
            timeout=timeout_s,
            cwd=str(cwd) if cwd else None)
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


def stats_of(vals):
    # Mean / std (population) / min / max / n for a
    # list of floats; empty list -> explicit None
    # fields inside the child's results JSON only
    # (the parent's RESULT_JSON never carries
    # these raw).
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "std": None,
                "min": None, "max": None}
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / n
    return {"n": n, "mean": mean, "std": math.sqrt(var),
            "min": min(vals), "max": max(vals)}


# ---------------- the original v4 scene ----------------
# Byte-identical to the scene in syophyte-scaler-v4.py
# / scaler-blend-sweep.py, so the REPLICATION leg
# measures the same quantity v3/v4 reported. Used
# ONLY for the baseline-move replication; it is NOT
# part of the held-out set.

def render_original_scene(np, w, h, frame):
    xs = (np.arange(w, dtype=np.float64)
          + 0.5) / float(w)
    ys = (np.arange(h, dtype=np.float64)
          + 0.5) / float(h)
    xx, yy = np.meshgrid(xs, ys)
    img = np.empty((h, w, 3), dtype=np.float64)
    img[:, :, 0] = 0.15 + 0.55 * xx
    img[:, :, 1] = 0.15 + 0.55 * yy
    img[:, :, 2] = 0.65 - 0.35 * xx + 0.15 * yy
    # checkerboard, top-left quadrant
    cell = 1.0 / 24.0
    chk = ((np.floor(xx / cell)
            + np.floor(yy / cell)) % 2) == 0
    quad = (xx < 0.5) & (yy < 0.45)
    m = chk & quad
    img[m] = (0.92, 0.90, 0.85)
    m2 = (~chk) & quad
    img[m2] = (0.08, 0.09, 0.12)
    # text-like bars, top-right band
    band = (xx >= 0.55) & (yy >= 0.06) & (yy < 0.40)
    row_h = 1.0 / 18.0
    rows = np.floor(yy / row_h)
    in_row = (yy - rows * row_h) < row_h * 0.62
    glyph_w = 1.0 / 160.0
    glyphs = np.floor(xx / glyph_w)
    stroke = (glyphs % 5) != 4
    jitter = ((rows * 7) % 3) * glyph_w * 0.5
    stroke = stroke & (((xx + jitter) % (glyph_w * 5))
                       < glyph_w * 3.4)
    tm = band & in_row & stroke
    img[tm] = (0.95, 0.95, 0.95)
    bm = band & ~(in_row & stroke)
    img[bm] = (0.10, 0.12, 0.30)
    # diagonal edge, lower half
    dm = (yy >= 0.55) & ((0.7 * xx + 0.3 * yy) > 0.52)
    img[dm] = (0.85, 0.35, 0.10)
    dm2 = (yy >= 0.55) & ((0.7 * xx + 0.3 * yy) <= 0.52)
    img[dm2] = (0.10, 0.45, 0.55)
    # disc, lower-left
    dx = xx - 0.22
    dy = (yy - 0.72) * (float(w) / float(h))
    disc = (dx * dx + dy * dy) < 0.045
    img[disc] = (0.95, 0.80, 0.15)
    # moving block, lower-right
    bx = 0.60 + 0.06 * float(frame)
    by = 0.62 + 0.03 * float(frame)
    blk = (np.abs(xx - bx) < 0.055) \
        & (np.abs(yy - by) < 0.075)
    img[blk] = (0.98, 0.98, 0.98)
    blk_in = (np.abs(xx - bx) < 0.035) \
        & (np.abs(yy - by) < 0.050)
    img[blk_in] = (0.05, 0.05, 0.05)
    return np.ascontiguousarray(
        np.clip(img, 0.0, 1.0).astype(np.float32))


# ---------------- the held-out scenes ----------------
# Five analytic procedural scenes, closed-form in
# NORMALISED coordinates, HELD OUT relative to
# S4-S4d/P1a (parent header). Rendering at the
# output size IS the ground truth; the point input
# renders the same function at the input size; the
# box input area-averages the ground truth.
# Stills: no frame parameter (builder's judgment
# call, parent header). All deterministic; no RNG.

def render_heldout(np, scene, w, h):
    xs = (np.arange(w, dtype=np.float64)
          + 0.5) / float(w)
    ys = (np.arange(h, dtype=np.float64)
          + 0.5) / float(h)
    xx, yy = np.meshgrid(xs, ys)
    img = np.empty((h, w, 3), dtype=np.float64)
    if scene == "rings":
        # Concentric radial rings about an
        # off-centre point: radial frequency
        # content + curved edges everywhere.
        dx = xx - 0.38
        dy = (yy - 0.46) * (float(w) / float(h))
        r = np.sqrt(dx * dx + dy * dy)
        ring = 0.5 + 0.5 * np.sin(
            2.0 * np.pi * 26.0 * r)
        img[:, :, 0] = 0.15 + 0.75 * ring
        img[:, :, 1] = 0.20 + 0.60 * (0.5 + 0.5
                       * np.sin(2.0 * np.pi * 26.0 * r
                                + 1.1))
        img[:, :, 2] = 0.75 - 0.45 * ring + 0.15 * yy
    elif scene == "plaid":
        # Two crossing diagonal stripe fields:
        # oriented frequencies, moire-prone when
        # point-sampled.
        s1 = np.sin(2.0 * np.pi * (17.0 * xx
                                   + 6.0 * yy))
        s2 = np.sin(2.0 * np.pi * (-9.0 * xx
                                   + 21.0 * yy))
        img[:, :, 0] = 0.5 + 0.38 * s1
        img[:, :, 1] = 0.5 + 0.38 * s2
        img[:, :, 2] = 0.5 + 0.30 * s1 * s2
    elif scene == "dotgrid":
        # Regular grid of discs on a smooth
        # gradient: small repeated curved
        # features.
        img[:, :, 0] = 0.12 + 0.30 * xx
        img[:, :, 1] = 0.12 + 0.30 * yy
        img[:, :, 2] = 0.35 + 0.20 * (1.0 - xx)
        cu = (xx * 14.0) % 1.0 - 0.5
        cv = (yy * 9.0) % 1.0 - 0.5
        d2 = cu * cu + cv * cv
        disc = d2 < 0.09
        img[disc] = (0.93, 0.88, 0.70)
        ringm = (d2 >= 0.09) & (d2 < 0.16)
        img[ringm] = (0.10, 0.10, 0.10)
    elif scene == "hbars":
        # Horizontal text-like bars: rows of
        # short horizontal strokes (the v4 scene's
        # text band rotated 90 degrees, different
        # row height / stroke pattern).
        img[:, :, 0] = 0.10
        img[:, :, 1] = 0.12
        img[:, :, 2] = 0.28
        row_h = 1.0 / 13.0
        rows = np.floor(yy / row_h)
        in_row = (yy - rows * row_h) < row_h * 0.55
        seg_w = 1.0 / 90.0
        segs = np.floor(xx / seg_w)
        jitter = ((rows * 5) % 4) * seg_w * 0.4
        stroke = ((xx + jitter) % (seg_w * 6)) \
            < seg_w * 3.9
        stroke = stroke & ((segs + rows) % 7 != 3)
        tm = in_row & stroke & (yy > 0.05) \
            & (yy < 0.95)
        img[tm] = (0.96, 0.96, 0.94)
    elif scene == "steps":
        # Quadrant step edges (vertical at
        # x = 0.37, horizontal at y = 0.58) over a
        # low-frequency sine field, fine checker
        # (cell 1/48) in the top-right quadrant.
        base = 0.45 + 0.25 * np.sin(
            2.0 * np.pi * (2.0 * xx + 1.0 * yy))
        img[:, :, 0] = base
        img[:, :, 1] = 0.40 + 0.25 * np.sin(
            2.0 * np.pi * (1.0 * xx - 2.0 * yy))
        img[:, :, 2] = 0.55 - 0.20 * base
        img[xx >= 0.37] += 0.22
        img[yy >= 0.58] -= 0.15
        cell = 1.0 / 48.0
        chk = ((np.floor(xx / cell)
                + np.floor(yy / cell)) % 2) == 0
        quad = (xx >= 0.55) & (yy < 0.40)
        img[quad & chk] = (0.90, 0.85, 0.80)
        img[quad & ~chk] = (0.15, 0.15, 0.20)
    else:
        raise ValueError("unknown held-out scene %r"
                         % (scene,))
    return np.ascontiguousarray(
        np.clip(img, 0.0, 1.0).astype(np.float32))


def box_downsample(np, gt, iw, ih):
    # Exact area average at the integer factor 2:
    # the ground truth is rendered at (2*iw, 2*ih),
    # so each input pixel is the mean of its 2x2
    # ground-truth block, per channel.
    h, w, _ = gt.shape
    if w != 2 * iw or h != 2 * ih:
        raise ValueError(
            "box downsample needs gt exactly 2x "
            "the input size, got %s for %dx%d"
            % (gt.shape, iw, ih))
    g = gt.astype(np.float64).reshape(ih, 2, iw, 2, 3)
    return np.ascontiguousarray(
        g.mean(axis=(1, 3)).astype(np.float32))


# ---------------- quality metrics ----------------
# PSNR + 8x8 block-SSIM: the SAME implementations
# as v4 / P1a, so numbers are comparable.

def psnr(np, got, ref):
    mse = float(np.mean(
        (got.astype(np.float64)
         - ref.astype(np.float64)) ** 2))
    if mse <= 0.0:
        return float("inf")
    return 10.0 * math.log10(1.0 / mse)


def block_ssim(np, got, ref, block=8):
    # Simple SSIM: non-overlapping block x block
    # windows, per channel, standard constants for
    # data range 1.0 (C1 = 0.01^2, C2 = 0.03^2).
    h, w, _ = got.shape
    hb, wb = h // block, w // block
    g = got[:hb * block, :wb * block].astype(np.float64)
    r = ref[:hb * block, :wb * block].astype(np.float64)
    g = g.reshape(hb, block, wb, block, 3)
    r = r.reshape(hb, block, wb, block, 3)
    mg = g.mean(axis=(1, 3))
    mr = r.mean(axis=(1, 3))
    vg = g.var(axis=(1, 3))
    vr = r.var(axis=(1, 3))
    cov = ((g - mg[:, None, :, None, :])
           * (r - mr[:, None, :, None, :])).mean(
               axis=(1, 3))
    c1, c2 = 0.0001, 0.0009
    s = ((2 * mg * mr + c1) * (2 * cov + c2)) \
        / ((mg ** 2 + mr ** 2 + c1) * (vg + vr + c2))
    return float(np.mean(s))


def quality(np, got, ref):
    return {"psnr_db": psnr(np, got, ref),
            "ssim": block_ssim(np, got, ref),
            "mae": float(np.mean(np.abs(
                got.astype(np.float64)
                - ref.astype(np.float64))))}


def error_split(np, got, ref):
    # Per-pixel |error| (mean over channels) split
    # flat vs edge by the GROUND-TRUTH gradient
    # (definition + threshold in the parent
    # header). Returns per-region mean / p95 of
    # the |error| map and the edge fraction.
    err = np.mean(np.abs(
        got.astype(np.float64)
        - ref.astype(np.float64)), axis=2)
    luma = ref.astype(np.float64).mean(axis=2)
    gx = np.zeros_like(luma)
    gy = np.zeros_like(luma)
    gx[:, :-1] = np.abs(luma[:, 1:] - luma[:, :-1])
    gy[:-1, :] = np.abs(luma[1:, :] - luma[:-1, :])
    g = gx + gy
    edge = g >= EDGE_GRAD_THRESHOLD
    flat = ~edge
    out = {"edge_grad_threshold": EDGE_GRAD_THRESHOLD,
           "edge_pixel_fraction": float(
               np.mean(edge.astype(np.float64)))}
    for name, mask in (("flat", flat), ("edge", edge)):
        vals = err[mask]
        if vals.size:
            out[name + "_mean_abs_err"] = float(
                np.mean(vals))
            out[name + "_p95_abs_err"] = float(
                np.percentile(vals, 95))
            out[name + "_pixels"] = int(vals.size)
        else:
            out[name + "_mean_abs_err"] = None
            out[name + "_p95_abs_err"] = None
            out[name + "_pixels"] = 0
    out["overall_mean_abs_err"] = float(np.mean(err))
    return out


# ---------------- stage 0: toolchain ----------------

HIPCC_RELS = [
    r"Lib\site-packages\_rocm_sdk_core\bin\hipcc.exe",
    r"Lib\site-packages\_rocm_sdk_core\bin\hipcc.bat",
    r"Scripts\hipcc.exe",
    r"Scripts\hipcc.bat",
    r"bin\hipcc.exe",
]


def find_toolchain(expect_root, base_dir):
    # Bounded, logged search, mirroring item 8 /
    # S4d / P1a: the gfx1010 venv FIRST, then the
    # sibling project venvs. Every candidate
    # checked is recorded.
    searched = []
    roots = [("gfx1010 venv (under test)", expect_root),
             ("sibling venv-rocm10",
              base_dir / "venv-rocm10"),
             ("sibling igpu venv",
              base_dir / "igpu-test" / "venv-igpu")]
    found = None
    found_origin = None
    for label, root in roots:
        for rel in HIPCC_RELS:
            p = root / rel
            searched.append({"path": str(p),
                             "origin": label,
                             "present": p.is_file()})
            if found is None and p.is_file():
                found = p
                found_origin = label
        sp = root / "Lib" / "site-packages"
        if sp.is_dir():
            try:
                for p in sorted(sp.glob(
                        "_rocm_sdk*/bin/hipcc*")):
                    searched.append(
                        {"path": str(p), "origin": label,
                         "present": p.is_file()})
                    if found is None and p.is_file():
                        found = p
                        found_origin = label
            except Exception as e:
                searched.append(
                    {"path": str(sp) + " (glob failed)",
                     "origin": label,
                     "present": False,
                     "error": "%r" % (e,)})
    info = {"hipcc": str(found) if found else None,
            "hipcc_origin": found_origin,
            "searched": searched,
            "hipcc_version": None,
            "hipcc_version_rc": None,
            "compiler_evidence": {}}
    if found is None:
        return info
    rc, out = run_capture(found, ["--version"],
                          TOOL_TIMEOUT_S)
    info["hipcc_version_rc"] = rc
    info["hipcc_version"] = (out or "").strip()[:2000]
    log("  hipcc --version (rc=%s):" % rc)
    for ln in (out or "").strip().splitlines()[:12]:
        log("    %s" % ln.rstrip())
    ev = {}
    sdk_core = None
    for parent in found.parents:
        if parent.name.startswith("_rocm_sdk"):
            sdk_core = parent
            break
    if sdk_core is not None:
        for rel in (r"lib\llvm\bin\clang++.exe",
                    r"lib\llvm\bin\amdclang++.exe",
                    r"lib\llvm\bin\clang.exe",
                    r"lib\llvm\bin\amdclang.exe",
                    r"bin\clang++.exe"):
            p = sdk_core / rel
            ev[str(p)] = p.is_file()
    ev["shutil.which(cl)"] = shutil.which("cl")
    ev["shutil.which(clang++)"] = shutil.which("clang++")
    ev["shutil.which(clang)"] = shutil.which("clang")
    info["compiler_evidence"] = ev
    for kk, vv in ev.items():
        log("  compiler evidence: %s -> %s" % (kk, vv))
    try:
        spec = importlib.util.find_spec(
            "torch.utils.cpp_extension")
        info["cpp_extension_available"] = spec is not None
    except Exception as e:
        info["cpp_extension_available"] = False
        info["cpp_extension_error"] = "%r" % (e,)
    log("  torch.utils.cpp_extension available: %s "
        "(evidence only; not the load route)"
        % info.get("cpp_extension_available"))
    return info


def main():
    env_dir = sys.argv[1]
    out_path = sys.argv[2]
    run_dir = Path(sys.argv[3])
    module_name = sys.argv[4]
    kernel_name = sys.argv[5]
    dll_name = sys.argv[6]
    base_dir = Path(sys.argv[7])
    expect_root = Path(env_dir).resolve()
    log("scaler audit child env_dir=%s" % env_dir)
    log("run dir: %s" % run_dir)
    state = {"env_dir": env_dir,
             "run_dir": str(run_dir),
             "tests": {},
             "quality": [],
             "paired_deltas": {},
             "error_map_540p": {},
             "replication": {},
             "baseline_analysis": {},
             "heldout_scenes": HELDOUT_SCENES,
             "input_methods": INPUT_METHODS,
             "routes": ROUTES,
             "blend_alpha": BLEND_ALPHA,
             "winning_sharpness": WINNING_SHARPNESS,
             "edge_grad_threshold": EDGE_GRAD_THRESHOLD,
             "historical_bilinear_540p": HIST_BILINEAR_540P,
             "ship": {"attempted": False,
                      "shipped": False,
                      "reason": ("P1b is report-only: "
                                 "no ship path, no "
                                 "catalog candidate, "
                                 "no gate changes; "
                                 "nothing is copied "
                                 "anywhere and no "
                                 "existing library "
                                 "file is modified, "
                                 "on any path"),
                      "targets": None},
             "catalog_candidate": None}

    def save():
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1)
        os.replace(tmp, out_path)

    save()

    import numpy as np
    state["numpy_version"] = np.__version__

    try:
        import torch
        import torch.nn.functional as TF
    except Exception as e:
        state["fatal"] = ("torch unavailable in the "
                          "gfx1010 venv: %r" % (e,))
        state["verdict"] = ("not-run: %s"
                             % state["fatal"])
        save()
        log("FATAL: %s" % state["fatal"])
        return 21
    state["torch_version"] = torch.__version__
    try:
        state["hip_version"] = torch.version.hip
    except Exception:
        state["hip_version"] = None
    tfile = Path(torch.__file__).resolve()
    try:
        tfile.relative_to(expect_root)
        state["torch_under_venv"] = True
    except ValueError:
        state["torch_under_venv"] = False
    log("torch %s hip %s (under venv: %s)"
        % (state["torch_version"], state["hip_version"],
           state["torch_under_venv"]))
    save()

    # ---------- device gate (before anything) -----
    if not torch.cuda.is_available():
        state["fatal"] = ("torch reports no HIP/CUDA "
                          "device available")
        state["verdict"] = ("not-run: %s"
                            % state["fatal"])
        save()
        log("FATAL: %s" % state["fatal"])
        return 21
    dev_index = None
    dev_name = None
    devices = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        arch = getattr(props, "gcnArchName", None)
        devices.append({"index": i, "name": props.name,
                        "arch": arch})
        if "5700 XT" in props.name and (
                arch == "gfx1010"
                or (isinstance(arch, str)
                    and arch.startswith("gfx1010:"))):
            dev_index = i
            dev_name = props.name
    state["devices_seen"] = devices
    if dev_index is None:
        state["fatal"] = ("no HIP device named 5700 "
                          "with arch gfx1010 (or "
                          "gfx1010:<features>); saw %s"
                          % (devices,))
        state["verdict"] = ("not-run: %s"
                            % state["fatal"])
        save()
        log("FATAL: %s" % state["fatal"])
        return 21
    torch.cuda.set_device(dev_index)
    state["device"] = {"index": dev_index,
                       "name": dev_name,
                       "arch": "gfx1010",
                       "arch_confirmed": True}
    log("device gate: pinned HIP device %d: %s "
        "(gcnArchName gfx1010 confirmed)"
        % (dev_index, dev_name))
    save()
    progress(1, 7, "device-verified")

    # ---------- stage 0: toolchain ----------------
    log("--- stage 0: toolchain check (hipcc) ---")
    tc = find_toolchain(expect_root, base_dir)
    state["toolchain"] = tc
    for s in tc["searched"]:
        log("  searched: %s (present=%s)"
            % (s["path"], s["present"]))
    save()
    if tc["hipcc"] is None:
        state["blocked_reason"] = (
            "hipcc not available: bounded search of "
            "the gfx1010 venv ROCm tree and the "
            "sibling project venvs found no hipcc; "
            "searched locations are recorded in "
            "toolchain.searched")
        state["tests"] = {
            "toolchain": {"pass": False,
                          "blocked": True},
            "compile": {"pass": False,
                        "not_run": "no hipcc"},
            "audit": {"pass": False,
                      "not_run": "no hipcc"}}
        state["verdict"] = (
            "blocked: hipcc not available -- %s. "
            "Audit not run; nothing shipped (P1b "
            "never ships). Searched: %s"
            % (state["blocked_reason"],
               [s["path"] for s in tc["searched"]
                if not s["present"]][:24]))
        save()
        log("RESULT: %s" % state["verdict"])
        progress(6, 7, "toolchain-blocked")
        return 0
    log("  hipcc: %s (origin: %s)"
        % (tc["hipcc"], tc["hipcc_origin"]))
    state["tests"]["toolchain"] = {
        "pass": True, "hipcc": tc["hipcc"],
        "origin": tc["hipcc_origin"]}
    save()
    progress(2, 7, "toolchain-ok")

    # ---------- stage 1: compile ------------------
    log("--- stage 1: compile kernel for gfx1010 ---")
    src_path = run_dir / kernel_name
    dll_path = run_dir / dll_name
    if not src_path.is_file():
        state["fatal"] = ("kernel source missing: %s"
                          % src_path)
        state["verdict"] = ("not-run: %s"
                            % state["fatal"])
        save()
        log("FATAL: %s" % state["fatal"])
        return 14
    state["kernel_file"] = {
        "path": str(src_path),
        "size": src_path.stat().st_size,
        "sha256": sha256_file(src_path)}
    log("kernel source: %s (%d bytes, sha256 %s)"
        % (src_path, state["kernel_file"]["size"],
           state["kernel_file"]["sha256"]))
    compile_args = ["-shared", "--offload-arch=gfx1010",
                    "-O2", "-o", str(dll_path),
                    str(src_path)]
    log("+ %s %s" % (tc["hipcc"],
                     " ".join(compile_args)))
    c_rc, c_out = run_capture(tc["hipcc"], compile_args,
                              COMPILE_TIMEOUT_S,
                              cwd=run_dir)
    build_log_path = run_dir / "hipcc-build.log"
    build_log_path.write_text(
        "command: %s %s\nrc: %s\n%s"
        % (tc["hipcc"], " ".join(compile_args), c_rc,
           c_out or ""), encoding="utf-8")
    compile_rec = {"rc": c_rc,
                   "args": compile_args,
                   "hipcc": tc["hipcc"],
                   "build_log": str(build_log_path),
                   "log_tail": (c_out or "")[-4000:],
                   "dll": None,
                   "arch_marker_in_dll": None}
    log("  hipcc rc=%s; build log tail:" % c_rc)
    for ln in (c_out or "").strip().splitlines()[-20:]:
        log("    %s" % ln.rstrip())
    if c_rc != 0 or not dll_path.is_file():
        compile_rec["pass"] = False
        state["tests"]["compile"] = compile_rec
        state["tests"]["audit"] = {
            "pass": False, "not_run": "compile failed"}
        state["verdict"] = (
            "FAIL: hipcc compile failed (rc=%s); "
            "kernel not built, audit not run, "
            "nothing shipped. Build log: %s"
            % (c_rc, build_log_path))
        save()
        log("RESULT: %s" % state["verdict"])
        progress(6, 7, "compile-failed")
        return 0
    dll_bytes = dll_path.read_bytes()
    compile_rec["dll"] = {
        "path": str(dll_path),
        "size": len(dll_bytes),
        "sha256": sha256_bytes(dll_bytes)}
    compile_rec["arch_marker_in_dll"] = \
        b"gfx1010" in dll_bytes
    log("  DLL: %s (%d bytes, sha256 %s); gfx1010 "
        "fatbin marker in DLL bytes: %s"
        % (dll_path, len(dll_bytes),
           compile_rec["dll"]["sha256"],
           compile_rec["arch_marker_in_dll"]))
    compile_rec["pass"] = True
    state["tests"]["compile"] = compile_rec
    save()
    progress(3, 7, "compile-done")

    # ---------- stage 1b: load + smoke ------------
    log("--- stage 1b: load route (ctypes DLL) + "
        "smoke launch on the pinned device ---")
    module_path = run_dir / module_name
    if not module_path.is_file():
        state["fatal"] = ("loader module missing: %s"
                          % module_path)
        state["verdict"] = ("not-run: %s"
                            % state["fatal"])
        save()
        log("FATAL: %s" % state["fatal"])
        return 14
    state["module_file"] = {
        "path": str(module_path),
        "size": module_path.stat().st_size,
        "sha256": sha256_file(module_path)}
    load_rec = {"route": ("ctypes.CDLL of the hipcc-"
                          "built DLL + extern C host "
                          "launchers, raw torch "
                          "device pointers, torch "
                          "current HIP stream"),
                "pass": False}
    scaler = None
    try:
        spec = importlib.util.spec_from_file_location(
            "gfx1010_syophyte_audit", str(module_path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        scaler = mod.Gfx1010SyophyteAudit(
            dll_path=str(dll_path))
        load_rec["module_device"] = {
            "index": scaler.device_index,
            "name": scaler.device_name,
            "arch": scaler.arch}
        load_rec["dll_path"] = scaler.dll_path
        load_rec["abi"] = scaler.abi
        dev = torch.device("cuda", dev_index)
        tiny = torch.rand((27, 48, 3), device=dev)
        out_s = scaler.upscale(tiny, scale=2.0,
                               sharpness=0.5)
        torch.cuda.synchronize()
        load_rec["smoke"] = {
            "in_shape": [27, 48, 3],
            "out_shape": [int(out_s.shape[0]),
                          int(out_s.shape[1]),
                          int(out_s.shape[2])],
            "finite": bool(torch.all(torch.isfinite(
                out_s)).item()),
            "range_ok": bool(
                float(out_s.min()) >= 0.0
                and float(out_s.max()) <= 1.0)}
        load_rec["pass"] = bool(
            load_rec["smoke"]["finite"]
            and load_rec["smoke"]["range_ok"]
            and load_rec["smoke"]["out_shape"]
            == [54, 96, 3])
        log("  load route OK: module pinned device "
            "%s (%s), DLL %s, ABI %s; smoke %s"
            % (scaler.device_index,
               scaler.device_name, scaler.dll_path,
               scaler.abi, load_rec["smoke"]))
    except Exception as e:
        load_rec["error"] = "%r" % (e,)
        log("  load route FAILED: %r" % (e,))
    state["tests"]["load_route"] = load_rec
    save()
    if not load_rec["pass"]:
        state["blocked_reason"] = (
            "no load route verified: the hipcc-built "
            "DLL did not load / smoke-launch through "
            "the ctypes route: %s"
            % load_rec.get("error",
                           load_rec.get("smoke")))
        state["tests"]["audit"] = {
            "pass": False,
            "not_run": "load route unverified"}
        state["verdict"] = (
            "blocked: %s. The scaler was NOT "
            "re-implemented in torch ops for the "
            "EASU side; audit not run, nothing "
            "shipped." % state["blocked_reason"])
        save()
        log("RESULT: %s" % state["verdict"])
        progress(6, 7, "load-route-blocked")
        return 0
    progress(4, 7, "load-route-ok")

    # ---------- stage 2: the audit ----------------
    log("--- stage 2: AUDIT -- held-out scenes x "
        "input methods (point + box) x routes "
        "(bilinear / syophyte per-scale winner / "
        "blend085), paired deltas vs bilinear, "
        "540p flat/edge error split; then the "
        "replication leg on the original scene ---")
    dev = torch.device("cuda", dev_index)

    def bilinear_t(low_t, ow, oh):
        x = low_t.permute(2, 0, 1).unsqueeze(0)
        y = TF.interpolate(
            x, size=(oh, ow), mode="bilinear",
            align_corners=False)
        return y.squeeze(0).permute(1, 2, 0)

    def run_routes(low, iw, ih, ow, oh, sharp):
        low_t = torch.from_numpy(low).to(dev)
        easu_t = scaler.upscale(
            low_t, scale=SCALE_FACTOR,
            sharpness=sharp)
        bil_t = bilinear_t(low_t, ow, oh)
        blend_t = (BLEND_ALPHA * easu_t
                   + (1.0 - BLEND_ALPHA) * bil_t) \
            .clamp(0.0, 1.0)
        torch.cuda.synchronize()
        return {"bilinear": bil_t.float().cpu().numpy(),
                "syophyte": easu_t.float().cpu().numpy(),
                "blend085": blend_t.float().cpu().numpy()}

    # Accumulators for the paired-delta aggregates
    # and the pooled 540p error split.
    delta_acc = {}
    pool_acc = {}
    for method in INPUT_METHODS:
        for route in ("syophyte", "blend085"):
            pool_acc[(method, route)] = {
                "flat_sum": 0.0, "flat_n": 0,
                "edge_sum": 0.0, "edge_n": 0}
        pool_acc[(method, "bilinear")] = {
            "flat_sum": 0.0, "flat_n": 0,
            "edge_sum": 0.0, "edge_n": 0}

    def pool_add(method, route, es, np):
        # Recompute region sums from the per-image
        # record's means and pixel counts (exact:
        # mean * count), so the pooled split needs
        # no second pass over the pixels.
        acc = pool_acc[(method, route)]
        acc["flat_sum"] += (es["flat_mean_abs_err"]
                            or 0.0) * es["flat_pixels"]
        acc["flat_n"] += es["flat_pixels"]
        acc["edge_sum"] += (es["edge_mean_abs_err"]
                            or 0.0) * es["edge_pixels"]
        acc["edge_n"] += es["edge_pixels"]

    audit_complete = True
    for (label, iw, ih, ow, oh) in SCALES:
        if deadline_hit():
            log("  audit stopped: soft deadline")
            audit_complete = False
            break
        sharp = WINNING_SHARPNESS[label]
        for scene in HELDOUT_SCENES:
            if deadline_hit():
                log("  audit stopped mid-scale: "
                    "soft deadline")
                audit_complete = False
                break
            gt = render_heldout(np, scene, ow, oh)
            inputs = {
                "point": render_heldout(
                    np, scene, iw, ih),
                "box": box_downsample(np, gt, iw, ih)}
            for method in INPUT_METHODS:
                outs = run_routes(
                    inputs[method], iw, ih, ow, oh,
                    sharp)
                rec = {"scale": label,
                       "scene": scene,
                       "held_out": True,
                       "input_method": method,
                       "input_description": (
                           "closed-form scene "
                           "rendered directly at "
                           "%dx%d (point sampling)"
                           % (iw, ih)
                           if method == "point" else
                           "2x2 box (area-average) "
                           "downsample of the "
                           "%dx%d ground truth"
                           % (ow, oh)),
                       "in": [iw, ih],
                       "out": [ow, oh],
                       "winning_sharpness": sharp,
                       "routes": {}}
                for route in ROUTES:
                    rec["routes"][route] = quality(
                        np, outs[route], gt)
                bq = rec["routes"]["bilinear"]
                rec["paired_deltas_vs_bilinear"] = {}
                for route in ("syophyte", "blend085"):
                    rq = rec["routes"][route]
                    d = {
                        "psnr_db": rq["psnr_db"]
                        - bq["psnr_db"],
                        "ssim": rq["ssim"] - bq["ssim"]}
                    rec["paired_deltas_vs_bilinear"][
                        route] = d
                    key = (label, method, route)
                    delta_acc.setdefault(
                        key, {"psnr_db": [],
                              "ssim": []})
                    delta_acc[key]["psnr_db"].append(
                        d["psnr_db"])
                    delta_acc[key]["ssim"].append(
                        d["ssim"])
                if label == "540p-to-1080p":
                    rec["error_split"] = {}
                    for route in ROUTES:
                        es = error_split(
                            np, outs[route], gt)
                        rec["error_split"][route] = es
                        pool_add(method, route, es, np)
                state["quality"].append(rec)
                log("  %s scene %s method %s: "
                    "bilinear PSNR %.3f SSIM %.5f; "
                    "syophyte dPSNR %+.3f dSSIM "
                    "%+.5f; blend085 dPSNR %+.3f "
                    "dSSIM %+.5f"
                    % (label, scene, method,
                       bq["psnr_db"], bq["ssim"],
                       rec["paired_deltas_vs_bilinear"]
                       ["syophyte"]["psnr_db"],
                       rec["paired_deltas_vs_bilinear"]
                       ["syophyte"]["ssim"],
                       rec["paired_deltas_vs_bilinear"]
                       ["blend085"]["psnr_db"],
                       rec["paired_deltas_vs_bilinear"]
                       ["blend085"]["ssim"]))
                save()
        if not audit_complete:
            break

    # Paired-delta aggregates: mean + spread of the
    # per-image deltas, per scale / method / route.
    paired = {}
    for (label, method, route), acc in sorted(
            delta_acc.items()):
        paired.setdefault(label, {}).setdefault(
            method, {})[route] = {
                "psnr_db": stats_of(acc["psnr_db"]),
                "ssim": stats_of(acc["ssim"])}
    state["paired_deltas"] = paired

    # Pooled 540p error split per method / route.
    pooled = {}
    for (method, route), acc in sorted(
            pool_acc.items()):
        if acc["flat_n"] == 0 and acc["edge_n"] == 0:
            continue
        pooled.setdefault(method, {})[route] = {
            "flat_mean_abs_err": (
                acc["flat_sum"] / acc["flat_n"]
                if acc["flat_n"] else None),
            "edge_mean_abs_err": (
                acc["edge_sum"] / acc["edge_n"]
                if acc["edge_n"] else None),
            "flat_pixels": acc["flat_n"],
            "edge_pixels": acc["edge_n"],
            "edge_grad_threshold":
                EDGE_GRAD_THRESHOLD,
            "note": ("pooled over the five held-out "
                     "scenes at 540p under this "
                     "input method; p95 is reported "
                     "per image in quality[] "
                     "error_split, not pooled. The "
                     "pooled flat/edge means are "
                     "dominated by the high-edge-"
                     "fraction scenes (rings/plaid), "
                     "so the split is read scene-"
                     "dependently")}
    state["error_map_540p"] = pooled
    save()
    progress(5, 7, "heldout-audit-done")

    # ---------- replication leg -------------------
    log("--- replication leg: ORIGINAL v4 scene, "
        "frames t=0/t=1, bilinear at 540p under "
        "BOTH input methods (the v3/v4 quantity "
        "was point-method, frame-averaged) ---")
    replication = {}
    if audit_complete and not deadline_hit():
        (label, iw, ih, ow, oh) = SCALES[0]
        for method in INPUT_METHODS:
            per_frame = []
            for frame in (0, 1):
                gt = render_original_scene(
                    np, ow, oh, frame)
                if method == "point":
                    low = render_original_scene(
                        np, iw, ih, frame)
                else:
                    low = box_downsample(
                        np, gt, iw, ih)
                outs = run_routes(
                    low, iw, ih, ow, oh,
                    WINNING_SHARPNESS[label])
                q = quality(np, outs["bilinear"], gt)
                per_frame.append(q["psnr_db"])
                log("  replication frame %d method "
                    "%s: bilinear 540p PSNR %.4f dB"
                    % (frame, method, q["psnr_db"]))
            replication[method] = {
                "per_frame_psnr_db": per_frame,
                "avg_psnr_db": sum(per_frame)
                / len(per_frame)}
        state["replication"] = replication
        save()
    else:
        log("  replication leg skipped: audit "
            "incomplete or soft deadline hit")
        audit_complete = False

    # ---------- baseline-move analysis ------------
    log("--- baseline-move analysis (decision rule "
        "fixed in the parent header) ---")
    analysis = {"historical": HIST_BILINEAR_540P}
    verdict_kind = "indeterminate"
    verdict_reason = ("audit incomplete; the "
                      "baseline question cannot be "
                      "answered from a partial run")
    if audit_complete and replication.get("point"):
        r_point = replication["point"]["avg_psnr_db"]
        bil_540 = {}
        for method in INPUT_METHODS:
            vals = [rec["routes"]["bilinear"]
                    ["psnr_db"]
                    for rec in state["quality"]
                    if rec["scale"] == "540p-to-1080p"
                    and rec["input_method"] == method]
            bil_540[method] = stats_of(vals)
        method_delta = abs(
            bil_540["point"]["mean"]
            - bil_540["box"]["mean"])
        spread_std = bil_540["point"]["std"]
        spread_range = (bil_540["point"]["max"]
                        - bil_540["point"]["min"])
        spread_std_box = bil_540["box"]["std"]
        spread_range_box = (bil_540["box"]["max"]
                            - bil_540["box"]["min"])
        band_lo = HIST_BILINEAR_540P["v3_db"] \
            - HIST_BILINEAR_540P["band_pad_db"]
        band_hi = HIST_BILINEAR_540P["v4_db"] \
            + HIST_BILINEAR_540P["band_pad_db"]
        in_band = band_lo <= r_point <= band_hi
        beyond_band = (r_point < band_lo - 0.03
                       or r_point > band_hi + 0.03)
        near_band_outside = (not in_band
                             and not beyond_band)
        spread_big = (spread_std
                      >= HIST_BILINEAR_540P["move_db"]
                      or spread_range
                      >= HIST_BILINEAR_540P["move_db"]
                      or spread_std_box
                      >= HIST_BILINEAR_540P["move_db"]
                      or spread_range_box
                      >= HIST_BILINEAR_540P["move_db"]
                      or method_delta
                      >= HIST_BILINEAR_540P["move_db"])
        analysis.update({
            "replication_point_avg_db": r_point,
            "replication_box_avg_db":
                replication["box"]["avg_psnr_db"],
            "heldout_bilinear_540p": bil_540,
            "image_spread_std_db_point": spread_std,
            "image_spread_range_db_point":
                spread_range,
            "image_spread_std_db_box":
                spread_std_box,
            "image_spread_range_db_box":
                spread_range_box,
            "method_delta_db": method_delta,
            "band_widened": [band_lo, band_hi],
            "replication_in_band": in_band,
            "replication_beyond_band_by_more_"
            "than_0p03_db": beyond_band,
            "replication_outside_band_within_"
            "0p03_db": near_band_outside,
            "spread_at_least_the_move": spread_big})
        if in_band and spread_big:
            verdict_kind = "noise"
            verdict_reason = (
                "the replication leg reproduces "
                "the historical quantity (R_point "
                "%.3f dB, inside the widened band "
                "[%.2f, %.2f]), while the bilinear "
                "540p baseline itself moves by far "
                "more than 0.02 dB across held-out "
                "images (point std %.3f dB, range "
                "%.3f dB; box std %.3f dB, range "
                "%.3f dB) and across input methods "
                "(point-vs-box mean delta %.3f dB): "
                "a 0.02 dB move is method/image "
                "noise"
                % (r_point, band_lo, band_hi,
                   spread_std, spread_range,
                   spread_std_box, spread_range_box,
                   method_delta))
        elif beyond_band and not spread_big:
            verdict_kind = "systematic"
            verdict_reason = (
                "the replication leg does NOT "
                "reproduce the historical quantity "
                "(R_point %.3f dB, outside the "
                "widened band [%.2f, %.2f] by more "
                "than 0.03 dB) while the measured "
                "image/method spreads are all "
                "below the 0.02 dB move (point std "
                "%.3f dB, range %.3f dB; box std "
                "%.3f dB, range %.3f dB; method "
                "delta %.3f dB): named cause -- a "
                "code/environment change between "
                "the v3 and v4 jobs shifted the "
                "measurement itself"
                % (r_point, band_lo, band_hi,
                   spread_std, spread_range,
                   spread_std_box, spread_range_box,
                   method_delta))
        elif near_band_outside:
            verdict_reason = (
                "outside the widened band but "
                "within 0.03 dB of it: R_point "
                "%.3f dB is outside the widened "
                "band [%.2f, %.2f] yet not beyond "
                "it by more than 0.03 dB, so the "
                "fixed rule's systematic condition "
                "is not met; point image spread "
                "std %.3f dB, range %.3f dB; box "
                "std %.3f dB, range %.3f dB; "
                "method delta %.3f dB -- the "
                "audit does not force a call"
                % (r_point, band_lo, band_hi,
                   spread_std, spread_range,
                   spread_std_box, spread_range_box,
                   method_delta))
        else:
            verdict_reason = (
                "mixed evidence: R_point %.3f dB "
                "(in widened band [%.2f, %.2f]: %s); "
                "point image spread std %.3f dB, "
                "range %.3f dB; box std %.3f dB, "
                "range %.3f dB; method delta %.3f "
                "dB -- the fixed rule's noise and "
                "systematic conditions are not "
                "cleanly met, so the audit does "
                "not force a call"
                % (r_point, band_lo, band_hi,
                   in_band, spread_std, spread_range,
                   spread_std_box, spread_range_box,
                   method_delta))
    analysis["verdict_kind"] = verdict_kind
    analysis["verdict_reason"] = verdict_reason
    state["baseline_analysis"] = analysis
    state["tests"]["audit"] = {
        "pass": bool(audit_complete),
        "complete": bool(audit_complete),
        "heldout_records": len(state["quality"]),
        "heldout_records_expected":
            len(SCALES) * len(HELDOUT_SCENES)
            * len(INPUT_METHODS),
        "note": ("report-only audit: pass means "
                 "the audit ran completely, NOT "
                 "that any route beat any gate; "
                 "P1b has no gate")}
    if audit_complete:
        state["verdict"] = (
            "AUDIT COMPLETE: baseline move = %s "
            "-- %s. Held-out paired deltas, the "
            "540p flat/edge error split and all "
            "per-image records are in quality[] / "
            "paired_deltas / error_map_540p. "
            "Report-only: no gate, catalog or "
            "library file changed."
            % (verdict_kind, verdict_reason))
    else:
        state["verdict"] = (
            "AUDIT INCOMPLETE (soft deadline or "
            "earlier stop): %d of %d held-out "
            "records; baseline verdict = %s. "
            "Report-only: nothing shipped, no "
            "gate changed."
            % (len(state["quality"]),
               len(SCALES) * len(HELDOUT_SCENES)
               * len(INPUT_METHODS), verdict_kind))
    save()
    progress(6, 7, "audit-done")
    log("RESULT: %s" % state["verdict"])
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(13)

"""


# ---------------- parent main ----------------

def main():
    global GPU_STATE_START
    log("=== SCALER MEASUREMENT AUDIT: RX 5700 XT "
        "(gfx1010) -- PANEL TEST item P1b ===")
    log("  Report-only audit: five HELD-OUT "
        "analytic scenes (different from the v4 "
        "selection scene), low-res inputs by point "
        "sampling AND box downsampling, routes "
        "bilinear / Syophyte v4 per-scale winners / "
        "P1a blend alpha 0.85, paired deltas vs "
        "bilinear, 540p flat/edge error split, and "
        "the bilinear-baseline-move analysis. No "
        "ship path, no catalog, no gate changes.")
    progress(0, TOTAL_STAGES, "start")

    # ---- stage 1: LM Studio gate (fail-closed) ----
    lm_status, lm_detail = lm_loaded_models()
    if lm_status != "clear":
        verdict = ("not-run: LM Studio gate: %s: %s"
                   % (lm_status, lm_detail))
        log("ABORT: %s" % verdict)
        try:
            GPU_STATE_START = log_gpu_state("start")
        except Exception as e:
            GPU_STATE_START = (
                "unavailable: GPU clock/power "
                "sampling raised on the LM-abort "
                "path: %r" % (e,))
            log("  GPU clock/power: %s"
                % GPU_STATE_START)
        try:
            gpu_end = log_gpu_state("end")
        except Exception as e:
            gpu_end = (
                "unavailable: GPU clock/power "
                "sampling raised on the LM-abort "
                "path: %r" % (e,))
            log("  GPU clock/power: %s" % gpu_end)
        emit_result({"item": "P1b",
                     "status": "aborted"
                     if lm_status == "loaded"
                     else "blocked",
                     "verdict": verdict,
                     "gpu_state_start": GPU_STATE_START,
                     "gpu_state_end": gpu_end})
        return 0
    log("  LM Studio gate: clear (no model loaded)")
    progress(1, TOTAL_STAGES, "lm-gate-clear")

    # ---- stage 2: env header + GPU state start ----
    print_env_header()
    GPU_STATE_START = log_gpu_state("start")
    progress(2, TOTAL_STAGES, "env-header-done")

    venv_py = TEST_VENV / "Scripts" / "python.exe"
    if not venv_py.is_file():
        verdict = ("not-run: gfx1010 test venv python "
                   "not found at %s -- nothing tested"
                   % venv_py)
        log("RESULT: %s" % verdict)
        gpu_end = log_gpu_state("end")
        emit_result({"item": "P1b", "status": "blocked",
                     "verdict": verdict,
                     "gpu_state_start": GPU_STATE_START,
                     "gpu_state_end": gpu_end})
        return 0

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    kernel_path = RUN_DIR / KERNEL_NAME
    kernel_path.write_text(KERNEL_CODE, encoding="utf-8")
    log("  kernel source written to run folder: %s "
        "(%d bytes)" % (kernel_path,
                        kernel_path.stat().st_size))
    module_path = RUN_DIR / MODULE_NAME
    module_path.write_text(MODULE_CODE, encoding="utf-8")
    log("  module written to run folder: %s (%d bytes)"
        % (module_path, module_path.stat().st_size))
    child_path = RUN_DIR / "scaler_audit_child.py"
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    out_path = RUN_DIR / "scaler-audit-results.json"
    log("run dir: %s" % RUN_DIR)
    log("+ %s %s" % (venv_py, child_path))
    progress(3, TOTAL_STAGES, "child-launching")
    rc, child_out = run_capture(
        venv_py,
        [str(child_path), str(TEST_VENV),
         str(out_path), str(RUN_DIR), MODULE_NAME,
         KERNEL_NAME, DLL_NAME, str(BASE)],
        CHILD_TIMEOUT_S)
    if child_out:
        log(child_out)
    log("child exit %s" % rc)
    progress(5, TOTAL_STAGES, "child-done")

    gpu_end = log_gpu_state("end")
    state = None
    if out_path.is_file():
        try:
            state = json.loads(
                out_path.read_text(encoding="utf-8"))
        except Exception as e:
            log("results file unreadable: %r" % (e,))
    if state:
        log("--- summary ---")
        if state.get("device"):
            log("device: %s (index %s, arch %s)"
                % (state["device"].get("name"),
                   state["device"].get("index"),
                   state["device"].get("arch")))
        tc = state.get("toolchain") or {}
        log("toolchain: hipcc=%s origin=%s"
            % (tc.get("hipcc"), tc.get("hipcc_origin")))
        log("tests: %s"
            % {k: v.get("pass")
               for k, v in state.get("tests",
                                     {}).items()})
        for qrec in state.get("quality", []):
            bq = (qrec.get("routes") or {}).get(
                "bilinear") or {}
            log("  audit %s scene %s method %s: "
                "bilinear PSNR %s dB, SSIM %s"
                % (qrec.get("scale"), qrec.get("scene"),
                   qrec.get("input_method"),
                   bq.get("psnr_db"), bq.get("ssim")))
        if not state.get("quality"):
            log("  audit: no records (child exited "
                "before the audit stage produced any)")
        ba = state.get("baseline_analysis") or {}
        log("baseline analysis: kind=%s reason=%s"
            % (ba.get("verdict_kind"),
               ba.get("verdict_reason")))
        log("ship: %s" % state.get("ship"))
        if state.get("verdict"):
            log("verdict: %s" % state["verdict"])
        if state.get("fatal"):
            log("fatal: %s" % state["fatal"])
        if state.get("blocked_reason"):
            log("blocked_reason: %s"
                % state["blocked_reason"])
        log("results: %s" % out_path)
    verdict = (state or {}).get(
        "verdict",
        "not-run: child produced no verdict "
        "(exit %s)" % rc)
    status = "done"
    if (state or {}).get("fatal") \
            or (state or {}).get("blocked_reason"):
        status = "blocked"
    elif not (state or {}).get("verdict", "") \
            .startswith("AUDIT COMPLETE"):
        status = "failed"
    summary = {"item": "P1b", "status": status,
               "verdict": verdict,
               "job_id": RUN_DIR.name,
               "date": time.strftime("%Y-%m-%d"),
               "run_dir": str(RUN_DIR),
               "results_file": str(out_path),
               "gpu_state_start": GPU_STATE_START,
               "gpu_state_end": gpu_end}
    if state:
        summary["tests"] = {
            k: v.get("pass")
            for k, v in state.get("tests", {}).items()}
        summary["ship"] = state.get("ship")
        summary["catalog_candidate"] = None
        summary["device"] = state.get("device")
        summary["toolchain"] = {
            "hipcc": (state.get("toolchain") or {})
            .get("hipcc"),
            "hipcc_origin": (state.get("toolchain")
                             or {}).get("hipcc_origin"),
            "hipcc_version": (state.get("toolchain")
                              or {}).get("hipcc_version")}
        summary["quality"] = state.get("quality")
        summary["paired_deltas"] = state.get(
            "paired_deltas")
        summary["error_map_540p"] = state.get(
            "error_map_540p")
        summary["replication"] = state.get(
            "replication")
        summary["baseline_analysis"] = state.get(
            "baseline_analysis")
    emit_result(summary)
    progress(7, TOTAL_STAGES, "done")
    log("=== SCALER MEASUREMENT AUDIT DONE "
        "(status=%s) ===" % status)
    return 0 if rc == 0 else rc


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        try:
            emit_result({
                "item": "P1b", "status": "blocked",
                "verdict": ("not-run: parent crashed "
                            "before completion; see "
                            "traceback above"),
                "gpu_state_start": (
                    GPU_STATE_START or
                    "unavailable: parent crashed "
                    "before the start GPU clock/power "
                    "state could be sampled"),
                "gpu_state_end": (
                    "unavailable: parent crashed "
                    "before the end GPU clock/power "
                    "state could be sampled")})
        except Exception:
            pass
        sys.exit(13)
