# upscale-coprocessor.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) rolling
# queue, OFF-LABEL item E1 -- the 5700 XT as an
# UPSCALE COPROCESSOR SERVICE. Split pipeline,
# synthetic + headless only (no game host, no
# interactive host).
#
# WHAT THIS IS: the SPEED SET just finished.
# Item S4d (syophyte-scaler-v4.py) built Syophyte
# Scaler v4 -- hand-written HIP EASU (exact
# published FSR1) + RCAS kernels for gfx1010 --
# and measured: 720p->1440p clears bilinear with
# RCAS sharpness 0.5; at 540p->1080p the best
# configuration is sharpness 0.125 (PSNR 0.033 dB
# short of bilinear, SSIM wins). Nothing shipped
# from S4d. E1 reuses those kernels VERBATIM
# (KERNEL_CODE and MODULE_CODE below are copied
# unchanged from syophyte-scaler-v4.py) in a new
# role: a coprocessor service.
#
# PIPELINE: low-res frames are produced on the
# RENDER SIDE and upscaled on the 5700 XT.
#   - Upscale side (mandatory): the RX 5700 XT,
#     pinned BY NAME (contains 5700 XT) AND arch
#     (gcnArchName gfx1010 or gfx1010:<features>)
#     in the child AND in the reused v4 module,
#     before any measurement.
#   - Render side (preferred): the RX 9070 XT as
#     a second torch device in the SAME child
#     process, pinned BY NAME (contains 9070 XT)
#     AND arch (gfx1201 or gfx1201:<features>),
#     and actually driven (alloc + compute +
#     readback probe) before it is used.
#   - FALLBACK, LABELLED: if the 9070 XT does not
#     enumerate with that name+arch, or cannot be
#     driven from the gfx1010 venv torch, frames
#     are produced on the CPU and EVERY record
#     (render_side.mode, quality[], timing[],
#     the verdict) says so. A two-GPU pipeline is
#     never faked.
#   - HONEST SCENE NOTE: the analytic scene is
#     the byte-identical S4 numpy function, so it
#     is evaluated on the CPU by definition; when
#     the 9070 XT is the render side, the low-res
#     frame buffer is materialised on that card
#     (upload + clamp + contiguous there) before
#     transfer. That distinction is recorded in
#     render_side.scene_evaluation, never blurred.
#
# PER-SCALE CONFIGURATION (from S4d, fixed here
# BEFORE any run): 1280x720 -> 2560x1440 uses
# RCAS sharpness 0.5; 960x540 -> 1920x1080 uses
# RCAS sharpness 0.125. The child always passes
# sharpness explicitly, so the reused module's
# placeholder per-scale table is never relied on.
#
# TRANSFER ROUTE (stated, then measured): when
# the render side is a GPU device, staged
# device->host->device copies -- render-side
# tensor .to(cpu), then host tensor .to(5700 XT);
# when the render side is the CPU fallback, the
# route is host->device only (CPU tensor
# .to(5700 XT)) and every record labels it so.
# No direct peer-to-peer path is claimed or
# attempted. Reported per scale, median of 15
# reps after 5 warmups, frame 0:
#   kernel_ms              HIP-event time of the
#                          v4 upscale launch alone,
#                          input resident on the
#                          5700 XT;
#   transfer_ms            wall-clock staged
#                          transfer alone;
#   coprocessor_e2e_ms     transfer + kernel in
#                          one wall-clock pass;
#   same_card_ms           the comparison arm:
#                          frame materialised on
#                          the 5700 XT itself and
#                          upscaled there (HIP
#                          events, same warmup /
#                          reps) -- no transfer
#                          exists in that arm, so
#                          e2e minus same-card IS
#                          the coprocessor
#                          overhead, as a number.
#
# QUALITY: same analytic scene / ground truth /
# metrics as S4 (scene + metric code inserted
# byte-identical from syophyte-scaler-v4.py),
# scored through the coprocessor route vs
# bilinear at both scales, frames t=0/t=1, with
# S4d numbers carried as s4d_originals context.
# The transfer is also proven pixel-exact: the
# transferred tensor on the 5700 XT must be
# bit-identical (torch.equal) to the source
# frame materialised directly on the 5700 XT
# from the same CPU data, AND the coprocessor
# output must be bit-identical to upscaling
# that directly-materialised tensor. A False
# on either comparison fails the quality test
# and blocks any non-walled success verdict.
# NO SHIP GATE AND NO CATALOG ENTRY: nothing is
# copied anywhere, ship is None and
# catalog_candidate is None on every path. The
# claim is the pipeline + timing, not new
# quality.
#
# VERDICT BARS -- DEFINED HERE, BEFORE ANY
# MEASUREMENT, and applied mechanically by the
# child:
#   "service works end-to-end": the pipeline
#     completes at BOTH scales (quality and
#     timing complete) AND coprocessor_e2e_ms
#     <= 1.25 x same_card_ms at BOTH scales AND
#     transfer_ms <= kernel_ms at both scales.
#   "works but transfer eats the benefit": the
#     pipeline completes at both scales BUT the
#     e2e ratio > 1.25 at either scale OR
#     transfer_ms > kernel_ms at either scale.
#   "walled": any of the 5700 XT device gate,
#     hipcc toolchain (blocked verdict if
#     absent), DLL load / smoke, or transfer
#     fails, or quality/timing cannot complete,
#     or the overhead ratio is unmeasurable at
#     either scale (same_card_ms <= 0 or
#     missing) -- with the evidence recorded.
#     Early walled verdicts (toolchain /
#     compile-fail / load-fail) name the
#     render side, as do all other verdicts.
# If the render side is the CPU fallback, the
# verdict text says so plainly.
#
# House rules (mirroring S4d): fail-closed LM
# Studio gate (exact HTTP 200 on
# 127.0.0.1:1298 /api/v0/models, or connection-
# refused = not running; anything else is
# indeterminate and aborts); environment header;
# GPU clock/power sampled at start + end with
# explicit unavailable strings (never a bare
# None); PROGRESS lines (label/done/total/
# value); RESULT_JSON on every exit path; hipcc
# toolchain stage; device gates before
# measuring; timeouts under the 7200 s agent cap
# (child 5400 s, child soft deadline 4800 s,
# compile 900 s); writes confined to the job run
# folder; no downloads; no process killing;
# children ONLY via subprocess.run; stdlib-only
# parent; ASCII only.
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
TOTAL_STAGES = 8
CHILD_TIMEOUT_S = 5400
START = time.time()
GPU_STATE_START = None

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
TEST_ROOT = BASE / "gfx1010-test"
TEST_VENV = TEST_ROOT / "venv-gfx1010"
RUN_DIR = TEST_ROOT / ("run-upscale-coprocessor-" + time.strftime("%Y%m%d-%H%M%S"))
MODULE_NAME = "gfx1010_syophyte_v4.py"
KERNEL_NAME = "gfx1010_syophyte_v4.hip.cpp"
DLL_NAME = "gfx1010_syophyte_v4.dll"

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
    print("PROGRESS label=upscale-coprocessor done=%d "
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
# fixed fail-closed version.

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
    log("  deliverables: NONE -- E1 ships nothing; "
        "the v4 kernel source + module live only "
        "in the run folder")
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
    silently."""
    try:
        log("RESULT_JSON " + json.dumps(summary))
        return
    except Exception as e:
        log("  emit_result: full summary failed to "
            "serialise: %r" % (e,))
    try:
        log("RESULT_JSON " + json.dumps({
            "item": "E1",
            "status": "blocked",
            "verdict": ("not-run: RESULT_JSON serialise "
                        "error in parent")}))
    except Exception:
        print("RESULT_JSON status=blocked "
              "verdict=not-run: emit_result failed",
              flush=True)




KERNEL_CODE = r"""
// gfx1010_syophyte_v4.hip.cpp -- Syophyte Scaler v4
// v4 for the RX 5700 XT (gfx1010, RDNA1): an
// FSR-1-style spatial upscaler in two passes.
//
// Pass 1 (syophyte_v4_easu_kernel): FSR1 EASU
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
// Pass 2 (syophyte_v4_rcas_kernel): RCAS,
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

__global__ void syophyte_v4_easu_kernel(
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

__global__ void syophyte_v4_rcas_kernel(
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

extern "C" SYO_EXPORT int gfx1010_syophyte_v4_abi(void) {
    return 4;
}

extern "C" SYO_EXPORT const char*
gfx1010_syophyte_v4_error_string(int code) {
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
extern "C" SYO_EXPORT int gfx1010_syophyte_v4_launch(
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
        syophyte_v4_easu_kernel<<<grid, block, 0, st>>>(
            (const float*)in_ptr, (float*)out_ptr,
            iw, ih, ow, oh, param);
    } else if (stage == 1) {
        float sharp = param;
        if (sharp < 0.0f) sharp = 0.0f;
        if (sharp > 1.0f) sharp = 1.0f;
        const float gain = sharp * 2.0f;
        dim3 grid((unsigned)((iw + 15) / 16),
                  (unsigned)((ih + 15) / 16));
        syophyte_v4_rcas_kernel<<<grid, block, 0, st>>>(
            (const float*)in_ptr, (float*)out_ptr,
            iw, ih, gain);
    } else {
        return (int)hipErrorInvalidValue;
    }
    return (int)hipGetLastError();
}
"""


MODULE_CODE = r"""
# gfx1010_syophyte_v4.py -- Syophyte Scaler v4 for
# the RX 5700 XT (gfx1010, RDNA1), via the hand-
# written HIP kernels in gfx1010_syophyte_v4.dll
# (compiled by hipcc --offload-arch=gfx1010 from
# gfx1010_syophyte_v4.hip.cpp; kernel source + build
# log live in the job run folder that produced
# this module).
#
# Project library candidate for Cory's RX 5700 XT
# ROCm project (rolling queue SPEED SET item S4d).
# An FSR-1-style spatial upscaler: pass 1 is a
# FSR1 EASU with the EXACT published math
# (12-tap gather, four FsrEasuSet direction/
# length accumulations, published stretch /
# len2 / lob / clp constants, Lanczos-2 tap
# weights, f/g/j/k dering clamp; only the
# APrxLo bit-trick reciprocals are evaluated
# exactly -- see syophyte-scaler-v4.py);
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
#   scaler = Gfx1010SyophyteV4()  # verifies the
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
# gfx1010_syophyte_v4.dll beside this module (or at
# an explicit dll_path).
import ctypes
import glob
import os
import site as _site

import torch

_DLL_NAME = "gfx1010_syophyte_v4.dll"
_ABI_EXPECTED = 4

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


class Gfx1010SyophyteV4:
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
        lib.gfx1010_syophyte_v4_abi.restype = ctypes.c_int
        lib.gfx1010_syophyte_v4_abi.argtypes = []
        lib.gfx1010_syophyte_v4_error_string.restype = \
            ctypes.c_char_p
        lib.gfx1010_syophyte_v4_error_string.argtypes = \
            [ctypes.c_int]
        lib.gfx1010_syophyte_v4_launch.restype = \
            ctypes.c_int
        lib.gfx1010_syophyte_v4_launch.argtypes = [
            ctypes.c_int, VP, VP,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_float, VP]
        self._lib = lib
        abi = lib.gfx1010_syophyte_v4_abi()
        if abi != _ABI_EXPECTED:
            raise RuntimeError(
                "gfx1010_syophyte_v4.dll ABI %s, "
                "expected %s" % (abi, _ABI_EXPECTED))
        self.abi = abi

    def _err(self, rc):
        try:
            s = self._lib.gfx1010_syophyte_v4_error_string(
                rc)
            return s.decode("utf-8", "replace") \
                if s else "unknown"
        except Exception:
            return "unknown"

    def _launch(self, src, dst, iw, ih, ow, oh,
                stage, param, stream):
        rc = self._lib.gfx1010_syophyte_v4_launch(
            self.device_index,
            ctypes.c_void_p(src.data_ptr()),
            ctypes.c_void_p(dst.data_ptr()),
            iw, ih, ow, oh, stage, float(param),
            ctypes.c_void_p(int(stream)))
        if rc != 0:
            raise RuntimeError(
                "gfx1010_syophyte_v4_launch stage=%d "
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
# available). Stage 0 toolchain -> stage 1
# compile (v4 kernels, verbatim) -> stage 1b
# load + smoke -> stage 2 quality through the
# coprocessor route -> stage 3 timing (kernel /
# transfer / end-to-end / same-card) -> verdict.
# Writes its results JSON after every stage;
# verdicts on every exit path.

CHILD_CODE = r"""
# upscale_coprocessor_child.py -- child of
# upscale-coprocessor.py (item E1). Runs inside
# the gfx1010 venv. NOTE: this file is embedded
# verbatim as CHILD_CODE by the parent; it must
# never contain a triple-double-quote sequence.
import hashlib
import importlib.util
import json
import math
import os
import shutil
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

# Scales: (label, in_w, in_h, out_w, out_h,
# sharpness). Sharpness is the S4d per-scale
# winning configuration, stated in the parent
# header BEFORE any run: 720p->1440p uses 0.5,
# 540p->1080p uses 0.125.
SCALES = [
    ("540p-to-1080p", 960, 540, 1920, 1080, 0.125),
    ("720p-to-1440p", 1280, 720, 2560, 1440, 0.5),
]
SCALE_FACTOR = 2.0
FRAMES = [0, 1]
TIMING_WARMUP = 5
TIMING_REPS = 15

# S4d measured numbers, carried as ORIGINALS
# context only (never fed to any gate; E1 has
# no ship gate and emits no catalog entry).
S4D_ORIGINALS = {
    "540p-to-1080p": {
        "bilinear_psnr_db": 25.29,
        "bilinear_ssim": 0.9166,
        "s4d_best_config": "s0125",
        "s4d_best_sharpness": 0.125,
        "s4d_best_note": (
            "S4d verdict: at sharpness 0.125 the "
            "540p pipeline was 0.033 dB SHORT of "
            "bilinear on PSNR while WINNING SSIM; "
            "no exact s0125 PSNR was carried in "
            "the task record, so none is invented "
            "here")},
    "720p-to-1440p": {
        "bilinear_psnr_db": 28.41,
        "bilinear_ssim": 0.9287,
        "s4d_best_config": "s050",
        "s4d_best_sharpness": 0.5,
        "s4d_s050_psnr_db": 29.69,
        "s4d_s050_ssim": 0.9605},
    "note": (
        "S4d (job syophyte-scaler-v4) measured "
        "numbers carried as ORIGINALS for "
        "context; E1 re-measures quality through "
        "the coprocessor route and reports both")}

T0 = time.time()


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=upscale-coprocessor "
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
    # timeout via subprocess.run (the only child
    # mechanism anywhere in this job).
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


def median(vals):
    s = sorted(vals)
    return s[len(s) // 2]


# ---------------- synthetic scene ----------------
# The scene is a closed-form function of the
# pixel position in NORMALISED coordinates plus
# a frame index, evaluated identically at any
# resolution: rendering it at the output size IS
# the ground truth, and rendering it at the input
# size is what a game would have produced at that
# render resolution (point-sampled, aliased --
# exactly the input a spatial upscaler faces).
# Content, in layers (later layers paint over):
#   1. smooth two-axis colour gradient (base)
#   2. checkerboard field, top-left quadrant
#      (cell = 1/24 of width: hard periodic edges)
#   3. text-like bars, top-right band: rows of
#      short vertical strokes (glyph-ish), cell
#      size scales with resolution so strokes are
#      ~2 input px wide -- the FSR-hard case
#   4. a hard diagonal edge sweeping the lower
#      half (step in (0.7x + 0.3y))
#   5. a filled disc, lower-left (curved hard edge)
#   6. a moving bright block (position advances
#      with the frame index) over the lower-right
# All deterministic; no RNG anywhere.

def render_scene(np, w, h, frame):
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


# ---------------- quality metrics ----------------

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


def gradient_error(np, got, ref):
    # Absolute difference of summed mean gradient
    # magnitudes: for each image, mean(|dx|) +
    # mean(|dy|) of forward differences, then
    # |that sum for got - that sum for ref|. NOT
    # a per-pixel average gradient error: an
    # edge-strength fidelity measure PSNR alone
    # hides.
    def grads(a):
        a = a.astype(np.float64)
        return (np.abs(np.diff(a, axis=1)).mean()
                + np.abs(np.diff(a, axis=0)).mean())
    return float(abs(grads(got) - grads(ref)))


def quality(np, got, ref):
    return {"psnr_db": psnr(np, got, ref),
            "ssim": block_ssim(np, got, ref),
            "gradient_error": gradient_error(
                np, got, ref),
            "mae": float(np.mean(np.abs(
                got.astype(np.float64)
                - ref.astype(np.float64))))}


# ---------------- stage 0: toolchain ----------------
# find_toolchain copied verbatim from
# syophyte-scaler-v4.py (item S4d).

HIPCC_RELS = [
    r"Lib\site-packages\_rocm_sdk_core\bin\hipcc.exe",
    r"Lib\site-packages\_rocm_sdk_core\bin\hipcc.bat",
    r"Scripts\hipcc.exe",
    r"Scripts\hipcc.bat",
    r"bin\hipcc.exe",
]


def find_toolchain(expect_root, base_dir):
    # Bounded, logged search, mirroring item 8:
    # the gfx1010 venv FIRST, then the sibling
    # project venvs. Every candidate checked is
    # recorded -- that list is the evidence if
    # hipcc turns out to be absent.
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

# (the scene, metrics and find_toolchain blocks
# above this marker are inserted verbatim from
# syophyte-scaler-v4.py by the build step; the
# scene code is byte-identical to S4 so the
# numbers stay comparable)


def main():
    env_dir = sys.argv[1]
    out_path = sys.argv[2]
    run_dir = Path(sys.argv[3])
    module_name = sys.argv[4]
    kernel_name = sys.argv[5]
    dll_name = sys.argv[6]
    base_dir = Path(sys.argv[7])
    expect_root = Path(env_dir).resolve()
    log("upscale coprocessor child env_dir=%s" % env_dir)
    log("run dir: %s" % run_dir)
    state = {"env_dir": env_dir,
             "run_dir": str(run_dir),
             "item": "E1",
             "tests": {},
             "quality": [],
             "timing": [],
             "ship": None,
             "catalog_candidate": None,
             "s4d_originals": S4D_ORIGINALS,
             "transfer_route": (
                 "pending render-side "
                 "determination; set to the "
                 "actual path (device->host->"
                 "device for a GPU render side, "
                 "host->device only for the CPU "
                 "fallback) once render_mode is "
                 "known, before any measurement"),
             "verdict_bars": {
                 "works": (
                     "pipeline completes at both "
                     "scales AND coprocessor "
                     "end-to-end median <= 1.25 x "
                     "same-card median at BOTH "
                     "scales AND transfer_ms <= "
                     "kernel_ms at both scales"),
                 "works_but_transfer_eats_benefit": (
                     "pipeline completes at both "
                     "scales BUT end-to-end ratio "
                     "> 1.25 at either scale OR "
                     "transfer_ms > kernel_ms at "
                     "either scale"),
                 "walled": (
                     "any of: 5700 XT device gate, "
                     "hipcc toolchain, DLL load / "
                     "smoke, render-side drive, or "
                     "transfer fails with evidence "
                     "recorded")}}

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
        state["verdict"] = ("walled: %s"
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

    # ---------- device gates (before measuring) --
    # BOTH cards are pinned BY NAME + arch. The
    # 5700 XT (upscale side) is mandatory. The
    # 9070 XT (render side) is preferred; if it
    # cannot be driven from this venv's torch,
    # the render side falls back to CPU-produced
    # frames and every record labels that.
    if not torch.cuda.is_available():
        state["fatal"] = ("torch reports no HIP/CUDA "
                          "device available")
        state["verdict"] = ("walled: %s"
                             % state["fatal"])
        save()
        log("FATAL: %s" % state["fatal"])
        return 21
    up_index = None
    up_name = None
    up_arch = None
    render_index = None
    render_name = None
    render_arch = None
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
            up_index = i
            up_name = props.name
            up_arch = arch
        if "9070 XT" in props.name and (
                arch == "gfx1201"
                or (isinstance(arch, str)
                    and arch.startswith("gfx1201:"))):
            render_index = i
            render_name = props.name
            render_arch = arch
    state["devices_seen"] = devices
    if up_index is None:
        state["fatal"] = ("no HIP device named 5700 "
                          "XT with arch gfx1010 (or "
                          "gfx1010:<features>); saw %s"
                          % (devices,))
        state["verdict"] = ("walled: %s"
                             % state["fatal"])
        save()
        log("FATAL: %s" % state["fatal"])
        return 21
    state["device_upscale"] = {
        "index": up_index, "name": up_name,
        "arch": up_arch, "arch_confirmed": True}
    log("device gate: pinned upscale device %d: %s "
        "(arch %s)" % (up_index, up_name, up_arch))

    # Render-side drive test: actually allocate,
    # compute and read back on the 9070 XT. Only
    # a device that passes this is used; anything
    # else falls back to CPU, labelled.
    render_mode = "cpu"
    render_detail = (
        "no HIP device named 9070 XT with arch "
        "gfx1201 enumerated; frames are produced "
        "on the CPU")
    if render_index is not None:
        try:
            rdev = torch.device("cuda", render_index)
            probe = torch.arange(
                1024, dtype=torch.float32,
                device=rdev)
            probe = (probe * 2.0).clamp(0.0, 2047.0)
            torch.cuda.synchronize(render_index)
            back = float(probe[7].item())
            if back != 14.0:
                raise RuntimeError(
                    "9070 XT probe readback wrong: "
                    "%s" % back)
            render_mode = "9070xt"
            render_detail = (
                "9070 XT driven from the gfx1010 "
                "venv torch as device %d (%s, arch "
                "%s); alloc + compute + readback "
                "probe passed"
                % (render_index, render_name,
                   render_arch))
            state["device_render"] = {
                "index": render_index,
                "name": render_name,
                "arch": render_arch,
                "arch_confirmed": True,
                "drive_probe": "pass"}
        except Exception as e:
            render_mode = "cpu"
            render_detail = (
                "9070 XT enumerated at index %s "
                "but could NOT be driven from the "
                "gfx1010 venv torch (%r); falling "
                "back to CPU-produced frames"
                % (render_index, e))
            state["device_render"] = {
                "index": render_index,
                "name": render_name,
                "arch": render_arch,
                "drive_probe": "fail",
                "drive_error": "%r" % (e,)}
            render_index = None
    state["render_side"] = {
        "mode": render_mode,
        "detail": render_detail,
        "scene_evaluation": (
            "the analytic scene itself is the "
            "byte-identical S4 numpy function, "
            "evaluated on the CPU by definition; "
            "when mode is 9070xt the low-res "
            "frame buffer is materialised on the "
            "9070 XT (upload + clamp + contiguous "
            "on that device) before transfer, "
            "and when mode is cpu the frame "
            "buffer is a CPU tensor -- this "
            "distinction is recorded, never "
            "blurred")}
    if render_mode == "cpu":
        state["transfer_route"] = (
            "host->device staged copy only: "
            "CPU frame tensor .to(5700 XT "
            "device); the render side is the "
            "CPU, so there is no device->host "
            "leg on this path; no direct "
            "peer-to-peer path is claimed or "
            "attempted")
    else:
        state["transfer_route"] = (
            "device->host->device staged "
            "copies: render-side tensor "
            ".to(cpu) (pinned=False, "
            "synchronous) then host tensor "
            ".to(5700 XT device); no direct "
            "peer-to-peer path is claimed or "
            "attempted")
    log("render side: mode=%s -- %s"
        % (render_mode, render_detail))
    save()
    progress(1, 8, "devices-verified")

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
            "hipcc not available: bounded search "
            "of the gfx1010 venv ROCm tree and "
            "the sibling project venvs found no "
            "hipcc; searched locations are "
            "recorded in toolchain.searched")
        state["tests"] = {
            "toolchain": {"pass": False,
                          "blocked": True},
            "compile": {"pass": False,
                        "not_run": "no hipcc"},
            "quality": {"pass": False,
                        "not_run": "no hipcc"},
            "timing": {"pass": False,
                       "not_run": "no hipcc"}}
        state["verdict"] = (
            "walled: hipcc not available -- %s. "
            "Syophyte v4 kernels not built, "
            "service not run. Render side was: "
            "%s."
            % (state["blocked_reason"],
               render_mode))
        save()
        log("RESULT: %s" % state["verdict"])
        progress(7, 8, "toolchain-blocked")
        return 0
    log("  hipcc: %s (origin: %s)"
        % (tc["hipcc"], tc["hipcc_origin"]))
    state["tests"]["toolchain"] = {
        "pass": True, "hipcc": tc["hipcc"],
        "origin": tc["hipcc_origin"]}
    save()
    progress(2, 8, "toolchain-ok")

    # ---------- stage 1: compile (v4 kernels) -----
    log("--- stage 1: compile Syophyte v4 kernel "
        "source for gfx1010 (reused verbatim) ---")
    src_path = run_dir / kernel_name
    dll_path = run_dir / dll_name
    if not src_path.is_file():
        state["fatal"] = ("kernel source missing: %s"
                          % src_path)
        state["verdict"] = ("walled: %s"
                             % state["fatal"])
        save()
        log("FATAL: %s" % state["fatal"])
        return 14
    state["kernel_file"] = {
        "path": str(src_path),
        "size": src_path.stat().st_size,
        "sha256": sha256_file(src_path),
        "provenance": ("KERNEL_CODE copied "
                       "verbatim from "
                       "syophyte-scaler-v4.py "
                       "(item S4d)")}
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
    compile_rec = {"rc": c_rc, "args": compile_args,
                   "hipcc": tc["hipcc"],
                   "build_log": str(build_log_path),
                   "log_tail": (c_out or "")[-4000:],
                   "dll": None,
                   "arch_marker_in_dll": None}
    if c_rc != 0 or not dll_path.is_file():
        compile_rec["pass"] = False
        state["tests"]["compile"] = compile_rec
        state["tests"]["quality"] = {
            "pass": False, "not_run": "compile failed"}
        state["tests"]["timing"] = {
            "pass": False, "not_run": "compile failed"}
        state["verdict"] = (
            "walled: hipcc compile failed (rc=%s); "
            "kernels not built, service not run. "
            "Render side was: %s. Build log: %s"
            % (c_rc, render_mode, build_log_path))
        save()
        log("RESULT: %s" % state["verdict"])
        progress(7, 8, "compile-failed")
        return 0
    dll_bytes = dll_path.read_bytes()
    compile_rec["dll"] = {
        "path": str(dll_path),
        "size": len(dll_bytes),
        "sha256": sha256_bytes(dll_bytes)}
    compile_rec["arch_marker_in_dll"] = \
        b"gfx1010" in dll_bytes
    compile_rec["pass"] = True
    state["tests"]["compile"] = compile_rec
    save()
    progress(3, 8, "compile-done")

    # ---------- stage 1b: load + smoke ------------
    log("--- stage 1b: load v4 module + smoke ---")
    module_path = run_dir / module_name
    if not module_path.is_file():
        state["fatal"] = ("loader module missing: %s"
                          % module_path)
        state["verdict"] = ("walled: %s"
                             % state["fatal"])
        save()
        log("FATAL: %s" % state["fatal"])
        return 14
    state["module_file"] = {
        "path": str(module_path),
        "size": module_path.stat().st_size,
        "sha256": sha256_file(module_path),
        "provenance": ("MODULE_CODE copied "
                       "verbatim from "
                       "syophyte-scaler-v4.py "
                       "(item S4d); explicit "
                       "sharpness is always passed "
                       "by this child, so the "
                       "module per-scale table is "
                       "never relied on")}
    load_rec = {"route": ("ctypes.CDLL of the "
                          "hipcc-built v4 DLL + "
                          "extern C host launchers, "
                          "raw torch device "
                          "pointers, torch current "
                          "HIP stream"),
                "pass": False}
    scaler = None
    try:
        spec = importlib.util.spec_from_file_location(
            "gfx1010_syophyte_v4", str(module_path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        scaler = mod.Gfx1010SyophyteV4(
            dll_path=str(dll_path))
        load_rec["module_device"] = {
            "index": scaler.device_index,
            "name": scaler.device_name,
            "arch": scaler.arch}
        load_rec["dll_path"] = scaler.dll_path
        load_rec["abi"] = scaler.abi
        if scaler.device_index != up_index:
            raise RuntimeError(
                "module pinned device %s, child "
                "pinned %s -- mismatch, refusing"
                % (scaler.device_index, up_index))
        dev = torch.device("cuda", up_index)
        tiny = torch.rand((27, 48, 3), device=dev)
        out_s = scaler.upscale(tiny, scale=2.0,
                               sharpness=0.5)
        torch.cuda.synchronize(up_index)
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
        log("  load route OK: device %s (%s), ABI "
            "%s; smoke %s"
            % (scaler.device_index,
               scaler.device_name, scaler.abi,
               load_rec["smoke"]))
    except Exception as e:
        load_rec["error"] = "%r" % (e,)
        log("  load route FAILED: %r" % (e,))
    state["tests"]["load_route"] = load_rec
    save()
    if not load_rec["pass"]:
        state["blocked_reason"] = (
            "no load route verified: the hipcc-"
            "built v4 DLL did not load / smoke-"
            "launch through the ctypes route: %s"
            % load_rec.get("error",
                           load_rec.get("smoke")))
        state["tests"]["quality"] = {
            "pass": False,
            "not_run": "load route unverified"}
        state["tests"]["timing"] = {
            "pass": False,
            "not_run": "load route unverified"}
        state["verdict"] = (
            "walled: %s. The scaler was NOT "
            "re-implemented in torch ops. "
            "Render side was: %s."
            % (state["blocked_reason"],
               render_mode))
        save()
        log("RESULT: %s" % state["verdict"])
        progress(7, 8, "load-route-blocked")
        return 0
    progress(4, 8, "load-route-ok")

    # ---------- pipeline helpers ------------------
    up_dev = torch.device("cuda", up_index)
    render_dev = (torch.device("cuda", render_index)
                  if render_mode == "9070xt" else None)

    def produce_frame(low_np):
        # Render side: materialise the low-res
        # frame buffer. Returns (tensor, device
        # label). The analytic scene values come
        # from the byte-identical numpy scene;
        # on the 9070 XT the buffer is uploaded
        # and finished (clamp + contiguous) on
        # that device; on CPU it stays a CPU
        # tensor. Recorded honestly either way.
        t = torch.from_numpy(low_np)
        if render_dev is not None:
            t = t.to(render_dev).clamp(0.0, 1.0) \
                .contiguous()
            torch.cuda.synchronize(render_index)
            return t, "9070xt"
        return t.contiguous(), "cpu"

    def transfer_to_upscale(frame_t):
        # The measured transfer route: staged
        # copies via the host (device->host->
        # device for a GPU render side;
        # host->device only for a CPU frame).
        # Returns the tensor resident on the
        # 5700 XT.
        host = frame_t.to("cpu")
        if frame_t.is_cuda:
            torch.cuda.synchronize(
                frame_t.device.index)
        return host.to(up_dev)

    def bilinear_on_upscale(low_t, ow, oh):
        x = low_t.permute(2, 0, 1).unsqueeze(0)
        y = TF.interpolate(
            x, size=(oh, ow), mode="bilinear",
            align_corners=False)
        return y.squeeze(0).permute(1, 2, 0)

    # ---------- stage 2: quality ------------------
    log("--- stage 2: quality through the "
        "coprocessor route (per-scale sharpness "
        "from the header; NO ship gate) ---")
    quality_complete = True
    bit_identical_all = True
    for (label, iw, ih, ow, oh, sharp) in SCALES:
        if deadline_hit():
            log("  quality stopped: soft deadline")
            quality_complete = False
            break
        per_route = {}
        for frame in FRAMES:
            gt = render_scene(np, ow, oh, frame)
            low = render_scene(np, iw, ih, frame)
            frame_t, _lbl = produce_frame(low)
            up_t = transfer_to_upscale(frame_t)
            torch.cuda.synchronize(up_index)
            out_t = scaler.upscale(
                up_t, scale=SCALE_FACTOR,
                sharpness=sharp)
            torch.cuda.synchronize(up_index)
            got = out_t.float().cpu().numpy()
            q = quality(np, got, gt)
            per_route["coprocessor/f%d" % frame] = q
            log("  %s frame %d coprocessor "
                "(sharpness %s, render=%s): PSNR "
                "%.3f dB, SSIM %.5f, grad-err "
                "%.5f, MAE %.5f"
                % (label, frame, sharp,
                   render_mode, q["psnr_db"],
                   q["ssim"], q["gradient_error"],
                   q["mae"]))
            b_t = bilinear_on_upscale(up_t, ow, oh)
            torch.cuda.synchronize(up_index)
            bq = quality(
                np, b_t.float().cpu().numpy(), gt)
            per_route["bilinear/f%d" % frame] = bq
            log("  %s frame %d bilinear: PSNR "
                "%.3f dB, SSIM %.5f"
                % (label, frame, bq["psnr_db"],
                   bq["ssim"]))
            # Transfer proof (not kernel
            # determinism): the transferred
            # tensor itself must be bit-identical
            # to the source frame materialised
            # directly on the 5700 XT from the
            # same CPU data, AND the coprocessor
            # output must be bit-identical to
            # upscaling that directly-materialised
            # tensor.
            direct_src = torch.from_numpy(low) \
                .to(up_dev)
            if render_mode == "9070xt":
                direct_src = direct_src.clamp(
                    0.0, 1.0).contiguous()
            else:
                direct_src = direct_src.contiguous()
            torch.cuda.synchronize(up_index)
            transfer_exact = bool(torch.equal(
                up_t, direct_src))
            direct_t = scaler.upscale(
                direct_src, scale=SCALE_FACTOR,
                sharpness=sharp)
            torch.cuda.synchronize(up_index)
            output_exact = bool(torch.equal(
                out_t, direct_t))
            same = bool(transfer_exact
                        and output_exact)
            if not same:
                bit_identical_all = False
            per_route["coprocessor/f%d" % frame][
                "bit_identical_transfer"] = \
                transfer_exact
            per_route["coprocessor/f%d" % frame][
                "bit_identical_to_same_card"] = same
            per_route["coprocessor/f%d" % frame][
                "bit_identical_output_vs_direct"] = \
                output_exact
            log("  %s frame %d transfer pixel-"
                "exact vs direct-on-5700 source: "
                "%s; coprocessor output vs "
                "direct-materialised upscale: %s"
                % (label, frame, transfer_exact,
                   output_exact))
        state["quality"].append({
            "scale": label, "in": [iw, ih],
            "out": [ow, oh], "factor": SCALE_FACTOR,
            "sharpness": sharp,
            "render_side": render_mode,
            "s4d_originals": S4D_ORIGINALS.get(label),
            "routes": per_route})
        save()
    state["tests"]["quality"] = {
        "pass": quality_complete
        and len(state["quality"]) == len(SCALES)
        and bit_identical_all,
        "bit_identical_all": bit_identical_all,
        "note": ("quality metrics are reported, "
                 "not ship-gated: E1 has NO ship "
                 "gate and emits NO catalog "
                 "entry; the claim is the "
                 "pipeline + timing. The "
                 "bit-identical transfer proof "
                 "IS gated: a False result "
                 "fails this test and blocks "
                 "any non-walled verdict")}
    save()
    progress(5, 8, "quality-done")

    # ---------- stage 3: timing -------------------
    # Three numbers per scale, all median of
    # TIMING_REPS after TIMING_WARMUP warmups,
    # frame 0:
    #   kernel_ms: HIP events around the v4
    #     upscale launch alone, input resident
    #     on the 5700 XT (this IS the same-card
    #     arm's frame time).
    #   transfer_ms: wall clock (perf_counter,
    #     both devices synchronised) around the
    #     staged render->host->5700 copies.
    #   coprocessor_e2e_ms: transfer + kernel
    #     measured in one wall-clock pass.
    # Same-card arm: frame materialised on the
    # 5700 XT itself, then upscaled there;
    # same_card_ms = its kernel time (no
    # transfer exists in that arm by
    # construction, which is exactly the
    # overhead the coprocessor arm adds).
    log("--- stage 3: timing (warmup %d, median "
        "of %d, frame 0) ---"
        % (TIMING_WARMUP, TIMING_REPS))
    timing_complete = True
    for (label, iw, ih, ow, oh, sharp) in SCALES:
        if deadline_hit():
            log("  timing stopped: soft deadline")
            timing_complete = False
            break
        low = render_scene(np, iw, ih, 0)
        frame_t, _lbl = produce_frame(low)
        resident_t = transfer_to_upscale(frame_t)
        torch.cuda.synchronize(up_index)

        def kernel_fn(t=resident_t, s=sharp):
            return scaler.upscale(
                t, scale=SCALE_FACTOR, sharpness=s)

        # warmup (all arms share the buffers)
        for _ in range(TIMING_WARMUP):
            kernel_fn()
            transfer_to_upscale(frame_t)
        torch.cuda.synchronize(up_index)

        k_times = []
        for _ in range(TIMING_REPS):
            torch.cuda.set_device(up_index)
            st = torch.cuda.Event(enable_timing=True)
            en = torch.cuda.Event(enable_timing=True)
            st.record()
            kernel_fn()
            en.record()
            en.synchronize()
            k_times.append(st.elapsed_time(en))
        kernel_ms = median(k_times)

        tr_times = []
        for _ in range(TIMING_REPS):
            t0 = time.perf_counter()
            moved = transfer_to_upscale(frame_t)
            torch.cuda.synchronize(up_index)
            tr_times.append(
                (time.perf_counter() - t0) * 1000.0)
            resident_t = moved
        transfer_ms = median(tr_times)

        e2e_times = []
        for _ in range(TIMING_REPS):
            t0 = time.perf_counter()
            moved = transfer_to_upscale(frame_t)
            out = scaler.upscale(
                moved, scale=SCALE_FACTOR,
                sharpness=sharp)
            torch.cuda.synchronize(up_index)
            e2e_times.append(
                (time.perf_counter() - t0) * 1000.0)
        e2e_ms = median(e2e_times)

        # Same-card arm, measured the same way:
        # frame materialised on the 5700 XT,
        # HIP-event kernel time (re-measured
        # interleaved-style as its own median).
        host_t = torch.from_numpy(low)
        same_resident = host_t.to(up_dev)
        torch.cuda.synchronize(up_index)
        sc_times = []
        for _ in range(TIMING_REPS):
            torch.cuda.set_device(up_index)
            st = torch.cuda.Event(enable_timing=True)
            en = torch.cuda.Event(enable_timing=True)
            st.record()
            scaler.upscale(same_resident,
                           scale=SCALE_FACTOR,
                           sharpness=sharp)
            en.record()
            en.synchronize()
            sc_times.append(st.elapsed_time(en))
        same_card_ms = median(sc_times)

        ratio = (e2e_ms / same_card_ms
                 if same_card_ms > 0 else None)
        rec = {"scale": label,
               "render_side": render_mode,
               "sharpness": sharp,
               "warmup": TIMING_WARMUP,
               "reps": TIMING_REPS,
               "kernel_ms_median": kernel_ms,
               "transfer_ms_median": transfer_ms,
               "coprocessor_e2e_ms_median": e2e_ms,
               "same_card_ms_median": same_card_ms,
               "same_card_arm": (
                   "frame materialised on the "
                   "5700 XT itself and upscaled "
                   "there; no transfer in this "
                   "arm"),
               "overhead_ms_median":
                   e2e_ms - same_card_ms,
               "overhead_ratio_e2e_over_same_card":
                   ratio,
               "transfer_route": state[
                   "transfer_route"]}
        state["timing"].append(rec)
        log("  %s (render=%s): kernel %.3f ms, "
            "transfer %.3f ms, coprocessor e2e "
            "%.3f ms, same-card %.3f ms, ratio %s"
            % (label, render_mode, kernel_ms,
               transfer_ms, e2e_ms, same_card_ms,
               ("%.3f" % ratio) if ratio else "n/a"))
        save()
    state["tests"]["timing"] = {
        "pass": timing_complete
        and len(state["timing"]) == len(SCALES),
        "note": ("a deadline-truncated timing "
                 "stage is recorded as pass=False "
                 "and the verdict says so; no "
                 "partial timing is dressed up")}
    save()
    progress(6, 8, "timing-done")

    # ---------- verdict ---------------------------
    # Bars stated in the parent header BEFORE
    # any run; applied here mechanically.
    if not state["tests"]["quality"]["pass"] \
            or not state["tests"]["timing"]["pass"]:
        verdict = (
            "walled: pipeline did not complete "
            "(quality pass=%s, timing pass=%s); "
            "see tests / timing records for the "
            "evidence. Render side was: %s."
            % (state["tests"]["quality"]["pass"],
               state["tests"]["timing"]["pass"],
               render_mode))
    else:
        route_short = (
            "device->host->device"
            if render_mode == "9070xt"
            else "host->device")
        unmeasurable = []
        for rec in state["timing"]:
            r = rec.get(
                "overhead_ratio_e2e_over_same_card")
            sc = rec.get("same_card_ms_median")
            if r is None or sc is None or sc <= 0:
                unmeasurable.append(
                    "%s (same_card_ms=%s, ratio=%s)"
                    % (rec.get("scale"), sc, r))
        if unmeasurable:
            state["blocked_reason"] = (
                "overhead ratio unmeasurable at: "
                + "; ".join(unmeasurable))
            verdict = (
                "walled: overhead ratio "
                "unmeasurable at either scale -- "
                "%s; the 1.25x bar cannot be "
                "applied, so no end-to-end "
                "success verdict is issued. "
                "Render side was: %s."
                % (state["blocked_reason"],
                   render_mode))
        else:
            eats = False
            worst = None
            for rec in state["timing"]:
                r = rec[
                    "overhead_ratio_e2e_over_same_card"]
                if worst is None or r > worst:
                    worst = r
                if r > 1.25 \
                        or rec["transfer_ms_median"] \
                        > rec["kernel_ms_median"]:
                    eats = True
            if eats:
                verdict = (
                    "works but transfer eats the "
                    "benefit: the coprocessor "
                    "service ran end-to-end at "
                    "both scales (render side: "
                    "%s) but the staged %s "
                    "transfer breaches the "
                    "pre-stated bar (worst "
                    "e2e/same-card ratio %.3f; "
                    "per-scale numbers in "
                    "timing[])"
                    % (render_mode, route_short,
                       worst))
            else:
                verdict = (
                    "service works end-to-end: "
                    "frames produced on the "
                    "render side (%s), "
                    "transferred %s to the "
                    "5700 XT and upscaled by "
                    "the Syophyte v4 kernels at "
                    "both scales within the "
                    "pre-stated bar (worst "
                    "e2e/same-card ratio %.3f; "
                    "per-scale numbers in "
                    "timing[])"
                    % (render_mode, route_short,
                       worst))
    state["verdict"] = verdict
    state["ship"] = None
    state["catalog_candidate"] = None
    save()
    log("RESULT: %s" % verdict)
    progress(7, 8, "verdict-done")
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
    log("=== UPSCALE COPROCESSOR SERVICE: RX 5700 XT "
        "(gfx1010) -- OFF-LABEL item E1 ===")
    log("  Split pipeline, synthetic + headless: "
        "low-res frames produced on the render "
        "side, transferred to the 5700 XT (route "
        "labelled by the actual render side in "
        "the child records), upscaled there by "
        "the Syophyte v4 kernels. NO ship, NO "
        "catalog entry.")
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
        emit_result({"item": "E1",
                     "status": "aborted"
                     if lm_status == "loaded"
                     else "blocked",
                     "verdict": verdict,
                     "ship": None,
                     "catalog_candidate": None,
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
        emit_result({"item": "E1", "status": "blocked",
                     "verdict": verdict,
                     "ship": None,
                     "catalog_candidate": None,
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
    child_path = RUN_DIR / "upscale_coprocessor_child.py"
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    out_path = RUN_DIR / "upscale-coprocessor-results.json"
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
    progress(7, TOTAL_STAGES, "child-done")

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
        if state.get("device_upscale"):
            log("upscale device: %s (index %s, arch %s)"
                % (state["device_upscale"].get("name"),
                   state["device_upscale"].get("index"),
                   state["device_upscale"].get("arch")))
        rs = state.get("render_side") or {}
        log("render side: mode=%s -- %s"
            % (rs.get("mode"), rs.get("detail")))
        log("transfer route: %s"
            % state.get("transfer_route"))
        tc = state.get("toolchain") or {}
        log("toolchain: hipcc=%s origin=%s"
            % (tc.get("hipcc"), tc.get("hipcc_origin")))
        log("tests: %s"
            % {k: v.get("pass")
               for k, v in state.get("tests",
                                     {}).items()})
        for qrec in state.get("quality", []):
            for key in sorted(qrec.get("routes", {})):
                q = qrec["routes"][key]
                log("  quality %s %s: PSNR %s dB, "
                    "SSIM %s, grad-err %s"
                    % (qrec["scale"], key,
                       q.get("psnr_db"), q.get("ssim"),
                       q.get("gradient_error")))
        if not state.get("quality"):
            log("  quality: no records (child "
                "exited before the quality stage "
                "produced any)")
        for trec in state.get("timing", []):
            log("  timing %s (render=%s): kernel "
                "%.3f ms, transfer %.3f ms, "
                "coprocessor e2e %.3f ms, same-card "
                "%.3f ms, ratio %s"
                % (trec["scale"],
                   trec.get("render_side"),
                   trec["kernel_ms_median"],
                   trec["transfer_ms_median"],
                   trec["coprocessor_e2e_ms_median"],
                   trec["same_card_ms_median"],
                   trec.get(
                       "overhead_ratio_e2e_over_same_card")))
        log("ship: %s (E1 ships nothing by design)"
            % state.get("ship"))
        log("catalog_candidate: %s (none by design)"
            % state.get("catalog_candidate"))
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
    elif verdict.startswith("walled"):
        status = "blocked"
    summary = {"item": "E1", "status": status,
               "verdict": verdict,
               "ship": None,
               "catalog_candidate": None,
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
        summary["ship"] = None
        summary["catalog_candidate"] = None
        summary["device_upscale"] = state.get(
            "device_upscale")
        summary["device_render"] = state.get(
            "device_render")
        summary["render_side"] = state.get(
            "render_side")
        summary["transfer_route"] = state.get(
            "transfer_route")
        summary["toolchain"] = {
            "hipcc": (state.get("toolchain") or {})
            .get("hipcc"),
            "hipcc_origin": (state.get("toolchain")
                             or {}).get("hipcc_origin"),
            "hipcc_version": (state.get("toolchain")
                              or {}).get("hipcc_version")}
        summary["quality"] = state.get("quality")
        summary["timing"] = state.get("timing")
        summary["s4d_originals"] = state.get(
            "s4d_originals")
    emit_result(summary)
    progress(8, TOTAL_STAGES, "done")
    log("=== UPSCALE COPROCESSOR DONE (status=%s) ==="
        % status)
    return 0 if rc == 0 else rc


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        try:
            emit_result({
                "item": "E1", "status": "blocked",
                "ship": None,
                "catalog_candidate": None,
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

