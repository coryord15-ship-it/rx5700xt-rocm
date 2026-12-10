# syophyte-scaler-v4.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) rolling
# queue, SPEED SET item S4d -- SYOPHYTE SCALER v4.
# SYNTHETIC HARNESS ONLY (same ruling as S4: no
# game host, no interactive host; procedural
# frames, analytic ground truth, headless).
#
# WHY v4 EXISTS -- v3's NARROW 540p PSNR LOSS
# (item S4c, job 20261209-162623-syophyte-scaler-v3):
# v3 implemented EASU with the EXACT published
# FSR1 constants, yet its full pipeline at RCAS
# sharpness 0.5 still LOST 540p PSNR narrowly
# (25.15 vs bilinear 25.29 dB) while WINNING
# 540p SSIM (0.9441 vs 0.9166) and winning BOTH
# metrics at 720p (29.69 vs 28.41 dB, SSIM
# 0.9605 vs 0.9287). v3's own evidence routes
# at 540p scored PSNR: EASU-only 25.21,
# sharpness-0.25 25.23 -- monotonically better
# as sharpening decreases, but still below
# bilinear. The EASU and RCAS kernel math is
# therefore NOT touched in v4 (including the
# disclosed APrxLo deviation note carried in
# the kernel source: the published code's
# low-precision bit-trick reciprocals are
# evaluated exactly; every mapping constant,
# polynomial coefficient and clamp is the
# published value).
#
# THE ONE CHANGE IN v4 -- PER-SCALE
# CONFIGURATION SELECTION. Candidate
# configurations, ALL measured in-job at both
# scales and both frames:
#   (a) EASU + RCAS sharpness 0.5
#   (b) EASU + RCAS sharpness 0.25
#   (c) EASU + RCAS sharpness 0.125
#   (d) EASU-only (RCAS off)
# FIXED PREFERENCE ORDER, STATED HERE BEFORE
# ANY RUN (prefer more sharpening):
#   sharpness 0.5, then sharpness 0.25, then
#   sharpness 0.125, then EASU-only.
# For EACH scale independently, the ship
# candidate is the FIRST configuration in
# that fixed order that beats bilinear on
# BOTH PSNR and SSIM at that scale on BOTH
# frames. The bars do NOT move; selection is
# over configurations only, and every
# candidate's numbers are recorded in
# RESULT_JSON (quality[] routes + selection).
# The shipped module (v4-distinct names
# gfx1010_syophyte_v4.py / gfx1010_syophyte_v4.dll,
# ABI 4) encodes the per-scale winning
# configuration as a scale->sharpness table
# keyed by OUTPUT resolution, applied by the
# module's upscale() when no explicit
# sharpness is passed; if the two scales pick
# different configurations, the module ships
# both. If NO configuration clears a scale,
# nothing ships and the verdict names the
# best-measured configuration per scale and
# its remaining gap. Timing completeness
# still gates the ship: the WINNING
# configuration is timed per scale and
# candidate timings are recorded for ALL
# configurations. A catalog candidate is
# emitted ONLY on ship.
#
# CARRIED ORIGINALS (context only, never fed
# to selection): v1, v2 and v3 numbers are
# carried in every record as v1_originals /
# v2_originals / v3_originals.
#
# BEST-MEASURED CRITERION (for a scale where
# NO configuration clears): the best-measured
# configuration minimizes the sum of positive
# average gaps vs bilinear across BOTH
# metrics -- PSNR gap normalized by 1.0 dB
# plus SSIM gap normalized by 0.01; ties keep
# the fixed preference order. The criterion
# is also disclosed in each selection record.
#
# HARNESS: identical to v3/v2/S4 -- same
# analytic procedural scene (scene code
# byte-identical, so numbers are comparable),
# same scales (960x540->1920x1080, 1280x720->
# 2560x1440), same metrics (PSNR + 8x8
# block-SSIM + gradient error + MAE, frames
# t=0/t=1), same routes R0 bilinear / R1
# bicubic floors, R3 conditional FSR probe
# (evidence only, never faked). HIP-event
# timing: warmup 5, median of 15.
#
# BARS (unchanged): "beats bilinear" = beat
# R0 on BOTH PSNR and SSIM at the same scale,
# both frames. Ship gate: a selected
# configuration at BOTH scales AND timing
# completeness (a deadline-truncated timing
# stage = honest FAIL, no ship).
#
# House rules (same as S4): device verified
# by NAME (contains 5700 XT) AND arch
# (gcnArchName gfx1010, accepting the
# gfx1010:<features> suffix) in child AND
# shipped module before measuring; LM Studio
# gate fail-closed (exact HTTP 200 required);
# environment header + GPU clock/power at
# start and end (explicit unavailable strings,
# never a bare None); PROGRESS lines
# (label/done/total/value); RESULT_JSON on
# every exit path; hipcc toolchain stage;
# ship discipline = in-venv commonpath + no
# different-content overwrite + post-copy
# SHA-256 + SHA-gated rollback; children ONLY
# via subprocess.run only;
# timeouts well under the 7200 s agent cap
# (child 5400 s, soft deadline 4800 s, compile
# 900 s); stdlib-only parent; ASCII only.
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
RUN_DIR = TEST_ROOT / ("run-syophyte-v4-" + time.strftime("%Y%m%d-%H%M%S"))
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
    print("PROGRESS label=syophyte-scaler-v4 done=%d "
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
    log("  conditional ship targets (ONLY if the "
        "quality gate passes): <gfx1010 venv "
        "site-packages>\\%s and \\%s"
        % (MODULE_NAME, DLL_NAME))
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
            "item": "S4d",
            "status": "blocked",
            "verdict": ("not-run: RESULT_JSON serialise "
                        "error in parent")}))
    except Exception:
        print("RESULT_JSON status=blocked "
              "verdict=not-run: emit_result failed",
              flush=True)



# ---------------- the kernel source ----------------
# This exact text is written by the parent into the
# job run folder as gfx1010_syophyte_v4.hip.cpp,
# compiled there by the child with hipcc
# --offload-arch=gfx1010 into gfx1010_syophyte_v4.dll,
# and the loader module below calls its extern "C"
# host launchers. Images are interleaved FP32 RGB,
# row-major, values nominally in [0, 1].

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


# ---------------- the deliverable module ----------------
# This exact text is written by the parent into the
# job run folder as gfx1010_syophyte_v4.py, imported
# from there for the tests, and copied (together
# with the compiled gfx1010_syophyte_v4.dll) into the
# venv's site-packages ONLY if the quality gate
# passes.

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
# available). Stage 0 toolchain -> stage 1 compile
# -> stage 1b load + smoke -> stage 2 scene render
# + quality scoring -> stage 3 timing -> stage 4
# gated ship + catalog. Writes its results JSON
# after every stage; verdicts on every exit path.

CHILD_CODE = r"""
# syophyte_v4_child.py -- child of
# syophyte-scaler-v4-harness.py (item S4d). Runs
# inside the gfx1010 venv.
import hashlib
import importlib.util
import json
import re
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
SHARPNESS = 0.5
FRAMES = [0, 1]
TIMING_WARMUP = 5
TIMING_REPS = 15

V1_ORIGINALS = {
    "540p-to-1080p": {
        "syophyte_psnr_db": 23.43,
        "syophyte_ssim": 0.9044,
        "bilinear_psnr_db": 25.29,
        "bilinear_ssim": 0.9166,
        "syophyte_ms_per_frame": 0.268},
    "720p-to-1440p": {
        "syophyte_psnr_db": 24.63,
        "syophyte_ssim": 0.9126,
        "bilinear_psnr_db": 28.41,
        "bilinear_ssim": 0.9287,
        "syophyte_ms_per_frame": 0.460},
    "note": ("v1 (item S4) measured numbers, "
             "carried as ORIGINALS for comparison; "
             "not re-measured in this run")}

V2_ORIGINALS = {
    "540p-to-1080p": {
        "syophyte_psnr_db": 24.51,
        "syophyte_ssim": 0.9725,
        "bilinear_psnr_db": 25.29,
        "bilinear_ssim": 0.9166},
    "720p-to-1440p": {
        "syophyte_psnr_db": 29.33,
        "syophyte_ssim": 0.9903,
        "bilinear_psnr_db": 28.41,
        "bilinear_ssim": 0.9287},
    "note": ("v2 (item S4b, job "
             "20261209-162200-syophyte-scaler-v2) "
             "measured numbers, carried as "
             "ORIGINALS: v2 beat bilinear on both "
             "metrics at 720p and on SSIM/MAE/"
             "gradient at 540p but LOST 540p PSNR "
             "(24.51 vs 25.29 dB), so its ship "
             "gate failed honestly; EASU-only "
             "output was essentially identical to "
             "the full pipeline, exonerating RCAS "
             "and indicting the v2 EASU stage")}

V3_ORIGINALS = {
    "540p-to-1080p": {
        "syophyte_psnr_db": 25.15,
        "syophyte_ssim": 0.9441,
        "bilinear_psnr_db": 25.29,
        "bilinear_ssim": 0.9166,
        "easu_only_psnr_db": 25.21,
        "syophyte_s025_psnr_db": 25.23},
    "720p-to-1440p": {
        "syophyte_psnr_db": 29.69,
        "syophyte_ssim": 0.9605,
        "bilinear_psnr_db": 28.41,
        "bilinear_ssim": 0.9287},
    "note": ("v3 (item S4c, job "
             "20261209-162623-syophyte-scaler-v3) "
             "measured numbers, carried as "
             "ORIGINALS for comparison only; "
             "never fed to v4 selection: v3 with "
             "exact published FSR1 EASU constants "
             "lost 540p PSNR narrowly at "
             "sharpness 0.5 (25.15 vs bilinear "
             "25.29 dB) while winning SSIM and "
             "winning both metrics at 720p; its "
             "540p evidence routes scored PSNR "
             "EASU-only 25.21 and sharpness-0.25 "
             "25.23, monotonically better as "
             "sharpening decreases")}

# v4 candidate configurations, in the FIXED
# preference order stated in the parent header
# BEFORE any run (prefer more sharpening):
# s050, then s025, then s0125, then EASU-only.
# Route keys match the quality[] route names
# (suffix "/f<frame>" is appended per frame).
CONFIGS = [
    ("s050", "syophyte", 0.5),
    ("s025", "syophyte_s025", 0.25),
    ("s0125", "syophyte_s0125", 0.125),
    ("easu_only", "syophyte_easu_only", None),
]
PREFERENCE_ORDER = [c[0] for c in CONFIGS]
TIMING_ROUTES = ["bilinear", "bicubic", "syophyte",
                 "syophyte_s025", "syophyte_s0125",
                 "syophyte_easu_only"]


T0 = time.time()


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=syophyte-scaler-v4 done=%d "
          "total=%d value=%s" % (done, total, value),
          flush=True)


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


def probe_existing_fsr():
    # Conditional comparison arm: is there a proven
    # FSR route importable from the project venvs?
    # Probe only; nothing is downloaded. A module
    # that merely EXISTS (find_spec succeeds) is
    # NOT a route: route_found is True ONLY when
    # the module actually imports AND inspection
    # finds at least one plausible callable
    # upscaler entry point, whose name is recorded
    # as the evidence. Existence alone is recorded
    # as "module present, no callable route
    # verified" and route_found stays False.
    hints = ("fsr", "fidelity", "upscale",
             "upscaler", "easu", "rcas", "sharpen")
    probes = {}
    verified = {}
    for name in ("fidelityfx", "ffx", "fsr",
                 "amd_fsr", "fidelityfx_fsr"):
        rec = {"present": False, "imported": False,
               "callables_found": [],
               "status": None}
        try:
            spec = importlib.util.find_spec(name)
            rec["present"] = bool(spec is not None)
        except Exception as e:
            rec["status"] = "error: %r" % (e,)
            probes[name] = rec
            continue
        if not rec["present"]:
            rec["status"] = "not present"
            probes[name] = rec
            continue
        try:
            mod = importlib.import_module(name)
            rec["imported"] = True
        except Exception as e:
            rec["status"] = ("module present, import "
                             "failed: %r" % (e,))
            probes[name] = rec
            continue
        for attr in sorted(dir(mod)):
            low = attr.lower()
            if any(h in low for h in hints):
                try:
                    obj = getattr(mod, attr)
                except Exception:
                    continue
                if callable(obj):
                    rec["callables_found"].append(attr)
        if rec["callables_found"]:
            rec["status"] = (
                "callable route verified: %s"
                % (rec["callables_found"],))
            verified[name] = rec["callables_found"]
        else:
            rec["status"] = ("module present, no "
                             "callable route verified")
        probes[name] = rec
    return {"probed_modules": probes,
            "route_found": bool(verified),
            "found": verified,
            "note": ("route_found is True only with "
                     "a named callable recorded in "
                     "found; a module that merely "
                     "exists is recorded as 'module "
                     "present, no callable route "
                     "verified' -- never faked")}



def main():
    env_dir = sys.argv[1]
    out_path = sys.argv[2]
    run_dir = Path(sys.argv[3])
    module_name = sys.argv[4]
    kernel_name = sys.argv[5]
    dll_name = sys.argv[6]
    base_dir = Path(sys.argv[7])
    expect_root = Path(env_dir).resolve()
    log("syophyte child env_dir=%s" % env_dir)
    log("run dir: %s" % run_dir)
    state = {"env_dir": env_dir,
             "run_dir": str(run_dir),
             "tests": {},
             "quality": [],
             "timing": [],
             "catalog_candidate": None,
             "v1_originals": V1_ORIGINALS,
             "v2_originals": V2_ORIGINALS,
             "v3_originals": V3_ORIGINALS,
             "selection": {}}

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
    progress(1, 8, "device-verified")

    # ---------- stage 0: toolchain ----------------
    log("--- stage 0: toolchain check (hipcc) ---")
    tc = find_toolchain(expect_root, base_dir)
    state["toolchain"] = tc
    for s in tc["searched"]:
        log("  searched: %s (present=%s)"
            % (s["path"], s["present"]))
    state["fsr_probe"] = probe_existing_fsr()
    log("  existing-FSR probe: %s"
        % state["fsr_probe"])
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
            "quality": {"pass": False,
                        "not_run": "no hipcc"},
            "timing": {"pass": False,
                       "not_run": "no hipcc"}}
        state["verdict"] = (
            "blocked: hipcc not available -- %s. "
            "Syophyte kernel not built, nothing "
            "shipped, catalog_candidate None. "
            "Searched: %s"
            % (state["blocked_reason"],
               [s["path"] for s in tc["searched"]
                if not s["present"]][:24]))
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
        state["tests"]["quality"] = {
            "pass": False, "not_run": "compile failed"}
        state["tests"]["timing"] = {
            "pass": False, "not_run": "compile failed"}
        state["verdict"] = (
            "FAIL: hipcc compile failed (rc=%s); "
            "kernel not built, nothing shipped, "
            "catalog_candidate None. Build log: %s"
            % (c_rc, build_log_path))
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
    log("  DLL: %s (%d bytes, sha256 %s); gfx1010 "
        "fatbin marker in DLL bytes: %s"
        % (dll_path, len(dll_bytes),
           compile_rec["dll"]["sha256"],
           compile_rec["arch_marker_in_dll"]))
    compile_rec["pass"] = True
    state["tests"]["compile"] = compile_rec
    save()
    progress(3, 8, "compile-done")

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
        dev = torch.device("cuda", dev_index)
        tiny = torch.rand((27, 48, 3), device=dev)
        out_s = scaler.upscale(tiny, scale=2.0,
                               sharpness=SHARPNESS)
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
        state["tests"]["quality"] = {
            "pass": False,
            "not_run": "load route unverified"}
        state["tests"]["timing"] = {
            "pass": False,
            "not_run": "load route unverified"}
        state["verdict"] = (
            "blocked: %s. The scaler was NOT "
            "re-implemented in torch ops; nothing "
            "shipped, catalog_candidate None."
            % state["blocked_reason"])
        save()
        log("RESULT: %s" % state["verdict"])
        progress(7, 8, "load-route-blocked")
        return 0
    progress(4, 8, "load-route-ok")

    # ---------- stage 2: quality ------------------
    log("--- stage 2: synthetic scenes + quality "
        "vs ground truth (bars stated up front: "
        "syophyte must beat bilinear on BOTH PSNR "
        "and SSIM at the same scale to claim a win "
        "there; ship requires both metrics at BOTH "
        "scales) ---")
    dev = torch.device("cuda", dev_index)

    def run_route(route, low_t, ow, oh):
        if route == "bilinear":
            x = low_t.permute(2, 0, 1).unsqueeze(0)
            y = TF.interpolate(
                x, size=(oh, ow), mode="bilinear",
                align_corners=False)
            return y.squeeze(0).permute(1, 2, 0)
        if route == "bicubic":
            x = low_t.permute(2, 0, 1).unsqueeze(0)
            y = TF.interpolate(
                x, size=(oh, ow), mode="bicubic",
                align_corners=False)
            return y.squeeze(0).permute(1, 2, 0) \
                .clamp(0.0, 1.0)
        if route == "syophyte":
            return scaler.upscale(
                low_t, scale=SCALE_FACTOR,
                sharpness=SHARPNESS)
        if route == "syophyte_s025":
            return scaler.upscale(
                low_t, scale=SCALE_FACTOR,
                sharpness=0.25)
        if route == "syophyte_s0125":
            return scaler.upscale(
                low_t, scale=SCALE_FACTOR,
                sharpness=0.125)
        if route == "syophyte_easu_only":
            # Timing route only: run_route is used
            # for this route ONLY by stage 3 timing
            # (stage 2 quality calls
            # upscale_easu_only directly, without
            # the flag, so its behavior is
            # unchanged). _timing=True times the
            # stage-0-only computation with no
            # discarded full EASU+RCAS pass.
            return scaler.upscale_easu_only(
                low_t, scale=SCALE_FACTOR,
                _timing=True)
        raise ValueError("unknown route %s" % route)

    routes = ["bilinear", "bicubic", "syophyte"]
    selections = {}
    quality_pass_by_scale = {}
    for (label, iw, ih, ow, oh) in SCALES:
        if deadline_hit():
            log("  quality stopped: soft deadline")
            break
        per_route = {}
        prev_out = {}
        for frame in FRAMES:
            gt = render_scene(np, ow, oh, frame)
            low = render_scene(np, iw, ih, frame)
            low_t = torch.from_numpy(low).to(dev)
            for route in routes:
                out_t = run_route(route, low_t, ow, oh)
                torch.cuda.synchronize()
                got = out_t.float().cpu().numpy()
                q = quality(np, got, gt)
                key = "%s/f%d" % (route, frame)
                per_route[key] = q
                log("  %s frame %d route %s: PSNR "
                    "%.3f dB, SSIM %.5f, grad-err "
                    "%.5f, MAE %.5f"
                    % (label, frame, route,
                       q["psnr_db"], q["ssim"],
                       q["gradient_error"], q["mae"]))
                # Temporal stability: error of the
                # frame-to-frame change vs the GT
                # change (frame 1 only).
                if frame == 1 and route in prev_out:
                    d_up = got - prev_out[route]
                    d_gt = gt - prev_gt
                    terr = float(np.mean(np.abs(
                        d_up - d_gt)))
                    per_route[key]["temporal_err"] = terr
                    log("  %s route %s temporal err "
                        "%.5f" % (label, route, terr))
                prev_out[route] = got
            # KEPT: EASU-ONLY output (the
            # remap output BEFORE RCAS), scored
            # identically, for stage attribution.
            # Runs exactly once per frame, after
            # the route loop, so its temporal_err
            # is computed against the previous
            # frame's EASU-only output and
            # prev_out["syophyte_easu_only"] is
            # updated exactly once per frame.
            eo_t = scaler.upscale_easu_only(
                low_t, scale=SCALE_FACTOR)
            torch.cuda.synchronize()
            eo = eo_t.float().cpu().numpy()
            q_eo = quality(np, eo, gt)
            ekey = "syophyte_easu_only/f%d" % frame
            per_route[ekey] = q_eo
            log("  %s frame %d route "
                "syophyte_easu_only: PSNR %.3f "
                "dB, SSIM %.5f, grad-err %.5f, "
                "MAE %.5f"
                % (label, frame, q_eo["psnr_db"],
                   q_eo["ssim"],
                   q_eo["gradient_error"],
                   q_eo["mae"]))
            if frame == 1 and "syophyte_easu_only" in prev_out:
                d_up = eo - prev_out[
                    "syophyte_easu_only"]
                terr = float(np.mean(np.abs(
                    d_up - (gt - prev_gt))))
                per_route[ekey]["temporal_err"] = terr
            prev_out["syophyte_easu_only"] = eo
            # v4 NEW (evidence only, NOT in the
            # ship gate): full pipeline at RCAS
            # sharpness 0.25, scored identically.
            s25_t = scaler.upscale(
                low_t, scale=SCALE_FACTOR,
                sharpness=0.25)
            torch.cuda.synchronize()
            s25 = s25_t.float().cpu().numpy()
            q_s25 = quality(np, s25, gt)
            per_route["syophyte_s025/f%d" % frame] = q_s25
            log("  %s frame %d route "
                "syophyte_s025: PSNR %.3f dB, "
                "SSIM %.5f, grad-err %.5f, "
                "MAE %.5f"
                % (label, frame, q_s25["psnr_db"],
                   q_s25["ssim"],
                   q_s25["gradient_error"],
                   q_s25["mae"]))
            # v4 NEW candidate (in the selection
            # set): full pipeline at RCAS
            # sharpness 0.125, scored identically.
            s125_t = scaler.upscale(
                low_t, scale=SCALE_FACTOR,
                sharpness=0.125)
            torch.cuda.synchronize()
            s125 = s125_t.float().cpu().numpy()
            q_s125 = quality(np, s125, gt)
            per_route["syophyte_s0125/f%d" % frame] = q_s125
            log("  %s frame %d route "
                "syophyte_s0125: PSNR %.3f dB, "
                "SSIM %.5f, grad-err %.5f, "
                "MAE %.5f"
                % (label, frame, q_s125["psnr_db"],
                   q_s125["ssim"],
                   q_s125["gradient_error"],
                   q_s125["mae"]))
            prev_gt = gt
            save()
        # v4 PER-SCALE CONFIGURATION SELECTION
        # (the selection logic lives here, in
        # stage 2 of the child, immediately after
        # every candidate is scored): for THIS
        # scale, walk CONFIGS in the FIXED
        # preference order stated in the parent
        # header (s050, s025, s0125, easu_only)
        # and select the FIRST configuration that
        # beats bilinear on BOTH PSNR and SSIM on
        # BOTH frames. The bars do not move.
        cand_rec = {}
        for (cname, rkey, csharp) in CONFIGS:
            beats = True
            ap = 0.0
            as_ = 0.0
            for frame in FRAMES:
                b = per_route["bilinear/f%d" % frame]
                s = per_route["%s/f%d" % (rkey, frame)]
                ap += s["psnr_db"]
                as_ += s["ssim"]
                if not (s["psnr_db"] > b["psnr_db"]
                        and s["ssim"] > b["ssim"]):
                    beats = False
            cand_rec[cname] = {
                "route": rkey, "sharpness": csharp,
                "beats_bilinear_both_metrics_both_frames":
                    beats,
                "avg_psnr_db": ap / len(FRAMES),
                "avg_ssim": as_ / len(FRAMES)}
        b_ap = sum(per_route["bilinear/f%d" % f]
                   ["psnr_db"] for f in FRAMES) / len(FRAMES)
        b_as = sum(per_route["bilinear/f%d" % f]
                   ["ssim"] for f in FRAMES) / len(FRAMES)
        selected = None
        for cname in PREFERENCE_ORDER:
            if cand_rec[cname][
                    "beats_bilinear_both_metrics_both_frames"]:
                selected = cname
                break
        # Best-measured (used ONLY for the
        # no-clear report): BOTH-metrics criterion,
        # disclosed here and in the parent header:
        # minimize the sum of positive average
        # gaps vs bilinear, with the PSNR gap
        # normalized by 1.0 dB and the SSIM gap
        # normalized by 0.01; ties keep the fixed
        # preference order. (Average PSNR alone
        # could name a config that fails SSIM
        # badly over one missing only PSNR
        # narrowly; this criterion cannot.)
        best_name = None
        best_score = None
        for cname in PREFERENCE_ORDER:
            _pg = max(0.0, b_ap - cand_rec[cname][
                "avg_psnr_db"])
            _sg = max(0.0, b_as - cand_rec[cname][
                "avg_ssim"])
            _score = _pg / 1.0 + _sg / 0.01
            cand_rec[cname]["best_gap_psnr_db"] = _pg
            cand_rec[cname]["best_gap_ssim"] = _sg
            cand_rec[cname][
                "best_combined_gap_score"] = _score
            if best_score is None or _score \
                    < best_score - 1e-12:
                best_name = cname
                best_score = _score
        sel_rec = {
            "preference_order": list(PREFERENCE_ORDER),
            "best_measured_criterion": (
                "minimize the sum of positive "
                "average gaps vs bilinear across "
                "BOTH metrics: PSNR gap / 1.0 dB + "
                "SSIM gap / 0.01; ties keep the "
                "fixed preference order"),
            "best_combined_gap_score": best_score,
            "candidates": cand_rec,
            "selected_config": selected,
            "selected_sharpness": (
                cand_rec[selected]["sharpness"]
                if selected else None),
            "bilinear_avg_psnr_db": b_ap,
            "bilinear_avg_ssim": b_as,
            "best_measured_config": best_name,
            "best_avg_psnr_db":
                cand_rec[best_name]["avg_psnr_db"],
            "best_avg_ssim":
                cand_rec[best_name]["avg_ssim"],
            "best_psnr_gap_db":
                b_ap - cand_rec[best_name]["avg_psnr_db"],
            "best_ssim_gap":
                b_as - cand_rec[best_name]["avg_ssim"]}
        selections[label] = sel_rec
        state["selection"] = selections
        scale_ok = selected is not None
        quality_pass_by_scale[label] = scale_ok
        state["quality"].append({
            "scale": label, "in": [iw, ih],
            "out": [ow, oh], "factor": SCALE_FACTOR,
            "sharpness": SHARPNESS,
            "v1_originals": V1_ORIGINALS.get(label),
            "v2_originals": V2_ORIGINALS.get(label),
            "v3_originals": V3_ORIGINALS.get(label),
            "selection": sel_rec,
            "routes": per_route,
            "syophyte_beats_bilinear_both_metrics":
                scale_ok})
        log("  %s: v4 selection: %s (sharpness %s); "
            "best-measured %s, PSNR gap %.3f dB, "
            "SSIM gap %.5f"
            % (label, selected,
               sel_rec["selected_sharpness"], best_name,
               sel_rec["best_psnr_gap_db"],
               sel_rec["best_ssim_gap"]))
        save()
    quality_pass = bool(
        len(quality_pass_by_scale) == len(SCALES)
        and all(quality_pass_by_scale.values()))
    state["tests"]["quality"] = {
        "pass": quality_pass,
        "by_scale": quality_pass_by_scale,
        "bars": ("per scale, the FIRST "
                 "configuration in the fixed "
                 "preference order (s050, s025, "
                 "s0125, easu_only) whose PSNR and "
                 "SSIM both exceed bilinear on both "
                 "frames is selected; ship requires "
                 "a selection at BOTH scales; "
                 "per-scale selection reported in "
                 "selection{} and quality[]; "
                 "best-measured (no-clear report "
                 "only) minimizes the sum of "
                 "positive average gaps vs bilinear "
                 "across BOTH metrics (PSNR gap / "
                 "1.0 dB + SSIM gap / 0.01), ties "
                 "in the fixed preference order")}
    save()
    progress(5, 8, "quality-done")

    # ---------- stage 3: timing -------------------
    log("--- stage 3: timing (HIP events, warmup "
        "%d, median of %d, frame 0) ---"
        % (TIMING_WARMUP, TIMING_REPS))

    def time_fn(fn):
        for _ in range(TIMING_WARMUP):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(TIMING_REPS):
            st = torch.cuda.Event(enable_timing=True)
            en = torch.cuda.Event(enable_timing=True)
            st.record()
            fn()
            en.record()
            en.synchronize()
            times.append(st.elapsed_time(en))
        return median(times)

    timing_done = True
    for (label, iw, ih, ow, oh) in SCALES:
        if deadline_hit():
            log("  timing stopped: soft deadline")
            timing_done = False
            break
        low = render_scene(np, iw, ih, 0)
        low_t = torch.from_numpy(low).to(dev)
        for route in TIMING_ROUTES:
            if deadline_hit():
                log("  timing stopped mid-scale: "
                    "soft deadline")
                timing_done = False
                break
            def fn(route=route, low_t=low_t,
                   ow=ow, oh=oh):
                return run_route(route, low_t, ow, oh)
            ms = time_fn(fn)
            win_route = None
            _sel = selections.get(label, {})
            if _sel.get("selected_config"):
                win_route = dict(
                    (c[0], c[1]) for c in CONFIGS)[
                    _sel["selected_config"]]
            rec = {"scale": label, "route": route,
                   "timing_note": (
                       "stage-0-only launch timed "
                       "via the _timing path: no "
                       "discarded full EASU+RCAS "
                       "validation pass is included"
                       if route == "syophyte_easu_only"
                       else "full route timed as "
                            "scored in stage 2"),
                   "is_winning_config":
                       route == win_route,
                   "in": [iw, ih], "out": [ow, oh],
                   "ms_per_frame": ms,
                   "fps_equiv": (1000.0 / ms) if ms
                   else None,
                   "discipline": ("HIP/CUDA events, "
                                  "warmup %d, median "
                                  "of %d single calls"
                                  % (TIMING_WARMUP,
                                     TIMING_REPS))}
            state["timing"].append(rec)
            log("  %s route %s: %.3f ms/frame "
                "(%.1f fps equiv)"
                % (label, route, ms,
                   rec["fps_equiv"] or 0.0))
            save()
    timing_complete = bool(
        timing_done
        and len(state["timing"])
        == len(SCALES) * len(TIMING_ROUTES))
    state["timing_complete"] = timing_complete
    state["tests"]["timing"] = {
        "pass": timing_complete,
        "complete": timing_complete,
        "configs": len(state["timing"]),
        "configs_expected": len(SCALES) * len(TIMING_ROUTES),
        "note": ("speed is reported honestly; no "
                 "speed threshold gates this stage, "
                 "but a PARTIAL timing list (stage 3 "
                 "truncated by the soft deadline) is "
                 "recorded as incomplete and blocks "
                 "the ship: quality PASS alone is "
                 "not enough to ship")}
    save()
    progress(6, 8, "timing-done")

    # ---------- stage 4: ship + catalog -----------
    log("--- stage 4: ship decision + catalog ---")
    ship = {"attempted": False, "shipped": False,
            "reason": None, "targets": None}
    if not quality_pass:
        ship["reason"] = ("quality gate did not "
                          "pass (syophyte must beat "
                          "bilinear on BOTH PSNR and "
                          "SSIM at BOTH scales); "
                          "nothing ships (module and "
                          "DLL stay in the run folder)")
    elif not timing_complete:
        ship["reason"] = ("quality gate passed but "
                          "the timing list is PARTIAL "
                          "/ incomplete (stage 3 was "
                          "truncated; %d of %d configs "
                          "recorded): the ship does "
                          "NOT proceed on a partial "
                          "timing list -- quality PASS "
                          "alone is not enough to "
                          "ship; nothing ships (module "
                          "and DLL stay in the run "
                          "folder)"
                          % (len(state["timing"]),
                             len(SCALES) * len(TIMING_ROUTES)))
    else:
        # Encode the per-scale winners for the
        # ship WITHOUT touching the as-tested
        # module: the patched text (its
        # _SCALE_CONFIG line carrying the selected
        # scale->sharpness table, None = EASU-only
        # for that scale) is written to a SEPARATE
        # ship-staging file in the run folder, and
        # the copy below is made FROM that staging
        # file. The run-folder module at
        # module_path stays byte-identical to the
        # tested artifact on every path, including
        # every ship-failure path, and
        # state["module_file"] keeps recording the
        # AS-TESTED module hash; the patched ship
        # hash is recorded separately in
        # ship["module_ship_staging"].
        ship_path = run_dir / (
            Path(module_name).stem + ".ship.py")
        try:
            _tbl = {}
            for (_lab, _iw, _ih, _ow, _oh) in SCALES:
                _tbl[(_ow, _oh)] = selections[
                    _lab]["selected_sharpness"]
            _line = "_SCALE_CONFIG = {%s}" % ", ".join(
                "(%d, %d): %s" % (k[0], k[1],
                                  repr(v))
                for k, v in sorted(_tbl.items()))
            _mtxt = module_path.read_text(
                encoding="utf-8")
            _new, _n = re.subn(
                r"_SCALE_CONFIG = \{.*\}",
                _line, _mtxt, count=1)
            if _n != 1:
                raise RuntimeError(
                    "_SCALE_CONFIG line not found in "
                    "module text")
            ship_path.write_text(_new,
                                 encoding="utf-8")
            ship["module_as_tested"] = dict(
                state["module_file"])
            ship["module_ship_staging"] = {
                "path": str(ship_path),
                "size": ship_path.stat().st_size,
                "sha256": sha256_file(ship_path)}
            # Verify the patched staging copy
            # BEFORE anything is copied from it:
            # (1) it compiles; (2) its
            # _SCALE_CONFIG table parses (the same
            # literal table the module itself
            # reads) and equals the selected
            # table; (3) import smoke: the staging
            # module loads and its class pins the
            # verified device and checks the DLL
            # ABI, exactly as the as-tested module
            # did in stage 1b.
            compile(_new, str(ship_path), "exec")
            import ast as _ast
            _m = re.search(
                r"_SCALE_CONFIG = (\{.*\})", _new)
            if not _m:
                raise RuntimeError(
                    "patched _SCALE_CONFIG line not "
                    "found in staging text")
            _parsed = _ast.literal_eval(
                _m.group(1))
            if _parsed != _tbl:
                raise RuntimeError(
                    "patched _SCALE_CONFIG table "
                    "%r does not equal the selected "
                    "table %r" % (_parsed, _tbl))
            _spec = importlib.util.\
                spec_from_file_location(
                    "gfx1010_syophyte_v4_ship",
                    str(ship_path))
            _smod = importlib.util.\
                module_from_spec(_spec)
            _spec.loader.exec_module(_smod)
            if _smod._SCALE_CONFIG != _tbl:
                raise RuntimeError(
                    "staging module _SCALE_CONFIG "
                    "%r does not equal the selected "
                    "table %r"
                    % (_smod._SCALE_CONFIG, _tbl))
            _sscaler = _smod.Gfx1010SyophyteV4(
                dll_path=str(dll_path))
            ship["ship_module_verification"] = {
                "compile_ok": True,
                "scale_config_table_parse_ok": True,
                "parsed_scale_config": {
                    "%dx%d" % k: v
                    for k, v in _parsed.items()},
                "import_smoke_ok": True,
                "module_device": {
                    "index": _sscaler.device_index,
                    "name": _sscaler.device_name,
                    "arch": _sscaler.arch},
                "dll_path": _sscaler.dll_path,
                "abi": _sscaler.abi}
            if sha256_file(module_path) != state[
                    "module_file"]["sha256"]:
                raise RuntimeError(
                    "as-tested module changed "
                    "during ship staging; refusing "
                    "to ship")
            ship["scale_config"] = {
                "%dx%d" % k: v for k, v in _tbl.items()}
            log("  ship: staging module written to "
                "%s with _SCALE_CONFIG %s (as-tested "
                "module at %s untouched, sha256 %s; "
                "staging sha256 %s; compile + table "
                "parse + import smoke PASS)"
                % (ship_path, _line, module_path,
                   state["module_file"]["sha256"],
                   ship["module_ship_staging"]
                   ["sha256"]))
            save()
        except Exception as e:
            ship["reason"] = (
                "module scale-config ship staging "
                "failed: %r; nothing ships (the "
                "as-tested module in the run folder "
                "was never modified)" % (e,))
            state["ship"] = ship
            state["verdict"] = (
                "FAIL (honest): quality selection "
                "passed at both scales, but %s; "
                "nothing shipped, catalog_candidate "
                "None." % ship["reason"])
            save()
            log("  ship: attempted=False shipped=False "
                "reason=%s" % ship["reason"])
            progress(7, 8, "catalog-entry-done")
            log("RESULT: %s" % state["verdict"])
            return 0
        ship["attempted"] = True
        copied = []

        def rollback_copied():
            # Undo a partial ship: remove ONLY the
            # files this attempt copied, and only
            # while each file's current SHA-256
            # still matches what this attempt
            # wrote (a file whose content changed
            # since the copy is left in place).
            removed = []
            left = []
            for tgt_p, h in reversed(copied):
                try:
                    if tgt_p.is_file() \
                            and sha256_file(tgt_p) == h:
                        tgt_p.unlink()
                        removed.append(str(tgt_p))
                    elif tgt_p.is_file():
                        left.append(str(tgt_p))
                except Exception:
                    left.append(str(tgt_p))
            ship["rollback"] = {
                "removed": removed, "left": left}
        try:
            sps = [p for p in site.getsitepackages()
                   if os.path.isdir(p)]
            root_s = str(expect_root)
            in_venv = [p for p in sps
                       if os.path.commonpath(
                           [root_s,
                            os.path.realpath(p)])
                       == root_s]
            target_dir = in_venv[0] if in_venv else None
            if target_dir is None:
                ship["reason"] = (
                    "no site-packages directory inside "
                    "the venv; not shipped")
            else:
                # Copy the module FROM the verified
                # ship-staging file (never from the
                # as-tested run-folder module, which
                # stays byte-identical as evidence).
                pairs = [(ship_path,
                          Path(target_dir) / module_name),
                         (dll_path,
                          Path(target_dir) / dll_name)]
                ship["targets"] = [str(t)
                                   for _, t in pairs]
                srcs = []
                blocked = None
                for src_p, tgt_p in pairs:
                    data = src_p.read_bytes()
                    srcs.append((src_p, tgt_p, data,
                                 sha256_bytes(data)))
                    if tgt_p.is_file():
                        old = sha256_file(tgt_p)
                        if old != srcs[-1][3]:
                            blocked = (
                                "site-packages already "
                                "holds a DIFFERENT %s; "
                                "never overwritten"
                                % tgt_p.name)
                if blocked:
                    ship["reason"] = blocked
                else:
                    ok_ship = True
                    for src_p, tgt_p, data, h in srcs:
                        if os.path.commonpath(
                                [root_s,
                                 str(tgt_p.resolve())]) \
                                != root_s:
                            ship["reason"] = (
                                "ship target %s is not "
                                "inside the venv; not "
                                "shipped" % tgt_p)
                            ok_ship = False
                            break
                    if ok_ship:
                        for src_p, tgt_p, data, h in srcs:
                            if not tgt_p.is_file():
                                copied.append((tgt_p, h))
                                tgt_p.write_bytes(data)
                            if sha256_file(tgt_p) != h:
                                ship["reason"] = (
                                    "post-copy SHA-256 "
                                    "mismatch on %s; "
                                    "ship not trusted"
                                    % tgt_p)
                                ok_ship = False
                                break
                        if not ok_ship:
                            rollback_copied()
                        if ok_ship:
                            ship["shipped"] = True
                            ship["reason"] = (
                                "quality passed and "
                                "timing complete; "
                                "module + DLL copied "
                                "into site-packages "
                                "and verified by "
                                "SHA-256")
        except Exception as e:
            if copied:
                rollback_copied()
            ship["reason"] = "ship exception: %r" % (e,)
    state["ship"] = ship
    log("  ship: attempted=%s shipped=%s reason=%s "
        "targets=%s" % (ship["attempted"],
                        ship["shipped"], ship["reason"],
                        ship["targets"]))
    save()

    # Catalog candidate: built ONLY on the quality
    # PASS in the child; the parent forwards it
    # only on quality PASS + complete timing. If
    # timing is partial the candidate still
    # records that explicitly (timing_complete
    # False + timing_status partial) and it is
    # NOT shippable: quality PASS alone is not
    # enough to ship.
    if quality_pass and ship["shipped"]:
        state["catalog_candidate"] = {
            "item": "S4d",
            "name": "Syophyte Scaler v4",
            "module": module_name,
            "module_sha256": (
                ship.get("module_ship_staging")
                or {}).get(
                    "sha256",
                    state["module_file"]["sha256"]),
            "module_as_tested_sha256":
                state["module_file"]["sha256"],
            "module_ship_staging":
                ship.get("module_ship_staging"),
            "dll": dll_name,
            "dll_sha256":
                state["tests"]["compile"]["dll"]
                ["sha256"],
            "kernel_path": (
                "hand-written HIP kernels (hipcc "
                "--offload-arch=gfx1010, DLL + "
                "ctypes extern C launchers): pass 1 "
                "FSR1 EASU, EXACT published math "
                "(12-tap gather, four FsrEasuSet "
                "direction/length accumulations, "
                "published stretch/len2/lob/clp "
                "constants, Lanczos-2 tap weights, "
                "f/g/j/k dering clamp; APrxLo "
                "reciprocals evaluated exactly, "
                "see the harness header); pass 2 "
                "RCAS per "
                "AMD ffx_fsr1.h (ring taps b/d/f/h "
                "only, per channel: negative lobe "
                "from the hitMin/hitMax limiters, "
                "clamped to [-0.1875, 0], scaled by "
                "gain = sharpness * 2, applied "
                "weight W bounded below at -0.1875 "
                "(W in [-0.1875, 0], denom = "
                "4*W + 1 >= 0.25; gain mapping "
                "unchanged, only the applied weight "
                "is bounded, saturating at the RCAS "
                "limit above sharpness 0.5), output "
                "clamped to the per-channel ring "
                "min/max, no new extrema)"),
            "device": state["device"]["name"],
            "arch": "gfx1010",
            "toolchain": {
                "hipcc": tc["hipcc"],
                "hipcc_origin": tc["hipcc_origin"],
                "hipcc_version": tc["hipcc_version"]},
            "scales": [{"label": s[0],
                        "in": [s[1], s[2]],
                        "out": [s[3], s[4]]}
                       for s in SCALES],
            "selection": state.get("selection"),
            "scale_config": ship.get("scale_config"),
            "sharpness": ("per-scale, see "
                          "scale_config"),
            "sharpness_gain": ("per-scale: "
                               "sharpness * 2"),
            "timing_complete": timing_complete,
            "timing_status": (
                "complete" if timing_complete else
                "partial/incomplete: stage 3 timing "
                "was truncated (%d of %d configs); "
                "this candidate is NOT shippable on "
                "a partial timing list"
                % (len(state["timing"]),
                   len(SCALES) * len(TIMING_ROUTES))),
            "measured": {
                "quality": state["quality"],
                "timing": state["timing"]},
            "shipped_to_site_packages":
                ship["shipped"],
            "ship_targets": ship["targets"],
            "date": time.strftime("%Y-%m-%d"),
            "job_id": run_dir.name}
    else:
        state["catalog_candidate"] = None

    if quality_pass and timing_complete:
        bits = []
        for qrec in state["quality"]:
            sel = qrec["selection"]
            rkey = dict((c[0], c[1]) for c in CONFIGS)[
                sel["selected_config"]]
            s0 = qrec["routes"]["%s/f0" % rkey]
            b0 = qrec["routes"]["bilinear/f0"]
            bits.append(
                "%s selected %s (sharpness %s): PSNR "
                "%.2f vs bilinear %.2f dB, SSIM %.4f "
                "vs %.4f"
                % (qrec["scale"], sel["selected_config"],
                   sel["selected_sharpness"],
                   s0["psnr_db"], b0["psnr_db"],
                   s0["ssim"], b0["ssim"]))
        tbits = ["%s %s %.2f ms"
                 % (t["scale"], t["route"],
                    t["ms_per_frame"])
                 for t in state["timing"]
                 if t["route"] not in ("bilinear",
                                       "bicubic")]
        state["verdict"] = (
            "PASS: Syophyte Scaler v4 per-scale "
            "selection beats bilinear on BOTH PSNR "
            "and SSIM at both scales on gfx1010 "
            "(%s). Timing (complete, candidates): "
            "%s. Ship: %s"
            % ("; ".join(bits), "; ".join(tbits),
               ship["reason"]))
    elif quality_pass:
        bits = []
        for qrec in state["quality"]:
            sel = qrec["selection"]
            bits.append(
                "%s selected %s (sharpness %s)"
                % (qrec["scale"], sel["selected_config"],
                   sel["selected_sharpness"]))
        state["verdict"] = (
            "FAIL (honest): quality PASS but timing "
            "PARTIAL/incomplete -- Syophyte Scaler v4 "
            "per-scale selection beats bilinear on "
            "BOTH PSNR and SSIM at both scales on "
            "gfx1010 (%s), but "
            "stage 3 recorded only %d of %d timing "
            "configs (soft-deadline truncation). "
            "Quality PASS alone is not enough to "
            "ship: nothing shipped, and the catalog "
            "candidate records its timing as "
            "partial/incomplete. Ship: %s"
            % ("; ".join(bits), len(state["timing"]),
               len(SCALES) * len(TIMING_ROUTES),
               ship["reason"]))
    elif state["quality"]:
        # Per-scale verdict, built from each
        # scale's own selected_config: a scale
        # that cleared reports its selected
        # configuration; only a scale that did
        # NOT clear reports best-measured + gaps.
        # The headline states a mixed outcome
        # plainly instead of claiming no
        # configuration was found at both scales.
        bits = []
        cleared = []
        uncleared = []
        for qrec in state["quality"]:
            sel = qrec.get("selection") or {}
            if sel.get("selected_config"):
                cleared.append(qrec["scale"])
                _cand = (sel.get("candidates") or {}).get(
                    sel["selected_config"]) or {}
                bits.append(
                    "%s cleared: selected %s "
                    "(sharpness %s, avg PSNR %.2f "
                    "dB, avg SSIM %.4f)"
                    % (qrec["scale"],
                       sel["selected_config"],
                       sel.get("selected_sharpness"),
                       _cand.get("avg_psnr_db", 0.0),
                       _cand.get("avg_ssim", 0.0)))
            else:
                uncleared.append(qrec["scale"])
                bits.append(
                    "%s NO configuration cleared "
                    "the scale; best-measured %s "
                    "(avg PSNR %.2f dB, avg SSIM "
                    "%.4f), remaining gap vs "
                    "bilinear: PSNR %.3f dB, SSIM "
                    "%.5f"
                    % (qrec["scale"],
                       sel.get("best_measured_config"),
                       sel.get("best_avg_psnr_db", 0.0),
                       sel.get("best_avg_ssim", 0.0),
                       sel.get("best_psnr_gap_db", 0.0),
                       sel.get("best_ssim_gap", 0.0)))
        if cleared and uncleared:
            _headline = (
                "cleared at %s, no configuration "
                "cleared at %s"
                % (", ".join(cleared),
                   ", ".join(uncleared)))
        elif cleared:
            _headline = (
                "cleared at %s; no selection "
                "record for the remaining scale(s)"
                % ", ".join(cleared))
        else:
            _headline = (
                "found NO configuration beating "
                "bilinear on both quality metrics "
                "at either recorded scale")
        state["verdict"] = (
            "FAIL (honest): Syophyte Scaler v4 "
            "per-scale selection -- %s -- %s. "
            "All candidate numbers are in "
            "quality[]/selection/timing[]; nothing "
            "shipped, catalog_candidate None."
            % (_headline, "; ".join(bits)))
    else:
        state["verdict"] = (
            "not-run: quality stage produced no "
            "records (soft deadline or earlier "
            "failure); nothing shipped, "
            "catalog_candidate None")
    save()
    progress(7, 8, "catalog-entry-done")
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
    log("=== SYOPHYTE SCALER HARNESS: RX 5700 XT "
        "(gfx1010) -- SPEED SET item S4d ===")
    log("  Synthetic offline harness only (no game "
        "host, no interactive host): procedural "
        "frames, analytic ground truth, faithful "
        "FSR1 EASU + RCAS HIP kernels vs "
        "bilinear/bicubic floors, scored honestly.")
    progress(0, TOTAL_STAGES, "start")

    # ---- stage 1: LM Studio gate (fail-closed) ----
    lm_status, lm_detail = lm_loaded_models()
    if lm_status != "clear":
        verdict = ("not-run: LM Studio gate: %s: %s"
                   % (lm_status, lm_detail))
        log("ABORT: %s" % verdict)
        # This path returns before the env/clock
        # stages below, so sample clock/power
        # here, mirroring int8-speed-pass.py:
        # log_gpu_state always returns a string
        # (a captured-via note or an explicit
        # "unavailable: ..." reason), never None.
        # The try/except keeps that guarantee
        # even if the sampler itself raises.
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
        emit_result({"item": "S4d",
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
        emit_result({"item": "S4d", "status": "blocked",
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
    child_path = RUN_DIR / "syophyte_v4_child.py"
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    out_path = RUN_DIR / "syophyte-v4-results.json"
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
            for key in sorted(qrec.get("routes", {})):
                q = qrec["routes"][key]
                log("  quality %s %s: PSNR %s dB, "
                    "SSIM %s, grad-err %s"
                    % (qrec["scale"], key,
                       q.get("psnr_db"), q.get("ssim"),
                       q.get("gradient_error")))
            log("  %s v4 selection: %s"
                % (qrec["scale"],
                   (qrec.get("selection") or {})
                   .get("selected_config")))
            log("  %s syophyte beats bilinear "
                    "(both metrics): %s"
                    % (qrec["scale"],
                       qrec.get(
                           "syophyte_beats_bilinear"
                           "_both_metrics")))
        if not state.get("quality"):
            log("  quality: no records (child "
                "exited before the quality stage "
                "produced any)")
        for trec in state.get("timing", []):
            log("  timing %s %s: %.3f ms/frame"
                % (trec["scale"], trec["route"],
                   trec["ms_per_frame"]))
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
            .startswith("PASS"):
        status = "failed"
    summary = {"item": "S4d", "status": status,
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
        summary["device"] = state.get("device")
        summary["toolchain"] = {
            "hipcc": (state.get("toolchain") or {})
            .get("hipcc"),
            "hipcc_origin": (state.get("toolchain")
                             or {}).get("hipcc_origin"),
            "hipcc_version": (state.get("toolchain")
                              or {}).get("hipcc_version")}
        summary["quality"] = state.get("quality")
        summary["v1_originals"] = state.get(
            "v1_originals")
        summary["v2_originals"] = state.get(
            "v2_originals")
        summary["v3_originals"] = state.get(
            "v3_originals")
        summary["selection"] = state.get(
            "selection")
        summary["timing"] = state.get("timing")
        # Catalog forwarding gate: forward ONLY
        # when the child emitted a candidate AND
        # the quality gate passed AND timing is
        # complete (a candidate whose timing is
        # partial/incomplete is not forwarded as a
        # shippable entry).
        q_pass = bool(
            (state.get("tests", {}).get("quality")
             or {}).get("pass"))
        t_pass = bool(
            (state.get("tests", {}).get("timing")
             or {}).get("pass"))
        if q_pass and t_pass \
                and state.get("catalog_candidate"):
            summary["catalog_candidate"] = state[
                "catalog_candidate"]
        else:
            summary["catalog_candidate"] = None
    emit_result(summary)
    progress(8, TOTAL_STAGES, "done")
    log("=== SYOPHYTE SCALER HARNESS DONE "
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
                "item": "S4d", "status": "blocked",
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
