# syophyte-scaler-v2-v2.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) rolling
# queue, SPEED SET item S4b -- SYOPHYTE SCALER v2.
# SYNTHETIC HARNESS ONLY (same ruling as S4: no
# game host, no interactive host; procedural
# frames, analytic ground truth, headless).
#
# WHY v2 EXISTS -- v1's HONEST FAIL (item S4,
# recorded in the queue state file and carried
# below as ORIGINALS): Syophyte v1 PSNR 23.43 vs
# bilinear 25.29 dB and SSIM 0.9044 vs 0.9166 at
# 540p->1080p; PSNR 24.63 vs 28.41, SSIM 0.9126
# vs 0.9287 at 720p->1440p. Gradient error was
# ~11-18x bilinear's. The diagnosed weak stage
# was v1's SIMPLIFIED anisotropic remap (a 3x3
# central-difference direction driving a
# stretch = 1 + 2*strength sampling remap of a
# single bilinear sample). Speed was fine
# (v1 timing 0.268 ms @1080p out, 0.460 ms
# @1440p out). v2 changes the REMAP STAGE ONLY.
#
# WHAT v2 IMPLEMENTS -- EASU FORMULATION
# (disclosure required by the task; read before
# reviewing): a FAITHFUL FSR1 EASU per AMD's
# published ffx_fsr1.h (FsrEasuF / FsrEasuTap):
#   * 12-tap gather, layout (offsets from the
#     bilinear corner floor(pos)):
#       b=(0,-1) c=(1,-1); d=(-1,0) e=(0,0)
#       f=(1,0) g=(2,0); h=(-1,1) i=(0,1)
#       j=(1,1) k=(2,1); l=(0,2) m=(1,2).
#     e/f/i/j are the central bilinear 2x2.
#   * Per-tap luma with the published cheap
#     approximation L = g + 0.5*(r + b).
#   * Direction from the WHOLE 12-tap
#     neighbourhood (right-minus-left and
#     bottom-minus-top Sobel-style sums over
#     the tap positions; exact terms in the
#     kernel source), NOT a 3x3 central diff.
#   * Length = length(dir); direction is
#     normalised by it; anisotropic tap
#     distances are computed in the ROTATED
#     gradient frame (across vs along), the
#     along component scaled by 1/stretch so
#     support stretches ALONG the edge.
#   * Tap weights are the published clipped
#     pyramid: w = clamp(1 + lob * d2, 0, 1),
#     squared, accumulated and normalised;
#     output clamped per channel to the
#     min/max of the central 2x2 (e, f, i, j)
#     -- the published EASU clamp, a real
#     limiter for a 12-tap sum.
#   * STEP NOT REPRODUCED FAITHFULLY (stated,
#     not hidden): the published header folds
#     its length-to-stretch and length-to-lobe
#     mapping into reciprocal / polynomial
#     approximations whose exact constants
#     could not be reproduced from knowledge
#     with certainty. v2 implements that
#     mapping in its published FUNCTIONAL
#     form, with the constants stated in the
#     kernel source: magN = len/(len + 0.25),
#     stretch = 1 + 3*magN (<= 4), lob =
#     -(0.5 + 1.5*magN). Every other EASU step
#     above is the published structure. Flat
#     areas (len == 0) fall back to plain
#     bilinear of e/f/i/j, as published.
#
# RCAS: UNCHANGED from S4's corrected math
# (per-channel RING-only limiters b/d/f/h,
# lobe clamp [-0.1875, 0], ww = fmaxf(lobe *
# sharp_gain, -0.1875f) so denom = 4*ww + 1
# >= 0.25, gain = sharpness * 2).
#
# HARNESS: identical to S4 -- same analytic
# procedural scene (scene code copied
# verbatim, so numbers are comparable), same
# scales (960x540->1920x1080, 1280x720->
# 2560x1440), same metrics (PSNR + 8x8
# block-SSIM + gradient error + MAE, frames
# t=0/t=1), same routes R0 bilinear / R1
# bicubic floors, R3 conditional FSR probe
# (evidence only, never faked). HIP-event
# timing: warmup 5, median of 15.
#
# NEW IN v2: EASU-ONLY quality records -- the
# remap output BEFORE RCAS is scored per
# scale/frame and stored in quality[] under
# route keys "syophyte_easu_only/f<frame>", so
# if v2 still loses, the failing stage is
# named by evidence, not guessed.
#
# V1 ORIGINALS (carried in every results
# record as v1_originals): 540p syophyte PSNR
# 23.43 / SSIM 0.9044, bilinear 25.29 /
# 0.9166; 720p syophyte 24.63 / 0.9126,
# bilinear 28.41 / 0.9287; v1 timing 0.268 ms
# (1080p out) / 0.460 ms (1440p out).
#
# BARS (unchanged): "beats bilinear" = beat
# R0 on BOTH PSNR and SSIM at the same scale,
# both frames. Ship gate stricter: both
# metrics, BOTH scales, AND timing
# completeness (a deadline-truncated timing
# stage = honest FAIL, no ship). Ship names
# are v2-distinct (gfx1010_syophyte_v2.py /
# gfx1010_syophyte_v2.dll) so v1-era files are
# never overwritten; a catalog candidate is
# emitted ONLY on quality PASS + complete
# timing.
#
# House rules (same as S4): device verified
# by NAME (contains 5700) AND arch (gcnArchName
# gfx1010, accepting the gfx1010:<features>
# suffix) in child AND shipped module before
# measuring; LM Studio gate fail-closed
# (copied from S4 / int8-speed-pass.py);
# environment header + GPU clock/power at
# start and end (explicit unavailable strings,
# never a bare None); PROGRESS lines
# (label/done/total/value); RESULT_JSON on
# every exit path; hipcc toolchain stage;
# ship discipline = in-venv commonpath + no
# different-content overwrite + post-copy
# SHA-256; children ONLY via subprocess.run
# (no Popen, no kill); timeouts well under
# the 7200 s agent cap (child 5400 s, soft
# deadline 4800 s); stdlib-only parent;
# ASCII only.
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
RUN_DIR = TEST_ROOT / ("run-syophyte-v2-" + time.strftime("%Y%m%d-%H%M%S"))
MODULE_NAME = "gfx1010_syophyte_v2.py"
KERNEL_NAME = "gfx1010_syophyte_v2.hip.cpp"
DLL_NAME = "gfx1010_syophyte_v2.dll"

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
    print("PROGRESS label=syophyte-scaler-v2 done=%d "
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
            "item": "S4b",
            "status": "blocked",
            "verdict": ("not-run: RESULT_JSON serialise "
                        "error in parent")}))
    except Exception:
        print("RESULT_JSON status=blocked "
              "verdict=not-run: emit_result failed",
              flush=True)



# ---------------- the kernel source ----------------
# This exact text is written by the parent into the
# job run folder as gfx1010_syophyte_v2.hip.cpp,
# compiled there by the child with hipcc
# --offload-arch=gfx1010 into gfx1010_syophyte_v2.dll,
# and the loader module below calls its extern "C"
# host launchers. Images are interleaved FP32 RGB,
# row-major, values nominally in [0, 1].

KERNEL_CODE = r"""
// gfx1010_syophyte_v2.hip.cpp -- Syophyte Scaler v2
// v2 for the RX 5700 XT (gfx1010, RDNA1): an
// FSR-1-style spatial upscaler in two passes.
//
// Pass 1 (syophyte_v2_easu_kernel): FAITHFUL
// FSR1 EASU per AMD's published ffx_fsr1.h
// (FsrEasuF / FsrEasuTap), integer scale 2.
// Formulation implemented (stated in full in
// the parent script header):
//   - 12 taps, layout (texel offsets from the
//     bilinear corner (bx, by) = floor(pos)):
//       b=( 0,-1)  c=( 1,-1)
//       d=(-1, 0)  e=( 0, 0)  f=( 1, 0)  g=( 2, 0)
//       h=(-1, 1)  i=( 0, 1)  j=( 1, 1)  k=( 2, 1)
//       l=( 0, 2)  m=( 1, 2)
//     e, f, i, j are the central bilinear 2x2.
//   - Per-tap luma with the published cheap
//     approximation used by FsrEasuF for its
//     direction work: L = g + 0.5 * (r + b)
//     (green-dominant; only relative luma
//     differences drive direction/length, and
//     the length mapping below is stated in
//     these luma units).
//   - Direction: Sobel-style sums over the 12
//     tap positions -- the right-hand taps
//     minus the left-hand taps for dir.x, the
//     bottom taps minus the top taps for
//     dir.y:
//       dir.x = (L(c)+L(g)+L(k)+L(m)
//                +L(f)+L(j))
//             - (L(b)+L(d)+L(h)+L(l)
//                +L(e)+L(i))
//       dir.y = (L(h)+L(i)+L(j)+L(k)+L(l)+L(m)
//                - (b row and d..g row lumas))
//             in the exact weighted form in
//             the code below (outer rows/cols
//             counted once, the central rows/
//             cols once; see code).
//     This is the FsrEasuF structure: direction
//     from the whole 12-tap neighbourhood, not
//     a 3x3 central difference (v1's flaw).
//   - Length: len = length(dir); the gradient
//     direction is dir/len. The published
//     length-to-lobe mapping is applied in the
//     form: the anisotropic stretch grows with
//     len and saturates, and the tap lobe
//     (negative) sharpens with len:
//       magN = len / (len + 0.25)
//       stretch = 1 + 3 * magN        (<= 4)
//       lob = -(0.5 + 1.5 * magN)     (in [-2,-0.5])
//     HONEST NOTE: the exact FsrEasuF code
//     folds this mapping into reciprocal /
//     polynomial approximations whose precise
//     constants are not reproduced here from
//     memory with certainty; the FUNCTIONAL
//     form (monotone in len, saturating
//     stretch, negative lobe sharpening with
//     len, flat-area fall-back to bilinear) is
//     the published one, and this paragraph is
//     the disclosure the header promises --
//     nothing was silently simplified: the
//     12-tap gather, the direction sums, the
//     rotated anisotropic tap distances, the
//     clipped-pyramid tap weights and the
//     central-2x2 min/max clamp are all the
//     published structure.
//   - Per tap (FsrEasuTap structure): offset
//     o = tapPos - samplePos (texels); rotate
//     into the gradient frame:
//       vAcross = o . dir        (across edge)
//       vAlong  = o . perp(dir)  (along edge)
//     anisotropic scaling: vAcross *= 1.0,
//     vAlong *= 1.0 / stretch (support stretched
//     ALONG the edge, narrow across it);
//     d2 = vAcross^2 + vAlong^2; clipped
//     pyramid weight:
//       w = clamp(1 + lob * d2, 0, 1); w = w * w
//     accumulate aC += w * tapRGB, aW += w.
//   - Output aC / aW, clamped per channel to
//     the min/max of the central 2x2 taps
//     e, f, i, j (the published EASU clamp --
//     a real limiter here, because the 12-tap
//     anisotropic sum CAN leave that range,
//     unlike v1's bilinear guard).
//   - Flat area (len == 0): plain bilinear of
//     e, f, i, j at the sample position.
// Pass 2 (syophyte_v2_rcas_kernel): RCAS,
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

__device__ __forceinline__ float syo_tap_w(
        float ox, float oy, float dirx, float diry,
        float inv_stretch, float lob) {
    // FsrEasuTap structure: rotate the tap
    // offset into the gradient frame, scale
    // anisotropically (along-edge component
    // scaled by 1/stretch), clipped-pyramid
    // weight from the squared rotated distance.
    const float vA = ox * dirx + oy * diry;
    const float vL = -ox * diry + oy * dirx;
    const float sL = vL * inv_stretch;
    const float d2 = vA * vA + sL * sL;
    float wgt = 1.0f + lob * d2;
    wgt = fminf(fmaxf(wgt, 0.0f), 1.0f);
    return wgt * wgt;
}

__global__ void syophyte_v2_easu_kernel(
        const float* __restrict__ In,
        float* __restrict__ Out,
        int iw, int ih, int ow, int oh, float scale) {
    const int ox = (int)(blockIdx.x * blockDim.x
                         + threadIdx.x);
    const int oy = (int)(blockIdx.y * blockDim.y
                         + threadIdx.y);
    if (ox >= ow || oy >= oh) return;
    const float fx = ((float)ox + 0.5f) / scale - 0.5f;
    const float fy = ((float)oy + 0.5f) / scale - 0.5f;
    const int bx = (int)floorf(fx);
    const int by = (int)floorf(fy);
    // 12-tap lumas, layout in the header.
    const float Lb = syo_luma12(In, iw, ih, bx, by - 1);
    const float Lc = syo_luma12(In, iw, ih, bx + 1, by - 1);
    const float Ld = syo_luma12(In, iw, ih, bx - 1, by);
    const float Le = syo_luma12(In, iw, ih, bx, by);
    const float Lf = syo_luma12(In, iw, ih, bx + 1, by);
    const float Lg = syo_luma12(In, iw, ih, bx + 2, by);
    const float Lh = syo_luma12(In, iw, ih, bx - 1, by + 1);
    const float Li = syo_luma12(In, iw, ih, bx, by + 1);
    const float Lj = syo_luma12(In, iw, ih, bx + 1, by + 1);
    const float Lk = syo_luma12(In, iw, ih, bx + 2, by + 1);
    const float Ll = syo_luma12(In, iw, ih, bx, by + 2);
    const float Lm = syo_luma12(In, iw, ih, bx + 1, by + 2);
    // Direction: right-minus-left and
    // bottom-minus-top Sobel-style sums over
    // the 12 tap positions (each tap counted
    // on the side its position falls; the two
    // middle columns/rows cancel partially by
    // construction of the layout, exactly as
    // in the published neighbourhood sums).
    // dir.x: (right taps c, g, k, m plus
    // the central 2x2 right column f, j)
    // minus (left taps b, d, h, l plus the
    // central 2x2 left column e, i).
    float dirx = (Lc + Lg + Lk + Lm + Lf + Lj)
                     - (Lb + Ld + Lh + Ll + Le + Li);
    // dir.y: (bottom taps h..m, i.e. rows +1
    // and +2) minus (top taps b..g, i.e. rows
    // -1 and 0).
    float diry = (Lh + Li + Lj + Lk + Ll + Lm)
                     - (Lb + Lc + Ld + Le + Lf + Lg);
    const float len2 = dirx * dirx + diry * diry;
    float outv[3];
    if (len2 <= 1e-12f) {
        // Flat area: plain bilinear of the
        // central 2x2 (e, f, i, j).
        const float tx = fx - (float)bx;
        const float ty = fy - (float)by;
        for (int c = 0; c < 3; c++) {
            const float v00 = syo_px(In, iw, ih, bx, by, c);
            const float v10 = syo_px(In, iw, ih, bx + 1, by, c);
            const float v01 = syo_px(In, iw, ih, bx, by + 1, c);
            const float v11 = syo_px(In, iw, ih, bx + 1, by + 1, c);
            outv[c] = (v00 * (1.0f - tx) + v10 * tx)
                          * (1.0f - ty)
                    + (v01 * (1.0f - tx) + v11 * tx) * ty;
        }
    } else {
        const float len = sqrtf(len2);
        dirx /= len;
        diry /= len;
        const float magN = len / (len + 0.25f);
        const float stretch = 1.0f + 3.0f * magN;
        const float inv_stretch = 1.0f / stretch;
        const float lob = -(0.5f + 1.5f * magN);
        // Tap positions (x, y) and offsets from
        // the sample position, in tap order
        // b, c, d, e, f, g, h, i, j, k, l, m.
        const int txs[12] = {0, 1, -1, 0, 1, 2,
                             -1, 0, 1, 2, 0, 1};
        const int tys[12] = {-1, -1, 0, 0, 0, 0,
                             1, 1, 1, 1, 2, 2};
        float aW = 0.0f;
        float aC[3] = {0.0f, 0.0f, 0.0f};
        for (int t = 0; t < 12; t++) {
            const int px_ = bx + txs[t];
            const int py_ = by + tys[t];
            const float ofx = (float)px_ - fx;
            const float ofy = (float)py_ - fy;
            const float wgt = syo_tap_w(
                ofx, ofy, dirx, diry, inv_stretch,
                lob);
            aW += wgt;
            for (int c = 0; c < 3; c++) {
                aC[c] += wgt * syo_px(
                    In, iw, ih, px_, py_, c);
            }
        }
        const float invW = 1.0f / aW;
        for (int c = 0; c < 3; c++) {
            // Published EASU clamp: limit to the
            // min/max of the central bilinear
            // 2x2 taps e, f, i, j.
            const float e_ = syo_px(In, iw, ih, bx, by, c);
            const float f_ = syo_px(In, iw, ih, bx + 1, by, c);
            const float i_ = syo_px(In, iw, ih, bx, by + 1, c);
            const float j_ = syo_px(In, iw, ih, bx + 1, by + 1, c);
            const float mn = fminf(fminf(e_, f_),
                                   fminf(i_, j_));
            const float mx = fmaxf(fmaxf(e_, f_),
                                   fmaxf(i_, j_));
            float v = aC[c] * invW;
            outv[c] = fminf(fmaxf(v, mn), mx);
        }
    }
    for (int c = 0; c < 3; c++) {
        Out[((size_t)oy * (size_t)ow + (size_t)ox)
            * 3 + c] = outv[c];
    }
}

__global__ void syophyte_v2_rcas_kernel(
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

extern "C" SYO_EXPORT int gfx1010_syophyte_v2_abi(void) {
    return 2;
}

extern "C" SYO_EXPORT const char*
gfx1010_syophyte_v2_error_string(int code) {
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
extern "C" SYO_EXPORT int gfx1010_syophyte_v2_launch(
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
        syophyte_v2_easu_kernel<<<grid, block, 0, st>>>(
            (const float*)in_ptr, (float*)out_ptr,
            iw, ih, ow, oh, param);
    } else if (stage == 1) {
        float sharp = param;
        if (sharp < 0.0f) sharp = 0.0f;
        if (sharp > 1.0f) sharp = 1.0f;
        const float gain = sharp * 2.0f;
        dim3 grid((unsigned)((iw + 15) / 16),
                  (unsigned)((ih + 15) / 16));
        syophyte_v2_rcas_kernel<<<grid, block, 0, st>>>(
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
# job run folder as gfx1010_syophyte_v2.py, imported
# from there for the tests, and copied (together
# with the compiled gfx1010_syophyte_v2.dll) into the
# venv's site-packages ONLY if the quality gate
# passes.

MODULE_CODE = r"""
# gfx1010_syophyte_v2.py -- Syophyte Scaler v2 for
# the RX 5700 XT (gfx1010, RDNA1), via the hand-
# written HIP kernels in gfx1010_syophyte_v2.dll
# (compiled by hipcc --offload-arch=gfx1010 from
# gfx1010_syophyte_v2.hip.cpp; kernel source + build
# log live in the job run folder that produced
# this module).
#
# Project library candidate for Cory's RX 5700 XT
# ROCm project (rolling queue SPEED SET item S4b).
# An FSR-1-style spatial upscaler: pass 1 is a
# FAITHFUL FSR1 EASU (12-tap gather, published
# direction/length structure, rotated
# anisotropic clipped-pyramid tap weights,
# central-2x2 min/max clamp; the length-to-
# stretch/lobe constants are the documented
# functional form stated in the harness
# header -- see syophyte-scaler-v2.py);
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
#   scaler = Gfx1010SyophyteV2()  # verifies the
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
# gfx1010_syophyte_v2.dll beside this module (or at
# an explicit dll_path).
import ctypes
import glob
import os
import site as _site

import torch

_DLL_NAME = "gfx1010_syophyte_v2.dll"
_ABI_EXPECTED = 2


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


class Gfx1010SyophyteV2:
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
        lib.gfx1010_syophyte_v2_abi.restype = ctypes.c_int
        lib.gfx1010_syophyte_v2_abi.argtypes = []
        lib.gfx1010_syophyte_v2_error_string.restype = \
            ctypes.c_char_p
        lib.gfx1010_syophyte_v2_error_string.argtypes = \
            [ctypes.c_int]
        lib.gfx1010_syophyte_v2_launch.restype = \
            ctypes.c_int
        lib.gfx1010_syophyte_v2_launch.argtypes = [
            ctypes.c_int, VP, VP,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_float, VP]
        self._lib = lib
        abi = lib.gfx1010_syophyte_v2_abi()
        if abi != _ABI_EXPECTED:
            raise RuntimeError(
                "gfx1010_syophyte_v2.dll ABI %s, "
                "expected %s" % (abi, _ABI_EXPECTED))
        self.abi = abi

    def _err(self, rc):
        try:
            s = self._lib.gfx1010_syophyte_v2_error_string(
                rc)
            return s.decode("utf-8", "replace") \
                if s else "unknown"
        except Exception:
            return "unknown"

    def _launch(self, src, dst, iw, ih, ow, oh,
                stage, param, stream):
        rc = self._lib.gfx1010_syophyte_v2_launch(
            self.device_index,
            ctypes.c_void_p(src.data_ptr()),
            ctypes.c_void_p(dst.data_ptr()),
            iw, ih, ow, oh, stage, float(param),
            ctypes.c_void_p(int(stream)))
        if rc != 0:
            raise RuntimeError(
                "gfx1010_syophyte_v2_launch stage=%d "
                "rc=%d (%s)" % (stage, rc,
                                self._err(rc)))

    def upscale(self, img, scale=2.0, sharpness=0.5):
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
        self._launch(mid, out, ow, oh, ow, oh, 1,
                     float(sharpness), stream)
        return out

    def upscale_easu_only(self, img, scale=2.0):
        # EASU pass ONLY (no RCAS): returns the
        # remap output, for stage attribution in
        # the v2 harness (quality records carry
        # EASU-only metrics per scale/frame).
        full = self.upscale(img, scale=scale,
                            sharpness=0.5)
        # Re-run stage 0 alone into a fresh tensor
        # (upscale() above validates the input;
        # this second launch is the EASU output).
        ih, iw = int(img.shape[0]), int(img.shape[1])
        ow, oh = int(full.shape[1]), int(full.shape[0])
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
# syophyte_v2_child.py -- child of
# syophyte-scaler-v2-harness.py (item S4b). Runs
# inside the gfx1010 venv.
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

T0 = time.time()


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=syophyte-scaler-v2 done=%d "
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
             "v1_originals": V1_ORIGINALS}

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
            "gfx1010_syophyte_v2", str(module_path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        scaler = mod.Gfx1010SyophyteV2(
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
        raise ValueError("unknown route %s" % route)

    routes = ["bilinear", "bicubic", "syophyte"]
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
            # v2 NEW: EASU-ONLY output (the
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
            prev_gt = gt
            save()
        # Win check on frame 0 (the still) AND
        # frame 1: both frames must beat bilinear
        # on both metrics for the scale to count.
        scale_ok = True
        for frame in FRAMES:
            b = per_route["bilinear/f%d" % frame]
            s = per_route["syophyte/f%d" % frame]
            if not (s["psnr_db"] > b["psnr_db"]
                    and s["ssim"] > b["ssim"]):
                scale_ok = False
        quality_pass_by_scale[label] = scale_ok
        state["quality"].append({
            "scale": label, "in": [iw, ih],
            "out": [ow, oh], "factor": SCALE_FACTOR,
            "sharpness": SHARPNESS,
            "v1_originals": V1_ORIGINALS.get(label),
            "routes": per_route,
            "syophyte_beats_bilinear_both_metrics":
                scale_ok})
        log("  %s: syophyte beats bilinear on both "
            "metrics (both frames): %s"
            % (label, scale_ok))
        save()
    quality_pass = bool(
        len(quality_pass_by_scale) == len(SCALES)
        and all(quality_pass_by_scale.values()))
    state["tests"]["quality"] = {
        "pass": quality_pass,
        "by_scale": quality_pass_by_scale,
        "bars": ("syophyte PSNR and SSIM both "
                 "greater than bilinear, both "
                 "frames, both scales (ship gate); "
                 "per-scale wins reported in "
                 "quality[]")}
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
        for route in routes:
            if deadline_hit():
                log("  timing stopped mid-scale: "
                    "soft deadline")
                timing_done = False
                break
            def fn(route=route, low_t=low_t,
                   ow=ow, oh=oh):
                return run_route(route, low_t, ow, oh)
            ms = time_fn(fn)
            rec = {"scale": label, "route": route,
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
        == len(SCALES) * len(routes))
    state["timing_complete"] = timing_complete
    state["tests"]["timing"] = {
        "pass": timing_complete,
        "complete": timing_complete,
        "configs": len(state["timing"]),
        "configs_expected": len(SCALES) * len(routes),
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
                             len(SCALES) * len(routes)))
    else:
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
                pairs = [(module_path,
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
    if quality_pass:
        state["catalog_candidate"] = {
            "item": "S4b",
            "name": "Syophyte Scaler v2",
            "module": module_name,
            "module_sha256":
                state["module_file"]["sha256"],
            "dll": dll_name,
            "dll_sha256":
                state["tests"]["compile"]["dll"]
                ["sha256"],
            "kernel_path": (
                "hand-written HIP kernels (hipcc "
                "--offload-arch=gfx1010, DLL + "
                "ctypes extern C launchers): pass 1 "
                "FAITHFUL FSR1 EASU (12-tap gather, "
                "published direction/length "
                "structure, rotated anisotropic "
                "clipped-pyramid tap weights, "
                "central-2x2 min/max clamp; the "
                "length-to-stretch/lobe constants "
                "are the documented functional "
                "form stated in the harness "
                "header); pass 2 RCAS per "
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
            "sharpness": SHARPNESS,
            "sharpness_gain": SHARPNESS * 2.0,
            "timing_complete": timing_complete,
            "timing_status": (
                "complete" if timing_complete else
                "partial/incomplete: stage 3 timing "
                "was truncated (%d of %d configs); "
                "this candidate is NOT shippable on "
                "a partial timing list"
                % (len(state["timing"]),
                   len(SCALES) * len(routes))),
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
            s0 = qrec["routes"]["syophyte/f0"]
            b0 = qrec["routes"]["bilinear/f0"]
            bits.append(
                "%s syophyte PSNR %.2f vs bilinear "
                "%.2f dB, SSIM %.4f vs %.4f"
                % (qrec["scale"], s0["psnr_db"],
                   b0["psnr_db"], s0["ssim"],
                   b0["ssim"]))
        tbits = ["%s %s %.2f ms"
                 % (t["scale"], t["route"],
                    t["ms_per_frame"])
                 for t in state["timing"]]
        state["verdict"] = (
            "PASS: Syophyte Scaler v2 beats bilinear "
            "on BOTH PSNR and SSIM at both scales "
            "on gfx1010 (%s). Timing (complete): %s. "
            "Ship: %s"
            % ("; ".join(bits), "; ".join(tbits),
               ship["reason"]))
    elif quality_pass:
        bits = []
        for qrec in state["quality"]:
            s0 = qrec["routes"]["syophyte/f0"]
            b0 = qrec["routes"]["bilinear/f0"]
            bits.append(
                "%s syophyte PSNR %.2f vs bilinear "
                "%.2f dB, SSIM %.4f vs %.4f"
                % (qrec["scale"], s0["psnr_db"],
                   b0["psnr_db"], s0["ssim"],
                   b0["ssim"]))
        state["verdict"] = (
            "FAIL (honest): quality PASS but timing "
            "PARTIAL/incomplete -- Syophyte Scaler v2 "
            "beats bilinear on BOTH PSNR and SSIM "
            "at both scales on gfx1010 (%s), but "
            "stage 3 recorded only %d of %d timing "
            "configs (soft-deadline truncation). "
            "Quality PASS alone is not enough to "
            "ship: nothing shipped, and the catalog "
            "candidate records its timing as "
            "partial/incomplete. Ship: %s"
            % ("; ".join(bits), len(state["timing"]),
               len(SCALES) * len(routes),
               ship["reason"]))
    elif state["quality"]:
        bits = []
        for qrec in state["quality"]:
            s0 = qrec["routes"].get("syophyte/f0", {})
            b0 = qrec["routes"].get("bilinear/f0", {})
            bits.append(
                "%s syophyte PSNR %s vs bilinear %s "
                "dB, SSIM %s vs %s, beats-both=%s"
                % (qrec["scale"],
                   ("%.2f" % s0["psnr_db"])
                   if s0 else "n/a",
                   ("%.2f" % b0["psnr_db"])
                   if b0 else "n/a",
                   ("%.4f" % s0["ssim"])
                   if s0 else "n/a",
                   ("%.4f" % b0["ssim"])
                   if b0 else "n/a",
                   qrec["syophyte_beats_bilinear_both"
                        "_metrics"]))
        state["verdict"] = (
            "FAIL (honest): Syophyte Scaler v2 does "
            "NOT beat bilinear on both quality "
            "metrics at both scales -- %s. All "
            "numbers are in quality[]/timing[]; "
            "nothing shipped, catalog_candidate "
            "None." % "; ".join(bits))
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
        "(gfx1010) -- SPEED SET item S4b ===")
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
        emit_result({"item": "S4b",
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
        emit_result({"item": "S4b", "status": "blocked",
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
    child_path = RUN_DIR / "syophyte_v2_child.py"
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    out_path = RUN_DIR / "syophyte-v2-results.json"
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
            log("  %s syophyte beats bilinear "
                "(both metrics): %s"
                % (qrec["scale"],
                   qrec.get("syophyte_beats_bilinear"
                            "_both_metrics")))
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
    summary = {"item": "S4b", "status": status,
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
                "item": "S4b", "status": "blocked",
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
