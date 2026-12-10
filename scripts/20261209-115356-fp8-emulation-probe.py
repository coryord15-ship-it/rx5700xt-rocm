# fp8-emulation-probe.py
#
# Joe Link job: can Cory's RX 5700 XT (gfx1010 /
# RDNA1) do FP8-format GEMM? Item 4f of the RX 5700
# XT rolling queue (capability-parity set).
#
# Why this probe exists: RDNA4 runs FP8 matrix math
# natively; RDNA1 has NO FP8 hardware. The parity
# claim this project exists to earn is that RDNA1
# CAN DO everything RDNA4 can do, just slower --
# native, shimmed, or emulated, with speed and
# error measured honestly. This probe tests the
# EMULATION route for FP8: values are stored in
# FP8 E4M3 bytes (half the bytes of FP16), decoded
# back to FP16 at the boundary, and the GEMM runs
# on the proven FP16 rocBLAS gemm_ex path from
# gfx1010-first-test.py (datatype f16_r = 150,
# FP32 compute). The verdict is a working FP8-
# format GEMM on gfx1010 with measured error +
# speed, or a documented wall with evidence.
#
# The codec: OCP E4M3FN -- 1 sign bit, 4 exponent
# bits (bias 7), 3 mantissa bits; S.1111.111 is
# NaN, there are NO infinities, max normal is 448,
# smallest subnormal is 2^-9. Encoding is round-
# to-nearest-even and saturates to +-448 for
# out-of-range finite values (NaN only from NaN).
# The scalar codec is pure stdlib (math/bisect);
# the data path uses a numpy lookup table built
# from that same scalar decode plus a vectorised
# nearest-entry encoder, and the two are cross-
# checked against each other inside the unit test.
# The codec is UNIT-TESTED before any GPU work
# (all 256 byte patterns round-trip except the NaN
# patterns, which are checked as NaN; known values;
# midpoint ties-to-even; saturation). A codec
# failure fails the job closed before measuring.
# (numpy is used because item 4's child proved it
# present in the gfx1010 venv; the scalar codec
# itself needs no numpy.)
#
# Error discipline (the honest deliverable is the
# MEASURED error, not a tuned pass/fail): for every
# shape, FP32 matrices are generated, then
#   (a) TOTAL error: the FP8-format route's output
#       vs an FP64 CPU reference computed from the
#       ORIGINAL FP32 inputs;
#   (b) GEMM-ONLY error: the same output vs an FP64
#       reference computed from the DEQUANTIZED
#       (E4M3 -> FP16) inputs -- this isolates the
#       GEMM's own arithmetic error from the E4M3
#       quantization error of the inputs, which is
#       also recorded separately;
#   (c) CONTROL: a plain FP16 GEMM (same inputs
#       rounded to FP16 only) with its own total and
#       GEMM-only errors, so the FP8-format error
#       PREMIUM over FP16 is a measured number.
# Errors are reported as relative RMS (RMS of the
# difference / RMS of the reference) + max abs.
# Tolerance stated up front, never tuned after the
# fact: the route is judged BROKEN only if its
# GEMM-only rel RMS exceeds the control's GEMM-only
# rel RMS by more than GATE_FACTOR x plus GATE_EPS
# (2.0x + 1e-4) at a correctness shape -- i.e. the
# FP16 GEMM underneath stopped behaving like FP16.
# The total error is reported as measured, whatever
# it is: that number IS the deliverable.
#
# Timing discipline (item 4's): shapes M in
# {320, 576, 1024, 2048}, N = K = 4096; warmup 10
# rounds of 3 calls, median of 11 measurements of
# 3 calls, HIP events; TFLOPS for the FP8-format
# route and the FP16 control. The host-side E4M3
# encode/decode time is measured and reported
# SEPARATELY per shape and is never folded into
# the GEMM number. Every record and verdict string
# labels this route EMULATED.
#
# Identity discipline (load-bearing, inherited from
# items 4/4e): the PC's resident card is a 9070 XT
# (gfx1201). The HIP stage selects the device whose
# name contains "5700" AND requires "gfx1010" in
# the raw hipGetDeviceProperties struct bytes
# before any measuring -- the job REFUSES rather
# than ever benchmark the wrong card.
#
# Documentation standard: environment header (ROCm
# / torch versions, driver, venv, GPU name+arch,
# input file names AND sizes); GPU clock / power
# sampled at start AND end via the proven amdsmi /
# rocm-smi route (reported in-band as unavailable
# if no route yields data -- never faked);
# PROGRESS lines; a final RESULT_JSON with the
# codec test result, per-shape errors (total +
# GEMM-only + FP16 control), speeds, and verdict.
#
# House rules: parent is stdlib only; LM Studio
# gate fail-closed (copied from mtp-sidecar-bench /
# int4-gemm-probe: abort on loaded AND on
# indeterminate); no process killing (children are
# launched ONLY via subprocess.run with a timeout
# -- no Popen, no kill/terminate anywhere); no LM
# Studio / Unsloth state changes; no writes outside
# this job's own run folder under gfx1010-test;
# argv-form subprocess only; stdin DEVNULL for
# every child; soft deadline 6000 s (Joe Link agent
# hard cap is 7200 s), child timeout and in-child
# deadline comfortably under it.
# ASCII only.
import json
import os
import platform
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
TEST_ROOT = BASE / "gfx1010-test"
TEST_VENV = TEST_ROOT / "venv-gfx1010"
RUN_DIR = TEST_ROOT / ("run-fp8-" + time.strftime("%Y%m%d-%H%M%S"))

LM_BASE = "http://127.0.0.1:1298"
SOFT_DEADLINE_S = 6000
CHILD_TIMEOUT_S = 3000
SMI_TIMEOUT_S = 60
VENV_PROBE_TIMEOUT_S = 120

FP16_BASELINE_NOTE = ("FP16 rocBLAS baseline (Dec 8, 2026): "
                      "4.1-4.3 TF across M=320-2048, N=K=4096")
TOLERANCE_NOTE = ("tolerance stated up front: GEMM-only error "
                  "gate = control GEMM-only rel RMS x 2.0 + 1e-4; "
                  "total error is reported as measured")

START = time.time()


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=fp8-probe done=%d total=%d "
          "value=%s" % (done, total, value), flush=True)


def elapsed():
    return time.time() - START


def deadline_hit():
    return elapsed() > SOFT_DEADLINE_S


def file_size_or_none(path):
    try:
        return Path(path).stat().st_size
    except Exception:
        return None


# ---------------- subprocess helper ----------------

def run_capture(exe, args, timeout_s, cwd=None):
    """argv-form only; stdin DEVNULL; bounded timeout.
    subprocess.run's timeout terminates only that
    child -- nothing else on the machine is touched.
    (This is the ONLY launch mechanism in this file:
    no Popen, no kill/terminate anywhere.)"""
    try:
        p = subprocess.run([str(exe)] + list(args),
                           capture_output=True, text=True,
                           stdin=subprocess.DEVNULL,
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


# ---------------- LM Studio gate ----------------
# Copied verbatim from int4-gemm-probe.py (the fixed
# fail-closed version from mtp-sidecar-bench.py).

def lm_loaded_models():
    """Fail-closed LM Studio gate check.

    Returns (status, detail) where status is one of:
      "loaded"       -- positively established that a
                        model is loaded; detail is the
                        list of loaded model ids.
      "clear"        -- positively established that no
                        model is loaded (a well-formed
                        response listing no loaded
                        model, or LM Studio definitively
                        not running; see below).
      "indeterminate" -- the check cannot establish
                        the state; detail is the reason.
                        Callers MUST abort on this.

    A connection-refused error on the LM Studio port
    counts as "clear" (not running): LM Studio serves
    its API from that exact loopback port, so a
    refusal means no process is listening there at
    all, hence no LM Studio model can be loaded and
    competing for VRAM. Every other failure -- any
    HTTP error status, a timeout, a malformed or
    structurally unexpected response, or any other
    exception -- is ambiguous (the server might be
    running with a model loaded) and is therefore
    "indeterminate", never "clear".
    """
    import errno
    import socket
    import urllib.error
    try:
        req = urllib.request.Request(
            LM_BASE + "/api/v0/models",
            headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            status_code = getattr(r, "status", None)
            if status_code is not None \
                    and status_code != 200:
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
                          VENV_PROBE_TIMEOUT_S)
    body = (out or "").strip()
    if rc is None or not body or body.startswith("ERROR"):
        return [], ("unavailable (rc=%s): %s"
                    % (rc, body[:200] if body
                       else "no output"))
    return [ln.rstrip() for ln in body.splitlines()
            if ln.strip()], "ok"


VENV_PROBE_CODE = (
    "import json, sys\n"
    "out = {'torch': None, 'hip': None, 'devices': []}\n"
    "try:\n"
    "    import torch\n"
    "    out['torch'] = torch.__version__\n"
    "    try:\n"
    "        out['hip'] = torch.version.hip\n"
    "    except Exception:\n"
    "        pass\n"
    "    n = torch.cuda.device_count() \\\n"
    "        if torch.cuda.is_available() else 0\n"
    "    for i in range(n):\n"
    "        p = torch.cuda.get_device_properties(i)\n"
    "        out['devices'].append({\n"
    "            'index': i, 'name': p.name,\n"
    "            'gcnArchName': getattr(p, 'gcnArchName', None)})\n"
    "except Exception as e:\n"
    "    out['error'] = repr(e)\n"
    "print(json.dumps(out))\n")


def venv_probe():
    """ROCm/torch versions + device name/arch list
    from the gfx1010 venv's own python. Read-only."""
    py = TEST_VENV / "Scripts" / "python.exe"
    if not py.is_file():
        return None, "gfx1010 venv python missing: %s" % py
    rc, out = run_capture(py, ["-c", VENV_PROBE_CODE],
                          VENV_PROBE_TIMEOUT_S)
    for line in (out or "").splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line), "ok"
            except Exception:
                pass
    return None, ("venv probe produced no JSON "
                  "(rc=%s): %s" % (rc, (out or "")[:300]))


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
    log("  run dir (ONLY writable location): %s" % RUN_DIR)
    log("  venv (input): %s (present=%s)"
        % (TEST_VENV, TEST_VENV.is_dir()))
    venv_py = TEST_VENV / "Scripts" / "python.exe"
    log("  venv python (input file): %s (%s bytes)"
        % (venv_py, file_size_or_none(venv_py)))
    probe, probe_detail = venv_probe()
    if probe is not None:
        log("  ROCm/torch (gfx1010 venv): torch %s, "
            "hip %s" % (probe.get("torch"),
                        probe.get("hip")))
        if probe.get("error"):
            log("  venv probe error: %s" % probe["error"])
        for d in probe.get("devices", []):
            log("  venv device %s: %s (arch %s)"
                % (d.get("index"), d.get("name"),
                   d.get("gcnArchName")))
    else:
        log("  ROCm/torch (gfx1010 venv): %s"
            % probe_detail)
    adapters = registry_display_adapters()
    if adapters:
        for a in adapters:
            log("  driver (registry): %s | driver %s"
                % (a["name"], a["driver"]))
    else:
        log("  driver (registry): no adapters read "
            "(see line above)")
    cim_lines, cim_detail = driver_via_cim()
    if cim_lines:
        for ln in cim_lines:
            log("  driver (CIM): %s" % ln)
    else:
        log("  driver (CIM): %s" % cim_detail)
    log("  expected GPU: AMD Radeon RX 5700 XT "
        "(gfx1010, RDNA1). Presence counts ONLY when "
        "the child verifies the device by name AND "
        "gfx1010 arch in the hipGetDeviceProperties "
        "struct bytes; indexes are never assumed.")
    log("  route under test: FP8 E4M3 format, EMULATED "
        "(E4M3 bytes -> FP16 dequantize -> proven FP16 "
        "rocBLAS gemm_ex). RDNA1 has no FP8 hardware.")
    log("  %s" % TOLERANCE_NOTE)
    return {"venv_probe": probe,
            "registry_adapters": adapters,
            "cim_lines": cim_lines}


# ---------------- GPU clock / power ----------------
# Proven route from fsr-gate1b / records-retest.py:
# amdsmi / rocm-smi executables inside the project
# venvs. If no route yields data, the state is
# reported in-band as unavailable -- never faked.

def find_smi_exes():
    found = []
    for root in (str(TEST_ROOT / "venv-gfx1010"),
                 str(BASE / "venv-rocm10")):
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
    if deadline_hit():
        msg = ("skipped: soft deadline reached before "
               "the %s GPU state could be sampled" % tag)
        log("  %s" % msg)
        return msg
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
            if deadline_hit():
                break
            rc, out = run_capture(exe, [sub], SMI_TIMEOUT_S)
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



# ---------------- child script ----------------
# Everything GPU happens here, run by the venv's
# own python. Results JSON is flushed after every
# record so a hard crash still leaves the earlier
# findings on disk.

CHILD_CODE = r'''
import bisect
import ctypes
import glob
import hashlib
import json
import math
import os
import site
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# rocblas_datatype values proven on this stack by
# gfx1010-first-test.py (gemm_ex produced correct,
# reference-checked results with exactly these):
# f16_r = 150 for the data types, f32_r = 151 for
# the compute type; alpha/beta are FP32 scalars.
ROC_F16_R = 150
ROC_F32_R = 151
ROC_OP_N = 111
ROC_ALGO_STD = 0

HIPM_H2D = 1
HIPM_D2H = 2

SEED = 20261209
CORRECT_SHAPES = [(256, 256, 256), (320, 4096, 4096)]
SWEEP_MS = [320, 576, 1024, 2048]
N = 4096
K = 4096
CHILD_SOFT_DEADLINE_S = 2400

# Tolerance, stated up front (never tuned after
# seeing numbers): the FP8-format route is judged
# BROKEN only if its GEMM-only rel RMS error beats
# this gate against the plain-FP16 control's
# GEMM-only rel RMS error on the same inputs. The
# total error is reported as measured regardless.
GATE_FACTOR = 2.0
GATE_EPS = 1e-4

INPUT_SCALE = 0.5

T0 = time.time()
TOTAL_STEPS = 8


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=fp8-probe done=%d total=%d "
          "value=%s" % (done, total, value), flush=True)


def deadline_hit():
    return time.time() - T0 > CHILD_SOFT_DEADLINE_S


def median(vals):
    s = sorted(vals)
    return s[len(s) // 2]


# ---------- OCP E4M3FN codec (scalar, stdlib) ----
# 1 sign bit, 4 exponent bits (bias 7), 3 mantissa
# bits. S.1111.111 is NaN; no infinities; max
# normal 448 (S.1111.110); subnormals are
# mant * 2^-9, smallest subnormal 2^-9.

def e4m3_decode_scalar(b):
    sign = -1.0 if (b & 0x80) else 1.0
    exp = (b >> 3) & 0x0F
    mant = b & 0x07
    if exp == 0x0F and mant == 0x07:
        return math.nan
    if exp == 0:
        return sign * mant * (2.0 ** -9)
    return sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))


E4M3_TABLE = [e4m3_decode_scalar(b) for b in range(256)]
# Magnitudes of bytes 0x00..0x7E (0.0 .. 448.0),
# strictly nondecreasing; byte 0x7F is NaN and is
# NOT a magnitude candidate.
E4M3_MAG = E4M3_TABLE[:127]


def e4m3_encode_scalar(x):
    """Round-to-nearest-even encode of a Python
    float to an E4M3FN byte. Finite out-of-range
    values saturate to +-448 (0x7E); NaN encodes to
    the NaN pattern with its sign; signed zero is
    preserved."""
    if math.isnan(x):
        return 0xFF if math.copysign(1.0, x) < 0 else 0x7F
    sign_bit = 0x80 if math.copysign(1.0, x) < 0 else 0x00
    a = abs(x)
    if a == 0.0:
        return sign_bit
    if a >= E4M3_MAG[-1]:
        return sign_bit | 0x7E
    i = bisect.bisect_left(E4M3_MAG, a)
    # a > 0 and a < 448, and E4M3_MAG[0] == 0.0, so
    # 1 <= i <= 126 and the neighbours are i-1, i.
    lo = i - 1
    hi = i
    d_lo = a - E4M3_MAG[lo]
    d_hi = E4M3_MAG[hi] - a
    if d_lo < d_hi:
        pick = lo
    elif d_hi < d_lo:
        pick = hi
    else:
        # Exact midpoint: round to the even byte
        # (mantissa LSB 0 == even byte value).
        pick = lo if (lo % 2 == 0) else hi
    return sign_bit | pick


# ---------- codec data path (numpy) ---------------
# Decode is a lookup into tables built from the
# scalar decode above (every E4M3 value is exactly
# representable in FP16 and FP32, so the gathers
# are exact). Encode is a vectorised nearest-entry
# search over E4M3_MAG implementing the identical
# round-to-nearest-even rule; the unit test cross-
# checks it against the scalar encoder.

def e4m3_luts(np):
    lut16 = np.array(E4M3_TABLE, dtype=np.float16)
    lut64 = np.array(E4M3_TABLE, dtype=np.float64)
    mag = np.array(E4M3_MAG, dtype=np.float64)
    return lut16, lut64, mag


def e4m3_encode_np(np, mag, arr):
    a64 = np.abs(arr.astype(np.float64))
    sign = np.signbit(arr).astype(np.uint8) << 7
    idx = np.searchsorted(mag, a64, side="left")
    out = np.zeros(arr.shape, dtype=np.uint8)
    sat = a64 >= mag[-1]
    out[sat] = 0x7E
    live = (~sat) & (idx >= 1)
    if np.any(live):
        hi = np.minimum(idx[live], 126)
        lo = hi - 1
        d_lo = a64[live] - mag[lo]
        d_hi = mag[hi] - a64[live]
        pick = np.where(d_lo < d_hi, lo,
                        np.where(d_hi < d_lo, hi,
                                 np.where(lo % 2 == 0,
                                          lo, hi)))
        out[live] = pick.astype(np.uint8)
    # idx == 0 happens only for a == 0.0 (mag[0] is
    # 0.0 and searchsorted left of a positive value
    # is >= 1): byte 0, already in `out`.
    out = out | sign
    nan_mask = np.isnan(arr)
    if np.any(nan_mask):
        out[nan_mask] = 0x7F | (
            np.signbit(arr[nan_mask]).astype(np.uint8)
            << 7)
    return out


def codec_unit_test(np):
    """Runs BEFORE any GPU work. Returns a result
    dict; result["pass"] False fails the job closed.
    Covers: all-256 decode->encode round-trip (NaN
    patterns checked as NaN), known values, exact-
    midpoint ties-to-even for every adjacent pair,
    saturation, and (when numpy is present) a
    vectorised-vs-scalar cross-check on random
    values plus every table value."""
    failures = []

    def check(cond, what):
        if not cond:
            failures.append(what)

    # Table sanity: magnitudes nondecreasing, max
    # normal and smallest subnormal as specified.
    check(all(E4M3_MAG[i] <= E4M3_MAG[i + 1]
              for i in range(126)),
          "magnitude table not nondecreasing")
    check(E4M3_TABLE[0x7E] == 448.0, "0x7E != 448")
    check(E4M3_TABLE[0x01] == 2.0 ** -9,
          "0x01 != smallest subnormal 2^-9")
    check(math.isnan(E4M3_TABLE[0x7F]), "0x7F not NaN")
    check(math.isnan(E4M3_TABLE[0xFF]), "0xFF not NaN")

    # All-256 round-trip.
    rt_ok = True
    for b in range(256):
        v = E4M3_TABLE[b]
        if b in (0x7F, 0xFF):
            if not math.isnan(v):
                rt_ok = False
            nan_in = math.copysign(math.nan,
                                   -1.0 if b & 0x80
                                   else 1.0)
            if e4m3_encode_scalar(nan_in) != b:
                rt_ok = False
        else:
            if e4m3_encode_scalar(v) != b:
                rt_ok = False
    check(rt_ok, "all-256 round-trip failed")

    # Known values, both directions. A list of
    # pairs, NOT a dict: -0.0 == 0.0 as a dict key
    # and would silently collapse the two zeros.
    known = [(1.0, 0x38), (0.5, 0x30), (2.0, 0x40),
             (-1.0, 0xB8), (448.0, 0x7E),
             (-448.0, 0xFE), (2.0 ** -9, 0x01),
             (2.0 ** -6, 0x08), (0.0, 0x00),
             (-0.0, 0x80)]
    kv_ok = True
    for val, byte in known:
        if e4m3_encode_scalar(val) != byte:
            kv_ok = False
        dv = e4m3_decode_scalar(byte)
        if math.copysign(1.0, dv) != math.copysign(1.0, val) \
                or abs(dv) != abs(val):
            kv_ok = False
    check(kv_ok, "known-value checks failed")

    # Ties-to-even at every adjacent midpoint.
    tie_ok = True
    for i in range(126):
        mid = (E4M3_MAG[i] + E4M3_MAG[i + 1]) / 2.0
        want = i if (i % 2 == 0) else i + 1
        if e4m3_encode_scalar(mid) != want:
            tie_ok = False
    check(tie_ok, "midpoint ties-to-even failed")

    # Saturation: finite out-of-range and infinities
    # clamp to +-448; they never become NaN.
    sat_ok = (e4m3_encode_scalar(1000.0) == 0x7E
              and e4m3_encode_scalar(-1000.0) == 0xFE
              and e4m3_encode_scalar(math.inf) == 0x7E
              and e4m3_encode_scalar(-math.inf) == 0xFE
              and e4m3_encode_scalar(1e30) == 0x7E)
    check(sat_ok, "saturation checks failed")

    vec = "skipped (numpy unavailable)"
    if np is not None:
        lut16, lut64, mag = e4m3_luts(np)
        # Every table value through the vectorised
        # encoder must reproduce its byte (NaN
        # patterns excluded; tested scalar-side).
        vals = np.array(
            [E4M3_TABLE[b] for b in range(256)
             if b not in (0x7F, 0xFF)], dtype=np.float32)
        want = np.array(
            [b for b in range(256)
             if b not in (0x7F, 0xFF)], dtype=np.uint8)
        got = e4m3_encode_np(np, mag, vals)
        vec_ok = bool(np.array_equal(got, want))
        # Random cross-check vs the scalar encoder,
        # across normal / subnormal / saturating
        # ranges.
        rng = np.random.default_rng(SEED)
        probe = np.concatenate([
            (rng.standard_normal(20000)
             * 0.5).astype(np.float32),
            (rng.standard_normal(5000)
             * 2.0 ** -8).astype(np.float32),
            (rng.standard_normal(5000)
             * 500.0).astype(np.float32)])
        got = e4m3_encode_np(np, mag, probe)
        want = np.array(
            [e4m3_encode_scalar(float(v)) for v in probe],
            dtype=np.uint8)
        vec_ok = vec_ok and bool(np.array_equal(got, want))
        # LUT gathers are exact: lut64 of every byte
        # equals the scalar table (NaN aside).
        gather = lut64[np.arange(256, dtype=np.uint8)]
        for b in range(256):
            if b in (0x7F, 0xFF):
                continue
            if float(gather[b]) != E4M3_TABLE[b]:
                vec_ok = False
        vec = "pass" if vec_ok else "FAIL"
        check(vec_ok, "vectorised codec cross-check failed")

    result = {"pass": not failures,
              "roundtrip_all_256": rt_ok,
              "known_values": kv_ok,
              "ties_to_even": tie_ok,
              "saturation": sat_ok,
              "vectorized_crosscheck": vec,
              "failures": failures}
    return result


# ---------- stack discovery / provenance ----------

def sha256_file(path):
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def loaded_dll_path(name):
    k32 = ctypes.windll.kernel32
    k32.GetModuleHandleW.restype = ctypes.c_void_p
    k32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    k32.GetModuleFileNameW.restype = ctypes.c_uint
    k32.GetModuleFileNameW.argtypes = [
        ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint]
    h = k32.GetModuleHandleW(name)
    if not h:
        return None
    buf = ctypes.create_unicode_buffer(32768)
    n = k32.GetModuleFileNameW(h, buf, 32768)
    if n == 0:
        return None
    return buf.value


def discover(expect_root):
    roots = []
    try:
        roots += site.getsitepackages()
    except Exception:
        pass
    roc_hits, hip_hits, bin_dirs = [], [], []
    for r in roots:
        if not r or not os.path.isdir(r):
            continue
        roc_hits += glob.glob(
            os.path.join(r, "**", "rocblas.dll"),
            recursive=True)
        hip_hits += [h for h in glob.glob(
            os.path.join(r, "**", "amdhip64*.dll"),
            recursive=True)
            if os.path.basename(h).lower().startswith(
                "amdhip64")]
        for hit in glob.glob(
                os.path.join(r, "_rocm_sdk*", "bin")):
            if os.path.isdir(hit):
                bin_dirs.append(hit)
    roc_hits = sorted(set(roc_hits))
    hip_hits = sorted(set(hip_hits))
    for h in roc_hits + hip_hits:
        bin_dirs.append(os.path.dirname(h))
    bin_dirs = sorted(set(bin_dirs))
    for d in bin_dirs:
        try:
            os.add_dll_directory(d)
        except Exception:
            pass

    def under(p):
        try:
            Path(p).resolve().relative_to(expect_root)
            return True
        except Exception:
            return False

    return {
        "rocblas": (roc_hits[0] if roc_hits else None),
        "hip": (hip_hits[0] if hip_hits else None),
        "rocblas_under": (under(roc_hits[0])
                          if roc_hits else False),
        "hip_under": (under(hip_hits[0])
                      if hip_hits else False),
    }


def provenance(dll_path):
    name = os.path.basename(dll_path)
    inst_hash = sha256_file(dll_path)
    loaded = loaded_dll_path(name)
    info = {"name": name, "installed": dll_path,
            "installed_sha256": inst_hash,
            "loaded": loaded}
    if not loaded:
        info["error"] = "module not loaded"
        return info, False
    if Path(loaded).resolve() != Path(dll_path).resolve():
        info["error"] = "loaded path != installed path"
        return info, False
    loaded_hash = sha256_file(loaded)
    info["loaded_sha256"] = loaded_hash
    if loaded_hash != inst_hash:
        info["error"] = "loaded sha256 != installed"
        return info, False
    return info, True


class Hip:
    def __init__(self, dll_path):
        self.lib = ctypes.CDLL(dll_path)
        VP = ctypes.c_void_p
        lib = self.lib
        lib.hipInit.restype = ctypes.c_int
        lib.hipInit.argtypes = [ctypes.c_uint]
        lib.hipGetDeviceCount.restype = ctypes.c_int
        lib.hipGetDeviceCount.argtypes = [
            ctypes.POINTER(ctypes.c_int)]
        lib.hipSetDevice.restype = ctypes.c_int
        lib.hipSetDevice.argtypes = [ctypes.c_int]
        lib.hipDeviceSynchronize.restype = ctypes.c_int
        lib.hipDeviceSynchronize.argtypes = []
        lib.hipMalloc.restype = ctypes.c_int
        lib.hipMalloc.argtypes = [
            ctypes.POINTER(VP), ctypes.c_size_t]
        lib.hipFree.restype = ctypes.c_int
        lib.hipFree.argtypes = [VP]
        lib.hipMemcpy.restype = ctypes.c_int
        lib.hipMemcpy.argtypes = [
            VP, VP, ctypes.c_size_t, ctypes.c_int]
        lib.hipEventCreate.restype = ctypes.c_int
        lib.hipEventCreate.argtypes = [
            ctypes.POINTER(VP)]
        lib.hipEventRecord.restype = ctypes.c_int
        lib.hipEventRecord.argtypes = [VP, VP]
        lib.hipEventSynchronize.restype = ctypes.c_int
        lib.hipEventSynchronize.argtypes = [VP]
        lib.hipEventElapsedTime.restype = ctypes.c_int
        lib.hipEventElapsedTime.argtypes = [
            ctypes.POINTER(ctypes.c_float), VP, VP]
        lib.hipEventDestroy.restype = ctypes.c_int
        lib.hipEventDestroy.argtypes = [VP]
        self._name_fn = None
        try:
            fn = lib.hipDeviceGetName
            fn.restype = ctypes.c_int
            fn.argtypes = [ctypes.c_char_p, ctypes.c_int,
                           ctypes.c_int]
            self._name_fn = fn
        except Exception:
            self._name_fn = None
        self._props_fn = None
        try:
            fn = lib.hipGetDeviceProperties
            fn.restype = ctypes.c_int
            fn.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self._props_fn = fn
        except Exception:
            self._props_fn = None

    def device_name(self, idx):
        if self._name_fn is not None:
            buf = ctypes.create_string_buffer(512)
            rc = self._name_fn(buf, 512, idx)
            if rc == 0 and buf.value:
                return buf.value.decode(
                    "utf-8", "replace")
        if self._props_fn is not None:
            raw = ctypes.create_string_buffer(8192)
            rc = self._props_fn(
                ctypes.cast(raw, ctypes.c_void_p), idx)
            if rc == 0:
                name = raw.raw[:256].split(b"\x00")[0]
                if name:
                    return name.decode(
                        "utf-8", "replace")
        return None

    def malloc(self, nbytes):
        p = ctypes.c_void_p()
        rc = self.lib.hipMalloc(
            ctypes.byref(p), ctypes.c_size_t(nbytes))
        if rc != 0 or not p.value:
            raise RuntimeError("hipMalloc rc=%d" % rc)
        return p

    def free(self, p):
        try:
            self.lib.hipFree(p)
        except Exception:
            pass

    def h2d(self, dst, src_bytes):
        src = ctypes.create_string_buffer(
            src_bytes, len(src_bytes))
        rc = self.lib.hipMemcpy(
            dst, ctypes.cast(src, ctypes.c_void_p),
            ctypes.c_size_t(len(src_bytes)), HIPM_H2D)
        if rc != 0:
            raise RuntimeError("hipMemcpy H2D rc=%d"
                                 % rc)

    def d2h(self, src, nbytes):
        buf = ctypes.create_string_buffer(nbytes)
        rc = self.lib.hipMemcpy(
            ctypes.cast(buf, ctypes.c_void_p), src,
            ctypes.c_size_t(nbytes), HIPM_D2H)
        if rc != 0:
            raise RuntimeError("hipMemcpy D2H rc=%d"
                                 % rc)
        return buf.raw

    def event(self):
        e = ctypes.c_void_p()
        rc = self.lib.hipEventCreate(ctypes.byref(e))
        if rc != 0:
            raise RuntimeError("hipEventCreate rc=%d"
                                 % rc)
        return e

    def time_calls(self, fn, calls):
        s = self.event()
        e = self.event()
        try:
            self.lib.hipEventRecord(s, None)
            for _ in range(calls):
                fn()
            self.lib.hipEventRecord(e, None)
            self.lib.hipEventSynchronize(e)
            ms = ctypes.c_float(0.0)
            rc = self.lib.hipEventElapsedTime(
                ctypes.byref(ms), s, e)
            if rc != 0:
                raise RuntimeError(
                    "hipEventElapsedTime rc=%d" % rc)
            return ms.value / calls
        finally:
            self.lib.hipEventDestroy(s)
            self.lib.hipEventDestroy(e)


class Rocblas:
    """The proven FP16 gemm_ex path from
    gfx1010-first-test.py: f16_r data, f32_r
    compute, FP32 alpha/beta scalars, column-major,
    no transposes (lda=m, ldb=k, ldc=m)."""

    def __init__(self, dll_path):
        self.lib = ctypes.CDLL(dll_path)
        lib = self.lib
        VP = ctypes.c_void_p
        lib.rocblas_create_handle.restype = \
            ctypes.c_int
        lib.rocblas_create_handle.argtypes = [
            ctypes.POINTER(VP)]
        lib.rocblas_destroy_handle.restype = \
            ctypes.c_int
        lib.rocblas_destroy_handle.argtypes = [VP]
        lib.rocblas_gemm_ex.restype = ctypes.c_int
        lib.rocblas_gemm_ex.argtypes = [
            VP, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            VP, VP, ctypes.c_int, ctypes.c_int,
            VP, ctypes.c_int, ctypes.c_int, VP,
            VP, ctypes.c_int, ctypes.c_int,
            VP, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_uint]
        self.handle = VP()
        rc = lib.rocblas_create_handle(
            ctypes.byref(self.handle))
        if rc != 0:
            raise RuntimeError(
                "rocblas_create_handle rc=%d" % rc)
        self._alpha = ctypes.c_float(1.0)
        self._beta = ctypes.c_float(0.0)
        self._pa = ctypes.cast(
            ctypes.byref(self._alpha), VP)
        self._pb = ctypes.cast(
            ctypes.byref(self._beta), VP)

    def gemm_ex_fp16(self, m, n, k, a_ptr, b_ptr,
                     c_ptr):
        VP = ctypes.c_void_p
        return self.lib.rocblas_gemm_ex(
            self.handle, ROC_OP_N, ROC_OP_N, m, n, k,
            self._pa, VP(a_ptr), ROC_F16_R, m,
            VP(b_ptr), ROC_F16_R, k, self._pb,
            VP(c_ptr), ROC_F16_R, m,
            VP(c_ptr), ROC_F16_R, m,
            ROC_F32_R, ROC_ALGO_STD, 0, 0)



# ---------- GEMM helpers --------------------------

def fp_pair(np, m, k, n, seed):
    """Deterministic FP32 inputs, standard normal
    scaled by INPUT_SCALE so E4M3 quantization error
    is exercised across the normal range without
    the run being dominated by saturation."""
    rng = np.random.default_rng(seed)
    a = (rng.standard_normal((m, k), dtype=np.float32)
         * np.float32(INPUT_SCALE)).astype(np.float32)
    b = (rng.standard_normal((k, n), dtype=np.float32)
         * np.float32(INPUT_SCALE)).astype(np.float32)
    return a, b


def err_metrics(np, got, ref):
    """got / ref are float64 arrays of the same
    shape. rel_rms = RMS(got - ref) / RMS(ref)."""
    diff = got - ref
    rms_diff = float(np.sqrt(np.mean(diff * diff)))
    rms_ref = float(np.sqrt(np.mean(ref * ref)))
    rel = rms_diff / rms_ref if rms_ref > 0 else rms_diff
    return {"rel_rms": rel,
            "max_abs": float(np.max(np.abs(diff))),
            "rms_ref": rms_ref}


def colmajor_f16_bytes(np, mat_f32):
    """Row-major logical matrix -> column-major
    FP16 bytes (the transpose flattened in C order),
    exactly as the proven first-test path did."""
    t = np.ascontiguousarray(mat_f32.T)
    return t.astype(np.float16).tobytes()


def run_fp16_gemm(hip, rb, m, n, k, a_bytes, b_bytes):
    """One FP16 gemm_ex. Returns the result as a
    float64 (m, n) array, or ("error", rc)."""
    np = run_fp16_gemm.np
    da = hip.malloc(len(a_bytes))
    db = hip.malloc(len(b_bytes))
    dc = hip.malloc(m * n * 2)
    try:
        hip.h2d(da, a_bytes)
        hip.h2d(db, b_bytes)
        rc = rb.gemm_ex_fp16(m, n, k, da.value,
                             db.value, dc.value)
        if rc != 0:
            return ("error", rc)
        rc2 = hip.lib.hipDeviceSynchronize()
        if rc2 != 0:
            return ("error", rc2)
        raw = hip.d2h(dc, m * n * 2)
    finally:
        hip.free(da)
        hip.free(db)
        hip.free(dc)
    return np.frombuffer(raw, dtype=np.float16) \
        .astype(np.float64).reshape((m, n), order="F")


def time_fp16_gemm(hip, rb, m, n, k, a_bytes, b_bytes):
    """Item 4 timing discipline: warmup 10 rounds
    of 3 calls, median of 11 measurements of 3
    calls, HIP events. GEMM time only -- the
    buffers are already on the device and no host
    codec work happens inside the timed region."""
    da = hip.malloc(len(a_bytes))
    db = hip.malloc(len(b_bytes))
    dc = hip.malloc(m * n * 2)
    try:
        hip.h2d(da, a_bytes)
        hip.h2d(db, b_bytes)

        def call():
            rc = rb.gemm_ex_fp16(m, n, k, da.value,
                                 db.value, dc.value)
            if rc != 0:
                raise RuntimeError(
                    "gemm_ex_fp16 rc=%d" % rc)

        for _ in range(10):
            for _ in range(3):
                call()
        hip.lib.hipDeviceSynchronize()
        times = []
        for _ in range(11):
            times.append(hip.time_calls(call, 3))
        return median(times)
    finally:
        hip.free(da)
        hip.free(db)
        hip.free(dc)


def main():
    env_dir = sys.argv[1]
    out_path = sys.argv[2]
    expect_root = Path(env_dir).resolve()
    log("fp8 probe child env_dir=%s" % env_dir)
    state = {"env_dir": env_dir, "records": [],
             "correctness": {},
             "route": "fp8-e4m3-format-emulated-fp16-gemm",
             "label": "EMULATED",
             "tolerance": {"gate_factor": GATE_FACTOR,
                           "gate_eps": GATE_EPS,
                           "gate": "GEMM-only rel RMS of "
                                   "the FP8-format route "
                                   "<= control GEMM-only "
                                   "rel RMS x gate_factor "
                                   "+ gate_eps"}}

    def save():
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1)
        os.replace(tmp, out_path)

    save()

    # ---------- codec unit test (BEFORE GPU) -------
    # numpy is what items 4/4e proved present in
    # this venv; the scalar codec test runs either
    # way, the vectorised cross-check needs numpy.
    np = None
    try:
        import numpy as _np
        np = _np
    except Exception as e:
        log("numpy import failed in the gfx1010 venv: "
            "%r" % (e,))
    codec = codec_unit_test(np)
    state["codec"] = codec
    save()
    log("E4M3 codec unit test: pass=%s roundtrip=%s "
        "known=%s ties=%s saturation=%s vectorized=%s "
        "failures=%s"
        % (codec["pass"], codec["roundtrip_all_256"],
           codec["known_values"], codec["ties_to_even"],
           codec["saturation"],
           codec["vectorized_crosscheck"],
           codec["failures"]))
    if not codec["pass"]:
        state["fatal"] = "E4M3 codec unit test FAILED; " \
                         "job fails closed before any " \
                         "GPU work"
        state["verdict"] = ("not-run (EMULATED route): "
                            "E4M3 codec unit test failed: "
                            "%s" % (codec["failures"],))
        save()
        log("FATAL: codec unit test failed -- no GPU "
            "work attempted")
        return 22
    progress(1, TOTAL_STEPS, "codec-pass")
    if np is None:
        state["fatal"] = "numpy unavailable in the " \
                         "gfx1010 venv; the data path " \
                         "cannot run"
        state["verdict"] = ("not-run (EMULATED route): "
                            "numpy unavailable in the "
                            "gfx1010 venv")
        save()
        return 14
    run_fp16_gemm.np = np
    lut16, lut64, mag = e4m3_luts(np)

    # ---------- identity: HIP device pin ----------
    disc = discover(expect_root)
    log("rocblas.dll: %s" % disc["rocblas"])
    log("amdhip64: %s" % disc["hip"])
    if not disc["rocblas"] or not disc["hip"]:
        state["fatal"] = "stack DLLs not found"
        save()
        log("FATAL: stack DLLs not found under the "
            "gfx1010 venv")
        return 14
    if not disc["rocblas_under"] or not disc["hip_under"]:
        state["fatal"] = "a stack DLL resolved outside " \
                         "the venv"
        save()
        log("FATAL: a stack DLL resolved outside the "
            "venv under test")
        return 14
    tl = os.path.join(os.path.dirname(disc["rocblas"]),
                      "rocblas", "library")
    if os.path.isdir(tl):
        os.environ.setdefault(
            "ROCBLAS_TENSILE_LIBPATH", tl)
        log("ROCBLAS_TENSILE_LIBPATH: %s" % tl)

    hip = Hip(disc["hip"])
    info, ok = provenance(disc["hip"])
    state.setdefault("provenance", {})["amdhip64"] = info
    save()
    if not ok:
        state["fatal"] = "amdhip64 provenance failed"
        save()
        log("FATAL: amdhip64 provenance failed: %s"
            % info)
        return 14
    rc = hip.lib.hipInit(0)
    if rc != 0:
        state["fatal"] = "hipInit rc=%d" % rc
        save()
        return 21
    cnt = ctypes.c_int(0)
    rc = hip.lib.hipGetDeviceCount(ctypes.byref(cnt))
    if rc != 0 or cnt.value < 1:
        state["fatal"] = "hipGetDeviceCount rc=%d" % rc
        save()
        return 21
    dev_idx = None
    dev_name = None
    dev_list = []
    for i in range(cnt.value):
        nm = hip.device_name(i)
        dev_list.append({"index": i, "name": nm})
        log("  HIP device %d: %s" % (i, nm))
        if nm and "5700" in nm:
            dev_idx, dev_name = i, nm
    state["devices"] = dev_list
    save()
    if dev_idx is None:
        state["fatal"] = "no HIP device named 5700; " \
                         "refusing to run"
        save()
        log("FATAL: no HIP device named 5700 -- "
            "refusing to benchmark any other card")
        return 21
    rc = hip.lib.hipSetDevice(dev_idx)
    if rc != 0:
        state["fatal"] = "hipSetDevice rc=%d" % rc
        save()
        return 21
    state["device"] = {"index": dev_idx,
                        "name": dev_name}
    save()
    log("pinned HIP device %d: %s" % (dev_idx, dev_name))

    # ---------- identity: arch assertion -----------
    # The name match above is a proxy; the load-
    # bearing identity is the arch. hipGetDevice-
    # Properties fills a struct whose gcnArchName
    # field holds the arch string verbatim, so
    # search the raw struct bytes (offset-
    # independent). Fail closed if unconfirmed.
    arch_ok = False
    if hip._props_fn is not None:
        raw = ctypes.create_string_buffer(8192)
        rc = hip._props_fn(
            ctypes.cast(raw, ctypes.c_void_p), dev_idx)
        if rc == 0 and b"gfx1010" in raw.raw:
            arch_ok = True
    state["device"]["arch_confirmed"] = arch_ok
    save()
    if not arch_ok:
        state["fatal"] = "pinned device arch not " \
                         "confirmed as gfx1010; " \
                         "refusing to run"
        save()
        log("FATAL: pinned HIP device %d arch not "
            "confirmed as gfx1010 -- refusing to "
            "benchmark" % dev_idx)
        return 21
    log("arch confirmed for HIP device %d: gfx1010"
        % dev_idx)
    progress(2, TOTAL_STEPS, "pinned-gfx1010")

    # ---------- rocBLAS handle ---------------------
    rb = None
    try:
        rb = Rocblas(disc["rocblas"])
        info, ok = provenance(disc["rocblas"])
        state.setdefault("provenance", {})[
            "rocblas.dll"] = info
        save()
        if not ok:
            state["rocblas"] = {
                "status": "unavailable",
                "detail": "rocblas.dll provenance: %s"
                          % info}
            rb = None
        else:
            state["rocblas"] = {"status": "ready"}
    except Exception as e:
        state["rocblas"] = {
            "status": "unavailable",
            "detail": "rocblas handle exception: %r"
                      % (e,)}
        rb = None
    save()
    if rb is None:
        state["verdict"] = (
            "FP8-format GEMM (EMULATED) not run: the "
            "proven FP16 rocBLAS path is unavailable "
            "on gfx1010 in this stack; see rocblas "
            "status for the exact evidence")
        save()
        log("RESULT: %s" % state["verdict"])
        progress(TOTAL_STEPS, TOTAL_STEPS, "not-run")
        return 0

    # ---------- per-shape evaluation ---------------
    def eval_shape(m, n, k, timed):
        """Full FP8-format (EMULATED) + FP16-control
        evaluation of one shape. Returns a record
        dict. References are FP64: ref_orig from the
        ORIGINAL FP32 inputs, ref_deq from the
        DEQUANTIZED (E4M3 -> FP16) inputs, ref_ctrl
        from the FP16-rounded control inputs."""
        a, b = fp_pair(np, m, k, n, SEED + m + k)
        rec = {"route": "fp8-format", "label": "EMULATED",
               "m": m, "n": n, "k": k,
               "storage": {
                   "a_fp8_bytes": int(a.size),
                   "b_fp8_bytes": int(b.size),
                   "a_fp16_bytes": int(a.size) * 2,
                   "b_fp16_bytes": int(b.size) * 2}}

        # Host codec timing: median of 5 encodes /
        # decodes of BOTH matrices at sweep shapes,
        # a single pass at correctness shapes. Always
        # reported separately from GEMM time.
        reps = 5 if timed else 1
        enc_t, dec_t = [], []
        a8 = b8 = None
        for _ in range(reps):
            t0 = time.time()
            a8 = e4m3_encode_np(np, mag, a)
            b8 = e4m3_encode_np(np, mag, b)
            enc_t.append((time.time() - t0) * 1e3)
            t0 = time.time()
            _a16 = lut16[a8]
            _b16 = lut16[b8]
            dec_t.append((time.time() - t0) * 1e3)
        rec["encode_ms"] = median(enc_t)
        rec["decode_ms"] = median(dec_t)
        a16 = lut16[a8]
        b16 = lut16[b8]
        del _a16, _b16

        # Input quantization error (E4M3 storage
        # itself), relative RMS vs the originals.
        a_deq = lut64[a8]
        b_deq = lut64[b8]
        rec["input_quant"] = {
            "a_rel_rms": err_metrics(
                np, a_deq, a.astype(np.float64))["rel_rms"],
            "b_rel_rms": err_metrics(
                np, b_deq, b.astype(np.float64))["rel_rms"]}

        # FP8-format route: dequantized FP16 bytes
        # through the proven FP16 gemm_ex.
        a_bytes = colmajor_f16_bytes(np, a16)
        b_bytes = colmajor_f16_bytes(np, b16)
        got = run_fp16_gemm(hip, rb, m, n, k,
                            a_bytes, b_bytes)
        if isinstance(got, tuple):
            rec["status"] = "error"
            rec["rocblas_status"] = got[1]
            return rec
        ref_deq = a_deq @ b_deq
        rec["gemm_only_error"] = err_metrics(np, got,
                                             ref_deq)
        del ref_deq
        a64 = a.astype(np.float64)
        b64 = b.astype(np.float64)
        ref_orig = a64 @ b64
        rec["total_error"] = err_metrics(np, got,
                                         ref_orig)
        del got
        if timed:
            rec["median_ms"] = time_fp16_gemm(
                hip, rb, m, n, k, a_bytes, b_bytes)
            rec["tflops"] = (2.0 * m * n * k
                             / (rec["median_ms"] / 1e3)
                             / 1e12)
        del a_bytes, b_bytes, a16, b16, a8, b8
        del a_deq, b_deq

        # Control: plain FP16 GEMM, same inputs
        # rounded to FP16 only.
        a16c = a.astype(np.float16)
        b16c = b.astype(np.float16)
        ca_bytes = colmajor_f16_bytes(np, a16c)
        cb_bytes = colmajor_f16_bytes(np, b16c)
        cgot = run_fp16_gemm(hip, rb, m, n, k,
                             ca_bytes, cb_bytes)
        ctrl = {}
        if isinstance(cgot, tuple):
            ctrl["status"] = "error"
            ctrl["rocblas_status"] = cgot[1]
        else:
            ref_ctrl = a16c.astype(np.float64) \
                @ b16c.astype(np.float64)
            ctrl["gemm_only_error"] = err_metrics(
                np, cgot, ref_ctrl)
            del ref_ctrl
            ctrl["total_error"] = err_metrics(
                np, cgot, ref_orig)
            if timed:
                ctrl["median_ms"] = time_fp16_gemm(
                    hip, rb, m, n, k, ca_bytes, cb_bytes)
                ctrl["tflops"] = (
                    2.0 * m * n * k
                    / (ctrl["median_ms"] / 1e3) / 1e12)
        rec["control_fp16"] = ctrl
        del ca_bytes, cb_bytes, a16c, b16c
        del a64, b64, ref_orig
        if isinstance(cgot, tuple):
            rec["status"] = "error"
            return rec
        del cgot

        # FP8 error premium over the FP16 control
        # (measured, both vs the original inputs).
        rec["fp8_premium"] = {
            "total_rel_rms_delta":
                rec["total_error"]["rel_rms"]
                - ctrl["total_error"]["rel_rms"],
            "total_rel_rms_ratio":
                (rec["total_error"]["rel_rms"]
                 / ctrl["total_error"]["rel_rms"])
                if ctrl["total_error"]["rel_rms"] > 0
                else None}
        # GEMM-only gate (tolerance stated up front).
        gate = (ctrl["gemm_only_error"]["rel_rms"]
                * GATE_FACTOR + GATE_EPS)
        rec["gemm_only_gate"] = {
            "gate_value": gate,
            "route_gemm_only_rel_rms":
                rec["gemm_only_error"]["rel_rms"],
            "control_gemm_only_rel_rms":
                ctrl["gemm_only_error"]["rel_rms"],
            "pass": rec["gemm_only_error"]["rel_rms"]
                    <= gate}
        rec["status"] = "ok"
        return rec

    # ---------- correctness shapes -----------------
    gate_ok = True
    for (m, n, k) in CORRECT_SHAPES:
        if deadline_hit():
            gate_ok = False
            state["correctness"]["deadline"] = (
                "child soft deadline hit during "
                "correctness shapes")
            break
        try:
            rec = eval_shape(m, n, k, timed=False)
        except Exception as e:
            rec = {"route": "fp8-format",
                   "label": "EMULATED",
                   "status": "error",
                   "detail": "exception: %r" % (e,)}
        key = "%dx%dx%d" % (m, n, k)
        state["correctness"][key] = rec
        save()
        log("  EMULATED fp8 %s: status=%s total=%s "
            "gemm_only=%s control_total=%s gate=%s"
            % (key, rec.get("status"),
               rec.get("total_error"),
               rec.get("gemm_only_error"),
               rec.get("control_fp16", {}).get(
                   "total_error"),
               rec.get("gemm_only_gate", {}).get(
                   "pass")))
        if rec.get("status") != "ok" \
                or not rec.get("gemm_only_gate", {}) \
                        .get("pass", False):
            gate_ok = False
            break
    progress(3, TOTAL_STEPS, "correctness-done")

    if not gate_ok:
        bad = state["correctness"]
        state["verdict"] = (
            "FP8-format GEMM (EMULATED) FAILED its "
            "up-front GEMM-only gate on gfx1010 (or "
            "errored before completing): the FP16 GEMM "
            "under the dequantized inputs did not "
            "behave like the plain FP16 control within "
            "gate factor %.1f + eps %.0e; measured "
            "errors are recorded in correctness and "
            "are NOT swept for speed"
            % (GATE_FACTOR, GATE_EPS))
        save()
        log("RESULT: %s" % state["verdict"])
        log("  correctness detail: %s" % (bad,))
        progress(TOTAL_STEPS, TOTAL_STEPS, "gate-failed")
        return 0

    # ---------- sweep ------------------------------
    done_shapes = 0
    for m in SWEEP_MS:
        if deadline_hit():
            log("sweep stopped: child soft deadline")
            break
        try:
            rec = eval_shape(m, N, K, timed=True)
        except Exception as e:
            rec = {"route": "fp8-format",
                   "label": "EMULATED", "m": m, "n": N,
                   "k": K, "status": "error",
                   "detail": "exception: %r" % (e,)}
        state["records"].append(rec)
        save()
        done_shapes += 1
        progress(3 + done_shapes, TOTAL_STEPS,
                 "fp8-M%d" % m)
        if rec.get("status") == "ok":
            log("  EMULATED fp8 M=%d: %.2f TFLOPS "
                "(median %.3f ms) | control FP16 "
                "%.2f TFLOPS | total rel RMS %.3e "
                "(control %.3e, premium %s) | host "
                "encode %.3f ms + decode %.3f ms "
                "(reported separately, NOT in the "
                "GEMM number)"
                % (m, rec["tflops"], rec["median_ms"],
                   rec["control_fp16"]["tflops"],
                   rec["total_error"]["rel_rms"],
                   rec["control_fp16"]["total_error"]
                       ["rel_rms"],
                   rec["fp8_premium"]
                       ["total_rel_rms_ratio"],
                   rec["encode_ms"], rec["decode_ms"]))
        else:
            log("  EMULATED fp8 M=%d: %s"
                % (m, rec.get("status")))

    # ---------- verdict ----------------------------
    ok_recs = [r for r in state["records"]
               if r.get("status") == "ok"]
    if ok_recs:
        worst = max(ok_recs,
                    key=lambda r: r["total_error"]
                                    ["rel_rms"])
        best = min(ok_recs,
                   key=lambda r: r["total_error"]
                                   ["rel_rms"])
        speeds = ", ".join(
            "M=%d %.2f TF" % (r["m"], r["tflops"])
            for r in ok_recs)
        state["verdict"] = (
            "FP8-format GEMM works EMULATED on "
            "gfx1010: E4M3 bytes (half the FP16 "
            "storage) decoded to FP16 at the boundary, "
            "proven FP16 rocBLAS gemm_ex underneath; "
            "GEMM-only error within the up-front gate "
            "at every correctness shape; total rel RMS "
            "error vs the original FP32 inputs ranges "
            "%.3e (M=%d) to %.3e (M=%d) vs the plain "
            "FP16 control -- the FP8 premium is in "
            "each record; GEMM speed (EMULATED route): "
            "%s; host encode/decode time reported "
            "separately per shape, never folded in"
            % (best["total_error"]["rel_rms"],
               best["m"],
               worst["total_error"]["rel_rms"],
               worst["m"], speeds))
    else:
        state["verdict"] = (
            "FP8-format GEMM (EMULATED): correctness "
            "gate passed but no sweep shape completed; "
            "see records for the per-shape evidence")
    save()
    progress(TOTAL_STEPS, TOTAL_STEPS, "done")
    log("RESULT: %s" % state["verdict"])
    for rec in state["records"]:
        if rec.get("status") == "ok":
            log("  EMULATED M=%d N=%d K=%d: %.2f "
                "TFLOPS, total rel RMS %.3e"
                % (rec["m"], rec["n"], rec["k"],
                   rec["tflops"],
                   rec["total_error"]["rel_rms"]))
    log("fp8 probe child done: %d records"
        % len(state["records"]))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(13)
'''


# ---------------- parent ----------------


def emit_result_json(summary):
    try:
        log("RESULT_JSON " + json.dumps(summary))
    except Exception:
        log("RESULT_JSON " + json.dumps({
            "item": "4f-fp8-emulation-probe",
            "verdict": "not-run (EMULATED route): "
                       "RESULT_JSON serialise failed"}))


def main():
    log("=== FP8 EMULATION PROBE: RX 5700 XT (gfx1010) ===")
    log(FP16_BASELINE_NOTE)
    log(TOLERANCE_NOTE)
    progress(0, 6, "starting")
    summary = {"item": "4f-fp8-emulation-probe",
               "script": os.path.abspath(__file__),
               "route": "fp8-e4m3-format-emulated-fp16-gemm",
               "label": "EMULATED"}
    env = print_env_header()
    summary["environment"] = {
        "venv_probe": env.get("venv_probe"),
        "registry_adapters": env.get("registry_adapters"),
        "cim_lines": env.get("cim_lines")}
    progress(1, 6, "env-header-done")

    lm_status, lm_detail = lm_loaded_models()
    summary["lm_studio_gate"] = {"status": lm_status,
                                 "detail": str(lm_detail)}
    if lm_status == "loaded":
        log("ABORT (clean negative): LM Studio has a "
            "model loaded: %s" % (lm_detail,))
        summary["verdict"] = ("not-run (EMULATED route): "
                              "LM Studio gate -- a model "
                              "is loaded")
        gpu_abort = log_gpu_state("start")
        summary["gpu_clock_power_start"] = gpu_abort
        summary["gpu_clock_power_end"] = gpu_abort
        emit_result_json(summary)
        return 0
    if lm_status != "clear":
        log("ABORT (clean negative): LM Studio gate "
            "indeterminate: %s" % (lm_detail,))
        summary["verdict"] = ("not-run (EMULATED route): "
                              "LM Studio gate "
                              "indeterminate")
        gpu_abort = log_gpu_state("start")
        summary["gpu_clock_power_start"] = gpu_abort
        summary["gpu_clock_power_end"] = gpu_abort
        emit_result_json(summary)
        return 0
    log("  LM Studio loaded models: none (gate clear)")
    progress(2, 6, "lm-gate-clear")

    gpu_start = log_gpu_state("start")
    summary["gpu_clock_power_start"] = gpu_start
    progress(3, 6, "gpu-state-start")

    venv_py = TEST_VENV / "Scripts" / "python.exe"
    if not venv_py.is_file():
        log("RESULT: gfx1010 test venv python not "
            "found at %s -- nothing tested" % venv_py)
        summary["verdict"] = ("not-run (EMULATED route): "
                              "gfx1010 test venv python "
                              "not found")
        summary["gpu_clock_power_end"] = \
            log_gpu_state("end")
        emit_result_json(summary)
        return 0
    if deadline_hit():
        log("RESULT: soft deadline hit before the "
            "child could start -- nothing tested")
        summary["verdict"] = ("not-run (EMULATED route): "
                              "soft deadline before "
                              "child start")
        summary["gpu_clock_power_end"] = \
            log_gpu_state("end")
        emit_result_json(summary)
        return 0
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    child_path = RUN_DIR / "fp8_child.py"
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    out_path = RUN_DIR / "fp8-probe-results.json"
    log("run dir: %s" % RUN_DIR)
    log("+ %s %s" % (venv_py, child_path))
    summary["run_dir"] = str(RUN_DIR)
    summary["child_results"] = str(out_path)
    rc, child_out = run_capture(
        venv_py,
        [child_path, TEST_VENV, out_path],
        CHILD_TIMEOUT_S)
    if child_out:
        print(child_out, end="", flush=True)
    child_timed_out = rc is None and (
        "[TIMEOUT after %ds]" % CHILD_TIMEOUT_S) in child_out
    if child_timed_out:
        log("child timed out after %ds" % CHILD_TIMEOUT_S)
        summary["child_timed_out"] = True
    if rc is None:
        log("child exit unavailable (no return code)")
    else:
        log("child exit %d" % rc)
    summary["child_exit"] = rc
    progress(5, 6, "child-done")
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
            log("device: %s (HIP index %s, arch "
                "confirmed: %s)"
                % (state["device"].get("name"),
                   state["device"].get("index"),
                   state["device"].get("arch_confirmed")))
        if state.get("codec"):
            log("codec: pass=%s (roundtrip %s, known "
                "%s, ties %s, saturation %s, "
                "vectorized %s)"
                % (state["codec"].get("pass"),
                   state["codec"].get("roundtrip_all_256"),
                   state["codec"].get("known_values"),
                   state["codec"].get("ties_to_even"),
                   state["codec"].get("saturation"),
                   state["codec"].get(
                       "vectorized_crosscheck")))
        log("correctness: %s" % state.get("correctness"))
        for rec in state.get("records", []):
            if rec.get("status") == "ok":
                log("  EMULATED fp8 M=%d N=%d K=%d: "
                    "%.2f TFLOPS (median %.3f ms) | "
                    "control FP16 %.2f TFLOPS | total "
                    "rel RMS %.3e (control %.3e) | "
                    "GEMM-only rel RMS %.3e | host "
                    "encode %.3f ms + decode %.3f ms "
                    "(separate)"
                    % (rec["m"], rec["n"], rec["k"],
                       rec["tflops"], rec["median_ms"],
                       rec["control_fp16"]["tflops"],
                       rec["total_error"]["rel_rms"],
                       rec["control_fp16"]["total_error"]
                           ["rel_rms"],
                       rec["gemm_only_error"]["rel_rms"],
                       rec["encode_ms"], rec["decode_ms"]))
            else:
                log("  EMULATED fp8 M=%s: status %s"
                    % (rec.get("m"), rec.get("status")))
        log(FP16_BASELINE_NOTE)
        if state.get("verdict"):
            log("verdict: %s" % state["verdict"])
        if state.get("fatal"):
            log("fatal: %s" % state["fatal"])
        log("results: %s" % out_path)
        summary["device"] = state.get("device")
        summary["codec"] = state.get("codec")
        summary["correctness"] = state.get("correctness")
        summary["records"] = state.get("records")
        summary["tolerance"] = state.get("tolerance")
        summary["verdict"] = state.get("verdict") or (
            "not-run (EMULATED route): child produced "
            "no verdict")
        if state.get("fatal"):
            summary["fatal"] = state["fatal"]
    else:
        if child_timed_out:
            summary["verdict"] = (
                "not-run (EMULATED route): child timed "
                "out after %ds and produced no readable "
                "results file" % CHILD_TIMEOUT_S)
        else:
            summary["verdict"] = (
                "not-run (EMULATED route): child "
                "produced no readable results file")
    summary["gpu_clock_power_end"] = log_gpu_state("end")
    progress(6, 6, "parent-done")
    emit_result_json(summary)
    return 0 if rc == 0 else (rc if rc is not None else 1)


if __name__ == "__main__":
    sys.exit(main())
