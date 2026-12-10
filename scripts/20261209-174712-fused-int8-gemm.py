# fused-int8-gemm.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) rolling
# queue, PANEL TEST item P4 -- FUSED INT8 GEMM: a
# hand-written HIP kernel that FUSES INT8 GEMM +
# per-token activation quantization + FP16
# dequantization in ONE pass, library candidate
# under the project's capability-parity principle
# (Cory, Dec 9, 2026).
#
# WHY THIS JOB EXISTS: library file #1
# (gfx1010_int8.py, item 4c) wraps ctypes rocBLAS
# gemm_ex INT8 in / INT32 out and is proven EXACT
# as a GEMM at 5.18-5.30 TOPS (N=K=4096,
# M=320..2048), but its end-to-end quantized-linear
# forward is much slower than the GEMM alone
# because the activations are quantized HOST-side
# on every forward (numpy round/clip + H2D copies
# + D2H readback): item 4c measured the module
# end-to-end forward at 8.48 ms @ M=320 and
# 92.2 ms @ M=2048 (N=K=4096), against GEMM-only
# times of ~2.07 ms and ~12.9 ms at those shapes.
# This job attacks exactly that overhead: the
# activations arrive as FP16 on the device, the
# kernel quantizes them per-token IN-KERNEL, runs
# the INT8 GEMM accumulating INT32, and
# dequantizes to FP16 out, all in ONE kernel
# launch -- no host quantization, no extra copies.
#
# THE BEAT BAR (stated here, BEFORE any
# measurement in this job; never moved after):
#   The fused kernel SHIPS as a library file ONLY
#   if ALL of the following hold:
#   (1) the GEMM core is EXACT vs an int64
#       reference on pre-quantized INT8 inputs
#       (max_abs_diff == 0) at 256x256x256 AND
#       320x4096x4096;
#   (2) the full fused quantized-linear forward
#       matches a CPU FP32 reference within rel
#       RMS <= 0.05 (item 4c's tolerance, same
#       value, stated up front) at the 4c test
#       shape class (M=64, K=1024, N=512);
#   (3) the fused end-to-end forward BEATS library
#       #1's end-to-end forward at EVERY shape
#       where a #1 end-to-end original exists:
#       fused_ms < 8.48 ms at M=320 AND
#       fused_ms < 92.2 ms at M=2048 (N=K=4096).
#   The fused GEMM-core rate is ALSO reported
#   against #1's GEMM-only TOPS originals
#   (5.18 / 5.20 / 5.27 / 5.31 TOPS at
#   M=320 / 576 / 1024 / 2048) honestly, win or
#   lose -- the core-rate comparison is reported,
#   it is NOT part of the ship gate, because the
#   claim under test is the END-TO-END forward.
#   If the beat bar is not met, NOTHING ships,
#   catalog_entry is None, and the numbers are
#   the verdict.
#
# KERNEL DESIGN (stated honestly, up front):
#   Two kernels in one DLL, both correctness-first:
#   - gfx1010_int8f_gemm_kernel: the GEMM core.
#     INT8 A [M,K] x INT8 B [K,N] -> INT32 C [M,N],
#     one thread per output element, plain K loop,
#     INT32 accumulate. No tiling, no shared
#     memory, no wave intrinsics.
#   - gfx1010_int8f_linear_kernel: the FUSED
#     quantized linear. Inputs: FP16 activations
#     X [M,K]; INT8 weights W [N,K] (quantized
#     per-channel on the host ONCE, at module
#     setup, exactly item 4c's discipline: one
#     scale per output channel, scale = amax/127,
#     round, clip [-127,127]); per-channel weight
#     scales [N] FP32. Output: FP16 Y [M,N],
#     Y = X @ W.T dequantized. One thread per
#     output element (m,n). Each thread FIRST
#     recomputes its row's per-token activation
#     scale redundantly (row max-abs over K,
#     scale = amax/127, 1.0 if amax == 0 -- item
#     4c's per-token rule) -- redundant across the
#     N threads of the row, deliberately: it keeps
#     the fusion in ONE kernel with no cross-
#     thread reduction and nothing to get subtly
#     wrong. Then the K loop quantizes each FP16
#     activation on the fly (round(x/scale), clip
#     [-127,127]), multiplies by the INT8 weight,
#     accumulates INT32, and the thread stores
#     acc * act_scale * weight_scale[n] as FP16.
#     v1's job is to be CORRECT and to remove the
#     host quantization from the end-to-end path;
#     its redundancy cost is measured, not hidden.
#
# WHAT THIS JOB DOES, in stages (mirrors the
# proven fused-attention.py / int4-fused-gemm.py
# structure):
#   Stage 0 (child): TOOLCHAIN CHECK FIRST, with
#     evidence. hipcc is located by a bounded,
#     logged search of the gfx1010 venv's
#     _rocm_sdk_core tree FIRST (origins
#     recorded), then the sibling project venvs,
#     in order; hipcc --version output and the
#     C++ compiler evidence beside it are
#     recorded. If hipcc is genuinely absent, the
#     verdict is "blocked: hipcc not available"
#     WITH the searched locations as evidence,
#     the remaining stages record not-run, and
#     RESULT_JSON still emits. A designed
#     outcome, not a crash. Nothing is downloaded.
#   Stage 1 (child): THE KERNELS. Embedded HIP
#     C++ source (KERNEL_CODE below) is written
#     to the run folder and compiled by hipcc for
#     gfx1010 ONLY (--offload-arch=gfx1010,
#     explicit) into a DLL exporting plain extern
#     "C" host launchers. The build log is
#     recorded and the artifact's target is
#     verified two ways: the DLL bytes are
#     scanned for the gfx1010 fatbin marker, and
#     -- the functional gate -- the kernels are
#     smoke-launched on the device the gate
#     pinned as gfx1010 (a wrong-arch image
#     cannot launch there).
#   Stage 2 (child): CORRECTNESS, BEFORE ANY
#     TIMING. (a) EXACT gate: the GEMM core vs an
#     int64 reference on pre-quantized INT8
#     inputs, max_abs_diff must be 0, at
#     256x256x256 and 320x4096x4096. (b)
#     TOLERANCE gate: the full fused quantized-
#     linear vs a CPU FP32 reference (float64
#     matmul of the unquantized inputs) at
#     M=64, K=1024, N=512 (item 4c test (a)'s
#     shape), rel RMS <= 0.05 -- item 4c's
#     tolerance, same value, never tuned to
#     pass. ANY gate failing means no timing
#     verdict is catalogued as a pass, nothing
#     ships, catalog_entry is None.
#   Stage 3 (child): TIMING at M=320/576/1024/
#     2048, N=K=4096. Reported per shape: the
#     fused end-to-end forward median ms AND its
#     effective TOPS (2*M*N*K / time), plus the
#     fused GEMM-core median ms / TOPS (raw INT8
#     route, same shapes), plus library #1's
#     ORIGINALS carried verbatim in every record
#     (GEMM TOPS 5.18/5.20/5.27/5.31; end-to-end
#     forward 8.48 ms @320, 92.2 ms @2048; the
#     shapes without an end-to-end original say
#     so). Timing discipline: HIP/CUDA events,
#     warmup, median of repeats. TIMED REGION:
#     the forward_into / raw_gemm_into call ONLY
#     -- inputs already resident on the device,
#     output buffer pre-allocated by the caller
#     OUTSIDE the timed region (the *_into
#     variants write into that caller-supplied
#     buffer; the allocating convenience wrappers
#     are NEVER timed). No host quantization, no
#     H2D copies, no allocation inside the timed
#     region.
#   Stage 4 (child): DELIVERABLE, gated. ONLY on
#     (exact gate PASS + tolerance gate PASS +
#     beat bar met): the loader module
#     (gfx1010_int8_fused.py, MODULE_CODE below --
#     the exact text tested from the run folder)
#     AND the compiled DLL (gfx1010_int8f.dll)
#     ship into the gfx1010 venv's site-packages
#     under the item 4c/8 ship discipline (in-venv
#     commonpath resolution with NO fallback,
#     pre-write commonpath re-verification, an
#     existing different-content file is NEVER
#     overwritten, post-copy SHA-256
#     verification), and a catalog_entry is
#     emitted. Otherwise nothing ships and
#     catalog_entry is None -- gated in BOTH the
#     child and the parent.
#
# LOAD ROUTE (chosen, stated up front): ctypes --
# the same proven route as items 8/9. The child
# imports the loader module from the run folder;
# the module loads gfx1010_int8f.dll with
# ctypes.CDLL and calls its extern "C" host
# launchers with raw device pointers taken from
# torch tensors on the verified gfx1010 device,
# on torch's current HIP stream. If the DLL
# cannot be loaded or the smoke launch fails,
# that is a recorded blocked outcome with
# evidence -- the kernel is never silently
# re-implemented in torch ops.
#
# DEVICE GATE (the FIXED predicate, copied from
# the proven scripts): a device qualifies only
# if its name contains "5700 XT" AND its
# gcnArchName is exactly "gfx1010" OR starts
# with "gfx1010:" (this card reports
# "gfx1010:xnack-"). The gate runs in BOTH the
# child (before any measuring) and the loader
# module (before any launch). Indexes are never
# assumed. Never benchmark the wrong card.
#
# House rules: full documentation standard
# (environment header: ROCm/torch versions,
# driver, venv, GPU name+arch, hipcc version +
# compiler evidence, input file names AND sizes;
# GPU clock + power state at start and end,
# reported in-band as an explicit unavailable
# string if no SMI tool yields data, never
# faked and never a bare None -- including the
# LM-abort and crash-handler RESULT_JSON paths);
# LM Studio gate fail-closed (no loaded model
# during benches; clear ONLY on a well-formed
# 200 listing no loaded model, or a definitive
# connection-refused on 127.0.0.1:1298);
# PROGRESS lines (label/done/total/value); no
# process killing (children run ONLY via
# subprocess.run with timeouts only); compile
# time bounded by its own
# timeout; timeouts well under the 7200 s Joe
# Link agent hard cap (parent child timeout
# 6000 s, child soft deadline 4800 s, compile
# timeout 900 s); no writes outside this job's
# run folder plus the conditional site-packages
# ship (module + DLL, fully gated); argv-form
# subprocess only, stdin DEVNULL for children;
# stdlib-only parent; ASCII only.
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
CHILD_TIMEOUT_S = 6000
START = time.time()
GPU_STATE_START = None
GPU_UNAVAILABLE_EARLY = (
    "unavailable: GPU clock/power state was not "
    "sampled on this exit path (see verdict)")

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
TEST_ROOT = BASE / "gfx1010-test"
TEST_VENV = TEST_ROOT / "venv-gfx1010"
RUN_DIR = TEST_ROOT / ("run-int8fused-" + time.strftime("%Y%m%d-%H%M%S"))
MODULE_NAME = "gfx1010_int8_fused.py"
KERNEL_NAME = "gfx1010_int8f.hip.cpp"
DLL_NAME = "gfx1010_int8f.dll"

CANDIDATE_VENVS = [
    BASE / "venv-rocm10",
    TEST_VENV,
    BASE / "igpu-test" / "venv-igpu",
]

# Bounded hipcc candidate locations probed (existence
# only) by the parent's env header; the child runs
# the full stage-0 search with --version evidence.
HIPCC_CANDIDATE_RELS = [
    r"Lib\site-packages\_rocm_sdk_core\bin\hipcc.exe",
    r"Lib\site-packages\_rocm_sdk_core\bin\hipcc.bat",
    r"Scripts\hipcc.exe",
    r"Scripts\hipcc.bat",
]


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=fused-int8-gemm done=%d "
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
    mechanism in this job; subprocess.run's own
    timeout semantics terminate only that child)."""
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
# Copied from the proven scripts (item 8/9 lineage),
# which carry the fixed fail-closed version.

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
    """Bounded existence-only probe of the known
    hipcc locations in the candidate venvs. The
    child's stage 0 runs the authoritative search
    with --version evidence; this is the parent's
    up-front record."""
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
        "(gfx1010 or gfx1010:<features>) before any "
        "measuring and fails closed otherwise; "
        "indexes are never assumed.")
    log("  run dir (writable): %s" % RUN_DIR)
    log("  conditional ship targets (ONLY if the "
        "exact gate + tolerance gate + beat bar all "
        "pass): <gfx1010 venv site-packages>\\%s "
        "and \\%s" % (MODULE_NAME, DLL_NAME))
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
            "item": "P4-fused-int8",
            "status": "blocked",
            "verdict": ("not-run: RESULT_JSON serialise "
                        "error in parent"),
            "gpu_state_start": GPU_UNAVAILABLE_EARLY,
            "gpu_state_end": GPU_UNAVAILABLE_EARLY}))
    except Exception:
        print("RESULT_JSON status=blocked "
              "verdict=not-run: emit_result failed",
              flush=True)



# ---------------- the kernel source ----------------
# This exact text is written by the parent into the
# job run folder as gfx1010_int8f.hip.cpp, compiled
# there by the child with hipcc --offload-arch=
# gfx1010 into gfx1010_int8f.dll, and the loader
# module below calls its extern "C" host launchers.

KERNEL_CODE = r"""
// gfx1010_int8f.hip.cpp -- FUSED INT8 GEMM +
// per-token activation quantization + FP16
// dequantization for the RX 5700 XT (gfx1010,
// RDNA1), v1: correctness-first. Project panel
// test item P4; library candidate ONLY if it
// beats library #1's end-to-end forward (see the
// parent header for the exact beat bar).
//
// Two kernels, both deliberately simple (speed is
// measured, not promised):
//
// (1) gfx1010_int8f_gemm_kernel -- the GEMM core:
//     INT8 A [M,K] row-major x INT8 B [K,N]
//     row-major -> INT32 C [M,N] row-major. One
//     thread per output element; plain K loop;
//     INT32 accumulate. This is the route the
//     EXACT gate judges (max_abs_diff == 0 vs an
//     int64 reference on pre-quantized inputs).
//
// (2) gfx1010_int8f_linear_kernel -- the FUSED
//     quantized linear: FP16 X [M,K] row-major,
//     INT8 W [N,K] row-major (weights quantized
//     per-channel on the host ONCE, item 4c's
//     discipline), FP32 per-channel weight scales
//     [N] -> FP16 Y [M,N] row-major, Y = X @ W.T.
//     One thread per output element (m,n). Each
//     thread recomputes its row's per-token
//     activation scale redundantly (row max-abs
//     over K; scale = amax/127, or 1.0 when the
//     row is all zero -- item 4c's per-token
//     rule), then loops k: quantizes the FP16
//     activation on the fly (round(x/scale),
//     clip [-127,127]), multiplies by W[n][k],
//     accumulates INT32, and finally stores
//     acc * act_scale * wscale[n] as FP16. The
//     redundant row-max is the honest v1 price of
//     fusing quantize+GEMM+dequantize into ONE
//     kernel with no cross-thread reduction, no
//     shared memory, no tiling, no wave
//     intrinsics -- nothing to get subtly wrong.
//
// INT32 safety: |term| <= 127*127 = 16129 and
// the tested K <= 4096 bounds |sum| <=
// 66,060,288, far inside INT32; the launchers
// still reject any K whose worst-case sum could
// approach INT32 range (16129 * K must stay
// under 2,000,000,000).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <math.h>

#define I8F_BLOCK_X 16
#define I8F_BLOCK_Y 16

#ifdef _WIN32
#define I8F_EXPORT __declspec(dllexport)
#else
#define I8F_EXPORT
#endif

__global__ void gfx1010_int8f_gemm_kernel(
        const signed char* __restrict__ A,
        const signed char* __restrict__ B,
        int* __restrict__ C,
        int M, int N, int K) {
    const int n = (int)(blockIdx.x * blockDim.x)
                  + (int)threadIdx.x;
    const int m = (int)(blockIdx.y * blockDim.y)
                  + (int)threadIdx.y;
    if (m >= M || n >= N) return;
    const signed char* arow = A + (size_t)m
                                    * (size_t)K;
    int acc = 0;
    for (int k = 0; k < K; k++) {
        acc += (int)arow[k]
               * (int)B[(size_t)k * (size_t)N
                        + (size_t)n];
    }
    C[(size_t)m * (size_t)N + (size_t)n] = acc;
}

__global__ void gfx1010_int8f_linear_kernel(
        const __half* __restrict__ X,
        const signed char* __restrict__ W,
        const float* __restrict__ wscale,
        __half* __restrict__ Y,
        int M, int N, int K) {
    const int n = (int)(blockIdx.x * blockDim.x)
                  + (int)threadIdx.x;
    const int m = (int)(blockIdx.y * blockDim.y)
                  + (int)threadIdx.y;
    if (m >= M || n >= N) return;
    const __half* xrow = X + (size_t)m * (size_t)K;
    // Per-token activation scale for row m,
    // recomputed redundantly by every thread of
    // the row (see header): amax/127, 1.0 if the
    // row is all zero.
    float amax = 0.0f;
    for (int k = 0; k < K; k++) {
        const float v = fabsf(__half2float(xrow[k]));
        if (v > amax) amax = v;
    }
    const float ascale = (amax > 0.0f)
        ? (amax / 127.0f) : 1.0f;
    const float inv = 1.0f / ascale;
    const signed char* wrow = W + (size_t)n
                                    * (size_t)K;
    int acc = 0;
    for (int k = 0; k < K; k++) {
        float q = roundf(__half2float(xrow[k]) * inv);
        if (q > 127.0f) q = 127.0f;
        if (q < -127.0f) q = -127.0f;
        acc += (int)q * (int)wrow[k];
    }
    const float y = (float)acc * ascale * wscale[n];
    Y[(size_t)m * (size_t)N + (size_t)n] =
        __float2half(y);
}

extern "C" I8F_EXPORT int gfx1010_int8f_abi(void) {
    return 1;
}

extern "C" I8F_EXPORT const char*
gfx1010_int8f_error_string(int code) {
    return hipGetErrorString((hipError_t)code);
}

// Host launcher, GEMM core. All pointers are HIP
// device pointers owned by the caller (torch
// tensors): A INT8 [M,K], B INT8 [K,N], C INT32
// [M,N], all row-major. stream is the caller's
// HIP stream handle (the loader passes torch's
// current stream). Returns 0 on success, else
// the hipError_t code.
extern "C" I8F_EXPORT int gfx1010_int8f_gemm_launch(
        int device,
        const void* a, const void* b, void* c,
        int M, int N, int K, void* stream) {
    if (M < 1 || N < 1 || K < 1)
        return (int)hipErrorInvalidValue;
    if ((long long)K * 16129LL > 2000000000LL)
        return (int)hipErrorInvalidValue;
    hipError_t e = hipSetDevice(device);
    if (e != hipSuccess) return (int)e;
    dim3 block(I8F_BLOCK_X, I8F_BLOCK_Y);
    dim3 grid((unsigned)((N + I8F_BLOCK_X - 1)
                         / I8F_BLOCK_X),
              (unsigned)((M + I8F_BLOCK_Y - 1)
                         / I8F_BLOCK_Y));
    hipStream_t st = (hipStream_t)stream;
    gfx1010_int8f_gemm_kernel<<<grid, block, 0, st>>>(
        (const signed char*)a,
        (const signed char*)b, (int*)c, M, N, K);
    return (int)hipGetLastError();
}

// Host launcher, FUSED quantized linear. X FP16
// [M,K], W INT8 [N,K], wscale FP32 [N], Y FP16
// [M,N], all row-major device pointers owned by
// the caller. Returns 0 on success, else the
// hipError_t code.
extern "C" I8F_EXPORT int gfx1010_int8f_linear_launch(
        int device,
        const void* x, const void* w,
        const void* wscale, void* y,
        int M, int N, int K, void* stream) {
    if (M < 1 || N < 1 || K < 1)
        return (int)hipErrorInvalidValue;
    if ((long long)K * 16129LL > 2000000000LL)
        return (int)hipErrorInvalidValue;
    hipError_t e = hipSetDevice(device);
    if (e != hipSuccess) return (int)e;
    dim3 block(I8F_BLOCK_X, I8F_BLOCK_Y);
    dim3 grid((unsigned)((N + I8F_BLOCK_X - 1)
                         / I8F_BLOCK_X),
              (unsigned)((M + I8F_BLOCK_Y - 1)
                         / I8F_BLOCK_Y));
    hipStream_t st = (hipStream_t)stream;
    gfx1010_int8f_linear_kernel<<<grid, block, 0,
        st>>>((const __half*)x,
              (const signed char*)w,
              (const float*)wscale, (__half*)y,
              M, N, K);
    return (int)hipGetLastError();
}
"""


# ---------------- the deliverable module ----------------
# This exact text is written by the parent into the
# job run folder as gfx1010_int8_fused.py, imported
# from there for the tests, and copied (together
# with the compiled gfx1010_int8f.dll) into the
# venv's site-packages ONLY if the exact gate +
# tolerance gate + beat bar all pass.

MODULE_CODE = r"""
# gfx1010_int8_fused.py -- FUSED INT8 quantized
# linear for the RX 5700 XT (gfx1010, RDNA1), via
# the hand-written HIP kernels in
# gfx1010_int8f.dll (compiled by hipcc
# --offload-arch=gfx1010 from
# gfx1010_int8f.hip.cpp; kernel source + build
# log live in the job run folder that produced
# this module).
#
# Project library file for Cory's RX 5700 XT ROCm
# project (rolling queue panel test P4). Library
# #1 (gfx1010_int8.py) proved the rocBLAS INT8
# GEMM exact at 5.18-5.30 TOPS but pays host-side
# activation quantization on every forward (item
# 4c end-to-end: 8.48 ms @ M=320, 92.2 ms @
# M=2048, N=K=4096). This module's fused kernel
# takes FP16 activations on the device, quantizes
# them per-token IN-KERNEL (scale = row
# amax/127), runs the INT8 GEMM accumulating
# INT32 against per-channel-quantized INT8
# weights, and dequantizes to FP16 out
# (act_scale x weight_channel_scale) in the SAME
# kernel launch. It shipped ONLY because the job
# that built it proved: GEMM core EXACT
# (max_abs_diff 0 vs int64 at 256^3 and
# 320x4096x4096), fused forward within rel RMS
# 0.05 of a CPU FP32 reference at the 4c test
# shape, AND fused end-to-end forward faster
# than library #1's end-to-end originals at
# M=320 and M=2048. The measured numbers are in
# the catalog entry, honestly, win or lose on
# the GEMM-core rate vs #1's GEMM TOPS.
#
# Quantization discipline (item 4c, matched):
# weights quantized per-channel ONCE at setup
# (one scale per output channel: amax/127,
# round, clip [-127,127]); activations quantized
# per-token (one scale per row) in-kernel with
# the same rule.
#
# Interface:
#   f = Gfx1010Int8Fused()   # verifies the
#       device by NAME (contains 5700 XT) AND arch
#       (gcnArchName is gfx1010, optionally with
#       a :feature suffix, e.g. gfx1010:xnack-)
#       via torch, loads the DLL, checks its
#       ABI; fails closed otherwise, before any
#       launch.
#   c = f.raw_gemm(a_i8, b_i8)  # INT8 [M,K] x
#       INT8 [K,N] -> INT32 [M,N]; allocates a
#       fresh output per call.
#   f.raw_gemm_into(a_i8, b_i8, out)  # same,
#       into a caller-supplied INT32 [M,N]
#       buffer (no allocation; the timed form).
#   y = f.forward(x_fp16, w_i8, w_scales)
#       x FP16 [M,K]; w_i8 INT8 [N,K] (per-
#       channel quantized weights); w_scales
#       FP32 [N]; returns a fresh FP16 [M,N].
#   f.forward_into(x_fp16, w_i8, w_scales, out)
#       Same contract; out is a caller-supplied
#       FP16 [M,N] buffer (no allocation; the
#       timed form).
#   quantize_weights_per_channel(w_fp32) ->
#       (int8 [N,K], scales float32 [N]): the
#       host-side weight quantization helper
#       (item 4c's exact rule, numpy).
#
# Requires: torch (the venv's ROCm build) and
# gfx1010_int8f.dll beside this module (or at an
# explicit dll_path). The DLL's HIP runtime
# dependency is satisfied by registering the
# venv's _rocm_sdk_core bin dirs for DLL search
# before the load (torch has normally loaded
# amdhip64 already by then).
import ctypes
import glob
import os
import site as _site

import torch

_DLL_NAME = "gfx1010_int8f.dll"
_ABI_EXPECTED = 1


def quantize_weights_per_channel(w_fp32):
    # Item 4c's exact rule: w [N, K] float; one
    # scale per output channel (row): amax/127
    # (1.0 when the row is all zero), round, clip
    # [-127, 127]. Returns (int8 [N,K]
    # C-contiguous, scales float32 [N]).
    import numpy as np
    w = np.ascontiguousarray(w_fp32, dtype=np.float32)
    amax = np.max(np.abs(w), axis=1)
    scales = np.where(amax > 0, amax / 127.0,
                      1.0).astype(np.float32)
    q = np.round(w / scales[:, None])
    q = np.clip(q, -127, 127).astype(np.int8)
    return np.ascontiguousarray(q), scales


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


class Gfx1010Int8Fused:
    # Verified context: the HIP device is pinned
    # by name (contains 5700 XT) AND arch (gfx1010
    # or gfx1010:<features>) through torch BEFORE
    # the DLL is loaded, and the DLL's ABI is
    # checked before any launch. Any failure
    # raises; there is no fallback device and no
    # torch-ops re-implementation.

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
                "no HIP device named 5700 XT with arch "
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
        lib.gfx1010_int8f_abi.restype = ctypes.c_int
        lib.gfx1010_int8f_abi.argtypes = []
        lib.gfx1010_int8f_error_string.restype = \
            ctypes.c_char_p
        lib.gfx1010_int8f_error_string.argtypes = \
            [ctypes.c_int]
        lib.gfx1010_int8f_gemm_launch.restype = \
            ctypes.c_int
        lib.gfx1010_int8f_gemm_launch.argtypes = [
            ctypes.c_int, VP, VP, VP,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            VP]
        lib.gfx1010_int8f_linear_launch.restype = \
            ctypes.c_int
        lib.gfx1010_int8f_linear_launch.argtypes = [
            ctypes.c_int, VP, VP, VP, VP,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            VP]
        self._lib = lib
        abi = lib.gfx1010_int8f_abi()
        if abi != _ABI_EXPECTED:
            raise RuntimeError(
                "gfx1010_int8f.dll ABI %s, expected %s"
                % (abi, _ABI_EXPECTED))
        self.abi = abi

    def _err(self, rc):
        try:
            s = self._lib.gfx1010_int8f_error_string(rc)
            return s.decode("utf-8", "replace") \
                if s else "unknown"
        except Exception:
            return "unknown"

    def _check(self, t, name, dtype, shape):
        if not isinstance(t, torch.Tensor):
            raise TypeError("%s is not a torch tensor"
                            % name)
        if t.dtype != dtype:
            raise TypeError(
                "%s must be %s, got %s"
                % (name, dtype, t.dtype))
        if not t.is_cuda:
            raise TypeError("%s is not on a HIP device"
                            % name)
        idx = t.device.index
        if idx is None:
            idx = torch.cuda.current_device()
        if idx != self.device_index:
            raise RuntimeError(
                "%s is on device %s, not the pinned "
                "gfx1010 device %s"
                % (name, idx, self.device_index))
        if tuple(t.shape) != tuple(shape):
            raise ValueError(
                "%s must be shape %s, got %s"
                % (name, tuple(shape),
                   tuple(t.shape)))
        if not t.is_contiguous():
            raise ValueError(
                "%s must be contiguous" % name)

    def raw_gemm_into(self, a_i8, b_i8, out):
        M, K = int(a_i8.shape[0]), int(a_i8.shape[1])
        K2, N = int(b_i8.shape[0]), int(b_i8.shape[1])
        if K != K2:
            raise ValueError("inner dims differ")
        self._check(a_i8, "a_i8", torch.int8, (M, K))
        self._check(b_i8, "b_i8", torch.int8, (K, N))
        self._check(out, "out", torch.int32, (M, N))
        stream = torch.cuda.current_stream(
            self.device_index).cuda_stream
        rc = self._lib.gfx1010_int8f_gemm_launch(
            self.device_index,
            ctypes.c_void_p(a_i8.data_ptr()),
            ctypes.c_void_p(b_i8.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            M, N, K, ctypes.c_void_p(int(stream)))
        if rc != 0:
            raise RuntimeError(
                "gfx1010_int8f_gemm_launch rc=%d (%s)"
                % (rc, self._err(rc)))
        return out

    def raw_gemm(self, a_i8, b_i8):
        # Allocating convenience wrapper: a fresh
        # output on every call, then raw_gemm_into
        # (which validates everything). Never the
        # timed form.
        M, K = int(a_i8.shape[0]), int(a_i8.shape[1])
        N = int(b_i8.shape[1])
        dev = torch.device("cuda", self.device_index)
        out = torch.empty((M, N), dtype=torch.int32,
                          device=dev)
        return self.raw_gemm_into(a_i8, b_i8, out)

    def forward_into(self, x_fp16, w_i8, w_scales,
                     out):
        M, K = int(x_fp16.shape[0]), int(x_fp16.shape[1])
        N, K2 = int(w_i8.shape[0]), int(w_i8.shape[1])
        if K != K2:
            raise ValueError("inner dims differ")
        self._check(x_fp16, "x_fp16", torch.float16,
                    (M, K))
        self._check(w_i8, "w_i8", torch.int8, (N, K))
        self._check(w_scales, "w_scales",
                    torch.float32, (N,))
        self._check(out, "out", torch.float16, (M, N))
        stream = torch.cuda.current_stream(
            self.device_index).cuda_stream
        rc = self._lib.gfx1010_int8f_linear_launch(
            self.device_index,
            ctypes.c_void_p(x_fp16.data_ptr()),
            ctypes.c_void_p(w_i8.data_ptr()),
            ctypes.c_void_p(w_scales.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            M, N, K, ctypes.c_void_p(int(stream)))
        if rc != 0:
            raise RuntimeError(
                "gfx1010_int8f_linear_launch rc=%d "
                "(%s)" % (rc, self._err(rc)))
        return out

    def forward(self, x_fp16, w_i8, w_scales):
        # Allocating convenience wrapper: a fresh
        # output on every call, then forward_into
        # (which validates everything). Never the
        # timed form.
        M = int(x_fp16.shape[0])
        N = int(w_i8.shape[0])
        dev = torch.device("cuda", self.device_index)
        out = torch.empty((M, N), dtype=torch.float16,
                          device=dev)
        return self.forward_into(x_fp16, w_i8,
                                 w_scales, out)
"""


# ---------------- the child ----------------
# Runs INSIDE the gfx1010 venv (torch available).
# Stage 0 toolchain -> stage 1 compile -> stage 1b
# load + smoke -> stage 2 correctness (exact gate
# + tolerance gate) -> stage 3 timing vs library
# #1 originals + beat-bar evaluation -> stage 4
# gated ship + catalog. Writes its results JSON
# after every stage; verdicts on every exit path.

CHILD_CODE = r"""
# int8fused_child.py -- child of fused-int8-gemm.py
# (panel test P4). Runs inside the gfx1010 venv.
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

# THE EXACT GATE, stated up front: the fused
# kernel's GEMM core must reproduce the int64
# reference computed over the pre-quantized INT8
# inputs EXACTLY (max_abs_diff == 0) at BOTH
# correctness shapes before any timing runs.
# Integer math is exact or it is wrong; there is
# no tolerance to tune.
EXACT_SHAPES = [(256, 256, 256),
                (320, 4096, 4096)]

# THE TOLERANCE GATE, stated up front: the full
# fused quantized-linear vs a CPU FP32 reference
# (float64 matmul of the unquantized inputs) must
# reach rel RMS <= 0.05 at the tolerance shape.
# 0.05 is item 4c's REL_RMS_TOL, the SAME value
# item 4c stated up front for the same
# per-channel-weights + per-token-activations
# INT8 discipline; it is never tuned to pass.
REL_RMS_TOL = 0.05
# Item 4c test (a)'s shape: (M, K, N).
TOL_SHAPE = (64, 1024, 512)

# Timing shapes: M swept, N = K = 4096 (library
# #1's sweep shapes, so the comparison is apples
# to apples). Warmup/reps are smaller than the
# rocBLAS scripts' because the v1 kernel is a
# naive one-thread-per-output design and the
# large shapes are slow; the discipline actually
# used is recorded in every timing record.
TIMING_MS = [320, 576, 1024, 2048]
TIMING_N = 4096
TIMING_K = 4096
TIMING_WARMUP = 2
TIMING_REPS = 5

# Library #1 (gfx1010_int8.py, item 4c) ORIGINALS,
# carried verbatim into every timing record:
# GEMM-only TOPS per M (N=K=4096) and the
# end-to-end module forward ms at the two shapes
# where item 4c measured it. Shapes without an
# end-to-end original record None + a note; no
# original is ever interpolated or invented.
LIB1_GEMM_TOPS = {320: 5.18, 576: 5.20,
                  1024: 5.27, 2048: 5.31}
LIB1_E2E_MS = {320: 8.48, 2048: 92.2}
LIB1_SOURCE = ("library #1 gfx1010_int8.py "
               "(item 4c, Dec 9, 2026): GEMM "
               "5.18/5.20/5.27/5.31 TOPS at "
               "M=320/576/1024/2048, N=K=4096; "
               "end-to-end forward 8.48 ms @M=320, "
               "92.2 ms @M=2048")

T0 = time.time()


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=fused-int8-gemm done=%d "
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
    # argv-form only; stdin DEVNULL; bounded timeout
    # via subprocess.run (its own timeout semantics
    # terminate only that child). Used for hipcc
    # --version and the bounded compile.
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


def err_metrics(np, got_f32, ref_f32):
    diff = got_f32.astype(np.float64) \
        - ref_f32.astype(np.float64)
    rms_err = float(np.sqrt(np.mean(diff * diff)))
    rms_ref = float(np.sqrt(np.mean(
        ref_f32.astype(np.float64) ** 2)))
    rel = rms_err / rms_ref if rms_ref > 0 else None
    denom = float(np.linalg.norm(got_f32)
                  * np.linalg.norm(ref_f32))
    cos = float(np.sum(got_f32.astype(np.float64)
                       * ref_f32.astype(np.float64))
                / denom) if denom > 0 else None
    return {"max_abs_err": float(np.max(np.abs(diff))),
            "rms_err": rms_err,
            "rms_ref": rms_ref,
            "rel_rms_err": rel,
            "cosine": cos,
            "finite": bool(np.all(np.isfinite(got_f32)))}


# ---------- quantization (item 4c discipline) ---
# Weights per-channel and activations per-token,
# symmetric INT8: scale = amax/127 (1.0 for an
# all-zero row), round, clip [-127, 127]. The
# host-side copies here generate the test inputs
# and the CPU reference quantization; the KERNEL
# performs the activation quantization itself.

def quantize_weights_per_channel(np, w_fp32):
    w = np.ascontiguousarray(w_fp32, dtype=np.float32)
    amax = np.max(np.abs(w), axis=1)
    scales = np.where(amax > 0, amax / 127.0,
                      1.0).astype(np.float32)
    q = np.round(w / scales[:, None])
    q = np.clip(q, -127, 127).astype(np.int8)
    return np.ascontiguousarray(q), scales


def quantize_activations_per_token(np, x_fp32):
    x = np.ascontiguousarray(x_fp32, dtype=np.float32)
    amax = np.max(np.abs(x), axis=1)
    scales = np.where(amax > 0, amax / 127.0,
                      1.0).astype(np.float32)
    q = np.round(x / scales[:, None])
    q = np.clip(q, -127, 127).astype(np.int8)
    return np.ascontiguousarray(q), scales


def int8_pair(np, m, k, n, seed):
    # Random pre-quantized INT8 inputs for the
    # exact gate: small-range integers, the same
    # generation style as item 4c's exact gate.
    rng = np.random.default_rng(seed)
    a = rng.integers(-8, 8, size=(m, k), dtype=np.int8)
    b = rng.integers(-8, 8, size=(k, n), dtype=np.int8)
    return a, b


# ---------------- stage 0: toolchain ----------------

HIPCC_RELS = [
    r"Lib\site-packages\_rocm_sdk_core\bin\hipcc.exe",
    r"Lib\site-packages\_rocm_sdk_core\bin\hipcc.bat",
    r"Scripts\hipcc.exe",
    r"Scripts\hipcc.bat",
    r"bin\hipcc.exe",
]


def find_toolchain(expect_root, base_dir):
    # Bounded, logged search. Order: the gfx1010
    # venv FIRST -- its own _rocm_sdk_core tree is
    # probed before anything else -- then the
    # sibling project venvs. Every candidate path
    # checked is recorded WITH its origin; that
    # list is the evidence if hipcc is absent.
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
    log("fused int8 gemm child env_dir=%s" % env_dir)
    log("run dir: %s" % run_dir)
    state = {"env_dir": env_dir,
             "run_dir": str(run_dir),
             "tests": {},
             "correctness_exact_shapes": [],
             "tolerance_shape": None,
             "records_timing": [],
             "lib1_originals": {
                 "source": LIB1_SOURCE,
                 "gemm_tops_per_m": {
                     str(k): v for k, v
                     in LIB1_GEMM_TOPS.items()},
                 "e2e_forward_ms_per_m": {
                     str(k): v for k, v
                     in LIB1_E2E_MS.items()}},
             "beat_bar": {
                 "statement": (
                     "ship ONLY if exact gate PASS "
                     "AND tolerance gate PASS (rel "
                     "RMS <= 0.05) AND fused "
                     "end-to-end forward beats "
                     "library #1 e2e at every shape "
                     "with a #1 e2e original: "
                     "fused_ms < 8.48 @M=320 AND "
                     "fused_ms < 92.2 @M=2048 "
                     "(N=K=4096)"),
                 "met": None},
             "catalog_entry": None}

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
    # The FIXED predicate: name contains "5700 XT" AND
    # gcnArchName == "gfx1010" OR starts with
    # "gfx1010:" (this card reports
    # "gfx1010:xnack-"). Never an assumed index.
    # The loader module re-verifies independently.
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
    dev_arch = None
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
            dev_arch = arch
    state["devices_seen"] = devices
    if dev_index is None:
        state["fatal"] = ("no HIP device named 5700 XT "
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
                       "arch": dev_arch,
                       "arch_confirmed": True}
    log("device gate: pinned HIP device %d: %s "
        "(gcnArchName %s confirmed)"
        % (dev_index, dev_name, dev_arch))
    save()
    progress(1, 8, "device-verified")

    # ---------- stage 0: toolchain ----------------
    log("--- stage 0: toolchain check (hipcc; "
        "gfx1010 venv _rocm_sdk_core tree first) ---")
    tc = find_toolchain(expect_root, base_dir)
    state["toolchain"] = tc
    for s in tc["searched"]:
        log("  searched: %s (origin: %s, present=%s)"
            % (s["path"], s["origin"], s["present"]))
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
            "correctness_exact": {
                "pass": False, "not_run": "no hipcc"},
            "tolerance": {"pass": False,
                          "not_run": "no hipcc"},
            "timing": {"pass": False,
                       "not_run": "no hipcc"}}
        state["beat_bar"]["met"] = False
        state["verdict"] = (
            "blocked: hipcc not available -- %s. "
            "Kernel not built, nothing shipped, "
            "catalog_entry None. Searched: %s"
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
    log("--- stage 1: compile kernels for gfx1010 ---")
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
        state["tests"]["correctness_exact"] = {
            "pass": False,
            "not_run": "compile failed"}
        state["tests"]["tolerance"] = {
            "pass": False,
            "not_run": "compile failed"}
        state["tests"]["timing"] = {
            "pass": False,
            "not_run": "compile failed"}
        state["beat_bar"]["met"] = False
        state["verdict"] = (
            "FAIL: hipcc compile failed (rc=%s); "
            "kernels not built, nothing shipped, "
            "catalog_entry None. Build log: %s"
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
        "smoke launches on the pinned device ---")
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
    fused = None
    try:
        spec = importlib.util.spec_from_file_location(
            "gfx1010_int8_fused", str(module_path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fused = mod.Gfx1010Int8Fused(
            dll_path=str(dll_path))
        load_rec["module_device"] = {
            "index": fused.device_index,
            "name": fused.device_name,
            "arch": fused.arch}
        load_rec["dll_path"] = fused.dll_path
        load_rec["abi"] = fused.abi
        dev = torch.device("cuda", dev_index)
        # Smoke 1 (GEMM core, functional arch proof):
        # A = [[-8, 7], [1, -1]], B = identity, so
        # C must equal A exactly.
        a_s = torch.tensor([[-8, 7], [1, -1]],
                           dtype=torch.int8,
                           device=dev)
        b_s = torch.tensor([[1, 0], [0, 1]],
                           dtype=torch.int8, device=dev)
        got_s = fused.raw_gemm(a_s, b_s)
        torch.cuda.synchronize()
        smoke1 = bool(np.array_equal(
            got_s.cpu().numpy().astype(np.int64),
            np.array([[-8, 7], [1, -1]],
                     dtype=np.int64)))
        # Smoke 2 (fused linear): X = identity FP16
        # (2x2), W = identity INT8 with scales 1.0,
        # so Y must equal identity FP16 exactly
        # (row amax 1 -> ascale 1/127; quantized
        # row [127, 0]; acc 127; 127 * (1/127) * 1
        # = 1 within FP16 rounding -- judged with
        # a 1e-3 abs bound, recorded, smoke only;
        # the real gates are stages 2a/2b).
        x_s = torch.eye(2, dtype=torch.float16,
                        device=dev)
        w_s = torch.tensor([[1, 0], [0, 1]],
                           dtype=torch.int8, device=dev)
        ws_s = torch.ones(2, dtype=torch.float32,
                          device=dev)
        y_s = fused.forward(x_s, w_s, ws_s)
        torch.cuda.synchronize()
        y_np = y_s.cpu().numpy().astype(np.float32)
        smoke2 = bool(np.max(np.abs(
            y_np - np.eye(2, dtype=np.float32)))
            <= 1e-3)
        load_rec["smoke"] = {
            "gemm_core_identity_exact": smoke1,
            "fused_linear_identity_max_abs_err":
                float(np.max(np.abs(
                    y_np - np.eye(2,
                                  dtype=np.float32)))),
            "fused_linear_identity_pass": smoke2}
        load_rec["pass"] = bool(smoke1 and smoke2)
        log("  load route OK: module pinned device "
            "%s (%s, arch %s), DLL %s, ABI %s; smoke "
            "gemm exact=%s, smoke fused identity=%s"
            % (fused.device_index, fused.device_name,
               fused.arch, fused.dll_path, fused.abi,
               smoke1, smoke2))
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
        state["tests"]["correctness_exact"] = {
            "pass": False,
            "not_run": "load route unverified"}
        state["tests"]["tolerance"] = {
            "pass": False,
            "not_run": "load route unverified"}
        state["tests"]["timing"] = {
            "pass": False,
            "not_run": "load route unverified"}
        state["beat_bar"]["met"] = False
        state["verdict"] = (
            "blocked: %s. The kernels were NOT "
            "re-implemented in torch ops; nothing "
            "shipped, catalog_entry None."
            % state["blocked_reason"])
        save()
        log("RESULT: %s" % state["verdict"])
        progress(7, 8, "load-route-blocked")
        return 0
    progress(4, 8, "load-route-ok")

    # ---------- stage 2a: exact gate --------------
    log("--- stage 2a: GEMM core correctness vs "
        "int64 reference on pre-quantized INT8 "
        "inputs (EXACT gate: max_abs_diff == 0 at "
        "every shape, before any timing) ---")
    dev = torch.device("cuda", dev_index)
    exact_all_pass = True
    exact_done = 0
    for (m, n, k) in EXACT_SHAPES:
        if deadline_hit():
            log("  exact gate stopped: soft deadline")
            exact_all_pass = False
            break
        a_vals, b_vals = int8_pair(np, m, k, n,
                                   SEED + m + k)
        ref = a_vals.astype(np.int64) \
            @ b_vals.astype(np.int64)
        a_t = torch.from_numpy(a_vals).to(dev)
        b_t = torch.from_numpy(b_vals).to(dev)
        got = fused.raw_gemm(a_t, b_t)
        torch.cuda.synchronize()
        got_np = got.cpu().numpy().astype(np.int64)
        md = int(np.max(np.abs(got_np - ref))) \
            if got_np.size else 0
        ok = bool(md == 0
                  and got_np.shape == ref.shape)
        rec = {"m": m, "n": n, "k": k,
               "max_abs_diff": md,
               "reference": ("int64 CPU matmul over "
                             "the pre-quantized "
                             "INT8 inputs themselves"),
               "gate": "max_abs_diff == 0 (exact)",
               "pass": ok}
        state["correctness_exact_shapes"].append(rec)
        exact_done += 1
        if not ok:
            exact_all_pass = False
        log("  shape M=%d N=%d K=%d: max_abs_diff %d "
            "-> %s" % (m, n, k, md,
                       "PASS" if ok else "FAIL"))
        save()
    exact_pass = bool(exact_all_pass
                      and exact_done
                      == len(EXACT_SHAPES))
    state["tests"]["correctness_exact"] = {
        "pass": exact_pass,
        "shapes_run": exact_done,
        "shapes_total": len(EXACT_SHAPES),
        "gate": ("max_abs_diff == 0 vs the int64 "
                 "reference over the pre-quantized "
                 "INT8 inputs, at 256x256x256 and "
                 "320x4096x4096")}
    log("  exact gate: %s (%d/%d shapes)"
        % ("PASS" if exact_pass else "FAIL",
           exact_done, len(EXACT_SHAPES)))
    save()
    progress(5, 8, "exact-gate-done")

    # ---------- stage 2b: tolerance gate ----------
    # Runs only if the exact gate passed (a fused
    # forward built on a wrong GEMM core cannot be
    # judged); on exact FAIL it records not-run.
    tol_pass = False
    if not exact_pass:
        state["tests"]["tolerance"] = {
            "pass": False,
            "not_run": ("exact gate failed; the "
                        "fused forward is not "
                        "judged on a wrong core")}
        log("  tolerance gate: not-run (exact FAIL)")
    else:
        log("--- stage 2b: fused quantized-linear "
            "vs CPU FP32 reference (rel RMS <= "
            "%.2f, item 4c tolerance) at M=%d "
            "K=%d N=%d ---"
            % (REL_RMS_TOL, TOL_SHAPE[0],
               TOL_SHAPE[1], TOL_SHAPE[2]))
        m_t, k_t, n_t = TOL_SHAPE
        rng = np.random.default_rng(SEED + 101)
        w_t = (rng.standard_normal((n_t, k_t))
               * (1.0 / math.sqrt(k_t))) \
            .astype(np.float32)
        x_t = rng.standard_normal((m_t, k_t)) \
            .astype(np.float32)
        ref_t = x_t.astype(np.float64) \
            @ w_t.astype(np.float64).T
        wq_t, ws_t = quantize_weights_per_channel(
            np, w_t)
        x_dev = torch.from_numpy(
            x_t.astype(np.float16)).to(dev)
        w_dev = torch.from_numpy(wq_t).to(dev)
        ws_dev = torch.from_numpy(ws_t).to(dev)
        y_t = fused.forward(x_dev, w_dev, ws_dev)
        torch.cuda.synchronize()
        got_t = y_t.cpu().numpy().astype(np.float32)
        met_t = err_metrics(np, got_t, ref_t)
        tol_pass = bool(
            met_t["finite"]
            and met_t["rel_rms_err"] is not None
            and met_t["rel_rms_err"] <= REL_RMS_TOL)
        state["tolerance_shape"] = {
            "m": m_t, "k": k_t, "n": n_t,
            "metrics": met_t,
            "tolerance": {
                "rel_rms_tol": REL_RMS_TOL,
                "basis": ("item 4c's REL_RMS_TOL, "
                          "same value, stated up "
                          "front: normal INT8 "
                          "quantization error for "
                          "per-channel weights + "
                          "per-token activations; "
                          "never tuned to pass")},
            "reference": ("float64 CPU matmul of "
                          "the unquantized FP32 "
                          "inputs (item 4c test (a) "
                          "reference)"),
            "pass": tol_pass}
        state["tests"]["tolerance"] = {
            "pass": tol_pass,
            "rel_rms_err": met_t["rel_rms_err"],
            "rel_rms_tol": REL_RMS_TOL}
        log("  tolerance shape M=%d K=%d N=%d: rel "
            "RMS %s (tol %.2f), cosine %s -> %s"
            % (m_t, k_t, n_t, met_t["rel_rms_err"],
               REL_RMS_TOL, met_t["cosine"],
               "PASS" if tol_pass else "FAIL"))
        save()
    progress(6, 8, "tolerance-gate-done")

    # ---------- stage 3: timing + beat bar --------
    # Runs ONLY if both correctness gates passed;
    # on a gate FAIL timing records not-run.
    gates_pass = bool(exact_pass and tol_pass)
    timing_rec = {"pass": False}
    beat_met = False
    if not gates_pass:
        timing_rec["not_run"] = (
            "a correctness gate did not pass (exact "
            "pass=%s, tolerance pass=%s); timing a "
            "kernel that is not proven correct "
            "would produce a meaningless catalog "
            "number" % (exact_pass, tol_pass))
        log("  timing: not-run (correctness gate "
            "FAIL)")
    else:
        log("--- stage 3: timing (M in %s, N=K=%d, "
            "events, warmup %d, median of %d) ---"
            % (TIMING_MS, TIMING_N, TIMING_WARMUP,
               TIMING_REPS))
        log("  timed region: the forward_into / "
            "raw_gemm_into call ONLY -- inputs "
            "already resident on the device, output "
            "buffer pre-allocated by the caller "
            "outside the timed region via the "
            "*_into variants (the allocating "
            "wrappers are never timed); no host "
            "quantization, no copies, no allocation "
            "inside the timed region")
        timing_done = True

        def time_fn(fn):
            for _ in range(TIMING_WARMUP):
                fn()
            torch.cuda.synchronize()
            times = []
            for _ in range(TIMING_REPS):
                st = torch.cuda.Event(
                    enable_timing=True)
                en = torch.cuda.Event(
                    enable_timing=True)
                st.record()
                fn()
                en.record()
                en.synchronize()
                times.append(st.elapsed_time(en))
            return median(times)

        for m in TIMING_MS:
            if deadline_hit():
                log("  timing stopped: soft "
                    "deadline")
                timing_done = False
                break
            rng = np.random.default_rng(SEED + m)
            w_f = (rng.standard_normal(
                (TIMING_N, TIMING_K))
                * (1.0 / math.sqrt(TIMING_K))) \
                .astype(np.float32)
            x_f = rng.standard_normal(
                (m, TIMING_K)).astype(np.float32)
            wq_f, ws_f = \
                quantize_weights_per_channel(np, w_f)
            a_i8, b_i8 = int8_pair(
                np, m, TIMING_K, TIMING_N, SEED + m)
            x_dev = torch.from_numpy(
                x_f.astype(np.float16)).to(dev)
            w_dev = torch.from_numpy(wq_f).to(dev)
            ws_dev = torch.from_numpy(ws_f).to(dev)
            a_dev = torch.from_numpy(a_i8).to(dev)
            b_dev = torch.from_numpy(b_i8).to(dev)
            del w_f, x_f, wq_f, a_i8, b_i8
            out_f = torch.empty(
                (m, TIMING_N), dtype=torch.float16,
                device=dev)
            out_g = torch.empty(
                (m, TIMING_N), dtype=torch.int32,
                device=dev)

            def fused_fn():
                return fused.forward_into(
                    x_dev, w_dev, ws_dev, out_f)

            def core_fn():
                return fused.raw_gemm_into(
                    a_dev, b_dev, out_g)

            fused_ms = time_fn(fused_fn)
            core_ms = time_fn(core_fn)
            ops = 2.0 * m * TIMING_N * TIMING_K
            fused_tops = ops / (fused_ms / 1e3) / 1e12
            core_tops = ops / (core_ms / 1e3) / 1e12
            lib1_e2e = LIB1_E2E_MS.get(m)
            rec = {
                "m": m, "n": TIMING_N, "k": TIMING_K,
                "fused_e2e_forward_ms": fused_ms,
                "fused_e2e_effective_tops": fused_tops,
                "fused_gemm_core_ms": core_ms,
                "fused_gemm_core_tops": core_tops,
                "timed_region": (
                    "forward_into / raw_gemm_into "
                    "call only; inputs already on "
                    "device; output pre-allocated "
                    "by the caller outside the "
                    "timed region via the *_into "
                    "variants; no host "
                    "quantization, no copies, no "
                    "allocation"),
                "lib1_original": {
                    "gemm_tops": LIB1_GEMM_TOPS[m],
                    "e2e_forward_ms": lib1_e2e,
                    "e2e_note": (
                        "library #1 original from "
                        "item 4c"
                        if lib1_e2e is not None
                        else "no library #1 "
                             "end-to-end original "
                             "exists at this M; "
                             "none invented")},
                "gemm_core_tops_vs_lib1_gemm": (
                    core_tops / LIB1_GEMM_TOPS[m]),
                "beats_lib1_e2e": (
                    bool(fused_ms < lib1_e2e)
                    if lib1_e2e is not None else None),
                "discipline": (
                    "HIP/CUDA events, warmup %d, "
                    "median of %d single calls"
                    % (TIMING_WARMUP, TIMING_REPS))}
            state["records_timing"].append(rec)
            log("  M=%d: fused e2e %.3f ms (%.3f "
                "eff. TOPS), fused core %.3f ms "
                "(%.3f TOPS) vs lib1 GEMM %.2f TOPS; "
                "lib1 e2e original: %s -> beats=%s"
                % (m, fused_ms, fused_tops, core_ms,
                   core_tops, LIB1_GEMM_TOPS[m],
                   ("%.2f ms" % lib1_e2e)
                   if lib1_e2e is not None
                   else "none",
                   rec["beats_lib1_e2e"]))
            save()
        # Beat bar: fused e2e must beat #1's e2e at
        # EVERY shape where a #1 e2e original
        # exists (M=320 and M=2048).
        by_m = {r["m"]: r
                for r in state["records_timing"]}
        beat_checks = {}
        for mm, orig_ms in LIB1_E2E_MS.items():
            r = by_m.get(mm)
            beat_checks[str(mm)] = {
                "lib1_e2e_ms": orig_ms,
                "fused_e2e_ms": (r["fused_e2e_forward_ms"]
                                 if r else None),
                "beats": bool(r is not None
                              and r["fused_e2e_forward_ms"]
                              < orig_ms)}
        beat_met = bool(
            timing_done
            and len(beat_checks) == len(LIB1_E2E_MS)
            and all(c["beats"]
                    for c in beat_checks.values()))
        state["beat_bar"]["checks"] = beat_checks
        state["beat_bar"]["met"] = beat_met
        log("  beat bar: %s (checks: %s)"
            % ("MET" if beat_met else "NOT MET",
               beat_checks))
        timing_rec = {
            "pass": bool(
                timing_done
                and len(state["records_timing"])
                == len(TIMING_MS)),
            "configs": len(state["records_timing"]),
            "beat_bar_met": beat_met,
            "note": ("the GEMM-core TOPS comparison "
                     "vs library #1 is reported "
                     "honestly in every record; "
                     "only the end-to-end beat is "
                     "part of the ship gate")}
    state["tests"]["timing"] = timing_rec
    if not gates_pass:
        state["beat_bar"]["met"] = False
    save()
    progress(7, 8, "timing-done")

    # ---------- stage 4: ship + catalog -----------
    log("--- stage 4: ship decision + catalog ---")
    ship_ok = bool(gates_pass and beat_met)
    ship = {"attempted": False, "shipped": False,
            "reason": None, "targets": None}
    if not gates_pass:
        ship["reason"] = (
            "a correctness gate did not pass "
            "(exact pass=%s, tolerance pass=%s); "
            "nothing ships (module and DLL stay in "
            "the run folder)"
            % (exact_pass, tol_pass))
    elif not beat_met:
        ship["reason"] = (
            "correctness gates passed but the BEAT "
            "BAR was not met (fused end-to-end did "
            "not beat library #1's end-to-end at "
            "every original shape); nothing ships "
            "-- the numbers are the verdict")
    else:
        ship["attempted"] = True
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
                    "no site-packages directory "
                    "inside the venv; not shipped")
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
                                "site-packages "
                                "already holds a "
                                "DIFFERENT %s; never "
                                "overwritten"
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
                                "ship target %s is "
                                "not inside the "
                                "venv; not shipped"
                                % tgt_p)
                            ok_ship = False
                            break
                    if ok_ship:
                        for src_p, tgt_p, data, h in srcs:
                            if not tgt_p.is_file():
                                tgt_p.write_bytes(data)
                            if sha256_file(tgt_p) != h:
                                ship["reason"] = (
                                    "post-copy SHA-256 "
                                    "mismatch on %s; "
                                    "ship not trusted"
                                    % tgt_p)
                                ok_ship = False
                                break
                        if ok_ship:
                            ship["shipped"] = True
                            ship["reason"] = (
                                "exact gate + "
                                "tolerance gate + "
                                "beat bar all "
                                "passed; module + "
                                "DLL copied into "
                                "site-packages and "
                                "verified by SHA-256")
        except Exception as e:
            ship["reason"] = "ship exception: %r" % (e,)
    state["ship"] = ship
    log("  ship: attempted=%s shipped=%s reason=%s "
        "targets=%s" % (ship["attempted"],
                        ship["shipped"], ship["reason"],
                        ship["targets"]))
    save()

    # Catalog entry: emitted ONLY on ship (the
    # parent forwards it only on the same
    # condition). On any other outcome it is None.
    if ship["shipped"]:
        state["catalog_entry"] = {
            "item": "P4-fused-int8",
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
                "ctypes extern C launchers): fused "
                "kernel quantizes FP16 activations "
                "per-token in-kernel, INT8 GEMM vs "
                "per-channel INT8 weights with "
                "INT32 accumulate, dequantizes to "
                "FP16 via act_scale x "
                "weight_channel_scale, one launch; "
                "plus an exact INT8 GEMM core; v1 "
                "one thread per output element, "
                "redundant per-row scale recompute, "
                "no shared memory / tiling / wave "
                "intrinsics"),
            "device": state["device"]["name"],
            "arch": "gfx1010",
            "toolchain": {
                "hipcc": tc["hipcc"],
                "hipcc_origin": tc["hipcc_origin"],
                "hipcc_version": tc["hipcc_version"]},
            "shapes": {
                "correctness_exact": [
                    {"m": s["m"], "n": s["n"],
                     "k": s["k"],
                     "max_abs_diff": s["max_abs_diff"]}
                    for s in
                    state["correctness_exact_shapes"]],
                "tolerance": state["tolerance_shape"],
                "timing": {"m": TIMING_MS,
                           "n": TIMING_N,
                           "k": TIMING_K}},
            "measured": {
                "correctness_exact": (
                    "exact (max_abs_diff 0 at every "
                    "gated shape)"),
                "tolerance_rel_rms":
                    (state["tolerance_shape"] or {})
                    .get("metrics", {})
                    .get("rel_rms_err"),
                "timing": state["records_timing"],
                "lib1_originals":
                    state["lib1_originals"],
                "beat_bar": state["beat_bar"]},
            "shipped_to_site_packages": True,
            "ship_targets": ship["targets"],
            "date": time.strftime("%Y-%m-%d"),
            "job_id": run_dir.name}
    else:
        state["catalog_entry"] = None

    if ship["shipped"]:
        state["verdict"] = (
            "PASS + SHIPPED: fused INT8 kernel "
            "EXACT on gfx1010 (max_abs_diff 0 at "
            "%s), fused forward rel RMS within "
            "0.05 at M=64 K=1024 N=512, and the "
            "BEAT BAR MET -- fused end-to-end "
            "forward beats library #1's end-to-end "
            "at every original shape (checks: %s). "
            "Per-shape fused vs library #1 numbers "
            "(GEMM core reported honestly) are in "
            "records_timing. Shipped as %s + %s."
            % (["%dx%dx%d" % (s["m"], s["n"], s["k"])
                for s in
                state["correctness_exact_shapes"]],
               state["beat_bar"].get("checks"),
               module_name, dll_name))
    elif gates_pass and not beat_met \
            and state["tests"]["timing"].get("pass"):
        beats = {r["m"]: r["beats_lib1_e2e"]
                 for r in state["records_timing"]}
        state["verdict"] = (
            "CORRECT BUT BEAT BAR NOT MET: fused "
            "INT8 kernel EXACT on gfx1010 and "
            "within tolerance, but the fused "
            "end-to-end forward did NOT beat "
            "library #1's end-to-end at every "
            "original shape (per-shape beats: %s; "
            "numbers in records_timing). Nothing "
            "ships; the numbers are the verdict; "
            "catalog_entry None." % (beats,))
    elif gates_pass:
        state["verdict"] = (
            "CORRECT BUT NOT SHIPPED: exact gate + "
            "tolerance gate passed, but the run "
            "did not complete the beat-bar "
            "evaluation / ship (timing pass=%s, "
            "ship reason: %s). catalog_entry None."
            % (state["tests"]["timing"].get("pass"),
               ship["reason"]))
    elif state["tests"]["correctness_exact"].get(
            "not_run"):
        state["verdict"] = (
            "not-run: exact gate not run (%s); "
            "nothing shipped, catalog_entry None"
            % state["tests"]["correctness_exact"]
            ["not_run"])
    elif not exact_pass:
        failed = ["%dx%dx%d (max_abs_diff %s)"
                  % (s["m"], s["n"], s["k"],
                     s["max_abs_diff"])
                  for s in
                  state["correctness_exact_shapes"]
                  if not s["pass"]]
        state["verdict"] = (
            "FAIL: fused INT8 GEMM core NOT exact "
            "-- failing shapes: %s (gate: "
            "max_abs_diff == 0 vs the int64 "
            "reference over the pre-quantized INT8 "
            "inputs). No timing verdict; nothing "
            "shipped; module + DLL remain in the "
            "run folder: %s" % (failed, run_dir))
    else:
        state["verdict"] = (
            "FAIL: fused quantized-linear outside "
            "tolerance -- rel RMS %s vs tol 0.05 "
            "at M=64 K=1024 N=512 (item 4c "
            "tolerance, never tuned). Exact gate "
            "passed. No timing verdict; nothing "
            "shipped; catalog_entry None."
            % ((state["tolerance_shape"] or {})
               .get("metrics", {})
               .get("rel_rms_err"),))
    save()
    progress(8, 8, "catalog-entry-done")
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
    log("=== FUSED INT8 GEMM: RX 5700 XT (gfx1010) "
        "-- panel test P4, fused INT8 GEMM + "
        "per-token quantization + FP16 dequant "
        "in one HIP kernel ===")
    log("  Library #1 proved the rocBLAS INT8 GEMM "
        "exact at 5.18-5.31 TOPS but its end-to-end "
        "forward pays host quantization (8.48 ms "
        "@M=320, 92.2 ms @M=2048). This test fuses "
        "quantize + GEMM + dequantize in-kernel. "
        "BEAT BAR (stated before measuring): ship "
        "ONLY if exact gate PASS + tolerance gate "
        "PASS (rel RMS <= 0.05) + fused end-to-end "
        "beats #1's end-to-end at M=320 AND "
        "M=2048. Otherwise nothing ships and the "
        "numbers are the verdict.")
    progress(0, TOTAL_STAGES, "start")

    # ---- stage 1: LM Studio gate (fail-closed) ----
    lm_status, lm_detail = lm_loaded_models()
    if lm_status != "clear":
        verdict = ("not-run: LM Studio gate: %s: %s"
                   % (lm_status, lm_detail))
        log("ABORT: %s" % verdict)
        emit_result({"item": "P4-fused-int8",
                     "status": "aborted"
                     if lm_status == "loaded"
                     else "blocked",
                     "verdict": verdict,
                     "gpu_state_start":
                         GPU_UNAVAILABLE_EARLY,
                     "gpu_state_end":
                         GPU_UNAVAILABLE_EARLY})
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
        emit_result({"item": "P4-fused-int8",
                     "status": "blocked",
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
    child_path = RUN_DIR / "int8fused_child.py"
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    out_path = RUN_DIR / "fused-int8-gemm-results.json"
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
        for rec in state.get(
                "correctness_exact_shapes", []):
            log("  exact M=%d N=%d K=%d: "
                "max_abs_diff %s -> %s"
                % (rec["m"], rec["n"], rec["k"],
                   rec["max_abs_diff"],
                   "PASS" if rec["pass"] else "FAIL"))
        ts = state.get("tolerance_shape") or {}
        if ts:
            log("  tolerance M=%d K=%d N=%d: rel RMS "
                "%s (tol 0.05) -> %s"
                % (ts.get("m"), ts.get("k"),
                   ts.get("n"),
                   (ts.get("metrics") or {})
                   .get("rel_rms_err"),
                   "PASS" if ts.get("pass")
                   else "FAIL"))
        for rec in state.get("records_timing", []):
            orig = rec["lib1_original"]
            log("  timing M=%d: fused e2e %.3f ms "
                "(%.3f eff. TOPS), fused core %.3f "
                "TOPS vs lib1 GEMM %.2f TOPS; lib1 "
                "e2e original %s -> beats=%s"
                % (rec["m"],
                   rec["fused_e2e_forward_ms"],
                   rec["fused_e2e_effective_tops"],
                   rec["fused_gemm_core_tops"],
                   orig["gemm_tops"],
                   orig["e2e_forward_ms"],
                   rec["beats_lib1_e2e"]))
        log("beat bar: %s" % state.get("beat_bar"))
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
    summary = {"item": "P4-fused-int8",
               "status": status,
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
        summary["correctness_exact_shapes"] = \
            state.get("correctness_exact_shapes")
        summary["tolerance_shape"] = state.get(
            "tolerance_shape")
        summary["records_timing"] = state.get(
            "records_timing")
        summary["lib1_originals"] = state.get(
            "lib1_originals")
        summary["beat_bar"] = state.get("beat_bar")
        # Catalog forwarding gate: forward ONLY
        # when the child shipped (which itself
        # required exact PASS + tolerance PASS +
        # beat bar met).
        shipped = bool(
            (state.get("ship") or {}).get("shipped"))
        if shipped and state.get("catalog_entry"):
            summary["catalog_entry"] = state[
                "catalog_entry"]
        else:
            summary["catalog_entry"] = None
    emit_result(summary)
    progress(8, TOTAL_STAGES, "done")
    log("=== FUSED INT8 GEMM DONE (status=%s) ==="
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
                "item": "P4-fused-int8",
                "status": "blocked",
                "verdict": ("not-run: parent crashed "
                            "before completion; see "
                            "traceback above"),
                "gpu_state_start": (
                    GPU_STATE_START
                    if GPU_STATE_START is not None
                    else GPU_UNAVAILABLE_EARLY),
                "gpu_state_end": GPU_UNAVAILABLE_EARLY})
        except Exception:
            pass
        sys.exit(13)
