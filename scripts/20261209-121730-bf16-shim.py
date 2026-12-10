# bf16-shim.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) rolling
# queue, item 7 -- BF16 SHIM: library file #2.
#
# Why this exists: on the gfx1010 venv's TheRock
# ROCm stack, BF16 linear algebra does NOT work on
# the RX 5700 XT: the Dec 8, 2026 first-test probe
# recorded the BF16 GEMM probe failing with
# rocblas status 2 (rocblas_status_invalid_handle /
# not-implemented class error on this arch), while
# FP16 GEMM on the same card is proven good (item
# 4f measured FP16-vs-FP32 rel RMS error ~2e-4 at
# the LLM shapes). BF16 and FP16 share the same
# exponent-driven dynamic range story in reverse:
# BF16 has FP32's 8-bit exponent but only 7 mantissa
# bits; FP16 has 10 mantissa bits but a 5-bit
# exponent. So a BF16 value that lies INSIDE FP16's
# range converts to FP16 LOSSLESSLY (BF16's 7
# mantissa bits fit in FP16's 10). Values outside
# FP16's range cannot: finite magnitudes above
# 65504 overflow FP16 to inf, and nonzero magnitudes
# below FP16's minimum normal (2^-14) land in FP16
# subnormal territory where BF16's mantissa no
# longer fits. This job's module therefore routes
# per-tensor: in-range tensors go BF16 -> FP16 ->
# compute -> BF16; any tensor containing an
# out-of-range element goes BF16 -> FP32 -> compute
# -> BF16 instead. Both paths are counted and
# reported; nothing is silently clipped.
#
# THE DELIVERABLE MODULE (embedded below as
# MODULE_CODE, filename gfx1010_bf16.py):
#   - enable() / disable() and a bf16_shim context
#     manager that patch torch.matmul and
#     torch.nn.functional.linear (the latter also
#     covers torch.nn.Linear, whose forward calls
#     F.linear) so BF16-on-gfx1010 calls run through
#     the shim WITHOUT the calling code's math
#     changing. Explicit wrappers bf16_matmul /
#     bf16_linear are also exported.
#   - The module verifies the target device itself
#     (a torch CUDA device whose name contains
#     "5700" AND whose gcnArchName is gfx1010) at
#     enable() time and fails closed otherwise; the
#     patches pass every non-BF16 / non-gfx1010 call
#     through to the captured originals untouched.
#   - Exact scope and limits are stated in the
#     module's own header comments.
#
# JOB STAGES (all in this one job):
#   0. BASELINE (evidence): without the shim, a
#      BF16 matmul + linear on the gfx1010 device
#      is attempted and the actual outcome recorded
#      (expected: rocblas status 2 failure). If it
#      unexpectedly SUCCEEDS unshimmed, that is
#      recorded honestly and the header claim is
#      not made -- the shim then stands or falls on
#      its own correctness tests.
#   1. Correctness (gate for shipping): shimmed
#      BF16 matmul + nn.Linear (with bias) at LLM
#      shapes (M=320..1024, K=N=4096) and small odd
#      shapes vs a CPU FP32/FP64 reference, judged
#      against the tolerance stated UP FRONT in the
#      child code (REL_RMS_TOL, justified there).
#      BOUNDED-INPUT TEST DESIGN (honest scope):
#      the correctness and timing inputs meant to
#      exercise the FP16 route are generated with
#      deterministic seeds and clamped (signs
#      preserved) into the magnitude band
#      [2^-13, 2^10], so they contain NO nonzero
#      element below 2^-14 BY CONSTRUCTION and
#      the FP16 route is what is actually tested
#      (stage 4 asserts the route from the module
#      stats delta; an unexpected FP32 route
#      FAILS the stage). Real-world inputs WITH
#      sub-2^-14 (or >65504) elements still route
#      FP32 per the module policy -- that remains
#      the documented behavior, and the range test
#      (stage 2 below) proves the FP32 route is
#      taken when such elements occur.
#   2. Range test: inputs with values beyond FP16
#      range (1e5, -1e5) and tiny values (1e-7)
#      must take the FP32 fallback path, stay
#      within the same tolerance vs the FP32
#      reference, and the per-path element/op
#      counts are reported.
#   3. No-regression: FP16 and FP32 matmul/linear
#      on the device must be identical (bitwise)
#      with the shim enabled vs disabled.
#   4. Timing: shimmed BF16 linear vs the FP16
#      path at the LLM shapes, same timing
#      discipline as item 4c (CUDA events, warmup
#      10 rounds of 3 calls, median of 11
#      measurements of 3 calls). Overhead is
#      reported, never hidden.
#   5. SHIP RULE: the module is copied into the
#      gfx1010 venv's site-packages ONLY if every
#      test passes, under item 4c's ship discipline
#      (in-venv site-packages verified by
#      commonpath immediately before the write;
#      empty in-venv list = not shipped, fail
#      closed; SHA-256 verified post-copy; an
#      existing file with DIFFERENT content is
#      never overwritten).
#
# The job also emits the library-catalog entry
# data (entry #2) as a RESULT_JSON block.
#
# House rules: full documentation standard
# (environment header: ROCm/torch versions,
# driver, venv, GPU name+arch, input file
# names+sizes; GPU clock + power state at start
# and end, reported in-band as unavailable if no
# SMI tool yields data, never faked); LM Studio
# gate fail-closed (no loaded model during
# benches; clear ONLY on a well-formed 200 listing
# no loaded model, or a definitive connection-
# refused on 127.0.0.1:1298); PROGRESS lines
# (label/done/total/value); no process killing --
# children are run with subprocess.run timeouts
# only (no spawned servers in this job); no
# writes outside this job's run folder plus the
# conditional site-packages module ship; argv-form
# subprocess only, stdin DEVNULL for children,
# launched ONLY via subprocess.run with a timeout
# (no long-lived child handles, no server in
# this job); timeouts bounded well under the
# 7200 s Joe Link
# agent hard cap, with a soft deadline in the
# child; stdlib-only parent; ASCII only.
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
CHILD_TIMEOUT_S = 2400
START = time.time()
GPU_STATE_START = None

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
TEST_ROOT = BASE / "gfx1010-test"
TEST_VENV = TEST_ROOT / "venv-gfx1010"
RUN_DIR = TEST_ROOT / ("run-bf16shim-" + time.strftime("%Y%m%d-%H%M%S"))
MODULE_NAME = "gfx1010_bf16.py"

CANDIDATE_VENVS = [
    BASE / "venv-rocm10",
    TEST_VENV,
    BASE / "igpu-test" / "venv-igpu",
]


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=bf16-shim done=%d "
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
    timeout semantics terminate only that child
    on expiry -- nothing else is ever signalled)."""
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
# Copied from int8-weight-path.py (item 4c), which
# carries mtp-sidecar-bench.py's fixed version.

def lm_loaded_models():
    """Fail-closed LM Studio gate check. Returns
    (status, detail): "loaded" / "clear" /
    "indeterminate". Connection-refused on the
    loopback port counts as "clear" (LM Studio not
    running); every other failure is
    "indeterminate" and callers MUST abort on it."""
    import errno
    import socket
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
                          60)
    body = (out or "").strip()
    if rc is None or not body or body.startswith("ERROR"):
        return [], ("unavailable (rc=%s): %s"
                    % (rc, body[:200] if body
                       else "no output"))
    return [ln.rstrip() for ln in body.splitlines()
            if ln.strip()], "ok"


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
    log("  conditional ship target (ONLY if all "
        "tests pass): <gfx1010 venv site-packages>"
        "\\%s" % MODULE_NAME)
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
            "item": "7",
            "status": "blocked",
            "verdict": ("not-run: RESULT_JSON serialise "
                        "error in parent")}))
    except Exception:
        print("RESULT_JSON status=blocked "
              "verdict=not-run: emit_result failed",
              flush=True)



# ---------------- the deliverable module ----------------
# This exact text is written by the child into the
# job run folder as gfx1010_bf16.py, imported from
# there for the tests, and copied into the venv's
# site-packages ONLY if every test passes.

MODULE_CODE = r"""
# gfx1010_bf16.py -- BF16 shim for the RX 5700 XT
# (gfx1010, RDNA1) on the TheRock ROCm nightly
# stack in the gfx1010 venv.
#
# Project library entry #2 for Cory's RX 5700 XT
# ROCm project (rolling queue item 7). Native BF16
# GEMM does not work on gfx1010 in this stack (the
# Dec 8, 2026 first-test probe recorded rocblas
# status 2 for the BF16 route), while FP16 GEMM on
# the same card is proven good. This module makes
# BF16 linear algebra work anyway, by routing:
#
#   BF16 inputs -> upconvert -> compute -> BF16 out
#
# UPCONVERSION POLICY (the heart of the module):
# BF16 has an 8-bit exponent (same range as FP32)
# and a 7-bit mantissa. FP16 has a 5-bit exponent
# and a 10-bit mantissa. A BF16 value therefore
# converts to FP16 LOSSLESSLY if and only if it
# lies inside FP16's representable range with
# FP16-normal precision:
#   - finite magnitude <= 65504 (FP16 max), AND
#   - zero, or magnitude >= 2^-14 (FP16's minimum
#     normal; below it FP16 goes subnormal and can
#     no longer hold BF16's 7 mantissa bits).
# Inf and NaN convert exactly and are treated as
# in-range. Routing is PER-TENSOR-PAIR (one route
# per matmul/linear call, decided by ALL of its
# input tensors): if every element of every input
# is in range, the call computes in FP16; if ANY
# element is out of range, the WHOLE call computes
# in FP32 (never clipped, never silently flushed).
# The FP32 route is exact for BF16 inputs (BF16 ->
# FP32 is always lossless). Every call updates the
# module stats: ops and ELEMENTS per path, so a
# caller can see exactly how much work took each
# route. get_stats() returns a copy.
#
# INTERCEPTION -- EXACT SCOPE:
#   enable() patches exactly two functions:
#     torch.matmul
#     torch.nn.functional.linear
#   torch.nn.Linear is covered because its forward
#   calls F.linear through the torch.nn.functional
#   module namespace at call time. A patched call
#   is routed through the shim ONLY when ALL of
#   these hold: every tensor input is dtype
#   bfloat16, is on a CUDA/HIP device, and that
#   device is the verified gfx1010 device (see
#   below). Everything else -- other dtypes, CPU
#   tensors, other devices, torch.matmul called
#   with an out= argument -- is passed to the
#   captured original function untouched.
#   Explicit wrappers bf16_matmul(a, b) and
#   bf16_linear(input, weight, bias=None) are
#   exported for code that prefers not to patch.
#
# WHAT IT DOES NOT INTERCEPT (limits, stated):
#   - The @ operator / Tensor.matmul /
#     Tensor.__matmul__: those dispatch through
#     the tensor type's C-level slot, not through
#     the torch.matmul module attribute, so they
#     are NOT reliably intercepted. Use
#     torch.matmul(...) or bf16_matmul(...).
#   - torch.mm, torch.bmm, torch.addmm,
#     torch.einsum, torch.nn.functional.bilinear,
#     scaled_dot_product_attention, and autograd
#     graph surgery of any kind: not patched.
#   - Batched matmul (3D+ tensors): the patched
#     torch.matmul passes batched BF16 calls
#     through to the original (the shim's route is
#     implemented and tested for 2D x 2D only);
#     bf16_matmul raises on non-2D inputs.
#   - Backward passes: the route is plain tensor
#     ops on detached compute dtypes; gradients
#     through a shimmed call are NOT a supported
#     or tested path. Inference is the target.
#   - Sparsity, quantization, and non-contiguous
#     exotic layouts beyond what the underlying
#     FP16/FP32 torch GEMM itself accepts.
#
# ENABLE/DISABLE REFCOUNT: enable() and
# disable() are refcounted. The first enable()
# patches; nested enable() calls and nested
# bf16_shim context managers only increment the
# count, and the originals are restored only
# when a matching disable() brings the count
# back to zero -- so an inner context manager's
# exit never disables the shim while an outer
# block is still active. disable() when never
# enabled is a no-op.
#
# DEVICE VERIFICATION: enable() (and the first
# explicit-wrapper call) scans torch.cuda devices
# for one whose name contains 5700 AND whose
# gcnArchName is gfx1010, records its index, and
# raises (fails closed) if there is none. The
# shim never touches any other device.
#
# Requires: torch from the gfx1010 venv.
import torch
import torch.nn.functional as _F

FP16_MAX = 65504.0
FP16_MIN_NORMAL = 2.0 ** -14

_ORIG_MATMUL = torch.matmul
_ORIG_LINEAR = _F.linear

_state = {
    "enabled": False,
    "refcount": 0,
    "device_index": None,
    "device_name": None,
    "orig_matmul": None,
    "orig_linear": None,
    "stats": None,
}


def _fresh_stats():
    return {"ops_fp16": 0, "ops_fp32": 0,
            "elements_fp16": 0, "elements_fp32": 0,
            "ops_passthrough": 0}


_state["stats"] = _fresh_stats()


def get_stats():
    return dict(_state["stats"])


def reset_stats():
    _state["stats"] = _fresh_stats()
    return get_stats()


def _find_gfx1010():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "gfx1010_bf16: torch.cuda is not "
            "available in this process")
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        arch = getattr(p, "gcnArchName", "") or ""
        if "5700" in p.name \
                and arch.split(":")[0] == "gfx1010":
            return i, p.name
    raise RuntimeError(
        "gfx1010_bf16: no CUDA device named 5700 "
        "with gcnArchName gfx1010; refusing to "
        "shim any other device")


def _verified_index():
    if _state["device_index"] is None:
        idx, name = _find_gfx1010()
        _state["device_index"] = idx
        _state["device_name"] = name
    return _state["device_index"]


def _device_index_of(t):
    idx = t.device.index
    if idx is None:
        idx = torch.cuda.current_device()
    return idx


def _is_target(t):
    return (isinstance(t, torch.Tensor)
            and t.dtype == torch.bfloat16
            and t.device.type == "cuda"
            and _device_index_of(t)
            == _verified_index())


def _needs_fp32(t):
    # True iff tensor t holds at least one finite
    # element FP16 cannot represent losslessly:
    # magnitude > 65504, or nonzero magnitude
    # below FP16's minimum normal 2^-14 (FP16
    # subnormal territory). Inf/NaN are exact in
    # FP16 and do not trigger the FP32 route.
    a = t.detach().to(torch.float32).abs()
    finite = torch.isfinite(a)
    bad = (finite & (a > FP16_MAX)) \
        | (finite & (a > 0) & (a < FP16_MIN_NORMAL))
    return bool(bad.any().item())


def _route(tensors):
    # One route per call, decided by ALL inputs.
    needs = False
    for t in tensors:
        if _needs_fp32(t):
            needs = True
            break
    elems = sum(int(t.numel()) for t in tensors)
    st = _state["stats"]
    if needs:
        st["ops_fp32"] += 1
        st["elements_fp32"] += elems
        return torch.float32, "fp32"
    st["ops_fp16"] += 1
    st["elements_fp16"] += elems
    return torch.float16, "fp16"


def bf16_matmul(a, b):
    # Explicit wrapper: BF16 2D x 2D matmul on the
    # verified gfx1010 device, via the FP16 route
    # when every element is in FP16 range, else
    # the FP32 route. Returns a BF16 tensor.
    if not _is_target(a) or not _is_target(b):
        raise TypeError(
            "bf16_matmul: both inputs must be "
            "bfloat16 tensors on the verified "
            "gfx1010 device")
    if a.dim() != 2 or b.dim() != 2:
        raise ValueError(
            "bf16_matmul: 2D x 2D only (batched "
            "matmul is out of the shim's scope)")
    dtype, _name = _route([a, b])
    out = _ORIG_MATMUL(a.to(dtype), b.to(dtype))
    return out.to(torch.bfloat16)


def bf16_linear(input, weight, bias=None):
    # Explicit wrapper: BF16 linear (input @
    # weight.T + bias) on the verified gfx1010
    # device, same routing policy as bf16_matmul.
    # The bias, when present, is classified with
    # the other inputs and added in the compute
    # dtype before the BF16 cast.
    if not _is_target(input) or not _is_target(weight):
        raise TypeError(
            "bf16_linear: input and weight must be "
            "bfloat16 tensors on the verified "
            "gfx1010 device")
    if input.dim() != 2 or weight.dim() != 2:
        raise ValueError(
            "bf16_linear: 2D input and weight only")
    tensors = [input, weight]
    if bias is not None:
        if not _is_target(bias):
            raise TypeError(
                "bf16_linear: bias must be bfloat16 "
                "on the verified gfx1010 device")
        tensors.append(bias)
    dtype, _name = _route(tensors)
    out = _ORIG_MATMUL(input.to(dtype),
                       weight.to(dtype).t())
    if bias is not None:
        out = out + bias.to(dtype)
    return out.to(torch.bfloat16)


def _patched_matmul(input, other, **kwargs):
    if "out" in kwargs and kwargs["out"] is not None:
        _state["stats"]["ops_passthrough"] += 1
        return _ORIG_MATMUL(input, other, **kwargs)
    if isinstance(input, torch.Tensor) \
            and isinstance(other, torch.Tensor) \
            and input.dim() == 2 and other.dim() == 2 \
            and _is_target(input) and _is_target(other):
        return bf16_matmul(input, other)
    _state["stats"]["ops_passthrough"] += 1
    return _ORIG_MATMUL(input, other, **kwargs)


def _patched_linear(input, weight, bias=None):
    if isinstance(input, torch.Tensor) \
            and isinstance(weight, torch.Tensor) \
            and input.dim() == 2 and weight.dim() == 2 \
            and _is_target(input) and _is_target(weight) \
            and (bias is None or _is_target(bias)):
        return bf16_linear(input, weight, bias)
    _state["stats"]["ops_passthrough"] += 1
    return _ORIG_LINEAR(input, weight, bias)


def enable():
    # Verify the device FIRST (fails closed if no
    # gfx1010), then patch torch.matmul and
    # torch.nn.functional.linear. Refcounted:
    # calling enable() while already enabled only
    # increments the refcount (the patch itself is
    # applied once, so enable() is idempotent in
    # effect); the originals are restored only
    # when disable() brings the count to zero.
    if _state["enabled"]:
        _state["refcount"] += 1
        return get_stats()
    _verified_index()
    _state["orig_matmul"] = torch.matmul
    _state["orig_linear"] = _F.linear
    torch.matmul = _patched_matmul
    _F.linear = _patched_linear
    _state["enabled"] = True
    _state["refcount"] = 1
    return get_stats()


def disable():
    # Decrement the refcount; restore the exact
    # functions enable() found ONLY when it
    # reaches zero. disable() when never enabled
    # is a no-op.
    if not _state["enabled"]:
        return get_stats()
    _state["refcount"] -= 1
    if _state["refcount"] > 0:
        return get_stats()
    _state["refcount"] = 0
    torch.matmul = _state["orig_matmul"]
    _F.linear = _state["orig_linear"]
    _state["orig_matmul"] = None
    _state["orig_linear"] = None
    _state["enabled"] = False
    return get_stats()


def is_enabled():
    return bool(_state["enabled"])


def device_info():
    idx = _verified_index()
    return {"index": idx,
            "name": _state["device_name"],
            "arch": "gfx1010"}


class bf16_shim:
    # Context manager: with bf16_shim(): ...
    # enables on entry, disables on exit. Safe to
    # nest: enable()/disable() are refcounted, so
    # an inner block's exit does not disable the
    # shim while an outer block is still active.
    def __enter__(self):
        enable()
        return self

    def __exit__(self, exc_type, exc, tb):
        disable()
        return False

"""


# ---------------- child script ----------------
# Everything GPU happens here, run by the venv's
# own python (its torch). Results JSON is flushed
# after every stage so a hard crash still leaves
# the earlier findings on disk.

CHILD_CODE = r'''
import hashlib
import importlib.util
import json
import math
import os
import site
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SEED = 20261209
SOFT_DEADLINE_S = 1500
T0 = time.time()
TOTAL_STEPS = 8

# ---- correctness tolerance, stated UP FRONT ----
# REL_RMS_TOL: a shimmed BF16 result's RMS error,
# relative to the CPU reference's RMS (reference
# computed in FP64 from the exact BF16 input
# values), must be <= 0.01 (1%), with cosine
# >= 0.999 as a secondary sanity gate. The number
# is NEVER adjusted to make a run pass; measured
# values are reported whatever they are.
# Justification, written BEFORE any measurement
# in this job: the shim computes in FP16 (or
# FP32 on the fallback route). Item 4f measured
# this stack's FP16 GEMM against an FP32
# reference at these shapes at ~2e-4 relative
# RMS -- the FP16 compute itself is nearly free
# of error at K=4096. The dominant new error is
# the final cast of the result to BF16: BF16 has
# 7 mantissa bits, so each output element carries
# up to 2^-8 (~0.39%) relative rounding, an RMS
# contribution of roughly 0.16% for uniformly
# distributed rounding. Expected total is thus
# ~0.2%, and 1% gives ~5x margin over the honest
# expectation while still being 5x tighter than
# item 4c's 5% INT8 bar (which had to absorb real
# quantization error; this route quantizes
# nothing in range). A result that cannot beat
# 1% is not the FP16 route working as proven.
REL_RMS_TOL = 0.01
COS_MIN = 0.999

# ---- bounded-input test design (honest scope) --
# The module's range policy routes a call to FP32
# if ANY element is nonzero and < 2^-14 (or
# > 65504). Plain randn inputs statistically
# guarantee such elements, so unbounded inputs
# would silently exercise ONLY the FP32 fallback
# and never test the FP16 route. The correctness
# shapes and timing inputs meant to exercise the
# FP16 route are therefore generated with
# deterministic seeds and clamped (signs
# preserved, zeros left zero) into the magnitude
# band [2^-13, 2^10] -- no sub-2^-14 elements BY
# CONSTRUCTION -- and stages 4 and 7 ASSERT from
# the module stats delta that the FP16 route was
# actually taken (an unexpected FP32 route FAILS
# the stage). Real-world inputs WITH sub-2^-14
# elements still route FP32 per the policy; that
# is the documented behavior, and stage 5's range
# test proves the FP32 route is taken when they
# occur.
FP16_SAFE_LO = 2.0 ** -13
FP16_SAFE_HI = 2.0 ** 10


def bound_to_fp16_band(torch, t):
    # Clamp magnitudes into [FP16_SAFE_LO,
    # FP16_SAFE_HI], preserving signs; zeros stay
    # zero (zero is exactly in FP16 range).
    a = t.abs()
    clamped = a.clamp(min=FP16_SAFE_LO,
                      max=FP16_SAFE_HI)
    return torch.where(a == 0, t,
                       torch.sign(t) * clamped)


CORRECT_SHAPES = [(320, 4096, 4096),
                  (576, 4096, 4096),
                  (1024, 4096, 4096),
                  (33, 257, 129),
                  (16, 128, 64)]
TIMING_MS = [320, 576, 1024]
TIMING_N = 4096
TIMING_K = 4096


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=bf16-shim done=%d "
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


def metrics_pass(met):
    return bool(met["finite"]
                and met["rel_rms_err"] is not None
                and met["rel_rms_err"] <= REL_RMS_TOL
                and met["cosine"] is not None
                and met["cosine"] >= COS_MIN)


def find_gfx1010(torch):
    # Device verification standard for this
    # project: a device counts ONLY when its name
    # contains 5700 AND its gcnArchName is gfx1010.
    # Indexes are never assumed.
    found = None
    devices = []
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        arch = getattr(p, "gcnArchName", None)
        devices.append({"index": i, "name": p.name,
                        "gcnArchName": arch})
        if "5700" in p.name and arch is not None \
                and arch.split(":")[0] == "gfx1010":
            found = i
    return found, devices


def time_linear_events(torch, fn, warmup_rounds=10,
                       calls_per_round=3, measures=11):
    # Same timing discipline as item 4c: warmup
    # 10 rounds of 3 calls, median of 11
    # measurements of 3 calls, CUDA events.
    for _ in range(warmup_rounds):
        for _ in range(calls_per_round):
            fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(measures):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(calls_per_round):
            fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) / calls_per_round)
    return median(times)


def main():
    env_dir = sys.argv[1]
    out_path = sys.argv[2]
    run_dir = Path(sys.argv[3])
    module_name = sys.argv[4]
    base_dir = Path(sys.argv[5])
    expect_root = Path(env_dir).resolve()
    log("bf16 shim child env_dir=%s" % env_dir)
    log("run dir: %s" % run_dir)
    state = {"env_dir": env_dir,
             "run_dir": str(run_dir),
             "tests": {}, "records_timing": []}

    def save():
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1)
        os.replace(tmp, out_path)

    save()

    import numpy as np
    state["numpy_version"] = np.__version__

    # ---------- stage 1: torch + device verify ---
    try:
        import torch
        import torch.nn.functional as F
    except Exception as e:
        state["fatal"] = "torch import failed: %r" % (e,)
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
    if not torch.cuda.is_available():
        state["fatal"] = "torch.cuda not available"
        save()
        log("FATAL: %s" % state["fatal"])
        return 21
    dev_idx, devices = find_gfx1010(torch)
    state["hip_devices"] = devices
    if dev_idx is None:
        state["fatal"] = ("no torch CUDA device named "
                          "5700 with gcnArchName "
                          "gfx1010; refusing to "
                          "measure any other card")
        save()
        log("FATAL: %s" % state["fatal"])
        return 21
    torch.cuda.set_device(dev_idx)
    dev = torch.device("cuda", dev_idx)
    state["device"] = {"index": dev_idx,
                       "name": devices[dev_idx]["name"],
                       "arch": "gfx1010",
                       "arch_confirmed": True}
    log("device verified by name + arch: index %d "
        "%s (gfx1010)" % (dev_idx,
                          devices[dev_idx]["name"]))
    save()
    progress(1, TOTAL_STEPS, "device-verified")

    # ---------- stage 2: baseline (no shim) ------
    # Evidence first: BF16 matmul + linear on the
    # gfx1010 device WITHOUT the shim. Expected
    # (Dec 8 probe): rocblas status 2 failure. If
    # it succeeds, that is recorded honestly and
    # no failure is claimed anywhere.
    baseline = {"attempted": True}
    g = torch.Generator(device="cpu")
    g.manual_seed(SEED + 501)
    a_cpu = torch.randn(64, 512, generator=g) \
        .to(torch.bfloat16)
    b_cpu = (torch.randn(512, 256, generator=g)
             * (1.0 / math.sqrt(512))).to(torch.bfloat16)
    w_cpu = (torch.randn(256, 512, generator=g)
             * (1.0 / math.sqrt(512))).to(torch.bfloat16)
    bias_cpu = torch.randn(256, generator=g) \
        .to(torch.bfloat16)
    a_g = a_cpu.to(dev)
    b_g = b_cpu.to(dev)
    w_g = w_cpu.to(dev)
    bias_g = bias_cpu.to(dev)
    try:
        out_mm = torch.matmul(a_g, b_g)
        torch.cuda.synchronize()
        out_lin = F.linear(a_g, w_g, bias_g)
        torch.cuda.synchronize()
        ref_mm = (a_cpu.double() @ b_cpu.double())
        got_mm = out_mm.cpu().double()
        d = (got_mm - ref_mm)
        rel = float(torch.sqrt(torch.mean(d * d))
                    / torch.sqrt(torch.mean(
                        ref_mm * ref_mm)))
        baseline["status"] = "succeeded-unshimmed"
        baseline["matmul_rel_rms_vs_fp64"] = rel
        baseline["detail"] = (
            "BF16 matmul AND linear ran WITHOUT the "
            "shim on this stack; no failure is "
            "claimed. The shim's verdict rests on "
            "its own correctness tests below.")
        log("  BASELINE: BF16 matmul+linear "
            "SUCCEEDED unshimmed (rel RMS %.6g); "
            "recorded honestly, no failure claimed"
            % rel)
    except Exception as e:
        baseline["status"] = "failed-unshimmed"
        baseline["error"] = "%r" % (e,)
        baseline["detail"] = (
            "BF16 matmul/linear on the gfx1010 "
            "device raised without the shim; the "
            "exception text above is the evidence "
            "(the Dec 8 probe recorded rocblas "
            "status 2 for this route).")
        log("  BASELINE: BF16 matmul/linear FAILED "
            "unshimmed: %r" % (e,))
        try:
            torch.cuda.synchronize()
        except Exception as e2:
            baseline["post_error_sync"] = "%r" % (e2,)
            log("  BASELINE: post-error synchronize "
                "also raised: %r" % (e2,))
    state["baseline_unshimmed"] = baseline
    save()

    # No-regression REFERENCE captures, shim still
    # disabled: FP16/FP32 matmul + FP16 linear on
    # the device. Stage 5 re-runs these with the
    # shim enabled and demands bitwise identity.
    g2 = torch.Generator(device="cpu")
    g2.manual_seed(SEED + 777)
    x16 = (torch.randn(128, 512, generator=g2)
           * 0.05).to(torch.float16)
    w16 = (torch.randn(512, 512, generator=g2)
           * 0.05).to(torch.float16)
    wl16 = (torch.randn(512, 512, generator=g2)
            * 0.05).to(torch.float16)
    bl16 = (torch.randn(512, generator=g2)
            * 0.05).to(torch.float16)
    x32 = (torch.randn(128, 512, generator=g2)
           * 0.05).to(torch.float32)
    w32 = (torch.randn(512, 512, generator=g2)
           * 0.05).to(torch.float32)
    ref_disabled = {
        "fp16_matmul": torch.matmul(
            x16.to(dev), w16.to(dev)).cpu(),
        "fp32_matmul": torch.matmul(
            x32.to(dev), w32.to(dev)).cpu(),
        "fp16_linear": F.linear(
            x16.to(dev), wl16.to(dev),
            bl16.to(dev)).cpu(),
    }
    torch.cuda.synchronize()
    state["noregression_ref_captured"] = True
    save()
    progress(2, TOTAL_STEPS, "baseline-done")

    # ---------- stage 3: import module + enable --
    module_path = run_dir / module_name
    if not module_path.is_file():
        state["fatal"] = "module file missing: %s" \
                         % module_path
        save()
        log("FATAL: module file missing")
        return 14
    state["module_file"] = {
        "path": str(module_path),
        "size": module_path.stat().st_size,
        "sha256": sha256_file(module_path)}
    log("module file: %s (%d bytes, sha256 %s)"
        % (module_path, state["module_file"]["size"],
           state["module_file"]["sha256"]))
    spec = importlib.util.spec_from_file_location(
        "gfx1010_bf16", str(module_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    try:
        mod.enable()
    except Exception as e:
        state["fatal"] = ("module enable() failed "
                          "(device verification): "
                          "%r" % (e,))
        save()
        log("FATAL: %s" % state["fatal"])
        return 21
    state["module_device"] = mod.device_info()
    log("module enabled; module verified device: %s"
        % (state["module_device"],))
    save()
    progress(3, TOTAL_STEPS, "shim-enabled")

    # ---------- stage 4: correctness (a) ---------
    corr = {"pass": False, "shapes": [],
            "tolerance": {
                "rel_rms_tol": REL_RMS_TOL,
                "cos_min": COS_MIN,
                "basis": ("stated up front in the "
                          "child source: FP16 "
                          "compute error ~2e-4 "
                          "(item 4f) + BF16 output "
                          "cast ~0.16% RMS; 1% gives "
                          "~5x margin, 5x tighter "
                          "than item 4c INT8 bar")}}
    corr_ok = True
    for (m, k, n) in CORRECT_SHAPES:
        if deadline_hit():
            corr["deadline"] = True
            corr_ok = False
            break
        gg = torch.Generator(device="cpu")
        gg.manual_seed(SEED + m * 3 + k + n)
        # Bounded inputs (see design note above):
        # every correctness shape here is an
        # FP16-route shape by construction.
        a_c = bound_to_fp16_band(
            torch, torch.randn(m, k, generator=gg))
        b_c = bound_to_fp16_band(
            torch, torch.randn(k, n, generator=gg)
            * (1.0 / math.sqrt(k)))
        w_c = bound_to_fp16_band(
            torch, torch.randn(n, k, generator=gg)
            * (1.0 / math.sqrt(k)))
        bias_c = bound_to_fp16_band(
            torch, torch.randn(n, generator=gg)
            * 0.1)
        a_b = a_c.to(torch.bfloat16)
        b_b = b_c.to(torch.bfloat16)
        w_b = w_c.to(torch.bfloat16)
        bias_b = bias_c.to(torch.bfloat16)
        # CPU reference in FP64 from the EXACT
        # BF16 input values (BF16 -> FP64 is
        # lossless), so the only error measured
        # is the shim route's own.
        ref_mm = (a_b.double() @ b_b.double()).numpy()
        ref_lin = (a_b.double() @ w_b.double().t()
                   + bias_b.double()).numpy()
        stats0 = mod.get_stats()
        got_mm = torch.matmul(a_b.to(dev),
                              b_b.to(dev)).cpu()
        got_lin = F.linear(a_b.to(dev), w_b.to(dev),
                           bias_b.to(dev)).cpu()
        torch.cuda.synchronize()
        stats1 = mod.get_stats()
        met_mm = err_metrics(
            np, got_mm.float().numpy(), ref_mm)
        met_lin = err_metrics(
            np, got_lin.float().numpy(), ref_lin)
        ok_mm = metrics_pass(met_mm)
        ok_lin = metrics_pass(met_lin)
        # Route assertion (F1): this shape is an
        # FP16-route shape by construction (bounded
        # inputs, no sub-2^-14 elements). Its two
        # shimmed calls (matmul + linear) MUST have
        # taken the FP16 route: FP16 ops +2, FP32
        # ops +0. An unexpected FP32 route FAILS
        # the stage; it is never silently passed.
        d16 = stats1["ops_fp16"] - stats0["ops_fp16"]
        d32 = stats1["ops_fp32"] - stats0["ops_fp32"]
        route_pass = bool(d16 == 2 and d32 == 0)
        entry = {"m": m, "k": k, "n": n,
                 "matmul": met_mm, "matmul_pass": ok_mm,
                 "linear": met_lin, "linear_pass": ok_lin,
                 "expected_route": "fp16",
                 "route_pass": route_pass,
                 "route": {
                     "ops_fp16_delta": d16,
                     "ops_fp32_delta": d32},
                 "out_dtype": str(got_mm.dtype)}
        corr["shapes"].append(entry)
        log("  correctness M=%d K=%d N=%d: matmul "
            "rel RMS %s cos %s -> %s; linear rel RMS "
            "%s cos %s -> %s"
            % (m, k, n, met_mm["rel_rms_err"],
               met_mm["cosine"],
               "PASS" if ok_mm else "FAIL",
               met_lin["rel_rms_err"],
               met_lin["cosine"],
               "PASS" if ok_lin else "FAIL"))
        if not route_pass:
            log("  correctness M=%d K=%d N=%d: ROUTE "
                "FAIL -- expected fp16 (ops_fp16 +2, "
                "ops_fp32 +0), got ops_fp16 +%d, "
                "ops_fp32 +%d"
                % (m, k, n, d16, d32))
        if not (ok_mm and ok_lin and route_pass):
            corr_ok = False
    corr["pass"] = bool(corr_ok
                        and len(corr["shapes"])
                        == len(CORRECT_SHAPES))
    state["tests"]["a_correctness"] = corr
    save()
    progress(4, TOTAL_STEPS, "correctness-done")

    # ---------- stage 5: range test (b) ----------
    # Deterministic small tensors carrying values
    # FP16 cannot hold: 1e5 / -1e5 (overflow) and
    # 1e-7 (FP16 subnormal territory), mixed with
    # ordinary values. The reference is FP64 from
    # the exact BF16 values. The shim MUST take
    # the FP32 route for this call (asserted from
    # the module stats delta), and an ordinary
    # in-range control call MUST take the FP16
    # route. Per-path element counts are reported.
    rng_t = {"pass": False}
    try:
        m_r, k_r, n_r = 8, 32, 8
        gr = torch.Generator(device="cpu")
        gr.manual_seed(SEED + 909)
        a_r = (torch.randn(m_r, k_r, generator=gr)
               * 0.01)
        b_r = (torch.randn(k_r, n_r, generator=gr)
               * 0.01)
        a_r[0, 0] = 1.0e5
        a_r[1, 0] = -1.0e5
        a_r[2, 0] = 1.0e-7
        a_r[3, 1] = 3.0e-7
        b_r[0, 0] = 1.0e-3
        b_r[0, 1] = 2.0e-3
        b_r[0, 2] = 1.0e3
        a_rb = a_r.to(torch.bfloat16)
        b_rb = b_r.to(torch.bfloat16)
        ref_r = (a_rb.double()
                 @ b_rb.double()).numpy()
        stats0 = mod.get_stats()
        got_r = torch.matmul(a_rb.to(dev),
                             b_rb.to(dev)).cpu()
        torch.cuda.synchronize()
        stats1 = mod.get_stats()
        met_r = err_metrics(
            np, got_r.float().numpy(), ref_r)
        d_fp32_ops = stats1["ops_fp32"] \
            - stats0["ops_fp32"]
        d_fp16_ops = stats1["ops_fp16"] \
            - stats0["ops_fp16"]
        d_fp32_elems = stats1["elements_fp32"] \
            - stats0["elements_fp32"]
        d_fp16_elems = stats1["elements_fp16"] \
            - stats0["elements_fp16"]
        # Control: ordinary in-range values only.
        # Seeded AND magnitude-bounded into the
        # FP16-safe band (same clamp as stage 4),
        # so the FP16-route assertion below is
        # deterministic -- unseeded unbounded
        # randn*0.05 would route FP32 ~87.5% of
        # the time by chance (sub-2^-14 elements).
        gc_ = torch.Generator(device="cpu")
        gc_.manual_seed(SEED + 910)
        a_cb = bound_to_fp16_band(
            torch, torch.randn(16, 64, generator=gc_)
            * 0.05).to(torch.bfloat16)
        b_cb = bound_to_fp16_band(
            torch, torch.randn(64, 16, generator=gc_)
            * 0.05).to(torch.bfloat16)
        stats2 = mod.get_stats()
        got_c = torch.matmul(a_cb.to(dev),
                             b_cb.to(dev)).cpu()
        torch.cuda.synchronize()
        stats3 = mod.get_stats()
        ref_c = (a_cb.double()
                 @ b_cb.double()).numpy()
        met_c = err_metrics(
            np, got_c.float().numpy(), ref_c)
        c_fp16_ops = stats3["ops_fp16"] \
            - stats2["ops_fp16"]
        c_fp32_ops = stats3["ops_fp32"] \
            - stats2["ops_fp32"]
        rng_t = {
            "metrics_range": met_r,
            "metrics_control": met_c,
            "range_route": {
                "ops_fp32_delta": d_fp32_ops,
                "ops_fp16_delta": d_fp16_ops,
                "elements_fp32_delta": d_fp32_elems,
                "elements_fp16_delta": d_fp16_elems},
            "control_route": {
                "ops_fp16_delta": c_fp16_ops,
                "ops_fp32_delta": c_fp32_ops},
            "expected_elements_range":
                int(a_rb.numel() + b_rb.numel())}
        rng_t["pass"] = bool(
            metrics_pass(met_r)
            and metrics_pass(met_c)
            and d_fp32_ops == 1 and d_fp16_ops == 0
            and d_fp32_elems
            == rng_t["expected_elements_range"]
            and d_fp16_elems == 0
            and c_fp16_ops == 1 and c_fp32_ops == 0)
        log("  range test: rel RMS %s (tol %.3f) "
            "-> metrics %s; range route fp32 ops "
            "+%d elems +%d (expected %d), fp16 ops "
            "+%d; control fp16 ops +%d -> %s"
            % (met_r["rel_rms_err"], REL_RMS_TOL,
               "PASS" if metrics_pass(met_r)
               else "FAIL",
               d_fp32_ops, d_fp32_elems,
               rng_t["expected_elements_range"],
               d_fp16_ops, c_fp16_ops,
               "PASS" if rng_t["pass"] else "FAIL"))
    except Exception as e:
        rng_t = {"pass": False, "error": "%r" % (e,)}
        log("  range test raised: %r" % (e,))
    state["tests"]["b_range"] = rng_t
    save()
    progress(5, TOTAL_STEPS, "range-test-done")

    # ---------- stage 6: no-regression (c) -------
    # Shim is ENABLED here. The same FP16/FP32
    # calls captured with the shim disabled must
    # come back bitwise identical -- the patches
    # may only reroute BF16-on-gfx1010 work.
    noreg = {"pass": False}
    try:
        got16 = torch.matmul(x16.to(dev),
                             w16.to(dev)).cpu()
        got32 = torch.matmul(x32.to(dev),
                             w32.to(dev)).cpu()
        gotl16 = F.linear(x16.to(dev), wl16.to(dev),
                          bl16.to(dev)).cpu()
        torch.cuda.synchronize()
        eq = {"fp16_matmul": bool(torch.equal(
                  got16, ref_disabled["fp16_matmul"])),
              "fp32_matmul": bool(torch.equal(
                  got32, ref_disabled["fp32_matmul"])),
              "fp16_linear": bool(torch.equal(
                  gotl16, ref_disabled["fp16_linear"]))}
        noreg = {"pass": bool(all(eq.values())),
                 "bitwise_equal": eq}
        log("  no-regression (bitwise, shim on vs "
            "off): %s -> %s"
            % (eq, "PASS" if noreg["pass"]
               else "FAIL"))
    except Exception as e:
        noreg = {"pass": False, "error": "%r" % (e,)}
        log("  no-regression raised: %r" % (e,))
    state["tests"]["c_no_regression"] = noreg
    save()
    progress(6, TOTAL_STEPS, "no-regression-done")

    # ---------- stage 7: timing ------------------
    timing = {"pass": False}
    records = []
    try:
        gg = torch.Generator(device="cpu")
        gg.manual_seed(SEED + 4242)
        # Bounded timing inputs (see design note):
        # the timed BF16 calls must measure the
        # FP16 route, so weight and inputs are
        # clamped into the FP16-safe band.
        w_bf = bound_to_fp16_band(
            torch, torch.randn(TIMING_N, TIMING_K,
                               generator=gg)
            * (1.0 / math.sqrt(TIMING_K))) \
            .to(torch.bfloat16).to(dev)
        w_16 = w_bf.to(torch.float16)
        # Timed BF16 calls per shape: warmup
        # 10 rounds x 3 + 11 measures x 3 = 63.
        expected_bf_calls = 63
        timing_route_ok = True
        for m in TIMING_MS:
            if deadline_hit():
                timing["deadline"] = True
                timing_route_ok = False
                break
            gx = torch.Generator(device="cpu")
            gx.manual_seed(SEED + 5000 + m)
            x_bf = bound_to_fp16_band(
                torch, torch.randn(m, TIMING_K,
                                   generator=gx)) \
                .to(torch.bfloat16).to(dev)
            x_16 = x_bf.to(torch.float16)
            tstats0 = mod.get_stats()
            ms_bf = time_linear_events(
                torch, lambda: F.linear(x_bf, w_bf))
            tstats1 = mod.get_stats()
            ms_16 = time_linear_events(
                torch, lambda: F.linear(x_16, w_16))
            td16 = tstats1["ops_fp16"] \
                - tstats0["ops_fp16"]
            td32 = tstats1["ops_fp32"] \
                - tstats0["ops_fp32"]
            route_pass = bool(
                td16 == expected_bf_calls and td32 == 0)
            if not route_pass:
                timing_route_ok = False
            ops = 2.0 * m * TIMING_N * TIMING_K
            rec = {"m": m, "n": TIMING_N, "k": TIMING_K,
                   "bf16_shim_ms": ms_bf,
                   "bf16_shim_route": "fp16",
                   "bf16_shim_route_pass": route_pass,
                   "route_stats_delta": {
                       "ops_fp16_delta": td16,
                       "ops_fp32_delta": td32,
                       "expected_ops_fp16_delta":
                           expected_bf_calls},
                   "bf16_shim_tflops":
                       ops / (ms_bf / 1e3) / 1e12,
                   "fp16_ms": ms_16,
                   "fp16_tflops":
                       ops / (ms_16 / 1e3) / 1e12,
                   "shim_overhead_ratio":
                       (ms_bf / ms_16)
                       if ms_16 > 0 else None}
            records.append(rec)
            log("  timing M=%d: shimmed BF16 linear "
                "%.3f ms (%.2f TF) vs FP16 %.3f ms "
                "(%.2f TF); overhead x%s"
                % (m, ms_bf, rec["bf16_shim_tflops"],
                   ms_16, rec["fp16_tflops"],
                   rec["shim_overhead_ratio"]))
        state["records_timing"] = records
        timing = {"pass": bool(
                      len(records) == len(TIMING_MS)
                      and timing_route_ok),
                  "route": "fp16",
                  "discipline": ("CUDA events, warmup "
                                 "10 rounds of 3 "
                                 "calls, median of 11 "
                                 "measurements of 3 "
                                 "calls; BF16 arm runs "
                                 "through the enabled "
                                 "shim via F.linear on "
                                 "inputs bounded into "
                                 "the FP16-safe band, "
                                 "and the route taken "
                                 "is asserted (stats "
                                 "delta) and recorded "
                                 "per record as the "
                                 "FP16 route; FP16 arm "
                                 "is the unpatched "
                                 "dtype path through "
                                 "the same F.linear")}
    except Exception as e:
        timing = {"pass": False, "error": "%r" % (e,)}
        log("  timing raised: %r" % (e,))
    state["tests"]["d_timing"] = timing
    save()
    progress(7, TOTAL_STEPS, "timing-done")

    # ---------- stage 8: ship + catalog + verdict -
    all_pass = bool(
        state["tests"]["a_correctness"]["pass"]
        and state["tests"]["b_range"]["pass"]
        and state["tests"]["c_no_regression"]["pass"]
        and state["tests"]["d_timing"]["pass"])
    ship = {"attempted": False, "shipped": False,
            "reason": None, "target": None}
    if not all_pass:
        failed = [name for name, t in
                  (("a_correctness",
                    state["tests"]["a_correctness"]),
                   ("b_range",
                    state["tests"]["b_range"]),
                   ("c_no_regression",
                    state["tests"]["c_no_regression"]),
                   ("d_timing",
                    state["tests"]["d_timing"]))
                  if not t.get("pass")]
        ship["reason"] = ("not all tests passed; "
                          "failed/not-run: %s"
                          % ", ".join(failed))
    else:
        ship["attempted"] = True
        try:
            sps = [p for p in site.getsitepackages()
                   if os.path.isdir(p)]
            root_s = str(expect_root)
            in_venv = []
            for p in sps:
                try:
                    if os.path.commonpath(
                            [root_s,
                             os.path.realpath(p)]) \
                            == root_s:
                        in_venv.append(p)
                except Exception:
                    pass
            target_dir = in_venv[0] if in_venv else None
            if target_dir is None:
                ship["reason"] = ("no site-packages "
                                  "directory inside "
                                  "the venv; not "
                                  "shipped")
            else:
                target = Path(target_dir) / module_name
                ship["target"] = str(target)
                src_bytes = module_path.read_bytes()
                src_hash = sha256_bytes(src_bytes)
                if target.is_file():
                    old_hash = sha256_file(target)
                    if old_hash == src_hash:
                        ship["shipped"] = True
                        ship["reason"] = (
                            "identical module already "
                            "present in site-packages")
                    else:
                        ship["reason"] = (
                            "site-packages already "
                            "holds a DIFFERENT %s; "
                            "never overwritten"
                            % module_name)
                else:
                    # Fail-closed re-verification,
                    # immediately before the write:
                    # the resolved target must lie
                    # inside the venv (item 4c
                    # safety fix).
                    try:
                        inside = os.path.commonpath(
                            [root_s,
                             str(target.resolve())]) \
                            == root_s
                    except Exception:
                        inside = False
                    if not inside:
                        ship["reason"] = (
                            "ship target %s is not "
                            "inside the venv; "
                            "not shipped" % target)
                    else:
                        target.write_bytes(src_bytes)
                        if sha256_file(target) \
                                == src_hash:
                            ship["shipped"] = True
                            ship["reason"] = (
                                "all tests passed; "
                                "module copied into "
                                "site-packages and "
                                "verified by SHA-256")
                        else:
                            ship["reason"] = (
                                "post-copy SHA-256 "
                                "mismatch; ship not "
                                "trusted")
        except Exception as e:
            ship["reason"] = "ship exception: %r" % (e,)
    state["ship"] = ship
    log("  ship: attempted=%s shipped=%s reason=%s "
        "target=%s" % (ship["attempted"],
                       ship["shipped"], ship["reason"],
                       ship["target"]))
    save()

    corr_shapes = state["tests"]["a_correctness"] \
        .get("shapes", [])
    rel_vals = [s["matmul"]["rel_rms_err"]
                for s in corr_shapes
                if s["matmul"]["rel_rms_err"]
                is not None]
    bf_tf = [r["bf16_shim_tflops"] for r in records]
    f16_tf = [r["fp16_tflops"] for r in records]
    # Catalog entry is built ONLY when every test
    # passed; on any failure it stays None so no
    # catalog data leaks out of a failed run.
    if all_pass:
        state["catalog_entry"] = {
            "entry": 2,
            "item": "7",
            "module": module_name,
            "module_sha256":
                state["module_file"]["sha256"],
            "kernel_path": ("torch-level BF16 shim: "
                            "BF16-on-gfx1010 torch.matmul "
                            "/ F.linear intercepted, "
                            "in-range tensors upconverted "
                            "BF16 -> FP16 (lossless), "
                            "FP16 GEMM, result cast to "
                            "BF16; any out-of-FP16-range "
                            "element routes the whole "
                            "call to FP32 compute"),
            "device": state["device"]["name"],
            "arch": "gfx1010",
            "shapes": {"correctness_mkn":
                           [list(s) for s in
                            CORRECT_SHAPES],
                       "timing_m": TIMING_MS,
                       "n": TIMING_N, "k": TIMING_K},
            "tolerance": {"rel_rms_tol": REL_RMS_TOL,
                          "cos_min": COS_MIN},
            "measured": {
                "baseline_unshimmed_status":
                    state["baseline_unshimmed"]
                    .get("status"),
                "matmul_rel_rms_max":
                    max(rel_vals) if rel_vals else None,
                "range_test": {
                    "rel_rms": rng_t.get(
                        "metrics_range", {}).get(
                        "rel_rms_err"),
                    "route": rng_t.get("range_route")},
                "bf16_shim_tflops_min":
                    min(bf_tf) if bf_tf else None,
                "bf16_shim_tflops_max":
                    max(bf_tf) if bf_tf else None,
                "fp16_tflops_min":
                    min(f16_tf) if f16_tf else None,
                "fp16_tflops_max":
                    max(f16_tf) if f16_tf else None,
                "timing_route": "fp16",
            "timing_records": records},
            "shipped_to_site_packages": ship["shipped"],
            "ship_target": ship["target"],
            "date": time.strftime("%Y-%m-%d"),
            "job_id": run_dir.name}
    else:
        state["catalog_entry"] = None
    base_status = state["baseline_unshimmed"] \
        .get("status")
    if all_pass and ship["shipped"]:
        state["verdict"] = (
            "PASS: gfx1010_bf16 shim built; "
            "unshimmed baseline recorded as %s; "
            "shimmed BF16 matmul+linear within the "
            "stated 1%% rel-RMS tolerance at all "
            "shapes (worst matmul rel RMS %s); "
            "range test took the FP32 route and "
            "stayed in tolerance; FP16/FP32 "
            "no-regression bitwise; shimmed BF16 "
            "%.2f-%.2f TF vs FP16 %.2f-%.2f TF at "
            "N=K=4096; module SHIPPED to "
            "site-packages (%s)"
            % (base_status,
               max(rel_vals) if rel_vals else None,
               min(bf_tf), max(bf_tf),
               min(f16_tf), max(f16_tf),
               ship["target"]))
    elif all_pass:
        state["verdict"] = (
            "TESTS PASS but module NOT shipped: %s. "
            "Module remains in the run folder: %s"
            % (ship["reason"], module_path))
    else:
        state["verdict"] = (
            "FAIL / incomplete: %s. Module NOT "
            "shipped; it remains in the run folder: "
            "%s" % (ship["reason"], module_path))
    save()
    progress(8, TOTAL_STEPS, "catalog-entry-done")
    log("RESULT: %s" % state["verdict"])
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
    log("=== BF16 SHIM: RX 5700 XT (gfx1010) -- "
        "item 7, library file #2 ===")
    log("  Native BF16 GEMM fails on this stack "
        "(Dec 8 probe: rocblas status 2); the shim "
        "routes BF16 through FP16 in range and FP32 "
        "out of range. Baseline is re-measured "
        "honestly in this job before the shim is "
        "enabled.")
    progress(0, TOTAL_STAGES, "start")

    # ---- stage 1: LM Studio gate (fail-closed) ----
    lm_status, lm_detail = lm_loaded_models()
    if lm_status != "clear":
        verdict = ("not-run: LM Studio gate: %s: %s"
                   % (lm_status, lm_detail))
        log("ABORT: %s" % verdict)
        emit_result({"item": "7",
                     "status": "aborted"
                     if lm_status == "loaded"
                     else "blocked",
                     "verdict": verdict,
                     "gpu_state_start": None,
                     "gpu_state_end": None})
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
        emit_result({"item": "7", "status": "blocked",
                     "verdict": verdict,
                     "gpu_state_start": GPU_STATE_START,
                     "gpu_state_end": gpu_end})
        return 0

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    module_path = RUN_DIR / MODULE_NAME
    module_path.write_text(MODULE_CODE, encoding="utf-8")
    log("  module written to run folder: %s (%d bytes)"
        % (module_path, module_path.stat().st_size))
    child_path = RUN_DIR / "bf16shim_child.py"
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    out_path = RUN_DIR / "bf16-shim-results.json"
    log("run dir: %s" % RUN_DIR)
    log("+ %s %s" % (venv_py, child_path))
    progress(3, TOTAL_STAGES, "child-launching")
    rc, child_out = run_capture(
        venv_py,
        [str(child_path), str(TEST_VENV),
         str(out_path), str(RUN_DIR), MODULE_NAME,
         str(BASE)],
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
        log("baseline (unshimmed): %s"
            % (state.get("baseline_unshimmed") or {})
               .get("status"))
        log("tests: %s"
            % {k: v.get("pass")
               for k, v in state.get("tests",
                                     {}).items()})
        for rec in state.get("records_timing", []):
            log("  timing M=%d: shimmed BF16 %.2f TF "
                "(%.3f ms) vs FP16 %.2f TF (%.3f ms)"
                % (rec["m"], rec["bf16_shim_tflops"],
                   rec["bf16_shim_ms"],
                   rec["fp16_tflops"], rec["fp16_ms"]))
        log("ship: %s" % state.get("ship"))
        if state.get("verdict"):
            log("verdict: %s" % state["verdict"])
        if state.get("fatal"):
            log("fatal: %s" % state["fatal"])
        log("results: %s" % out_path)
    verdict = (state or {}).get(
        "verdict",
        "not-run: child produced no verdict "
        "(exit %s)" % rc)
    status = "done"
    if (state or {}).get("fatal"):
        status = "blocked"
    elif not (state or {}).get("verdict", "") \
            .startswith("PASS"):
        status = "failed"
    summary = {"item": "7", "status": status,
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
        summary["baseline_unshimmed"] = state.get(
            "baseline_unshimmed")
        # Forward the catalog entry ONLY when the
        # child built one AND the child's verdict
        # is all-pass (all four tests passed); a
        # failed run's entry (None/absent) never
        # leaks into the parent summary.
        _cat = state.get("catalog_entry")
        _tests = state.get("tests") or {}
        _all_pass = bool(_tests) and all(
            bool(t.get("pass"))
            for t in _tests.values())
        if _cat is not None and _all_pass:
            summary["catalog_entry"] = _cat
    emit_result(summary)
    progress(8, TOTAL_STAGES, "done")
    log("=== BF16 SHIM DONE (status=%s) ===" % status)
    return 0 if rc == 0 else (rc or 13)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        try:
            emit_result({
                "item": "7", "status": "blocked",
                "verdict": ("not-run: parent crashed "
                            "before completion; see "
                            "traceback above"),
                "gpu_state_start": GPU_STATE_START,
                "gpu_state_end": None})
        except Exception:
            pass
        sys.exit(13)
