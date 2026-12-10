# int8-weight-path.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) rolling
# queue, item 4c -- INT8 WEIGHT PATH: OUR FIRST
# LIBRARY FILE, version 1.
#
# Why this exists: item 4 (int8-gemm-probe.py, Dec 9,
# 2026) proved rocBLAS rocblas_gemm_ex does EXACT
# INT8 GEMM on this card (R_8I in / R_32I out /
# R_32I compute, max abs diff 0 vs an int64 CPU
# reference) at 5.17-5.33 TOPS at N=K=4096,
# M=320..4096, while torch._int_mm is BROKEN on
# this stack (missing TensileLibrary_lazy_gfx1010
# .dat) and hipBLASLt is not used. Cory's order
# (Dec 9, 10:11): "we can write code to make that
# part of the ai work" -- so this job wraps the
# proven ctypes rocBLAS INT8 route in a small
# importable module and tests it as a library.
#
# THE DELIVERABLE MODULE (embedded below as
# MODULE_CODE, filename gfx1010_int8.py):
#   - INT8-quantized linear layer: weights
#     quantized per-channel (one scale per output
#     channel), activations quantized per-token
#     (one scale per row), rocblas_gemm_ex INT8 in /
#     INT32 out, dequantize to FP16 out.
#   - Device arch-verified: the module pins the HIP
#     device whose NAME contains "5700" AND whose
#     hipGetDeviceProperties bytes contain
#     "gfx1010" before any rocBLAS handle use, and
#     fails closed otherwise (same standard as
#     item 4). It NEVER uses torch._int_mm and
#     NEVER uses hipBLASLt.
#
# TESTS, all in this one job:
#   (a) Quantized linear layer vs a CPU FP32
#       reference, judged against the tolerance
#       stated UP FRONT in the child code
#       (REL_RMS_TOL, with its justification). The
#       measured error is reported whatever it is;
#       the tolerance is never tuned to pass.
#   (b) Timing: INT8 gemm (the module's raw route)
#       and end-to-end module forward vs the FP16
#       rocBLAS gemm_ex path at the LLM shapes
#       M=320..2048, N=K=4096, same timing
#       discipline as item 4 (HIP events, warmup
#       10 rounds of 3 calls, median of 11
#       measurements of 3 calls).
#   (c) End-to-end sanity: linear shapes parsed
#       from a REAL GGUF model file found on disk
#       (stdlib GGUF header/tensor-info parse;
#       shapes only) replayed through the module
#       with SYNTHETIC weights and activations --
#       the output says so honestly. No GGUF found
#       means test (c) is not-run and the module
#       does NOT ship.
#
# SHIP RULE: the module is copied into the gfx1010
# venv's site-packages ONLY if every test passes.
# Otherwise it stays in this job's run folder and
# the verdict says why. An existing site-packages
# file with DIFFERENT content is never overwritten
# (ship is skipped, with the reason recorded).
#
# The job also emits the library-catalog entry
# data (kernel/path, shapes, measured numbers,
# date, job/run id) as a RESULT_JSON block: this
# is entry #1 for the project library catalog.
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
# (label/done/total/value); no process killing
# (the only kill is this job's own child on its
# own timeout, standard subprocess semantics);
# no writes outside this job's run folder plus
# the conditional site-packages module ship;
# argv-form subprocess only, stdin DEVNULL for
# children; timeouts bounded well under the
# 7200 s Joe Link agent hard cap, with a soft
# deadline in the child; stdlib-only parent;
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
CHILD_TIMEOUT_S = 2400
START = time.time()
GPU_STATE_START = None

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
TEST_ROOT = BASE / "gfx1010-test"
TEST_VENV = TEST_ROOT / "venv-gfx1010"
RUN_DIR = TEST_ROOT / ("run-int8wp-" + time.strftime("%Y%m%d-%H%M%S"))
MODULE_NAME = "gfx1010_int8.py"

CANDIDATE_VENVS = [
    BASE / "venv-rocm10",
    TEST_VENV,
    BASE / "igpu-test" / "venv-igpu",
]


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=int8-weight-path done=%d "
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
    timeout. Kills only that child on timeout
    (subprocess.run semantics)."""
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
# Copied from fsr-gate1b-prereq-stage.py, which
# carries mtp-sidecar-bench.py's fixed version.

def lm_loaded_models():
    """Fail-closed LM Studio gate check. Returns
    (status, detail): "loaded" / "clear" /
    "indeterminate" -- see fsr-gate1b for the full
    rationale. Connection-refused on the loopback
    port counts as "clear" (LM Studio not running);
    every other failure is "indeterminate" and
    callers MUST abort on it."""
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
        "before any rocBLAS use and fails closed "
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
            "item": "4c",
            "status": "blocked",
            "verdict": ("not-run: RESULT_JSON serialise "
                        "error in parent")}))
    except Exception:
        print("RESULT_JSON status=blocked "
              "verdict=not-run: emit_result failed",
              flush=True)



# ---------------- the deliverable module ----------------
# This exact text is written by the child into the
# job run folder as gfx1010_int8.py, imported from
# there for the tests, and copied into the venv's
# site-packages ONLY if every test passes.

MODULE_CODE = r"""
# gfx1010_int8.py -- INT8 quantized linear for the
# RX 5700 XT (gfx1010, RDNA1) on the TheRock ROCm
# 10.1 nightly stack, via ctypes rocBLAS gemm_ex.
#
# Project library entry #1 for Cory's RX 5700 XT
# ROCm project (rolling queue item 4c). Built on
# the route item 4 proved on this exact card
# (int8-gemm-probe, Dec 9, 2026): rocblas_gemm_ex
# with R_8I inputs / R_32I output / R_32I compute
# is EXACT (max abs diff 0 vs an int64 reference)
# at 5.17-5.33 TOPS at N=K=4096, M=320..4096.
#
# torch._int_mm is NOT used (broken on this stack:
# missing TensileLibrary_lazy_gfx1010.dat) and
# hipBLASLt is NOT used. Only ctypes rocBLAS +
# HIP, plus numpy for host-side quantization.
#
# Interface:
#   ctx = Gfx1010Int8(venv_root)   # verifies the
#       device by name (contains 5700) AND arch
#       (hipGetDeviceProperties bytes contain
#       gfx1010) and fails closed otherwise,
#       before any rocBLAS handle is created.
#   lin = Int8Linear(ctx, weight_fp32)  # weight
#       [out_features, in_features]; quantized
#       per-channel (one scale per output row)
#       once, uploaded to the GPU once.
#   y = lin.forward(x_fp32)  # x [M, in_features];
#       activations quantized per-token (one scale
#       per row), INT8 gemm, INT32 out, dequantized
#       to FP16 [M, out_features].
#   raw = ctx.raw_int8_gemm(a_i8, b_i8)  # exact
#       INT8 x INT8 -> INT32, for verification.
#
# Requires: numpy, and the gfx1010 venv's own
# rocblas.dll / amdhip64 DLLs (discovered under
# the venv's site-packages; a DLL that resolves
# outside the venv is refused).
import ctypes
import glob
import os
import site as _site

import numpy as np

ROC_I8_R = 160
ROC_I32_R = 162
ROC_OP_N = 111
ROC_ALGO_STD = 0
HIPM_H2D = 1
HIPM_D2H = 2


def _discover(venv_root):
    roots = []
    try:
        roots += _site.getsitepackages()
    except Exception:
        pass
    if venv_root:
        roots.append(os.path.join(venv_root,
                                  "Lib", "site-packages"))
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
    for d in sorted(set(bin_dirs)):
        try:
            os.add_dll_directory(d)
        except Exception:
            pass
    return (roc_hits[0] if roc_hits else None,
            hip_hits[0] if hip_hits else None)


class _Hip:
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
            fn.argtypes = [ctypes.c_char_p,
                           ctypes.c_int, ctypes.c_int]
            self._name_fn = fn
        except Exception:
            self._name_fn = None
        self._props_fn = None
        try:
            fn = lib.hipGetDeviceProperties
            fn.restype = ctypes.c_int
            fn.argtypes = [ctypes.c_void_p,
                           ctypes.c_int]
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

    def arch_is_gfx1010(self, idx):
        if self._props_fn is None:
            return False
        raw = ctypes.create_string_buffer(8192)
        rc = self._props_fn(
            ctypes.cast(raw, ctypes.c_void_p), idx)
        return rc == 0 and b"gfx1010" in raw.raw

    def malloc(self, nbytes):
        p = ctypes.c_void_p()
        rc = self.lib.hipMalloc(
            ctypes.byref(p), ctypes.c_size_t(nbytes))
        if rc != 0 or not p.value:
            raise RuntimeError("hipMalloc rc=%d" % rc)
        return p

    def free(self, p):
        try:
            if p is not None:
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

    def sync(self):
        rc = self.lib.hipDeviceSynchronize()
        if rc != 0:
            raise RuntimeError(
                "hipDeviceSynchronize rc=%d" % rc)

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


class _Rocblas:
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
        self._alpha_i = ctypes.c_int32(1)
        self._beta_i = ctypes.c_int32(0)
        self._pai = ctypes.cast(
            ctypes.byref(self._alpha_i), VP)
        self._pbi = ctypes.cast(
            ctypes.byref(self._beta_i), VP)

    def gemm_ex_i8(self, m, n, k, a_ptr, b_ptr,
                   c_ptr):
        # INT8 GEMM: R_8I x R_8I -> R_32I, compute
        # R_32I, alpha=1 beta=0 (int32 storage).
        # Column-major, no transposes: lda=m, ldb=k,
        # ldc=m. Callers pass column-major bytes:
        # A is [M,K], B is [K,N], C is [M,N].
        VP = ctypes.c_void_p
        return self.lib.rocblas_gemm_ex(
            self.handle, ROC_OP_N, ROC_OP_N, m, n, k,
            self._pai, VP(a_ptr), ROC_I8_R, m,
            VP(b_ptr), ROC_I8_R, k, self._pbi,
            VP(c_ptr), ROC_I32_R, m,
            VP(c_ptr), ROC_I32_R, m,
            ROC_I32_R, ROC_ALGO_STD, 0, 0)

    def close(self):
        try:
            self.lib.rocblas_destroy_handle(
                self.handle)
        except Exception:
            pass


def quantize_weights_per_channel(w_fp32):
    # w_fp32: [N, K] float32 (out x in). One scale
    # per output channel (row). Returns (int8 [N,K]
    # C-contiguous, scales float32 [N]).
    w = np.ascontiguousarray(
        w_fp32, dtype=np.float32)
    amax = np.max(np.abs(w), axis=1)
    scales = np.where(amax > 0, amax / 127.0,
                      1.0).astype(np.float32)
    q = np.round(w / scales[:, None])
    q = np.clip(q, -127, 127).astype(np.int8)
    return np.ascontiguousarray(q), scales


def quantize_activations_per_token(x_fp32):
    # x_fp32: [M, K] float32. One scale per token
    # (row). Returns (int8 [M,K] C-contiguous,
    # scales float32 [M]).
    x = np.ascontiguousarray(
        x_fp32, dtype=np.float32)
    amax = np.max(np.abs(x), axis=1)
    scales = np.where(amax > 0, amax / 127.0,
                      1.0).astype(np.float32)
    q = np.round(x / scales[:, None])
    q = np.clip(q, -127, 127).astype(np.int8)
    return np.ascontiguousarray(q), scales


class Gfx1010Int8:
    # Verified context: DLL discovery under the
    # venv, HIP device pinned by name (5700) AND
    # arch (gfx1010) BEFORE the rocBLAS handle
    # exists. Any failure raises; there is no
    # fallback device.

    def __init__(self, venv_root):
        self.venv_root = str(venv_root)
        roc, hip_dll = _discover(self.venv_root)
        if not roc or not hip_dll:
            raise RuntimeError(
                "rocblas.dll / amdhip64 not found "
                "under the gfx1010 venv site-packages")
        root = os.path.realpath(self.venv_root)

        def under(p):
            try:
                return os.path.commonpath(
                    [root, os.path.realpath(p)]) == root
            except Exception:
                return False

        if not under(roc) or not under(hip_dll):
            raise RuntimeError(
                "a stack DLL resolved outside the "
                "venv: rocblas=%s hip=%s"
                % (roc, hip_dll))
        tl = os.path.join(os.path.dirname(roc),
                          "rocblas", "library")
        if os.path.isdir(tl):
            os.environ.setdefault(
                "ROCBLAS_TENSILE_LIBPATH", tl)
        self.rocblas_path = roc
        self.hip_path = hip_dll
        self.hip = _Hip(hip_dll)
        rc = self.hip.lib.hipInit(0)
        if rc != 0:
            raise RuntimeError("hipInit rc=%d" % rc)
        cnt = ctypes.c_int(0)
        rc = self.hip.lib.hipGetDeviceCount(
            ctypes.byref(cnt))
        if rc != 0 or cnt.value < 1:
            raise RuntimeError(
                "hipGetDeviceCount rc=%d" % rc)
        self.device_index = None
        self.device_name = None
        self.devices = []
        for i in range(cnt.value):
            nm = self.hip.device_name(i)
            self.devices.append(
                {"index": i, "name": nm})
            if nm and "5700" in nm:
                self.device_index = i
                self.device_name = nm
        if self.device_index is None:
            raise RuntimeError(
                "no HIP device named 5700; refusing "
                "to use any other card")
        if not self.hip.arch_is_gfx1010(
                self.device_index):
            raise RuntimeError(
                "pinned device arch not confirmed "
                "as gfx1010; refusing to run")
        rc = self.hip.lib.hipSetDevice(
            self.device_index)
        if rc != 0:
            raise RuntimeError(
                "hipSetDevice rc=%d" % rc)
        self.rb = _Rocblas(roc)

    def raw_int8_gemm(self, a_i8, b_i8):
        # a_i8: [M,K] int8, b_i8: [K,N] int8 (both
        # row-major numpy). Returns int32 [M,N].
        # Column-major bytes of a matrix X are
        # ascontiguousarray(X.T).tobytes().
        a = np.ascontiguousarray(a_i8, dtype=np.int8)
        b = np.ascontiguousarray(b_i8, dtype=np.int8)
        m, k = a.shape
        k2, n = b.shape
        if k != k2:
            raise ValueError("inner dims differ")
        da = self.hip.malloc(m * k)
        db = self.hip.malloc(k * n)
        dc = self.hip.malloc(m * n * 4)
        try:
            self.hip.h2d(
                da, np.ascontiguousarray(a.T).tobytes())
            self.hip.h2d(
                db, np.ascontiguousarray(b.T).tobytes())
            rc = self.rb.gemm_ex_i8(
                m, n, k, da.value, db.value, dc.value)
            if rc != 0:
                raise RuntimeError(
                    "rocblas_gemm_ex i8 rc=%d" % rc)
            self.hip.sync()
            raw = self.hip.d2h(dc, m * n * 4)
        finally:
            self.hip.free(da)
            self.hip.free(db)
            self.hip.free(dc)
        return np.frombuffer(
            raw, dtype=np.int32).reshape(
            (m, n), order="F").copy()


class Int8Linear:
    # INT8-quantized linear: y = x @ W.T, with W
    # [out_features, in_features]. Weights are
    # quantized per-channel and uploaded once;
    # activations are quantized per-token on each
    # forward; output is dequantized FP16.

    def __init__(self, ctx, weight_fp32):
        self.ctx = ctx
        w = np.ascontiguousarray(
            weight_fp32, dtype=np.float32)
        if w.ndim != 2:
            raise ValueError("weight must be 2D")
        self.out_features, self.in_features = w.shape
        self.weight_i8, self.weight_scales = \
            quantize_weights_per_channel(w)
        # GEMM B operand is W.T, shape [K, N]; its
        # column-major bytes are exactly the
        # row-major bytes of W itself ([N, K]).
        self._b_bytes = self.weight_i8.tobytes()
        self._db = ctx.hip.malloc(len(self._b_bytes))
        ctx.hip.h2d(self._db, self._b_bytes)

    def forward(self, x_fp32):
        ctx = self.ctx
        x = np.ascontiguousarray(
            x_fp32, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != \
                self.in_features:
            raise ValueError(
                "x must be [M, %d]" % self.in_features)
        m = x.shape[0]
        n = self.out_features
        k = self.in_features
        qx, xs = quantize_activations_per_token(x)
        da = ctx.hip.malloc(m * k)
        dc = ctx.hip.malloc(m * n * 4)
        try:
            ctx.hip.h2d(
                da, np.ascontiguousarray(qx.T).tobytes())
            rc = ctx.rb.gemm_ex_i8(
                m, n, k, da.value, self._db.value,
                dc.value)
            if rc != 0:
                raise RuntimeError(
                    "rocblas_gemm_ex i8 rc=%d" % rc)
            ctx.hip.sync()
            raw = ctx.hip.d2h(dc, m * n * 4)
        finally:
            ctx.hip.free(da)
            ctx.hip.free(dc)
        out32 = np.frombuffer(
            raw, dtype=np.int32).reshape(
            (m, n), order="F").astype(np.float32)
        y = out32 * (xs[:, None]
                     * self.weight_scales[None, :])
        return y.astype(np.float16)

    def close(self):
        if self._db is not None:
            self.ctx.hip.free(self._db)
            self._db = None

"""


# ---------------- child script ----------------
# Everything GPU happens here, run by the venv's
# own python. Results JSON is flushed after every
# stage so a hard crash still leaves the earlier
# findings on disk.

CHILD_CODE = r'''
import ctypes
import hashlib
import json
import math
import os
import site
import struct
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROC_F16_R = 150
ROC_F32_R = 151
ROC_OP_N = 111
ROC_ALGO_STD = 0

SEED = 20261209
SOFT_DEADLINE_S = 1500
T0 = time.time()

# ---- test (a) tolerance, stated UP FRONT ----
# REL_RMS_TOL: the quantized linear's output RMS
# error, relative to the FP32 reference's RMS,
# must be <= 0.05 (5%). Justification: symmetric
# INT8 quantization with per-channel weight scales
# and per-token activation scales has a well-known
# error scale -- each quantized value carries at
# most half a quantization step of error, and for
# Gaussian-distributed weights/activations at
# K >= 512 the accumulated relative RMS error of
# the dot product lands around 1-3%. 5% is a
# conservative bound for NORMAL INT8 quantization
# error at these shapes, chosen before any
# measurement in this job; the measured value is
# reported either way and this constant is never
# adjusted to make a run pass.
REL_RMS_TOL = 0.05

EXACT_SHAPES = [(256, 256, 256), (320, 4096, 4096)]
TEST_A_SHAPE = (64, 1024, 512)  # (M, K, N)
SWEEP_MS = [320, 576, 1024, 2048]
SWEEP_N = 4096
SWEEP_K = 4096
E2E_MS = [320, 2048]
GGUF_MAX_SHAPES = 6
GGUF_MAX_ELEMS = 200 * 1000 * 1000
GGUF_TOKENS = 64


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=int8-weight-path done=%d "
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


def provenance(dll_path):
    name = os.path.basename(dll_path)
    inst_hash = sha256_file(dll_path)
    loaded = loaded_dll_path(name)
    info = {"name": name, "installed": dll_path,
            "installed_sha256": inst_hash,
            "installed_size": os.path.getsize(dll_path),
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


class RocblasF16:
    # FP16 comparison path for test (b): the same
    # rocblas_gemm_ex route gfx1010-first-test.py
    # proved (f16_r=150 in/out, f32 compute, float
    # alpha/beta). Its own handle, created only
    # after the module context has pinned and
    # verified the gfx1010 device.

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
                "rocblas_create_handle (f16) rc=%d" % rc)
        self._alpha = ctypes.c_float(1.0)
        self._beta = ctypes.c_float(0.0)
        self._pa = ctypes.cast(
            ctypes.byref(self._alpha), VP)
        self._pb = ctypes.cast(
            ctypes.byref(self._beta), VP)

    def gemm_ex_f16(self, m, n, k, a_ptr, b_ptr,
                    c_ptr):
        VP = ctypes.c_void_p
        return self.lib.rocblas_gemm_ex(
            self.handle, ROC_OP_N, ROC_OP_N, m, n, k,
            self._pa, VP(a_ptr), ROC_F16_R, m,
            VP(b_ptr), ROC_F16_R, k, self._pb,
            VP(c_ptr), ROC_F16_R, m,
            VP(c_ptr), ROC_F16_R, m,
            ROC_F32_R, ROC_ALGO_STD, 0, 0)

    def close(self):
        try:
            self.lib.rocblas_destroy_handle(
                self.handle)
        except Exception:
            pass


# ---------------- GGUF shape extraction ----------------
# Minimal stdlib GGUF reader: header, metadata KV
# (skipped by type), tensor infos. Only shapes are
# read; no tensor data is touched. GGUF tensor
# dims are ggml-ordered: dims[0] is the innermost
# dimension, which for a linear weight is the
# input size (K); dims[1] is the output size (N).

GGUF_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4,
                     5: 4, 6: 4, 7: 1, 10: 8, 11: 8,
                     12: 8}


class _Reader:
    def __init__(self, f):
        self.f = f

    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError("short read in GGUF")
        return b

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def string(self):
        n = self.u64()
        if n > 16 * 1024 * 1024:
            raise ValueError("GGUF string too long")
        return self.read(n).decode("utf-8", "replace")

    def skip_value(self, vtype):
        if vtype in GGUF_SCALAR_SIZES:
            self.read(GGUF_SCALAR_SIZES[vtype])
        elif vtype == 8:  # string
            self.string()
        elif vtype == 9:  # array
            etype = self.u32()
            count = self.u64()
            if count > 100 * 1000 * 1000:
                raise ValueError("GGUF array too long")
            if etype == 8:
                for _ in range(count):
                    self.string()
            elif etype in GGUF_SCALAR_SIZES:
                self.read(GGUF_SCALAR_SIZES[etype]
                          * count)
            else:
                raise ValueError(
                    "GGUF array elem type %d" % etype)
        else:
            raise ValueError(
                "GGUF value type %d" % vtype)


def parse_gguf_linear_shapes(path):
    """Returns (info, shapes) where shapes is a
    list of {"tensor", "in_features", "out_features"}
    for 2D tensors with both dims >= 256."""
    info = {"path": str(path),
            "size": os.path.getsize(str(path))}
    shapes = []
    with open(str(path), "rb") as f:
        r = _Reader(f)
        magic = r.read(4)
        if magic != b"GGUF":
            raise ValueError("not a GGUF file")
        version = r.u32()
        info["gguf_version"] = version
        if version >= 3:
            tensor_count = r.u64()
            kv_count = r.u64()
        else:
            tensor_count = r.u32()
            kv_count = r.u32()
        info["tensor_count"] = tensor_count
        info["metadata_kv_count"] = kv_count
        if tensor_count > 1000000 or kv_count > 100000:
            raise ValueError("GGUF counts implausible")
        arch = None
        for _ in range(kv_count):
            key = r.string()
            vtype = r.u32()
            if key == "general.architecture" \
                    and vtype == 8:
                arch = r.string()
            else:
                r.skip_value(vtype)
        info["architecture"] = arch
        seen = set()
        for _ in range(tensor_count):
            name = r.string()
            nd = r.u32()
            dims = [r.u64() for _ in range(nd)]
            _ttype = r.u32()
            _offset = r.u64()
            if nd == 2 and dims[0] >= 256 \
                    and dims[1] >= 256:
                key = (int(dims[0]), int(dims[1]))
                if key not in seen:
                    seen.add(key)
                    shapes.append({
                        "tensor": name,
                        "in_features": int(dims[0]),
                        "out_features": int(dims[1])})
    return info, shapes


def find_gguf(base_dir, test_root):
    """Bounded search for a real GGUF model file.
    Locations: the HuggingFace hub cache under the
    user profile, and shallow walks of the project
    tree. Prefers a Qwen3.5-4B file (the small
    same-vocab model the queue state records on
    disk), else the smallest candidate."""
    searched = []
    candidates = []
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    searched.append(str(hub))
    if hub.is_dir():
        try:
            for p in hub.glob(
                    "models--*/snapshots/*/*.gguf"):
                if p.is_file():
                    candidates.append(p)
        except Exception as e:
            log("  GGUF hub glob failed: %r" % (e,))
    for root in (base_dir, test_root):
        searched.append(str(root))
        if not root.is_dir():
            continue
        seen_files = 0
        for dirpath, dirnames, filenames in os.walk(
                str(root)):
            rel = Path(dirpath).relative_to(root)
            if len(rel.parts) >= 3:
                dirnames[:] = []
            dirnames.sort()
            for fn in sorted(filenames):
                seen_files += 1
                if seen_files > 20000:
                    break
                if fn.lower().endswith(".gguf"):
                    candidates.append(
                        Path(dirpath) / fn)
            if seen_files > 20000:
                break
    uniq = {}
    for p in candidates:
        try:
            uniq[str(p.resolve())] = p
        except Exception:
            uniq[str(p)] = p
    candidates = list(uniq.values())
    log("  GGUF search: %d candidate(s) in %s"
        % (len(candidates), searched))
    if not candidates:
        return None, searched
    sized = []
    for p in candidates:
        try:
            sized.append((p.stat().st_size, p))
        except Exception:
            pass
    if not sized:
        return None, searched
    preferred = [s for s in sized
                 if "Qwen3.5-4B" in s[1].name]
    pool = preferred if preferred else sized
    pool.sort(key=lambda s: s[0])
    return pool[0][1], searched


def main():
    env_dir = sys.argv[1]
    out_path = sys.argv[2]
    run_dir = Path(sys.argv[3])
    module_name = sys.argv[4]
    base_dir = Path(sys.argv[5])
    expect_root = Path(env_dir).resolve()
    log("int8 weight path child env_dir=%s" % env_dir)
    log("run dir: %s" % run_dir)
    state = {"env_dir": env_dir,
             "run_dir": str(run_dir),
             "records_int8": [], "records_fp16": [],
             "records_e2e": [], "tests": {},
             "provenance": {}}

    def save():
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1)
        os.replace(tmp, out_path)

    save()

    import numpy as np
    state["numpy_version"] = np.__version__

    # torch versions (evidence only; the module
    # itself never touches torch)
    try:
        import torch as _t
        state["torch_version"] = _t.__version__
        try:
            state["hip_version"] = _t.version.hip
        except Exception:
            state["hip_version"] = None
        tfile = Path(_t.__file__).resolve()
        try:
            tfile.relative_to(expect_root)
            state["torch_under_venv"] = True
        except ValueError:
            state["torch_under_venv"] = False
        log("torch %s hip %s (under venv: %s)"
            % (state["torch_version"],
               state["hip_version"],
               state["torch_under_venv"]))
    except Exception as e:
        state["torch_version"] = None
        log("torch unavailable in venv: %r" % (e,))
    save()

    # ---------- stage 1: module import + identity --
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
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "gfx1010_int8", str(module_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    try:
        ctx = mod.Gfx1010Int8(str(expect_root))
    except Exception as e:
        state["fatal"] = ("module device verification "
                          "failed: %r" % (e,))
        save()
        log("FATAL: %s" % state["fatal"])
        return 21
    state["device"] = {"index": ctx.device_index,
                       "name": ctx.device_name,
                       "arch": "gfx1010",
                       "arch_confirmed": True,
                       "hip_devices": ctx.devices}
    state["dlls"] = {"rocblas": ctx.rocblas_path,
                     "hip": ctx.hip_path}
    log("module pinned HIP device %d: %s (arch "
        "gfx1010 confirmed by the module gate)"
        % (ctx.device_index, ctx.device_name))
    for key, pth in (("rocblas.dll", ctx.rocblas_path),
                     ("amdhip64", ctx.hip_path)):
        info, ok = provenance(pth)
        state["provenance"][key] = info
        log("  provenance %s: ok=%s loaded=%s"
            % (key, ok, info.get("loaded")))
        if not ok:
            state["fatal"] = "%s provenance failed" % key
            save()
            return 14
    save()
    progress(1, 8, "pinned-gfx1010-module-imported")

    # ---------- stage 2: exact INT8 gate ----------
    # The module raw route must reproduce item 4's
    # exactness: small-range integer inputs, exact
    # int64 CPU reference, max abs diff must be 0.
    exact = {}
    exact_ok = True
    for (m, n, k) in EXACT_SHAPES:
        rng = np.random.default_rng(SEED + m + k)
        a = rng.integers(-8, 8, size=(m, k),
                         dtype=np.int8)
        b = rng.integers(-8, 8, size=(k, n),
                         dtype=np.int8)
        ref = a.astype(np.int64) @ b.astype(np.int64)
        got = ctx.raw_int8_gemm(a, b).astype(np.int64)
        md = int(np.max(np.abs(got - ref)))
        exact["%dx%dx%d" % (m, n, k)] = {
            "status": "exact" if md == 0 else "wrong",
            "max_abs_diff": md}
        log("  module raw int8 %dx%dx%d: %s "
            "(max abs diff %d)" % (m, n, k,
                                   exact["%dx%dx%d"
                                         % (m, n, k)]
                                   ["status"], md))
        if md != 0:
            exact_ok = False
            break
    state["tests"]["exact_int8_gate"] = {
        "pass": exact_ok, "shapes": exact}
    save()
    progress(2, 8, "exact-gate-done")
    if not exact_ok:
        state["verdict"] = (
            "FAIL: module raw INT8 route is not exact "
            "vs the int64 reference; module NOT "
            "shipped. Details in tests.exact_int8_gate.")
        save()
        log("RESULT: %s" % state["verdict"])
        return 0

    # ---------- stage 3: test (a) -----------------
    m_a, k_a, n_a = TEST_A_SHAPE
    rng = np.random.default_rng(SEED + 101)
    w_a = (rng.standard_normal((n_a, k_a))
           * (1.0 / math.sqrt(k_a))).astype(np.float32)
    x_a = rng.standard_normal((m_a, k_a)) \
        .astype(np.float32)
    ref_a = (x_a.astype(np.float64)
             @ w_a.astype(np.float64).T)
    lin_a = mod.Int8Linear(ctx, w_a)
    got_a = lin_a.forward(x_a).astype(np.float32)
    met_a = err_metrics(np, got_a, ref_a)
    pass_a = bool(met_a["finite"]
                  and met_a["rel_rms_err"] is not None
                  and met_a["rel_rms_err"] <= REL_RMS_TOL)
    state["tests"]["a_quantized_linear"] = {
        "pass": pass_a,
        "shape": {"m": m_a, "k": k_a, "n": n_a},
        "tolerance": {
            "rel_rms_tol": REL_RMS_TOL,
            "basis": ("stated up front in the child "
                      "source: normal INT8 "
                      "quantization error for "
                      "per-channel weights + per-token "
                      "activations at K>=512 is ~1-3% "
                      "relative RMS; 5% is the "
                      "conservative bound, never "
                      "tuned to pass")},
        "metrics": met_a}
    log("  test (a) M=%d K=%d N=%d: rel RMS err %s "
        "(tol %.3f), max abs err %.4f, cosine %s -> "
        "%s" % (m_a, k_a, n_a, met_a["rel_rms_err"],
                REL_RMS_TOL, met_a["max_abs_err"],
                met_a["cosine"],
                "PASS" if pass_a else "FAIL"))
    lin_a.close()
    save()
    progress(3, 8, "test-a-done")

    # ---------- stage 4: test (b) timing ----------
    hip = ctx.hip
    rb16 = RocblasF16(ctx.rocblas_path)
    info, ok = provenance(ctx.rocblas_path)
    if not ok:
        state["fatal"] = "rocblas provenance (f16) failed"
        save()
        return 14
    sweep_done = True
    for m in SWEEP_MS:
        if deadline_hit():
            log("  test (b) stopped: soft deadline")
            sweep_done = False
            break
        # INT8: preallocated buffers on the module's
        # verified route (weights pre-quantized --
        # they are static in inference).
        rng = np.random.default_rng(SEED + m)
        a_i8 = rng.integers(-8, 8, size=(m, SWEEP_K),
                            dtype=np.int8)
        b_i8 = rng.integers(-8, 8, size=(SWEEP_K,
                                         SWEEP_N),
                            dtype=np.int8)
        da = hip.malloc(m * SWEEP_K)
        db = hip.malloc(SWEEP_K * SWEEP_N)
        dc = hip.malloc(m * SWEEP_N * 4)
        try:
            hip.h2d(da, np.ascontiguousarray(
                a_i8.T).tobytes())
            hip.h2d(db, np.ascontiguousarray(
                b_i8.T).tobytes())
            del a_i8, b_i8

            def call_i8():
                rc = ctx.rb.gemm_ex_i8(
                    m, SWEEP_N, SWEEP_K, da.value,
                    db.value, dc.value)
                if rc != 0:
                    raise RuntimeError(
                        "gemm_ex_i8 rc=%d" % rc)

            for _ in range(10):
                for _ in range(3):
                    call_i8()
            hip.sync()
            times = [hip.time_calls(call_i8, 3)
                     for _ in range(11)]
            med_i8 = median(times)
        finally:
            hip.free(da)
            hip.free(db)
            hip.free(dc)
        ops = 2.0 * m * SWEEP_N * SWEEP_K
        tops = ops / (med_i8 / 1e3) / 1e12
        state["records_int8"].append(
            {"m": m, "n": SWEEP_N, "k": SWEEP_K,
             "median_ms": med_i8, "tops": tops})
        log("  int8 gemm M=%d: %.2f TOPS (median "
            "%.3f ms)" % (m, tops, med_i8))
        # FP16: same shapes, same discipline.
        a_f = (rng.standard_normal((m, SWEEP_K))
               * 0.05).astype(np.float32)
        b_f = (rng.standard_normal((SWEEP_K, SWEEP_N))
               * 0.05).astype(np.float32)
        da = hip.malloc(m * SWEEP_K * 2)
        db = hip.malloc(SWEEP_K * SWEEP_N * 2)
        dc = hip.malloc(m * SWEEP_N * 2)
        try:
            hip.h2d(da, np.ascontiguousarray(a_f.T)
                    .astype(np.float16).tobytes())
            hip.h2d(db, np.ascontiguousarray(b_f.T)
                    .astype(np.float16).tobytes())
            del a_f, b_f

            def call_f16():
                rc = rb16.gemm_ex_f16(
                    m, SWEEP_N, SWEEP_K, da.value,
                    db.value, dc.value)
                if rc != 0:
                    raise RuntimeError(
                        "gemm_ex_f16 rc=%d" % rc)

            for _ in range(10):
                for _ in range(3):
                    call_f16()
            hip.sync()
            times = [hip.time_calls(call_f16, 3)
                     for _ in range(11)]
            med_f16 = median(times)
        finally:
            hip.free(da)
            hip.free(db)
            hip.free(dc)
        tf = ops / (med_f16 / 1e3) / 1e12
        state["records_fp16"].append(
            {"m": m, "n": SWEEP_N, "k": SWEEP_K,
             "median_ms": med_f16, "tflops": tf})
        log("  fp16 gemm M=%d: %.2f TF (median %.3f "
            "ms)" % (m, tf, med_f16))
        save()
    # End-to-end module forward (CPU per-token
    # quantization + gemm + dequantize) at two M
    # values, reported honestly alongside the
    # gemm-only numbers.
    for m in E2E_MS:
        if deadline_hit():
            break
        rng = np.random.default_rng(SEED + 7000 + m)
        w_e = (rng.standard_normal((SWEEP_N, SWEEP_K))
               * (1.0 / math.sqrt(SWEEP_K))) \
            .astype(np.float32)
        x_e = rng.standard_normal((m, SWEEP_K)) \
            .astype(np.float32)
        lin_e = mod.Int8Linear(ctx, w_e)
        del w_e
        try:
            for _ in range(3):
                lin_e.forward(x_e)
            times = []
            for _ in range(11):
                t_one = hip.time_calls(
                    lambda: lin_e.forward(x_e), 1)
                times.append(t_one)
            med_e = median(times)
        finally:
            lin_e.close()
        state["records_e2e"].append(
            {"m": m, "n": SWEEP_N, "k": SWEEP_K,
             "median_ms": med_e,
             "note": ("end-to-end module forward: "
                      "host per-token quantization + "
                      "INT8 gemm + dequantize, "
                      "single calls")})
        log("  int8 module forward M=%d: median "
            "%.3f ms end-to-end" % (m, med_e))
        save()
    rb16.close()
    pass_b = bool(sweep_done
                  and len(state["records_int8"])
                  == len(SWEEP_MS)
                  and len(state["records_fp16"])
                  == len(SWEEP_MS))
    state["tests"]["b_timing"] = {
        "pass": pass_b,
        "shapes": {"m": SWEEP_MS, "n": SWEEP_N,
                   "k": SWEEP_K},
        "discipline": ("HIP events, warmup 10 rounds "
                       "of 3 calls, median of 11 "
                       "measurements of 3 calls "
                       "(gemm paths); e2e forward "
                       "median of 11 single calls")}
    save()
    progress(4, 8, "test-b-done")

    # ---------- stage 5: test (c) GGUF shapes -----
    gguf_path, searched = find_gguf(base_dir,
                                    expect_root.parent)
    test_c = {"pass": False, "searched": searched,
              "gguf": None, "shapes_replayed": [],
              "note": ("shapes only, parsed from a "
                       "real GGUF file on disk; "
                       "weights and activations are "
                       "SYNTHETIC -- no real model "
                       "weights were run")}
    if gguf_path is None:
        test_c["not_run"] = ("no GGUF file found in "
                             "the searched locations")
        log("  test (c): no GGUF found; searched %s"
            % (searched,))
    else:
        try:
            info_g, shapes = parse_gguf_linear_shapes(
                gguf_path)
            test_c["gguf"] = info_g
            log("  test (c): GGUF %s (%d bytes, "
                "arch %s, %d tensors, %d distinct "
                "linear shapes)"
                % (info_g["path"], info_g["size"],
                   info_g["architecture"],
                   info_g["tensor_count"],
                   len(shapes)))
            # Largest first (the model's real
            # headline linears), bounded in count
            # and in elements.
            shapes.sort(
                key=lambda s: s["in_features"]
                * s["out_features"], reverse=True)
            replayed = 0
            all_ok = True
            for s in shapes:
                if replayed >= GGUF_MAX_SHAPES:
                    break
                if deadline_hit():
                    all_ok = False
                    test_c["deadline"] = True
                    break
                kk = s["in_features"]
                nn = s["out_features"]
                if kk * nn > GGUF_MAX_ELEMS:
                    test_c["shapes_replayed"].append(
                        dict(s, skipped="too large "
                             "for this job's bound"))
                    continue
                rng = np.random.default_rng(
                    SEED + 9000 + replayed)
                w_g = (rng.standard_normal((nn, kk))
                       * (1.0 / math.sqrt(kk))) \
                    .astype(np.float32)
                x_g = rng.standard_normal(
                    (GGUF_TOKENS, kk)).astype(np.float32)
                ref_g = (x_g.astype(np.float64)
                         @ w_g.astype(np.float64).T)
                lin_g = mod.Int8Linear(ctx, w_g)
                del w_g
                try:
                    got_g = lin_g.forward(x_g) \
                        .astype(np.float32)
                finally:
                    lin_g.close()
                met_g = err_metrics(np, got_g, ref_g)
                ok_g = bool(
                    met_g["finite"]
                    and met_g["rel_rms_err"]
                    is not None
                    and met_g["rel_rms_err"]
                    <= REL_RMS_TOL)
                entry_g = dict(s)
                entry_g["tokens"] = GGUF_TOKENS
                entry_g["metrics"] = met_g
                entry_g["pass"] = ok_g
                test_c["shapes_replayed"].append(entry_g)
                log("  test (c) replay %s K=%d N=%d: "
                    "rel RMS err %s -> %s"
                    % (s["tensor"], kk, nn,
                       met_g["rel_rms_err"],
                       "PASS" if ok_g else "FAIL"))
                if not ok_g:
                    all_ok = False
                replayed += 1
            test_c["pass"] = bool(
                all_ok and replayed > 0)
            if replayed == 0:
                test_c["not_run"] = (
                    "GGUF parsed but no replayable "
                    "linear shape within bounds")
        except Exception as e:
            test_c["error"] = "%r" % (e,)
            log("  test (c) GGUF parse/replay failed: "
                "%r" % (e,))
    state["tests"]["c_gguf_shapes"] = test_c
    save()
    progress(5, 8, "test-c-done")

    # ---------- stage 6: ship decision ------------
    all_pass = bool(
        state["tests"]["exact_int8_gate"]["pass"]
        and state["tests"]["a_quantized_linear"]
        ["pass"]
        and state["tests"]["b_timing"]["pass"]
        and state["tests"]["c_gguf_shapes"]["pass"])
    ship = {"attempted": False, "shipped": False,
            "reason": None, "target": None}
    if not all_pass:
        failed = [name for name, t in
                  (("exact_int8_gate",
                    state["tests"]["exact_int8_gate"]),
                   ("a_quantized_linear",
                    state["tests"]
                    ["a_quantized_linear"]),
                   ("b_timing",
                    state["tests"]["b_timing"]),
                   ("c_gguf_shapes",
                    state["tests"]["c_gguf_shapes"]))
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
            in_venv = [p for p in sps
                       if os.path.commonpath(
                           [root_s, os.path.realpath(p)])
                       == root_s]
            target_dir = in_venv[0] if in_venv else None
            if target_dir is None:
                ship["reason"] = "no site-packages directory inside the venv; not shipped"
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
                    if os.path.commonpath(
                            [root_s,
                             str(target.resolve())]) \
                            != root_s:
                        ship["reason"] = (
                            "ship target %s is not "
                            "inside the venv; "
                            "not shipped" % target)
                    else:
                        target.write_bytes(src_bytes)
                        if sha256_file(target) == src_hash:
                            ship["shipped"] = True
                            ship["reason"] = (
                                "all tests passed; module "
                                "copied into site-packages "
                                "and verified by SHA-256")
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
    progress(6, 8, "ship-decision-done")

    # ---------- stage 7: catalog entry + verdict --
    int8_tops = [r["tops"]
                 for r in state["records_int8"]]
    fp16_tf = [r["tflops"]
               for r in state["records_fp16"]]
    state["catalog_entry"] = {
        "entry": 1,
        "item": "4c",
        "module": module_name,
        "module_sha256":
            state["module_file"]["sha256"],
        "kernel_path": ("rocBLAS rocblas_gemm_ex via "
                        "ctypes: R_8I x R_8I -> "
                        "R_32I, compute R_32I; weights "
                        "per-channel INT8, activations "
                        "per-token INT8, dequantize "
                        "to FP16"),
        "device": state["device"]["name"],
        "arch": "gfx1010",
        "shapes": {"timing_m": SWEEP_MS,
                   "n": SWEEP_N, "k": SWEEP_K,
                   "test_a": TEST_A_SHAPE,
                   "gguf_shapes": [
                       {"tensor": s.get("tensor"),
                        "in_features":
                            s.get("in_features"),
                        "out_features":
                            s.get("out_features")}
                       for s in state["tests"]
                       ["c_gguf_shapes"]
                       .get("shapes_replayed", [])]},
        "measured": {
            "exact_int8_max_abs_diff": max(
                v["max_abs_diff"] for v in
                state["tests"]["exact_int8_gate"]
                ["shapes"].values()),
            "test_a_rel_rms_err":
                state["tests"]["a_quantized_linear"]
                ["metrics"]["rel_rms_err"],
            "test_a_max_abs_err":
                state["tests"]["a_quantized_linear"]
                ["metrics"]["max_abs_err"],
            "int8_tops_min": min(int8_tops)
            if int8_tops else None,
            "int8_tops_max": max(int8_tops)
            if int8_tops else None,
            "fp16_tflops_min": min(fp16_tf)
            if fp16_tf else None,
            "fp16_tflops_max": max(fp16_tf)
            if fp16_tf else None,
            "e2e_forward": state["records_e2e"]},
        "shipped_to_site_packages": ship["shipped"],
        "ship_target": ship["target"],
        "date": time.strftime("%Y-%m-%d"),
        "job_id": run_dir.name}
    if all_pass and ship["shipped"]:
        state["verdict"] = (
            "PASS: gfx1010_int8 module built, exact "
            "INT8 gate passed, quantized linear "
            "within the stated 5%% rel-RMS tolerance "
            "(measured %s), INT8 %.2f-%.2f TOPS vs "
            "FP16 %.2f-%.2f TF at N=K=4096, GGUF "
            "shapes replayed OK, module SHIPPED to "
            "site-packages (%s)"
            % (state["tests"]["a_quantized_linear"]
               ["metrics"]["rel_rms_err"],
               min(int8_tops), max(int8_tops),
               min(fp16_tf), max(fp16_tf),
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
'''



# ---------------- parent main ----------------

def main():
    global GPU_STATE_START
    log("=== INT8 WEIGHT PATH: RX 5700 XT (gfx1010) "
        "-- item 4c, our first library file ===")
    log("  Item 4 proved rocBLAS gemm_ex INT8 exact "
        "at 5.17-5.33 TOPS (N=K=4096, M=320..4096); "
        "torch._int_mm is broken on this stack and "
        "is not used anywhere in this job.")
    progress(0, TOTAL_STAGES, "start")

    # ---- stage 1: LM Studio gate (fail-closed) ----
    lm_status, lm_detail = lm_loaded_models()
    if lm_status != "clear":
        verdict = ("not-run: LM Studio gate: %s: %s"
                   % (lm_status, lm_detail))
        log("ABORT: %s" % verdict)
        emit_result({"item": "4c",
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
        emit_result({"item": "4c", "status": "blocked",
                     "verdict": verdict,
                     "gpu_state_start": GPU_STATE_START,
                     "gpu_state_end": gpu_end})
        return 0

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    module_path = RUN_DIR / MODULE_NAME
    module_path.write_text(MODULE_CODE, encoding="utf-8")
    log("  module written to run folder: %s (%d bytes)"
        % (module_path, module_path.stat().st_size))
    child_path = RUN_DIR / "int8wp_child.py"
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    out_path = RUN_DIR / "int8-weight-path-results.json"
    log("run dir: %s" % RUN_DIR)
    log("+ %s %s" % (venv_py, child_path))
    progress(3, TOTAL_STAGES, "child-launching")
    p = subprocess.Popen(
        [str(venv_py), str(child_path),
         str(TEST_VENV), str(out_path), str(RUN_DIR),
         MODULE_NAME, str(BASE)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True, encoding="utf-8", errors="replace")
    try:
        for line in p.stdout:
            print(line, end="", flush=True)
        rc = p.wait(timeout=CHILD_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        p.kill()
        rc = p.wait()
        log("child timed out after %ds and was killed"
            % CHILD_TIMEOUT_S)
    log("child exit %d" % rc)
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
            log("device: %s (HIP index %s, arch %s)"
                % (state["device"].get("name"),
                   state["device"].get("index"),
                   state["device"].get("arch")))
        log("tests: %s"
            % {k: v.get("pass")
               for k, v in state.get("tests",
                                     {}).items()})
        for rec in state.get("records_int8", []):
            log("  int8 M=%d N=%d K=%d: %.2f TOPS "
                "(median %.3f ms)"
                % (rec["m"], rec["n"], rec["k"],
                   rec["tops"], rec["median_ms"]))
        for rec in state.get("records_fp16", []):
            log("  fp16 M=%d N=%d K=%d: %.2f TF "
                "(median %.3f ms)"
                % (rec["m"], rec["n"], rec["k"],
                   rec["tflops"], rec["median_ms"]))
        log("ship: %s" % state.get("ship"))
        if state.get("verdict"):
            log("verdict: %s" % state["verdict"])
        if state.get("fatal"):
            log("fatal: %s" % state["fatal"])
        log("results: %s" % out_path)
    verdict = (state or {}).get(
        "verdict",
        "not-run: child produced no verdict "
        "(exit %d)" % rc)
    status = "done"
    if (state or {}).get("fatal"):
        status = "blocked"
    elif not (state or {}).get("verdict", "") \
            .startswith("PASS"):
        status = "failed"
    summary = {"item": "4c", "status": status,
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
        summary["catalog_entry"] = state.get(
            "catalog_entry")
    emit_result(summary)
    progress(8, TOTAL_STAGES, "done")
    log("=== INT8 WEIGHT PATH DONE (status=%s) ==="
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
                "item": "4c", "status": "blocked",
                "verdict": ("not-run: parent crashed "
                            "before completion; see "
                            "traceback above"),
                "gpu_state_start": GPU_STATE_START,
                "gpu_state_end": None})
        except Exception:
            pass
        sys.exit(13)
