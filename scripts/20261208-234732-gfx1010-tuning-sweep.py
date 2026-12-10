# gfx1010-tuning-sweep.py
#
# Joe Link job: TUNING phase of the RX 5700 XT
# (gfx1010 / RDNA1) project -- race every rocBLAS
# candidate solution against the default pick at
# LLM-ish GEMM shapes and find out what the
# fallback Tensile set actually holds for the card
# AMD dropped from the supported list.
#
# Follows gfx1010-first-test.py (Dec 8, 2026, full
# pass on this same machine and pinned nightly):
# HIP enumerated the card, the rocBLAS FP16 GEMM
# checked correct against a CPU reference, torch
# matmul passed -- and the default-pick baseline
# came back FLAT, 4.1 to 4.3 TF across
# M = 320..2048 at N = K = 4096, with 14 candidate
# solutions reported per shape. A line that flat
# across a 6x shape range is a default pick that
# is not trying. This job races the candidates
# (fetched per shape from rocBLAS itself, never
# assumed) and records the winner per shape.
#
# Same pins, same isolated venv, same clean-
# machine gates as the first test: the marker-
# validated venv the first test built is reused
# as-is, production is untouched. The hardware
# preflight runs FIRST and fails closed exactly
# as before -- no 5700-series adapter enumerated,
# nothing installs and nothing runs, because the
# PC's resident card is a 9070 XT (gfx1201) and
# this job must never silently tune the wrong
# card. The tuning child re-proves the gfx1010
# identity itself (HIP device name) before it
# computes anything.
#
# Method:
#   Phase P  hardware preflight (see above)
#   Phase 0  clean-machine gate (Bob's rule)
#   Phase 1  install/validate the pinned nightly
#            in the isolated venv (reused if the
#            marker validates; rebuilt from
#            scratch only on mismatch), verify
#            versions + DLL payload
#   Phase 2  gate again (PRE-TUNE)
#   Phase 3  tuning child -- re-proves the stack
#            itself (DLL discovery under the venv,
#            provenance: loaded path == installed
#            path and sha256 match, for rocblas.dll
#            and amdhip64; HIP device identity),
#            then per shape M in {320, 640, 768,
#            896, 1024, 2048}, N = K = 4096, FP16:
#              - CPU fp32 reference for the
#                shape's inputs, computed once.
#                Inputs are the baseline sweep's
#                own (signed +-1/128 pairs, seed
#                20261130 + M), so these numbers
#                compare directly against it
#              - the DEFAULT pick (rocblas_gemm_ex,
#                algo standard): correctness-
#                checked, then timed
#              - the full solution-index list via
#                rocblas_gemm_ex_get_solutions
#                (two-call pattern: count first,
#                then fill an int buffer -- the
#                actual index values rocBLAS
#                reports, NOT assumed 0..13)
#              - each solution index: one
#                correctness run vs the reference
#                (bar: max abs diff <= 1e-3 +
#                2e-2 * ref max, the first test's
#                FP16 bar); correct solutions are
#                timed, wrong or erroring ones
#                are recorded and skipped -- a
#                bad solution is a finding, never
#                a fatal error
#            Timing: GPU events, warmup 5 rounds
#            of 3 calls, median of 7 rounds of 3
#            calls. Results flush to disk after
#            every solution, so a crash keeps
#            every shape finished so far.
#   Phase 4  final gate; if it fails, the tuning
#            numbers are DISCARDED (child results
#            file deleted, kept out of the results
#            file) -- a dirty machine proves
#            nothing, same rule as the first test.
#
# FP16 only. BF16 is NOT probed here: the first
# test already proved it unsupported on this card
# (rocblas status 2). Re-asking a settled
# question would burn the run for nothing.
#
# What these numbers are: per-solution races on
# ONE machine, with ONE driver and ONE pinned
# nightly build. They describe this RX 5700 XT
# on this stack -- not gfx1010 in general, and
# not a promise about any other card, driver,
# or nightly.
# Results + summary are written to the run folder
# only. This job posts NOTHING anywhere.
#
# ASCII only.


import ctypes
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ---------------- constants ----------------

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
PROD_VENV = BASE / "venv-rocm10"
TEST_ROOT = BASE / "gfx1010-test"
TEST_VENV = TEST_ROOT / "venv-gfx1010"
RUN_DIR = TEST_ROOT / ("run-" + time.strftime("%Y%m%d-%H%M%S"))
MARKER_NAME = "GFX1010-PAYLOAD-MARKER.json"

INDEX_URL = "https://rocm.nightlies.amd.com/whl-multi-arch/"
ROCM_VER = "10.1.0a20260822"
TORCH_VER = "2.15.0a0+rocm10.1.0a20260822"
# numpy pinned explicitly (added Dec 8, 2026 after
# run 1): the nightly torch wheel does NOT declare
# numpy as a dependency, so the first run's venv had
# none and the smoke child died on import before any
# stage ran. 2.2.6 is carried on the same index.
NUMPY_VER = "2.2.6"
EXPECTED_PKGS = {
    "rocm": ROCM_VER,
    "rocm-sdk-core": ROCM_VER,
    "rocm-sdk-libraries": ROCM_VER,
    "rocm-sdk-devel": ROCM_VER,
    "rocm-sdk-device-gfx1010": ROCM_VER,
    "torch": TORCH_VER,
    "amd-torch-device-gfx1010": TORCH_VER,
    "numpy": NUMPY_VER,
}
INSTALL_SPECS = [
    "rocm[libraries,devel,device-gfx1010]==%s" % ROCM_VER,
    "torch==%s" % TORCH_VER,
    "amd-torch-device-gfx1010==%s" % TORCH_VER,
    "numpy==%s" % NUMPY_VER,
]

SHAPES = [320, 640, 768, 896, 1024, 2048]
SEED = 20261130

RAM_MIN_FREE_GB = 8.0
GPU_SHARED_MAX_MB = 512.0
GPU_DEDICATED_MAX_MB = 4096.0
GPU_UTIL_MAX_PCT = 15.0

LM_BASE = "http://127.0.0.1:1298"

TUNE_TIMEOUT_S = 3600
PIP_TIMEOUT_S = 3600


# ---------------- tuning child script ----------------
# rocBLAS per-solution race. Re-proves everything
# itself (discovery, provenance, HIP device
# identity), then races every solution index
# rocBLAS reports for each shape against the
# default pick, correctness-gated per solution.
# Results flush after every solution, so a crash
# keeps every shape finished so far.

TUNING_CHILD_CODE = r'''
import ctypes
import glob
import hashlib
import json
import os
import site
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# rocblas_datatype values on this stack family,
# proven by Cory's Nov 28, 2026 combined-grid-cache
# run against the production TheRock rocblas.dll
# and re-proven on real gfx1010 hardware by
# gfx1010-first-test (Dec 8, 2026): f16_r = 150,
# f32_r = 151, passed for both the data types and
# the compute type.
ROC_F16_R = 150
ROC_F32_R = 151
ROC_OP_N = 111
ROC_ALGO_STD = 0
ROC_ALGO_IDX = 1

HIPM_H2D = 1
HIPM_D2H = 2

SHAPES = [320, 640, 768, 896, 1024, 2048]
N = 4096
K = 4096
SEED = 20261130

WARMUP_ROUNDS = 5
TIMED_ROUNDS = 7
CALLS_PER_ROUND = 3


def log(msg=""):
    print(msg, flush=True)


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
        self._get_solutions = None
        try:
            fn = lib.rocblas_gemm_ex_get_solutions
            fn.restype = ctypes.c_int
            fn.argtypes = [
                VP, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int,
                ctypes.c_int, VP,
                VP, ctypes.c_int, ctypes.c_int,
                VP, ctypes.c_int, ctypes.c_int, VP,
                VP, ctypes.c_int, ctypes.c_int,
                VP, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int,
                ctypes.c_uint,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int)]
            self._get_solutions = fn
        except Exception:
            self._get_solutions = None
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

    def gemm_ex(self, m, n, k, a_ptr, b_ptr, c_ptr,
                dtype_enum, algo=ROC_ALGO_STD,
                solution_index=0):
        VP = ctypes.c_void_p
        return self.lib.rocblas_gemm_ex(
            self.handle, ROC_OP_N, ROC_OP_N, m, n, k,
            self._pa, VP(a_ptr), dtype_enum, m,
            VP(b_ptr), dtype_enum, k, self._pb,
            VP(c_ptr), dtype_enum, m,
            VP(c_ptr), dtype_enum, m,
            ROC_F32_R, algo, solution_index, 0)

    def solutions(self, m, n, k, a_ptr, b_ptr,
                  c_ptr, dtype_enum):
        """The full solution-index list rocBLAS
        reports for this shape, via the two-call
        pattern: query the count with a NULL array,
        then fill an int buffer of that size. The
        returned values are rocBLAS's own indices
        -- NOT assumed to be 0..count-1. None if
        the query is unavailable or errors."""
        if self._get_solutions is None:
            return None
        VP = ctypes.c_void_p
        try:
            cnt = ctypes.c_int(0)
            rc = self._get_solutions(
                self.handle, ROC_OP_N, ROC_OP_N,
                m, n, k, self._pa,
                VP(a_ptr), dtype_enum, m,
                VP(b_ptr), dtype_enum, k, self._pb,
                VP(c_ptr), dtype_enum, m,
                VP(c_ptr), dtype_enum, m,
                ROC_F32_R, ROC_ALGO_IDX, 0,
                None, ctypes.byref(cnt))
            if rc != 0 or cnt.value <= 0:
                return None
            cap = cnt.value
            buf = (ctypes.c_int * cap)()
            got = ctypes.c_int(cap)
            rc = self._get_solutions(
                self.handle, ROC_OP_N, ROC_OP_N,
                m, n, k, self._pa,
                VP(a_ptr), dtype_enum, m,
                VP(b_ptr), dtype_enum, k, self._pb,
                VP(c_ptr), dtype_enum, m,
                VP(c_ptr), dtype_enum, m,
                ROC_F32_R, ROC_ALGO_IDX, 0,
                buf, ctypes.byref(got))
            if rc != 0 or got.value <= 0:
                return None
            n = min(got.value, cap)
            return [int(buf[i]) for i in range(n)]
        except Exception:
            return None


def signed_pair(np, m, k, n, seed):
    rng = np.random.default_rng(seed)
    a = (rng.integers(0, 2, size=(m, k),
                      dtype=np.int8) * 2 - 1)
    b = (rng.integers(0, 2, size=(k, n),
                      dtype=np.int8) * 2 - 1)
    return (a.astype(np.float32) / 128.0,
            b.astype(np.float32) / 128.0)


def to_colmajor_bytes(np, mat_f32, np_dtype):
    t = np.ascontiguousarray(mat_f32.T)
    return t.astype(np_dtype).tobytes()


def median(vals):
    s = sorted(vals)
    return s[len(s) // 2]


def main():
    env_dir = sys.argv[1]
    out_path = sys.argv[2]
    expect_root = Path(env_dir).resolve()
    log("tuning child env_dir=%s" % env_dir)
    state = {"env_dir": env_dir, "shapes": []}

    def save():
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1)
        os.replace(tmp, out_path)

    disc = discover(expect_root)
    log("rocblas.dll: %s" % disc["rocblas"])
    log("amdhip64: %s" % disc["hip"])
    if not disc["rocblas"] or not disc["hip"]:
        state["fatal"] = "stack DLLs not found"
        save()
        return 14
    if not disc["rocblas_under"] or not disc["hip_under"]:
        state["fatal"] = "a stack DLL resolved " \
                         "outside the venv"
        save()
        return 14
    tl = os.path.join(os.path.dirname(disc["rocblas"]),
                      "rocblas", "library")
    if os.path.isdir(tl):
        os.environ.setdefault(
            "ROCBLAS_TENSILE_LIBPATH", tl)

    import numpy as np

    hip = Hip(disc["hip"])
    info, ok = provenance(disc["hip"])
    state.setdefault("provenance", {})["amdhip64"] = info
    save()
    if not ok:
        state["fatal"] = "amdhip64 provenance failed"
        save()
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
    for i in range(cnt.value):
        nm = hip.device_name(i)
        log("  HIP device %d: %s" % (i, nm))
        if nm and "5700" in nm:
            dev_idx, dev_name = i, nm
    if dev_idx is None:
        state["fatal"] = "no HIP device named 5700"
        save()
        return 21
    rc = hip.lib.hipSetDevice(dev_idx)
    if rc != 0:
        state["fatal"] = "hipSetDevice rc=%d" % rc
        save()
        return 21
    state["device"] = {"index": dev_idx,
                       "name": dev_name}
    state["bf16"] = ("skipped: proven unsupported on "
                     "gfx1010 by gfx1010-first-test "
                     "(rocblas status 2); FP16 only")
    save()

    rb = Rocblas(disc["rocblas"])
    info, ok = provenance(disc["rocblas"])
    state.setdefault("provenance", {})[
        "rocblas.dll"] = info
    save()
    if not ok:
        state["fatal"] = "rocblas.dll provenance " \
                         "failed"
        save()
        return 14

    for m in SHAPES:
        shape_rec = {"m": m, "n": N, "k": K,
                     "default": None,
                     "solution_indices": None,
                     "solutions": [],
                     "best": None, "gain_pct": None}
        state["shapes"].append(shape_rec)
        save()
        da = db = dc = None
        try:
            a_f, b_f = signed_pair(np, m, K, N,
                                   SEED + m)
            ref = a_f @ b_f
            ref_max = float(np.max(np.abs(ref)))
            shape_rec["ref_max"] = ref_max
            a_bytes = to_colmajor_bytes(
                np, a_f, np.float16)
            b_bytes = to_colmajor_bytes(
                np, b_f, np.float16)
            del a_f, b_f
            da = hip.malloc(len(a_bytes))
            db = hip.malloc(len(b_bytes))
            dc = hip.malloc(m * N * 2)
            try:
                hip.h2d(da, a_bytes)
                hip.h2d(db, b_bytes)
                del a_bytes, b_bytes

                def gemm_once(algo, sol_idx):
                    return rb.gemm_ex(
                        m, N, K, da.value, db.value,
                        dc.value, ROC_F16_R, algo,
                        sol_idx)

                def check(algo, sol_idx):
                    rc = gemm_once(algo, sol_idx)
                    if rc != 0:
                        return {"status": "error",
                                "rocblas_status": rc}
                    rc2 = hip.lib.hipDeviceSynchronize()
                    if rc2 != 0:
                        return {"status": "error",
                                "rocblas_status": rc2,
                                "stage": "sync"}
                    raw = hip.d2h(dc, m * N * 2)
                    got = np.frombuffer(
                        raw, dtype=np.float16).astype(
                        np.float32).reshape(
                        (m, N), order="F")
                    md = float(np.max(
                        np.abs(got - ref)))
                    okc = md <= 1e-3 + 2e-2 * ref_max
                    return {
                        "status": ("correct" if okc
                                   else "wrong"),
                        "max_abs_diff": md}

                def time_it(algo, sol_idx):
                    def call():
                        rc = gemm_once(algo, sol_idx)
                        if rc != 0:
                            raise RuntimeError(
                                "gemm_ex rc=%d" % rc)
                    for _ in range(WARMUP_ROUNDS):
                        for _ in range(CALLS_PER_ROUND):
                            call()
                    hip.lib.hipDeviceSynchronize()
                    times = []
                    for _ in range(TIMED_ROUNDS):
                        times.append(hip.time_calls(
                            call, CALLS_PER_ROUND))
                    return median(times)

                def tf_of(med_ms):
                    flops = 2.0 * m * N * K
                    return flops / (med_ms / 1e3) / 1e12

                # (2) the default pick
                drec = {"algo": ROC_ALGO_STD}
                try:
                    d = check(ROC_ALGO_STD, 0)
                    drec["status"] = d["status"]
                    for key in ("max_abs_diff",
                                "rocblas_status",
                                "stage"):
                        if key in d:
                            drec[key] = d[key]
                    if d["status"] == "correct":
                        med = time_it(ROC_ALGO_STD, 0)
                        drec["median_ms"] = med
                        drec["tf"] = tf_of(med)
                except Exception as e:
                    drec["status"] = "error"
                    drec["detail"] = ("exception: %r"
                                      % (e,))
                shape_rec["default"] = drec
                save()
                log("  M=%d default: %s"
                    % (m, drec))

                # (3) the candidate set, as rocBLAS
                # itself reports it
                idxs = rb.solutions(
                    m, N, K, da.value, db.value,
                    dc.value, ROC_F16_R)
                shape_rec["solution_indices"] = idxs
                save()
                if idxs is None:
                    log("  M=%d: solution query "
                        "unavailable" % m)
                else:
                    log("  M=%d: %d solutions: %s"
                        % (m, len(idxs), idxs))

                # (4) race every candidate
                if idxs:
                    for sol in idxs:
                        srec = {"solution_index": sol}
                        try:
                            c = check(ROC_ALGO_IDX,
                                      sol)
                            srec["status"] = c["status"]
                            for key in (
                                    "max_abs_diff",
                                    "rocblas_status",
                                    "stage"):
                                if key in c:
                                    srec[key] = c[key]
                            if c["status"] == "correct":
                                med = time_it(
                                    ROC_ALGO_IDX, sol)
                                srec["median_ms"] = med
                                srec["tf"] = tf_of(med)
                        except Exception as e:
                            srec["status"] = "error"
                            srec["detail"] = (
                                "exception: %r" % (e,))
                        shape_rec["solutions"].append(
                            srec)
                        save()
                        log("  M=%d solution %s: %s"
                            % (m, sol, srec))

                correct = [s for s in
                           shape_rec["solutions"]
                           if s.get("status") == "correct"
                           and "tf" in s]
                if correct:
                    b = max(correct,
                            key=lambda s: s["tf"])
                    shape_rec["best"] = {
                        "solution_index":
                            b["solution_index"],
                        "tf": b["tf"],
                        "median_ms": b["median_ms"]}
                    dtf = (shape_rec["default"] or {}
                           ).get("tf")
                    if dtf:
                        shape_rec["gain_pct"] = (
                            (b["tf"] - dtf)
                            / dtf * 100.0)
                save()
                log("  M=%d best: %s (gain %s)"
                    % (m, shape_rec["best"],
                       shape_rec["gain_pct"]))
            finally:
                for p in (da, db, dc):
                    if p is not None:
                        hip.free(p)
        except Exception as e:
            shape_rec["fatal"] = "exception: %r" % (e,)
            save()
            log("  M=%d: shape aborted: %r" % (m, e))
    log("tuning child done: %d shapes"
        % len(state["shapes"]))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(13)
'''


# ---------------- parent helpers ----------------


def log(msg=""):
    print(msg, flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, timeout_s, cwd=None, env=None):
    log("+ " + " ".join(str(c) for c in cmd))
    p = subprocess.run([str(c) for c in cmd],
                       capture_output=True, text=True,
                       timeout=timeout_s, cwd=cwd, env=env)
    out = (p.stdout or "") + (p.stderr or "")
    for line in out.splitlines():
        log("  | " + line)
    log("  -> exit %d" % p.returncode)
    return p.returncode


def run_quiet(cmd, timeout_s=120):
    p = subprocess.run([str(c) for c in cmd],
                       capture_output=True, text=True,
                       timeout=timeout_s)
    return p.returncode, (p.stdout or ""), (p.stderr or "")


# ---------------- clean-machine gate ----------------
# Thresholds identical to the 9070 XT fix-test job.


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual",
                 ctypes.c_ulonglong)]


def free_ram_gb():
    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(
        ctypes.byref(st))
    if not ok:
        return None
    return st.ullAvailPhys / (1024.0 ** 3)


def gpu_sample():
    """One sample of GPU shared/dedicated MB (summed
    over adapters) and 3D-engine utilization %, via
    performance counters. None on any failure."""
    ps = (
        "$sh=(Get-Counter "
        "'\\GPU Adapter Memory(*)\\Shared Usage'"
        ").CounterSamples | Measure-Object "
        "-Property CookedValue -Sum;"
        "$de=(Get-Counter "
        "'\\GPU Adapter Memory(*)\\Dedicated Usage'"
        ").CounterSamples | Measure-Object "
        "-Property CookedValue -Sum;"
        "$ut=(Get-Counter "
        "'\\GPU Engine(*)\\Utilization Percentage'"
        ").CounterSamples | Where-Object "
        "{$_.InstanceName -like '*engtype_3D*'} | "
        "Measure-Object -Property CookedValue -Sum;"
        "Write-Output ($sh.Sum.ToString() + '|' + "
        "$de.Sum.ToString() + '|' + $ut.Sum.ToString())"
    )
    rc, out, _err = run_quiet(
        ["powershell", "-NoProfile", "-Command", ps],
        timeout_s=60)
    if rc != 0:
        return None
    try:
        line = out.strip().splitlines()[-1]
        sh_b, de_b, ut = line.split("|")
        return (float(sh_b) / (1024.0 ** 2),
                float(de_b) / (1024.0 ** 2),
                float(ut))
    except Exception:
        return None


def median3(vals):
    s = sorted(vals)
    return s[len(s) // 2]


def lm_studio_empty():
    """(ok, detail). LM Studio counts as empty only if
    its API answers with zero loaded models, or the
    API is unreachable AND no LM Studio process runs
    (the no-process fallback). Anything else fails
    closed."""
    try:
        req = urllib.request.Request(
            LM_BASE + "/api/v0/models")
        with urllib.request.urlopen(req,
                                    timeout=10) as r:
            data = json.loads(
                r.read().decode("utf-8"))
        loaded = [m.get("id") for m in data.get("data", [])
                  if m.get("state") == "loaded"]
        if loaded:
            return False, ("LM Studio has loaded "
                           "models: %s" % loaded)
        return True, "LM Studio API: no models loaded"
    except Exception as e:
        api_err = repr(e)
    rc, out, _ = run_quiet(
        ["tasklist", "/FI",
         "IMAGENAME eq LM Studio.exe"], timeout_s=30)
    if rc != 0:
        return False, ("tasklist failed (rc=%d); cannot "
                       "verify LM Studio state" % rc)
    if "LM Studio.exe" in out:
        return False, ("LM Studio process is running "
                       "but its API did not answer "
                       "(%s); cannot verify it is empty"
                       % api_err)
    return True, ("LM Studio not running (API "
                  "unreachable: %s)" % api_err)


def gate(label):
    log("")
    log("== GATE %s ==" % label)
    ok = True
    ram = free_ram_gb()
    if ram is None:
        log("  free RAM: MEASUREMENT FAILED")
        ok = False
    else:
        log("  free RAM: %.2f GB (need > %.1f)"
            % (ram, RAM_MIN_FREE_GB))
        if ram <= RAM_MIN_FREE_GB:
            ok = False
    samples = []
    for i in range(3):
        s = gpu_sample()
        if s is None:
            log("  GPU sample %d: MEASUREMENT FAILED"
                % (i + 1))
            ok = False
        else:
            samples.append(s)
            log("  GPU sample %d: shared %.1f MB, "
                "dedicated %.1f MB, util %.2f%%"
                % (i + 1, s[0], s[1], s[2]))
        if i < 2:
            time.sleep(2)
    if len(samples) == 3:
        sh = median3([s[0] for s in samples])
        de = median3([s[1] for s in samples])
        ut = median3([s[2] for s in samples])
        log("  GPU medians: shared %.1f MB (max %.0f), "
            "dedicated %.1f MB (max %.0f), util %.2f%% "
            "(max %.0f)"
            % (sh, GPU_SHARED_MAX_MB, de,
               GPU_DEDICATED_MAX_MB, ut, GPU_UTIL_MAX_PCT))
        if sh > GPU_SHARED_MAX_MB:
            ok = False
        if de > GPU_DEDICATED_MAX_MB:
            ok = False
        if ut > GPU_UTIL_MAX_PCT:
            ok = False
    lm_ok, lm_detail = lm_studio_empty()
    log("  LM Studio: %s" % lm_detail)
    if not lm_ok:
        ok = False
    log("  GATE %s: %s" % (label, "PASS" if ok else "FAIL"))
    return ok


# ---------------- hardware preflight ----------------


def preflight():
    """Enumerate the machine's display adapters.
    Returns (status, adapters):
      "present" -- a 5700-series adapter is installed
      "absent"  -- enumeration worked, no 5700 found
      "error"   -- enumeration itself failed; the job
                   must fail closed, never read a
                   broken probe as an absent card."""
    ps = (
        "Get-CimInstance Win32_VideoController | "
        "ForEach-Object { $_.Name + '|' + "
        "$_.PNPDeviceID }"
    )
    try:
        rc, out, _err = run_quiet(
            ["powershell", "-NoProfile", "-Command", ps],
            timeout_s=60)
    except Exception as e:
        log("preflight enumeration raised: %r" % (e,))
        return "error", []
    if rc != 0:
        log("preflight enumeration failed (rc=%d)" % rc)
        return "error", []
    adapters = []
    for line in out.splitlines():
        line = line.strip()
        if "|" not in line:
            continue
        name, _, pnp = line.partition("|")
        name = name.strip()
        if name:
            adapters.append({"name": name,
                             "pnp": pnp.strip()})
    if not adapters:
        log("preflight enumeration returned no "
            "adapters")
        return "error", []
    for a in adapters:
        log("  adapter: %s [%s]" % (a["name"], a["pnp"]))
    for a in adapters:
        if "5700" in a["name"]:
            return "present", adapters
    return "absent", adapters


# ---------------- test venv ----------------


def test_site_packages():
    rc, out, _ = run_quiet(
        [TEST_VENV / "Scripts" / "python.exe", "-c",
         "import site, json; "
         "print(json.dumps(site.getsitepackages()))"])
    if rc != 0:
        return None
    try:
        for p in json.loads(out.strip()):
            if "site-packages" in p:
                return Path(p)
    except Exception:
        pass
    return None


def pkg_versions(py):
    names = sorted(EXPECTED_PKGS)
    code = (
        "import importlib.metadata as md, json\n"
        "names = %r\n"
        "def v(n):\n"
        "    try:\n"
        "        return md.version(n)\n"
        "    except Exception:\n"
        "        return None\n"
        "print(json.dumps({n: v(n) for n in names}))"
        % (names,))
    rc, out, _ = run_quiet([py, "-c", code])
    if rc != 0:
        return None
    try:
        return json.loads(out.strip().splitlines()[-1])
    except Exception:
        return None


def discover_payload(site):
    """Locate rocblas.dll / amdhip64*.dll under the
    test venv's site-packages (same sorted-first
    discovery the children use). Returns
    {basename: {path, sha256}} or None."""
    roc_hits = sorted(
        str(p) for p in site.glob("**/rocblas.dll"))
    hip_hits = sorted(
        str(p) for p in site.glob("**/amdhip64*.dll")
        if p.name.lower().startswith("amdhip64"))
    if not roc_hits or not hip_hits:
        log("  payload DLL missing (rocblas hits: %s, "
            "amdhip64 hits: %s)" % (roc_hits, hip_hits))
        return None
    dlls = {}
    for p in (roc_hits[0], hip_hits[0]):
        pp = Path(p)
        dlls[pp.name] = {"path": str(pp),
                         "sha256": sha256_file(pp)}
        log("  payload %s sha256 %s"
            % (pp.name, dlls[pp.name]["sha256"]))
    return dlls


def validate_test_venv():
    """Verify versions + DLL payload; write/refresh
    the payload marker. Returns dll dict or None."""
    py = TEST_VENV / "Scripts" / "python.exe"
    if not py.exists():
        log("  test venv python missing")
        return None
    vers = pkg_versions(py)
    log("  test venv package versions: %s" % vers)
    if vers != EXPECTED_PKGS:
        log("  version mismatch, expected: %s"
            % EXPECTED_PKGS)
        return None
    site = test_site_packages()
    if site is None:
        log("  could not locate test site-packages")
        return None
    dlls = discover_payload(site)
    if dlls is None:
        return None
    marker = {"rocm": ROCM_VER, "torch": TORCH_VER,
              "versions": vers, "dlls": dlls}
    (TEST_VENV / MARKER_NAME).write_text(
        json.dumps(marker, indent=1), encoding="utf-8")
    return dlls


def remove_test_venv():
    if TEST_VENV.exists():
        log("removing isolated venv %s" % TEST_VENV)
        shutil.rmtree(str(TEST_VENV), ignore_errors=True)


def install_test_venv():
    if TEST_VENV.exists():
        marker_p = TEST_VENV / MARKER_NAME
        reuse = False
        if marker_p.exists():
            try:
                marker = json.loads(marker_p.read_text(
                    encoding="utf-8"))
                if marker.get("rocm") == ROCM_VER and \
                        marker.get("torch") == TORCH_VER:
                    dlls = validate_test_venv()
                    if dlls is not None and dlls == \
                            marker.get("dlls"):
                        reuse = True
            except Exception as e:
                log("  marker unreadable: %r" % (e,))
        if reuse:
            log("reusing validated isolated venv "
                "(marker + payload hashes match)")
            return True
        log("existing isolated venv did not validate; "
            "removing and rebuilding")
        remove_test_venv()
        if TEST_VENV.exists():
            log("FATAL: could not remove old venv")
            return False
    prod_py = PROD_VENV / "Scripts" / "python.exe"
    if not prod_py.exists():
        log("FATAL: production venv python missing at "
            "%s; cannot create the isolated venv from "
            "the proven interpreter" % prod_py)
        return False
    TEST_ROOT.mkdir(parents=True, exist_ok=True)
    log("creating isolated venv: %s" % TEST_VENV)
    rc = run([prod_py, "-m", "venv", str(TEST_VENV)],
             timeout_s=600)
    if rc != 0:
        log("venv creation FAILED")
        return False
    py = TEST_VENV / "Scripts" / "python.exe"
    rc = run([py, "-m", "pip", "install",
              "--disable-pip-version-check",
              "--pre",
              "--index-url", INDEX_URL]
             + INSTALL_SPECS,
             timeout_s=PIP_TIMEOUT_S)
    if rc != 0:
        log("pip install FAILED")
        return False
    dlls = validate_test_venv()
    if dlls is None:
        log("test venv validation FAILED")
        return False
    log("test venv validated")
    return True


# ---------------- child runners ----------------


def run_child(code, name, results_name, timeout_s):
    child_path = RUN_DIR / name
    child_path.write_text(code, encoding="utf-8")
    py = TEST_VENV / "Scripts" / "python.exe"
    env = dict(os.environ)
    env["PYTHONNOUSERSITE"] = "1"
    results_path = RUN_DIR / results_name
    rc = run([py, child_path, str(TEST_VENV),
              str(results_path)],
             timeout_s=timeout_s, cwd=str(RUN_DIR),
             env=env)
    data = None
    if results_path.exists():
        try:
            data = json.loads(results_path.read_text(
                encoding="utf-8"))
        except Exception as e:
            log("  (could not parse %s: %r)"
                % (results_name, e))
    return rc, data


# ---------------- results / summary ----------------


def write_results(results):
    rp = RUN_DIR / "results.json"
    rp.write_text(json.dumps(results, indent=1),
                  encoding="utf-8")
    log("results written: %s" % rp)
    lines = []
    lines.append("GFX1010 TUNING SWEEP -- SUMMARY")
    lines.append("run dir: %s" % RUN_DIR)
    lines.append("scope: per-solution races on ONE "
                 "machine, with ONE driver and ONE "
                 "pinned nightly (rocm %s / torch "
                 "%s) -- this RX 5700 XT on this "
                 "stack, nothing more"
                 % (ROCM_VER, TORCH_VER))
    pf = results.get("preflight") or {}
    lines.append("preflight: %s" % pf.get("status"))
    for a in pf.get("adapters", []):
        lines.append("  adapter: %s" % a.get("name"))
    lines.append("gates: %s" % results.get("gates"))
    inst = results.get("install") or {}
    lines.append("install: %s" % inst.get("status"))
    tuning = results.get("tuning")
    if tuning:
        dev = tuning.get("device") or {}
        lines.append("device: %s (HIP index %s)"
                     % (dev.get("name"),
                        dev.get("index")))
        for s in tuning.get("shapes", []):
            d = s.get("default") or {}
            b = s.get("best")
            if d.get("tf") is not None:
                dtxt = "%.1f TF" % d["tf"]
            else:
                dtxt = "no time (%s)" % d.get("status")
            if b:
                g = s.get("gain_pct")
                gtxt = (" (%+.1f%%)" % g
                        if g is not None else "")
                lines.append(
                    "  tune M=%d: default %s | best "
                    "solution %s: %.1f TF%s"
                    % (s["m"], dtxt,
                       b["solution_index"], b["tf"],
                       gtxt))
            else:
                lines.append(
                    "  tune M=%d: default %s | no "
                    "correct solution found"
                    % (s["m"], dtxt))
    if results.get("tuning_discarded"):
        lines.append("tuning: DISCARDED (END gate "
                     "failed); numbers withheld")
    lines.append("verdict: %s" % results.get("verdict"))
    sp = RUN_DIR / "summary.txt"
    sp.write_text("\n".join(lines) + "\n",
                  encoding="utf-8")
    log("summary written: %s" % sp)
    for ln in lines:
        log(ln)


# ---------------- main ----------------


def main():
    log("GFX1010 TUNING SWEEP -- RX 5700 XT rocBLAS "
        "solution race on the TheRock multi-arch "
        "nightly")
    log("pinned rocm: %s | pinned torch: %s"
        % (ROCM_VER, TORCH_VER))
    log("index: %s" % INDEX_URL)
    log("production venv (untouched): %s" % PROD_VENV)
    log("isolated venv: %s" % TEST_VENV)

    log("")
    log("== PHASE P: hardware preflight ==")
    status, adapters = preflight()
    if status == "error":
        log("PREFLIGHT FAILED -- could not enumerate "
            "adapters; failing closed, nothing tested")
        return 1
    if status == "absent":
        log("adapters found: %s"
            % [a["name"] for a in adapters])
        log("5700 XT not installed - nothing tested")
        return 0
    log("5700-series adapter present")

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    log("run dir: %s" % RUN_DIR)
    results = {
        "preflight": {"status": status,
                      "adapters": adapters},
        "pins": {"index": INDEX_URL, "rocm": ROCM_VER,
                 "torch": TORCH_VER,
                 "expected_pkgs": EXPECTED_PKGS},
        "gates": {}, "install": {}, "tuning": None,
        "tuning_discarded": False,
        "tuning_child": None, "verdict": None}
    gates = results["gates"]

    gates["START"] = gate("START")
    if not gates["START"]:
        log("START GATE FAILED -- aborting, no "
            "install, no numbers")
        results["verdict"] = "aborted: START gate"
        write_results(results)
        return 1

    log("")
    log("== PHASE 1: install pinned nightly into "
        "the isolated venv ==")
    if not install_test_venv():
        log("INSTALL FAILED")
        results["install"] = {"status": "fail"}
        results["verdict"] = "install failed"
        write_results(results)
        return 1
    results["install"] = {"status": "pass"}

    gates["PRE-TUNE"] = gate("PRE-TUNE")
    if not gates["PRE-TUNE"]:
        log("PRE-TUNE GATE FAILED -- aborting "
            "before the tuning race")
        results["verdict"] = "aborted: PRE-TUNE gate"
        write_results(results)
        return 1

    log("")
    log("== PHASE 3: tuning race (every rocBLAS "
        "solution vs the default pick, FP16) ==")
    rc, tuning = run_child(TUNING_CHILD_CODE,
                           "tuning-child.py",
                           "tuning-results.json",
                           TUNE_TIMEOUT_S)
    results["tuning_child"] = {
        "rc": rc,
        "fatal": (tuning or {}).get("fatal"),
        "provenance": (tuning or {}).get("provenance")}
    if rc != 0 or tuning is None or \
            not tuning.get("shapes"):
        log("TUNING FAILED (rc=%s)" % rc)
        results["verdict"] = "tuning failed"
        write_results(results)
        return 1
    results["tuning"] = tuning

    gates["END"] = gate("END")
    if not gates["END"]:
        log("END GATE FAILED -- discarding the "
            "tuning numbers")
        tune_raw = RUN_DIR / "tuning-results.json"
        if tune_raw.exists():
            tune_raw.unlink()
            log("removed %s so the discarded tuning "
                "numbers persist nowhere" % tune_raw)
        results["tuning"] = None
        results["tuning_discarded"] = True
        results["tuning_child_rc"] = rc
        results["verdict"] = ("tuning complete; "
                              "numbers discarded by "
                              "END gate")
        write_results(results)
        return 1

    results["verdict"] = "tuning complete"
    log("")
    log("== SUMMARY ==")
    write_results(results)
    log("JOB DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
