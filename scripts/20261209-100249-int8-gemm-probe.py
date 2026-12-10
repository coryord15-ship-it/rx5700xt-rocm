# int8-gemm-probe.py
#
# Joe Link job: does INT8 GEMM actually run on Cory's
# RX 5700 XT (gfx1010 / RDNA1) through the TheRock
# ROCm 10.1 nightly stack, is it CORRECT, and how
# fast is it next to the known FP16 rocBLAS ceiling
# (4.1-4.3 TF at M=320-2048, N=K=4096, measured
# Dec 8, 2026 by gfx1010-first-test.py)?
#
# Why this probe exists: inference is bandwidth-
# bound, and the gfx1010 Tensile inventory (job
# 20261209-003441) showed the card's rocBLAS library
# ships INT8 fallback kernels (4xi8I) among its 110
# Tensile files. INT8 weights/activations move half
# the bytes of FP16 -- IF the kernels actually run
# on the real hardware. This is the first lever of
# the "make the 5700 XT do more" set.
#
# Two INT8 paths are probed, in this order:
#   Path 1: torch._int_mm (the nightly torch's own
#           INT8 matmul; dispatches to rocBLAS on
#           ROCm when implemented).
#   Path 2: direct rocBLAS rocblas_gemm_ex via
#           ctypes, R_8I inputs / R_32I output /
#           R_32I compute, mirroring the proven FP16
#           ctypes path in gfx1010-first-test.py.
# If BOTH paths are unavailable, that is a valid
# result: the job reports "INT8 GEMM not reachable
# from either path" with the exact errors and
# exits 0.
#
# Identity discipline (load-bearing, inherited from
# the first test): the PC's resident card is a 9070
# XT (gfx1201). Every GPU stage pins to the gfx1010
# device ITSELF -- the HIP stage selects the device
# whose name contains "5700", the torch stage
# asserts gcnArchName contains "gfx1010" -- and the
# job REFUSES (nonzero exit) rather than ever
# benchmark the wrong card.
#
# Correctness discipline: INT8 inputs are generated
# as small-range random INTEGERS (no float quantiza-
# tion anywhere), and outputs are compared against
# an exact int64 CPU reference. A path is only
# swept for speed if its output is exact (max abs
# diff 0; any nonzero diff is reported, never
# swept). Speed uses the first test's timing
# discipline: GPU events, warmup 10 rounds of 3
# calls, median of 11 measurements of 3 calls.
#
# rocblas_datatype enum values used for path 2
# (rocblas-types.h; the f16_r=150 / f32_r=151
# anchors are proven on this stack by the first
# test): i8_r = 160, i32_r = 162. The correctness
# gate is the arbiter -- if these values were wrong
# for this stack, the call errors or returns wrong
# numbers and the probe reports exactly that.
#
# No installs, no venv changes, no writes outside
# this job's own run folder under gfx1010-test.
# Stdlib + the venv's torch/numpy only (child).
# ASCII only.
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
TEST_ROOT = BASE / "gfx1010-test"
TEST_VENV = TEST_ROOT / "venv-gfx1010"
RUN_DIR = TEST_ROOT / ("run-int8-" + time.strftime("%Y%m%d-%H%M%S"))

CHILD_TIMEOUT_S = 540

FP16_BASELINE_NOTE = ("FP16 rocBLAS baseline (Dec 8, 2026): "
                      "4.1-4.3 TF across M=320-2048, N=K=4096")

# ---------------- child script ----------------
# Everything GPU happens here, run by the venv's
# own python. Results JSON is flushed after every
# record so a hard crash still leaves the earlier
# findings on disk.

CHILD_CODE = r'''
import ctypes
import glob
import hashlib
import json
import os
import site
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROC_F32_R = 151
ROC_I8_R = 160
ROC_I32_R = 162
ROC_OP_N = 111
ROC_ALGO_STD = 0

HIPM_H2D = 1
HIPM_D2H = 2

SEED = 20261209
CORRECT_SHAPES = [(256, 256, 256), (320, 4096, 4096)]
SWEEP_MS = [320, 576, 1024, 2048]
N = 4096
K = 4096
CUBE_DEADLINE_S = 420

T0 = time.time()


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=int8-probe done=%d total=%d "
          "value=%s" % (done, total, value), flush=True)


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

    def gemm_ex_i8(self, m, n, k, a_ptr, b_ptr, c_ptr):
        """INT8 GEMM: R_8I x R_8I -> R_32I, compute
        R_32I, alpha=1 beta=0 (int32 storage). Column-
        major, no transposes: lda=m, ldb=k, ldc=m."""
        VP = ctypes.c_void_p
        return self.lib.rocblas_gemm_ex(
            self.handle, ROC_OP_N, ROC_OP_N, m, n, k,
            self._pai, VP(a_ptr), ROC_I8_R, m,
            VP(b_ptr), ROC_I8_R, k, self._pbi,
            VP(c_ptr), ROC_I32_R, m,
            VP(c_ptr), ROC_I32_R, m,
            ROC_I32_R, ROC_ALGO_STD, 0, 0)


def median(vals):
    s = sorted(vals)
    return s[len(s) // 2]


def int_pair(np, m, k, n, seed):
    """Small-range random INTEGER inputs, values in
    [-8, 7]: with K <= 4096 the exact product stays
    under 2^19, far inside int32/int64 range."""
    rng = np.random.default_rng(seed)
    a = rng.integers(-8, 8, size=(m, k), dtype=np.int8)
    b = rng.integers(-8, 8, size=(k, n), dtype=np.int8)
    return a, b


def exact_ref(np, a, b):
    return a.astype(np.int64) @ b.astype(np.int64)


def main():
    env_dir = sys.argv[1]
    out_path = sys.argv[2]
    expect_root = Path(env_dir).resolve()
    log("int8 probe child env_dir=%s" % env_dir)
    state = {"env_dir": env_dir, "records": [],
             "correctness": {}, "paths": {}}

    def save():
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1)
        os.replace(tmp, out_path)

    save()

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

    import numpy as np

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

    # ---------- identity: arch assertion (HIP path) ----
    # The name match above is a proxy; the load-bearing
    # identity is the arch. hipGetDeviceProperties fills
    # a struct whose gcnArchName field holds the arch
    # string verbatim, so search the raw struct bytes
    # (offset-independent). Fail closed if unconfirmed.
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
    progress(1, 6, "pinned-gfx1010")

    # ---------- identity: torch arch assertion ----
    torch = None
    tidx = None
    try:
        import torch as _torch
        torch = _torch
        tfile = Path(torch.__file__).resolve()
        try:
            tfile.relative_to(expect_root)
            under = True
        except ValueError:
            under = False
        if not under:
            state["paths"]["torch"] = {
                "status": "unavailable",
                "detail": "torch resolved outside the "
                          "venv: %s" % tfile}
            torch = None
        elif not torch.cuda.is_available():
            state["paths"]["torch"] = {
                "status": "unavailable",
                "detail": "torch.cuda.is_available() "
                          "is False",
                "torch_version": torch.__version__}
            torch = None
        else:
            tdevs = []
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                arch = getattr(props, "gcnArchName",
                               None)
                tdevs.append({"index": i,
                              "name": props.name,
                              "gcnArchName": arch})
                log("  torch device %d: %s arch %s"
                    % (i, props.name, arch))
                if arch and "gfx1010" in arch:
                    tidx = i
            state["torch_devices"] = tdevs
            if tidx is None:
                state["paths"]["torch"] = {
                    "status": "unavailable",
                    "detail": "torch sees no gfx1010 "
                              "device",
                    "torch_version": torch.__version__}
                torch = None
            else:
                torch.cuda.set_device(tidx)
                state["paths"]["torch"] = {
                    "status": "pinned",
                    "torch_version": torch.__version__,
                    "hip_version": torch.version.hip,
                    "device_index": tidx,
                    "gcnArchName":
                        tdevs[tidx]["gcnArchName"]}
                log("pinned torch device %d (gfx1010)"
                    % tidx)
    except Exception as e:
        state["paths"]["torch"] = {
            "status": "unavailable",
            "detail": "torch import/setup exception: "
                      "%r" % (e,)}
        torch = None
    save()
    progress(2, 6, "torch-identity-checked")

    # ---------- path 2 setup: rocBLAS handle ------
    rb = None
    try:
        rb = Rocblas(disc["rocblas"])
        info, ok = provenance(disc["rocblas"])
        state.setdefault("provenance", {})[
            "rocblas.dll"] = info
        save()
        if not ok:
            state["paths"]["rocblas"] = {
                "status": "unavailable",
                "detail": "rocblas.dll provenance: %s"
                          % info}
            rb = None
        else:
            state["paths"]["rocblas"] = {
                "status": "ready"}
    except Exception as e:
        state["paths"]["rocblas"] = {
            "status": "unavailable",
            "detail": "rocblas handle exception: %r"
                      % (e,)}
        rb = None
    save()

    # ---------- correctness: rocBLAS path ---------
    def rocblas_correct(m, n, k, a, b, ref):
        a_bytes = np.ascontiguousarray(a.T).tobytes()
        b_bytes = np.ascontiguousarray(b.T).tobytes()
        da = hip.malloc(len(a_bytes))
        db = hip.malloc(len(b_bytes))
        dc = hip.malloc(m * n * 4)
        try:
            hip.h2d(da, a_bytes)
            hip.h2d(db, b_bytes)
            rc = rb.gemm_ex_i8(m, n, k, da.value,
                               db.value, dc.value)
            if rc != 0:
                return {"status": "error",
                        "rocblas_status": rc}
            rc2 = hip.lib.hipDeviceSynchronize()
            if rc2 != 0:
                return {"status": "error",
                        "rocblas_status": rc2,
                        "where": "sync"}
            raw = hip.d2h(dc, m * n * 4)
        finally:
            hip.free(da)
            hip.free(db)
            hip.free(dc)
        got = np.frombuffer(raw, dtype=np.int32) \
            .reshape((m, n), order="F").astype(np.int64)
        md = int(np.max(np.abs(got - ref)))
        return {"status": "exact" if md == 0 else "wrong",
                "max_abs_diff": md}

    rocblas_ok = False
    if rb is not None:
        try:
            res = {}
            for (m, n, k) in CORRECT_SHAPES:
                a, b = int_pair(np, m, k, n,
                                SEED + m + k)
                ref = exact_ref(np, a, b)
                r = rocblas_correct(m, n, k, a, b, ref)
                res["%dx%dx%d" % (m, n, k)] = r
                log("  rocblas int8 %dx%dx%d: %s"
                    % (m, n, k, r))
                if r.get("status") != "exact":
                    break
            state["correctness"]["rocblas"] = res
            rocblas_ok = all(
                v.get("status") == "exact"
                for v in res.values()) \
                and len(res) == len(CORRECT_SHAPES)
        except Exception as e:
            state["correctness"]["rocblas"] = {
                "exception": "%r" % (e,)}
            log("  rocblas int8 correctness exception: "
                "%r" % (e,))
    else:
        state["correctness"]["rocblas"] = {
            "skipped": "rocBLAS path unavailable"}
    save()
    progress(3, 6, "rocblas-correctness-done")

    # ---------- correctness: torch path -----------
    torch_ok = False
    torch_layout = None
    if torch is not None:
        has_int_mm = hasattr(torch, "_int_mm")
        state["paths"]["torch"]["has_int_mm"] = \
            bool(has_int_mm)
        log("torch._int_mm present: %s" % has_int_mm)
        if not has_int_mm:
            state["correctness"]["torch"] = {
                "skipped": "torch._int_mm not exposed "
                           "by this nightly torch"}
        else:
            dev = "cuda:%d" % tidx

            def torch_mm(a_np, b_np, layout):
                a_t = torch.from_numpy(
                    np.ascontiguousarray(a_np)).to(dev)
                b_t = torch.from_numpy(
                    np.ascontiguousarray(b_np)).to(dev)
                if layout == "colmajor":
                    b_in = b_t.t().contiguous().t()
                else:
                    b_in = b_t
                out = torch._int_mm(a_t, b_in)
                torch.cuda.synchronize()
                return out.cpu().numpy() \
                    .astype(np.int64)

            try:
                res = {}
                for (m, n, k) in CORRECT_SHAPES:
                    a, b = int_pair(np, m, k, n,
                                    SEED + m + k)
                    ref = exact_ref(np, a, b)
                    r = None
                    for layout in ("colmajor",
                                   "rowmajor"):
                        try:
                            got = torch_mm(a, b, layout)
                            md = int(np.max(
                                np.abs(got - ref)))
                            r = {"status": "exact"
                                 if md == 0 else "wrong",
                                 "max_abs_diff": md,
                                 "layout": layout}
                            torch_layout = layout
                            break
                        except Exception as e:
                            r = {"status": "error",
                                 "layout": layout,
                                 "detail": "%r" % (e,)}
                    res["%dx%dx%d" % (m, n, k)] = r
                    log("  torch int8 %dx%dx%d: %s"
                        % (m, n, k, r))
                    if r.get("status") != "exact":
                        break
                state["correctness"]["torch"] = res
                torch_ok = all(
                    v.get("status") == "exact"
                    for v in res.values()) \
                    and len(res) == len(CORRECT_SHAPES)
            except Exception as e:
                state["correctness"]["torch"] = {
                    "exception": "%r" % (e,)}
                log("  torch int8 correctness "
                    "exception: %r" % (e,))
    else:
        state["correctness"]["torch"] = {
            "skipped": "torch path unavailable"}
    save()
    progress(4, 6, "torch-correctness-done")

    # ---------- both paths dead: valid result -----
    if not rocblas_ok and not torch_ok:
        state["verdict"] = (
            "INT8 GEMM not reachable from either path "
            "(or not correct where reachable); see "
            "paths/correctness for the exact errors")
        save()
        log("RESULT: INT8 GEMM not reachable from "
            "either path -- torch._int_mm: %s; "
            "rocblas gemm_ex i8/i32: %s"
            % (state["correctness"].get("torch"),
               state["correctness"].get("rocblas")))
        progress(6, 6, "not-reachable")
        return 0

    # ---------- sweep ------------------------------
    sweep_order = []
    if rocblas_ok:
        sweep_order.append("rocblas")
    if torch_ok:
        sweep_order.append("torch")
    # rocBLAS sweeps first (apples-to-apples with the
    # FP16 rocBLAS baseline); torch sweeps too when
    # it is correct and time remains.
    total_shapes = len(SWEEP_MS) + 1
    done_shapes = 0

    for path in sweep_order:
        if path != sweep_order[0] and \
                time.time() - T0 > CUBE_DEADLINE_S:
            log("skipping %s sweep: time budget" % path)
            break
        for m in SWEEP_MS:
            a, b = int_pair(np, m, K, N, SEED + m)
            if path == "rocblas":
                a_bytes = np.ascontiguousarray(
                    a.T).tobytes()
                b_bytes = np.ascontiguousarray(
                    b.T).tobytes()
                del a, b
                da = hip.malloc(len(a_bytes))
                db = hip.malloc(len(b_bytes))
                dc = hip.malloc(m * N * 4)
                try:
                    hip.h2d(da, a_bytes)
                    hip.h2d(db, b_bytes)
                    del a_bytes, b_bytes

                    def call():
                        rc = rb.gemm_ex_i8(
                            m, N, K, da.value,
                            db.value, dc.value)
                        if rc != 0:
                            raise RuntimeError(
                                "gemm_ex_i8 rc=%d" % rc)

                    for _ in range(10):
                        for _ in range(3):
                            call()
                    hip.lib.hipDeviceSynchronize()
                    times = []
                    for _ in range(11):
                        times.append(
                            hip.time_calls(call, 3))
                    med = median(times)
                finally:
                    hip.free(da)
                    hip.free(db)
                    hip.free(dc)
            else:
                dev = "cuda:%d" % tidx
                a_t = torch.from_numpy(
                    np.ascontiguousarray(a)).to(dev)
                b_t = torch.from_numpy(
                    np.ascontiguousarray(b)).to(dev)
                del a, b
                if torch_layout == "colmajor":
                    b_in = b_t.t().contiguous().t()
                else:
                    b_in = b_t

                def tcall():
                    return torch._int_mm(a_t, b_in)

                for _ in range(10):
                    for _ in range(3):
                        tcall()
                torch.cuda.synchronize()
                times = []
                for _ in range(11):
                    s_ev = torch.cuda.Event(
                        enable_timing=True)
                    e_ev = torch.cuda.Event(
                        enable_timing=True)
                    s_ev.record()
                    for _ in range(3):
                        tcall()
                    e_ev.record()
                    torch.cuda.synchronize()
                    times.append(
                        s_ev.elapsed_time(e_ev) / 3)
                med = median(times)
                del a_t, b_t, b_in
            ops = 2.0 * m * N * K
            tops = ops / (med / 1e3) / 1e12
            rec = {"path": path, "m": m, "n": N,
                   "k": K, "median_ms": med,
                   "tops": tops}
            state["records"].append(rec)
            save()
            done_shapes += 1
            progress(done_shapes, total_shapes,
                     "%s-M%d" % (path, m))
            log("  %s int8 M=%d: %.2f TOPS (median "
                "%.3f ms) | FP16 baseline 4.1-4.3 TF"
                % (path, m, tops, med))

    # optional cube M=N=K=4096 on the first swept path
    if time.time() - T0 <= CUBE_DEADLINE_S:
        path = sweep_order[0]
        m = n = k = 4096
        a, b = int_pair(np, m, k, n, SEED + 4096)
        try:
            if path == "rocblas":
                a_bytes = np.ascontiguousarray(
                    a.T).tobytes()
                b_bytes = np.ascontiguousarray(
                    b.T).tobytes()
                del a, b
                da = hip.malloc(len(a_bytes))
                db = hip.malloc(len(b_bytes))
                dc = hip.malloc(m * n * 4)
                try:
                    hip.h2d(da, a_bytes)
                    hip.h2d(db, b_bytes)
                    del a_bytes, b_bytes

                    def call():
                        rc = rb.gemm_ex_i8(
                            m, n, k, da.value,
                            db.value, dc.value)
                        if rc != 0:
                            raise RuntimeError(
                                "gemm_ex_i8 rc=%d" % rc)

                    for _ in range(10):
                        for _ in range(3):
                            call()
                    hip.lib.hipDeviceSynchronize()
                    times = []
                    for _ in range(11):
                        times.append(
                            hip.time_calls(call, 3))
                    med = median(times)
                finally:
                    hip.free(da)
                    hip.free(db)
                    hip.free(dc)
            else:
                dev = "cuda:%d" % tidx
                a_t = torch.from_numpy(
                    np.ascontiguousarray(a)).to(dev)
                b_t = torch.from_numpy(
                    np.ascontiguousarray(b)).to(dev)
                del a, b
                if torch_layout == "colmajor":
                    b_in = b_t.t().contiguous().t()
                else:
                    b_in = b_t

                def tcall():
                    return torch._int_mm(a_t, b_in)

                for _ in range(10):
                    for _ in range(3):
                        tcall()
                torch.cuda.synchronize()
                times = []
                for _ in range(11):
                    s_ev = torch.cuda.Event(
                        enable_timing=True)
                    e_ev = torch.cuda.Event(
                        enable_timing=True)
                    s_ev.record()
                    for _ in range(3):
                        tcall()
                    e_ev.record()
                    torch.cuda.synchronize()
                    times.append(
                        s_ev.elapsed_time(e_ev) / 3)
                med = median(times)
                del a_t, b_t, b_in
            ops = 2.0 * m * n * k
            tops = ops / (med / 1e3) / 1e12
            rec = {"path": path, "m": m, "n": n,
                   "k": k, "median_ms": med,
                   "tops": tops, "cube": True}
            state["records"].append(rec)
            save()
            log("  %s int8 CUBE 4096^3: %.2f TOPS "
                "(median %.3f ms)" % (path, tops, med))
        except Exception as e:
            log("  cube shape skipped: %r" % (e,))
    else:
        log("  cube shape skipped: time budget")

    state["verdict"] = (
        "INT8 GEMM works on gfx1010 via: %s"
        % ", ".join(p for p, ok in
                    (("rocblas", rocblas_ok),
                     ("torch", torch_ok)) if ok))
    save()
    progress(6, 6, "done")
    log("RESULT: %s" % state["verdict"])
    for rec in state["records"]:
        log("  %s M=%d N=%d K=%d: %.2f TOPS"
            % (rec["path"], rec["m"], rec["n"],
               rec["k"], rec["tops"]))
    log("int8 probe child done: %d records"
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


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=int8-probe done=%d total=%d "
          "value=%s" % (done, total, value), flush=True)


def main():
    log("=== INT8 GEMM PROBE: RX 5700 XT (gfx1010) ===")
    log(FP16_BASELINE_NOTE)
    progress(0, 6, "starting")
    venv_py = TEST_VENV / "Scripts" / "python.exe"
    if not venv_py.is_file():
        log("RESULT: gfx1010 test venv python not "
            "found at %s -- nothing tested" % venv_py)
        return 0
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    child_path = RUN_DIR / "int8_child.py"
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    out_path = RUN_DIR / "int8-probe-results.json"
    log("run dir: %s" % RUN_DIR)
    log("+ %s %s" % (venv_py, child_path))
    p = subprocess.Popen(
        [str(venv_py), str(child_path),
         str(TEST_VENV), str(out_path)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace")
    try:
        for line in p.stdout:
            print(line, end="", flush=True)
        rc = p.wait(timeout=CHILD_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        p.kill()
        rc = p.wait()
        log("child timed out after %ds and was "
            "killed" % CHILD_TIMEOUT_S)
    log("child exit %d" % rc)
    if out_path.is_file():
        try:
            state = json.loads(
                out_path.read_text(encoding="utf-8"))
        except Exception as e:
            log("results file unreadable: %r" % (e,))
            state = None
        if state:
            log("--- summary ---")
            if state.get("device"):
                log("device: %s (HIP index %s)"
                    % (state["device"].get("name"),
                       state["device"].get("index")))
            log("paths: %s" % state.get("paths"))
            log("correctness: %s"
                % state.get("correctness"))
            for rec in state.get("records", []):
                log("  %s M=%d N=%d K=%d: %.2f TOPS "
                    "(median %.3f ms)"
                    % (rec["path"], rec["m"],
                       rec["n"], rec["k"],
                       rec["tops"], rec["median_ms"]))
            log(FP16_BASELINE_NOTE)
            if state.get("verdict"):
                log("verdict: %s" % state["verdict"])
            if state.get("fatal"):
                log("fatal: %s" % state["fatal"])
            log("results: %s" % out_path)
    progress(6, 6, "parent-done")
    return 0 if rc == 0 else rc


if __name__ == "__main__":
    sys.exit(main())
