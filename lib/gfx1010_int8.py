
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

