
# gfx1010_int4_v2.py -- TILED fused INT4-packed
# GEMM with in-kernel unpack for the RX 5700 XT
# (gfx1010, RDNA1), via the hand-written HIP
# kernel in gfx1010_int42.dll (compiled by hipcc
# --offload-arch=gfx1010 from
# gfx1010_int4_v2.hip.cpp; kernel source + build
# log live in the job run folder that produced
# this module).
#
# Project library entry #6 for Cory's RX 5700 XT
# ROCm project (rolling queue SPEED SET item S2).
# Item 4e proved INT4 GEMM works EMULATED on this
# card (host-side unpack to INT8 + rocBLAS
# gemm_ex) but paid 48.0-79.5 ms of host unpack
# per shape; item 9's v1 fused kernel (library
# #4, gfx1010_int4.py / gfx1010_int4.dll -- a
# DIFFERENT module/DLL pair, never overwritten
# by this one) removed the host unpack but its
# one-thread-per-output design reached only
# 0.103-0.105 TOPS. This v2 kernel is the tiled
# redesign: 64x64 workgroup tile of C, 32-value
# K steps staged through shared memory with the
# nibble unpack during the staging load, 256
# threads, 4x4 register-blocked micro-tile per
# thread, INT32 accumulate. Proven EXACT against
# an int64 reference over the INT4 values
# (max_abs_diff 0 at 256^3 and 320x4096x4096) by
# the job that built it; its measured end-to-end
# speed vs the same-job re-measured emulated
# route is recorded in the catalog entry,
# honestly, whatever it was.
#
# PACKING (items 4e/9 convention): values in
# [-8, 7]; A (M x K) packed along K into
# M x (K/2) uint8 (low nibble = even k, high
# nibble = odd k, two's-complement v & 0xF);
# B (K x N) packed along N into K x (N/2) uint8
# (low nibble = even n, high nibble = odd n).
# Helpers pack_int4 / unpack_int4 below implement
# the host side of the same convention (numpy),
# identical to item 4e's probe functions.
#
# Interface:
#   g = Gfx1010Int4V2Gemm()   # verifies the
#       device by NAME (contains 5700) AND arch
#       (gcnArchName is gfx1010, optionally with a
#       :feature suffix, e.g. gfx1010:xnack-) via
#       torch, loads the DLL, checks its ABI;
#       fails closed otherwise, before any launch.
#   c = g.gemm(a_packed, b_packed, M, N, K)
#       a_packed: [M, K/2] uint8 on the pinned
#           device; b_packed: [K, N/2] uint8, same
#           device; M, N, K positive ints, N and K
#           even. Allocates a fresh output on every
#           call and returns that fresh [M, N] int32
#           tensor on the pinned device.
#   g.gemm_into(a_packed, b_packed, out, M, N, K)
#       Same a_packed / b_packed / M, N, K contract
#           as gemm(); out is a caller-supplied
#           [M, N] int32 contiguous tensor on the
#           pinned device. Writes the result into
#           out (NO output allocation anywhere in
#           this call path) and returns out.
#           Callers that time the kernel allocate
#           out once outside the timed region and
#           call gemm_into inside it.
#
# Requires: torch (the venv's ROCm build) and
# gfx1010_int42.dll beside this module (or at an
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

_DLL_NAME = "gfx1010_int42.dll"
_ABI_EXPECTED = 1


def pack_int4(vals):
    # Host packing, item 4e's exact convention:
    # an int array of INT4-range values packed
    # 2-per-byte along its LAST axis (which must be
    # even): low nibble = even index, high nibble =
    # odd index, two's-complement nibble (v & 0xF).
    import numpy as np
    v = np.ascontiguousarray(vals, dtype=np.int8)
    if v.shape[-1] % 2 != 0:
        raise ValueError("pack axis must be even")
    u = (v.astype(np.uint8) & 0x0F)
    lo = u[..., 0::2]
    hi = u[..., 1::2]
    return (lo | (hi << 4)).astype(np.uint8)


def unpack_int4(packed, out_last):
    # Inverse of pack_int4: sign-extend each nibble
    # back to an int8 value in [-8, 7].
    import numpy as np
    p = np.ascontiguousarray(packed, dtype=np.uint8)
    lo = (p & 0x0F).astype(np.int16)
    hi = ((p >> 4) & 0x0F).astype(np.int16)
    lo = np.where(lo >= 8, lo - 16, lo)
    hi = np.where(hi >= 8, hi - 16, hi)
    out = np.empty(p.shape[:-1] + (out_last,),
                   dtype=np.int8)
    out[..., 0::2] = lo.astype(np.int8)
    out[..., 1::2] = hi.astype(np.int8)
    return out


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


class Gfx1010Int4V2Gemm:
    # Verified context: the HIP device is pinned by
    # name (contains 5700) AND arch (gfx1010 or
    # gfx1010:<features>) through torch BEFORE the
    # DLL is loaded, and the DLL's ABI is checked
    # before any launch. Any failure raises; there
    # is no fallback device and no torch-ops
    # re-implementation.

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
            if "5700" in props.name \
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
        lib.gfx1010_int42_abi.restype = ctypes.c_int
        lib.gfx1010_int42_abi.argtypes = []
        lib.gfx1010_int42_error_string.restype = \
            ctypes.c_char_p
        lib.gfx1010_int42_error_string.argtypes = \
            [ctypes.c_int]
        lib.gfx1010_int42_launch.restype = ctypes.c_int
        lib.gfx1010_int42_launch.argtypes = [
            ctypes.c_int, VP, VP, VP,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            VP]
        self._lib = lib
        abi = lib.gfx1010_int42_abi()
        if abi != _ABI_EXPECTED:
            raise RuntimeError(
                "gfx1010_int42.dll ABI %s, expected %s"
                % (abi, _ABI_EXPECTED))
        self.abi = abi

    def _err(self, rc):
        try:
            s = self._lib.gfx1010_int42_error_string(rc)
            return s.decode("utf-8", "replace") \
                if s else "unknown"
        except Exception:
            return "unknown"

    def _check_packed(self, t, name, rows, cols_bytes):
        if not isinstance(t, torch.Tensor):
            raise TypeError("%s is not a torch tensor"
                            % name)
        if t.dtype != torch.uint8:
            raise TypeError(
                "%s must be uint8 (packed INT4), got %s"
                % (name, t.dtype))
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
        if tuple(t.shape) != (rows, cols_bytes):
            raise ValueError(
                "%s must be [%d, %d] packed bytes, got "
                "shape %s"
                % (name, rows, cols_bytes,
                   tuple(t.shape)))

    def _check_out(self, out, M, N):
        if not isinstance(out, torch.Tensor):
            raise TypeError("out is not a torch tensor")
        if out.dtype != torch.int32:
            raise TypeError(
                "out must be int32, got %s"
                % (out.dtype,))
        if not out.is_cuda:
            raise TypeError("out is not on a HIP device")
        idx = out.device.index
        if idx is None:
            idx = torch.cuda.current_device()
        if idx != self.device_index:
            raise RuntimeError(
                "out is on device %s, not the pinned "
                "gfx1010 device %s"
                % (idx, self.device_index))
        if tuple(out.shape) != (M, N):
            raise ValueError(
                "out must be [%d, %d], got shape %s"
                % (M, N, tuple(out.shape)))
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")

    def gemm_into(self, a_packed, b_packed, out,
                  M, N, K):
        M = int(M)
        N = int(N)
        K = int(K)
        if M < 1 or N < 1 or K < 1:
            raise ValueError("M, N, K must be positive")
        if K % 2 != 0 or N % 2 != 0:
            raise ValueError(
                "K and N must be even (the packing "
                "pairs values along K for A and along "
                "N for B)")
        self._check_packed(a_packed, "a_packed", M,
                           K // 2)
        self._check_packed(b_packed, "b_packed", K,
                           N // 2)
        self._check_out(out, M, N)
        a_packed = a_packed.contiguous()
        b_packed = b_packed.contiguous()
        stream = torch.cuda.current_stream(
            self.device_index).cuda_stream
        rc = self._lib.gfx1010_int42_launch(
            self.device_index,
            ctypes.c_void_p(a_packed.data_ptr()),
            ctypes.c_void_p(b_packed.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            M, N, K, ctypes.c_void_p(int(stream)))
        if rc != 0:
            raise RuntimeError(
                "gfx1010_int42_launch rc=%d (%s)"
                % (rc, self._err(rc)))
        return out

    def gemm(self, a_packed, b_packed, M, N, K):
        # Allocating convenience wrapper: allocates
        # a fresh output on every call, then delegates
        # to gemm_into (which validates all inputs,
        # including the fresh output, before launch).
        M = int(M)
        N = int(N)
        K = int(K)
        if M < 1 or N < 1 or K < 1:
            raise ValueError("M, N, K must be positive")
        if K % 2 != 0 or N % 2 != 0:
            raise ValueError(
                "K and N must be even (the packing "
                "pairs values along K for A and along "
                "N for B)")
        self._check_packed(a_packed, "a_packed", M,
                           K // 2)
        self._check_packed(b_packed, "b_packed", K,
                           N // 2)
        dev = torch.device("cuda", self.device_index)
        out = torch.empty((M, N), dtype=torch.int32,
                          device=dev)
        return self.gemm_into(a_packed, b_packed,
                              out, M, N, K)
