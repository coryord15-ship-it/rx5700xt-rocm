
# gfx1010_attention.py -- fused attention forward
# for the RX 5700 XT (gfx1010, RDNA1), via the
# hand-written HIP kernel in gfx1010_attn.dll
# (compiled by hipcc --offload-arch=gfx1010 from
# gfx1010_attn.hip.cpp; kernel source + build log
# live in the job run folder that produced this
# module).
#
# Project library entry #3 for Cory's RX 5700 XT
# ROCm project (rolling queue item 8). The kernel
# is a deliberately simple, correctness-first
# fused attention: one block per (row, query
# position), online softmax with FP32 running
# max/sum/accumulators, Q/K/V FP16 in, FP16 out
# (FP32-out variant available). Proven correct
# against an FP64 CPU reference at cosine >=
# 0.999 / rel RMS <= 0.01 by the job that built
# it; decode-step speed vs the unfused torch path
# is recorded in the catalog entry, honestly,
# whatever it was.
#
# Interface:
#   attn = Gfx1010Attention()   # verifies the
#       device by NAME (contains 5700) AND arch
#       (gcnArchName is gfx1010, optionally with
#       a :feature suffix, e.g. gfx1010:xnack-)
#       via torch, loads
#       the DLL, checks its ABI; fails closed
#       otherwise, before any launch.
#   out = attn.attention(q, k, v, causal=False,
#       qpos_offset=0, scale=None, out_dtype=None)
#       q: [rows, sq, d] FP16 on the pinned device
#       k, v: [rows, skv, d] FP16, same device
#       rows = batch*heads flattened by the caller.
#       scale defaults to 1/sqrt(d). out_dtype is
#       FP16 (default) or FP32. Causal masking:
#       key j visible to query position
#       qpos_offset + iq iff j <= that position
#       (decode step: sq=1, qpos_offset=skv-1).
#
# Requires: torch (the venv's ROCm build) and
# gfx1010_attn.dll beside this module (or at an
# explicit dll_path). The DLL's HIP runtime
# dependency is satisfied by registering the
# venv's _rocm_sdk_core bin dirs for DLL search
# before the load (torch has normally loaded
# amdhip64 already by then).
import ctypes
import glob
import math
import os
import site as _site

import torch

_DLL_NAME = "gfx1010_attn.dll"
_ABI_EXPECTED = 1
_MAX_D = 1024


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


class Gfx1010Attention:
    # Verified context: the HIP device is pinned by
    # name (contains 5700) AND arch (gfx1010)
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
        lib.gfx1010_attn_abi.restype = ctypes.c_int
        lib.gfx1010_attn_abi.argtypes = []
        lib.gfx1010_attn_error_string.restype = \
            ctypes.c_char_p
        lib.gfx1010_attn_error_string.argtypes = \
            [ctypes.c_int]
        lib.gfx1010_attn_launch.restype = ctypes.c_int
        lib.gfx1010_attn_launch.argtypes = [
            ctypes.c_int, VP, VP, VP, VP,
            ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_float,
            ctypes.c_int, ctypes.c_int, VP]
        self._lib = lib
        abi = lib.gfx1010_attn_abi()
        if abi != _ABI_EXPECTED:
            raise RuntimeError(
                "gfx1010_attn.dll ABI %s, expected %s"
                % (abi, _ABI_EXPECTED))
        self.abi = abi

    def _err(self, rc):
        try:
            s = self._lib.gfx1010_attn_error_string(rc)
            return s.decode("utf-8", "replace") \
                if s else "unknown"
        except Exception:
            return "unknown"

    def _check_tensor(self, t, name):
        if not isinstance(t, torch.Tensor):
            raise TypeError("%s is not a torch tensor"
                            % name)
        if t.dtype != torch.float16:
            raise TypeError(
                "%s must be FP16, got %s"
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
        if t.dim() != 3:
            raise ValueError(
                "%s must be [rows, seq, d], got shape "
                "%s" % (name, tuple(t.shape)))

    def attention(self, q, k, v, causal=False,
                  qpos_offset=0, scale=None,
                  out_dtype=None):
        self._check_tensor(q, "q")
        self._check_tensor(k, "k")
        self._check_tensor(v, "v")
        rows, sq, d = (int(q.shape[0]), int(q.shape[1]),
                       int(q.shape[2]))
        if int(k.shape[0]) != rows \
                or int(v.shape[0]) != rows \
                or int(k.shape[2]) != d \
                or int(v.shape[2]) != d:
            raise ValueError(
                "q/k/v row and head_dim mismatch: "
                "q %s k %s v %s"
                % (tuple(q.shape), tuple(k.shape),
                   tuple(v.shape)))
        skv = int(k.shape[1])
        if int(v.shape[1]) != skv:
            raise ValueError("k/v seq mismatch")
        if d < 1 or d > _MAX_D:
            raise ValueError(
                "head_dim %d outside 1..%d"
                % (d, _MAX_D))
        if scale is None:
            scale = 1.0 / math.sqrt(float(d))
        if out_dtype is None:
            out_dtype = torch.float16
        if out_dtype not in (torch.float16,
                             torch.float32):
            raise ValueError(
                "out_dtype must be FP16 or FP32")
        dev = torch.device("cuda", self.device_index)
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        out = torch.empty((rows, sq, d), dtype=out_dtype,
                          device=dev)
        stream = torch.cuda.current_stream(
            self.device_index).cuda_stream
        rc = self._lib.gfx1010_attn_launch(
            self.device_index,
            ctypes.c_void_p(q.data_ptr()),
            ctypes.c_void_p(k.data_ptr()),
            ctypes.c_void_p(v.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            1 if out_dtype == torch.float32 else 0,
            rows, sq, skv, d, float(scale),
            1 if causal else 0, int(qpos_offset),
            ctypes.c_void_p(int(stream)))
        if rc != 0:
            raise RuntimeError(
                "gfx1010_attn_launch rc=%d (%s)"
                % (rc, self._err(rc)))
        return out
