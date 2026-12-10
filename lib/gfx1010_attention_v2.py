
# gfx1010_attention_v2.py -- fused attention forward
# for the RX 5700 XT (gfx1010, RDNA1), via the
# hand-written HIP kernel in gfx1010_attn2.dll
# (compiled by hipcc --offload-arch=gfx1010 from
# gfx1010_attn2.hip.cpp; kernel source + build log
# live in the job run folder that produced this
# module).
#
# Project library entry #5 for Cory's RX 5700 XT
# ROCm project (SPEED SET item S1; the v2 of
# item 8 / library entry #3). The v2
# kernel is the shared-memory / flash-style
# redesign of v1: one 256-thread workgroup per
# (row, query position); Q row and K/V tiles of
# 16 keys loaded cooperatively into shared memory
# (each global element read once per block);
# scores computed cooperatively by a shared-memory
# tree reduction over dims (v1 recomputed the full
# score redundantly in every thread); flash-style
# online softmax with FP32 running max/sum and
# per-tile rescaling; each thread accumulates
# exactly one head_dim element. Q/K/V FP16 in,
# FP16 out (FP32-out variant available), head_dim
# 1..256 (v1's module remains the route for
# larger head_dim). Proven correct against an
# FP64 CPU reference at cosine >= 0.999 / rel RMS
# <= 0.01 by the job that built it; decode-step
# speed vs the unfused torch path and vs v1's
# recorded numbers is in the catalog entry,
# honestly, whatever it was.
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
#   attn.attention_into(q, k, v, out, ...) writes
#       into a caller-supplied out tensor (shape
#       [rows, sq, d], FP16 or FP32, on the pinned
#       device; q, k, v and out must all be
#       contiguous -- non-contiguous tensors are
#       rejected, never silently copied) and
#       returns it -- for callers that
#       allocate the output once and reuse it
#       (e.g. timing loops); attention() is the
#       allocating wrapper over it.
#
# Requires: torch (the venv's ROCm build) and
# gfx1010_attn2.dll beside this module (or at an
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

_DLL_NAME = "gfx1010_attn2.dll"
_ABI_EXPECTED = 1
_MAX_D = 256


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
        lib.gfx1010_attn2_abi.restype = ctypes.c_int
        lib.gfx1010_attn2_abi.argtypes = []
        lib.gfx1010_attn2_error_string.restype = \
            ctypes.c_char_p
        lib.gfx1010_attn2_error_string.argtypes = \
            [ctypes.c_int]
        lib.gfx1010_attn2_launch.restype = ctypes.c_int
        lib.gfx1010_attn2_launch.argtypes = [
            ctypes.c_int, VP, VP, VP, VP,
            ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_float,
            ctypes.c_int, ctypes.c_int, VP]
        self._lib = lib
        abi = lib.gfx1010_attn2_abi()
        if abi != _ABI_EXPECTED:
            raise RuntimeError(
                "gfx1010_attn2.dll ABI %s, expected %s"
                % (abi, _ABI_EXPECTED))
        self.abi = abi

    def _err(self, rc):
        try:
            s = self._lib.gfx1010_attn2_error_string(rc)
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

    def attention_into(self, q, k, v, out,
                       causal=False, qpos_offset=0,
                       scale=None):
        # Caller-supplied output: out must already
        # be a [rows, sq, d] FP16 or FP32 tensor on
        # the pinned device; it is written in place
        # and returned. The kernel launch is the
        # only work done here -- no allocation --
        # which is what timing loops should call.
        # The kernel's pointer arithmetic assumes a
        # contiguous [rows, seq, d] layout for every
        # tensor, so q, k, v and out must ALL be
        # contiguous: a non-contiguous tensor is
        # rejected with ValueError, never silently
        # copied (a copy of out would leave the
        # caller's tensor unwritten). For causal
        # attention qpos_offset must be >= 0, so
        # every query position sees at least one
        # key; a negative offset is rejected before
        # any launch.
        self._check_tensor(q, "q")
        self._check_tensor(k, "k")
        self._check_tensor(v, "v")
        for _t, _name in ((q, "q"), (k, "k"),
                          (v, "v")):
            if not _t.is_contiguous():
                raise ValueError(
                    "%s must be contiguous "
                    "[rows, seq, d]; got a "
                    "non-contiguous tensor (no silent "
                    "copy is made)" % _name)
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
        if rows < 1 or sq < 1 or skv < 1:
            raise ValueError(
                "rows, sq and skv must all be >= 1, "
                "got rows=%d sq=%d skv=%d"
                % (rows, sq, skv))
        if causal and int(qpos_offset) < 0:
            raise ValueError(
                "qpos_offset must be >= 0 for causal "
                "attention, got %d"
                % int(qpos_offset))
        if d < 1 or d > _MAX_D:
            raise ValueError(
                "head_dim %d outside 1..%d"
                % (d, _MAX_D))
        if not isinstance(out, torch.Tensor):
            raise TypeError("out is not a torch tensor")
        if out.dtype not in (torch.float16,
                             torch.float32):
            raise TypeError(
                "out must be FP16 or FP32, got %s"
                % (out.dtype,))
        if not out.is_cuda:
            raise TypeError("out is not on a HIP device")
        oidx = out.device.index
        if oidx is None:
            oidx = torch.cuda.current_device()
        if oidx != self.device_index:
            raise RuntimeError(
                "out is on device %s, not the pinned "
                "gfx1010 device %s"
                % (oidx, self.device_index))
        if tuple(out.shape) != (rows, sq, d):
            raise ValueError(
                "out must be [rows, sq, d] = %s, got "
                "shape %s"
                % ((rows, sq, d), tuple(out.shape)))
        if not out.is_contiguous():
            raise ValueError(
                "out must be contiguous "
                "[rows, sq, d]; got a non-contiguous "
                "tensor (it is written in place, so "
                "no silent copy is made)")
        out_dtype = out.dtype
        if scale is None:
            scale = 1.0 / math.sqrt(float(d))
        stream = torch.cuda.current_stream(
            self.device_index).cuda_stream
        rc = self._lib.gfx1010_attn2_launch(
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
                "gfx1010_attn2_launch rc=%d (%s)"
                % (rc, self._err(rc)))
        return out

    def attention(self, q, k, v, causal=False,
                  qpos_offset=0, scale=None,
                  out_dtype=None):
        # Allocating wrapper over attention_into:
        # validates out_dtype, allocates the output
        # once for this call, and delegates. Timing
        # code should call attention_into directly
        # with a pre-allocated output.
        if out_dtype is None:
            out_dtype = torch.float16
        if out_dtype not in (torch.float16,
                             torch.float32):
            raise ValueError(
                "out_dtype must be FP16 or FP32")
        if not isinstance(q, torch.Tensor) \
                or q.dim() != 3:
            raise ValueError(
                "q must be a [rows, sq, d] tensor")
        dev = torch.device("cuda", self.device_index)
        out = torch.empty(
            (int(q.shape[0]), int(q.shape[1]),
             int(q.shape[2])), dtype=out_dtype,
            device=dev)
        return self.attention_into(
            q, k, v, out, causal=causal,
            qpos_offset=qpos_offset, scale=scale)
