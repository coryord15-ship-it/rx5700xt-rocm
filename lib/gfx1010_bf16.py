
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

