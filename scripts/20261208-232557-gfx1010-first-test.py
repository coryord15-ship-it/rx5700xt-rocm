# gfx1010-first-test.py
#
# Joe Link job: FIRST hardware test of AMD's prebuilt
# TheRock nightly ROCm packages on Cory's RX 5700 XT
# (gfx1010 / RDNA1) -- the card AMD dropped from the
# supported list. The nightlies are CI-built for
# gfx101X every night but, per TheRock's own CI matrix
# ("Nightly-only build, no tests"), have never been
# run on real 5700 XT hardware. This job is that first
# run: install the pinned nightly into an isolated
# venv, prove the stack sees and computes on the
# gfx1010 device specifically, then take the rocBLAS
# default-pick baseline at LLM-ish GEMM shapes (the
# gfx1010 GEMM story is rocBLAS and its fallback
# Tensile set -- hipBLASLt is excluded for gfx1010
# by design in TheRock's target definition).
#
# STAGED Nov 30, 2026, ahead of install day: Cory has
# NOT put the 5700 XT back in the PC yet. The hardware
# preflight below runs FIRST, before anything else:
# if no 5700-series adapter is enumerated, the job
# logs "5700 XT not installed - nothing tested" and
# exits 0 having created nothing, installed nothing,
# and run nothing. The guard is load-bearing -- the
# PC's resident card is a 9070 XT (gfx1201), and this
# job must never silently test the wrong card. Every
# GPU stage re-proves the gfx1010 identity itself
# (HIP device name, torch gcnArchName) before it
# computes anything.
#
# Pins (confirmed live from the index on Nov 30,
# 2026, by fetching every project page and parsing
# the wheel filenames; win_amd64 wheels exist for
# every pinned package):
#   index: https://rocm.nightlies.amd.com
#          /whl-multi-arch/
#   rocm (meta sdist) ......... 10.1.0a20260822
#   rocm-sdk-core ............. 10.1.0a20260822
#   rocm-sdk-libraries ........ 10.1.0a20260822
#   rocm-sdk-devel ............ 10.1.0a20260822
#   rocm-sdk-device-gfx1010 ... 10.1.0a20260822
#   torch ..................... 2.15.0a0
#                                 +rocm10.1.0a20260822
#   amd-torch-device-gfx1010 .. 2.15.0a0
#                                 +rocm10.1.0a20260822
# The rocm meta sdist's own requires.txt confirms
# rocm[libraries,devel,device-gfx1010] resolves to
# exactly the pinned sdk packages above. torch is
# named explicitly in the install command so the
# resolution never depends on the device package's
# internal pins.
#
# Install-route note (verified empirically from the
# build VM, Nov 30, 2026): this index is a true
# PEP 503 simple index (a root page of project links,
# one page per project listing its wheels). pip
# resolves it via --index-url (proven: pip index
# versions lists 10.1.0a20260822). --find-links
# pointed at the index ROOT finds NOTHING ("from
# versions: none") because pip does not traverse
# project pages from a find-links root -- the mirror
# image of this morning's fix-test failure, where
# the CI page was a flat file listing that needed
# --find-links and had no project pages for
# --index-url to read. The flag must match the page
# structure; here the structure is PEP 503, so the
# install uses --index-url. (--find-links does work
# against an individual project page -- proven by
# downloading the device-gfx1010 wheel that way --
# but a root-level PEP 503 traversal is the clean
# route for a 7-package pinned install.)
#
# Method:
#   Phase P  hardware preflight (see above)
#   Phase 0  clean-machine gate (Bob's rule)
#   Phase 1  install the pinned nightly into an
#            isolated venv (production untouched;
#            rebuilt from scratch unless a marker-
#            validated venv for these exact pins
#            already exists), verify versions + DLL
#            payload
#   Phase 2  gate again (PRE-SMOKE)
#   Phase 3  smoke chain, each stage reported
#            separately -- partial success is a
#            finding, this is the first hardware run
#            these nightlies have ever had:
#              (a) rocminfo (or the venv's agent
#                  enumerator) lists gfx1010
#              (b) HIP initializes on the gfx1010
#                  device specifically
#              (c) rocBLAS GEMM via the stack's own
#                  rocblas.dll (ctypes): FP32 + FP16
#                  correctness vs a CPU reference,
#                  plus a BF16 probe (RDNA1 may not
#                  support it -- record what the
#                  stack says, never force it)
#              (d) torch matmul on the gfx1010 device,
#                  gcnArchName asserted in output
#            Provenance guards as in the fix test:
#            loaded DLL paths inside the venv under
#            test, loaded sha256 == installed sha256,
#            for rocblas.dll and amdhip64.
#   Phase 4  baseline sweep (only if the smoke chain
#            passes): rocBLAS default-pick GEMM TF,
#            M in {320, 640, 768, 896, 1024, 2048},
#            N = K = 4096, FP16 (+ BF16 only if the
#            probe passed), GPU-event timing, median
#            of 11 runs of 3 -- the fallback-selection
#            baseline.
#   Phase 5  final gate; if it fails, the sweep
#            numbers are DISCARDED (kept out of the
#            results file) -- the smoke findings
#            stand, they are not numbers.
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

SMOKE_TIMEOUT_S = 1800
SWEEP_TIMEOUT_S = 3600
PIP_TIMEOUT_S = 3600

# ---------------- smoke child script ----------------
# Stages (b) HIP, (c) rocBLAS, (d) torch. Each stage
# is self-contained, records its own result into the
# results JSON (flushed after every stage, so a hard
# crash still leaves the earlier stages on disk), and
# no stage's failure stops the later stages from
# being attempted -- partial success is the finding.

SMOKE_CHILD_CODE = r'''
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
# (gemm_ex produced correct, reference-checked
# results with exactly these): f16_r = 150,
# f32_r = 151, passed for both the data types and
# the compute type. bf16_r = 162 continues the same
# enum block; the BF16 probe below is gated on a
# correctness check vs a CPU reference, so a wrong
# or unsupported value records as "not usable",
# never as a pass.
ROC_F16_R = 150
ROC_F32_R = 151
ROC_BF16_R = 162
ROC_OP_N = 111
ROC_ALGO_STD = 0
ROC_ALGO_IDX = 1

HIPM_H2D = 1
HIPM_D2H = 2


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
    """Find rocblas.dll / amdhip64*.dll under this
    venv's site-packages (pattern proven by
    combined-grid-cache.py). Returns dict with the
    chosen paths (sorted-first hit) and bin dirs."""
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
        "rocblas_all": roc_hits,
        "hip": (hip_hits[0] if hip_hits else None),
        "hip_all": hip_hits,
        "bin_dirs": bin_dirs,
        "rocblas_under": (under(roc_hits[0])
                          if roc_hits else False),
        "hip_under": (under(hip_hits[0])
                      if hip_hits else False),
    }


def provenance(dll_path):
    """Load-by-full-path provenance: the module this
    process actually loaded must live at dll_path and
    hash identically to the installed file."""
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
        self._pci_fn = None
        try:
            fn = lib.hipDeviceGetPCIBusId
            fn.restype = ctypes.c_int
            fn.argtypes = [ctypes.c_char_p, ctypes.c_int,
                           ctypes.c_int]
            self._pci_fn = fn
        except Exception:
            self._pci_fn = None

    def err(self, rc):
        return rc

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
                name = raw.raw[:256].split(
                    b"\x00")[0]
                if name:
                    return name.decode(
                        "utf-8", "replace")
        return None

    def pci_bus_id(self, idx):
        if self._pci_fn is None:
            return None
        buf = ctypes.create_string_buffer(64)
        rc = self._pci_fn(buf, 64, idx)
        if rc == 0 and buf.value:
            return buf.value.decode("utf-8", "replace")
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
        self._alpha = ctypes.c_float(1.0)
        self._beta = ctypes.c_float(0.0)
        self._pa = ctypes.cast(
            ctypes.byref(self._alpha), VP)
        self._pb = ctypes.cast(
            ctypes.byref(self._beta), VP)

    def gemm_ex(self, m, n, k, a_ptr, b_ptr, c_ptr,
                dtype_enum):
        VP = ctypes.c_void_p
        return self.lib.rocblas_gemm_ex(
            self.handle, ROC_OP_N, ROC_OP_N, m, n, k,
            self._pa, VP(a_ptr), dtype_enum, m,
            VP(b_ptr), dtype_enum, k, self._pb,
            VP(c_ptr), dtype_enum, m,
            VP(c_ptr), dtype_enum, m,
            ROC_F32_R, ROC_ALGO_STD, 0, 0)


def signed_pair(np, m, k, n, seed):
    rng = np.random.default_rng(seed)
    a = (rng.integers(0, 2, size=(m, k),
                      dtype=np.int8) * 2 - 1)
    b = (rng.integers(0, 2, size=(k, n),
                      dtype=np.int8) * 2 - 1)
    return (a.astype(np.float32) / 128.0,
            b.astype(np.float32) / 128.0)


def to_colmajor_bytes(np, mat_f32, np_dtype):
    """Row-major numpy (r, c) -> bytes holding the
    same matrix in column-major order (the transpose
    flattened in C order), cast to np_dtype."""
    t = np.ascontiguousarray(mat_f32.T)
    return t.astype(np_dtype).tobytes()


def bf16_bytes(np, mat_f32):
    u = (mat_f32.astype(np.float32).view(np.uint32)
         >> 16).astype(np.uint16)
    t = np.ascontiguousarray(u.T)
    return t.tobytes()


def bf16_to_f32(np, raw_u16):
    return (raw_u16.astype(np.uint32) << 16).view(
        np.float32)


def main():
    env_dir = sys.argv[1]
    out_path = sys.argv[2]
    expect_root = Path(env_dir).resolve()
    log("smoke child env_dir=%s" % env_dir)
    state = {"env_dir": env_dir, "stages": {}}

    def save():
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1)
        os.replace(tmp, out_path)

    def record(stage, result):
        state["stages"][stage] = result
        save()
        log("stage %s: %s" % (stage, result.get(
            "status")))

    disc = discover(expect_root)
    log("rocblas.dll: %s" % disc["rocblas"])
    log("amdhip64: %s" % disc["hip"])
    state["discovery"] = {
        "rocblas": disc["rocblas"],
        "rocblas_all": disc["rocblas_all"],
        "hip": disc["hip"],
        "hip_all": disc["hip_all"],
        "bin_dirs": disc["bin_dirs"]}
    save()
    if not disc["rocblas"] or not disc["hip"]:
        record("fatal", {
            "status": "fail",
            "detail": "rocblas.dll or amdhip64*.dll "
                      "not found under the venv"})
        return 14
    if not disc["rocblas_under"] or not disc["hip_under"]:
        record("fatal", {
            "status": "fail",
            "detail": "a stack DLL resolved outside "
                      "the venv under test"})
        return 14
    tl = os.path.join(os.path.dirname(disc["rocblas"]),
                      "rocblas", "library")
    if os.path.isdir(tl):
        os.environ.setdefault(
            "ROCBLAS_TENSILE_LIBPATH", tl)
        log("ROCBLAS_TENSILE_LIBPATH: %s" % tl)

    import numpy as np

    hip = None
    dev_idx = None
    dev_list = []

    # ---------- stage (b): HIP init on gfx1010 ----
    try:
        hip = Hip(disc["hip"])
        info, ok = provenance(disc["hip"])
        state.setdefault("provenance", {})[
            "amdhip64"] = info
        save()
        if not ok:
            record("hip", {"status": "fail",
                           "detail": "amdhip64 "
                                     "provenance: %s"
                                     % info})
            hip = None
            raise _SkipStage
        rc = hip.lib.hipInit(0)
        if rc != 0:
            record("hip", {"status": "fail",
                           "detail": "hipInit rc=%d"
                                     % rc})
            hip = None
            raise _SkipStage
        cnt = ctypes.c_int(0)
        rc = hip.lib.hipGetDeviceCount(
            ctypes.byref(cnt))
        if rc != 0 or cnt.value < 1:
            record("hip", {
                "status": "fail",
                "detail": "hipGetDeviceCount rc=%d "
                          "count=%d" % (rc, cnt.value)})
            hip = None
            raise _SkipStage
        for i in range(cnt.value):
            nm = hip.device_name(i)
            dev_list.append({
                "index": i, "name": nm,
                "pci": hip.pci_bus_id(i)})
            log("  HIP device %d: %s (pci %s)"
                % (i, nm, dev_list[-1]["pci"]))
        for d in dev_list:
            if d["name"] and "5700" in d["name"]:
                dev_idx = d["index"]
                break
        if dev_idx is None:
            record("hip", {
                "status": "fail",
                "detail": "no HIP device named 5700; "
                          "devices: %s" % dev_list,
                "devices": dev_list})
            hip = None
            raise _SkipStage
        rc = hip.lib.hipSetDevice(dev_idx)
        if rc != 0:
            record("hip", {"status": "fail",
                           "detail": "hipSetDevice"
                                     "(%d) rc=%d"
                                     % (dev_idx, rc),
                           "devices": dev_list})
            hip = None
            raise _SkipStage
        probe = hip.malloc(1 << 20)
        hip.free(probe)
        rc = hip.lib.hipDeviceSynchronize()
        if rc != 0:
            record("hip", {"status": "fail",
                           "detail": "hipDeviceSync "
                                     "rc=%d" % rc,
                           "devices": dev_list})
            hip = None
            raise _SkipStage
        record("hip", {
            "status": "pass",
            "device_index": dev_idx,
            "device_name": dev_list[dev_idx]["name"],
            "pci": dev_list[dev_idx]["pci"],
            "devices": dev_list})
    except _SkipStage:
        pass
    except Exception as e:
        record("hip", {"status": "fail",
                       "detail": "exception: %r" % (e,),
                       "devices": dev_list})
        hip = None

    # ---------- stage (c): rocBLAS GEMM -----------
    try:
        if hip is None:
            record("rocblas", {
                "status": "fail",
                "detail": "HIP stage did not produce a "
                          "usable runtime"})
            raise _SkipStage
        rb = Rocblas(disc["rocblas"])
        info, ok = provenance(disc["rocblas"])
        state.setdefault("provenance", {})[
            "rocblas.dll"] = info
        save()
        if not ok:
            record("rocblas", {
                "status": "fail",
                "detail": "rocblas.dll provenance: %s"
                          % info})
            raise _SkipStage

        def run_gemm(dtype_enum, m, n, k, a_bytes,
                     b_bytes, elem_bytes):
            da = hip.malloc(len(a_bytes))
            db = hip.malloc(len(b_bytes))
            dc = hip.malloc(m * n * elem_bytes)
            try:
                hip.h2d(da, a_bytes)
                hip.h2d(db, b_bytes)
                rc = rb.gemm_ex(m, n, k, da.value,
                                db.value, dc.value,
                                dtype_enum)
                if rc != 0:
                    return rc, None
                rc2 = hip.lib.hipDeviceSynchronize()
                if rc2 != 0:
                    return rc2, None
                return 0, hip.d2h(dc, m * n * elem_bytes)
            finally:
                hip.free(da)
                hip.free(db)
                hip.free(dc)

        sub = {}
        m = n = k = 128
        a_f, b_f = signed_pair(np, m, k, n, 20261130)
        ref = a_f @ b_f
        ref_max = float(np.max(np.abs(ref)))

        rc, raw = run_gemm(
            ROC_F32_R, m, n, k,
            to_colmajor_bytes(np, a_f, np.float32),
            to_colmajor_bytes(np, b_f, np.float32), 4)
        if rc != 0:
            sub["fp32"] = {"status": "error",
                           "rocblas_status": rc}
        else:
            got = np.frombuffer(
                raw, dtype=np.float32).reshape(
                (m, n), order="F")
            md = float(np.max(np.abs(got - ref)))
            sub["fp32"] = {
                "status": ("pass" if md <= 1e-4 + 1e-3
                           * ref_max else "wrong"),
                "max_abs_diff": md}
        log("  rocblas fp32: %s" % sub["fp32"])

        rc, raw = run_gemm(
            ROC_F16_R, m, n, k,
            to_colmajor_bytes(np, a_f, np.float16),
            to_colmajor_bytes(np, b_f, np.float16), 2)
        if rc != 0:
            sub["fp16"] = {"status": "error",
                           "rocblas_status": rc}
        else:
            got = np.frombuffer(
                raw, dtype=np.float16).astype(
                np.float32).reshape((m, n), order="F")
            md = float(np.max(np.abs(got - ref)))
            sub["fp16"] = {
                "status": ("pass" if md <= 1e-3 + 2e-2
                           * ref_max else "wrong"),
                "max_abs_diff": md}
        log("  rocblas fp16: %s" % sub["fp16"])

        rc, raw = run_gemm(
            ROC_BF16_R, m, n, k,
            bf16_bytes(np, a_f), bf16_bytes(np, b_f), 2)
        if rc != 0:
            sub["bf16"] = {"status": "unsupported",
                           "rocblas_status": rc}
        else:
            got = bf16_to_f32(np, np.frombuffer(
                raw, dtype=np.uint16)).reshape(
                (m, n), order="F")
            md = float(np.max(np.abs(got - ref)))
            sub["bf16"] = {
                "status": ("pass" if md <= 1e-3 + 2e-2
                           * ref_max else "wrong"),
                "max_abs_diff": md}
        log("  rocblas bf16 probe: %s" % sub["bf16"])

        passed = (sub.get("fp16", {}).get("status")
                  == "pass")
        record("rocblas", {
            "status": "pass" if passed else "fail",
            "detail": "pass bar is the FP16 GEMM; "
                      "FP32 and BF16 outcomes are "
                      "recorded as found",
            "sub": sub})
    except _SkipStage:
        pass
    except Exception as e:
        record("rocblas", {"status": "fail",
                           "detail": "exception: %r"
                                     % (e,)})

    # ---------- stage (d): torch ------------------
    try:
        import torch
        tfile = Path(torch.__file__).resolve()
        try:
            tfile.relative_to(expect_root)
            under = True
        except ValueError:
            under = False
        if not under:
            record("torch", {
                "status": "fail",
                "detail": "torch resolved outside the "
                          "venv: %s" % tfile})
            raise _SkipStage
        if not torch.cuda.is_available():
            record("torch", {
                "status": "fail",
                "detail": "torch.cuda.is_available() "
                          "is False",
                "torch_version": torch.__version__})
            raise _SkipStage
        devs = []
        tidx = None
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            arch = getattr(props, "gcnArchName", None)
            devs.append({"index": i,
                         "name": props.name,
                         "gcnArchName": arch})
            log("  torch device %d: %s arch %s"
                % (i, props.name, arch))
            if arch and "gfx1010" in arch:
                tidx = i
        if tidx is None:
            record("torch", {
                "status": "fail",
                "detail": "torch sees no gfx1010 "
                          "device",
                "torch_version": torch.__version__,
                "devices": devs})
            raise _SkipStage
        torch.cuda.set_device(tidx)
        dev = "cuda:%d" % tidx
        a = torch.randn(256, 256, device=dev)
        b = torch.randn(256, 256, device=dev)
        c = a @ b
        torch.cuda.synchronize()
        refc = (a.cpu().double() @ b.cpu().double())
        md = float((c.cpu().double()
                    - refc).abs().max())
        record("torch", {
            "status": "pass" if md < 0.05 else "fail",
            "torch_version": torch.__version__,
            "hip_version": torch.version.hip,
            "device_index": tidx,
            "device_name": devs[tidx]["name"],
            "gcnArchName": devs[tidx]["gcnArchName"],
            "matmul_max_abs_diff_vs_fp64": md,
            "devices": devs})
    except _SkipStage:
        pass
    except Exception as e:
        record("torch", {"status": "fail",
                         "detail": "exception: %r"
                                   % (e,)})

    st = state["stages"]
    codes = {"hip": 21, "rocblas": 22, "torch": 23}
    for stage in ("hip", "rocblas", "torch"):
        if st.get(stage, {}).get("status") != "pass":
            log("smoke child done: first failing "
                "stage %s" % stage)
            return codes[stage]
    log("smoke child done: all stages pass")
    return 0


class _SkipStage(Exception):
    pass


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(13)
'''

# ---------------- sweep child script ----------------
# rocBLAS default-pick baseline. Re-proves everything
# itself (discovery, provenance, HIP device identity)
# and re-probes BF16 before including it.

SWEEP_CHILD_CODE = r'''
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

ROC_F16_R = 150
ROC_F32_R = 151
ROC_BF16_R = 162
ROC_OP_N = 111
ROC_ALGO_STD = 0
ROC_ALGO_IDX = 1

HIPM_H2D = 1
HIPM_D2H = 2

SHAPES = [320, 640, 768, 896, 1024, 2048]
N = 4096
K = 4096
SEED = 20261130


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
                dtype_enum):
        VP = ctypes.c_void_p
        return self.lib.rocblas_gemm_ex(
            self.handle, ROC_OP_N, ROC_OP_N, m, n, k,
            self._pa, VP(a_ptr), dtype_enum, m,
            VP(b_ptr), dtype_enum, k, self._pb,
            VP(c_ptr), dtype_enum, m,
            VP(c_ptr), dtype_enum, m,
            ROC_F32_R, ROC_ALGO_STD, 0, 0)

    def solution_count(self, m, n, k, a_ptr, b_ptr,
                       c_ptr, dtype_enum):
        """Number of candidate solutions rocBLAS
        reports for this shape (the fallback set's
        size). Informational only; None if the query
        is unavailable or errors."""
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
            return int(cnt.value)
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


def bf16_bytes(np, mat_f32):
    u = (mat_f32.astype(np.float32).view(np.uint32)
         >> 16).astype(np.uint16)
    t = np.ascontiguousarray(u.T)
    return t.tobytes()


def bf16_to_f32(np, raw_u16):
    return (raw_u16.astype(np.uint32) << 16).view(
        np.float32)


def median(vals):
    s = sorted(vals)
    return s[len(s) // 2]


def main():
    env_dir = sys.argv[1]
    out_path = sys.argv[2]
    expect_root = Path(env_dir).resolve()
    log("sweep child env_dir=%s" % env_dir)
    state = {"env_dir": env_dir, "records": []}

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

    def run_gemm(dtype_enum, m, n, k, a_bytes, b_bytes,
                 elem_bytes):
        da = hip.malloc(len(a_bytes))
        db = hip.malloc(len(b_bytes))
        dc = hip.malloc(m * n * elem_bytes)
        try:
            hip.h2d(da, a_bytes)
            hip.h2d(db, b_bytes)
            rc = rb.gemm_ex(m, n, k, da.value,
                            db.value, dc.value,
                            dtype_enum)
            if rc != 0:
                return rc, None
            rc2 = hip.lib.hipDeviceSynchronize()
            if rc2 != 0:
                return rc2, None
            return 0, hip.d2h(dc, m * n * elem_bytes)
        finally:
            hip.free(da)
            hip.free(db)
            hip.free(dc)

    # BF16 re-probe (small, correctness-gated)
    pm = pn = pk = 128
    pa_f, pb_f = signed_pair(np, pm, pk, pn, SEED)
    pref = pa_f @ pb_f
    pref_max = float(np.max(np.abs(pref)))
    rc, raw = run_gemm(ROC_BF16_R, pm, pn, pk,
                       bf16_bytes(np, pa_f),
                       bf16_bytes(np, pb_f), 2)
    bf16_ok = False
    bf16_note = None
    if rc != 0:
        bf16_note = "rocblas status %d" % rc
    else:
        got = bf16_to_f32(np, np.frombuffer(
            raw, dtype=np.uint16)).reshape(
            (pm, pn), order="F")
        md = float(np.max(np.abs(got - pref)))
        bf16_ok = md <= 1e-3 + 2e-2 * pref_max
        bf16_note = "max_abs_diff %.3e (%s)" % (
            md, "correct" if bf16_ok else "WRONG")
    state["bf16_probe"] = {"ok": bf16_ok,
                           "note": bf16_note}
    save()
    log("bf16 probe: ok=%s (%s)" % (bf16_ok, bf16_note))

    plan = [("fp16", ROC_F16_R, np.float16)]
    if bf16_ok:
        plan.append(("bf16", ROC_BF16_R, None))

    for dname, enum, np_dtype in plan:
        for m in SHAPES:
            a_f, b_f = signed_pair(np, m, K, N,
                                   SEED + m)
            if np_dtype is not None:
                a_bytes = to_colmajor_bytes(
                    np, a_f, np_dtype)
                b_bytes = to_colmajor_bytes(
                    np, b_f, np_dtype)
            else:
                a_bytes = bf16_bytes(np, a_f)
                b_bytes = bf16_bytes(np, b_f)
            del a_f, b_f
            da = hip.malloc(len(a_bytes))
            db = hip.malloc(len(b_bytes))
            dc = hip.malloc(m * N * 2)
            try:
                hip.h2d(da, a_bytes)
                hip.h2d(db, b_bytes)
                del a_bytes, b_bytes

                def call():
                    rc = rb.gemm_ex(
                        m, N, K, da.value, db.value,
                        dc.value, enum)
                    if rc != 0:
                        raise RuntimeError(
                            "gemm_ex rc=%d" % rc)

                for _ in range(10):
                    for _ in range(3):
                        call()
                hip.lib.hipDeviceSynchronize()
                times = []
                for _ in range(11):
                    times.append(hip.time_calls(
                        call, 3))
                med = median(times)
                nsol = rb.solution_count(
                    m, N, K, da.value, db.value,
                    dc.value, enum)
            finally:
                hip.free(da)
                hip.free(db)
                hip.free(dc)
            flops = 2.0 * m * N * K
            tf = flops / (med / 1e3) / 1e12
            rec = {"dtype": dname, "m": m,
                   "median_ms": med, "tf": tf,
                   "nsolutions": nsol}
            state["records"].append(rec)
            save()
            log("  %s M=%d: %.1f TF (median %.3f ms, "
                "solutions %s)"
                % (dname, m, tf, med, nsol))
    log("sweep child done: %d records"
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


# ---------------- rocminfo stage (a) ----------------


def rocminfo_stage():
    """Run the venv's rocminfo (or agent enumerator)
    and check it lists gfx1010. Returns a stage dict.
    A stack that ships no enumerator at all records
    skipped_no_tool -- identity then rests on the HIP
    and torch stages, which assert it independently.
    A tool that runs but does not list gfx1010 is a
    hard fail: the stack cannot see the card."""
    site = test_site_packages()
    if site is None:
        return {"status": "fail",
                "detail": "no site-packages located"}
    tool = None
    for pat in ("**/rocminfo.exe",
                "**/rocm_agent_enumerator*.exe",
                "**/rocminfo",
                "**/rocm_agent_enumerator*"):
        hits = sorted(str(p) for p in site.glob(pat))
        if hits:
            tool = hits[0]
            break
    if tool is None:
        log("  no rocminfo / agent enumerator shipped "
            "in this stack")
        return {"status": "skipped_no_tool",
                "detail": "no rocminfo or "
                          "rocm_agent_enumerator found "
                          "under the test venv"}
    log("  enumerator: %s" % tool)
    bin_dirs = sorted(
        str(p) for p in site.glob("_rocm_sdk*/bin")
        if p.is_dir())
    env = dict(os.environ)
    if bin_dirs:
        env["PATH"] = os.pathsep.join(
            bin_dirs + [env.get("PATH", "")])
    try:
        rc, out, err = run_quiet([tool], timeout_s=180)
    except Exception as e:
        return {"status": "fail",
                "detail": "enumerator raised: %r" % (e,),
                "tool": tool}
    text = (out or "") + (err or "")
    for line in text.splitlines():
        log("  | " + line)
    hits = [ln.strip() for ln in text.splitlines()
            if "gfx1010" in ln][:8]
    if hits:
        return {"status": "pass", "tool": tool,
                "gfx1010_lines": hits,
                "mentions_5700": "5700" in text}
    return {"status": "fail", "tool": tool,
            "detail": "enumerator ran (rc=%d) but did "
                      "not list gfx1010" % rc}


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
    lines.append("GFX1010 FIRST TEST -- SUMMARY")
    lines.append("run dir: %s" % RUN_DIR)
    pf = results.get("preflight") or {}
    lines.append("preflight: %s" % pf.get("status"))
    for a in pf.get("adapters", []):
        lines.append("  adapter: %s" % a.get("name"))
    lines.append("gates: %s" % results.get("gates"))
    inst = results.get("install") or {}
    lines.append("install: %s" % inst.get("status"))
    stages = results.get("stages") or {}
    for name in ("rocminfo", "hip", "rocblas", "torch"):
        st = stages.get(name) or {}
        lines.append("stage %s: %s" % (
            name, st.get("status")))
    sweep = results.get("sweep")
    if sweep:
        for r in sweep.get("records", []):
            lines.append("  sweep %s M=%d: %.1f TF "
                         "(solutions %s)"
                         % (r["dtype"], r["m"], r["tf"],
                            r.get("nsolutions")))
        lines.append("bf16 probe: %s"
                     % sweep.get("bf16_probe"))
    if results.get("sweep_discarded"):
        lines.append("sweep: DISCARDED (END gate "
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
    log("GFX1010 FIRST TEST -- RX 5700 XT on the "
        "TheRock multi-arch nightly")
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
        "gates": {}, "install": {}, "stages": {},
        "sweep": None, "sweep_discarded": False,
        "verdict": None}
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

    gates["PRE-SMOKE"] = gate("PRE-SMOKE")
    if not gates["PRE-SMOKE"]:
        log("PRE-SMOKE GATE FAILED -- aborting "
            "before the smoke chain")
        results["verdict"] = "aborted: PRE-SMOKE gate"
        write_results(results)
        return 1

    log("")
    log("== PHASE 3: smoke chain ==")
    log("-- stage (a) rocminfo --")
    results["stages"]["rocminfo"] = rocminfo_stage()
    log("  stage (a): %s"
        % results["stages"]["rocminfo"].get("status"))

    log("-- stages (b) HIP, (c) rocBLAS, (d) torch --")
    rc, smoke = run_child(SMOKE_CHILD_CODE,
                          "smoke-child.py",
                          "smoke-results.json",
                          SMOKE_TIMEOUT_S)
    if smoke is not None:
        for name in ("hip", "rocblas", "torch"):
            if name in smoke.get("stages", {}):
                results["stages"][name] = \
                    smoke["stages"][name]
        results["smoke_child"] = {
            "rc": rc,
            "discovery": smoke.get("discovery"),
            "provenance": smoke.get("provenance")}
    else:
        log("smoke child produced no results "
            "(rc=%s)" % rc)
    for name in ("hip", "rocblas", "torch"):
        if name not in results["stages"]:
            results["stages"][name] = {
                "status": "fail",
                "detail": "smoke child did not report "
                          "this stage (rc=%s)" % rc}
        log("  stage %s: %s"
            % (name, results["stages"][name].get(
                "status")))

    st = results["stages"]
    chain_ok = (
        st["hip"].get("status") == "pass"
        and st["rocblas"].get("status") == "pass"
        and st["torch"].get("status") == "pass"
        and st["rocminfo"].get("status") in (
            "pass", "skipped_no_tool"))
    if not chain_ok:
        log("SMOKE CHAIN INCOMPLETE -- the stage "
            "results above are the finding; no sweep")
        results["verdict"] = "smoke chain incomplete"
        write_results(results)
        return 1
    log("SMOKE CHAIN PASSED -- the nightly stack "
        "runs on real gfx1010 hardware")

    log("")
    log("== PHASE 4: baseline sweep (rocBLAS "
        "default pick) ==")
    rc, sweep = run_child(SWEEP_CHILD_CODE,
                          "sweep-child.py",
                          "sweep-results.json",
                          SWEEP_TIMEOUT_S)
    if rc != 0 or sweep is None or \
            not sweep.get("records"):
        log("SWEEP FAILED (rc=%s)" % rc)
        results["verdict"] = "sweep failed"
        write_results(results)
        return 1
    results["sweep"] = sweep

    gates["END"] = gate("END")
    if not gates["END"]:
        log("END GATE FAILED -- discarding the "
            "sweep numbers; smoke findings stand")
        sweep_raw = RUN_DIR / "sweep-results.json"
        if sweep_raw.exists():
            sweep_raw.unlink()
            log("removed %s so the discarded sweep "
                "numbers persist nowhere" % sweep_raw)
        results["sweep"] = None
        results["sweep_discarded"] = True
        results["sweep_child_rc"] = rc
        results["verdict"] = ("smoke passed; sweep "
                              "discarded by END gate")
        write_results(results)
        return 1

    results["verdict"] = "full pass"
    log("")
    log("== SUMMARY ==")
    write_results(results)
    log("JOB DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
