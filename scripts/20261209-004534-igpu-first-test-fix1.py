# igpu-first-test.py
#
# Joe Link job: FIRST hardware test of AMD's prebuilt
# TheRock nightly ROCm packages on the integrated GPU
# of Cory's Ryzen 9 9900X3D -- the third graphics
# device in the PC, next to the resident RX 9070 XT
# (gfx1201) and the RX 5700 XT (gfx1010) this project
# proved on Dec 8, 2026. This is the gfx1010 first
# test's harness re-aimed: same gates, same provenance
# discipline, same END-gate law -- but the target is
# DISCOVERED, never assumed.
#
# Why discovery: nobody gets to hardcode what the
# iGPU's architecture is or whether the Windows ROCm
# stack exposes it at all. The discovery child
# enumerates every HIP device the stack can see
# (index, name, gcnArchName) and the target is the
# one device that is NEITHER gfx1010 NOR gfx1201.
# Zero candidates is a clean, reportable negative
# ("iGPU not exposed by the Windows ROCm stack") --
# this job reports that and stops; it never forces
# the test onto the wrong silicon. More than one
# candidate, or any device the stack cannot
# positively identify, fails closed.
#
# The two discrete cards must never receive compute.
# After discovery, the smoke and sweep children are
# launched PINNED to the target's host index
# (HIP_VISIBLE_DEVICES + ROCR_VISIBLE_DEVICES), so
# inside those children the target is the only
# visible device; each child then asserts the
# visible device's arch equals the discovered arch
# immediately before every compute stage, in the
# first test's proven style.
#
# Installs are two-phase because the device package
# depends on the discovered arch:
#   Phase 1a  stage-1 install into an isolated venv
#             (venv-igpu; the production venv and
#             the gfx1010 venv are never touched):
#             rocm meta [libraries,devel], torch,
#             numpy -- enough stack to enumerate.
#   Phase 1.5 discovery (above).
#   Phase 1b  the device packages for the DISCOVERED
#             arch from the same nightly index:
#             rocm-sdk-device-<arch> and
#             amd-torch-device-<arch>. If the index
#             carries no such project, that absence
#             is the reported finding (clean negative)
#             and the job stops. Full marker
#             validation (versions + DLL payload
#             hashes, arch recorded in the marker)
#             follows the first test's discipline;
#             a marker-validated venv for the same
#             discovered arch is reused.
#
# Pins (same index and versions as the gfx1010
# first test; win_amd64 wheels confirmed for the
# base set on Nov 30, 2026):
#   index: https://rocm.nightlies.amd.com
#          /whl-multi-arch/
#   rocm (meta sdist) ......... 10.1.0a20260822
#   rocm-sdk-core ............. 10.1.0a20260822
#   rocm-sdk-libraries ........ 10.1.0a20260822
#   rocm-sdk-devel ............ 10.1.0a20260822
#   torch ..................... 2.15.0a0
#                                 +rocm10.1.0a20260822
#   numpy ..................... 2.2.6 (pinned
#     explicitly: the nightly torch wheel does NOT
#     declare numpy -- the gfx1010 run-1 lesson)
#   rocm-sdk-device-<arch> .... 10.1.0a20260822
#   amd-torch-device-<arch> ... 2.15.0a0
#                                 +rocm10.1.0a20260822
#     (<arch> is whatever discovery finds; those two
#     projects are probed on the index before pip
#     is asked for them.)
#
# Method:
#   Phase P    hardware preflight (PowerShell
#              adapter enumeration: a Radeon adapter
#              that is neither the 5700 nor the 9070
#              must be present, else nothing is
#              tested and the job exits 0)
#   Phase 0    clean-machine gate (Bob's rule)
#   Phase 1a   stage-1 install / validated reuse
#   Phase 1.5  discovery child (unpinned, full
#              enumeration, target selection)
#   Phase 1b   device packages for the discovered
#              arch + full validation
#   Phase 2    gate again (PRE-SMOKE)
#   Phase 3    smoke chain, each stage reported
#              separately:
#                (a) rocminfo lists the discovered
#                    arch
#                (b) HIP initializes on the target
#                    device specifically (pinned
#                    child, arch asserted)
#                (c) rocBLAS GEMM via the stack's
#                    own rocblas.dll (ctypes): FP32
#                    + FP16 correctness vs a CPU
#                    reference, plus a BF16 probe
#                    (an iGPU of this class may not
#                    support it -- record what the
#                    stack says, never force it)
#                (d) torch matmul on the target
#                    device, gcnArchName asserted
#              Provenance guards as in the first
#              test: loaded DLL paths inside the
#              venv under test, loaded sha256 ==
#              installed sha256, for rocblas.dll
#              and amdhip64.
#   Phase 4    baseline sweep (only if the smoke
#              chain passes): rocBLAS default-pick
#              GEMM TF, M in {320, 640, 768, 896,
#              1024, 2048}, N = K = 4096, FP16
#              (+ BF16 only if the probe passed),
#              GPU-event timing, median of 11 runs
#              of 3. MEMORY PREFLIGHT first: the
#              iGPU carves its memory from the
#              32 GB of system RAM, so before any
#              sweep allocation the child checks
#              the device's reported memory and the
#              host's free RAM against the sweep's
#              needs with margin; if they do not
#              fit, N = K shrinks to 2048 and the
#              output says so. Never OOM the host.
#   Phase 5    final gate; if it fails, the sweep
#              numbers are DISCARDED (kept out of
#              the results file) -- the smoke
#              findings stand, they are not numbers.
# Progress is reported for the watch page as
# PROGRESS lines (label=stages in the parent and
# the smoke child, label=sweep in the sweep child).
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
import urllib.error
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ---------------- constants ----------------

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
PROD_VENV = BASE / "venv-rocm10"
TEST_ROOT = BASE / "igpu-test"
TEST_VENV = TEST_ROOT / "venv-igpu"
RUN_DIR = TEST_ROOT / ("run-" + time.strftime("%Y%m%d-%H%M%S"))
MARKER_NAME = "IGPU-PAYLOAD-MARKER.json"

INDEX_URL = "https://rocm.nightlies.amd.com/whl-multi-arch/"
ROCM_VER = "10.1.0a20260822"
TORCH_VER = "2.15.0a0+rocm10.1.0a20260822"
# numpy pinned explicitly (the gfx1010 run-1
# lesson): the nightly torch wheel does NOT declare
# numpy as a dependency, so a venv built from the
# wheel alone has none and the smoke child dies on
# import before any stage runs. 2.2.6 is carried on
# the same index.
NUMPY_VER = "2.2.6"

# The two cards that must never receive compute in
# this job, by arch and by name fragment. The target
# is whatever is left once these are excluded AND
# positively identified -- exclusion alone never
# makes a device the target.
EXCLUDED_ARCHS = ("gfx1010", "gfx1201")
EXCLUDED_NAME_BITS = ("5700", "9070")

BASE_EXPECTED_PKGS = {
    "rocm": ROCM_VER,
    "rocm-sdk-core": ROCM_VER,
    "rocm-sdk-libraries": ROCM_VER,
    "rocm-sdk-devel": ROCM_VER,
    "torch": TORCH_VER,
    "numpy": NUMPY_VER,
}
STAGE1_SPECS = [
    "rocm[libraries,devel]==%s" % ROCM_VER,
    "torch==%s" % TORCH_VER,
    "numpy==%s" % NUMPY_VER,
]


def device_pkg_names(arch):
    return ("rocm-sdk-device-%s" % arch,
            "amd-torch-device-%s" % arch)


def expected_pkgs(arch):
    pkgs = dict(BASE_EXPECTED_PKGS)
    sdk_dev, torch_dev = device_pkg_names(arch)
    pkgs[sdk_dev] = ROCM_VER
    pkgs[torch_dev] = TORCH_VER
    return pkgs


def stage2_specs(arch):
    sdk_dev, torch_dev = device_pkg_names(arch)
    return ["%s==%s" % (sdk_dev, ROCM_VER),
            "%s==%s" % (torch_dev, TORCH_VER)]


SHAPES = [320, 640, 768, 896, 1024, 2048]
SEED = 20261130

RAM_MIN_FREE_GB = 8.0
GPU_SHARED_MAX_MB = 512.0
GPU_DEDICATED_MAX_MB = 4096.0
GPU_UTIL_MAX_PCT = 15.0

LM_BASE = "http://127.0.0.1:1298"

DISCOVERY_TIMEOUT_S = 600
SMOKE_TIMEOUT_S = 1800
SWEEP_TIMEOUT_S = 3600
PIP_TIMEOUT_S = 3600

# Watch-page progress: the job's stages, in order.
# The smoke child reports 5/6/7 (hip/rocblas/torch)
# live as its stages land; the parent reports the
# rest. Latest line per label wins on the page.
STAGE_TOTAL = 8
STAGE_PREFLIGHT = 1
STAGE_INSTALL = 2
STAGE_DISCOVERY = 3
STAGE_ROCMINFO = 4
STAGE_HIP = 5
STAGE_ROCBLAS = 6
STAGE_TORCH = 7
STAGE_SWEEP = 8

# ---------------- discovery child script ----------------
# Runs UNPINNED in the test venv: enumerates every
# HIP device the stack exposes (ctypes HIP: index,
# name, PCI, arch token scanned from the device
# properties blob; torch: name, gcnArchName, total
# memory), prints each device, and selects the
# target -- the one device that is neither gfx1010
# nor gfx1201 (by arch) and neither the 5700 nor
# the 9070 (by name), with a positively discovered
# arch. Exit codes: 0 = target selected,
# 30 = clean negative (enumeration healthy, no
# candidate: the stack does not expose an iGPU),
# 31 = ambiguous (more than one candidate, an
# unidentifiable non-excluded device, or the HIP
# and torch enumerations disagree). Any other
# failure is an ordinary error exit.

DISCOVERY_CHILD_CODE = r'''
import ctypes
import glob
import json
import os
import re
import site
import struct
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

EXCLUDED_ARCHS = ("gfx1010", "gfx1201")
EXCLUDED_NAME_BITS = ("5700", "9070")
GFX_TOKEN_RE = re.compile(rb"gfx[0-9]+[a-z]*")


def log(msg=""):
    print(msg, flush=True)


def norm_arch(s):
    if not s:
        return None
    return s.split(":")[0].strip() or None


def discover_dlls(expect_root):
    """Find amdhip64*.dll under this venv's
    site-packages (the first test's discovery
    pattern). Returns the chosen path or None."""
    roots = []
    try:
        roots += site.getsitepackages()
    except Exception:
        pass
    hip_hits = []
    bin_dirs = []
    for r in roots:
        if not r or not os.path.isdir(r):
            continue
        hip_hits += [h for h in glob.glob(
            os.path.join(r, "**", "amdhip64*.dll"),
            recursive=True)
            if os.path.basename(h).lower().startswith(
                "amdhip64")]
        for hit in glob.glob(
                os.path.join(r, "_rocm_sdk*", "bin")):
            if os.path.isdir(hit):
                bin_dirs.append(hit)
    hip_hits = sorted(set(hip_hits))
    for h in hip_hits:
        bin_dirs.append(os.path.dirname(h))
    for d in sorted(set(bin_dirs)):
        try:
            os.add_dll_directory(d)
        except Exception:
            pass
    if not hip_hits:
        return None
    try:
        Path(hip_hits[0]).resolve().relative_to(
            expect_root)
    except Exception:
        return None
    return hip_hits[0]


class HipEnum:
    def __init__(self, dll_path):
        self.lib = ctypes.CDLL(dll_path)
        lib = self.lib
        lib.hipInit.restype = ctypes.c_int
        lib.hipInit.argtypes = [ctypes.c_uint]
        lib.hipGetDeviceCount.restype = ctypes.c_int
        lib.hipGetDeviceCount.argtypes = [
            ctypes.POINTER(ctypes.c_int)]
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

    def props_raw(self, idx):
        if self._props_fn is None:
            return None
        raw = ctypes.create_string_buffer(8192)
        rc = self._props_fn(
            ctypes.cast(raw, ctypes.c_void_p), idx)
        if rc != 0:
            return None
        return raw.raw

    def device_name(self, idx):
        if self._name_fn is not None:
            buf = ctypes.create_string_buffer(512)
            rc = self._name_fn(buf, 512, idx)
            if rc == 0 and buf.value:
                return buf.value.decode(
                    "utf-8", "replace")
        raw = self.props_raw(idx)
        if raw:
            name = raw[:256].split(b"\x00")[0]
            if name:
                return name.decode("utf-8", "replace")
        return None

    def arch_token(self, idx):
        """The device's gcnArchName, read without
        trusting any struct offset: the properties
        blob holds exactly two strings (the device
        name and the arch name), so scan the whole
        blob for gfx<digits> tokens. Exactly one
        distinct token = the arch; anything else
        is unidentifiable from this source."""
        raw = self.props_raw(idx)
        if not raw:
            return None
        toks = sorted(set(
            t.decode("ascii", "replace")
            for t in GFX_TOKEN_RE.findall(raw)))
        if len(toks) == 1:
            return toks[0]
        return None

    def total_mem(self, idx):
        """totalGlobalMem: the second field of
        hipDeviceProp_t, a size_t at byte offset
        256 (right after name[256]) -- stable
        across every version of the struct."""
        raw = self.props_raw(idx)
        if not raw or len(raw) < 264:
            return None
        return struct.unpack_from("<Q", raw, 256)[0]

    def pci_bus_id(self, idx):
        if self._pci_fn is None:
            return None
        buf = ctypes.create_string_buffer(64)
        rc = self._pci_fn(buf, 64, idx)
        if rc == 0 and buf.value:
            return buf.value.decode("utf-8", "replace")
        return None


def main():
    env_dir = sys.argv[1]
    out_path = sys.argv[2]
    expect_root = Path(env_dir).resolve()
    log("discovery child env_dir=%s" % env_dir)
    state = {"env_dir": env_dir, "devices": [],
             "target": None, "outcome": None,
             "detail": None}

    def save():
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1)
        os.replace(tmp, out_path)

    def finish(outcome, detail, code):
        state["outcome"] = outcome
        state["detail"] = detail
        save()
        log("discovery outcome: %s -- %s"
            % (outcome, detail))
        return code

    hip_dll = discover_dlls(expect_root)
    log("amdhip64: %s" % hip_dll)
    if not hip_dll:
        return finish(
            "error",
            "amdhip64*.dll not found under the venv",
            14)
    state["hip_dll"] = hip_dll
    save()

    hip = HipEnum(hip_dll)
    rc = hip.lib.hipInit(0)
    if rc != 0:
        return finish("error", "hipInit rc=%d" % rc, 21)
    cnt = ctypes.c_int(0)
    rc = hip.lib.hipGetDeviceCount(ctypes.byref(cnt))
    if rc != 0:
        return finish(
            "error", "hipGetDeviceCount rc=%d" % rc, 21)
    log("HIP device count: %d" % cnt.value)
    if cnt.value < 1:
        return finish(
            "negative",
            "the stack exposes no HIP devices at all",
            30)

    devices = []
    for i in range(cnt.value):
        d = {"index": i,
             "hip_name": hip.device_name(i),
             "pci": hip.pci_bus_id(i),
             "hip_arch": hip.arch_token(i),
             "total_mem_bytes": hip.total_mem(i),
             "torch_name": None, "torch_arch": None,
             "torch_total_mem_bytes": None}
        devices.append(d)
        log("  HIP device %d: %s (pci %s) arch %s "
            "mem %s"
            % (i, d["hip_name"], d["pci"],
               d["hip_arch"], d["total_mem_bytes"]))

    # torch enumeration: a cross-check and the
    # authoritative gcnArchName source when it can
    # enumerate. Its absence at this stage is
    # recorded, not fatal -- the device packages
    # are not installed yet on a first run.
    torch_info = {"available": False, "error": None,
                  "count": None}
    try:
        import torch
        tfile = Path(torch.__file__).resolve()
        try:
            tfile.relative_to(expect_root)
            under = True
        except ValueError:
            under = False
        if not under:
            torch_info["error"] = (
                "torch resolved outside the venv: %s"
                % tfile)
        elif not torch.cuda.is_available():
            torch_info["error"] = (
                "torch.cuda.is_available() is False")
        else:
            torch_info["available"] = True
            torch_info["count"] = \
                torch.cuda.device_count()
            for i in range(torch_info["count"]):
                props = torch.cuda.get_device_properties(
                    i)
                arch = norm_arch(getattr(
                    props, "gcnArchName", None))
                if i < len(devices):
                    devices[i]["torch_name"] = props.name
                    devices[i]["torch_arch"] = arch
                    devices[i][
                        "torch_total_mem_bytes"] = \
                        getattr(props, "total_memory",
                                None)
                log("  torch device %d: %s arch %s"
                    % (i, props.name, arch))
    except Exception as e:
        torch_info["error"] = "exception: %r" % (e,)
    state["torch_enumeration"] = torch_info
    state["devices"] = devices
    save()
    if torch_info["error"]:
        log("  torch enumeration unavailable: %s"
            % torch_info["error"])

    if torch_info["available"] and \
            torch_info["count"] != cnt.value:
        return finish(
            "ambiguous",
            "HIP sees %d devices but torch sees %d; "
            "refusing to guess which list is real"
            % (cnt.value, torch_info["count"]), 31)

    candidates = []
    unknowns = []
    for d in devices:
        arch = d["torch_arch"] or d["hip_arch"]
        d["arch"] = arch
        if d["torch_arch"] and d["hip_arch"] and \
                d["torch_arch"] != d["hip_arch"]:
            d["conflict"] = (
                "torch arch %s != HIP props arch %s"
                % (d["torch_arch"], d["hip_arch"]))
            unknowns.append(d)
            continue
        names = " ".join(
            x for x in (d["hip_name"], d["torch_name"])
            if x)
        excluded = (
            (arch is not None
             and arch in EXCLUDED_ARCHS)
            or any(bit in names
                   for bit in EXCLUDED_NAME_BITS))
        d["excluded"] = excluded
        if excluded:
            log("  device %d excluded (one of the "
                "known discrete cards)" % d["index"])
        elif arch is None:
            unknowns.append(d)
        else:
            candidates.append(d)
    state["devices"] = devices
    save()

    if unknowns:
        return finish(
            "ambiguous",
            "device(s) %s could not be positively "
            "identified; refusing to guess"
            % [d["index"] for d in unknowns], 31)
    if len(candidates) > 1:
        return finish(
            "ambiguous",
            "%d candidate iGPU devices found "
            "(indexes %s); expected exactly one"
            % (len(candidates),
               [d["index"] for d in candidates]), 31)
    if not candidates:
        return finish(
            "negative",
            "the Windows ROCm stack exposes only "
            "the known discrete cards %s -- no iGPU "
            "device is visible to it"
            % (sorted(set(
                d["arch"] for d in devices
                if d["arch"])),), 30)
    t = candidates[0]
    state["target"] = {
        "index": t["index"],
        "name": t["torch_name"] or t["hip_name"],
        "arch": t["arch"],
        "pci": t["pci"],
        "total_mem_bytes": (
            t["torch_total_mem_bytes"]
            or t["total_mem_bytes"])}
    save()
    return finish(
        "target",
        "target is HIP device %d: %s (%s)"
        % (t["index"], state["target"]["name"],
           t["arch"]), 0)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(13)
'''

# ---------------- smoke child script ----------------
# Stages (b) HIP, (c) rocBLAS, (d) torch. Runs PINNED
# (the parent sets HIP_VISIBLE_DEVICES and
# ROCR_VISIBLE_DEVICES to the discovered target's
# host index), so the target must be the ONLY
# visible device, at visible index 0, and its arch
# must equal the discovered arch -- asserted before
# every compute stage. Each stage is
# self-contained, records its own result into the
# results JSON (flushed after every stage, so a hard
# crash still leaves the earlier stages on disk), and
# no stage's failure stops the later stages from
# being attempted -- partial success is a finding,
# this is the first hardware run these nightlies
# have ever had on this device.

SMOKE_CHILD_CODE = r'''
import ctypes
import glob
import hashlib
import json
import os
import re
import site
import struct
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

GFX_TOKEN_RE = re.compile(rb"gfx[0-9]+[a-z]*")


def log(msg=""):
    print(msg, flush=True)


def stage_progress(done, value):
    log("PROGRESS label=stages done=%d total=8 "
        "value=%s" % (done, value))


def norm_arch(s):
    if not s:
        return None
    return s.split(":")[0].strip() or None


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

    def props_raw(self, idx):
        if self._props_fn is None:
            return None
        raw = ctypes.create_string_buffer(8192)
        rc = self._props_fn(
            ctypes.cast(raw, ctypes.c_void_p), idx)
        if rc != 0:
            return None
        return raw.raw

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

    def arch_token(self, idx):
        """The visible device's gcnArchName, scanned
        from the properties blob (the blob holds
        exactly two strings: the device name and
        the arch name). Exactly one distinct
        gfx<digits> token = the arch."""
        raw = self.props_raw(idx)
        if not raw:
            return None
        toks = sorted(set(
            t.decode("ascii", "replace")
            for t in GFX_TOKEN_RE.findall(raw)))
        if len(toks) == 1:
            return toks[0]
        return None

    def total_mem(self, idx):
        raw = self.props_raw(idx)
        if not raw or len(raw) < 264:
            return None
        return struct.unpack_from("<Q", raw, 256)[0]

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
    host_idx = int(sys.argv[3])
    expect_arch = sys.argv[4]
    expect_root = Path(env_dir).resolve()
    log("smoke child env_dir=%s host_index=%d "
        "expect_arch=%s (pinned: this child must see "
        "exactly one device)" % (env_dir, host_idx,
                                 expect_arch))
    state = {"env_dir": env_dir,
             "host_index": host_idx,
             "expect_arch": expect_arch, "stages": {}}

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
    dev_list = []

    # ---------- stage (b): HIP init on target -----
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
        if cnt.value != 1:
            record("hip", {
                "status": "fail",
                "detail": "pinning failed: this child "
                          "sees %d devices, expected "
                          "exactly 1 (the target). "
                          "Refusing to compute with "
                          "the discrete cards visible."
                          % cnt.value})
            hip = None
            raise _SkipStage
        nm = hip.device_name(0)
        arch = hip.arch_token(0)
        dev_list.append({
            "visible_index": 0, "name": nm,
            "arch": arch,
            "pci": hip.pci_bus_id(0),
            "total_mem_bytes": hip.total_mem(0)})
        log("  visible HIP device 0: %s (pci %s) "
            "arch %s" % (nm, dev_list[0]["pci"], arch))
        if arch != expect_arch:
            record("hip", {
                "status": "fail",
                "detail": "visible device arch %r "
                          "!= discovered target arch "
                          "%r; refusing to compute on "
                          "an unproven device"
                          % (arch, expect_arch),
                "devices": dev_list})
            hip = None
            raise _SkipStage
        rc = hip.lib.hipSetDevice(0)
        if rc != 0:
            record("hip", {"status": "fail",
                           "detail": "hipSetDevice"
                                     "(0) rc=%d" % rc,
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
            "device_index": host_idx,
            "visible_index": 0,
            "device_name": nm,
            "arch": arch,
            "pci": dev_list[0]["pci"],
            "devices": dev_list})
    except _SkipStage:
        pass
    except Exception as e:
        record("hip", {"status": "fail",
                       "detail": "exception: %r" % (e,),
                       "devices": dev_list})
        hip = None
    stage_progress(5, "hip-%s" % state["stages"].get(
        "hip", {}).get("status"))

    # ---------- stage (c): rocBLAS GEMM -----------
    try:
        if hip is None:
            record("rocblas", {
                "status": "fail",
                "detail": "HIP stage did not produce a "
                          "usable runtime"})
            raise _SkipStage
        arch_now = hip.arch_token(0)
        if arch_now != expect_arch:
            record("rocblas", {
                "status": "fail",
                "detail": "arch re-assert before the "
                          "rocBLAS stage failed: "
                          "visible arch %r != target "
                          "%r" % (arch_now, expect_arch)})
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
    stage_progress(6, "rocblas-%s" % state["stages"].get(
        "rocblas", {}).get("status"))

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
        if torch.cuda.device_count() != 1:
            record("torch", {
                "status": "fail",
                "detail": "pinning failed in torch: "
                          "device_count() is %d, "
                          "expected exactly 1"
                          % torch.cuda.device_count(),
                "torch_version": torch.__version__})
            raise _SkipStage
        props = torch.cuda.get_device_properties(0)
        arch = norm_arch(getattr(props, "gcnArchName",
                                 None))
        devs = [{"visible_index": 0,
                 "name": props.name,
                 "gcnArchName": getattr(
                     props, "gcnArchName", None)}]
        log("  torch device 0: %s arch %s"
            % (props.name, arch))
        if arch != expect_arch:
            record("torch", {
                "status": "fail",
                "detail": "torch device arch %r != "
                          "discovered target arch %r; "
                          "refusing to compute"
                          % (arch, expect_arch),
                "torch_version": torch.__version__,
                "devices": devs})
            raise _SkipStage
        torch.cuda.set_device(0)
        a = torch.randn(256, 256, device="cuda:0")
        b = torch.randn(256, 256, device="cuda:0")
        c = a @ b
        torch.cuda.synchronize()
        refc = (a.cpu().double() @ b.cpu().double())
        md = float((c.cpu().double()
                    - refc).abs().max())
        record("torch", {
            "status": "pass" if md < 0.05 else "fail",
            "torch_version": torch.__version__,
            "hip_version": torch.version.hip,
            "device_index": host_idx,
            "visible_index": 0,
            "device_name": props.name,
            "gcnArchName": arch,
            "matmul_max_abs_diff_vs_fp64": md,
            "devices": devs})
    except _SkipStage:
        pass
    except Exception as e:
        record("torch", {"status": "fail",
                         "detail": "exception: %r"
                                   % (e,)})
    stage_progress(7, "torch-%s" % state["stages"].get(
        "torch", {}).get("status"))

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
# rocBLAS default-pick baseline. Runs PINNED like the
# smoke child (target = the only visible device,
# arch asserted before the GEMM loop), re-probes
# BF16 before including it, and runs the memory
# preflight before allocating anything: the iGPU's
# memory is carved out of system RAM, so the sweep
# only proceeds at N = K = 4096 if the device's
# reported memory and the host's free RAM both hold
# the sweep's allocations with margin -- otherwise
# N = K shrinks to 2048 and the output says so.

SWEEP_CHILD_CODE = r'''
import ctypes
import glob
import hashlib
import json
import os
import re
import site
import struct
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
SEED = 20261130

GFX_TOKEN_RE = re.compile(rb"gfx[0-9]+[a-z]*")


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

    def props_raw(self, idx):
        if self._props_fn is None:
            return None
        raw = ctypes.create_string_buffer(8192)
        rc = self._props_fn(
            ctypes.cast(raw, ctypes.c_void_p), idx)
        if rc != 0:
            return None
        return raw.raw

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

    def arch_token(self, idx):
        raw = self.props_raw(idx)
        if not raw:
            return None
        toks = sorted(set(
            t.decode("ascii", "replace")
            for t in GFX_TOKEN_RE.findall(raw)))
        if len(toks) == 1:
            return toks[0]
        return None

    def total_mem(self, idx):
        raw = self.props_raw(idx)
        if not raw or len(raw) < 264:
            return None
        return struct.unpack_from("<Q", raw, 256)[0]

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


def free_ram_bytes():
    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(
        ctypes.byref(st))
    if not ok:
        return None
    return int(st.ullAvailPhys)


def dev_need_bytes(nk, max_m):
    """Device bytes the sweep holds at once at
    N = K = nk, worst shape M = max_m, FP16:
    A (M x K) + B (K x N) + C (M x N), 2 bytes
    per element."""
    return (max_m * nk + nk * nk + max_m * nk) * 2


def host_need_bytes(nk, max_m):
    """Host bytes at the same shape: the float32
    source pair plus the converted device-bound
    copies."""
    return (max_m * nk + nk * nk) * 4 \
        + dev_need_bytes(nk, max_m)


def plan_sweep(dev_total, free_ram):
    """Pick N = K for the sweep. Returns (nk,
    reason) or (None, reason). Margin law: the
    device must hold 4x the worst-shape device
    allocation, and the host must hold the
    worst-shape host allocation plus 2 GiB of
    breathing room -- the iGPU's memory IS the
    host's RAM, so an OOM here is a host OOM."""
    max_m = max(SHAPES)
    if dev_total is None:
        return None, ("device reported no "
                      "totalGlobalMem; the memory "
                      "preflight cannot prove the "
                      "sweep fits, so it does not run")
    for nk in (4096, 2048):
        dn = dev_need_bytes(nk, max_m)
        hn = host_need_bytes(nk, max_m)
        if dev_total < 4 * dn:
            log("  memory preflight: N=K=%d needs "
                "device %d bytes (4x margin on %d); "
                "device reports %d -- too small"
                % (nk, 4 * dn, dn, dev_total))
            continue
        if free_ram is not None and \
                free_ram < hn + 2 * (1024 ** 3):
            log("  memory preflight: N=K=%d needs "
                "host %d bytes plus 2 GiB margin; "
                "free RAM is %d -- too tight"
                % (nk, hn, free_ram))
            continue
        reason = ("fits with margin (device need "
                  "%d of %d bytes; host need %d, "
                  "free %s)"
                  % (dn, dev_total, hn, free_ram))
        if nk != 4096:
            reason = ("shrunk from 4096: " + reason)
        return nk, reason
    return None, ("even N=K=2048 does not fit with "
                  "margin (device reports %d bytes, "
                  "free RAM %s); sweep not run -- "
                  "never OOM the host"
                  % (dev_total, free_ram))


def main():
    env_dir = sys.argv[1]
    out_path = sys.argv[2]
    host_idx = int(sys.argv[3])
    expect_arch = sys.argv[4]
    expect_root = Path(env_dir).resolve()
    log("sweep child env_dir=%s host_index=%d "
        "expect_arch=%s (pinned)"
        % (env_dir, host_idx, expect_arch))
    state = {"env_dir": env_dir,
             "host_index": host_idx,
             "expect_arch": expect_arch, "records": []}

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
    if cnt.value != 1:
        state["fatal"] = (
            "pinning failed: this child sees %d "
            "devices, expected exactly 1 (the "
            "target); refusing to compute with the "
            "discrete cards visible" % cnt.value)
        save()
        return 21
    dev_name = hip.device_name(0)
    dev_arch = hip.arch_token(0)
    log("  visible HIP device 0: %s arch %s"
        % (dev_name, dev_arch))
    if dev_arch != expect_arch:
        state["fatal"] = (
            "arch assert before the sweep failed: "
            "visible arch %r != discovered target "
            "arch %r; refusing to compute"
            % (dev_arch, expect_arch))
        save()
        return 21
    rc = hip.lib.hipSetDevice(0)
    if rc != 0:
        state["fatal"] = "hipSetDevice rc=%d" % rc
        save()
        return 21
    dev_total = hip.total_mem(0)
    state["device"] = {"index": host_idx,
                       "visible_index": 0,
                       "name": dev_name,
                       "arch": dev_arch,
                       "total_mem_bytes": dev_total}
    save()

    # ---------- memory preflight ------------------
    free_ram = free_ram_bytes()
    nk, why = plan_sweep(dev_total, free_ram)
    state["sweep_plan"] = {
        "nk": nk, "reason": why,
        "device_total_bytes": dev_total,
        "free_ram_bytes": free_ram}
    save()
    log("sweep plan: N=K=%s -- %s" % (nk, why))
    if nk is None:
        state["fatal"] = "memory preflight: " + why
        save()
        return 24
    N = nk
    K = nk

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

    total_records = len(plan) * len(SHAPES)
    done_records = 0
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
            rec = {"dtype": dname, "m": m, "nk": N,
                   "median_ms": med, "tf": tf,
                   "nsolutions": nsol}
            state["records"].append(rec)
            save()
            done_records += 1
            log("  %s M=%d: %.1f TF (median %.3f ms, "
                "solutions %s)"
                % (dname, m, tf, med, nsol))
            log("PROGRESS label=sweep done=%d "
                "total=%d value=%.2fTF"
                % (done_records, total_records, tf))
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


def progress(done, value):
    log("PROGRESS label=stages done=%d total=%d "
        "value=%s" % (done, STAGE_TOTAL, value))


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
      "present" -- a Radeon adapter that is neither
                   the 5700 nor the 9070 is installed
                   (the iGPU candidate; the discovery
                   child is the authority on whether
                   the ROCm stack exposes it)
      "absent"  -- enumeration worked, no candidate
      "error"   -- enumeration itself failed; the job
                   must fail closed, never read a
                   broken probe as an absent device."""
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
        if "Radeon" in a["name"] and not any(
                bit in a["name"]
                for bit in EXCLUDED_NAME_BITS):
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


def pkg_versions(py, expected):
    names = sorted(expected)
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


def validate_test_venv(arch):
    """Verify versions (including the device
    packages for arch) + DLL payload; write/refresh
    the payload marker. Returns dll dict or None."""
    expected = expected_pkgs(arch)
    py = TEST_VENV / "Scripts" / "python.exe"
    if not py.exists():
        log("  test venv python missing")
        return None
    vers = pkg_versions(py, expected)
    log("  test venv package versions: %s" % vers)
    if vers != expected:
        log("  version mismatch, expected: %s"
            % expected)
        return None
    site = test_site_packages()
    if site is None:
        log("  could not locate test site-packages")
        return None
    dlls = discover_payload(site)
    if dlls is None:
        return None
    marker = {"rocm": ROCM_VER, "torch": TORCH_VER,
              "arch": arch,
              "versions": vers, "dlls": dlls}
    (TEST_VENV / MARKER_NAME).write_text(
        json.dumps(marker, indent=1), encoding="utf-8")
    return dlls


def read_marker():
    p = TEST_VENV / MARKER_NAME
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        log("  marker unreadable: %r" % (e,))
        return None


def remove_test_venv():
    if TEST_VENV.exists():
        log("removing isolated venv %s" % TEST_VENV)
        shutil.rmtree(str(TEST_VENV), ignore_errors=True)


def pip_install(specs):
    py = TEST_VENV / "Scripts" / "python.exe"
    rc = run([py, "-m", "pip", "install",
              "--disable-pip-version-check",
              "--pre",
              "--index-url", INDEX_URL]
             + specs,
             timeout_s=PIP_TIMEOUT_S)
    return rc == 0


def create_test_venv():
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
    return True


def install_stage1():
    """Create the venv (if needed) and install the
    enumeration-capable base set: rocm meta
    [libraries,devel], torch, numpy. No marker is
    written at this stage -- the venv is not fully
    validated until the device packages for the
    discovered arch are in and validate_test_venv
    passes."""
    if not TEST_VENV.exists():
        if not create_test_venv():
            return False
    log("installing stage-1 set: %s" % STAGE1_SPECS)
    if not pip_install(STAGE1_SPECS):
        log("stage-1 pip install FAILED")
        return False
    return True


def ensure_stage1():
    """Returns ("reused", arch) if a marker-validated
    venv already exists (for whatever arch its
    marker records -- discovery still has the final
    say), ("stage1", None) if a fresh stage-1 venv
    was built, or None on failure."""
    marker = read_marker()
    if marker and marker.get("arch") and \
            marker.get("rocm") == ROCM_VER and \
            marker.get("torch") == TORCH_VER:
        dlls = validate_test_venv(marker["arch"])
        if dlls is not None and \
                dlls == marker.get("dlls"):
            log("reusing validated isolated venv "
                "(marker + payload hashes match, "
                "arch %s)" % marker["arch"])
            return ("reused", marker["arch"])
    if TEST_VENV.exists():
        log("existing isolated venv did not validate; "
            "removing and rebuilding")
        remove_test_venv()
        if TEST_VENV.exists():
            log("FATAL: could not remove old venv")
            return None
    if not install_stage1():
        return None
    return ("stage1", None)


def index_project_state(name):
    """Probe the nightly index for a project.
    True = the project page exists, False = the
    index answered 404 (no such project), None =
    the probe itself failed (network, TLS, ...);
    an unknown probe never blocks the install --
    pip's own result decides."""
    url = INDEX_URL + name + "/"
    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "igpu-first-test"})
        with urllib.request.urlopen(req,
                                    timeout=30) as r:
            return r.status == 200
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        log("  index probe for %s: HTTP %d (unknown)"
            % (name, e.code))
        return None
    except Exception as e:
        log("  index probe for %s failed: %r (unknown)"
            % (name, e))
        return None


def install_stage2(arch):
    """Install the device packages for the
    discovered arch and fully validate. Returns
    "pass", "absent" (the index provably carries
    no such project -- a clean negative finding),
    or "fail"."""
    for name in device_pkg_names(arch):
        state = index_project_state(name)
        log("  index project %s: %s"
            % (name, {True: "present", False: "ABSENT",
                      None: "unknown"}[state]))
        if state is False:
            return "absent"
    log("installing stage-2 set: %s"
        % stage2_specs(arch))
    if not pip_install(stage2_specs(arch)):
        log("stage-2 pip install FAILED")
        return "fail"
    dlls = validate_test_venv(arch)
    if dlls is None:
        log("test venv validation FAILED")
        return "fail"
    log("test venv validated for arch %s" % arch)
    return "pass"


# ---------------- rocminfo stage (a) ----------------


def rocminfo_stage(arch):
    """Run the venv's rocminfo (or agent enumerator)
    and check it lists the discovered arch. Returns
    a stage dict. A stack that ships no enumerator
    at all records skipped_no_tool -- identity then
    rests on the HIP and torch stages, which assert
    it independently. A tool that runs but does not
    list the arch is a hard fail: the stack cannot
    see the device."""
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
            if arch in ln][:8]
    if hits:
        return {"status": "pass", "tool": tool,
                "arch_lines": hits}
    return {"status": "fail", "tool": tool,
            "detail": "enumerator ran (rc=%d) but did "
                      "not list %s" % (rc, arch)}


# ---------------- child runners ----------------


def run_child(code, name, results_name, timeout_s,
              extra_args=(), env_extra=None):
    child_path = RUN_DIR / name
    child_path.write_text(code, encoding="utf-8")
    py = TEST_VENV / "Scripts" / "python.exe"
    env = dict(os.environ)
    env["PYTHONNOUSERSITE"] = "1"
    if env_extra:
        env.update(env_extra)
    results_path = RUN_DIR / results_name
    rc = run([py, child_path, str(TEST_VENV),
              str(results_path)] + list(extra_args),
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


def pin_env(host_idx):
    """Device-index pinning for the compute
    children: the discovered target, and only the
    target, is visible inside them."""
    return {"HIP_VISIBLE_DEVICES": str(host_idx),
            "ROCR_VISIBLE_DEVICES": str(host_idx)}


# ---------------- results / summary ----------------


def write_results(results):
    rp = RUN_DIR / "results.json"
    rp.write_text(json.dumps(results, indent=1),
                  encoding="utf-8")
    log("results written: %s" % rp)
    lines = []
    lines.append("IGPU FIRST TEST -- SUMMARY")
    lines.append("run dir: %s" % RUN_DIR)
    pf = results.get("preflight") or {}
    lines.append("preflight: %s" % pf.get("status"))
    for a in pf.get("adapters", []):
        lines.append("  adapter: %s" % a.get("name"))
    tgt = results.get("target")
    if tgt:
        lines.append("target: HIP device %s -- %s (%s)"
                     % (tgt.get("index"), tgt.get("name"),
                        tgt.get("arch")))
    disc = results.get("discovery") or {}
    if disc.get("outcome"):
        lines.append("discovery: %s -- %s"
                     % (disc.get("outcome"),
                        disc.get("detail")))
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
        plan = sweep.get("sweep_plan") or {}
        lines.append("sweep plan: N=K=%s (%s)"
                     % (plan.get("nk"),
                        plan.get("reason")))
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
    log("IGPU FIRST TEST -- the 9900X3D's integrated "
        "GPU on the TheRock multi-arch nightly")
    log("pinned rocm: %s | pinned torch: %s"
        % (ROCM_VER, TORCH_VER))
    log("index: %s" % INDEX_URL)
    log("production venv (untouched): %s" % PROD_VENV)
    log("isolated venv: %s" % TEST_VENV)
    log("excluded (never compute): archs %s, names "
        "matching %s" % (EXCLUDED_ARCHS,
                         EXCLUDED_NAME_BITS))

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
        log("no iGPU candidate adapter (a Radeon "
            "device that is neither the 5700 nor the "
            "9070) - nothing tested")
        return 0
    log("iGPU candidate adapter present")
    progress(STAGE_PREFLIGHT, "preflight")

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    log("run dir: %s" % RUN_DIR)
    results = {
        "preflight": {"status": status,
                      "adapters": adapters},
        "pins": {"index": INDEX_URL, "rocm": ROCM_VER,
                 "torch": TORCH_VER,
                 "base_expected_pkgs":
                     BASE_EXPECTED_PKGS},
        "gates": {}, "install": {}, "discovery": None,
        "target": None, "stages": {},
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
    log("== PHASE 1a: stage-1 install into the "
        "isolated venv (or validated reuse) ==")
    ensured = ensure_stage1()
    if ensured is None:
        log("STAGE-1 INSTALL FAILED")
        results["install"] = {"status": "fail",
                              "phase": "stage1"}
        results["verdict"] = "install failed (stage 1)"
        write_results(results)
        return 1
    venv_state, reused_arch = ensured
    log("venv state: %s (marker arch: %s)"
        % (venv_state, reused_arch))

    log("")
    log("== PHASE 1.5: discovery (unpinned, full "
        "enumeration) ==")
    rc, disc = run_child(DISCOVERY_CHILD_CODE,
                         "discovery-child.py",
                         "discovery-results.json",
                         DISCOVERY_TIMEOUT_S)
    if disc is not None:
        results["discovery"] = disc
    outcome = (disc or {}).get("outcome")
    if outcome is None:
        log("DISCOVERY CHILD PRODUCED NO VERDICT "
            "(rc=%s) -- failing closed" % rc)
        results["verdict"] = ("aborted: discovery "
                              "child error (rc=%s)" % rc)
        write_results(results)
        return 1
    if outcome == "negative":
        log("CLEAN NEGATIVE: %s" % disc.get("detail"))
        log("That is the finding -- the iGPU is not "
            "exposed by this stack, and no other "
            "device was touched.")
        results["verdict"] = (
            "negative: iGPU not exposed by the "
            "Windows ROCm stack (%s)"
            % disc.get("detail"))
        write_results(results)
        return 0
    if outcome != "target":
        log("DISCOVERY FAILED CLOSED: %s"
            % disc.get("detail"))
        results["verdict"] = ("aborted: discovery %s "
                              "-- %s"
                              % (outcome,
                                 disc.get("detail")))
        write_results(results)
        return 1
    target = disc["target"]
    results["target"] = target
    arch = target["arch"]
    host_idx = target["index"]
    log("target: HIP device %d -- %s (%s)"
        % (host_idx, target["name"], arch))
    progress(STAGE_DISCOVERY, "discovery-%s" % arch)

    log("")
    log("== PHASE 1b: device packages for %s + full "
        "validation ==" % arch)
    if venv_state == "reused" and reused_arch == arch:
        log("venv already validated for %s -- "
            "nothing to install" % arch)
        results["install"] = {"status": "pass",
                              "mode": "reused",
                              "arch": arch}
    elif venv_state == "reused":
        log("validated venv is for arch %s but "
            "discovery found %s -- rebuilding for the "
            "discovered arch" % (reused_arch, arch))
        remove_test_venv()
        if TEST_VENV.exists():
            log("FATAL: could not remove old venv")
            results["verdict"] = "install failed (rebuild)"
            write_results(results)
            return 1
        if not install_stage1():
            results["install"] = {"status": "fail",
                                   "phase": "stage1-rebuild"}
            results["verdict"] = "install failed (stage 1)"
            write_results(results)
            return 1
        st2 = install_stage2(arch)
        if st2 != "pass":
            results["install"] = {"status": "fail",
                                   "phase": "stage2",
                                   "arch": arch}
            results["verdict"] = (
                "negative: nightly index carries no "
                "device package for %s" % arch
                if st2 == "absent" else
                "install failed (stage 2)")
            write_results(results)
            return 0 if st2 == "absent" else 1
        results["install"] = {"status": "pass",
                              "mode": "rebuilt",
                              "arch": arch}
    else:
        st2 = install_stage2(arch)
        if st2 != "pass":
            results["install"] = {"status": "fail",
                                   "phase": "stage2",
                                   "arch": arch}
            results["verdict"] = (
                "negative: nightly index carries no "
                "device package for %s" % arch
                if st2 == "absent" else
                "install failed (stage 2)")
            write_results(results)
            return 0 if st2 == "absent" else 1
        results["install"] = {"status": "pass",
                              "mode": "built",
                              "arch": arch}
    progress(STAGE_INSTALL, "install")

    gates["PRE-SMOKE"] = gate("PRE-SMOKE")
    if not gates["PRE-SMOKE"]:
        log("PRE-SMOKE GATE FAILED -- aborting "
            "before the smoke chain")
        results["verdict"] = "aborted: PRE-SMOKE gate"
        write_results(results)
        return 1

    log("")
    log("== PHASE 3: smoke chain (pinned to HIP "
        "device %d) ==" % host_idx)
    log("-- stage (a) rocminfo --")
    results["stages"]["rocminfo"] = rocminfo_stage(arch)
    log("  stage (a): %s"
        % results["stages"]["rocminfo"].get("status"))
    progress(STAGE_ROCMINFO, "rocminfo-%s"
             % results["stages"]["rocminfo"].get(
                 "status"))

    log("-- stages (b) HIP, (c) rocBLAS, (d) torch --")
    rc, smoke = run_child(
        SMOKE_CHILD_CODE, "smoke-child.py",
        "smoke-results.json", SMOKE_TIMEOUT_S,
        extra_args=(str(host_idx), arch),
        env_extra=pin_env(host_idx))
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
    for name, snum in (("hip", STAGE_HIP),
                       ("rocblas", STAGE_ROCBLAS),
                       ("torch", STAGE_TORCH)):
        if name not in results["stages"]:
            results["stages"][name] = {
                "status": "fail",
                "detail": "smoke child did not report "
                          "this stage (rc=%s)" % rc}
        log("  stage %s: %s"
            % (name, results["stages"][name].get(
                "status")))
        progress(snum, "%s-%s" % (
            name, results["stages"][name].get(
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
        "runs on real %s hardware" % arch)

    log("")
    log("== PHASE 4: baseline sweep (rocBLAS "
        "default pick, pinned) ==")
    rc, sweep = run_child(
        SWEEP_CHILD_CODE, "sweep-child.py",
        "sweep-results.json", SWEEP_TIMEOUT_S,
        extra_args=(str(host_idx), arch),
        env_extra=pin_env(host_idx))
    if rc != 0 or sweep is None or \
            not sweep.get("records"):
        log("SWEEP FAILED (rc=%s)" % rc)
        if sweep is not None and sweep.get("fatal"):
            log("  sweep child fatal: %s"
                % sweep["fatal"])
            results["sweep_plan"] = sweep.get(
                "sweep_plan")
        results["verdict"] = "sweep failed"
        write_results(results)
        return 1
    results["sweep"] = sweep
    progress(STAGE_SWEEP, "sweep")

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
