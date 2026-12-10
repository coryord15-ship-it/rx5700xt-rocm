# int8-speed-pass.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) rolling
# queue, SPEED SET item S3 -- INT8 PATH SPEED PASS.
#
# What item 4 / 4c proved (the baseline this job
# must beat or honestly fail to beat):
#   rocBLAS rocblas_gemm_ex does EXACT INT8 GEMM on
#   gfx1010 (R_8I x R_8I -> R_32I, compute R_32I,
#   max abs diff 0 vs an int64 reference).
#   Item 4 probe (job 20261209-100249): M=320 5.17,
#   M=576 5.24, M=1024 5.31, M=2048 5.33 TOPS and
#   cube 4096^3 5.33 TOPS at N=K=4096.
#   Item 4c rerun (job 20261209-112351, the shipped
#   gfx1010_int8 module): M=320 5.18, M=576 5.20,
#   M=1024 5.27, M=2048 5.31 TOPS (range 5.18-5.30).
#   torch._int_mm is BROKEN on this stack (missing
#   TensileLibrary for gfx1010) and hipBLASLt is
#   excluded by project rule. Neither is used here.
#
# This job has two goals:
#   (a) SPEED: try to push past the baseline on the
#       proven gemm_ex route using only legitimate
#       levers INSIDE that API, each one verified
#       from the installed headers / DLL at runtime
#       (enum values are parsed, never guessed):
#         L-algo:  every rocblas_gemm_algo value the
#                  installed rocblas-types header
#                  declares, beyond the standard one.
#         L-flags: every rocblas_gemm_flags bit the
#                  header declares, beyond none.
#         L-sol:   gemm_ex solution_index probing
#                  (indices 1..8) -- ONLY if the
#                  header's gemm_ex declaration names
#                  a solution_index parameter; every
#                  probed index must return rc 0 AND
#                  pass the exact-int64 gate before
#                  it is timed, so a bad index can
#                  only be rejected, never trusted.
#         L-ws:    a workspace setter, ONLY if a
#                  header declares one whose
#                  parameter pattern matches the
#                  parsed (handle, void*, size_t)
#                  shape; otherwise recorded as not
#                  exposed by this stack.
#         L-batch: rocblas_gemm_strided_batched_ex
#                  and rocblas_gemm_batched_ex, ONLY
#                  if the function name appears in
#                  BOTH an installed header AND the
#                  rocblas.dll bytes. These honestly
#                  apply to repeated same-shape GEMMs
#                  (e.g. many token blocks / heads);
#                  they are reported as batched
#                  throughput, never dressed up as a
#                  single-GEMM speedup.
#       Every lever is recorded with its measured
#       effect, win or lose. A lever "wins" only if
#       its median TOPS beats the same-job baseline
#       route by >= 3% at >= 2 of the 3 probe shapes
#       AND it passes the full-size exact gate.
#   (b) COVERAGE (teach the library): widen the
#       INT8 shape table -- M in 128..4096 at
#       N=K=4096 (incl. every original M for a
#       direct comparison), plus real LLM linear
#       shapes: N=2048/K=4096, N=4096/K=2048, and
#       FFN shapes N=11008/K=4096 (Llama-class
#       intermediate size) and N=5504/K=4096.
#       Every shape family is exactness-gated
#       (max_abs_diff == 0) BEFORE any timing.
#
# SHIP / CATALOG: if exactness passes everywhere,
# the child emits an extended INT8 catalog entry
# (per-shape TOPS for all shapes + lever outcomes)
# in RESULT_JSON. A new module file is shipped
# ONLY if a lever actually wins AND changes the
# callable path (algo / flags / solution_index are
# gemm_ex call parameters): then the child writes
# gfx1010_int8_v2.py (same device gate, same raw
# route, winning parameters baked in) into the
# gfx1010 venv's site-packages under item 4c's
# exact ship discipline (all-pass gate, in-venv
# site-packages only, commonpath re-verify, never
# overwrite different content, post-copy SHA-256).
# Otherwise the outcome is catalog-only, which is
# an acceptable and honest result for this item.
#
# House rules: exact-int64 gate (max_abs_diff == 0)
# per route / shape family BEFORE any timing;
# device verified by NAME (contains 5700) AND arch
# (hipGetDeviceProperties raw bytes contain
# gfx1010 -- this accepts the gfx1010:xnack- string
# form) BEFORE any rocBLAS handle exists; LM Studio
# gate fail-closed (copied from int8-weight-path.py);
# PROGRESS lines; environment header + GPU clock /
# power attempts at start and end (unavailable is
# reported in-band, never faked); RESULT_JSON on
# every exit path, always carrying the ORIGINALS
# table alongside the new numbers; timeouts well
# under the 7200 s agent hard cap (child timeout
# 5400 s, child soft deadline 4800 s); the parent
# runs children with subprocess.run ONLY (no Popen,
# no kill calls -- subprocess.run's own timeout
# semantics terminate its own child); no writes
# outside this job's run folder except the gated
# v2 ship step; stdlib-only parent; ASCII only.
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
TOTAL_STAGES = 6
CHILD_TIMEOUT_S = 5400
START = time.time()
GPU_STATE_START = None

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
TEST_ROOT = BASE / "gfx1010-test"
TEST_VENV = TEST_ROOT / "venv-gfx1010"
RUN_DIR = TEST_ROOT / ("run-int8sp-" + time.strftime("%Y%m%d-%H%M%S"))
MODULE_V2_NAME = "gfx1010_int8_v2.py"

CANDIDATE_VENVS = [
    BASE / "venv-rocm10",
    TEST_VENV,
    BASE / "igpu-test" / "venv-igpu",
]

# The originals this job is measured against.
# Carried in every RESULT_JSON, never overwritten
# by new numbers.
ORIGINALS = {
    "source_item4_probe": {
        "job": "20261209-100249-int8-gemm-probe",
        "n": 4096, "k": 4096,
        "tops_by_m": {"320": 5.17, "576": 5.24,
                      "1024": 5.31, "2048": 5.33},
        "cube_4096": 5.33},
    "source_item4c_module": {
        "job": "20261209-112351-int8-weight-path",
        "n": 4096, "k": 4096,
        "tops_by_m": {"320": 5.18, "576": 5.20,
                      "1024": 5.27, "2048": 5.31},
        "tops_range": [5.18, 5.30]},
    "fp16_baseline_tflops_range": [3.99, 4.10],
    "note": ("rocBLAS gemm_ex INT8 exact route; "
             "torch._int_mm broken on gfx1010, "
             "hipBLASLt excluded")}


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=int8-speed-pass done=%d "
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
    timeout. subprocess.run semantics terminate
    only that child on timeout."""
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
# Copied from int8-weight-path.py (fail-closed).

def lm_loaded_models():
    """Fail-closed LM Studio gate check. Returns
    (status, detail): "loaded" / "clear" /
    "indeterminate". Connection-refused on the
    loopback port counts as "clear" (LM Studio not
    running); every other failure is "indeterminate"
    and callers MUST abort on it."""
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
        "The child verifies it by NAME + arch bytes "
        "from hipGetDeviceProperties before any "
        "rocBLAS use and fails closed otherwise; "
        "indexes are never assumed.")
    log("  run dir (writable): %s" % RUN_DIR)
    log("  conditional ship target (ONLY if a lever "
        "wins and all gates pass): <gfx1010 venv "
        "site-packages>\\%s" % MODULE_V2_NAME)
    log("  originals carried for comparison: %s"
        % json.dumps(ORIGINALS))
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
    """Emit RESULT_JSON (always carrying ORIGINALS);
    on serialise failure fall back to a minimal line
    so this job never dies silently."""
    summary = dict(summary)
    summary.setdefault("originals", ORIGINALS)
    try:
        log("RESULT_JSON " + json.dumps(summary))
        return
    except Exception as e:
        log("  emit_result: full summary failed to "
            "serialise: %r" % (e,))
    try:
        log("RESULT_JSON " + json.dumps({
            "item": "S3",
            "status": "blocked",
            "verdict": ("not-run: RESULT_JSON serialise "
                        "error in parent"),
            "originals": ORIGINALS}))
    except Exception:
        print("RESULT_JSON status=blocked "
              "verdict=not-run: emit_result failed",
              flush=True)



# ---------------- child script ----------------
# Everything GPU happens here, run by the venv's
# own python. Results JSON is flushed after every
# stage so a hard crash still leaves the earlier
# findings on disk.

CHILD_CODE = r'''
import ctypes
import glob
import hashlib
import json
import os
import re
import site
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Proven on this stack by items 4 / 4c (rocblas-
# types.h anchors, arbitrated by the exact gate):
ROC_I8_R = 160
ROC_I32_R = 162
ROC_OP_N = 111
# The baseline route uses algo 0 / solution_index 0
# / flags 0 because item 4 PROVED that combination
# exact and fast on this card -- not by assumption.
# Every other enum value used in this child is
# parsed from the installed headers at runtime.
BASE_ALGO = 0
BASE_SOL = 0
BASE_FLAGS = 0

HIPM_H2D = 1
HIPM_D2H = 2

SEED = 20261209
SOFT_DEADLINE_S = 4800
T0 = time.time()

ORIGINALS = {
    "source_item4_probe": {
        "job": "20261209-100249-int8-gemm-probe",
        "n": 4096, "k": 4096,
        "tops_by_m": {"320": 5.17, "576": 5.24,
                      "1024": 5.31, "2048": 5.33},
        "cube_4096": 5.33},
    "source_item4c_module": {
        "job": "20261209-112351-int8-weight-path",
        "n": 4096, "k": 4096,
        "tops_by_m": {"320": 5.18, "576": 5.20,
                      "1024": 5.27, "2048": 5.31},
        "tops_range": [5.18, 5.30]}}

# Lever probe shapes (baseline family subset).
PROBE_MS = [320, 1024, 2048]
PROBE_N = 4096
PROBE_K = 4096
# Baseline family: full M sweep at N=K=4096.
BASELINE_MS = [128, 256, 320, 448, 576, 768, 1024,
               1536, 2048, 3072, 4096]
# Extra LLM linear shapes: (M, N, K).
EXTRA_SHAPES = [
    (320, 2048, 4096), (1024, 2048, 4096),
    (2048, 2048, 4096),
    (320, 4096, 2048), (1024, 4096, 2048),
    (128, 11008, 4096), (320, 11008, 4096),
    (1024, 11008, 4096),
    (320, 5504, 4096), (1024, 5504, 4096)]
# Screening exact gates for candidate routes.
SCREEN_GATES = [(256, 256, 256), (128, 1024, 1024)]
# Full-size exact gate for the route that will be
# timed across the families.
FULL_GATE = (320, 4096, 4096)
SOL_PROBE_MAX = 8
WIN_MARGIN = 1.03
WIN_MIN_SHAPES = 2
BATCH_COUNT = 4
BATCH_SHAPE = (320, 4096, 4096)


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=int8-speed-pass done=%d "
          "total=%d value=%s" % (done, total, value),
          flush=True)


def deadline_hit():
    return time.time() - T0 > SOFT_DEADLINE_S


def median(vals):
    s = sorted(vals)
    return s[len(s) // 2]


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


def discover(venv_root):
    """Find rocblas.dll / amdhip64 under the venv
    (mirrors item 4). Returns paths + under-venv
    flags; the caller fails closed on any miss."""
    roots = []
    try:
        roots += site.getsitepackages()
    except Exception:
        pass
    if venv_root:
        roots.append(os.path.join(venv_root, "Lib",
                                  "site-packages"))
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
    root = os.path.realpath(venv_root)

    def under(p):
        if not p:
            return False
        try:
            return os.path.commonpath(
                [root, os.path.realpath(p)]) == root
        except Exception:
            return False

    roc = roc_hits[0] if roc_hits else None
    hip = hip_hits[0] if hip_hits else None
    return {"rocblas": roc, "hip": hip,
            "rocblas_under": under(roc),
            "hip_under": under(hip)}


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

    def arch_string(self, idx):
        """Extract the arch string from the raw
        hipGetDeviceProperties bytes. The gate is a
        substring check for gfx1010, which accepts
        the full gcnArchName forms this stack
        reports (gfx1010 and gfx1010:xnack-)."""
        if self._props_fn is None:
            return None
        raw = ctypes.create_string_buffer(8192)
        rc = self._props_fn(
            ctypes.cast(raw, ctypes.c_void_p), idx)
        if rc != 0 or b"gfx1010" not in raw.raw:
            return None
        m = re.search(rb"gfx1010[0-9A-Za-z:\-._]*",
                      raw.raw)
        if m:
            return m.group(0).decode("ascii", "replace")
        return "gfx1010"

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


class Rocblas:
    """rocBLAS bindings. gemm_ex is the proven item
    4 signature. The batched variants are bound ONLY
    when the caller has verified the function name
    in BOTH an installed header and the DLL bytes
    (see bind_optional); their signatures follow the
    public rocBLAS declarations of the same names."""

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
        self.has_strided_batched = False
        self.has_batched = False

    def gemm_ex_i8(self, m, n, k, a_ptr, b_ptr, c_ptr,
                   algo=BASE_ALGO, sol=BASE_SOL,
                   flags=BASE_FLAGS):
        VP = ctypes.c_void_p
        return self.lib.rocblas_gemm_ex(
            self.handle, ROC_OP_N, ROC_OP_N, m, n, k,
            self._pai, VP(a_ptr), ROC_I8_R, m,
            VP(b_ptr), ROC_I8_R, k, self._pbi,
            VP(c_ptr), ROC_I32_R, m,
            VP(c_ptr), ROC_I32_R, m,
            ROC_I32_R, algo, sol, flags)

    def bind_optional(self, name):
        """Bind an optional entry point by name.
        Returns True if the symbol resolved."""
        VP = ctypes.c_void_p
        try:
            fn = getattr(self.lib, name)
        except Exception:
            return False
        if name == "rocblas_gemm_strided_batched_ex":
            fn.restype = ctypes.c_int
            fn.argtypes = [
                VP, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int,
                ctypes.c_int, VP,
                VP, ctypes.c_int, ctypes.c_int,
                ctypes.c_longlong,
                VP, ctypes.c_int, ctypes.c_int,
                ctypes.c_longlong, VP,
                VP, ctypes.c_int, ctypes.c_int,
                ctypes.c_longlong,
                VP, ctypes.c_int, ctypes.c_int,
                ctypes.c_longlong,
                ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int,
                ctypes.c_uint]
            self.has_strided_batched = True
            return True
        if name == "rocblas_gemm_batched_ex":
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
                ctypes.c_int, ctypes.c_int,
                ctypes.c_uint]
            self.has_batched = True
            return True
        return False

    def gemm_strided_batched_i8(self, m, n, k, a_ptr,
                                b_ptr, c_ptr,
                                batch):
        VP = ctypes.c_void_p
        fn = self.lib.rocblas_gemm_strided_batched_ex
        return fn(
            self.handle, ROC_OP_N, ROC_OP_N, m, n, k,
            self._pai, VP(a_ptr), ROC_I8_R, m,
            m * k,
            VP(b_ptr), ROC_I8_R, k, k * n, self._pbi,
            VP(c_ptr), ROC_I32_R, m, m * n,
            VP(c_ptr), ROC_I32_R, m, m * n,
            batch, ROC_I32_R, BASE_ALGO, BASE_SOL,
            BASE_FLAGS)

    def gemm_batched_i8(self, m, n, k, a_arr, b_arr,
                        c_arr, batch):
        VP = ctypes.c_void_p
        fn = self.lib.rocblas_gemm_batched_ex
        return fn(
            self.handle, ROC_OP_N, ROC_OP_N, m, n, k,
            self._pai, VP(a_arr), ROC_I8_R, m,
            VP(b_arr), ROC_I8_R, k, self._pbi,
            VP(c_arr), ROC_I32_R, m,
            VP(c_arr), ROC_I32_R, m,
            batch, ROC_I32_R, BASE_ALGO, BASE_SOL,
            BASE_FLAGS)

    def close(self):
        try:
            self.lib.rocblas_destroy_handle(
                self.handle)
        except Exception:
            pass


# ---------------- header / DLL discovery ----------------

def find_headers(venv_root):
    """Locate the installed rocBLAS headers under
    the venv (bounded globs). Returns {name: path}."""
    wanted = ("rocblas.h", "rocblas-types.h",
              "rocblas-functions.h", "rocblas-auxiliary.h")
    found = {}
    roots = []
    try:
        roots += site.getsitepackages()
    except Exception:
        pass
    roots.append(os.path.join(venv_root, "Lib",
                              "site-packages"))
    for r in roots:
        if not r or not os.path.isdir(r):
            continue
        for w in wanted:
            if w in found:
                continue
            hits = sorted(glob.glob(
                os.path.join(r, "**", w),
                recursive=True))
            if hits:
                found[w] = hits[0]
    return found


def read_header_text(paths):
    text = ""
    sizes = {}
    for name, p in sorted(paths.items()):
        try:
            with open(p, "r", encoding="utf-8",
                      errors="replace") as f:
                t = f.read()
            sizes[name] = {"path": p,
                           "size": os.path.getsize(p)}
            text += "\n" + t
        except Exception as e:
            sizes[name] = {"path": p,
                           "error": "%r" % (e,)}
    return text, sizes


def parse_enum_values(text, prefix):
    """Parse NAME = value pairs for one enum family
    from header text. Values come from the header
    itself; nothing is assumed."""
    out = {}
    pat = re.compile(re.escape(prefix)
                     + r"(_[A-Za-z0-9]+)?\s*=\s*(\d+)")
    for m in pat.finditer(text):
        name = prefix + (m.group(1) or "")
        try:
            out[name] = int(m.group(2))
        except Exception:
            pass
    return out


def gemm_ex_declares(text, token):
    """True if a rocblas_gemm_ex declaration in the
    header text names the given parameter token.
    Looks at the declaration span after the first
    rocblas_gemm_ex( occurrence."""
    idx = text.find("rocblas_gemm_ex(")
    if idx < 0:
        idx = text.find("rocblas_gemm_ex (")
    if idx < 0:
        return False
    span = text[idx:idx + 4000]
    end = span.find(";")
    if end >= 0:
        span = span[:end]
    return token in span


def dll_contains(dll_path, symbol):
    try:
        with open(dll_path, "rb") as f:
            data = f.read()
        return symbol.encode("ascii") in data
    except Exception:
        return False


def parse_workspace_setter(text):
    """Look for a rocBLAS workspace setter whose
    declaration matches (handle, void*, size_t).
    Returns the function name or None. The setter
    is only ever called when this returns a name
    AND the DLL exports it."""
    for name in ("rocblas_set_workspace",
                 "rocblas_handle_set_workspace"):
        idx = text.find(name + "(")
        if idx < 0:
            idx = text.find(name + " (")
        if idx < 0:
            continue
        span = text[idx:idx + 800]
        end = span.find(";")
        if end >= 0:
            span = span[:end]
        if "void*" in span and "size_t" in span:
            return name
    return None



# ---------------- gates + timing ----------------

def int_pair(np, m, k, n, seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(-8, 8, size=(m, k), dtype=np.int8)
    b = rng.integers(-8, 8, size=(k, n), dtype=np.int8)
    return a, b


def run_gemm_once(np, hip, call, m, n, k, a, b):
    """Run one gemm call via call(da, db, dc) ->
    rocblas status, with freshly allocated buffers.
    Returns the int32 result as a numpy array."""
    da = hip.malloc(m * k)
    db = hip.malloc(k * n)
    dc = hip.malloc(m * n * 4)
    try:
        hip.h2d(da, np.ascontiguousarray(a.T).tobytes())
        hip.h2d(db, np.ascontiguousarray(b.T).tobytes())
        rc = call(da.value, db.value, dc.value)
        if rc != 0:
            raise RuntimeError("gemm rc=%d" % rc)
        hip.sync()
        raw = hip.d2h(dc, m * n * 4)
    finally:
        hip.free(da)
        hip.free(db)
        hip.free(dc)
    return np.frombuffer(raw, dtype=np.int32).reshape(
        (m, n), order="F").copy()


def exact_gate(np, hip, call, m, n, k, seed):
    """Exact-int64 gate: returns (ok, max_abs_diff).
    Any exception or nonzero diff fails the gate."""
    try:
        a, b = int_pair(np, m, k, n, seed)
        ref = a.astype(np.int64) @ b.astype(np.int64)
        got = run_gemm_once(
            np, hip, call, m, n, k, a, b).astype(np.int64)
        md = int(np.max(np.abs(got - ref)))
        return md == 0, md
    except Exception as e:
        log("    exact gate %dx%dx%d raised: %r"
            % (m, n, k, e))
        return False, None


def time_route(np, hip, call_factory, m, n, k):
    """Item 4 timing discipline: HIP events, warmup
    10 rounds of 3 calls, median of 11 measurements
    of 3 calls. call_factory(da, db, dc) -> status.
    Buffers are allocated once per shape."""
    rng = np.random.default_rng(SEED + m + n)
    a = rng.integers(-8, 8, size=(m, k), dtype=np.int8)
    b = rng.integers(-8, 8, size=(k, n), dtype=np.int8)
    da = hip.malloc(m * k)
    db = hip.malloc(k * n)
    dc = hip.malloc(m * n * 4)
    try:
        hip.h2d(da, np.ascontiguousarray(a.T).tobytes())
        hip.h2d(db, np.ascontiguousarray(b.T).tobytes())
        del a, b

        def call():
            rc = call_factory(da.value, db.value,
                              dc.value)
            if rc != 0:
                raise RuntimeError("gemm rc=%d" % rc)

        for _ in range(10):
            for _ in range(3):
                call()
        hip.sync()
        times = [hip.time_calls(call, 3)
                 for _ in range(11)]
        med = median(times)
    finally:
        hip.free(da)
        hip.free(db)
        hip.free(dc)
    ops = 2.0 * m * n * k
    tops = ops / (med / 1e3) / 1e12
    return med, tops


# ---------------- v2 module template ----------------
# Written into the run folder and shipped ONLY if
# a lever wins (see the ship stage in main). The
# winning gemm_ex parameters replace the tokens
# __WIN_ALGO__ / __WIN_SOL__ / __WIN_FLAGS__ /
# __WIN_DESC__. The module mirrors gfx1010_int8.py
# v1's device gate and raw route.

V2_TEMPLATE = r"""
# gfx1010_int8_v2.py -- INT8 quantized linear for
# the RX 5700 XT (gfx1010, RDNA1), version 2.
#
# Project library entry: SPEED SET item S3
# (int8-speed-pass). Identical route to v1
# (gfx1010_int8.py, item 4c): ctypes rocBLAS
# rocblas_gemm_ex, R_8I x R_8I -> R_32I, compute
# R_32I, per-channel weight scales + per-token
# activation scales, dequantize to FP16. The ONLY
# change from v1 is the gemm_ex parameter set,
# which a measured lever win selected on this
# card: __WIN_DESC__
#   WINNING_ALGO = __WIN_ALGO__
#   WINNING_SOLUTION_INDEX = __WIN_SOL__
#   WINNING_FLAGS = __WIN_FLAGS__
# torch._int_mm is NOT used (broken on gfx1010)
# and hipBLASLt is NOT used.
import ctypes
import glob
import os
import site as _site

import numpy as np

ROC_I8_R = 160
ROC_I32_R = 162
ROC_OP_N = 111
WIN_ALGO = __WIN_ALGO__
WIN_SOL = __WIN_SOL__
WIN_FLAGS = __WIN_FLAGS__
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
        self._props_fn = None
        try:
            fn = lib.hipGetDeviceProperties
            fn.restype = ctypes.c_int
            fn.argtypes = [ctypes.c_void_p,
                           ctypes.c_int]
            self._props_fn = fn
        except Exception:
            self._props_fn = None
        self._name_fn = None
        try:
            fn = lib.hipDeviceGetName
            fn.restype = ctypes.c_int
            fn.argtypes = [ctypes.c_char_p,
                           ctypes.c_int, ctypes.c_int]
            self._name_fn = fn
        except Exception:
            self._name_fn = None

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
        VP = ctypes.c_void_p
        return self.lib.rocblas_gemm_ex(
            self.handle, ROC_OP_N, ROC_OP_N, m, n, k,
            self._pai, VP(a_ptr), ROC_I8_R, m,
            VP(b_ptr), ROC_I8_R, k, self._pbi,
            VP(c_ptr), ROC_I32_R, m,
            VP(c_ptr), ROC_I32_R, m,
            ROC_I32_R, WIN_ALGO, WIN_SOL, WIN_FLAGS)

    def close(self):
        try:
            self.lib.rocblas_destroy_handle(
                self.handle)
        except Exception:
            pass


def quantize_weights_per_channel(w_fp32):
    w = np.ascontiguousarray(
        w_fp32, dtype=np.float32)
    amax = np.max(np.abs(w), axis=1)
    scales = np.where(amax > 0, amax / 127.0,
                      1.0).astype(np.float32)
    q = np.round(w / scales[:, None])
    q = np.clip(q, -127, 127).astype(np.int8)
    return np.ascontiguousarray(q), scales


def quantize_activations_per_token(x_fp32):
    x = np.ascontiguousarray(
        x_fp32, dtype=np.float32)
    amax = np.max(np.abs(x), axis=1)
    scales = np.where(amax > 0, amax / 127.0,
                      1.0).astype(np.float32)
    q = np.round(x / scales[:, None])
    q = np.clip(q, -127, 127).astype(np.int8)
    return np.ascontiguousarray(q), scales


class Gfx1010Int8:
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
    def __init__(self, ctx, weight_fp32):
        self.ctx = ctx
        w = np.ascontiguousarray(
            weight_fp32, dtype=np.float32)
        if w.ndim != 2:
            raise ValueError("weight must be 2D")
        self.out_features, self.in_features = w.shape
        self.weight_i8, self.weight_scales = \
            quantize_weights_per_channel(w)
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


def main():
    env_dir = sys.argv[1]
    out_path = sys.argv[2]
    run_dir = Path(sys.argv[3])
    module_v2_name = sys.argv[4]
    expect_root = Path(env_dir).resolve()
    log("int8 speed pass child env_dir=%s" % env_dir)
    log("run dir: %s" % run_dir)
    state = {"env_dir": env_dir,
             "run_dir": str(run_dir),
             "originals": ORIGINALS,
             "headers": {}, "levers": {},
             "exact_gates": {}, "records": [],
             "records_baseline_route": [],
             "batched": {}, "ship": None,
             "provenance": {}}

    def save():
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1)
        os.replace(tmp, out_path)

    save()

    import numpy as np
    state["numpy_version"] = np.__version__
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
        log("torch %s hip %s (under venv: %s) -- "
            "evidence only; torch is never used "
            "for INT8 here"
            % (state["torch_version"],
               state["hip_version"],
               state["torch_under_venv"]))
    except Exception as e:
        state["torch_version"] = None
        log("torch unavailable in venv: %r" % (e,))
    save()

    # ---------- stage 1: identity ----------
    disc = discover(str(expect_root))
    log("rocblas.dll: %s" % disc["rocblas"])
    log("amdhip64: %s" % disc["hip"])
    if not disc["rocblas"] or not disc["hip"]:
        state["fatal"] = "stack DLLs not found"
        save()
        log("FATAL: stack DLLs not found under the "
            "gfx1010 venv")
        return 14
    if not disc["rocblas_under"] or not disc["hip_under"]:
        state["fatal"] = ("a stack DLL resolved "
                          "outside the venv")
        save()
        log("FATAL: %s" % state["fatal"])
        return 14
    tl = os.path.join(os.path.dirname(disc["rocblas"]),
                      "rocblas", "library")
    if os.path.isdir(tl):
        os.environ.setdefault(
            "ROCBLAS_TENSILE_LIBPATH", tl)
        log("ROCBLAS_TENSILE_LIBPATH: %s" % tl)
    hip = Hip(disc["hip"])
    info, ok = provenance(disc["hip"])
    state["provenance"]["amdhip64"] = info
    save()
    if not ok:
        state["fatal"] = "amdhip64 provenance failed"
        save()
        log("FATAL: amdhip64 provenance failed")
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
        state["fatal"] = ("no HIP device named 5700; "
                          "refusing to run")
        save()
        log("FATAL: no HIP device named 5700 -- "
            "refusing to benchmark any other card")
        return 21
    arch_str = hip.arch_string(dev_idx)
    state["device"] = {"index": dev_idx,
                       "name": dev_name,
                       "arch_string": arch_str,
                       "arch_confirmed":
                           arch_str is not None}
    save()
    if arch_str is None:
        state["fatal"] = ("pinned device arch not "
                          "confirmed as gfx1010; "
                          "refusing to run")
        save()
        log("FATAL: pinned HIP device %d arch not "
            "confirmed as gfx1010 -- refusing to "
            "benchmark" % dev_idx)
        return 21
    rc = hip.lib.hipSetDevice(dev_idx)
    if rc != 0:
        state["fatal"] = "hipSetDevice rc=%d" % rc
        save()
        return 21
    log("pinned HIP device %d: %s (arch string in "
        "properties bytes: %s)"
        % (dev_idx, dev_name, arch_str))
    progress(1, 10, "pinned-gfx1010")

    # rocBLAS handle exists only AFTER the device
    # gate above has passed.
    try:
        rb = Rocblas(disc["rocblas"])
    except Exception as e:
        state["fatal"] = "rocblas handle: %r" % (e,)
        save()
        return 14
    info, ok = provenance(disc["rocblas"])
    state["provenance"]["rocblas.dll"] = info
    save()
    if not ok:
        state["fatal"] = "rocblas.dll provenance failed"
        save()
        log("FATAL: rocblas.dll provenance failed")
        return 14
    state["dlls"] = {"rocblas": disc["rocblas"],
                     "hip": disc["hip"]}
    save()

    # ---------- stage 2: header / DLL discovery ----
    hdr_paths = find_headers(str(expect_root))
    hdr_text, hdr_info = read_header_text(hdr_paths)
    state["headers"]["files"] = hdr_info
    algo_vals = parse_enum_values(
        hdr_text, "rocblas_gemm_algo")
    flag_vals = parse_enum_values(
        hdr_text, "rocblas_gemm_flags")
    state["headers"]["gemm_algo_values"] = algo_vals
    state["headers"]["gemm_flags_values"] = flag_vals
    decl_sol = gemm_ex_declares(
        hdr_text, "solution_index")
    decl_algo = gemm_ex_declares(hdr_text, "algo")
    state["headers"]["gemm_ex_declares"] = {
        "solution_index": decl_sol, "algo": decl_algo}
    ws_name = parse_workspace_setter(hdr_text)
    ws_in_dll = bool(ws_name) and dll_contains(
        disc["rocblas"], ws_name)
    state["headers"]["workspace_setter"] = {
        "declared_name": ws_name,
        "in_dll": ws_in_dll}
    sb_hdr = "rocblas_gemm_strided_batched_ex" \
        in hdr_text
    sb_dll = dll_contains(
        disc["rocblas"],
        "rocblas_gemm_strided_batched_ex")
    b_hdr = "rocblas_gemm_batched_ex" in hdr_text
    b_dll = dll_contains(
        disc["rocblas"], "rocblas_gemm_batched_ex")
    state["headers"]["batched_symbols"] = {
        "strided_batched": {"in_header": sb_hdr,
                            "in_dll": sb_dll},
        "batched": {"in_header": b_hdr,
                    "in_dll": b_dll}}
    log("headers found: %s"
        % {k: v.get("path") for k, v in
           hdr_info.items()})
    log("gemm_algo values from headers: %s"
        % algo_vals)
    log("gemm_flags values from headers: %s"
        % flag_vals)
    log("gemm_ex declares solution_index=%s algo=%s; "
        "workspace setter=%s (in dll: %s); batched "
        "symbols: strided hdr=%s dll=%s, plain "
        "hdr=%s dll=%s"
        % (decl_sol, decl_algo, ws_name, ws_in_dll,
           sb_hdr, sb_dll, b_hdr, b_dll))
    if not hdr_paths:
        log("  NOTE: no rocBLAS headers found under "
            "the venv; header-gated levers will be "
            "recorded as not exposed. The baseline "
            "route (proven by item 4) still runs.")
    save()
    progress(2, 10, "header-discovery-done")

    def route_call(algo, sol, flags):
        def call(da, db, dc):
            return rb.gemm_ex_i8(
                _cur[0], _cur[1], _cur[2], da, db, dc,
                algo=algo, sol=sol, flags=flags)
        return call

    _cur = [0, 0, 0]

    def gate_route(algo, sol, flags, shapes, tag):
        """Run the exact gate for one route over the
        given (M, N, K) shapes. Returns True only if
        every shape is exact."""
        call = route_call(algo, sol, flags)
        all_ok = True
        for (m, n, k) in shapes:
            _cur[0], _cur[1], _cur[2] = m, n, k
            ok_g, md = exact_gate(
                np, hip, call, m, n, k,
                SEED + m + n + k)
            key = "%s/%dx%dx%d" % (tag, m, n, k)
            state["exact_gates"][key] = {
                "pass": ok_g, "max_abs_diff": md,
                "algo": algo, "solution_index": sol,
                "flags": flags}
            log("  gate %s: %s (max abs diff %s)"
                % (key, "exact" if ok_g else "FAIL",
                   md))
            save()
            if not ok_g:
                all_ok = False
        return all_ok

    def time_with_route(algo, sol, flags, m, n, k):
        _cur[0], _cur[1], _cur[2] = m, n, k
        return time_route(
            np, hip, route_call(algo, sol, flags),
            m, n, k)

    # ---------- stage 3: baseline route ----------
    base_ok = gate_route(BASE_ALGO, BASE_SOL,
                         BASE_FLAGS, SCREEN_GATES,
                         "baseline-screen")
    if base_ok:
        base_ok = gate_route(BASE_ALGO, BASE_SOL,
                             BASE_FLAGS, [FULL_GATE],
                             "baseline-full")
    state["baseline_exact"] = base_ok
    save()
    if not base_ok:
        state["verdict"] = (
            "FAIL: the proven baseline gemm_ex route "
            "is NOT exact in this run; nothing was "
            "timed and nothing ships. See "
            "exact_gates.")
        save()
        log("RESULT: %s" % state["verdict"])
        rb.close()
        return 0
    base_probe = {}
    for m in PROBE_MS:
        # Gate THIS probe shape for the baseline
        # route before timing it there: the screen
        # gates and the single full gate do not
        # cover M=1024 / M=2048 at N=K=4096.
        probe_ok = gate_route(
            BASE_ALGO, BASE_SOL, BASE_FLAGS,
            [(m, PROBE_N, PROBE_K)],
            "baseline-probe")
        if not probe_ok:
            state["baseline_exact"] = False
            state["verdict"] = (
                "FAIL: the proven baseline gemm_ex "
                "route is NOT exact at probe shape "
                "M=%d N=%d K=%d in this run; that "
                "shape was not timed and nothing "
                "ships. See exact_gates."
                % (m, PROBE_N, PROBE_K))
            save()
            log("RESULT: %s" % state["verdict"])
            rb.close()
            return 0
        med, tops = time_with_route(
            BASE_ALGO, BASE_SOL, BASE_FLAGS,
            m, PROBE_N, PROBE_K)
        base_probe[m] = {"median_ms": med,
                         "tops": tops}
        log("  baseline M=%d N=%d K=%d: %.2f TOPS "
            "(median %.3f ms) | originals: probe "
            "5.17-5.33, module 5.18-5.31"
            % (m, PROBE_N, PROBE_K, tops, med))
        save()
    state["baseline_probe"] = {
        str(m): v for m, v in base_probe.items()}
    save()
    progress(3, 10, "baseline-probe-done")

    # ---------- stage 4: lever screening ----------
    # Candidate routes: (lever, label, algo, sol,
    # flags). Each must pass BOTH screening gates
    # before it is timed at the probe shapes.
    candidates = []
    for name, val in sorted(algo_vals.items(),
                            key=lambda kv: kv[1]):
        if val != BASE_ALGO:
            candidates.append(
                ("algo", "algo:%s=%d" % (name, val),
                 val, BASE_SOL, BASE_FLAGS))
    for name, val in sorted(flag_vals.items(),
                            key=lambda kv: kv[1]):
        if val != BASE_FLAGS:
            candidates.append(
                ("flags", "flags:%s=%d" % (name, val),
                 BASE_ALGO, BASE_SOL, val))
    if decl_sol:
        for sol in range(1, SOL_PROBE_MAX + 1):
            candidates.append(
                ("solution_index",
                 "solution_index:%d" % sol,
                 BASE_ALGO, sol, BASE_FLAGS))
    else:
        state["levers"]["solution_index"] = {
            "status": "not-exposed",
            "reason": ("the installed headers' "
                       "rocblas_gemm_ex declaration "
                       "does not name a solution_index "
                       "parameter (or no headers were "
                       "found); indices were not "
                       "probed blind")}
        log("  lever solution_index: not exposed "
            "by the header declaration; skipped")
    if not algo_vals:
        state["levers"]["algo"] = {
            "status": "not-exposed",
            "reason": ("no rocblas_gemm_algo values "
                       "parsed from the installed "
                       "headers")}
    if not flag_vals:
        state["levers"]["flags"] = {
            "status": "not-exposed",
            "reason": ("no rocblas_gemm_flags values "
                       "parsed from the installed "
                       "headers")}
    save()
    lever_results = []
    for (lever, label, algo, sol, flags) in candidates:
        if deadline_hit():
            log("  lever screening stopped: soft "
                "deadline")
            state["deadline_hit_levers"] = True
            break
        ok_g = gate_route(algo, sol, flags,
                          SCREEN_GATES,
                          "lever-" + label)
        entry = {"lever": lever, "label": label,
                 "algo": algo, "solution_index": sol,
                 "flags": flags,
                 "screen_exact": ok_g}
        if not ok_g:
            entry["status"] = "rejected-not-exact"
            log("  lever %s: REJECTED (not exact)"
                % label)
            lever_results.append(entry)
            save()
            continue
        tops_by_m = {}
        probe_ok = True
        for m in PROBE_MS:
            # Gate THIS probe shape for THIS route
            # before timing it there: the screen
            # gates and the single full gate do
            # not cover every probe shape, so a
            # win must never rest on a timing from
            # a not-yet-shape-gated route.
            shape_ok = gate_route(
                algo, sol, flags,
                [(m, PROBE_N, PROBE_K)],
                "lever-probe-" + label)
            if not shape_ok:
                probe_ok = False
                entry["probe_gate_exact"] = False
                entry["status"] = (
                    "rejected-not-exact-probe-shape")
                log("  lever %s: REJECTED (not "
                    "exact at probe shape M=%d); "
                    "that shape was not timed"
                    % (label, m))
                break
            med, tops = time_with_route(
                algo, sol, flags, m, PROBE_N, PROBE_K)
            tops_by_m[m] = {"median_ms": med,
                            "tops": tops}
            log("  lever %s M=%d: %.2f TOPS vs "
                "baseline %.2f"
                % (label, m, tops,
                   base_probe[m]["tops"]))
        if not probe_ok:
            lever_results.append(entry)
            save()
            continue
        entry["probe_gate_exact"] = True
        entry["tops_by_m"] = {
            str(m): v for m, v in tops_by_m.items()}
        wins = sum(
            1 for m in PROBE_MS
            if tops_by_m[m]["tops"]
            >= base_probe[m]["tops"] * WIN_MARGIN)
        entry["probe_shapes_beating_by_margin"] = wins
        entry["status"] = "timed"
        lever_results.append(entry)
        save()
    state["lever_results"] = lever_results
    save()
    progress(4, 10, "lever-screening-done")

    # ---------- stage 5: winner selection ----------
    winner = None
    for entry in lever_results:
        if entry.get("status") != "timed":
            continue
        if entry["probe_shapes_beating_by_margin"] \
                < WIN_MIN_SHAPES:
            entry["win"] = False
            continue
        # A win must survive the full-size gate.
        ok_full = gate_route(
            entry["algo"], entry["solution_index"],
            entry["flags"], [FULL_GATE],
            "winner-" + entry["label"])
        entry["full_gate_exact"] = ok_full
        if not ok_full:
            entry["win"] = False
            continue
        score = sum(
            entry["tops_by_m"][str(m)]["tops"]
            / base_probe[m]["tops"] for m in PROBE_MS)
        entry["win"] = True
        entry["probe_score"] = score
        if winner is None \
                or score > winner["probe_score"]:
            winner = entry
    state["winner"] = (
        {"lever": winner["lever"],
         "label": winner["label"],
         "algo": winner["algo"],
         "solution_index": winner["solution_index"],
         "flags": winner["flags"]}
        if winner else None)
    if winner:
        log("  WINNER: %s (probe score %.3f over %d "
            "shapes)" % (winner["label"],
                         winner["probe_score"],
                         len(PROBE_MS)))
    else:
        log("  no lever beat the baseline route by "
            ">= %.0f%% at >= %d probe shapes; the "
            "sweeps below use the baseline route"
            % ((WIN_MARGIN - 1.0) * 100.0,
               WIN_MIN_SHAPES))
    save()
    progress(5, 10, "winner-selected")

    # The route used for the coverage sweeps.
    if winner:
        use_algo = winner["algo"]
        use_sol = winner["solution_index"]
        use_flags = winner["flags"]
        use_label = winner["label"]
    else:
        use_algo, use_sol, use_flags = (
            BASE_ALGO, BASE_SOL, BASE_FLAGS)
        use_label = "baseline"

    # ---------- stage 6: workspace lever ----------
    ws_entry = {"status": "not-exposed",
                "declared_name": ws_name,
                "in_dll": ws_in_dll}
    if ws_name and ws_in_dll:
        ws_entry["status"] = "exposed-not-timed"
        ws_entry["reason"] = (
            "a workspace setter matching the "
            "(handle, void*, size_t) pattern is "
            "declared and exported, but rocblas_"
            "gemm_ex on this stack takes no "
            "workspace argument (its declaration "
            "was checked above), so there is no "
            "callable workspace lever inside the "
            "proven gemm_ex route; recorded, not "
            "forced")
        log("  lever workspace: setter %s exists "
            "but gemm_ex takes no workspace "
            "argument; recorded as not applicable "
            "to this route" % ws_name)
    else:
        ws_entry["reason"] = (
            "no workspace setter with the parsed "
            "parameter pattern is declared in the "
            "installed headers and exported by "
            "rocblas.dll; rocblas_gemm_ex itself "
            "takes no workspace argument")
        log("  lever workspace: not exposed by "
            "this stack")
    state["levers"]["workspace"] = ws_entry
    save()
    progress(6, 10, "workspace-lever-done")

    # ---------- stage 7: baseline-family sweep ----
    fam_ok = True
    fam_done = 0
    for m in BASELINE_MS:
        if deadline_hit():
            log("  baseline-family sweep stopped: "
                "soft deadline at M=%d" % m)
            state["deadline_hit_family"] = True
            fam_ok = False
            break
        n, k = PROBE_N, PROBE_K
        _cur[0], _cur[1], _cur[2] = m, n, k
        ok_g, md = exact_gate(
            np, hip,
            route_call(use_algo, use_sol, use_flags),
            m, n, k, SEED + m + n + k)
        key = "family-%s/%dx%dx%d" % (use_label, m, n, k)
        state["exact_gates"][key] = {
            "pass": ok_g, "max_abs_diff": md}
        save()
        if not ok_g:
            log("  family gate FAIL at M=%d (max "
                "abs diff %s); shape NOT timed"
                % (m, md))
            fam_ok = False
            continue
        med, tops = time_with_route(
            use_algo, use_sol, use_flags, m, n, k)
        rec = {"m": m, "n": n, "k": k,
               "median_ms": med, "tops": tops,
               "route": use_label}
        state["records"].append(rec)
        log("  sweep M=%d N=%d K=%d: %.2f TOPS "
            "(median %.3f ms, route %s)"
            % (m, n, k, tops, med, use_label))
        fam_done += 1
        save()
    state["family_complete"] = (
        fam_done == len(BASELINE_MS))
    save()
    progress(7, 10, "baseline-family-done")

    # ---------- stage 8: extra shapes ------------
    extra_done = 0
    for (m, n, k) in EXTRA_SHAPES:
        if deadline_hit():
            log("  extra-shape sweep stopped: soft "
                "deadline at %dx%dx%d" % (m, n, k))
            state["deadline_hit_extra"] = True
            break
        _cur[0], _cur[1], _cur[2] = m, n, k
        ok_g, md = exact_gate(
            np, hip,
            route_call(use_algo, use_sol, use_flags),
            m, n, k, SEED + m + n + k)
        key = "extra-%s/%dx%dx%d" % (use_label, m, n, k)
        state["exact_gates"][key] = {
            "pass": ok_g, "max_abs_diff": md}
        save()
        if not ok_g:
            log("  extra gate FAIL at %dx%dx%d "
                "(max abs diff %s); NOT timed"
                % (m, n, k, md))
            state.setdefault(
                "extra_gate_failures", []).append(
                {"m": m, "n": n, "k": k,
                 "max_abs_diff": md})
            continue
        med, tops = time_with_route(
            use_algo, use_sol, use_flags, m, n, k)
        rec = {"m": m, "n": n, "k": k,
               "median_ms": med, "tops": tops,
               "route": use_label}
        state["records"].append(rec)
        log("  extra M=%d N=%d K=%d: %.2f TOPS "
            "(median %.3f ms)" % (m, n, k, tops, med))
        extra_done += 1
        save()
    state["extra_complete"] = (
        extra_done == len(EXTRA_SHAPES))
    save()
    progress(8, 10, "extra-shapes-done")

    # Also record the baseline route at the probe
    # shapes inside the records table when a winner
    # route was used, so the catalog holds both.
    if winner:
        for m in PROBE_MS:
            state["records_baseline_route"].append(
                {"m": m, "n": PROBE_N, "k": PROBE_K,
                 "median_ms": base_probe[m]["median_ms"],
                 "tops": base_probe[m]["tops"],
                 "route": "baseline"})
        save()

    # ---------- stage 9: batched levers ----------
    bm, bn, bk = BATCH_SHAPE
    for kind, hdr_ok, dll_ok in (
            ("strided_batched", sb_hdr, sb_dll),
            ("batched", b_hdr, b_dll)):
        entry = {"in_header": hdr_ok, "in_dll": dll_ok,
                 "shape": {"m": bm, "n": bn, "k": bk},
                 "batch_count": BATCH_COUNT}
        state["batched"][kind] = entry
        # Distinguish "not run" from "gated and
        # failed": the not-run branches below set
        # exact_gate="not-run" on the batched
        # entry ONLY and add NO exact_gates entry,
        # so all_exact is untouched by them. Once
        # bench_batched is actually entered, its
        # gate_recorder writes a real pass/fail
        # entry into exact_gates under batched_key,
        # and that entry participates in all_exact
        # exactly like every other gate: a failed
        # batched gate therefore blocks the
        # catalog entry, blocks any ship, and
        # forces the non-PASS verdict below.
        batched_key = "batched-%s/%dx%dx%dx%d" % (
            kind, bm, bn, bk, BATCH_COUNT)
        entry["exact_gate"] = "not-run"
        entry["exact_gate_key"] = batched_key
        if not (hdr_ok and dll_ok):
            entry["status"] = "not-exposed"
            entry["reason"] = (
                "symbol must appear in BOTH an "
                "installed header and rocblas.dll; "
                "header=%s dll=%s" % (hdr_ok, dll_ok))
            log("  batched lever %s: not exposed "
                "(header=%s, dll=%s)"
                % (kind, hdr_ok, dll_ok))
            save()
            continue
        if deadline_hit():
            entry["status"] = "not-run-deadline"
            save()
            continue
        sym = ("rocblas_gemm_strided_batched_ex"
               if kind == "strided_batched"
               else "rocblas_gemm_batched_ex")
        if not rb.bind_optional(sym):
            entry["status"] = "bind-failed"
            save()
            continue

        def record_batched_gate(passed, max_diff,
                                _key=batched_key,
                                _kind=kind,
                                _entry=entry):
            state["exact_gates"][_key] = {
                "pass": bool(passed),
                "max_abs_diff": max_diff,
                "batched_kind": _kind,
                "batch_count": BATCH_COUNT}
            _entry["exact_gate"] = (
                "gated-pass" if passed
                else "gated-fail")
            log("  gate %s: %s (max abs diff %s)"
                % (_key,
                   "exact" if passed else "FAIL",
                   max_diff))
            save()

        try:
            tops_b = bench_batched(
                np, hip, rb, kind, bm, bn, bk,
                BATCH_COUNT,
                gate_recorder=record_batched_gate)
            entry.update(tops_b)
            entry["status"] = "timed"
            log("  batched %s: per-GEMM %.2f TOPS, "
                "aggregate %.2f TOPS (batch %d)"
                % (kind, tops_b["tops_per_gemm"],
                   tops_b["tops_aggregate"],
                   BATCH_COUNT))
        except Exception as e:
            entry["status"] = "error"
            entry["error"] = "%r" % (e,)
            if batched_key not in \
                    state["exact_gates"]:
                # bench_batched was entered but
                # raised before its recorder could
                # run (for example the gate call
                # itself failed): that is gated-
                # and-failed, not not-run, so
                # record the failing gate here. If
                # the recorder already ran (a
                # timing-phase raise after a passed
                # gate), its recorded verdict
                # stands and is not overwritten.
                state["exact_gates"][batched_key] = {
                    "pass": False,
                    "max_abs_diff": None,
                    "batched_kind": kind,
                    "batch_count": BATCH_COUNT,
                    "error": "%r" % (e,)}
                entry["exact_gate"] = "gated-fail"
            log("  batched %s failed: %r" % (kind, e))
        save()
    progress(9, 10, "batched-levers-done")

    # ---------- stage 10: ship + catalog ----------
    # exact_gates now includes any batched gate
    # that was actually run (stage 9), so a
    # batched exactness failure makes all_exact
    # False here; batched routes that were not
    # run have no exact_gates entry and do not
    # affect this. all_exact=False in turn
    # blocks the ship above-branch, blocks the
    # catalog entry below, and selects the FAIL
    # verdict at the end of this stage.
    all_exact = all(
        v.get("pass") for v in
        state["exact_gates"].values()) \
        and len(state["exact_gates"]) > 0
    ship = {"attempted": False, "shipped": False,
            "reason": None, "target": None}
    module_v2_path = run_dir / module_v2_name
    if winner and all_exact:
        # A lever won and changes the callable path:
        # build the v2 module and ship it under
        # item 4c's discipline.
        desc = ("%s (algo=%d, solution_index=%d, "
                "flags=%d), selected by item S3 for "
                "beating the baseline route by >= "
                "3%% at >= %d probe shapes and "
                "passing the full-size exact gate."
                % (winner["label"], use_algo, use_sol,
                   use_flags, WIN_MIN_SHAPES))
        v2_text = V2_TEMPLATE.replace(
            "__WIN_ALGO__", str(use_algo)).replace(
            "__WIN_SOL__", str(use_sol)).replace(
            "__WIN_FLAGS__", str(use_flags)).replace(
            "__WIN_DESC__", desc)
        module_v2_path.write_text(
            v2_text, encoding="utf-8")
        state["module_v2_file"] = {
            "path": str(module_v2_path),
            "size": module_v2_path.stat().st_size,
            "sha256": sha256_file(module_v2_path)}
        # Verify the v2 module itself: import it
        # from the run folder and re-run the exact
        # gate through ITS callable path.
        v2_ok = False
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "gfx1010_int8_v2", str(module_v2_path))
            v2mod = importlib.util.module_from_spec(
                spec)
            spec.loader.exec_module(v2mod)
            v2ctx = v2mod.Gfx1010Int8(
                str(expect_root))
            a_g, b_g = int_pair(
                np, 256, 256, 256, SEED + 4242)
            ref_g = a_g.astype(np.int64) \
                @ b_g.astype(np.int64)
            got_g = v2ctx.raw_int8_gemm(
                a_g, b_g).astype(np.int64)
            md_g = int(np.max(np.abs(got_g - ref_g)))
            v2_ok = (md_g == 0)
            state["module_v2_exact"] = {
                "pass": v2_ok, "max_abs_diff": md_g}
            log("  v2 module self-check: %s (max "
                "abs diff %d)"
                % ("exact" if v2_ok else "FAIL", md_g))
        except Exception as e:
            state["module_v2_exact"] = {
                "pass": False, "error": "%r" % (e,)}
            log("  v2 module self-check raised: %r"
                % (e,))
        save()
        if v2_ok:
            ship["attempted"] = True
            try:
                sps = [p for p in
                       site.getsitepackages()
                       if os.path.isdir(p)]
                root_s = str(expect_root)
                in_venv = [
                    p for p in sps
                    if os.path.commonpath(
                        [root_s,
                         os.path.realpath(p)]) == root_s]
                target_dir = in_venv[0] if in_venv \
                    else None
                if target_dir is None:
                    ship["reason"] = (
                        "no site-packages directory "
                        "inside the venv; not shipped")
                else:
                    target = Path(target_dir) \
                        / module_v2_name
                    ship["target"] = str(target)
                    src_bytes = \
                        module_v2_path.read_bytes()
                    src_hash = sha256_bytes(src_bytes)
                    if target.is_file():
                        old_hash = sha256_file(target)
                        if old_hash == src_hash:
                            ship["shipped"] = True
                            ship["reason"] = (
                                "identical v2 module "
                                "already present in "
                                "site-packages")
                        else:
                            ship["reason"] = (
                                "site-packages "
                                "already holds a "
                                "DIFFERENT %s; never "
                                "overwritten"
                                % module_v2_name)
                    else:
                        if os.path.commonpath(
                                [root_s,
                                 str(target.resolve())]) \
                                != root_s:
                            ship["reason"] = (
                                "ship target %s is "
                                "not inside the "
                                "venv; not shipped"
                                % target)
                        else:
                            target.write_bytes(
                                src_bytes)
                            if sha256_file(target) \
                                    == src_hash:
                                ship["shipped"] = True
                                ship["reason"] = (
                                    "lever win verified "
                                    "and v2 module "
                                    "self-check exact; "
                                    "copied into site-"
                                    "packages and "
                                    "verified by "
                                    "SHA-256")
                            else:
                                ship["reason"] = (
                                    "post-copy SHA-256 "
                                    "mismatch; ship "
                                    "not trusted")
            except Exception as e:
                ship["reason"] = (
                    "ship exception: %r" % (e,))
        else:
            ship["reason"] = (
                "v2 module self-check was not exact; "
                "not shipped")
    elif winner:
        ship["reason"] = (
            "a lever won but some exact gate failed; "
            "ship requires all gates exact")
    else:
        ship["reason"] = (
            "no lever beat the baseline route; "
            "catalog-only outcome, no new module "
            "file (the callable path is unchanged)")
    state["ship"] = ship
    log("  ship: attempted=%s shipped=%s reason=%s "
        "target=%s" % (ship["attempted"],
                       ship["shipped"], ship["reason"],
                       ship["target"]))
    save()

    # Catalog entry: emitted whenever exactness
    # passed everywhere it was gated.
    catalog = None
    if all_exact and state["records"]:
        best_probe = None
        if winner:
            best_probe = winner["label"]
        catalog = {
            "entry": "1-extended (S3)",
            "item": "S3",
            "extends_entry": 1,
            "module": ("gfx1010_int8.py (v1, "
                       "unchanged)"
                       if not ship["shipped"]
                       else module_v2_name),
            "module_v2_shipped": ship["shipped"],
            "module_v2_target": ship["target"],
            "kernel_path": (
                "rocBLAS rocblas_gemm_ex via ctypes: "
                "R_8I x R_8I -> R_32I, compute "
                "R_32I; route used for the sweep: "
                + use_label),
            "device": state["device"]["name"],
            "arch": state["device"]["arch_string"],
            "originals": ORIGINALS,
            "baseline_probe_this_run": state.get(
                "baseline_probe"),
            "per_shape_tops": [
                {"m": r["m"], "n": r["n"],
                 "k": r["k"], "tops": r["tops"],
                 "median_ms": r["median_ms"],
                 "route": r["route"]}
                for r in state["records"]],
            "lever_results": lever_results,
            "batched": state["batched"],
            "workspace_lever": state["levers"].get(
                "workspace"),
            "winning_lever": state["winner"],
            "coverage": {
                "baseline_family_complete":
                    state.get("family_complete"),
                "extra_shapes_complete":
                    state.get("extra_complete")},
            "date": time.strftime("%Y-%m-%d"),
            "job_id": run_dir.name}
    state["catalog_entry"] = catalog

    new_best = None
    fam_tops = [r["tops"] for r in state["records"]
                if r["n"] == 4096 and r["k"] == 4096]
    if fam_tops:
        new_best = max(fam_tops)
    if not all_exact:
        verdict = (
            "FAIL: at least one exact gate failed; "
            "affected shapes were not timed and "
            "nothing shipped. See exact_gates.")
    elif winner and ship["shipped"]:
        verdict = (
            "PASS + SPEED WIN: lever %s beat the "
            "baseline route; new best %.2f TOPS at "
            "N=K=4096 (originals 5.18-5.33); "
            "gfx1010_int8_v2.py shipped to %s; "
            "coverage: family complete=%s, extra "
            "complete=%s"
            % (winner["label"], new_best,
               ship["target"],
               state.get("family_complete"),
               state.get("extra_complete")))
    elif winner:
        verdict = (
            "PASS + SPEED WIN (catalog-only): lever "
            "%s beat the baseline route; new best "
            "%.2f TOPS at N=K=4096 (originals "
            "5.18-5.33); module NOT shipped: %s; "
            "coverage: family complete=%s, extra "
            "complete=%s"
            % (winner["label"], new_best,
               ship["reason"],
               state.get("family_complete"),
               state.get("extra_complete")))
    else:
        verdict = (
            "PASS, NO LEVER BEAT gemm_ex DEFAULT: "
            "every exposed algo/flags/solution_index "
            "lever was gated and measured (see "
            "lever_results); best this run %.2f TOPS "
            "at N=K=4096 vs originals 5.18-5.33; "
            "coverage widened only: family "
            "complete=%s, extra complete=%s; "
            "catalog-only, no new module"
            % (new_best if new_best is not None
               else -1.0,
               state.get("family_complete"),
               state.get("extra_complete")))
    state["verdict"] = verdict
    save()
    progress(10, 10, "done")
    log("RESULT: %s" % verdict)
    rb.close()
    return 0


def bench_batched(np, hip, rb, kind, m, n, k, batch,
                  gate_recorder=None):
    """Exactness-gate then time one batched route.
    Gate: batch copies of the same small-range
    inputs; every batch slice must equal the int64
    reference exactly. Timing reports per-GEMM and
    aggregate TOPS honestly. gate_recorder, when
    given, is called exactly once with
    (passed, max_abs_diff) as soon as the gate
    verdict is known and BEFORE any timing, so
    the caller can record the gate in
    state["exact_gates"]; a route that is never
    called here (symbols absent / not run) gets
    no such call and no exact_gates entry."""
    a, b = int_pair(np, m, k, n, SEED + 777)
    ref = a.astype(np.int64) @ b.astype(np.int64)
    a_bytes = np.ascontiguousarray(a.T).tobytes()
    b_bytes = np.ascontiguousarray(b.T).tobytes()
    total_a = len(a_bytes) * batch
    total_b = len(b_bytes) * batch
    total_c = m * n * 4 * batch
    da = hip.malloc(total_a)
    db = hip.malloc(total_b)
    dc = hip.malloc(total_c)
    try:
        hip.h2d(da, a_bytes * batch)
        hip.h2d(db, b_bytes * batch)
        if kind == "strided_batched":
            rc = rb.gemm_strided_batched_i8(
                m, n, k, da.value, db.value,
                dc.value, batch)
        else:
            a_ptrs = [da.value + i * len(a_bytes)
                      for i in range(batch)]
            b_ptrs = [db.value + i * len(b_bytes)
                      for i in range(batch)]
            c_ptrs = [dc.value + i * m * n * 4
                      for i in range(batch)]
            pa = hip.malloc(8 * batch)
            pb = hip.malloc(8 * batch)
            pc = hip.malloc(8 * batch)
            try:
                hip.h2d(pa, np.array(
                    a_ptrs, dtype=np.uint64).tobytes())
                hip.h2d(pb, np.array(
                    b_ptrs, dtype=np.uint64).tobytes())
                hip.h2d(pc, np.array(
                    c_ptrs, dtype=np.uint64).tobytes())
                rc = rb.gemm_batched_i8(
                    m, n, k, pa.value, pb.value,
                    pc.value, batch)
            finally:
                hip.free(pa)
                hip.free(pb)
                hip.free(pc)
        if rc != 0:
            # The gate call itself failed: this
            # route WAS gated and it failed, which
            # is distinct from never being run.
            if gate_recorder is not None:
                gate_recorder(False, None)
            raise RuntimeError(
                "batched gemm rc=%d" % rc)
        hip.sync()
        raw = hip.d2h(dc, total_c)
        got_all = np.frombuffer(
            raw, dtype=np.int32).reshape(
            (batch, m, n), order="F")
        max_diff = 0
        for i in range(batch):
            d = int(np.max(np.abs(
                got_all[i].astype(np.int64) - ref)))
            max_diff = max(max_diff, d)
        if gate_recorder is not None:
            gate_recorder(max_diff == 0, max_diff)
        if max_diff != 0:
            raise RuntimeError(
                "batched gate not exact: max abs "
                "diff %d" % max_diff)

        def call():
            if kind == "strided_batched":
                rc2 = rb.gemm_strided_batched_i8(
                    m, n, k, da.value, db.value,
                    dc.value, batch)
            else:
                rc2 = rb.gemm_batched_i8(
                    m, n, k, pa2[0], pa2[1], pa2[2],
                    batch)
            if rc2 != 0:
                raise RuntimeError(
                    "batched gemm rc=%d" % rc2)

        if kind == "batched":
            # Rebuild the pointer arrays for timing
            # (they were freed after the gate).
            a_ptrs = [da.value + i * len(a_bytes)
                      for i in range(batch)]
            b_ptrs = [db.value + i * len(b_bytes)
                      for i in range(batch)]
            c_ptrs = [dc.value + i * m * n * 4
                      for i in range(batch)]
            pa = hip.malloc(8 * batch)
            pb = hip.malloc(8 * batch)
            pc = hip.malloc(8 * batch)
            hip.h2d(pa, np.array(
                a_ptrs, dtype=np.uint64).tobytes())
            hip.h2d(pb, np.array(
                b_ptrs, dtype=np.uint64).tobytes())
            hip.h2d(pc, np.array(
                c_ptrs, dtype=np.uint64).tobytes())
            pa2 = [pa.value, pb.value, pc.value]
            try:
                for _ in range(10):
                    for _ in range(3):
                        call()
                hip.sync()
                times = [hip.time_calls(call, 3)
                         for _ in range(11)]
            finally:
                hip.free(pa)
                hip.free(pb)
                hip.free(pc)
        else:
            for _ in range(10):
                for _ in range(3):
                    call()
            hip.sync()
            times = [hip.time_calls(call, 3)
                     for _ in range(11)]
        med = median(times)
    finally:
        hip.free(da)
        hip.free(db)
        hip.free(dc)
    ops_one = 2.0 * m * n * k
    return {"exact_max_abs_diff": 0,
            "median_ms_per_batch_call": med,
            "tops_per_gemm": ops_one
            / (med / batch / 1e3) / 1e12,
            "tops_aggregate": ops_one * batch
            / (med / 1e3) / 1e12}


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
    log("=== INT8 SPEED PASS: RX 5700 XT (gfx1010) "
        "-- SPEED SET item S3 ===")
    log("  Baseline to beat: item 4 probe 5.17-5.33 "
        "TOPS, item 4c module 5.18-5.31 TOPS "
        "(range 5.18-5.30) at N=K=4096. Levers are "
        "verified from the installed headers / DLL "
        "at runtime; every route is exact-gated "
        "before it is timed.")
    progress(0, TOTAL_STAGES, "start")

    # ---- stage 1: LM Studio gate (fail-closed) ----
    lm_status, lm_detail = lm_loaded_models()
    if lm_status != "clear":
        verdict = ("not-run: LM Studio gate: %s: %s"
                   % (lm_status, lm_detail))
        log("ABORT: %s" % verdict)
        # This path returns before the env/clock
        # stages below, so sample clock/power
        # here, mirroring the other early paths:
        # log_gpu_state always returns a string
        # (a captured-via note or an explicit
        # "unavailable: ..." reason), never None.
        # The try/except keeps that guarantee
        # even if the sampler itself raises.
        try:
            GPU_STATE_START = log_gpu_state("start")
        except Exception as e:
            GPU_STATE_START = (
                "unavailable: GPU clock/power "
                "sampling raised on the LM-abort "
                "path: %r" % (e,))
            log("  GPU clock/power: %s"
                % GPU_STATE_START)
        try:
            gpu_end = log_gpu_state("end")
        except Exception as e:
            gpu_end = (
                "unavailable: GPU clock/power "
                "sampling raised on the LM-abort "
                "path: %r" % (e,))
            log("  GPU clock/power: %s" % gpu_end)
        emit_result({"item": "S3",
                     "status": "aborted"
                     if lm_status == "loaded"
                     else "blocked",
                     "verdict": verdict,
                     "gpu_state_start": GPU_STATE_START,
                     "gpu_state_end": gpu_end})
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
        emit_result({"item": "S3", "status": "blocked",
                     "verdict": verdict,
                     "gpu_state_start": GPU_STATE_START,
                     "gpu_state_end": gpu_end})
        return 0

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    child_path = RUN_DIR / "int8sp_child.py"
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    out_path = RUN_DIR / "int8-speed-pass-results.json"
    log("run dir: %s" % RUN_DIR)
    log("+ %s %s" % (venv_py, child_path))
    progress(3, TOTAL_STAGES, "child-launching")
    # subprocess.run ONLY (house rule for this job):
    # the child's stdout/stderr stream straight to
    # this job's log, stdin is DEVNULL, and the
    # timeout is enforced by subprocess.run itself
    # (it terminates its own child on expiry).
    rc = None
    timed_out = False
    try:
        p = subprocess.run(
            [str(venv_py), str(child_path),
             str(TEST_VENV), str(out_path),
             str(RUN_DIR), MODULE_V2_NAME],
            stdin=subprocess.DEVNULL,
            timeout=CHILD_TIMEOUT_S)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        log("child timed out after %ds "
            "(subprocess.run terminated it)"
            % CHILD_TIMEOUT_S)
    log("child exit %s (timed_out=%s)"
        % (rc, timed_out))
    progress(4, TOTAL_STAGES, "child-done")

    gpu_end = log_gpu_state("end")
    progress(5, TOTAL_STAGES, "gpu-state-end-done")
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
                   state["device"].get("arch_string")))
        log("headers: algo=%s flags=%s declares=%s"
            % (state.get("headers", {}).get(
                "gemm_algo_values"),
               state.get("headers", {}).get(
                "gemm_flags_values"),
               state.get("headers", {}).get(
                "gemm_ex_declares")))
        log("winner: %s" % state.get("winner"))
        for rec in state.get("records", []):
            log("  int8 M=%d N=%d K=%d: %.2f TOPS "
                "(median %.3f ms, route %s)"
                % (rec["m"], rec["n"], rec["k"],
                   rec["tops"], rec["median_ms"],
                   rec["route"]))
        for lr in state.get("lever_results", []):
            log("  lever %s: status=%s wins=%s"
                % (lr.get("label"), lr.get("status"),
                   lr.get(
                       "probe_shapes_beating_by_margin")))
        log("batched: %s"
            % {k: v.get("status")
               for k, v in state.get(
                   "batched", {}).items()})
        log("ship: %s" % state.get("ship"))
        if state.get("verdict"):
            log("verdict: %s" % state["verdict"])
        if state.get("fatal"):
            log("fatal: %s" % state["fatal"])
        log("results: %s" % out_path)
    verdict = (state or {}).get(
        "verdict",
        "not-run: child produced no verdict "
        "(exit %s, timed_out=%s)" % (rc, timed_out))
    status = "done"
    if timed_out or (state or {}).get("fatal"):
        status = "blocked"
    elif not (state or {}).get("verdict", "") \
            .startswith("PASS"):
        status = "failed"
    summary = {"item": "S3", "status": status,
               "verdict": verdict,
               "job_id": RUN_DIR.name,
               "date": time.strftime("%Y-%m-%d"),
               "run_dir": str(RUN_DIR),
               "results_file": str(out_path),
               "gpu_state_start": GPU_STATE_START,
               "gpu_state_end": gpu_end}
    if state:
        summary["device"] = state.get("device")
        summary["headers"] = state.get("headers")
        summary["winner"] = state.get("winner")
        summary["lever_results"] = state.get(
            "lever_results")
        summary["batched"] = state.get("batched")
        summary["ship"] = state.get("ship")
        summary["catalog_entry"] = state.get(
            "catalog_entry")
        summary["records"] = state.get("records")
    emit_result(summary)
    progress(6, TOTAL_STAGES, "done")
    log("=== INT8 SPEED PASS DONE (status=%s) ==="
        % status)
    # A timed-out child left rc=None and status
    # "blocked" in RESULT_JSON above; it must
    # also exit NON-ZERO at process level, so
    # rc=None on a timeout maps to 124, never 0.
    # Real child exit codes propagate unchanged.
    if timed_out:
        return 124
    if rc is None:
        return 1
    return rc


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        try:
            emit_result({
                "item": "S3", "status": "blocked",
                "verdict": ("not-run: parent crashed "
                            "before completion; see "
                            "traceback above"),
                "gpu_state_start": (
                    GPU_STATE_START or
                    "unavailable: parent crashed "
                    "before the start GPU clock/power "
                    "state could be sampled"),
                "gpu_state_end": (
                    "unavailable: parent crashed "
                    "before the end GPU clock/power "
                    "state could be sampled")})
        except Exception:
            pass
        sys.exit(13)
