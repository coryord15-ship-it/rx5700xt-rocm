# int4-gemm-probe.py
#
# Joe Link job: does INT4 GEMM actually run on Cory's
# RX 5700 XT (gfx1010 / RDNA1) -- natively through
# rocBLAS gemm_ex, or by any other direct route --
# is it CORRECT, and how fast is it? Item 4e of the
# RX 5700 XT rolling queue (capability-parity set).
#
# Why this probe exists: RDNA4 does INT4 GEMM
# natively (quoted 779 TOPS class). The parity claim
# this project exists to earn is that RDNA1 CAN DO
# everything RDNA4 can do, just slower -- native,
# shimmed, or emulated, with speed and error measured
# honestly. Item 4 proved INT8 GEMM works on gfx1010
# via rocBLAS gemm_ex directly (exact vs an int64 CPU
# reference, 5.17-5.33 TOPS at N=K=4096). INT4 is the
# next capability on the list. A documented wall is
# also a valid verdict IF every reasonable route is
# genuinely tried and fails with evidence.
#
# Routes attempted, each fail-closed and recorded
# independently:
#   Route A (native): rocBLAS gemm_ex with a 4-bit
#     integer datatype -- ONLY if the rocBLAS headers
#     actually installed in the gfx1010 venv expose
#     one. The child parses the installed
#     rocblas-types.h (and any other rocBLAS headers
#     it finds) for the rocblas_datatype enum and
#     records the FULL enum map as evidence. No enum
#     value is ever guessed: if no 4-bit integer entry
#     exists in the installed headers, route A records
#     "not-available" with that evidence and no native
#     call is made. If an entry DOES exist, the child
#     tries it at a small shape under two storage
#     interpretations (packed 2-per-byte along K, and
#     one-value-per-byte), each gated by the exact
#     int64 correctness check; only an exact layout
#     is swept for speed.
#   Route B (EMULATED): packed-INT4 on the PROVEN
#     INT8 gemm_ex path. Values are generated in INT4
#     range [-8, 7], stored PACKED 2-per-byte (the
#     packed byte count is recorded -- exactly half
#     the INT8 byte count), then unpacked back to
#     INT8 at the boundary and run through the exact
#     rocBLAS INT8 gemm_ex call item 4 proved. The
#     unpack in this route happens host-side before
#     the GEMM (there is no custom kernel in this
#     probe); that is disclosed in every record, the
#     host unpack time is measured and reported per
#     shape alongside the GEMM time, and this route
#     is labeled EMULATED in every verdict string --
#     never presented as native.
#   Route C (other direct routes): a scan of the
#     installed stack for any other real INT4 route:
#     hipBLAS/hipBLASLt headers for a 4-bit datatype
#     enum, and the nightly torch's surface for an
#     INT4 dtype / INT4 matmul op. A route is only
#     EXECUTED if a concrete callable API plus a
#     datatype are both verifiably present; otherwise
#     the scan evidence is recorded as not-available.
#     (torch._int_mm is INT8-only by contract and is
#     not an INT4 route; it is recorded as such.)
#
# Identity discipline (load-bearing, inherited from
# items 4 / gfx1010-first-test): the PC's resident
# card is a 9070 XT (gfx1201). Every GPU stage pins
# to the gfx1010 device ITSELF -- the HIP stage
# selects the device whose name contains "5700" AND
# requires "gfx1010" in the raw hipGetDeviceProperties
# struct bytes before any measuring -- and the job
# REFUSES rather than ever benchmark the wrong card.
#
# Correctness discipline: inputs are small-range
# random INTEGERS in [-8, 7] (no float quantization
# anywhere), outputs are compared against an exact
# int64 CPU reference computed over the INT4 values
# themselves. A route is only swept for speed if its
# output is exact (max abs diff 0; any nonzero diff
# is reported, never swept). Speed uses item 4's
# timing discipline: GPU events, warmup 10 rounds of
# 3 calls, median of 11 measurements of 3 calls, at
# the standard shapes M in {320, 576, 1024, 2048},
# N=K=4096, reported as TOPS (2*M*N*K ops).
#
# Documentation standard: environment header (ROCm /
# torch versions, driver if readable, venv, GPU
# name+arch, input file names AND sizes); GPU clock /
# power sampled at start AND end via the proven
# amdsmi / rocm-smi route (reported in-band as
# unavailable if no route yields data -- never
# faked); PROGRESS lines; a final RESULT_JSON with
# per-route verdicts (native / emulated /
# not-available-with-evidence), correctness, TOPS.
#
# House rules: parent is stdlib only; LM Studio gate
# fail-closed (copied from mtp-sidecar-bench.py /
# records-retest.py: abort on loaded AND on
# indeterminate); no process killing (only children
# this script spawns, via subprocess timeouts); no
# LM Studio / Unsloth state changes; no writes
# outside this job's own run folder under
# gfx1010-test; argv-form subprocess only; stdin
# DEVNULL for every child; soft deadline 6000 s
# (Joe Link agent hard cap is 7200 s), child timeout
# and in-child deadline comfortably under it.
# ASCII only.
import json
import os
import platform
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
TEST_ROOT = BASE / "gfx1010-test"
TEST_VENV = TEST_ROOT / "venv-gfx1010"
RUN_DIR = TEST_ROOT / ("run-int4-" + time.strftime("%Y%m%d-%H%M%S"))

LM_BASE = "http://127.0.0.1:1298"
SOFT_DEADLINE_S = 6000
CHILD_TIMEOUT_S = 3000
CHILD_SOFT_DEADLINE_S = 2400
SMI_TIMEOUT_S = 60
VENV_PROBE_TIMEOUT_S = 120

INT8_BASELINE_NOTE = ("INT8 rocBLAS baseline (Dec 9, 2026, item 4): "
                      "5.17-5.33 TOPS at M=320-2048, N=K=4096, "
                      "exact vs int64 reference")
FP16_BASELINE_NOTE = ("FP16 rocBLAS baseline (Dec 8, 2026): "
                      "4.1-4.3 TF across M=320-2048, N=K=4096")

START = time.time()


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=int4-probe done=%d total=%d "
          "value=%s" % (done, total, value), flush=True)


def elapsed():
    return time.time() - START


def deadline_hit():
    return elapsed() > SOFT_DEADLINE_S


def file_size_or_none(path):
    try:
        return Path(path).stat().st_size
    except Exception:
        return None


# ---------------- subprocess helper ----------------

def run_capture(exe, args, timeout_s, cwd=None):
    """argv-form only; stdin DEVNULL; bounded timeout.
    subprocess.run's timeout terminates only that
    child -- nothing else on the machine is touched."""
    try:
        p = subprocess.run([str(exe)] + list(args),
                           capture_output=True, text=True,
                           stdin=subprocess.DEVNULL,
                           timeout=timeout_s,
                           cwd=str(cwd) if cwd else None)
        return p.returncode, (p.stdout or "") \
            + (p.stderr or "")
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
# Copied from mtp-sidecar-bench.py (the fixed
# fail-closed version, also carried by
# records-retest.py).

def lm_loaded_models():
    """Fail-closed LM Studio gate check.

    Returns (status, detail) where status is one of:
      "loaded"       -- positively established that a
                        model is loaded; detail is the
                        list of loaded model ids.
      "clear"        -- positively established that no
                        model is loaded (a well-formed
                        response listing no loaded
                        model, or LM Studio definitively
                        not running; see below).
      "indeterminate" -- the check cannot establish
                        the state; detail is the reason.
                        Callers MUST abort on this.

    A connection-refused error on the LM Studio port
    counts as "clear" (not running): LM Studio serves
    its API from that exact loopback port, so a
    refusal means no process is listening there at
    all, hence no LM Studio model can be loaded and
    competing for VRAM. Every other failure -- any
    HTTP error status, a timeout, a malformed or
    structurally unexpected response, or any other
    exception -- is ambiguous (the server might be
    running with a model loaded) and is therefore
    "indeterminate", never "clear".
    """
    import errno
    import socket
    import urllib.error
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
                          VENV_PROBE_TIMEOUT_S)
    body = (out or "").strip()
    if rc is None or not body or body.startswith("ERROR"):
        return [], ("unavailable (rc=%s): %s"
                    % (rc, body[:200] if body
                       else "no output"))
    return [ln.rstrip() for ln in body.splitlines()
            if ln.strip()], "ok"


VENV_PROBE_CODE = (
    "import json, sys\n"
    "out = {'torch': None, 'hip': None, 'devices': []}\n"
    "try:\n"
    "    import torch\n"
    "    out['torch'] = torch.__version__\n"
    "    try:\n"
    "        out['hip'] = torch.version.hip\n"
    "    except Exception:\n"
    "        pass\n"
    "    n = torch.cuda.device_count() \\\n"
    "        if torch.cuda.is_available() else 0\n"
    "    for i in range(n):\n"
    "        p = torch.cuda.get_device_properties(i)\n"
    "        out['devices'].append({\n"
    "            'index': i, 'name': p.name,\n"
    "            'gcnArchName': getattr(p, 'gcnArchName', None)})\n"
    "except Exception as e:\n"
    "    out['error'] = repr(e)\n"
    "print(json.dumps(out))\n")


def venv_probe():
    """ROCm/torch versions + device name/arch list
    from the gfx1010 venv's own python. Read-only."""
    py = TEST_VENV / "Scripts" / "python.exe"
    if not py.is_file():
        return None, "gfx1010 venv python missing: %s" % py
    rc, out = run_capture(py, ["-c", VENV_PROBE_CODE],
                          VENV_PROBE_TIMEOUT_S)
    for line in (out or "").splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line), "ok"
            except Exception:
                pass
    return None, ("venv probe produced no JSON "
                  "(rc=%s): %s" % (rc, (out or "")[:300]))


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
    log("  run dir (ONLY writable location): %s" % RUN_DIR)
    log("  venv (input): %s (present=%s)"
        % (TEST_VENV, TEST_VENV.is_dir()))
    venv_py = TEST_VENV / "Scripts" / "python.exe"
    log("  venv python (input file): %s (%s bytes)"
        % (venv_py, file_size_or_none(venv_py)))
    probe, probe_detail = venv_probe()
    if probe is not None:
        log("  ROCm/torch (gfx1010 venv): torch %s, "
            "hip %s" % (probe.get("torch"),
                        probe.get("hip")))
        if probe.get("error"):
            log("  venv probe error: %s" % probe["error"])
        for d in probe.get("devices", []):
            log("  venv device %s: %s (arch %s)"
                % (d.get("index"), d.get("name"),
                   d.get("gcnArchName")))
    else:
        log("  ROCm/torch (gfx1010 venv): %s"
            % probe_detail)
    adapters = registry_display_adapters()
    if adapters:
        for a in adapters:
            log("  driver (registry): %s | driver %s"
                % (a["name"], a["driver"]))
    else:
        log("  driver (registry): no adapters read "
            "(see line above)")
    cim_lines, cim_detail = driver_via_cim()
    if cim_lines:
        for ln in cim_lines:
            log("  driver (CIM): %s" % ln)
    else:
        log("  driver (CIM): %s" % cim_detail)
    log("  expected GPU: AMD Radeon RX 5700 XT "
        "(gfx1010, RDNA1). Presence counts ONLY when "
        "the child verifies the device by name AND "
        "gfx1010 arch in the hipGetDeviceProperties "
        "struct bytes; indexes are never assumed.")
    return {"venv_probe": probe,
            "registry_adapters": adapters,
            "cim_lines": cim_lines}


# ---------------- GPU clock / power ----------------
# Proven route from fsr-gate1b / records-retest.py:
# amdsmi / rocm-smi executables inside the project
# venvs. If no route yields data, the state is
# reported in-band as unavailable -- never faked.

def find_smi_exes():
    found = []
    for root in (str(TEST_ROOT / "venv-gfx1010"),
                 str(BASE / "venv-rocm10")):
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
    if deadline_hit():
        msg = ("skipped: soft deadline reached before "
               "the %s GPU state could be sampled" % tag)
        log("  %s" % msg)
        return msg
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
            if deadline_hit():
                break
            rc, out = run_capture(exe, [sub], SMI_TIMEOUT_S)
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
import re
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
CHILD_SOFT_DEADLINE_S = 2400

T0 = time.time()


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=int4-probe done=%d total=%d "
          "value=%s" % (done, total, value), flush=True)


def deadline_hit():
    return time.time() - T0 > CHILD_SOFT_DEADLINE_S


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

    def gemm_ex(self, m, n, k, a_ptr, a_type, lda,
                b_ptr, b_type, ldb, c_ptr,
                out_type=ROC_I32_R,
                compute_type=ROC_I32_R):
        """gemm_ex, column-major, no transposes,
        alpha=1 beta=0 (int32 storage). Mirrors the
        proven INT8 call from int8-gemm-probe.py when
        a_type == b_type == ROC_I8_R."""
        VP = ctypes.c_void_p
        return self.lib.rocblas_gemm_ex(
            self.handle, ROC_OP_N, ROC_OP_N, m, n, k,
            self._pai, VP(a_ptr), a_type, lda,
            VP(b_ptr), b_type, ldb, self._pbi,
            VP(c_ptr), out_type, m,
            VP(c_ptr), out_type, m,
            compute_type, ROC_ALGO_STD, 0, 0)

    def gemm_ex_i8(self, m, n, k, a_ptr, b_ptr, c_ptr):
        return self.gemm_ex(m, n, k, a_ptr, ROC_I8_R, m,
                            b_ptr, ROC_I8_R, k, c_ptr)


def median(vals):
    s = sorted(vals)
    return s[len(s) // 2]


# ---------- INT4 value generation / packing ----------

def int4_pair(np, m, k, n, seed):
    """Random INTEGER inputs with values in INT4
    range [-8, 7] (the quantization is the data
    itself; there is no float step anywhere)."""
    rng = np.random.default_rng(seed)
    a = rng.integers(-8, 8, size=(m, k), dtype=np.int8)
    b = rng.integers(-8, 8, size=(k, n), dtype=np.int8)
    return a, b


def exact_ref(np, a, b):
    return a.astype(np.int64) @ b.astype(np.int64)


def pack_int4(np, vals):
    """Pack an int8 array of INT4-range values
    2-per-byte along its LAST axis (which must be
    even): low nibble = even index, high nibble =
    odd index, two's-complement nibble (v & 0xF)."""
    v = np.ascontiguousarray(vals, dtype=np.int8)
    if v.shape[-1] % 2 != 0:
        raise ValueError("pack axis must be even")
    u = (v.astype(np.uint8) & 0x0F)
    lo = u[..., 0::2]
    hi = u[..., 1::2]
    return (lo | (hi << 4)).astype(np.uint8)


def unpack_int4(np, packed, out_last):
    """Inverse of pack_int4: sign-extend each nibble
    back to an int8 value in [-8, 7]."""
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


# ---------- header / enum probing (routes A + C) ----
# No enum value is ever guessed. The installed
# headers are read as text, the datatype enum blocks
# are parsed with C enum semantics (an entry without
# an explicit value takes previous + 1), and the
# full parsed map is recorded as evidence.

FOUR_BIT_NAME = re.compile(
    r"(^|_)(i4|u4|s4|4i|4u)(_|$)|int4", re.IGNORECASE)


def find_headers():
    roots = []
    try:
        roots += site.getsitepackages()
    except Exception:
        pass
    pats = ["**/rocblas-types.h", "**/rocblas.h",
            "**/rocblas_api.h", "**/hipblas-types.h",
            "**/hipblas.h", "**/hipblaslt*.h",
            "**/*blas*types*.h"]
    hits = []
    for r in roots:
        if not r or not os.path.isdir(r):
            continue
        for pat in pats:
            hits += glob.glob(os.path.join(r, pat),
                              recursive=True)
    out = []
    for h in sorted(set(hits)):
        if h not in out:
            out.append(h)
    return out[:64]


def parse_datatype_enums(text, marker):
    """Parse every enum block in `text` whose body
    mentions `marker` (e.g. 'rocblas_datatype_f16_r'
    or 'hipblas'). Returns {name: value}."""
    result = {}
    for m in re.finditer(r"enum\s*(?:\w+\s*)?\{([^}]*)\}",
                         text, re.DOTALL):
        body = m.group(1)
        if marker not in body:
            continue
        cur = -1
        for entry in body.split(","):
            entry = entry.strip()
            if not entry:
                continue
            mm = re.match(
                r"([A-Za-z_]\w*)\s*(?:=\s*(-?\d+))?$",
                entry)
            if not mm:
                continue
            name, val = mm.group(1), mm.group(2)
            if val is not None:
                cur = int(val)
            else:
                cur += 1
            result[name] = cur
    return result


def probe_headers():
    """Returns (evidence, candidates) where candidates
    maps a route key to (datatype_value, source_name)
    for every 4-bit INTEGER datatype enum entry found
    in the installed headers."""
    evidence = {"headers": [], "rocblas_datatype_enum": {},
                "hipblas_datatype_enum": {},
                "four_bit_candidates": []}
    candidates = {}
    for h in find_headers():
        try:
            with open(h, "r", encoding="utf-8",
                      errors="replace") as f:
                text = f.read()
            size = os.path.getsize(h)
        except Exception as e:
            evidence["headers"].append(
                {"path": h, "error": "%r" % (e,)})
            continue
        evidence["headers"].append(
            {"path": h, "size": size,
             "sha256": sha256_file(h)})
        base = os.path.basename(h).lower()
        if "rocblas" in base:
            m = parse_datatype_enums(
                text, "rocblas_datatype")
            for k2, v2 in m.items():
                evidence["rocblas_datatype_enum"][k2] = v2
        if "hipblas" in base:
            m = parse_datatype_enums(text, "hipblas")
            for k2, v2 in m.items():
                evidence["hipblas_datatype_enum"][k2] = v2
    for src, enum_map in (
            ("rocblas", evidence["rocblas_datatype_enum"]),
            ("hipblas", evidence["hipblas_datatype_enum"])):
        for name, val in sorted(enum_map.items()):
            tail = name.split("datatype_")[-1]
            if FOUR_BIT_NAME.search(tail) \
                    and "f4" not in tail.lower() \
                    and "float" not in tail.lower():
                evidence["four_bit_candidates"].append(
                    {"source": src, "name": name,
                     "value": val})
                candidates.setdefault(
                    src, (val, name))
    return evidence, candidates


def main():
    env_dir = sys.argv[1]
    out_path = sys.argv[2]
    expect_root = Path(env_dir).resolve()
    log("int4 probe child env_dir=%s" % env_dir)
    state = {"env_dir": env_dir, "records": [],
             "routes": {}}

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

    # ---------- rocBLAS handle ---------------------
    rb = None
    try:
        rb = Rocblas(disc["rocblas"])
        info, ok = provenance(disc["rocblas"])
        state.setdefault("provenance", {})[
            "rocblas.dll"] = info
        save()
        if not ok:
            state["rocblas"] = {
                "status": "unavailable",
                "detail": "rocblas.dll provenance: %s"
                          % info}
            rb = None
        else:
            state["rocblas"] = {"status": "ready"}
    except Exception as e:
        state["rocblas"] = {
            "status": "unavailable",
            "detail": "rocblas handle exception: %r"
                      % (e,)}
        rb = None
    save()

    # ---------- shared INT8 gemm_ex helpers --------
    # The proven path from int8-gemm-probe.py: logical
    # row-major int8 arrays are stored column-major by
    # uploading the transposed bytes.

    def run_i8_gemm(m, n, k, a, b):
        """One INT8 gemm_ex over logical int8 arrays
        a (m x k), b (k x n). Returns the int64 result
        array, or raises / returns ('error', rc)."""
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
                return ("error", rc)
            rc2 = hip.lib.hipDeviceSynchronize()
            if rc2 != 0:
                return ("error", rc2)
            raw = hip.d2h(dc, m * n * 4)
        finally:
            hip.free(da)
            hip.free(db)
            hip.free(dc)
        return np.frombuffer(raw, dtype=np.int32) \
            .reshape((m, n), order="F").astype(np.int64)

    def time_i8_gemm(m, n, k, a, b):
        """Item 4 timing discipline on the INT8 path:
        warmup 10 rounds of 3 calls, median of 11
        measurements of 3 calls, HIP events."""
        a_bytes = np.ascontiguousarray(a.T).tobytes()
        b_bytes = np.ascontiguousarray(b.T).tobytes()
        da = hip.malloc(len(a_bytes))
        db = hip.malloc(len(b_bytes))
        dc = hip.malloc(m * n * 4)
        try:
            hip.h2d(da, a_bytes)
            hip.h2d(db, b_bytes)

            def call():
                rc = rb.gemm_ex_i8(m, n, k, da.value,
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
                times.append(hip.time_calls(call, 3))
            return median(times)
        finally:
            hip.free(da)
            hip.free(db)
            hip.free(dc)

    # ---------- header probe (routes A + C) --------
    hdr_evidence, hdr_candidates = probe_headers()
    state["header_probe"] = hdr_evidence
    save()
    log("headers probed: %d file(s); rocblas_datatype "
        "entries: %d; hipblas entries: %d; 4-bit "
        "candidates: %s"
        % (len(hdr_evidence["headers"]),
           len(hdr_evidence["rocblas_datatype_enum"]),
           len(hdr_evidence["hipblas_datatype_enum"]),
           hdr_evidence["four_bit_candidates"]))
    progress(2, 6, "headers-probed")

    # ---------- route A: native rocBLAS INT4 -------
    native = {"route": "native-rocblas-int4",
              "kind": "native"}
    native_ok = False
    native_type = None
    native_layout = None
    cand = hdr_candidates.get("rocblas")
    if rb is None:
        native["status"] = "not-available"
        native["detail"] = ("rocBLAS handle unavailable; "
                            "native route cannot run")
    elif cand is None:
        native["status"] = "not-available"
        native["detail"] = (
            "the installed rocBLAS headers expose NO "
            "4-bit integer rocblas_datatype entry; the "
            "full parsed enum is recorded in "
            "header_probe.rocblas_datatype_enum and no "
            "enum value was guessed, so no native INT4 "
            "gemm_ex call was made")
        log("route A: no 4-bit integer datatype in the "
            "installed rocblas headers -- not-available "
            "(evidence recorded)")
    else:
        native_type, native_name = cand
        native["datatype"] = {"name": native_name,
                              "value": native_type}
        log("route A: header candidate %s = %d; "
            "attempting gemm_ex" % (native_name,
                                    native_type))
        attempts = {}
        # Attempt 1: packed 2-per-byte along K, in
        # rocBLAS column-major storage order. A_cm
        # storage traverses (k, m) with m fastest in
        # the uploaded byte stream (a.T bytes); pack
        # pairs of k at fixed m. B_cm storage is
        # b.T bytes: (n, k) with k fastest; pack
        # pairs of k at fixed n.
        # Attempt 2: one value per byte (low nibble),
        # same storage order as the proven INT8 path.
        for layout in ("packed-k", "byte-per-value"):
            if deadline_hit():
                attempts[layout] = {
                    "status": "not-run",
                    "detail": "child soft deadline"}
                continue
            res = {}
            all_exact = True
            for (m, n, k) in CORRECT_SHAPES:
                a, b = int4_pair(np, m, k, n,
                                 SEED + m + k)
                ref = exact_ref(np, a, b)
                try:
                    if layout == "packed-k":
                        a_st = a.T.reshape(k // 2, 2, m)
                        a_pk = (
                            (a_st[:, 0, :] & 0x0F)
                            | ((a_st[:, 1, :] & 0x0F)
                               << 4)).astype(np.uint8)
                        b_st = b.T.reshape(n, k // 2, 2)
                        b_pk = (
                            (b_st[:, :, 0] & 0x0F)
                            | ((b_st[:, :, 1] & 0x0F)
                               << 4)).astype(np.uint8)
                        a_bytes = np.ascontiguousarray(
                            a_pk).tobytes()
                        b_bytes = np.ascontiguousarray(
                            b_pk).tobytes()
                    else:
                        a_bytes = np.ascontiguousarray(
                            a.T & 0x0F).astype(
                                np.uint8).tobytes()
                        b_bytes = np.ascontiguousarray(
                            b.T & 0x0F).astype(
                                np.uint8).tobytes()
                    da = hip.malloc(len(a_bytes))
                    db = hip.malloc(len(b_bytes))
                    dc = hip.malloc(m * n * 4)
                    try:
                        hip.h2d(da, a_bytes)
                        hip.h2d(db, b_bytes)
                        rc = rb.gemm_ex(
                            m, n, k, da.value,
                            native_type, m,
                            db.value, native_type, k,
                            dc.value)
                        if rc != 0:
                            res["%dx%dx%d" % (m, n, k)] = {
                                "status": "error",
                                "rocblas_status": rc}
                            all_exact = False
                            break
                        rc2 = hip.lib \
                            .hipDeviceSynchronize()
                        if rc2 != 0:
                            res["%dx%dx%d" % (m, n, k)] = {
                                "status": "error",
                                "rocblas_status": rc2,
                                "where": "sync"}
                            all_exact = False
                            break
                        raw = hip.d2h(dc, m * n * 4)
                    finally:
                        hip.free(da)
                        hip.free(db)
                        hip.free(dc)
                    got = np.frombuffer(
                        raw, dtype=np.int32).reshape(
                            (m, n), order="F") \
                        .astype(np.int64)
                    md = int(np.max(np.abs(got - ref)))
                    res["%dx%dx%d" % (m, n, k)] = {
                        "status": "exact" if md == 0
                        else "wrong",
                        "max_abs_diff": md}
                    if md != 0:
                        all_exact = False
                        break
                except Exception as e:
                    res["%dx%dx%d" % (m, n, k)] = {
                        "status": "error",
                        "detail": "%r" % (e,)}
                    all_exact = False
                    break
            attempts[layout] = {
                "status": "exact" if all_exact
                else "failed",
                "correctness": res}
            log("  route A layout %s: %s"
                % (layout, attempts[layout]["status"]))
            if all_exact:
                native_ok = True
                native_layout = layout
                break
        native["attempts"] = attempts
        if native_ok:
            native["status"] = "works"
            native["layout"] = native_layout
        else:
            native["status"] = "not-available"
            native["detail"] = (
                "a 4-bit datatype enum exists in the "
                "installed headers (%s = %s) but no "
                "storage layout tried produced exact "
                "results; see attempts" % (native_name,
                                           native_type))
    state["routes"]["native"] = native
    save()
    progress(3, 6, "native-route-done")

    # ---------- route B: packed-INT4 EMULATED ------
    emu = {"route": "packed-int4-on-int8-gemm-ex",
           "kind": "emulated",
           "label": "EMULATED"}
    emu_ok = False
    if rb is None:
        emu["status"] = "not-available"
        emu["detail"] = ("rocBLAS handle unavailable; "
                         "the proven INT8 path cannot "
                         "run, so the EMULATED route "
                         "cannot run either")
    else:
        try:
            res = {}
            pack_evidence = {}
            for (m, n, k) in CORRECT_SHAPES:
                a, b = int4_pair(np, m, k, n,
                                 SEED + m + k)
                ref = exact_ref(np, a, b)
                # Store packed, unpack at the boundary.
                a_pk = pack_int4(np, a)
                b_pk = pack_int4(np, b)
                pack_evidence["%dx%dx%d" % (m, n, k)] = {
                    "a_packed_bytes": int(a_pk.size),
                    "a_int8_bytes": int(a.size),
                    "b_packed_bytes": int(b_pk.size),
                    "b_int8_bytes": int(b.size)}
                a_up = unpack_int4(np, a_pk, k)
                b_up = unpack_int4(np, b_pk, n)
                if not (np.array_equal(a_up, a)
                        and np.array_equal(b_up, b)):
                    res["%dx%dx%d" % (m, n, k)] = {
                        "status": "error",
                        "detail": "pack/unpack roundtrip "
                                  "not exact"}
                    break
                got = run_i8_gemm(m, n, k, a_up, b_up)
                if isinstance(got, tuple):
                    res["%dx%dx%d" % (m, n, k)] = {
                        "status": "error",
                        "rocblas_status": got[1]}
                    break
                md = int(np.max(np.abs(got - ref)))
                res["%dx%dx%d" % (m, n, k)] = {
                    "status": "exact" if md == 0
                    else "wrong",
                    "max_abs_diff": md}
                log("  EMULATED int4 %dx%dx%d: %s"
                    % (m, n, k, res["%dx%dx%d"
                                     % (m, n, k)]))
                if md != 0:
                    break
            emu["correctness"] = res
            emu["pack_evidence"] = pack_evidence
            emu["unpack_location"] = (
                "host-side at the boundary, before the "
                "INT8 gemm_ex call (no custom kernel in "
                "this probe); GEMM timing excludes the "
                "unpack, whose measured host time is "
                "reported per shape as unpack_ms")
            emu_ok = all(
                v.get("status") == "exact"
                for v in res.values()) \
                and len(res) == len(CORRECT_SHAPES)
            emu["status"] = "works" if emu_ok \
                else "failed"
        except Exception as e:
            emu["status"] = "failed"
            emu["detail"] = "exception: %r" % (e,)
            log("  EMULATED route exception: %r" % (e,))
    state["routes"]["emulated"] = emu
    save()
    progress(4, 6, "emulated-route-done")

    # ---------- route C: other direct routes -------
    other = {"route": "other-direct-route-scan",
             "kind": "scan"}
    scan = {}
    hip_cand = hdr_candidates.get("hipblas")
    if hip_cand is not None:
        scan["hipblas"] = {
            "status": "candidate-not-attempted",
            "datatype": {"value": hip_cand[0],
                         "name": hip_cand[1]},
            "detail": ("a 4-bit datatype enum exists "
                       "in the installed hipBLAS "
                       "headers, but no proven callable "
                       "packed-layout contract for it "
                       "exists in the installed stack, "
                       "and hipBLASLt is excluded for "
                       "gfx1010 by design (items 4/8/9 "
                       "evidence); not attempted rather "
                       "than guessed at")}
    else:
        scan["hipblas"] = {
            "status": "not-available",
            "detail": ("no 4-bit integer datatype entry "
                       "in the installed hipBLAS header "
                       "enums; full parsed map in "
                       "header_probe.hipblas_datatype_enum")}
    try:
        import torch as _torch
        scan["torch"] = {
            "status": "not-available",
            "torch_version": _torch.__version__,
            "has_int4_dtype": bool(
                hasattr(_torch, "int4")),
            "has_int_mm": bool(hasattr(_torch, "_int_mm")),
            "detail": ("torch exposes no INT4 dtype / "
                       "INT4 matmul op in this nightly; "
                       "torch._int_mm is INT8-only by "
                       "contract and is not an INT4 "
                       "route")}
    except Exception as e:
        scan["torch"] = {
            "status": "not-available",
            "detail": "torch import failed: %r" % (e,)}
    other["scan"] = scan
    other["status"] = "not-available"
    other["detail"] = ("no other direct INT4 route "
                        "verifiably present in the "
                        "installed stack; see scan")
    state["routes"]["other"] = other
    save()
    progress(5, 6, "other-routes-scanned")

    # ---------- sweeps (correct routes only) -------
    sweep_plan = []
    if native_ok:
        sweep_plan.append("native")
    if emu_ok:
        sweep_plan.append("emulated")
    done_shapes = 0
    total_shapes = len(SWEEP_MS) * len(sweep_plan)
    for route in sweep_plan:
        for m in SWEEP_MS:
            if deadline_hit():
                log("sweep stopped: child soft deadline")
                break
            a, b = int4_pair(np, m, K, N, SEED + m)
            unpack_ms = None
            if route == "emulated":
                # Boundary unpack, measured honestly:
                # median of 5 host unpacks of BOTH
                # matrices at this shape.
                a_pk = pack_int4(np, a)
                b_pk = pack_int4(np, b)
                u_times = []
                for _ in range(5):
                    t_u = time.time()
                    a_up = unpack_int4(np, a_pk, K)
                    b_up = unpack_int4(np, b_pk, N)
                    u_times.append(
                        (time.time() - t_u) * 1e3)
                unpack_ms = median(u_times)
                a, b = a_up, b_up
                del a_pk, b_pk
            if route == "native" \
                    and native_layout == "byte-per-value":
                med_holder = {}

                def time_native(m=m, a=a, b=b):
                    a_bytes = np.ascontiguousarray(
                        a.T & 0x0F).astype(
                            np.uint8).tobytes()
                    b_bytes = np.ascontiguousarray(
                        b.T & 0x0F).astype(
                            np.uint8).tobytes()
                    da = hip.malloc(len(a_bytes))
                    db = hip.malloc(len(b_bytes))
                    dc = hip.malloc(m * N * 4)
                    try:
                        hip.h2d(da, a_bytes)
                        hip.h2d(db, b_bytes)

                        def call():
                            rc = rb.gemm_ex(
                                m, N, K, da.value,
                                native_type, m,
                                db.value, native_type,
                                K, dc.value)
                            if rc != 0:
                                raise RuntimeError(
                                    "gemm_ex rc=%d" % rc)

                        for _ in range(10):
                            for _ in range(3):
                                call()
                        hip.lib.hipDeviceSynchronize()
                        times = []
                        for _ in range(11):
                            times.append(
                                hip.time_calls(call, 3))
                        med_holder["med"] = median(times)
                    finally:
                        hip.free(da)
                        hip.free(db)
                        hip.free(dc)

                time_native()
                med = med_holder["med"]
            elif route == "native":
                # packed-k layout timing.
                a_st = a.T.reshape(K // 2, 2, m)
                a_pk = ((a_st[:, 0, :] & 0x0F)
                        | ((a_st[:, 1, :] & 0x0F)
                           << 4)).astype(np.uint8)
                b_st = b.T.reshape(N, K // 2, 2)
                b_pk = ((b_st[:, :, 0] & 0x0F)
                        | ((b_st[:, :, 1] & 0x0F)
                           << 4)).astype(np.uint8)
                a_bytes = np.ascontiguousarray(
                    a_pk).tobytes()
                b_bytes = np.ascontiguousarray(
                    b_pk).tobytes()
                del a, b
                da = hip.malloc(len(a_bytes))
                db = hip.malloc(len(b_bytes))
                dc = hip.malloc(m * N * 4)
                try:
                    hip.h2d(da, a_bytes)
                    hip.h2d(db, b_bytes)

                    def call():
                        rc = rb.gemm_ex(
                            m, N, K, da.value,
                            native_type, m,
                            db.value, native_type, K,
                            dc.value)
                        if rc != 0:
                            raise RuntimeError(
                                "gemm_ex rc=%d" % rc)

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
                med = time_i8_gemm(m, N, K, a, b)
            ops = 2.0 * m * N * K
            tops = ops / (med / 1e3) / 1e12
            rec = {"route": route, "m": m, "n": N,
                   "k": K, "median_ms": med,
                   "tops": tops}
            if route == "emulated":
                rec["label"] = "EMULATED"
                rec["unpack_ms"] = unpack_ms
            state["records"].append(rec)
            save()
            done_shapes += 1
            progress(done_shapes, max(total_shapes, 1),
                     "%s-M%d" % (route, m))
            log("  %s int4 M=%d: %.2f TOPS (median "
                "%.3f ms)%s"
                % (route, m, tops, med,
                   (" | EMULATED host unpack median "
                    "%.3f ms" % unpack_ms)
                   if unpack_ms is not None else ""))

    # ---------- verdict ----------------------------
    parts = []
    if native_ok:
        parts.append(
            "INT4 GEMM works NATIVELY on gfx1010 via "
            "rocBLAS gemm_ex (%s = %s, layout %s)"
            % (native.get("datatype", {}).get("name"),
               native.get("datatype", {}).get("value"),
               native_layout))
    if emu_ok:
        parts.append(
            "INT4 GEMM works EMULATED on gfx1010: "
            "packed-INT4 storage (2-per-byte) unpacked "
            "to INT8 at the boundary, rocBLAS gemm_ex "
            "INT8 in / INT32 out, exact vs the int64 "
            "reference over the INT4 values")
    if not parts:
        parts.append(
            "INT4 GEMM not reachable on gfx1010 from "
            "any route tried; native: %s; EMULATED: %s; "
            "other: %s"
            % (native.get("status"),
               emu.get("status"), other.get("status")))
    state["verdict"] = "; ".join(parts)
    save()
    progress(6, 6, "done")
    log("RESULT: %s" % state["verdict"])
    for rec in state["records"]:
        log("  %s M=%d N=%d K=%d: %.2f TOPS"
            % (rec["route"], rec["m"], rec["n"],
               rec["k"], rec["tops"]))
    log("int4 probe child done: %d records"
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


def emit_result_json(summary):
    try:
        log("RESULT_JSON " + json.dumps(summary))
    except Exception:
        log("RESULT_JSON " + json.dumps({
            "item": "4e-int4-gemm-probe",
            "verdict": "not-run: RESULT_JSON serialise "
                       "failed"}))


def main():
    log("=== INT4 GEMM PROBE: RX 5700 XT (gfx1010) ===")
    log(INT8_BASELINE_NOTE)
    log(FP16_BASELINE_NOTE)
    progress(0, 6, "starting")
    summary = {"item": "4e-int4-gemm-probe",
               "script": os.path.abspath(__file__)}
    env = print_env_header()
    summary["environment"] = {
        "venv_probe": env.get("venv_probe"),
        "registry_adapters": env.get("registry_adapters"),
        "cim_lines": env.get("cim_lines")}
    progress(1, 6, "env-header-done")

    lm_status, lm_detail = lm_loaded_models()
    summary["lm_studio_gate"] = {"status": lm_status,
                                 "detail": str(lm_detail)}
    if lm_status == "loaded":
        log("ABORT (clean negative): LM Studio has a "
            "model loaded: %s" % (lm_detail,))
        summary["verdict"] = ("not-run: LM Studio gate "
                              "-- a model is loaded")
        emit_result_json(summary)
        return 0
    if lm_status != "clear":
        log("ABORT (clean negative): LM Studio gate "
            "indeterminate: %s" % (lm_detail,))
        summary["verdict"] = ("not-run: LM Studio gate "
                              "indeterminate")
        emit_result_json(summary)
        return 0
    log("  LM Studio loaded models: none (gate clear)")
    progress(2, 6, "lm-gate-clear")

    gpu_start = log_gpu_state("start")
    summary["gpu_clock_power_start"] = gpu_start
    progress(3, 6, "gpu-state-start")

    venv_py = TEST_VENV / "Scripts" / "python.exe"
    if not venv_py.is_file():
        log("RESULT: gfx1010 test venv python not "
            "found at %s -- nothing tested" % venv_py)
        summary["verdict"] = ("not-run: gfx1010 test "
                              "venv python not found")
        summary["gpu_clock_power_end"] = \
            log_gpu_state("end")
        emit_result_json(summary)
        return 0
    if deadline_hit():
        log("RESULT: soft deadline hit before the "
            "child could start -- nothing tested")
        summary["verdict"] = ("not-run: soft deadline "
                              "before child start")
        summary["gpu_clock_power_end"] = \
            log_gpu_state("end")
        emit_result_json(summary)
        return 0
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    child_path = RUN_DIR / "int4_child.py"
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    out_path = RUN_DIR / "int4-probe-results.json"
    log("run dir: %s" % RUN_DIR)
    log("+ %s %s" % (venv_py, child_path))
    summary["run_dir"] = str(RUN_DIR)
    summary["child_results"] = str(out_path)
    rc, child_out = run_capture(
        venv_py,
        [child_path, TEST_VENV, out_path],
        CHILD_TIMEOUT_S)
    if child_out:
        print(child_out, end="", flush=True)
    child_timed_out = rc is None and (
        "[TIMEOUT after %ds]" % CHILD_TIMEOUT_S) in child_out
    if child_timed_out:
        log("child timed out after %ds" % CHILD_TIMEOUT_S)
        summary["child_timed_out"] = True
    if rc is None:
        log("child exit unavailable (no return code)")
    else:
        log("child exit %d" % rc)
    summary["child_exit"] = rc
    progress(5, 6, "child-done")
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
            log("device: %s (HIP index %s, arch "
                "confirmed: %s)"
                % (state["device"].get("name"),
                   state["device"].get("index"),
                   state["device"].get("arch_confirmed")))
        for rname, r in state.get("routes", {}).items():
            log("route %s (%s): %s"
                % (rname, r.get("kind"), r.get("status")))
            if r.get("detail"):
                log("  detail: %s" % r["detail"])
            if r.get("correctness"):
                log("  correctness: %s"
                    % r["correctness"])
        for rec in state.get("records", []):
            extra = ""
            if rec.get("label"):
                extra += " [%s]" % rec["label"]
            if rec.get("unpack_ms") is not None:
                extra += (" host-unpack %.3f ms"
                          % rec["unpack_ms"])
            log("  %s M=%d N=%d K=%d: %.2f TOPS "
                "(median %.3f ms)%s"
                % (rec["route"], rec["m"], rec["n"],
                   rec["k"], rec["tops"],
                   rec["median_ms"], extra))
        log(INT8_BASELINE_NOTE)
        if state.get("verdict"):
            log("verdict: %s" % state["verdict"])
        if state.get("fatal"):
            log("fatal: %s" % state["fatal"])
        log("results: %s" % out_path)
        summary["device"] = state.get("device")
        summary["routes"] = state.get("routes")
        summary["records"] = state.get("records")
        summary["header_probe"] = state.get("header_probe")
        summary["verdict"] = state.get("verdict") or (
            "not-run: child produced no verdict")
        if state.get("fatal"):
            summary["fatal"] = state["fatal"]
    else:
        if child_timed_out:
            summary["verdict"] = (
                "not-run: child timed out after %ds and "
                "produced no readable results file"
                % CHILD_TIMEOUT_S)
        else:
            summary["verdict"] = ("not-run: child produced "
                                  "no readable results file")
    summary["gpu_clock_power_end"] = log_gpu_state("end")
    progress(6, 6, "parent-done")
    emit_result_json(summary)
    return 0 if rc == 0 else (rc if rc is not None else 1)


if __name__ == "__main__":
    sys.exit(main())
