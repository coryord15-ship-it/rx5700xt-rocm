# fsr-gate1-force-enable.py
#
# Joe Link job: FSR GATE 1 -- FORCE-ENABLE INVENTORY
# for the RX 5700 XT (gfx1010, RDNA1) rolling queue,
# item 4b Stage 2 Gate 1, version 1 (READ-ONLY).
#
# Source spec: hidden_files/fsr-rdna1-feasibility.md
# section 6 step 1 (the force-enable experiment,
# cheapest first):
#   On the PC: OptiScaler + a current FSR 4.1.2 INT8
#   DLL in one DX12 game that already runs FSR 3.1 on
#   the RX 5700 XT; set Fsr4ForceEnableInt8=3 (INT8
#   Lite), enable the watermark. Outcomes: (a) the
#   watermark shows an FSR4-i8 tier and the game runs,
#   or (b) fallback watermark (FSR3) or a shader-
#   compile failure.
#
# THIS VERSION DOES NOT RUN THAT EXPERIMENT. Gate 1
# v1 is the DISCOVERY-FIRST, fail-closed inventory
# that must precede it, because installing a mod
# into a game is a bigger step than looking at what
# is already on the disk. On the PC this script
# inventories, WITH EVIDENCE and READ-ONLY:
#   (a) installed games / executables that could
#       host the experiment (bounded search of the
#       common Steam / Epic / GOG library locations,
#       read from registry / config files where
#       easily readable, otherwise fixed common
#       paths; NO whole-disk scan);
#   (b) any existing OptiScaler installation,
#       OptiScaler.ini, or
#       amd_fidelityfx_upscaler_dx12.dll on disk in
#       bounded locations;
#   (c) the RX 5700 XT present BY NAME (and the
#       9070 XT for contrast) via read-only
#       enumeration routes prior scripts used.
#
# Verdict discipline (this is the whole point):
#   - If any required prerequisite is missing (no
#     suitable game, no OptiScaler, no INT8 DLL, or
#     the 5700 XT itself not verified by name), the
#     verdict is recorded precisely as
#       "not-run: prerequisite missing: <which>"
#     with the searched locations listed. That is a
#     SUCCESSFUL, honest Gate 1 outcome for this
#     first submission.
#   - If ALL prerequisites ARE present, this version
#     STILL does not launch or modify anything: it
#     records "prerequisites present: <paths>" and
#     stops before mutation, noting that launch is
#     the next step.
#   A follow-up item decides installation based on
#   this inventory.
#
# Hard non-actions in this version (by design):
#   - NO downloads of OptiScaler / DLLs / games.
#   - NO modification of any game file.
#   - NO OptiScaler.ini written anywhere (an
#     existing one is only READ, to report the
#     current Fsr4ForceEnableInt8 / watermark
#     values as found).
#   - NO game is launched. NO process is killed.
#   - NO writes anywhere at all: results are only
#     printed; the Joe Link job captures stdout.
#   - NO network access, except the single loopback
#     LM Studio gate check below (127.0.0.1 only),
#     which the house rules require.
#
# House rules: stdlib only; PROGRESS lines
# throughout (label/done/total/value); environment
# header (ROCm/torch versions if available, driver
# if readable, venv, GPU name+arch, input file
# names+sizes -- here the "inputs" are this script
# itself and every file the inventory finds); GPU
# clock/power logged at start and end, reported
# in-band as unavailable if no route yields data
# (known gap: no amdsmi/rocm-smi in the project
# venvs on some runs -- handled gracefully, never
# silently omitted); device verification BY NAME /
# arch before any measuring (this script measures
# nothing, but it still never assumes a device
# index: every enumerated device is recorded as the
# (index/id, name, arch) triple exactly as the
# enumerating route reported it, and the 5700 XT
# counts as present ONLY when a route names it);
# LM Studio gate fail-closed exactly as in
# mtp-sidecar-bench.py's fixed version (clear ONLY
# on a well-formed 200 listing no loaded model, or
# a definitive connection-refused on
# 127.0.0.1:1298; loaded or indeterminate aborts
# cleanly before any inventory stage); argv-form
# subprocess only; stdin DEVNULL for every child;
# every child timeout bounded; soft overall
# deadline 1200 s (this inventory should take
# minutes, not hours; the Joe Link agent hard cap
# is 7200 s). ASCII only.
import configparser
import json
import os
import platform
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

LM_BASE = "http://127.0.0.1:1298"
SOFT_DEADLINE_S = 1200
CHILD_TIMEOUT = 60
VENV_TIMEOUT = 120
SMI_TIMEOUT = 60
TOTAL_STAGES = 6
START = time.time()

# The force-enable values Gate 1 will eventually
# test (feasibility section 6 step 1). This version
# only REPORTS them and compares any existing
# OptiScaler.ini against them; it never writes
# them anywhere.
TARGET_FORCE_ENABLE_KEY = "Fsr4ForceEnableInt8"
TARGET_FORCE_ENABLE_VALUE = "3"
TARGET_DLL_NAME = "amd_fidelityfx_upscaler_dx12.dll"
# INT8 identity caveat (defect fix 2): a file with the
# target DLL name proves only that an FSR upscaler DLL
# is on disk; the filename cannot prove it is the INT8
# build rather than the FP8 build. This exact string
# is carried in the verdict and in RESULT_JSON
# whenever a target DLL was found.
TARGET_DLL_INT8_IDENTITY = (
    "unverified -- filename cannot prove INT8 vs "
    "FP8 build")
# Scan-truncation registry (defect fix 5): every
# deadline- or cap-truncation that could hide a
# prerequisite is recorded here (and in the owning
# game / findings dict) and passed explicitly to
# build_verdict, which must then say
# indeterminate/truncated instead of asserting a
# prerequisite is missing.
SCAN_TRUNCATIONS = []


def note_truncation(reason):
    """Record one truncation that could hide a
    prerequisite. Idempotent per reason string."""
    if reason not in SCAN_TRUNCATIONS:
        SCAN_TRUNCATIONS.append(reason)
    return reason
OPTISCALER_INI_NAME = "OptiScaler.ini"
OPTISCALER_DLL_NAMES = ("optiscaler.dll",
                        "optiscaler.asi")

# Project venvs (routes per env-fingerprint.py and
# canary-gemm.py). Existence is checked; a missing
# venv is recorded, never created.
BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
CANDIDATE_VENVS = [
    BASE / "venv-rocm10",
    BASE / "gfx1010-test" / "venv-gfx1010",
    BASE / "igpu-test" / "venv-igpu",
]
# llama.cpp build whose --list-devices prior scripts
# (speculative-bench.py) used as a device route.
LEM_BUILD = Path(r"D:\YourProject\moe-arm2\lemonade-b1392\build")
LEM_EXES = [LEM_BUILD / "llama-cli.exe",
            LEM_BUILD / "llama-speculative.exe"]

# Bounded-search caps. Every cap that trips is
# logged, so a truncated inventory is never mistaken
# for a complete one.
MAX_ENTRIES_PER_DIR = 250
MAX_LIBRARIES = 24
MAX_GAME_DIRS = 120
MAX_EXES_PER_GAME = 20
MAX_FILES_PER_GAME_SCAN = 600
MAX_GAME_SCAN_DEPTH = 3
MAX_MANIFEST_FILES = 200
MAX_INI_BYTES = 262144

# Filename fragments (lowercase) that count as
# evidence inside a game folder. "fidelityfx" /
# "fsr" = an FSR integration; the upscaler DLL
# names = an upscaler backend present; "d3d12" /
# "dx12" = a DirectX 12 path. A game is a SUITABLE
# CANDIDATE only on FSR evidence (see classify_game);
# anything weaker is listed as "no FSR evidence in
# bounded scan", never as "definitely unsuitable" --
# the bounded scan can miss files, and this script
# does not overclaim.
FSR_EVIDENCE_FRAGS = ("fidelityfx", "amd_fidelityfx",
                      "ffx_fsr", "fsr2", "fsr3")
UPSCALER_EVIDENCE_FRAGS = ("amd_fidelityfx_upscaler",
                           "amd_fidelityfx_dx12",
                           "nvngx_dlss", "libxess",
                           "xess")
DX12_EVIDENCE_FRAGS = ("d3d12", "dx12")


def log(msg):
    print(msg, flush=True)


def progress(label, done, total, value):
    print("PROGRESS label=%s done=%d total=%d value=%s"
          % (label, done, total, value), flush=True)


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
    """Run one child process this script spawned and
    capture combined output. subprocess.run's timeout
    kills only that child -- nothing else on the
    machine is ever touched. stdin is DEVNULL for
    every child, so no child can block on console
    input. argv-form only: `exe` and `args` are
    always a list, never a shell string."""
    try:
        p = subprocess.run([str(exe)] + list(args),
                           capture_output=True, text=True,
                           stdin=subprocess.DEVNULL,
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


def log_tail(out, n=30):
    for line in out.strip().splitlines()[-n:]:
        log("    %s" % line.rstrip())


# ---------------- LM Studio gate ----------------
# Copied from mtp-sidecar-bench.py's fixed version.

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
        # The server answered but with an error status:
        # its model state is unknown, not "clear".
        log("  LM Studio API check failed: %r" % (e,))
        return "indeterminate", (
            "LM Studio API HTTP error: %r" % (e,))
    except urllib.error.URLError as e:
        reason = getattr(e, "reason", None)
        # Definitive connection-refused only: see the
        # docstring justification above.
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
    """Display adapters + driver versions from the
    registry class keys (route per env-fingerprint.
    py). Returns a list of dicts; empty (with the
    reason logged by the caller) when winreg or the
    key is unavailable. Read-only."""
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
    """(lines, detail): GPU names + driver versions
    via PowerShell CIM Win32_VideoController
    (read-only route per env-fingerprint.py /
    mtp-fit-pivot.py)."""
    ps = ("Get-CimInstance Win32_VideoController | "
          "Select-Object Name,DriverVersion,"
          "AdapterRAM,VideoProcessor | Format-List")
    rc, out = run_capture("powershell",
                          ["-NoProfile", "-Command", ps],
                          CHILD_TIMEOUT)
    body = (out or "").strip()
    if rc is None or not body or body.startswith("ERROR"):
        return [], ("unavailable (rc=%s): %s"
                    % (rc, body[:200] if body
                       else "no output"))
    return [ln.rstrip() for ln in body.splitlines()
            if ln.strip()], "ok"


def torch_versions_in_process():
    """Best-effort in-process torch/ROCm versions.
    The system Python running this job usually has
    no torch; that is reported, not hidden. The
    per-venv child probe (probe_venv_devices) is the
    authoritative device route."""
    try:
        import torch
    except Exception as e:
        return ("unavailable in this Python (%s): %r"
                % (sys.executable, e))
    hip = None
    try:
        hip = torch.version.hip
    except Exception:
        pass
    return ("torch %s, hip %s, cuda_available %s"
            % (getattr(torch, "__version__", "?"), hip,
               torch.cuda.is_available()))


def print_env_header():
    log("=== ENVIRONMENT ===")
    log("  os: %s" % platform.platform())
    try:
        log("  win32_ver: %s" % (platform.win32_ver(),))
    except Exception as e:
        log("  win32_ver: unavailable: %r" % (e,))
    log("  python: %s (%s)"
        % (sys.version.split()[0], sys.executable))
    log("  script (input file): %s (%s bytes)"
        % (os.path.abspath(__file__),
           file_size_or_none(__file__)))
    log("  ROCm/torch (in-process): %s"
        % torch_versions_in_process())
    log("  candidate venvs (existence only; never "
        "created or modified):")
    for v in CANDIDATE_VENVS:
        py = v / "Scripts" / "python.exe"
        log("    venv: %s (present=%s, python=%s)"
            % (v, v.is_dir(),
               py if py.is_file() else "missing"))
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
    log("  expected GPUs: AMD Radeon RX 5700 XT "
        "(gfx1010, RDNA1) -- the card under test; "
        "AMD Radeon RX 9070 XT (gfx1201, RDNA4) -- "
        "contrast only. Presence counts ONLY when an "
        "enumeration route names the card; indexes "
        "are never assumed.")
    log("  experiment this inventory precedes: "
        "OptiScaler + FSR 4.1.2 INT8 DLL, %s=%s "
        "(INT8 Lite), watermark enabled, in one DX12 "
        "game already running FSR 3.1 on the 5700 XT "
        "(feasibility section 6 step 1). This run "
        "launches nothing and writes nothing."
        % (TARGET_FORCE_ENABLE_KEY,
           TARGET_FORCE_ENABLE_VALUE))
    return {"registry_adapters": adapters,
            "cim_lines": cim_lines}


# ---------------- GPU clock / power ----------------
# Routes per mtp-fit-pivot.py / env-fingerprint.py.

def find_smi_exes():
    """amdsmi / rocm-smi executables in the project
    venvs -- the same routes env-fingerprint.py
    uses."""
    found = []
    for root in (str(BASE / "gfx1010-test" / "venv-gfx1010"),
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
    """Log GPU clock + power state (best-effort).
    Returns a short status string for RESULT_JSON.
    If no route yields data, that is logged
    explicitly -- the documentation standard forbids
    silently omitting clock/power state."""
    log("--- GPU clock/power state (%s) ---" % tag)
    if deadline_hit():
        msg = ("skipped: soft deadline reached before "
               "the %s GPU state could be sampled" % tag)
        log("  %s" % msg)
        return msg
    exes = find_smi_exes()
    if not exes:
        msg = ("unavailable: no amdsmi/rocm-smi "
               "executable found in the project venvs "
               "(routes per env-fingerprint.py); clock "
               "+ power state cannot be sampled on "
               "this run")
        log("  GPU clock/power: %s" % msg)
        return msg
    captured = []
    for exe in exes:
        for sub in ("showclocks", "metric"):
            if deadline_hit():
                break
            rc, out = run_capture(exe, [sub], SMI_TIMEOUT)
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


# ---------------- device enumeration ----------------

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
    "            'arch': getattr(p, 'gcnArchName', None)})\n"
    "except Exception as e:\n"
    "    out['error'] = repr(e)\n"
    "print('VENV_PROBE_JSON ' + json.dumps(out))\n")


def probe_venv_devices(venv):
    """Enumerate devices through one project venv's
    Python (the route canary-gemm.py / int8-gemm-
    probe.py used): the child prints each device's
    index, name and gcnArchName. Returns a list of
    device dicts (possibly empty) and logs the
    venv's torch/ROCm versions as evidence."""
    py = venv / "Scripts" / "python.exe"
    if not py.is_file():
        log("  venv probe skipped (no python): %s" % venv)
        return []
    rc, out = run_capture(py, ["-c", VENV_PROBE_CODE],
                          VENV_TIMEOUT, cwd=venv)
    devices = []
    parsed = None
    for ln in (out or "").splitlines():
        if ln.startswith("VENV_PROBE_JSON "):
            try:
                parsed = json.loads(
                    ln[len("VENV_PROBE_JSON "):])
            except Exception as e:
                log("  venv probe %s: JSON parse failed: "
                    "%r" % (venv, e))
    if parsed is None:
        log("  venv probe %s: rc=%s, no probe JSON "
            "(tail follows)" % (venv, rc))
        log_tail(out, 10)
        return []
    log("  venv probe %s: torch=%s hip=%s error=%s"
        % (venv, parsed.get("torch"), parsed.get("hip"),
           parsed.get("error")))
    for d in parsed.get("devices", []):
        devices.append({"route": "torch via %s" % py,
                        "index": d.get("index"),
                        "name": d.get("name"),
                        "arch": d.get("arch")})
        log("    device index=%s name=%s arch=%s"
            % (d.get("index"), d.get("name"),
               d.get("arch")))
    if not devices:
        log("    (no devices reported by this venv)")
    return devices


def list_devices_lem(exe):
    """Parse a llama.cpp binary's --list-devices into
    device dicts (route per speculative-bench.py).
    Lines look like 'ROCm0: AMD Radeon RX 9070 XT
    (16304 MiB)'."""
    if not exe.is_file():
        log("  list-devices skipped (missing): %s" % exe)
        return []
    rc, out = run_capture(exe, ["--list-devices"],
                          CHILD_TIMEOUT, cwd=exe.parent)
    log("--- %s --list-devices rc=%s" % (exe.name, rc))
    devices = []
    for line in (out or "").splitlines():
        if line.strip():
            log("    %s" % line.rstrip())
        m = re.match(r"\s*([A-Za-z]+\d+):\s*(.+)", line)
        if m and ("Radeon" in m.group(2)
                  or "Graphics" in m.group(2)):
            devices.append({"route": "%s --list-devices"
                                     % exe.name,
                            "index": m.group(1),
                            "name": m.group(2).strip(),
                            "arch": None})
    return devices


def enumerate_gpus(env_info):
    """All read-only device routes, merged. Returns
    (devices, verdicts) where verdicts maps '5700'
    and '9070' to the list of TRUSTED evidence dicts
    that NAME that card, plus '<needle>_quarantined'
    keys holding any excluded evidence. A card counts
    as present only via a name match -- never via an
    assumed index. Where a route also reports an
    arch, it is kept with the evidence (gfx1010
    expected for the 5700 XT). DEFECT FIX 1: a name
    match whose reported arch CONFLICTS with the
    expected arch is EXCLUDED from the trusted list
    and quarantined separately -- it can never
    satisfy the prerequisite. Only a name match with
    the expected arch, or with no arch reported, is
    trusted. The conflict is still logged as a
    warning, not hidden."""
    devices = []
    for a in env_info.get("registry_adapters", []):
        devices.append({"route": "registry DriverDesc",
                        "index": None, "name": a["name"],
                        "arch": None})
    cim_names = []
    for ln in env_info.get("cim_lines", []):
        m = re.match(r"\s*Name\s*:\s*(.+)", ln)
        if m:
            cim_names.append(m.group(1).strip())
    for nm in cim_names:
        devices.append({"route": "CIM Win32_VideoController",
                        "index": None, "name": nm,
                        "arch": None})
    for venv in CANDIDATE_VENVS:
        if deadline_hit():
            log("  device enumeration stopped: soft "
                "deadline reached")
            note_truncation(
                "device enumeration truncated by soft "
                "deadline before all venv probes ran")
            break
        devices.extend(probe_venv_devices(venv))
    for exe in LEM_EXES:
        if deadline_hit():
            note_truncation(
                "device enumeration truncated by soft "
                "deadline before all list-devices "
                "routes ran")
            break
        devices.extend(list_devices_lem(exe))
    verdicts = {}
    for needle, expected_arch in (("5700", "gfx1010"),
                                  ("9070", "gfx1201")):
        hits = [d for d in devices
                if d.get("name") and needle in d["name"]]
        trusted = []
        quarantined = []
        for h in hits:
            log("  GPU %s evidence: route=%s index=%s "
                "name=%s arch=%s"
                % (needle, h["route"], h["index"],
                   h["name"], h["arch"]))
            if h.get("arch") and expected_arch \
                    and expected_arch not in str(h["arch"]):
                # Conflicting arch: EXCLUDE from the
                # trusted verdict list (fix 1). A
                # 5700 prerequisite may only be
                # satisfied by a name match with arch
                # gfx1010 or with no arch reported --
                # never by a conflicting arch.
                log("  WARNING: %s named by %s but arch "
                    "%s does not contain expected %s; "
                    "evidence EXCLUDED from the trusted "
                    "verdict list and quarantined"
                    % (needle, h["route"], h["arch"],
                       expected_arch))
                quarantined.append(h)
            else:
                trusted.append(h)
        if not trusted:
            log("  GPU %s: NOT trusted on any "
                "enumeration route (name matches: %d, "
                "arch-conflicting quarantined: %d)"
                % (needle, len(hits), len(quarantined)))
        verdicts[needle] = trusted
        verdicts[needle + "_quarantined"] = quarantined
    return devices, verdicts


# ---------------- bounded filesystem helpers ----------------

def safe_listdir(path):
    """List one directory, capped. Returns (entries,
    truncated): entries are os.DirEntry objects when
    possible. Errors are logged and yield ([], False)
    -- an unreadable directory is evidence too."""
    entries = []
    truncated = False
    try:
        with os.scandir(path) as it:
            for entry in it:
                if len(entries) >= MAX_ENTRIES_PER_DIR:
                    truncated = True
                    break
                entries.append(entry)
    except Exception as e:
        log("    listdir failed: %s: %r" % (path, e))
        return [], False
    if truncated:
        log("    listdir capped at %d entries: %s"
            % (MAX_ENTRIES_PER_DIR, path))
        note_truncation(
            "listdir capped at %d entries: %s"
            % (MAX_ENTRIES_PER_DIR, path))
    return entries, truncated


def bounded_walk(root, max_depth, max_files):
    """Yield (dirpath, filenames) under root, bounded
    by depth, by files yielded, and by the soft
    deadline. Read-only (os.walk never follows
    symlinks here)."""
    root = Path(root)
    if not root.is_dir():
        return
    yielded = 0
    for dirpath, dirnames, filenames in os.walk(root):
        rel = Path(dirpath).relative_to(root)
        depth = len(rel.parts)
        if depth >= max_depth:
            dirnames[:] = []
        dirnames.sort()
        filenames = sorted(filenames)
        if yielded + len(filenames) > max_files:
            filenames = filenames[:max(0, max_files - yielded)]
            yield dirpath, filenames
            log("    walk capped at %d files under %s"
                % (max_files, root))
            note_truncation(
                "walk capped at %d files under %s"
                % (max_files, root))
            return
        yielded += len(filenames)
        yield dirpath, filenames
        if deadline_hit():
            log("    walk stopped at soft deadline "
                "under %s" % root)
            note_truncation(
                "walk stopped at soft deadline under %s"
                % root)
            return


def read_text_bounded(path, max_bytes=MAX_INI_BYTES):
    """Read a small text/config file read-only,
    capped. Returns the text or None (reason
    logged)."""
    try:
        size = Path(path).stat().st_size
    except Exception as e:
        log("    read failed (stat): %s: %r" % (path, e))
        return None
    if size > max_bytes:
        log("    read skipped (size %d > cap %d): %s"
            % (size, max_bytes, path))
        return None
    try:
        return Path(path).read_text(encoding="utf-8",
                                    errors="replace")
    except Exception as e:
        log("    read failed: %s: %r" % (path, e))
        return None


# ---------------- library discovery ----------------

def _winreg_value(root, subkey, value_name):
    """One registry value, read-only, or None."""
    try:
        import winreg
    except Exception:
        return None
    try:
        k = winreg.OpenKey(root, subkey)
    except Exception:
        return None
    try:
        return winreg.QueryValueEx(k, value_name)[0]
    except Exception:
        return None
    finally:
        try:
            winreg.CloseKey(k)
        except Exception:
            pass


def steam_libraries(searched):
    """Steam library roots: the registry SteamPath
    (HKCU then HKLM), plus that install's
    libraryfolders.vdf, plus fixed common paths.
    Every location consulted is appended to
    `searched` (the verdict lists them)."""
    libs = []

    def add(p, source):
        if not p:
            return
        p = Path(str(p))
        key = str(p).lower()
        if any(str(x).lower() == key for x, _ in libs):
            return
        libs.append((p, source))
        searched.append("steam library candidate: %s "
                        "(via %s)" % (p, source))

    try:
        import winreg
        for root, sub in (
                (winreg.HKEY_CURRENT_USER,
                 r"Software\Valve\Steam"),
                (winreg.HKEY_LOCAL_MACHINE,
                 r"Software\WOW6432Node\Valve\Steam"),
                (winreg.HKEY_LOCAL_MACHINE,
                 r"Software\Valve\Steam")):
            val = _winreg_value(
                root, sub,
                "SteamPath" if root ==
                winreg.HKEY_CURRENT_USER else "InstallPath")
            if val:
                add(val, "registry %s" % sub)
    except Exception as e:
        log("  steam registry read failed: %r" % (e,))
        searched.append("steam registry: read failed: "
                        "%r" % (e,))
    # libraryfolders.vdf under each known install.
    for install, _src in list(libs):
        vdf = install / "steamapps" / "libraryfolders.vdf"
        searched.append("steam libraryfolders file: %s"
                        % vdf)
        text = read_text_bounded(vdf) \
            if vdf.is_file() else None
        if text:
            for m in re.finditer(r'"path"\s*"([^"]+)"',
                                 text):
                add(m.group(1).replace("\\\\", "\\"),
                    "libraryfolders.vdf")
    pf86 = os.environ.get("ProgramFiles(x86)",
                          r"C:\Program Files (x86)")
    for fixed in (Path(pf86) / "Steam",
                  Path(r"C:\Steam"),
                  Path(r"D:\Steam"), Path(r"D:\SteamLibrary"),
                  Path(r"E:\SteamLibrary"),
                  Path(r"D:\Games\SteamLibrary")):
        add(fixed, "fixed common path")
    if len(libs) > MAX_LIBRARIES:
        note_truncation(
            "steam libraries capped at %d (found %d)"
            % (MAX_LIBRARIES, len(libs)))
    return libs[:MAX_LIBRARIES]


def epic_games(searched):
    """Epic games from the launcher manifests
    (%ProgramData%\\Epic\\EpicGamesLauncher\\Data\\
    Manifests\\*.item, JSON). Returns game dicts."""
    games = []
    program_data = os.environ.get(
        "ProgramData", r"C:\ProgramData")
    mdir = Path(program_data) / "Epic" \
        / "EpicGamesLauncher" / "Data" / "Manifests"
    searched.append("epic manifests dir: %s" % mdir)
    if not mdir.is_dir():
        log("  epic manifests dir absent: %s" % mdir)
        return games
    entries, _t = safe_listdir(mdir)
    items = [e for e in entries
             if e.name.lower().endswith(".item")]
    if len(items) > MAX_MANIFEST_FILES:
        note_truncation(
            "epic manifests capped at %d (found %d)"
            % (MAX_MANIFEST_FILES, len(items)))
    for entry in items[:MAX_MANIFEST_FILES]:
        text = read_text_bounded(entry.path)
        if not text:
            continue
        try:
            data = json.loads(text)
        except Exception as e:
            log("    epic manifest parse failed: %s: %r"
                % (entry.path, e))
            continue
        loc = data.get("InstallLocation")
        if not loc:
            continue
        games.append({
            "source": "epic",
            "name": data.get("DisplayName")
                    or Path(loc).name,
            "path": Path(loc),
            "exe_hint": data.get("LaunchExecutable"),
            "manifest": entry.path})
        log("  epic game: %s at %s (launch exe hint: "
            "%s)" % (games[-1]["name"], loc,
                     data.get("LaunchExecutable")))
    return games


def gog_games(searched):
    """GOG games: the fixed Galaxy Games folder, plus
    the GOG.com registry game keys where readable."""
    games = []
    pf86 = os.environ.get("ProgramFiles(x86)",
                          r"C:\Program Files (x86)")
    gdir = Path(pf86) / "GOG Galaxy" / "Games"
    searched.append("gog games dir: %s" % gdir)
    if gdir.is_dir():
        entries, _t = safe_listdir(gdir)
        for entry in entries[:MAX_GAME_DIRS]:
            try:
                if entry.is_dir():
                    games.append({"source": "gog",
                                  "name": entry.name,
                                  "path": Path(entry.path),
                                  "exe_hint": None,
                                  "manifest": None})
            except Exception:
                continue
    try:
        import winreg
        base = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SOFTWARE\WOW6432Node\GOG.com\Games")
        i = 0
        try:
            while len(games) < MAX_GAME_DIRS:
                try:
                    sub = winreg.EnumKey(base, i)
                except OSError:
                    break
                i += 1
                try:
                    sk = winreg.OpenKey(base, sub)
                    try:
                        name = winreg.QueryValueEx(
                            sk, "gameName")[0]
                        path = winreg.QueryValueEx(
                            sk, "path")[0]
                    finally:
                        winreg.CloseKey(sk)
                except Exception:
                    continue
                if not any(str(g["path"]).lower()
                           == str(path).lower()
                           for g in games):
                    games.append({"source": "gog-registry",
                                  "name": str(name),
                                  "path": Path(str(path)),
                                  "exe_hint": None,
                                  "manifest": None})
        finally:
            winreg.CloseKey(base)
        searched.append("gog registry: HKLM\\SOFTWARE\\"
                        "WOW6432Node\\GOG.com\\Games "
                        "(read)")
    except Exception as e:
        searched.append("gog registry: unavailable: %r"
                        % (e,))
    return games


def steam_games(libs, searched):
    """Games under each Steam library's
    steamapps\\common, with display names from
    appmanifest_*.acf where present."""
    games = []
    for lib, source in libs:
        common = lib / "steamapps" / "common"
        searched.append("steam common dir: %s (via %s)"
                        % (common, source))
        if not common.is_dir():
            log("  steam common dir absent: %s" % common)
            continue
        names = {}
        apps = lib / "steamapps"
        entries, _t = safe_listdir(apps)
        for entry in entries:
            if not entry.name.lower().startswith(
                    "appmanifest_") \
                    or not entry.name.lower().endswith(".acf"):
                continue
            text = read_text_bounded(entry.path)
            if not text:
                continue
            nm = re.search(r'"name"\s*"([^"]+)"', text)
            inst = re.search(r'"installdir"\s*"([^"]+)"',
                             text)
            if nm and inst:
                names[inst.group(1).lower()] = nm.group(1)
        entries, _t = safe_listdir(common)
        for entry in entries[:MAX_GAME_DIRS]:
            try:
                if not entry.is_dir():
                    continue
            except Exception:
                continue
            games.append({
                "source": "steam",
                "name": names.get(entry.name.lower(),
                                  entry.name),
                "path": Path(entry.path),
                "exe_hint": None,
                "manifest": None})
            if len(games) >= MAX_GAME_DIRS:
                log("  steam games capped at %d"
                    % MAX_GAME_DIRS)
                note_truncation(
                    "steam games capped at %d"
                    % MAX_GAME_DIRS)
                return games
    return games


# ---------------- per-game scan ----------------

def scan_game(game):
    """Bounded read-only scan of one game folder:
    executables (root + one level down, plus the
    manifest's launch-exe hint), and evidence files
    (FSR / upscaler / DX12 filename fragments, the
    target DLL, any OptiScaler files) down to
    MAX_GAME_SCAN_DEPTH. Mutates and returns the
    game dict with the findings."""
    root = game["path"]
    game["exists"] = root.is_dir()
    game["scan_truncated"] = False
    _trunc_before = len(SCAN_TRUNCATIONS)
    game["exes"] = []
    game["fsr_evidence"] = []
    game["upscaler_evidence"] = []
    game["dx12_evidence"] = []
    game["target_dlls"] = []
    game["optiscaler_files"] = []
    if not game["exists"]:
        log("  game folder absent: %s (%s)"
            % (game["name"], root))
        return game
    if game.get("exe_hint"):
        hint = root / game["exe_hint"]
        if hint.is_file():
            game["exes"].append(
                {"path": str(hint),
                 "size": file_size_or_none(hint)})
    for dirpath, filenames in bounded_walk(
            root, MAX_GAME_SCAN_DEPTH,
            MAX_FILES_PER_GAME_SCAN):
        depth = len(Path(dirpath).relative_to(root).parts)
        for fn in filenames:
            low = fn.lower()
            full = Path(dirpath) / fn
            if low.endswith(".exe") and depth <= 1 \
                    and len(game["exes"]) \
                    < MAX_EXES_PER_GAME:
                if str(full) not in \
                        [e["path"] for e in game["exes"]]:
                    game["exes"].append(
                        {"path": str(full),
                         "size": file_size_or_none(full)})
            if low == TARGET_DLL_NAME:
                game["target_dlls"].append(
                    {"path": str(full),
                     "size": file_size_or_none(full)})
            if low == OPTISCALER_INI_NAME \
                    or low in OPTISCALER_DLL_NAMES:
                game["optiscaler_files"].append(
                    {"path": str(full),
                     "size": file_size_or_none(full)})
            if any(f in low for f in FSR_EVIDENCE_FRAGS):
                game["fsr_evidence"].append(str(full))
            if any(f in low
                   for f in UPSCALER_EVIDENCE_FRAGS):
                game["upscaler_evidence"].append(str(full))
            if any(f in low for f in DX12_EVIDENCE_FRAGS):
                game["dx12_evidence"].append(str(full))
    if len(SCAN_TRUNCATIONS) > _trunc_before:
        game["scan_truncated"] = True
        game["scan_truncations"] = \
            SCAN_TRUNCATIONS[_trunc_before:]
    game["classification"] = classify_game(game)
    log("  game [%s] %s" % (game["source"], game["name"]))
    log("    path: %s" % root)
    log("    exes (%d): %s"
        % (len(game["exes"]),
           [Path(e["path"]).name for e in game["exes"]]))
    log("    fsr evidence (%d): %s"
        % (len(game["fsr_evidence"]),
           game["fsr_evidence"][:8]))
    log("    upscaler evidence (%d): %s"
        % (len(game["upscaler_evidence"]),
           game["upscaler_evidence"][:8]))
    log("    dx12 evidence (%d): %s"
        % (len(game["dx12_evidence"]),
           game["dx12_evidence"][:8]))
    log("    classification: %s" % game["classification"])
    return game


def classify_game(game):
    """Honest, evidence-bound classification. A game
    is a suitable candidate ONLY when the bounded
    scan found FSR evidence in its folder (an FSR
    integration is what OptiScaler intercepts, and
    the Gate 1 game must already run FSR). DX12 /
    upscaler evidence without FSR evidence is
    'possible' (another upscaler's calls can also be
    intercepted, but FSR 3.1 on the card is then
    unproven from disk). No evidence is NOT a proof
    of unsuitability -- the scan is bounded."""
    if game["target_dlls"]:
        return ("suitable-candidate: FSR upscaler DLL "
                "present in game folder")
    if game["fsr_evidence"]:
        return ("suitable-candidate: FSR integration "
                "evidence in game folder")
    if game["upscaler_evidence"] or game["dx12_evidence"]:
        return ("possible: upscaler/DX12 evidence but "
                "no FSR evidence in bounded scan")
    return ("listed: no FSR/upscaler/DX12 evidence "
            "in bounded scan (not proof of "
            "unsuitability)")


# ---------------- OptiScaler inventory ----------------

def parse_optiscaler_ini(path):
    """Read (never write) an existing OptiScaler.ini
    and report the Gate-1-relevant values as found:
    Fsr4ForceEnableInt8, any watermark key, and the
    upscaler selection if present. Parsing is
    tolerant: OptiScaler.ini files in the wild carry
    comments and duplicate-ish sections, so a raw
    line scan backs up configparser."""
    text = read_text_bounded(path)
    if text is None:
        return {"path": str(path), "parsed": False,
                "values": {}}
    values = {}
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s.startswith((";", "#", "[")):
            continue
        if "=" not in s:
            continue
        key, _eq, val = s.partition("=")
        key = key.strip()
        low = key.lower()
        if low == TARGET_FORCE_ENABLE_KEY.lower() \
                or "watermark" in low \
                or low in ("upscaler", "upscalertype",
                           "fsr4", "enablefsr4"):
            values[key] = val.strip().strip(";").strip()
    parsed = False
    try:
        cp = configparser.ConfigParser(strict=False)
        cp.read_string(text)
        parsed = True
    except Exception:
        parsed = False
    return {"path": str(path), "parsed": parsed,
            "values": values}


def optiscaler_search_roots(games, searched):
    """Bounded locations searched for OptiScaler /
    the target DLL: every inventoried game folder,
    the user's Downloads / Desktop / Documents, a
    few fixed install locations, and any folder
    named OptiScaler on the fixed drive roots."""
    roots = []
    seen = set()

    def add(p, why):
        if not p:
            return
        key = str(p).lower()
        if key in seen:
            return
        seen.add(key)
        roots.append(Path(p))
        searched.append("optiscaler search root: %s "
                        "(%s)" % (p, why))

    for g in games:
        if g.get("exists"):
            add(g["path"], "game folder: %s" % g["name"])
    home = Path(os.environ.get(
        "USERPROFILE", r"C:\Users\coryo"))
    for sub in ("Downloads", "Desktop", "Documents"):
        add(home / sub, "user folder")
    pf = os.environ.get("ProgramFiles",
                        r"C:\Program Files")
    pf86 = os.environ.get("ProgramFiles(x86)",
                          r"C:\Program Files (x86)")
    for fixed in (Path(pf) / "OptiScaler",
                  Path(pf86) / "OptiScaler",
                  Path(r"C:\OptiScaler"),
                  Path(r"D:\OptiScaler"),
                  Path(r"D:\Games\OptiScaler"),
                  BASE / "optiscaler"):
        add(fixed, "fixed common path")
    return roots


def scan_optiscaler_roots(roots, games):
    """Find OptiScaler.ini / OptiScaler DLLs / the
    target upscaler DLL under each root. Game roots
    reuse the per-game scan results (already
    collected, same bounds) instead of walking
    twice; non-game roots get their own bounded
    walk."""
    findings = {"inis": [], "optiscaler_dlls": [],
                "target_dlls": [],
                "colocated_roots": [],
                "scan_truncated": False}
    _trunc_before = len(SCAN_TRUNCATIONS)
    game_paths = set()
    for g in games:
        if not g.get("exists"):
            continue
        game_paths.add(str(g["path"]).lower())
        for f in g.get("optiscaler_files", []):
            if Path(f["path"]).name.lower() \
                    == OPTISCALER_INI_NAME.lower():
                findings["inis"].append(f["path"])
            else:
                findings["optiscaler_dlls"].append(
                    f["path"])
        for f in g.get("target_dlls", []):
            findings["target_dlls"].append(f)
        # Co-location (fix 4): this game folder itself
        # holds BOTH OptiScaler files AND the target
        # DLL, so it is a usable set on its own.
        if g.get("optiscaler_files") \
                and g.get("target_dlls"):
            findings["colocated_roots"].append({
                "root": str(g["path"]),
                "kind": "game folder: %s" % g.get("name"),
                "optiscaler_files": [f["path"] for f in
                                     g["optiscaler_files"]],
                "target_dlls": [f["path"] for f in
                                g["target_dlls"]]})
    for root in roots:
        if str(root).lower() in game_paths:
            continue
        if not root.is_dir():
            log("  optiscaler root absent: %s" % root)
            continue
        log("  optiscaler root scan: %s" % root)
        root_opti = []
        root_dlls = []
        for dirpath, filenames in bounded_walk(
                root, 2, MAX_FILES_PER_GAME_SCAN):
            for fn in filenames:
                low = fn.lower()
                full = str(Path(dirpath) / fn)
                if low == OPTISCALER_INI_NAME.lower():
                    findings["inis"].append(full)
                    root_opti.append(full)
                elif low in OPTISCALER_DLL_NAMES:
                    findings["optiscaler_dlls"].append(full)
                    root_opti.append(full)
                elif low == TARGET_DLL_NAME:
                    findings["target_dlls"].append(
                        {"path": full,
                         "size": file_size_or_none(full)})
                    root_dlls.append(full)
        # Co-location (fix 4): a single stated install
        # root holding BOTH pieces is a usable set.
        if root_opti and root_dlls:
            findings["colocated_roots"].append({
                "root": str(root),
                "kind": "install root",
                "optiscaler_files": root_opti,
                "target_dlls": root_dlls})
        if deadline_hit():
            log("  optiscaler scan stopped: soft "
                "deadline reached")
            note_truncation(
                "optiscaler root scan stopped at soft "
                "deadline (root: %s)" % root)
            break
    # De-duplicate, preserving order.
    findings["inis"] = list(dict.fromkeys(findings["inis"]))
    findings["optiscaler_dlls"] = list(
        dict.fromkeys(findings["optiscaler_dlls"]))
    seen_dll = set()
    uniq = []
    for f in findings["target_dlls"]:
        if f["path"].lower() not in seen_dll:
            seen_dll.add(f["path"].lower())
            uniq.append(f)
    findings["target_dlls"] = uniq
    if len(SCAN_TRUNCATIONS) > _trunc_before:
        findings["scan_truncated"] = True
    return findings


# ---------------- verdict ----------------

def build_verdict(gpu_verdicts, games, findings,
                  ini_reports, scan_truncated=False,
                  truncation_detail=None):
    """Assemble the Gate 1 verdict exactly in the
    spec's shapes:
      - any prerequisite missing ->
        "not-run: prerequisite missing: <which>"
        (a successful, honest Gate 1 outcome);
      - all present ->
        "prerequisites present: <paths>" and STOP
        before mutation (launch is the next step).
    Prerequ
...[truncated 19505 chars]isites, in check order: the RX 5700 XT
    verified by name; a suitable game (FSR evidence
    in its folder); an OptiScaler installation (an
    OptiScaler.ini or an OptiScaler DLL); the FSR
    4.1.2 INT8 upscaler DLL (a file named
    amd_fidelityfx_upscaler_dx12.dll -- the name is
    the evidence available from disk; whether a
    given copy is the INT8 build vs the FP8 build
    cannot be proven from the filename alone, and
    that caveat is recorded with the verdict)."""
    # Fix 5: truncation may also be carried on the
    # findings / per-game dicts; any of those sources
    # turns the explicit flag on.
    if findings.get("scan_truncated"):
        scan_truncated = True
    if any(g.get("scan_truncated") for g in games):
        scan_truncated = True
    if truncation_detail is None:
        truncation_detail = list(SCAN_TRUNCATIONS)
    # Fix 2: INT8 caveat, present whenever a target
    # DLL was found, in BOTH verdict paths below and
    # in the returned dict (hence in RESULT_JSON).
    int8_caveat = (TARGET_DLL_INT8_IDENTITY
                   if findings.get("target_dlls")
                   else None)
    caveat_suffix = (
        " [target_dll_int8_identity: %s]" % int8_caveat
        if int8_caveat else "")
    missing = []
    suitable = [g for g in games
                if g.get("classification", "")
                .startswith("suitable-candidate")]
    if not gpu_verdicts.get("5700"):
        missing.append(
            "RX 5700 XT not verified by name on any "
            "enumeration route (trusted evidence only: "
            "name match with arch gfx1010 or no arch "
            "reported; arch-conflicting evidence is "
            "quarantined and does not count)")
    if not suitable:
        missing.append(
            "no suitable game (no installed game "
            "folder with FSR integration evidence in "
            "the bounded scan)")
    optiscaler_present = bool(findings["inis"]
                              or findings["optiscaler_dlls"])
    if not optiscaler_present:
        missing.append(
            "no OptiScaler installation (no "
            "OptiScaler.ini and no OptiScaler DLL in "
            "the bounded locations)")
    if not findings["target_dlls"]:
        missing.append(
            "no FSR upscaler DLL (%s) in the bounded "
            "locations" % TARGET_DLL_NAME)
    # Fix 4: a usable set requires co-location -- at
    # least one suitable-candidate game folder, or a
    # single stated install root, containing BOTH
    # the OptiScaler files AND the target DLL.
    colocated = list(findings.get("colocated_roots")
                     or [])
    usable_games = [g for g in suitable
                    if g.get("optiscaler_files")
                    and g.get("target_dlls")]
    usable_set = bool(usable_games or colocated)
    disjoint = []
    if not missing and not usable_set:
        disjoint = {
            "suitable_games": [
                {"name": g["name"],
                 "path": str(g["path"])} for g in suitable],
            "optiscaler_ini": findings["inis"],
            "optiscaler_dlls": findings[
                "optiscaler_dlls"],
            "target_dlls": findings["target_dlls"]}
    if disjoint:
        # Pieces exist but are disjoint: NOT
        # prerequisites-present.
        return {
            "status": "not-run",
            "verdict": (
                "not-run: indeterminate: prerequisites "
                "disjoint -- no suitable game folder "
                "or single install root contains BOTH "
                "the OptiScaler files AND %s; disjoint "
                "locations: %s"
                % (TARGET_DLL_NAME,
                   json.dumps(disjoint)) + caveat_suffix),
            "missing": [
                "no usable co-located set: OptiScaler "
                "files and %s found only in disjoint "
                "locations: %s"
                % (TARGET_DLL_NAME,
                   json.dumps(disjoint))],
            "suitable_games": [g["name"]
                               for g in suitable],
            "optiscaler_present": optiscaler_present,
            "target_dlls": findings["target_dlls"],
            "target_dll_int8_identity": int8_caveat,
            "scan_truncated": bool(scan_truncated),
            "truncation_detail": truncation_detail,
            "colocated_roots": colocated,
            "disjoint_locations": disjoint}
    if missing:
        if scan_truncated:
            # Fix 5: a truncated scan could hide a
            # prerequisite, so "missing" cannot be
            # asserted -- say indeterminate/truncated.
            return {
                "status": "not-run",
                "verdict": (
                    "not-run: indeterminate/truncated: "
                    "scan was deadline- or cap-"
                    "truncated in a way that could hide "
                    "a prerequisite (%s); prerequisite "
                    "missing cannot be asserted; "
                    "unresolved: %s"
                    % ("; ".join(truncation_detail)
                       or "truncation flag set",
                       "; ".join(missing))
                    + caveat_suffix),
                "missing": missing,
                "suitable_games": [g["name"]
                                   for g in suitable],
                "optiscaler_present": optiscaler_present,
                "target_dlls": findings["target_dlls"],
                "target_dll_int8_identity": int8_caveat,
                "scan_truncated": True,
                "truncation_detail": truncation_detail,
                "colocated_roots": colocated}
        return {
            "status": "not-run",
            "verdict": ("not-run: prerequisite "
                        "missing: "
                        + "; ".join(missing)
                        + caveat_suffix),
            "missing": missing,
            "suitable_games": [g["name"]
                               for g in suitable],
            "optiscaler_present": optiscaler_present,
            "target_dlls": findings["target_dlls"],
            "target_dll_int8_identity": int8_caveat,
            "scan_truncated": False,
            "truncation_detail": truncation_detail,
            "colocated_roots": colocated}
    paths = {
        "game": [{"name": g["name"], "path": str(g["path"])}
                 for g in usable_games] or [
                    {"name": g["name"],
                     "path": str(g["path"])}
                    for g in suitable],
        "colocated_roots": colocated,
        "optiscaler_ini": findings["inis"],
        "optiscaler_dlls": findings["optiscaler_dlls"],
        "target_dll": findings["target_dlls"],
        "target_dll_int8_identity": int8_caveat,
        "ini_values_as_found": ini_reports}
    return {
        "status": "prerequisites-present",
        "verdict": ("prerequisites present: "
                    + json.dumps(paths) + caveat_suffix),
        "missing": [],
        "suitable_games": [g["name"] for g in suitable],
        "optiscaler_present": True,
        "target_dlls": findings["target_dlls"],
        "target_dll_int8_identity": int8_caveat,
        "scan_truncated": bool(scan_truncated),
        "truncation_detail": truncation_detail,
        "colocated_roots": colocated,
        "paths": paths}


def emit_result(summary):
    """Emit the RESULT_JSON line. Must not die
    silently (fix 3): if serialising the full summary
    fails, fall back to a minimal serialisable
    RESULT_JSON, and if even that fails, emit a
    plain-text RESULT_JSON line."""
    first_err = None
    try:
        log("RESULT_JSON " + json.dumps(summary))
        return
    except Exception as e:
        first_err = repr(e)
        log("  emit_result: full summary failed to "
            "serialise: %s" % first_err)
    try:
        log("RESULT_JSON " + json.dumps({
            "item": "4b-stage2-gate1",
            "status": "blocked",
            "verdict": ("not-run: RESULT_JSON serialise "
                        "error: %s" % first_err)}))
        return
    except Exception as e2:
        # Plain-text fallback: json.dumps itself
        # failed, so do not use it here at all.
        try:
            print("RESULT_JSON status=blocked "
                  "verdict=not-run: emit_result failed: "
                  "%s / %r" % (first_err, e2), flush=True)
        except Exception:
            print("RESULT_JSON status=blocked "
                  "verdict=not-run: emit_result failed",
                  flush=True)


# ---------------- main ----------------

def main():
    log("=== FSR GATE 1 FORCE-ENABLE INVENTORY "
        "(item 4b Stage 2 Gate 1, v1 read-only) ===")
    log("  This run inventories only. It downloads "
        "nothing, writes nothing, modifies no game "
        "file, writes no OptiScaler.ini, and "
        "launches no game.")
    progress("gate1", 0, TOTAL_STAGES, "start")

    # ---- stage 1: LM Studio gate (fail-closed) ----
    lm_status, lm_detail = lm_loaded_models()
    if lm_status == "loaded":
        log("ABORT (clean negative): LM Studio has "
            "loaded models %s -- inventory will not "
            "run alongside a loaded model."
            % (lm_detail,))
        emit_result({"item": "4b-stage2-gate1",
                     "status": "aborted",
                     "verdict": ("not-run: LM Studio "
                                 "gate: model loaded: "
                                 "%s" % (lm_detail,)),
                     "gpu_state_start": None,
                     "gpu_state_end": None})
        log("=== FSR GATE 1 INVENTORY DONE "
            "(aborted: LM Studio model loaded) ===")
        return 0
    if lm_status == "indeterminate":
        log("ABORT (blocked, gate indeterminate): "
            "LM Studio model state could not be "
            "established -- %s. Inventory not run."
            % (lm_detail,))
        emit_result({"item": "4b-stage2-gate1",
                     "status": "blocked",
                     "verdict": ("not-run: LM Studio "
                                 "gate indeterminate: "
                                 "%s" % (lm_detail,)),
                     "gpu_state_start": None,
                     "gpu_state_end": None})
        log("=== FSR GATE 1 INVENTORY DONE "
            "(blocked: LM Studio gate indeterminate) "
            "===")
        return 0
    log("  LM Studio loaded models: none (gate "
        "positively clear)")
    progress("gate1", 1, TOTAL_STAGES, "lm-gate-clear")
    # Fix 3: top-level crash guard around the whole
    # post-LM-gate body (stages 2-6). Any exception
    # there still produces a RESULT_JSON with status
    # "blocked"; emit_result itself has plain-text
    # fallbacks, so this cannot die silently.
    try:
        return _stages_2_to_6()
    except Exception as e:
        log("ABORT (blocked): unhandled error in "
            "stages 2-6: %r" % (e,))
        emit_result({"item": "4b-stage2-gate1",
                     "status": "blocked",
                     "verdict": ("not-run: error in "
                                 "stages 2-6: %r" % (e,)),
                     "gpu_state_start": None,
                     "gpu_state_end": None})
        log("=== FSR GATE 1 INVENTORY DONE "
            "(blocked: error in stages 2-6) ===")
        return 0


def _stages_2_to_6():
    """Stages 2-6 of main(): environment, devices,
    games, OptiScaler/DLL inventory, and the verdict.
    Called by main() under its crash guard (fix 3)
    only after the LM Studio gate is clear."""
    # ---- stage 2: environment + GPU state (start) --
    env_info = print_env_header()
    gpu_start = log_gpu_state("start")
    progress("gate1", 2, TOTAL_STAGES, "env")

    searched = []
    games = []
    findings = {"inis": [], "optiscaler_dlls": [],
                "target_dlls": [],
                "colocated_roots": [],
                "scan_truncated": False}
    ini_reports = []
    gpu_devices = []
    gpu_verdicts = {"5700": [], "9070": [],
                    "5700_quarantined": [],
                    "9070_quarantined": []}
    verdict = None

    if deadline_hit():
        verdict = {
            "status": "not-run",
            "verdict": ("not-run: soft deadline %ds "
                        "reached during setup"
                        % SOFT_DEADLINE_S),
            "missing": ["inventory did not run: "
                        "soft deadline during setup"],
            "suitable_games": [],
            "optiscaler_present": False,
            "target_dlls": []}
    else:
        # ---- stage 3: devices by name ----
        log("=== DEVICES (by name, read-only routes) "
            "===")
        gpu_devices, gpu_verdicts = enumerate_gpus(
            env_info)
        progress("gate1", 3, TOTAL_STAGES, "devices")

        # ---- stage 4: games ----
        log("=== GAMES (bounded library inventory) "
            "===")
        libs = steam_libraries(searched)
        log("  steam libraries: %s"
            % [(str(p), s) for p, s in libs])
        games.extend(steam_games(libs, searched))
        games.extend(epic_games(searched))
        games.extend(gog_games(searched))
        log("  installed games found: %d" % len(games))
        scanned = []
        for g in games:
            if deadline_hit():
                log("  game scan stopped: soft "
                    "deadline reached (%d/%d games "
                    "scanned)"
                    % (len(scanned), len(games)))
                note_truncation(
                    "game scan stopped at soft deadline "
                    "(%d/%d games scanned)"
                    % (len(scanned), len(games)))
                g["scan_truncated"] = True
                g.setdefault("classification",
                             "not scanned (soft "
                             "deadline)")
                scanned.append(g)
                continue
            scanned.append(scan_game(g))
        games = scanned
        progress("gate1", 4, TOTAL_STAGES, "games")

        # ---- stage 5: OptiScaler / DLL ----
        log("=== OPTISCALER / FSR UPSCALER DLL "
            "(bounded locations, read-only) ===")
        roots = optiscaler_search_roots(games, searched)
        findings = scan_optiscaler_roots(roots, games)
        log("  OptiScaler.ini found: %s"
            % (findings["inis"] or "none"))
        log("  OptiScaler DLLs found: %s"
            % (findings["optiscaler_dlls"] or "none"))
        log("  %s found: %s"
            % (TARGET_DLL_NAME,
               findings["target_dlls"] or "none"))
        log("  NOTE: a %s file proves an FSR upscaler "
            "DLL is on disk; the filename alone "
            "cannot prove it is the INT8 build "
            "rather than the FP8 build. Any "
            "follow-up step must treat the INT8 "
            "identity of a found DLL as unverified "
            "until a version/source check is done."
            % TARGET_DLL_NAME)
        for ini in findings["inis"]:
            rep = parse_optiscaler_ini(ini)
            ini_reports.append(rep)
            log("  existing OptiScaler.ini READ "
                "(never written): %s" % ini)
            log("    parsed=%s values as found: %s"
                % (rep["parsed"], rep["values"]))
            cur = None
            for k, v in rep["values"].items():
                if k.lower() == \
                        TARGET_FORCE_ENABLE_KEY.lower():
                    cur = v
            log("    %s as found: %s (Gate 1 target "
                "value, NOT set by this run: %s)"
                % (TARGET_FORCE_ENABLE_KEY,
                   cur if cur is not None
                   else "not present in this ini",
                   TARGET_FORCE_ENABLE_VALUE))
        progress("gate1", 5, TOTAL_STAGES, "optiscaler")

        # ---- stage 6: verdict ----
        # Fix 5: pass the truncation flag explicitly.
        scan_truncated = bool(
            SCAN_TRUNCATIONS
            or findings.get("scan_truncated")
            or any(g.get("scan_truncated")
                   for g in games))
        verdict = build_verdict(
            gpu_verdicts, games, findings, ini_reports,
            scan_truncated=scan_truncated,
            truncation_detail=list(SCAN_TRUNCATIONS))

    gpu_end = log_gpu_state("end")
    progress("gate1", 6, TOTAL_STAGES, "verdict")

    log("=== GATE 1 VERDICT ===")
    log("VERDICT %s" % verdict["verdict"])
    if verdict["status"] == "not-run":
        log("  This not-run IS the Gate 1 v1 result: "
            "a prerequisite is missing, recorded "
            "with evidence. No download, install, "
            "file modification, ini write, or launch "
            "was attempted. A follow-up item decides "
            "installation based on this inventory.")
        log("  Searched locations:")
        for s in searched:
            log("    - %s" % s)
    elif verdict["status"] == "prerequisites-present":
        log("  All prerequisites are present (paths "
            "in the verdict above). Per Gate 1 v1 "
            "scope this run STOPS BEFORE MUTATION: "
            "no game was launched, no file was "
            "modified, and no OptiScaler.ini was "
            "written or edited. Next step (a "
            "follow-up item): set %s=%s and the "
            "watermark in the chosen game's "
            "OptiScaler.ini, launch that game, and "
            "read the watermark tier."
            % (TARGET_FORCE_ENABLE_KEY,
               TARGET_FORCE_ENABLE_VALUE))
    summary = {
        "item": "4b-stage2-gate1",
        "version": "v1-read-only-inventory",
        "status": verdict["status"],
        "verdict": verdict["verdict"],
        "missing": verdict.get("missing", []),
        "suitable_games": verdict.get(
            "suitable_games", []),
        "optiscaler_present": verdict.get(
            "optiscaler_present", False),
        "target_dlls": verdict.get("target_dlls", []),
        "target_dll_int8_identity": verdict.get(
            "target_dll_int8_identity"),
        "scan_truncated": verdict.get(
            "scan_truncated", bool(SCAN_TRUNCATIONS)),
        "truncation_detail": verdict.get(
            "truncation_detail",
            list(SCAN_TRUNCATIONS)),
        "colocated_roots": verdict.get(
            "colocated_roots",
            findings.get("colocated_roots", [])),
        "ini_reports": ini_reports,
        "games": [{"source": g.get("source"),
                   "name": g.get("name"),
                   "path": str(g.get("path")),
                   "exists": g.get("exists"),
                   "exes": g.get("exes", []),
                   "classification": g.get(
                       "classification"),
                   "fsr_evidence": g.get(
                       "fsr_evidence", []),
                   "optiscaler_files": g.get(
                       "optiscaler_files", []),
                   "scan_truncated": g.get(
                       "scan_truncated", False),
                   "target_dlls": g.get(
                       "target_dlls", [])}
                  for g in games],
        "findings": findings,
        "searched_locations": searched,
        "gpu_devices": gpu_devices,
        "gpu_5700_evidence": gpu_verdicts.get(
            "5700", []),
        "gpu_9070_evidence": gpu_verdicts.get(
            "9070", []),
        "gpu_5700_quarantined": gpu_verdicts.get(
            "5700_quarantined", []),
        "gpu_9070_quarantined": gpu_verdicts.get(
            "9070_quarantined", []),
        "gpu_state_start": gpu_start,
        "gpu_state_end": gpu_end,
        "elapsed_s": round(elapsed(), 1),
        "mutations": "none (read-only inventory)"}
    emit_result(summary)
    log("=== FSR GATE 1 INVENTORY DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
