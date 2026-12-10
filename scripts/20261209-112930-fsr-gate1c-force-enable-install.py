# fsr-gate1c-force-enable-install.py
#
# Joe Link job: FSR GATE 1c -- FORCE-ENABLE INSTALL TEST
# for the RX 5700 XT (gfx1010, RDNA1) rolling queue,
# item 4b Stage 2 Gate 1c, version 1.
#
# Evidence base: Gate 1b (job 20261209-110840,
# verdict STAGED). The OptiScaler v0.9.5 archive was
# verified there (70,418,897 bytes, SHA-256
# 77e3ed76bed04e1fb32bacb5a72799ff172f3da22ed5231c0
# cf3e84fe6761662) and extracted to:
#   D:\YourProject\gpu-driver-research\windows\
#   optiscaler\staging\extracted\
#   Optiscaler_0.9.5-final.20261116-77e3ed76bed0
# (23 files, inventory complete), including
# OptiScaler.dll (26,052,912 bytes), OptiScaler.ini
# (already containing 'Fsr4ForceEnableInt8=auto'),
# and amd_fidelityfx_upscaler_dx12.dll
# (57,664,272 bytes).
#
# HOST DECISION (Joe's call under Cory's Dec 9, 2026
# autopilot grant, logged in this script's output):
# the host is 3DMark (Steam). Gate 1 v1 classified
# 3DMark a suitable candidate on real FSR evidence
# (bin/x64/LICENSES/fidelityfx_spd.txt). AION 2 is
# NEVER touched by this script even though it has
# the target DLL in-tree: it is a live online game
# and the anti-cheat / account risk is not ours to
# take. No other host is attempted.
#
# THIS SCRIPT DOES, AND ONLY DOES:
#   INSTALL MODE (default):
#     1. Re-verify the staged extract (archive size
#        + SHA-256 on disk, and the extract
#        inventory: OptiScaler.dll, OptiScaler.ini
#        and amd_fidelityfx_upscaler_dx12.dll present
#        with the Gate 1b sizes). Fail closed on any
#        mismatch. NEVER re-downloads anything.
#     2. Locate 3DMark's install folder from Steam
#        libraryfolders data / bounded known paths
#        (fail closed 'not-run: host not found',
#        with the searched locations, if absent) and
#        identify its exe folder (bin/x64 per Gate 1
#        evidence -- verified at runtime, never
#        assumed).
#     3. REVERSIBLE INSTALL: before copying anything,
#        write a backup manifest (JSON in the job
#        run folder, a copy beside the install, and
#        a copy in the backup folder itself, so a
#        later separate --restore job can find it)
#        listing every target file that already
#        exists with its size + SHA-256, backed up
#        into a backup folder under the staging tree.
#        A pre-existing game file is NEVER deleted or
#        overwritten without a byte-copy backup
#        first; if a backup copy fails, the run
#        aborts before any install write. Then copy
#        the OptiScaler install set (per the install
#        notes found in the extracted tree, logged)
#        into the exe folder, and set
#        Fsr4ForceEnableInt8=true in the INSTALLED
#        copy of OptiScaler.ini only (the staged
#        master is never edited; the rest of the ini
#        is preserved byte-for-byte apart from that
#        one line; an unparseable ini fails closed
#        rather than being mangled).
#     4. BOUNDED LAUNCH ATTEMPT: only if a verifiable
#        non-interactive route exists on disk (a
#        3DMark command-line executable AND a
#        benchmark definition file). Otherwise the
#        launch is recorded as 'not-run: no verifiable
#        non-interactive route' -- an honest partial
#        verdict, with the install itself as the
#        deliverable. After any launch, collect
#        OptiScaler's log file if one appears in the
#        exe folder and quote the lines mentioning
#        FSR4 / INT8 / upscaler / device.
#   RESTORE MODE (--restore [--manifest <path>]):
#     Restore every backed-up file and remove every
#     installed file per the backup manifest,
#     verifying hashes after restore.
#
# Hard non-actions (by design):
#   - NEVER touches AION 2 or any live online game.
#   - NEVER kills a process. A launch, if one
#     happens, is timeout-bounded; the only process
#     that can ever be ended is this script's own
#     child, and only via subprocess timeout
#     semantics.
#   - NEVER downloads anything; no network beyond
#     the loopback LM Studio gate read.
#   - LM Studio / Unsloth state is never touched
#     (the loopback LM gate only READS the LM
#     Studio model list, and the run aborts if a
#     model is loaded or the state is indeterminate).
#   - Writes ONLY to: the 3DMark exe folder (install
#     mode, per manifest; restore mode, per
#     manifest), the backup folder under the staging
#     tree, and the job run folder (the process
#     working directory: manifest + run notes there).
#
# DEVICE LIMITATION (stated in every verdict): the
# 5700 XT (gfx1010) is the card this test TARGETS,
# verified present by name + arch on this PC, but
# which GPU 3DMark actually renders on is NOT
# controllable by this script. If the launch route
# lets the rendering device be selected / verified
# by name, the script does so; otherwise the
# limitation is recorded plainly and any launch
# evidence is never claimed as 5700 XT evidence.
#
# House rules: stdlib only; PROGRESS lines
# throughout (label/done/total/value); environment
# header; GPU clock/power logged at start and end,
# reported in-band as unavailable if no route yields
# data; device verification BY NAME / arch (indexes
# never assumed); LM Studio gate fail-closed exactly
# as in the fixed Gate 1 / mtp-sidecar-bench.py
# version (clear ONLY on a well-formed 200 listing
# no loaded model, or a definitive connection-
# refused on 127.0.0.1:1298; loaded or indeterminate
# aborts cleanly); argv-form subprocess only; stdin
# DEVNULL for every child; every child timeout
# bounded; soft overall deadline 2400 s (well under
# the 7200 s Joe Link agent hard cap); crash guard
# emitting a blocked RESULT_JSON. ASCII only.
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

LM_BASE = "http://127.0.0.1:1298"
SOFT_DEADLINE_S = 2400
CHILD_TIMEOUT = 60
VENV_TIMEOUT = 120
SMI_TIMEOUT = 60
LAUNCH_TIMEOUT = 600
TOTAL_STAGES = 8
RESTORE_STAGES = 5
START = time.time()
# GPU start state, stored at module level once stage
# 2 samples it so the crash guard in main() can
# report it instead of a hardcoded None.
GPU_STATE_START = None

TARGET_FORCE_ENABLE_KEY = "Fsr4ForceEnableInt8"
TARGET_DLL_NAME = "amd_fidelityfx_upscaler_dx12.dll"
OPTISCALER_INI_NAME = "OptiScaler.ini"
OPTISCALER_DLL_NAME = "OptiScaler.dll"
OPTISCALER_DLL_NAMES = ("optiscaler.dll",
                        "optiscaler.asi")
# Standing caveat, carried VERBATIM in every verdict
# string and in RESULT_JSON: a DLL filename alone
# cannot prove the INT8 build vs FP8 build.
TARGET_DLL_INT8_CAVEAT = (
    "a DLL filename alone cannot prove the INT8 "
    "build vs FP8 build")
TARGET_DLL_INT8_IDENTITY = (
    "unverified -- filename cannot prove INT8 vs "
    "FP8 build")
# Standing device limitation, carried in every
# verdict string and in RESULT_JSON.
DEVICE_LIMITATION = (
    "which GPU 3DMark renders on is NOT "
    "controllable by this script; the RX 5700 XT "
    "(gfx1010) is the verified target card present "
    "on this PC, but launch/render evidence is not "
    "claimed as 5700 XT evidence unless the launch "
    "route verifies the rendering device by name")

# ---- Gate 1b staged evidence (fail-closed pins) ----
EXPECTED_ARCHIVE_NAME = "Optiscaler_0.9.5-final.20261116.7z"
EXPECTED_ARCHIVE_SIZE = 70418897
EXPECTED_ARCHIVE_SHA256 = (
    "77e3ed76bed04e1fb32bacb5a72799ff172f3da22ed5231"
    "c0cf3e84fe6761662")
EXPECTED_EXTRACT_DIRNAME = (
    "Optiscaler_0.9.5-final.20261116-77e3ed76bed0")
EXPECTED_EXTRACT_FILE_COUNT = 23
EXPECTED_OPTISCALER_DLL_SIZE = 26052912
EXPECTED_TARGET_DLL_SIZE = 57664272

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
STAGING_DIR = (BASE / "optiscaler" / "staging")
ARCHIVE_PATH = STAGING_DIR / EXPECTED_ARCHIVE_NAME
EXTRACT_DIR = (STAGING_DIR / "extracted"
               / EXPECTED_EXTRACT_DIRNAME)
BACKUP_ROOT = STAGING_DIR / "gate1c-backups"
MANIFEST_NAME = "gate1c-backup-manifest.json"
# The job run folder: Joe Link runs the script with
# the job's run folder as its working directory;
# the manifest copy and run bookkeeping go there.
RUN_DIR = Path.cwd()

CANDIDATE_VENVS = [
    BASE / "venv-rocm10",
    BASE / "gfx1010-test" / "venv-gfx1010",
    BASE / "igpu-test" / "venv-igpu",
]
LEM_BUILD = Path(r"D:\YourProject\moe-arm2\lemonade-b1392\build")
LEM_EXES = [LEM_BUILD / "llama-cli.exe",
            LEM_BUILD / "llama-speculative.exe"]

# ---- 3DMark host location (bounded) ----
HOST_NAME = "3DMark"
HOST_STEAM_APP_FOLDER = "3DMark"
# Trees this script must NEVER touch, by name: a
# located path containing any of these components
# fails closed even if Steam data pointed there.
FORBIDDEN_PATH_PARTS = ("aion2", "aion 2")
STEAM_ROOT_CANDIDATES = [
    r"C:\Program Files (x86)\Steam",
    r"C:\Program Files\Steam",
    r"D:\Steam",
    r"D:\SteamLibrary",
    r"E:\Steam",
    r"E:\SteamLibrary",
]
# Direct bounded guesses for the app folder, used in
# addition to (never instead of) libraryfolders data.
HOST_FOLDER_GUESSES = [
    r"C:\Program Files (x86)\Steam\steamapps\common\3DMark",
    r"C:\Program Files\Steam\steamapps\common\3DMark",
    r"C:\Program Files\UL\3DMark",
    r"C:\Program Files (x86)\UL\3DMark",
]
EXE_SUBFOLDER_CANDIDATES = ("bin/x64", "bin", ".")
MAX_TEXT_BYTES = 262144
MAX_LOG_BYTES = 1048576
# Proxy DLL names OptiScaler's install method is
# documented to use for the renamed OptiScaler.dll.
# dxgi.dll is the default; if install notes found in
# the extract name a proxy set that excludes dxgi,
# the run fails closed rather than guessing.
PROXY_NAME_DEFAULT = "dxgi.dll"
PROXY_NAMES_KNOWN = ("dxgi.dll", "version.dll",
                     "winmm.dll", "dbghelp.dll",
                     "d3d12.dll", "winhttp.dll",
                     "wininet.dll", "optiscaler.asi")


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


def sha256_of_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(262144)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def safe_sha256(path):
    try:
        return sha256_of_file(path)
    except Exception:
        return None


# ---------------- subprocess helper ----------------

def run_capture(exe, args, timeout_s, cwd=None):
    """argv-form only; stdin DEVNULL; bounded timeout.
    Kills only that child on timeout (subprocess.run
    semantics); nothing else is ever touched."""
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
# Copied from fsr-gate1b-prereq-stage.py, which
# carries mtp-sidecar-bench.py's fixed version.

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
                          CHILD_TIMEOUT)
    body = (out or "").strip()
    if rc is None or not body or body.startswith("ERROR"):
        return [], ("unavailable (rc=%s): %s"
                    % (rc, body[:200] if body
                       else "no output"))
    return [ln.rstrip() for ln in body.splitlines()
            if ln.strip()], "ok"


def torch_versions_in_process():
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


def print_env_header(mode):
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
    log("  mode: %s" % mode)
    log("  run dir (job run folder): %s" % RUN_DIR)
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
    log("  host decision (Joe, under Cory's Dec 9 "
        "autopilot): host = 3DMark (Steam), chosen on "
        "Gate 1's real FSR evidence "
        "(bin/x64/LICENSES/fidelityfx_spd.txt). AION 2 "
        "and every live online game are NEVER touched "
        "(anti-cheat / account risk).")
    log("  device limitation: %s" % DEVICE_LIMITATION)
    log("  staging dir: %s" % STAGING_DIR)
    log("  staged extract (Gate 1b): %s" % EXTRACT_DIR)
    return {"registry_adapters": adapters,
            "cim_lines": cim_lines}


# ---------------- GPU clock / power ----------------

def find_smi_exes():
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
# Same evidence routes as Gate 1b; indexes never
# assumed.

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
    """Merged read-only routes. A card counts as
    present ONLY via a trusted name match: name match
    with the expected arch, or with no arch reported.
    A name match with a CONFLICTING arch is excluded
    and quarantined (Gate 1 defect fix 1)."""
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
            break
        devices.extend(probe_venv_devices(venv))
    for exe in LEM_EXES:
        if deadline_hit():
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


# ---------------- bounded text read ----------------

def read_text_bounded(path, max_bytes=MAX_TEXT_BYTES):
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


def read_bytes_bounded(path, max_bytes=MAX_TEXT_BYTES):
    try:
        size = Path(path).stat().st_size
    except Exception:
        return None
    if size > max_bytes:
        return None
    try:
        return Path(path).read_bytes()
    except Exception:
        return None


# ---------------- stage: verify staged extract ----------------

def verify_staged_extract():
    """Re-verify the Gate 1b staging. Returns a dict
    of evidence; 'error' is None only when every pin
    matches: archive present with the exact size and
    SHA-256, extract dir present with the Gate 1b
    file count, and OptiScaler.dll / OptiScaler.ini /
    the target upscaler DLL present with the Gate 1b
    sizes (ini: presence + its force-enable line as
    staged). Never re-downloads; never writes."""
    out = {"error": None, "archive_size": None,
           "archive_sha256": None, "file_count": None,
           "optiscaler_dll": None, "target_dll": None,
           "ini_path": None, "ini_force_line": None,
           "install_notes": []}
    if not ARCHIVE_PATH.is_file():
        out["error"] = ("staged archive missing: %s "
                        "(never re-downloaded)"
                        % ARCHIVE_PATH)
        return out
    out["archive_size"] = file_size_or_none(ARCHIVE_PATH)
    if out["archive_size"] != EXPECTED_ARCHIVE_SIZE:
        out["error"] = ("staged archive size %s != "
                        "Gate 1b size %d; failing closed"
                        % (out["archive_size"],
                           EXPECTED_ARCHIVE_SIZE))
        return out
    out["archive_sha256"] = safe_sha256(ARCHIVE_PATH)
    if out["archive_sha256"] != EXPECTED_ARCHIVE_SHA256:
        out["error"] = ("staged archive SHA-256 %s != "
                        "Gate 1b SHA-256 %s; failing "
                        "closed"
                        % (out["archive_sha256"],
                           EXPECTED_ARCHIVE_SHA256))
        return out
    log("  archive verified: %s (%d bytes, SHA-256 "
        "match)" % (ARCHIVE_PATH, out["archive_size"]))
    if not EXTRACT_DIR.is_dir():
        out["error"] = ("staged extract dir missing: %s"
                        % EXTRACT_DIR)
        return out
    count = 0
    notes = []
    for dirpath, dirnames, filenames in os.walk(EXTRACT_DIR):
        dirnames.sort()
        for fn in sorted(filenames):
            count += 1
            low = fn.lower()
            if low.startswith("readme") \
                    or low in ("install.txt",
                               "installation.txt",
                               "how to install.txt") \
                    or (low.endswith(".md")
                        and ("install" in low
                             or "readme" in low)):
                notes.append(str(Path(dirpath) / fn))
    out["file_count"] = count
    out["install_notes"] = notes
    if count != EXPECTED_EXTRACT_FILE_COUNT:
        out["error"] = ("extract file count %d != "
                        "Gate 1b inventory count %d; "
                        "failing closed"
                        % (count,
                           EXPECTED_EXTRACT_FILE_COUNT))
        return out
    dll = EXTRACT_DIR / OPTISCALER_DLL_NAME
    out["optiscaler_dll"] = {"path": str(dll),
                             "size": file_size_or_none(dll)}
    if out["optiscaler_dll"]["size"] \
            != EXPECTED_OPTISCALER_DLL_SIZE:
        out["error"] = ("OptiScaler.dll size %s != "
                        "Gate 1b size %d; failing closed"
                        % (out["optiscaler_dll"]["size"],
                           EXPECTED_OPTISCALER_DLL_SIZE))
        return out
    tgt = EXTRACT_DIR / TARGET_DLL_NAME
    out["target_dll"] = {"path": str(tgt),
                         "size": file_size_or_none(tgt)}
    if out["target_dll"]["size"] != EXPECTED_TARGET_DLL_SIZE:
        out["error"] = ("%s size %s != Gate 1b size %d; "
                        "failing closed"
                        % (TARGET_DLL_NAME,
                           out["target_dll"]["size"],
                           EXPECTED_TARGET_DLL_SIZE))
        return out
    ini = EXTRACT_DIR / OPTISCALER_INI_NAME
    if not ini.is_file():
        out["error"] = ("OptiScaler.ini missing from "
                        "the staged extract: %s" % ini)
        return out
    out["ini_path"] = str(ini)
    text = read_text_bounded(ini)
    if text is None:
        out["error"] = ("OptiScaler.ini in the staged "
                        "extract is unreadable / over "
                        "the read cap; failing closed")
        return out
    # C1 fix: only ACTIVE (non-comment) lines whose
    # key is exactly the target key count, and the
    # single active line must be exactly
    # 'Fsr4ForceEnableInt8=auto' (the Gate 1b ground
    # truth). A commented line, an =true / =false
    # line, or any other value fails closed; a line
    # that merely CONTAINS the key as a substring
    # never counts.
    staged_key_re = re.compile(
        r"^%s\s*=" % re.escape(TARGET_FORCE_ENABLE_KEY),
        re.IGNORECASE)
    active_force_lines = []
    for ln in text.splitlines():
        stripped = ln.strip()
        if stripped.startswith((";", "#")):
            continue
        if staged_key_re.match(stripped):
            active_force_lines.append(stripped)
    if active_force_lines:
        out["ini_force_line"] = active_force_lines[0]
    expected_staged_line = "%s=auto" % (
        TARGET_FORCE_ENABLE_KEY)
    if active_force_lines != [expected_staged_line]:
        out["error"] = ("staged OptiScaler.ini active "
                        "%s line(s) %s are not exactly "
                        "the single line %r recorded "
                        "by Gate 1b; failing closed"
                        % (TARGET_FORCE_ENABLE_KEY,
                           active_force_lines or "none",
                           expected_staged_line))
        return out
    log("  extract verified: %d files; %s = %d bytes; "
        "%s = %d bytes; ini force line as staged: %r"
        % (count, OPTISCALER_DLL_NAME,
           out["optiscaler_dll"]["size"], TARGET_DLL_NAME,
           out["target_dll"]["size"],
           out["ini_force_line"]))
    log("  NOTE: %s. The staged DLL's INT8 identity "
        "stays unverified until a version/source "
        "check is done." % TARGET_DLL_INT8_CAVEAT)
    return out


def read_install_notes(notes_paths):
    """Read the extract's own install documentation
    (readme / install notes), log the lines that
    describe the install method, and return
    (excerpts, proxy_names_mentioned). The install
    set is decided from this evidence plus the
    standing OptiScaler method; nothing is guessed
    silently -- every decision is logged."""
    excerpts = []
    mentioned = set()
    keywords = ("install", "copy", "rename", "dxgi",
                "version.dll", "winmm", "folder",
                "directory", "proxy", "dll")
    for p in notes_paths:
        text = read_text_bounded(p)
        if text is None:
            excerpts.append({"file": p, "lines": [],
                             "note": "unreadable / over cap"})
            continue
        lines = []
        for ln in text.splitlines():
            low = ln.lower()
            for name in PROXY_NAMES_KNOWN:
                if name in low:
                    mentioned.add(name)
            if any(k in low for k in keywords) \
                    and ln.strip():
                lines.append(ln.strip()[:300])
        excerpts.append({"file": p,
                         "lines": lines[:60]})
        log("  install notes: %s (%d relevant line(s))"
            % (p, len(lines)))
        for ln in lines[:60]:
            log("    notes> %s" % ln)
    if not notes_paths:
        log("  install notes: NONE found in the "
            "extracted tree (no readme / install file "
            "matched); the standing OptiScaler method "
            "applies and is logged as such")
    log("  proxy DLL names mentioned in notes: %s"
        % (sorted(mentioned) or "none"))
    return excerpts, mentioned


def plan_install_set(proxy_mentioned):
    """Build the install map: a list of
    {source (path in extract), rel_target (path
    relative to the exe folder)}.

    Standing OptiScaler install method (what the
    extracted tree ships for): copy the extracted
    files into the game's exe folder, with
    OptiScaler.dll RENAMED to a proxy DLL name
    (default dxgi.dll) so the game loads it; the
    FidelityFX / support DLLs keep their own names,
    and OptiScaler.ini sits beside them. If the
    extract's own notes name a proxy set that
    excludes dxgi.dll, this fails closed instead of
    guessing a different name.
    Returns (install_map, error)."""
    if proxy_mentioned \
            and PROXY_NAME_DEFAULT not in proxy_mentioned \
            and any(n in proxy_mentioned
                    for n in PROXY_NAMES_KNOWN):
        return None, (
            "install notes name proxy DLL(s) %s but "
            "not the default %s; failing closed rather "
            "than guessing a proxy name"
            % (sorted(proxy_mentioned),
               PROXY_NAME_DEFAULT))
    install_map = []
    for entry in sorted(EXTRACT_DIR.iterdir()):
        if entry.is_dir():
            # Subfolders (e.g. D3D12_Optiscaler) are
            # copied with their relative structure.
            for sub in sorted(entry.rglob("*")):
                if sub.is_file():
                    rel = sub.relative_to(EXTRACT_DIR)
                    install_map.append(
                        {"source": str(sub),
                         "rel_target": str(rel)})
            continue
        if not entry.is_file():
            continue
        low = entry.name.lower()
        if low == OPTISCALER_DLL_NAME.lower():
            install_map.append(
                {"source": str(entry),
                 "rel_target": PROXY_NAME_DEFAULT})
        elif low.endswith((".dll", ".ini", ".asi")):
            install_map.append(
                {"source": str(entry),
                 "rel_target": entry.name})
        else:
            log("  install set: skipping non-DLL/ini "
                "extract file %s (documentation / "
                "archive residue, not part of the "
                "install method)" % entry.name)
    names = [m["rel_target"] for m in install_map]
    if PROXY_NAME_DEFAULT not in names:
        return None, ("install map has no %s proxy "
                      "entry; failing closed"
                      % PROXY_NAME_DEFAULT)
    if OPTISCALER_INI_NAME not in names:
        return None, ("install map has no %s entry; "
                      "failing closed" % OPTISCALER_INI_NAME)
    if TARGET_DLL_NAME not in names:
        return None, ("install map has no %s entry; "
                      "failing closed" % TARGET_DLL_NAME)
    log("  install map (%d file(s)): %s"
        % (len(install_map), names))
    return install_map, None


# ---------------- stage: locate the host ----------------

def parse_libraryfolders(vdf_path):
    """Extract Steam library root paths from a
    libraryfolders.vdf (old and new formats both
    carry quoted "path" values). Bounded read."""
    text = read_text_bounded(vdf_path)
    if text is None:
        return []
    libs = []
    for m in re.finditer(r'"path"\s*"([^"]+)"', text):
        p = m.group(1).replace("\\\\", "\\")
        if p not in libs:
            libs.append(p)
    return libs


def locate_host():
    """Locate 3DMark's install folder AND prove it
    is really 3DMark (S1 fix). Sources, in strict
    rank order: (1) Steam libraryfolders.vdf-derived
    paths under each known Steam root, then the
    Steam-root app folders; (2) ONLY after every
    Steam-derived candidate, the bounded folder
    guesses (HOST_FOLDER_GUESSES) -- guesses never
    outrank or pool equal-rank with Steam data, and
    a guess may be used only if it carries the same
    positive identity evidence as any other
    candidate.

    Positive 3DMark identity evidence (at least one
    is REQUIRED; mere existence of the folder is
    never enough):
      - bin/x64/LICENSES/fidelityfx_spd.txt present
        under the candidate (Gate 1's FSR evidence),
        or
      - an .exe whose name contains '3dmark' in the
        chosen exe folder.
    The exe folder is verified at runtime (Gate 1
    said bin/x64; never assumed): it must exist and
    contain at least one .exe, and -- unless the
    fidelityfx_spd.txt evidence is present -- the
    chosen folder's exes must name 3DMark.

    Returns (host_root, exe_folder, searched, error):
    error is None only when a candidate carried
    positive identity evidence AND a verified exe
    folder. If folders existed but none carried
    identity evidence, the error is the fail-closed
    'not-run: host identity unverified' with the
    searched locations and the evidence recorded in
    the log / searched list. A path naming a
    forbidden tree (AION 2) is rejected outright."""
    searched = []
    steam_candidates = []
    guess_candidates = []

    def add_candidate(bucket, p, why):
        searched.append("%s (%s)" % (p, why))
        if p not in [c for c, _ in bucket]:
            bucket.append((p, why))

    for root in STEAM_ROOT_CANDIDATES:
        vdf = Path(root) / "steamapps" / "libraryfolders.vdf"
        searched.append("%s (libraryfolders)" % vdf)
        if vdf.is_file():
            for lib in parse_libraryfolders(vdf):
                add_candidate(
                    steam_candidates,
                    str(Path(lib) / "steamapps" / "common"
                        / HOST_STEAM_APP_FOLDER),
                    "libraryfolders: %s" % lib)
        add_candidate(
            steam_candidates,
            str(Path(root) / "steamapps" / "common"
                / HOST_STEAM_APP_FOLDER),
            "steam root guess")
    for g in HOST_FOLDER_GUESSES:
        add_candidate(guess_candidates, g,
                      "bounded known path (lowest rank; "
                      "identity evidence required)")
    # Rank order is load-bearing: every Steam-derived
    # candidate is tried before any guess.
    candidates = steam_candidates + guess_candidates

    def evaluate_candidate(host_root):
        """Scan one existing candidate folder. Returns
        (exe_folder, evidence) where evidence records
        the exe folders seen, the fidelityfx_spd.txt
        presence, any '3dmark'-named exe, and whether
        positive identity evidence was found."""
        evidence = {"exe_folders": {},
                    "fidelityfx_spd_txt": False,
                    "3dmark_exe": None,
                    "identity_verified": False}
        spd = (host_root / "bin" / "x64" / "LICENSES"
               / "fidelityfx_spd.txt")
        evidence["fidelityfx_spd_txt"] = spd.is_file()
        log("  Gate 1 FSR evidence file %s present: %s"
            % (spd, evidence["fidelityfx_spd_txt"]))
        first_any = None
        first_named = None
        for sub in EXE_SUBFOLDER_CANDIDATES:
            folder = host_root if sub == "." \
                else host_root / Path(sub)
            exes = []
            if folder.is_dir():
                try:
                    exes = sorted(
                        e.name for e in folder.iterdir()
                        if e.is_file()
                        and e.name.lower().endswith(".exe"))
                except Exception as e:
                    log("  exe scan failed for %s: %r"
                        % (folder, e))
            evidence["exe_folders"][sub] = exes
            log("  exe folder candidate %s: exe(s)=%s"
                % (folder, exes or "none"))
            if exes and first_any is None:
                first_any = folder
            named = [e for e in exes
                     if "3dmark" in e.lower()]
            if named and first_named is None:
                first_named = folder
                evidence["3dmark_exe"] = named[0]
        # Chosen exe folder: a folder whose exes name
        # 3DMark always qualifies; a folder with any
        # .exe qualifies ONLY alongside the
        # fidelityfx_spd.txt identity evidence.
        if first_named is not None:
            exe_folder = first_named
        elif evidence["fidelityfx_spd_txt"]:
            exe_folder = first_any
        else:
            exe_folder = None
        evidence["identity_verified"] = bool(
            exe_folder is not None and (
                evidence["fidelityfx_spd_txt"]
                or evidence["3dmark_exe"]))
        evidence["exe_folder"] = (str(exe_folder)
                                  if exe_folder else None)
        return exe_folder, evidence

    saw_existing_folder = False
    identity_evidence_log = []
    for cand, why in candidates:
        low = cand.lower()
        if any(part in low for part in FORBIDDEN_PATH_PARTS):
            log("  host candidate REJECTED (forbidden "
                "tree, never touched): %s" % cand)
            continue
        if not Path(cand).is_dir():
            log("  host candidate absent: %s" % cand)
            continue
        saw_existing_folder = True
        host_root = Path(cand)
        log("  host candidate exists: %s (via %s); "
            "verifying 3DMark identity evidence"
            % (cand, why))
        exe_folder, evidence = evaluate_candidate(
            host_root)
        identity_evidence_log.append(
            "%s: fidelityfx_spd_txt=%s, 3dmark_exe=%s, "
            "exe_folders=%s"
            % (cand, evidence["fidelityfx_spd_txt"],
               evidence["3dmark_exe"],
               evidence["exe_folders"]))
        searched.append(
            "identity evidence for %s: "
            "fidelityfx_spd_txt=%s, 3dmark_exe=%s, "
            "exe_folders=%s"
            % (cand, evidence["fidelityfx_spd_txt"],
               evidence["3dmark_exe"],
               evidence["exe_folders"]))
        if exe_folder is None:
            if evidence["exe_folders"] and not any(
                    evidence["exe_folders"].values()):
                log("  host candidate %s: no exe folder "
                    "with an .exe verified under it; "
                    "trying the next candidate" % cand)
            else:
                log("  host candidate %s: NO positive "
                    "3DMark identity evidence (no "
                    "fidelityfx_spd.txt, no exe naming "
                    "3DMark in a verified exe folder); "
                    "candidate rejected, trying the "
                    "next candidate" % cand)
            continue
        if not evidence["identity_verified"]:
            log("  host candidate %s: identity NOT "
                "verified; candidate rejected" % cand)
            continue
        log("  host identity VERIFIED: %s (via %s; "
            "fidelityfx_spd_txt=%s, 3dmark_exe=%s)"
            % (cand, why,
               evidence["fidelityfx_spd_txt"],
               evidence["3dmark_exe"]))
        log("  exe folder verified at runtime: %s"
            % exe_folder)
        return host_root, exe_folder, searched, None
    if saw_existing_folder:
        return None, None, searched, (
            "not-run: host identity unverified: "
            "folder(s) existed at searched locations "
            "but none carried positive 3DMark identity "
            "evidence (bin/x64/LICENSES/"
            "fidelityfx_spd.txt present, or an exe "
            "whose name contains '3dmark' in the "
            "chosen exe folder); evidence recorded: %s; "
            "searched: %s"
            % (identity_evidence_log, searched))
    return None, None, searched, (
        "host not found: no 3DMark install folder "
        "in any searched location")


# ---------------- ini edit (installed copy only) ----------------

def set_force_enable_true(ini_path):
    """Set Fsr4ForceEnableInt8=true in the INSTALLED
    OptiScaler.ini. Byte-preserving apart from that
    one line: the file is decoded as UTF-8 (strict);
    the key line (first non-comment line whose key
    matches, any value) is rewritten in place keeping
    its original line ending; every other byte is
    preserved. If the key line is absent, it is
    appended as its own line (recorded). If the file
    cannot be decoded / parsed as ini-like text
    (NUL bytes, undecodable), fail closed and change
    nothing. Returns (detail, error)."""
    raw = read_bytes_bounded(ini_path, MAX_TEXT_BYTES)
    if raw is None:
        return None, ("installed ini unreadable / over "
                      "the read cap: %s" % ini_path)
    if b"\x00" in raw:
        return None, ("installed ini contains NUL "
                      "bytes; format unparseable, "
                      "failing closed (nothing changed)")
    try:
        text = raw.decode("utf-8")
    except Exception as e:
        return None, ("installed ini is not UTF-8 "
                      "text (%r); format unparseable, "
                      "failing closed (nothing "
                      "changed)" % (e,))
    lines = text.splitlines(keepends=True)
    key_re = re.compile(
        r"^(\s*)(;|#)?\s*%s\s*=" % re.escape(
            TARGET_FORCE_ENABLE_KEY), re.IGNORECASE)
    hit = None
    for i, ln in enumerate(lines):
        m = key_re.match(ln)
        if m and not m.group(2):
            hit = i
            break
    need_write = True
    if hit is not None:
        old = lines[hit]
        ending = ""
        if old.endswith("\r\n"):
            ending = "\r\n"
        elif old.endswith("\n"):
            ending = "\n"
        new_line = "%s=true%s" % (TARGET_FORCE_ENABLE_KEY,
                                  ending)
        if old == new_line:
            # C2 fix: the already-true path does NOT
            # return success here. It falls through to
            # the SAME read-back verification below
            # (exactly one active '...=true' line), so
            # a duplicate / shadowed key line cannot
            # pass unverified.
            need_write = False
            detail = ("key already set to true in the "
                      "installed ini (no change needed; "
                      "read-back verification still "
                      "performed)")
        else:
            lines[hit] = new_line
            detail = ("key line rewritten in place: "
                      "%r -> %r (rest of the ini "
                      "preserved byte-for-byte)"
                      % (old.strip(), new_line.strip()))
    else:
        ending = "\r\n" if "\r\n" in text else "\n"
        if lines and not lines[-1].endswith(("\n", "\r")):
            lines[-1] = lines[-1] + ending
        lines.append("%s=true%s"
                     % (TARGET_FORCE_ENABLE_KEY, ending))
        detail = ("key line was ABSENT from the "
                  "installed ini; appended '%s=true' "
                  "as its own line (recorded per spec; "
                  "rest of the ini preserved "
                  "byte-for-byte)" % TARGET_FORCE_ENABLE_KEY)
    if need_write:
        new_raw = "".join(lines).encode("utf-8")
        try:
            Path(ini_path).write_bytes(new_raw)
        except Exception as e:
            return None, ("writing the installed ini "
                          "failed: %r" % (e,))
    # Read back and verify exactly one active key
    # line, with value true. This check runs on EVERY
    # path, including the already-true no-write path.
    check = read_text_bounded(ini_path)
    if check is None:
        return None, ("installed ini read-back failed "
                      "after the edit")
    active = [ln.strip() for ln in check.splitlines()
              if key_re.match(ln)
              and not key_re.match(ln).group(2)]
    if active != ["%s=true" % TARGET_FORCE_ENABLE_KEY]:
        return None, ("installed ini read-back does "
                      "not show exactly one active "
                      "'%s=true' line (found %s); the "
                      "install is NOT trusted"
                      % (TARGET_FORCE_ENABLE_KEY, active))
    return detail, None


# ---------------- backup + install ----------------

def build_and_write_manifest(install_map, exe_folder,
                             run_stamp):
    """BEFORE any install write: build the backup
    manifest, byte-copy every pre-existing target
    into the backup folder under staging, verify
    each backup's hash against its source, and write
    the manifest JSON to the job run folder AND
    beside the install (exe folder). Returns
    (manifest, manifest_paths, error). Any backup
    failure aborts before any install write."""
    backup_dir = BACKUP_ROOT / run_stamp
    try:
        backup_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        return None, [], ("cannot create backup dir "
                          "%s: %r" % (backup_dir, e))
    entries = []
    for i, m in enumerate(install_map):
        target = exe_folder / Path(m["rel_target"])
        src = Path(m["source"])
        entry = {"rel_target": m["rel_target"],
                 "target": str(target),
                 "source": m["source"],
                 "source_size": file_size_or_none(src),
                 "source_sha256": safe_sha256(src),
                 "post_install_size": None,
                 "post_install_sha256": None,
                 "existed_before": target.is_file(),
                 "before_size": None,
                 "before_sha256": None,
                 "backup_file": None}
        if entry["source_sha256"] is None:
            return None, [], ("cannot hash install "
                              "source %s; aborting "
                              "before any install write"
                              % src)
        if entry["existed_before"]:
            entry["before_size"] = file_size_or_none(target)
            entry["before_sha256"] = safe_sha256(target)
            if entry["before_sha256"] is None:
                return None, [], (
                    "cannot hash pre-existing target "
                    "%s; aborting before any install "
                    "write" % target)
            backup_file = backup_dir / (
                "%03d_%s" % (i, Path(m["rel_target"]).name))
            try:
                shutil.copyfile(str(target),
                                str(backup_file))
            except Exception as e:
                return None, [], (
                    "backup copy FAILED for %s -> %s: "
                    "%r; aborting before any install "
                    "write" % (target, backup_file, e))
            if safe_sha256(backup_file) \
                    != entry["before_sha256"] \
                    or file_size_or_none(backup_file) \
                    != entry["before_size"]:
                return None, [], (
                    "backup copy for %s does not verify "
                    "(size/SHA-256 mismatch); aborting "
                    "before any install write" % target)
            entry["backup_file"] = str(backup_file)
            log("  backed up pre-existing %s "
                "(%s bytes, sha256 %s)"
                % (target, entry["before_size"],
                   entry["before_sha256"]))
        entries.append(entry)
        progress("backup", i + 1, len(install_map),
                 m["rel_target"])
    # S3 fix: the beside-install manifest copy
    # (exe_folder / MANIFEST_NAME) is itself an
    # exe-folder write, so it is covered by the SAME
    # backup discipline as every install target: a
    # pre-existing file of that name is byte-copy
    # backed up FIRST (below, before any manifest
    # write), and the beside file is recorded as a
    # manifest entry so --restore restores / removes
    # it like any other entry. Its recorded
    # source_sha256 is the hash of the beside payload
    # actually written; that payload is the manifest
    # WITHOUT its own self-entry (a file cannot
    # contain its own hash), while the run-folder and
    # backup-folder copies carry the full entry list
    # including this entry and its hash.
    beside_target = exe_folder / MANIFEST_NAME
    beside_entry = {"rel_target": MANIFEST_NAME,
                    "target": str(beside_target),
                    "source": ("generated: backup "
                               "manifest beside copy "
                               "(payload excludes its "
                               "own self-entry)"),
                    "source_size": None,
                    "source_sha256": None,
                    "post_install_size": None,
                    "post_install_sha256": None,
                    "existed_before": beside_target.is_file(),
                    "before_size": None,
                    "before_sha256": None,
                    "backup_file": None,
                    "beside_manifest_self": True}
    if beside_entry["existed_before"]:
        beside_entry["before_size"] = file_size_or_none(
            beside_target)
        beside_entry["before_sha256"] = safe_sha256(
            beside_target)
        if beside_entry["before_sha256"] is None:
            return None, [], (
                "cannot hash pre-existing beside "
                "manifest %s; aborting before any "
                "install write" % beside_target)
        beside_backup = backup_dir / (
            "%03d_%s" % (len(install_map), MANIFEST_NAME))
        try:
            shutil.copyfile(str(beside_target),
                            str(beside_backup))
        except Exception as e:
            return None, [], (
                "backup copy FAILED for pre-existing "
                "beside manifest %s -> %s: %r; aborting "
                "before any install write"
                % (beside_target, beside_backup, e))
        if safe_sha256(beside_backup) \
                != beside_entry["before_sha256"] \
                or file_size_or_none(beside_backup) \
                != beside_entry["before_size"]:
            return None, [], (
                "backup copy for pre-existing beside "
                "manifest %s does not verify (size/"
                "SHA-256 mismatch); aborting before "
                "any install write" % beside_target)
        beside_entry["backup_file"] = str(beside_backup)
        log("  backed up pre-existing beside manifest "
            "%s (%s bytes, sha256 %s)"
            % (beside_target, beside_entry["before_size"],
               beside_entry["before_sha256"]))
    entries.append(beside_entry)
    progress("backup", len(entries), len(entries),
             MANIFEST_NAME)
    manifest = {
        "item": "4b-stage2-gate1c",
        "version": "v1-force-enable-install",
        "created_local": time.strftime(
            "%Y-%m-%d %H:%M:%S"),
        "host": HOST_NAME,
        "exe_folder": str(exe_folder),
        "extract_dir": str(EXTRACT_DIR),
        "archive_sha256": EXPECTED_ARCHIVE_SHA256,
        "backup_dir": str(backup_dir),
        "proxy_name": PROXY_NAME_DEFAULT,
        "force_enable_key": TARGET_FORCE_ENABLE_KEY,
        "force_enable_value": "true",
        "entries": entries}
    run_copy = RUN_DIR / MANIFEST_NAME
    beside_copy = exe_folder / MANIFEST_NAME
    # A third copy inside the backup folder itself:
    # --restore runs as a SEPARATE job with a
    # different run folder, so the staging backup
    # tree is the one location a later restore run
    # can always find the manifest in.
    backup_copy = backup_dir / MANIFEST_NAME
    written = [str(run_copy), str(beside_copy),
               str(backup_copy)]
    manifest["manifest_copies"] = written
    # Beside payload: the full manifest minus its own
    # self-entry; its hash becomes the self-entry's
    # source_sha256 in the run / backup copies, so
    # restore's remove-branch hash check verifies the
    # beside file exactly as installed.
    beside_manifest = json.loads(json.dumps(manifest))
    beside_manifest["entries"] = [
        e for e in beside_manifest["entries"]
        if not e.get("beside_manifest_self")]
    beside_payload = json.dumps(
        beside_manifest, indent=2).encode("utf-8")
    beside_entry["source_size"] = len(beside_payload)
    beside_entry["source_sha256"] = hashlib.sha256(
        beside_payload).hexdigest()
    full_payload = json.dumps(manifest, indent=2)
    for dest in (run_copy, backup_copy):
        try:
            dest.write_text(full_payload,
                            encoding="utf-8")
            log("  backup manifest written: %s" % dest)
        except Exception as e:
            return None, written, (
                "manifest write FAILED for %s: %r; "
                "aborting before any install write"
                % (dest, e))
    try:
        beside_copy.write_bytes(beside_payload)
        log("  backup manifest written: %s (beside "
            "copy; payload excludes its own "
            "self-entry, hash recorded in the run / "
            "backup copies)" % beside_copy)
    except Exception as e:
        return None, written, (
            "manifest write FAILED for %s: %r; "
            "aborting before any install write"
            % (beside_copy, e))
    if safe_sha256(beside_copy) \
            != beside_entry["source_sha256"]:
        return None, written, (
            "beside manifest copy %s does not verify "
            "against its recorded source hash; "
            "aborting before any install write"
            % beside_copy)
    return manifest, written, None


def refresh_manifest_after_ini_edit(manifest,
                                    exe_folder):
    """Post-stage-7 manifest refresh (Gate 1c
    restore round-trip fix). Stage 7 deliberately
    edits the INSTALLED OptiScaler.ini from the
    staged '=auto' to '=true', so its hash no longer
    matches the ini entry's source_sha256 (the
    as-copied hash). Without this refresh, restore's
    new-entry remove branch (existed_before=False)
    would ALWAYS refuse to remove the installed ini
    and report INCOMPLETE.

    This records the installed ini's post-edit
    SHA-256 + size on its entry as
    post_install_sha256 / post_install_size (the
    original source_sha256 is preserved, so restore
    accepts EITHER hash and still refuses a file
    matching neither), then rewrites ALL manifest
    copies consistently, mirroring
    build_and_write_manifest: the beside payload
    (manifest without its beside_manifest_self
    entry) is recomputed from the updated entries,
    the beside copy is rewritten with that payload,
    and the self-entry's source_size / source_sha256
    in the full (run-folder + backup-folder) copies
    are updated to the new beside-payload hash/size
    BEFORE those full copies are written.

    The existed_before=True ini path is untouched:
    such an entry restores from its byte-copy
    backup, so no post-edit hash is recorded for it
    and this is a no-op for that entry.
    Returns None on success, or an error string;
    callers MUST record any error as a problem so
    the install verdict is downgraded and never
    claims 'reversible via --restore' on a stale
    manifest."""
    ini_entry = None
    beside_entry = None
    for e in manifest.get("entries", []):
        if e.get("beside_manifest_self"):
            beside_entry = e
        elif e.get("rel_target") == OPTISCALER_INI_NAME:
            ini_entry = e
    if ini_entry is None:
        return ("manifest refresh after ini edit: "
                "no %s entry in the manifest; the "
                "installed ini cannot be recorded for "
                "restore" % OPTISCALER_INI_NAME)
    if ini_entry.get("existed_before"):
        log("  manifest refresh after ini edit: "
            "ini existed before install, so it "
            "restores from backup; no post-install "
            "hash recorded (path unchanged)")
        return None
    installed_ini = Path(exe_folder) / OPTISCALER_INI_NAME
    post_sha = safe_sha256(installed_ini)
    post_size = file_size_or_none(installed_ini)
    if post_sha is None or post_size is None:
        return ("manifest refresh after ini edit: "
                "cannot hash the installed ini %s; "
                "restore would not be able to verify "
                "it" % installed_ini)
    ini_entry["post_install_sha256"] = post_sha
    ini_entry["post_install_size"] = post_size
    log("  manifest refresh: installed ini "
        "post-edit hash recorded "
        "(post_install_sha256=%s, "
        "post_install_size=%s; as-copied "
        "source_sha256=%s preserved)"
        % (post_sha, post_size,
           ini_entry.get("source_sha256")))
    # Recompute the beside payload from the UPDATED
    # manifest (minus its self-entry), exactly as
    # build_and_write_manifest did originally.
    beside_manifest = json.loads(json.dumps(manifest))
    beside_manifest["entries"] = [
        e for e in beside_manifest["entries"]
        if not e.get("beside_manifest_self")]
    beside_payload = json.dumps(
        beside_manifest, indent=2).encode("utf-8")
    if beside_entry is not None:
        beside_entry["source_size"] = len(beside_payload)
        beside_entry["source_sha256"] = hashlib.sha256(
            beside_payload).hexdigest()
    full_payload = json.dumps(manifest, indent=2)
    backup_dir = manifest.get("backup_dir")
    run_copy = RUN_DIR / MANIFEST_NAME
    beside_copy = Path(exe_folder) / MANIFEST_NAME
    backup_copy = (Path(backup_dir) / MANIFEST_NAME
                   if backup_dir else None)
    for dest in (run_copy, backup_copy):
        if dest is None:
            return ("manifest refresh after ini "
                    "edit: manifest has no backup_dir; "
                    "the backup-folder copy cannot be "
                    "rewritten, so the manifest would "
                    "be stale")
        try:
            dest.write_text(full_payload,
                            encoding="utf-8")
            log("  manifest refreshed: %s" % dest)
        except Exception as e:
            return ("manifest refresh after ini "
                    "edit FAILED writing %s: %r; the "
                    "on-disk manifest is stale and "
                    "does not record the installed "
                    "ini's post-edit hash"
                    % (dest, e))
    try:
        beside_copy.write_bytes(beside_payload)
        log("  manifest refreshed: %s (beside copy; "
            "payload excludes its own self-entry, "
            "new hash recorded in the run / backup "
            "copies)" % beside_copy)
    except Exception as e:
        return ("manifest refresh after ini edit "
                "FAILED writing beside copy %s: %r; "
                "the on-disk manifest is stale and "
                "does not record the installed ini's "
                "post-edit hash" % (beside_copy, e))
    if beside_entry is not None \
            and safe_sha256(beside_copy) \
            != beside_entry["source_sha256"]:
        return ("manifest refresh after ini edit: "
                "beside copy %s does not verify "
                "against its updated recorded source "
                "hash" % beside_copy)
    return None


def perform_install(install_map, exe_folder, manifest):
    """Copy the install set into the exe folder,
    verifying each installed file's hash against its
    source. Returns (installed_entries, error). On a
    mid-install failure the manifest + backups are
    already in place, so --restore can unwind; the
    error says exactly how far it got."""
    installed = []
    for i, m in enumerate(install_map):
        src = Path(m["source"])
        target = exe_folder / Path(m["rel_target"])
        try:
            target.parent.mkdir(parents=True,
                                exist_ok=True)
            shutil.copyfile(str(src), str(target))
        except Exception as e:
            return installed, (
                "install copy FAILED at %s -> %s: %r "
                "(installed so far: %d of %d; manifest "
                "+ backups are in place, --restore can "
                "unwind)"
                % (src, target, e, len(installed),
                   len(install_map)))
        got = safe_sha256(target)
        want = None
        for e2 in manifest["entries"]:
            if e2["rel_target"] == m["rel_target"]:
                want = e2["source_sha256"]
        if got != want:
            return installed, (
                "installed file %s does not verify "
                "(sha256 %s != source %s); --restore "
                "can unwind" % (target, got, want))
        installed.append({"rel_target": m["rel_target"],
                          "target": str(target),
                          "size": file_size_or_none(target),
                          "sha256": got})
        progress("install", i + 1, len(install_map),
                 m["rel_target"])
        log("  installed: %s (%s bytes, sha256 "
            "verified)" % (target,
                            file_size_or_none(target)))
    return installed, None


# ---------------- bounded launch attempt ----------------

def find_launch_route(host_root, exe_folder):
    """A verifiable non-interactive route exists ONLY
    if files on disk prove it: a command-line
    executable (name contains 'cmd' or 'commandline',
    or the main exe alongside a documented CLI) AND a
    benchmark definition file. Pure filename
    evidence, all logged. Returns
    (route_dict_or_None, evidence)."""
    evidence = {"cmd_exes": [], "definition_files": [],
                "cli_doc_lines": []}
    search_roots = [host_root, exe_folder]
    def_exts = (".3dmarkdef", ".3dmark-def", ".def")
    seen = set()
    for root in search_roots:
        if not root or not Path(root).is_dir():
            continue
        try:
            entries = sorted(Path(root).rglob("*"))
        except Exception as e:
            log("  launch-route scan failed under %s: "
                "%r" % (root, e))
            continue
        for p in entries:
            key = str(p).lower()
            if key in seen:
                continue
            seen.add(key)
            if not p.is_file():
                continue
            low = p.name.lower()
            if low.endswith(".exe") and (
                    "cmd" in low or "command" in low
                    or "cli" in low):
                evidence["cmd_exes"].append(str(p))
            if low.endswith(def_exts) or (
                    "definition" in low
                    and low.endswith((".xml", ".json"))):
                evidence["definition_files"].append(str(p))
            if low.endswith((".txt", ".md")) \
                    and ("readme" in low or "cli" in low
                         or "command" in low):
                text = read_text_bounded(p)
                if text:
                    for ln in text.splitlines():
                        ll = ln.lower()
                        if "--" in ln and (
                                "benchmark" in ll
                                or "definition" in ll
                                or "3dmark" in ll):
                            evidence["cli_doc_lines"].append(
                                "%s: %s" % (p, ln.strip()[:300]))
    log("  launch route evidence: cmd exe(s)=%s; "
        "definition file(s)=%s; CLI doc line(s)=%d"
        % (evidence["cmd_exes"] or "none",
           evidence["definition_files"] or "none",
           len(evidence["cli_doc_lines"])))
    if evidence["cmd_exes"] and evidence["definition_files"]:
        return {"exe": evidence["cmd_exes"][0],
                "definition":
                    evidence["definition_files"][0]}, evidence
    return None, evidence


def collect_optiscaler_log(exe_folder, since_ts):
    """After a launch, look for an OptiScaler log in
    the exe folder (name mentions optiscaler, or a
    .log created/modified since the launch) and quote
    the lines mentioning FSR4 / INT8 / upscaler /
    device. Returns (log_path, quoted_lines)."""
    candidates = []
    try:
        for p in sorted(Path(exe_folder).iterdir()):
            if not p.is_file():
                continue
            low = p.name.lower()
            if "optiscaler" in low and low.endswith(".log"):
                candidates.append(p)
            elif low.endswith(".log"):
                try:
                    if p.stat().st_mtime >= since_ts - 5:
                        candidates.append(p)
                except Exception:
                    pass
    except Exception as e:
        log("  log collection scan failed: %r" % (e,))
        return None, []
    if not candidates:
        log("  OptiScaler log: none appeared in the "
            "exe folder")
        return None, []
    path = candidates[0]
    text = read_text_bounded(path, MAX_LOG_BYTES)
    if text is None:
        log("  OptiScaler log found (%s) but "
            "unreadable / over cap" % path)
        return str(path), []
    quoted = []
    for ln in text.splitlines():
        ll = ln.lower()
        if any(k in ll for k in ("fsr4", "fsr 4",
                                 "int8", "upscaler",
                                 "device")):
            quoted.append(ln.strip()[:400])
    log("  OptiScaler log: %s (%d relevant line(s))"
        % (path, len(quoted)))
    for ln in quoted[:40]:
        log("    log> %s" % ln)
    return str(path), quoted


def attempt_launch(host_root, exe_folder):
    """Bounded launch attempt. Returns a dict:
    {attempted, route, rc, output_tail, log_path,
     log_lines, reason}. Never kills anything: the
    child runs under subprocess.run timeout semantics
    only."""
    out = {"attempted": False, "route": None,
           "rc": None, "output_tail": [],
           "log_path": None, "log_lines": [],
           "reason": None}
    route, evidence = find_launch_route(host_root,
                                        exe_folder)
    out["route_evidence"] = evidence
    if route is None:
        out["reason"] = ("no verifiable "
                         "non-interactive route: no "
                         "command-line executable + "
                         "benchmark definition pair "
                         "found on disk")
        log("  launch not-run: %s" % out["reason"])
        return out
    if deadline_hit():
        out["reason"] = ("soft deadline reached before "
                         "the launch could start")
        log("  launch not-run: %s" % out["reason"])
        return out
    out["route"] = route
    out["attempted"] = True
    log("  launch route (verified from files on "
        "disk): %s with definition %s (timeout %ds)"
        % (route["exe"], route["definition"],
           LAUNCH_TIMEOUT))
    log("  NOTE: %s" % DEVICE_LIMITATION)
    since = time.time()
    rc, output = run_capture(
        route["exe"], [route["definition"]],
        LAUNCH_TIMEOUT, cwd=exe_folder)
    out["rc"] = rc
    out["output_tail"] = [ln.rstrip() for ln in
                          (output or "").splitlines()[-30:]]
    for ln in out["output_tail"]:
        log("    launch> %s" % ln)
    log_path, quoted = collect_optiscaler_log(
        exe_folder, since)
    out["log_path"] = log_path
    out["log_lines"] = quoted
    return out


# ---------------- restore mode ----------------

def find_manifest(explicit):
    """Locate the backup manifest for --restore: an
    explicit --manifest path first, then the copy in
    the job run folder, then the newest manifest
    under the staging backup root. Returns
    (manifest_dict, path, error).

    C3 fix: an explicitly named manifest that does
    NOT exist fails closed with that exact error --
    it is never silently skipped in favour of a
    different install's manifest. The run-dir /
    backup-root fallbacks apply ONLY when no
    explicit path was given.

    S2 fix (manifest sanity): before a manifest
    becomes the restore write authority, its item /
    version / host fields must match THIS script's
    constants and every entry must carry the fields
    restore relies on; anything else fails closed."""
    if explicit and not Path(explicit).is_file():
        return None, str(explicit), (
            "explicitly named manifest does not "
            "exist: %s; failing closed (no fallback "
            "to a different install's manifest)"
            % explicit)
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    candidates.append(RUN_DIR / MANIFEST_NAME)
    if BACKUP_ROOT.is_dir():
        found = list(BACKUP_ROOT.rglob(MANIFEST_NAME))
        # Newest backup manifest first: with several
        # install runs banked, the latest install is
        # the one a bare --restore should unwind.
        try:
            found.sort(key=lambda p: p.stat().st_mtime,
                       reverse=True)
        except Exception:
            found.sort(reverse=True)
        for p in found:
            candidates.append(p)
    for cand in candidates:
        if cand and cand.is_file():
            try:
                data = json.loads(cand.read_text(
                    encoding="utf-8"))
            except Exception as e:
                return None, str(cand), (
                    "manifest at %s is unparseable: %r"
                    % (cand, e))
            if isinstance(data, dict) \
                    and isinstance(data.get("entries"),
                                   list) \
                    and data.get("exe_folder"):
                # Manifest sanity check (S2): the
                # manifest must be one THIS script
                # wrote, for THIS host, before it may
                # direct any restore write.
                if data.get("item") != "4b-stage2-gate1c" \
                        or data.get("version") != \
                        "v1-force-enable-install" \
                        or data.get("host") != HOST_NAME:
                    return None, str(cand), (
                        "manifest at %s fails the "
                        "sanity check (item=%r, "
                        "version=%r, host=%r; expected "
                        "item='4b-stage2-gate1c', "
                        "version='v1-force-enable-"
                        "install', host=%r); failing "
                        "closed"
                        % (cand, data.get("item"),
                           data.get("version"),
                           data.get("host"), HOST_NAME))
                for ent in data["entries"]:
                    if not isinstance(ent, dict) \
                            or not isinstance(
                                ent.get("rel_target"),
                                str) \
                            or not ent.get("rel_target") \
                            or not isinstance(
                                ent.get("existed_before"),
                                bool):
                        return None, str(cand), (
                            "manifest at %s has a "
                            "malformed entry (%r); "
                            "failing closed"
                            % (cand, ent))
                    if ent["existed_before"] and (
                            not ent.get("backup_file")
                            or not ent.get(
                                "before_sha256")):
                        return None, str(cand), (
                            "manifest at %s entry %r "
                            "claims existed_before but "
                            "lacks backup_file / "
                            "before_sha256; failing "
                            "closed"
                            % (cand,
                               ent.get("rel_target")))
                    if not ent["existed_before"] and (
                            not ent.get("source_sha256")):
                        return None, str(cand), (
                            "manifest at %s entry %r "
                            "claims a new install but "
                            "lacks source_sha256; "
                            "failing closed"
                            % (cand,
                               ent.get("rel_target")))
                    if not ent["existed_before"] \
                            and "post_install_sha256" \
                            in ent \
                            and ent[
                                "post_install_sha256"] \
                            is not None \
                            and not isinstance(
                                ent["post_install_sha256"],
                                str):
                        return None, str(cand), (
                            "manifest at %s entry %r "
                            "has a malformed "
                            "post_install_sha256; "
                            "failing closed"
                            % (cand,
                               ent.get("rel_target")))
                return data, str(cand), None
            return None, str(cand), (
                "manifest at %s lacks entries / "
                "exe_folder; failing closed" % cand)
    return None, None, (
        "no backup manifest found (searched: explicit "
        "path, job run folder %s, backup root %s)"
        % (RUN_DIR / MANIFEST_NAME, BACKUP_ROOT))


def run_restore(explicit_manifest):
    """--restore: restore every backed-up file and
    remove every installed file per the manifest,
    verifying hashes after restore. Writes ONLY to
    the manifest's exe folder (and reads the backup
    folder). The manifest files themselves are left
    in place as the audit record."""
    log("=== FSR GATE 1c RESTORE (item 4b Stage 2 "
        "Gate 1c, v1) ===")
    log("  HOST DECISION (logged): host = 3DMark "
        "(Steam); AION 2 / live online games never "
        "touched.")
    progress("gate1c-restore", 0, RESTORE_STAGES,
             "start")
    lm_status, lm_detail = lm_loaded_models()
    if lm_status != "clear":
        log("ABORT: LM Studio gate not clear (%s: "
            "%s); restore not run."
            % (lm_status, lm_detail))
        emit_result({"item": "4b-stage2-gate1c",
                     "mode": "restore",
                     "status": "blocked",
                     "verdict": ("not-run: restore "
                                 "aborted: LM Studio "
                                 "gate %s: %s [%s: %s] "
                                 "[device: %s]"
                                 % (lm_status, lm_detail,
                                    "target_dll_int8_identity",
                                    TARGET_DLL_INT8_CAVEAT,
                                    DEVICE_LIMITATION)),
                     "target_dll_int8_caveat":
                         TARGET_DLL_INT8_CAVEAT,
                     "device_limitation":
                         DEVICE_LIMITATION,
                     "gpu_state_start": None,
                     "gpu_state_end": None})
        return 0
    log("  LM Studio gate: clear")
    progress("gate1c-restore", 1, RESTORE_STAGES,
             "lm-gate-clear")
    env_info = print_env_header("restore")
    gpu_start = log_gpu_state("start")
    gpu_devices, gpu_verdicts = enumerate_gpus(env_info)
    progress("gate1c-restore", 2, RESTORE_STAGES,
             "env+devices")
    manifest, mpath, err = find_manifest(explicit_manifest)
    if err:
        gpu_end = log_gpu_state("end")
        emit_result({"item": "4b-stage2-gate1c",
                     "mode": "restore",
                     "status": "blocked",
                     "verdict": ("not-run: restore: %s "
                                 "[%s: %s] [device: %s]"
                                 % (err,
                                    "target_dll_int8_identity",
                                    TARGET_DLL_INT8_CAVEAT,
                                    DEVICE_LIMITATION)),
                     "target_dll_int8_caveat":
                         TARGET_DLL_INT8_CAVEAT,
                     "device_limitation":
                         DEVICE_LIMITATION,
                     "gpu_5700_verified": bool(
                         gpu_verdicts.get("5700")),
                     "gpu_state_start": gpu_start,
                     "gpu_state_end": gpu_end})
        return 0
    log("  manifest: %s" % mpath)
    # S2 fix: the manifest is NOT trusted verbatim.
    # Re-locate 3DMark with the SAME function install
    # uses (identity evidence required) and require
    # the manifest's exe_folder to resolve to that
    # located exe folder before any restore write.
    log("=== RESTORE: RE-LOCATE HOST (manifest is "
        "not trusted verbatim) ===")
    located_root, located_exe, rsearched, rerr = \
        locate_host()
    manifest_exe = Path(manifest["exe_folder"])
    restore_block = None
    if rerr or located_exe is None:
        restore_block = (
            "host re-location for restore failed: %s "
            "(searched: %s)" % (rerr, rsearched))
    else:
        try:
            manifest_exe_resolved = manifest_exe.resolve()
        except Exception as ex:
            manifest_exe_resolved = None
            restore_block = (
                "manifest exe folder %s cannot be "
                "resolved: %r" % (manifest_exe, ex))
        if restore_block is None:
            try:
                located_exe_resolved = located_exe.resolve()
            except Exception:
                located_exe_resolved = located_exe
            if manifest_exe_resolved \
                    != located_exe_resolved:
                restore_block = (
                    "manifest exe folder %s does NOT "
                    "resolve to the re-located 3DMark "
                    "exe folder %s; failing closed"
                    % (manifest_exe_resolved,
                       located_exe_resolved))
            else:
                log("  restore host check: manifest "
                    "exe folder resolves to the "
                    "re-located, identity-verified "
                    "3DMark exe folder %s"
                    % located_exe_resolved)
    if restore_block is None:
        low_exe = str(manifest_exe).lower()
        if any(part in low_exe
               for part in FORBIDDEN_PATH_PARTS):
            restore_block = (
                "manifest exe folder names a forbidden "
                "tree (%s); failing closed"
                % manifest_exe)
    if restore_block is not None:
        gpu_end = log_gpu_state("end")
        emit_result({"item": "4b-stage2-gate1c",
                     "mode": "restore",
                     "status": "blocked",
                     "verdict": ("not-run: restore: "
                                 "%s [%s: %s] "
                                 "[device: %s]"
                                 % (restore_block,
                                    "target_dll_int8_identity",
                                    TARGET_DLL_INT8_CAVEAT,
                                    DEVICE_LIMITATION)),
                     "target_dll_int8_caveat":
                         TARGET_DLL_INT8_CAVEAT,
                     "device_limitation":
                         DEVICE_LIMITATION,
                     "gpu_state_start": gpu_start,
                     "gpu_state_end": gpu_end})
        return 0
    exe_folder = located_exe
    exe_resolved = exe_folder.resolve()
    backup_root_resolved = BACKUP_ROOT.resolve()
    results = []
    problems = []
    entries = manifest["entries"]
    for i, e in enumerate(entries):
        # S2 fix: every target is DERIVED as
        # exe_folder / rel_target (the manifest's
        # stored 'target' is never used), with a
        # resolved-containment check: absolute rel
        # paths, '..' escapes, or anything resolving
        # outside the exe folder are rejected.
        rel_raw = e.get("rel_target")
        rel_path = Path(rel_raw) if isinstance(
            rel_raw, str) else Path("")
        target = None
        if not isinstance(rel_raw, str) or not rel_raw \
                or rel_path.is_absolute() \
                or ".." in rel_path.parts:
            problems.append(
                "entry %r has an unsafe rel_target "
                "(absolute / '..' / empty); rejected, "
                "nothing written" % (rel_raw,))
            results.append({"rel_target": rel_raw,
                            "action": "reject",
                            "ok": False,
                            "detail": "unsafe rel_target"})
            progress("gate1c-restore", 3,
                     RESTORE_STAGES, str(rel_raw))
            continue
        try:
            target = (exe_folder / rel_path).resolve()
            target.relative_to(exe_resolved)
        except Exception:
            problems.append(
                "entry %r resolves outside the exe "
                "folder %s; rejected, nothing written"
                % (rel_raw, exe_resolved))
            results.append({"rel_target": rel_raw,
                            "action": "reject",
                            "ok": False,
                            "detail": "target escapes "
                                      "the exe folder"})
            progress("gate1c-restore", 3,
                     RESTORE_STAGES, str(rel_raw))
            continue
        if e.get("existed_before"):
            backup_file = e.get("backup_file")
            backup_resolved = None
            if backup_file:
                try:
                    backup_resolved = Path(
                        backup_file).resolve()
                    backup_resolved.relative_to(
                        backup_root_resolved)
                except Exception:
                    backup_resolved = None
            if backup_resolved is None \
                    or not backup_resolved.is_file():
                problems.append(
                    "backup for %s is missing or does "
                    "not resolve under the backup root "
                    "%s (manifest value: %s); nothing "
                    "copied"
                    % (target, backup_root_resolved,
                       backup_file))
                results.append({"rel_target":
                                e["rel_target"],
                                "action": "restore",
                                "ok": False,
                                "detail": "backup file "
                                          "missing / "
                                          "outside the "
                                          "backup root"})
                progress("gate1c-restore", 3,
                         RESTORE_STAGES, e["rel_target"])
                continue
            # S2 fix: verify the backup's hash against
            # the entry's before_sha256 BEFORE any
            # copy; a mismatch means nothing is copied.
            backup_hash = safe_sha256(backup_resolved)
            if backup_hash != e.get("before_sha256"):
                problems.append(
                    "backup for %s fails PRE-COPY hash "
                    "verification (backup sha256 %s != "
                    "manifest before_sha256 %s); "
                    "nothing copied"
                    % (target, backup_hash,
                       e.get("before_sha256")))
                results.append({"rel_target":
                                e["rel_target"],
                                "action": "restore",
                                "ok": False,
                                "detail": "backup hash "
                                          "mismatch "
                                          "before copy"})
                progress("gate1c-restore", 3,
                         RESTORE_STAGES, e["rel_target"])
                continue
            try:
                target.parent.mkdir(parents=True,
                                    exist_ok=True)
                shutil.copyfile(str(backup_resolved),
                                str(target))
            except Exception as ex:
                problems.append("restore copy failed "
                                "for %s: %r" % (target, ex))
                results.append({"rel_target":
                                e["rel_target"],
                                "action": "restore",
                                "ok": False,
                                "detail": repr(ex)})
                progress("gate1c-restore", 3,
                         RESTORE_STAGES, e["rel_target"])
                continue
            ok = safe_sha256(target) \
                == e.get("before_sha256") \
                and file_size_or_none(target) \
                == e.get("before_size")
            if not ok:
                problems.append("restored %s does not "
                                "verify against the "
                                "manifest hash" % target)
            results.append({"rel_target": e["rel_target"],
                            "action": "restore",
                            "ok": ok,
                            "detail": "hash verified"
                            if ok else "hash MISMATCH"})
            log("  restored: %s (verified=%s)"
                % (target, ok))
        else:
            if target.is_file():
                # S2 fix: unlink ONLY when the present
                # file's hash matches the entry's
                # recorded installed source_sha256 --
                # i.e. it is provably the file this
                # install put there. Gate 1c round-trip
                # fix: the entry's recorded
                # post_install_sha256 (the hash AFTER
                # stage 7's deliberate ini edit, e.g.
                # OptiScaler.ini '=auto' -> '=true') is
                # ALSO accepted, since that edited file
                # is likewise provably ours. A hash
                # matching NEITHER is still refused.
                present_hash = safe_sha256(target)
                accepted_hashes = [
                    h for h in (e.get("source_sha256"),
                                e.get(
                                    "post_install_sha256"))
                    if h]
                if present_hash not in accepted_hashes:
                    problems.append(
                        "installed %s present but its "
                        "hash %s matches neither the "
                        "recorded installed source "
                        "hash %s nor the recorded "
                        "post-install hash %s; NOT "
                        "removed (cannot prove it is "
                        "ours)"
                        % (target, present_hash,
                           e.get("source_sha256"),
                           e.get("post_install_sha256")))
                    results.append(
                        {"rel_target": e["rel_target"],
                         "action": "remove", "ok": False,
                         "detail": "present file hash "
                                   "matches neither the "
                                   "recorded installed "
                                   "source hash nor "
                                   "the recorded "
                                   "post-install hash; "
                                   "left in place"})
                    progress("gate1c-restore", 3,
                             RESTORE_STAGES,
                             e["rel_target"])
                    continue
                try:
                    target.unlink()
                except Exception as ex:
                    problems.append("removing installed "
                                    "%s failed: %r"
                                    % (target, ex))
                    results.append(
                        {"rel_target": e["rel_target"],
                         "action": "remove", "ok": False,
                         "detail": repr(ex)})
                    progress("gate1c-restore", 3,
                             RESTORE_STAGES,
                             e["rel_target"])
                    continue
            ok = not target.exists()
            if not ok:
                problems.append("installed %s still "
                                "present after removal"
                                % target)
            results.append({"rel_target": e["rel_target"],
                            "action": "remove",
                            "ok": ok,
                            "detail": "removed" if ok
                            else "still present"})
            log("  removed installed file: %s "
                "(verified gone=%s)" % (target, ok))
        progress("gate1c-restore", 3, RESTORE_STAGES,
                 e["rel_target"])
    progress("gate1c-restore", 4, RESTORE_STAGES,
             "restored")
    gpu_end = log_gpu_state("end")
    progress("gate1c-restore", 5, RESTORE_STAGES,
             "verdict")
    if problems:
        status = "blocked"
        verdict = ("restore INCOMPLETE: %s [%s: %s] "
                   "[device: %s]"
                   % ("; ".join(problems),
                      "target_dll_int8_identity",
                      TARGET_DLL_INT8_CAVEAT,
                      DEVICE_LIMITATION))
    else:
        status = "restored"
        verdict = ("restored: every backed-up file "
                   "restored and hash-verified, every "
                   "installed file removed, per the "
                   "manifest at %s [%s: %s] [device: %s]"
                   % (mpath, "target_dll_int8_identity",
                      TARGET_DLL_INT8_CAVEAT,
                      DEVICE_LIMITATION))
    log("=== GATE 1c RESTORE VERDICT ===")
    log("VERDICT %s" % verdict)
    emit_result({"item": "4b-stage2-gate1c",
                 "version": "v1-force-enable-install",
                 "mode": "restore",
                 "status": status,
                 "verdict": verdict,
                 "problems": problems,
                 "manifest_path": mpath,
                 "exe_folder": str(exe_folder),
                 "restore_results": results,
                 "target_dll_int8_caveat":
                     TARGET_DLL_INT8_CAVEAT,
                 "target_dll_int8_identity":
                     TARGET_DLL_INT8_IDENTITY,
                 "device_limitation": DEVICE_LIMITATION,
                 "gpu_devices": gpu_devices,
                 "gpu_5700_verified": bool(
                     gpu_verdicts.get("5700")),
                 "gpu_state_start": gpu_start,
                 "gpu_state_end": gpu_end,
                 "elapsed_s": round(elapsed(), 1),
                 "mutations": ("restore mode: files in "
                               "the manifest's exe "
                               "folder restored from "
                               "backup / installed "
                               "files removed, per "
                               "manifest only")})
    log("=== FSR GATE 1c RESTORE DONE ===")
    return 0


# ---------------- verdict ----------------

def build_verdict(state):
    """Fail-closed verdict assembly for install mode.
    'installed' requires: staged extract verified,
    5700 XT verified by name+arch, host + exe folder
    verified, manifest + backups written before any
    install write, install copies hash-verified, and
    the installed ini showing exactly one active
    Fsr4ForceEnableInt8=true line. The launch is a
    separate, honestly-reported sub-verdict. The
    INT8 caveat and the device limitation are carried
    in every verdict string."""
    problems = state["problems"]
    if problems:
        status = "blocked"
        verdict = ("not-run: force-enable install "
                   "failed: " + "; ".join(problems)
                   + " [%s: %s] [device: %s]"
                   % ("target_dll_int8_identity",
                      TARGET_DLL_INT8_CAVEAT,
                      DEVICE_LIMITATION))
        return status, verdict
    launch = state["launch"]
    if launch and launch.get("attempted"):
        launch_txt = ("launch attempted via the "
                      "verified non-interactive route "
                      "(rc=%s; OptiScaler log lines "
                      "collected: %d)"
                      % (launch.get("rc"),
                         len(launch.get("log_lines")
                             or [])))
    elif launch:
        launch_txt = ("launch not-run: %s -- an "
                      "honest partial result; the "
                      "install itself is the "
                      "deliverable"
                      % launch.get("reason"))
    else:
        launch_txt = "launch not-run: not reached"
    status = "installed"
    verdict = (
        "installed: OptiScaler force-enable install "
        "completed into 3DMark's exe folder (%s) "
        "from the Gate 1b-verified staged extract "
        "(archive size + SHA-256 re-verified; no "
        "re-download); backup manifest + byte-copy "
        "backups written BEFORE any install write "
        "(manifest: %s); %d file(s) installed and "
        "hash-verified (OptiScaler.dll as proxy %s); "
        "installed OptiScaler.ini set to "
        "%s=true (%s); %s; reversible via --restore "
        "[%s: %s] [device: %s]"
        % (state["exe_folder"],
           state["manifest_paths"],
           len(state["installed"] or []),
           PROXY_NAME_DEFAULT,
           TARGET_FORCE_ENABLE_KEY,
           state["ini_detail"], launch_txt,
           "target_dll_int8_identity",
           TARGET_DLL_INT8_CAVEAT, DEVICE_LIMITATION))
    return status, verdict


def emit_result(summary):
    """Emit RESULT_JSON; on serialise failure fall
    back to a minimal, then a plain-text, line so
    this script never dies silently (Gate 1 fix 3)."""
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
            "item": "4b-stage2-gate1c",
            "status": "blocked",
            "verdict": ("not-run: RESULT_JSON serialise "
                        "error: %s [%s: %s] [device: %s]"
                        % (first_err,
                           "target_dll_int8_identity",
                           TARGET_DLL_INT8_CAVEAT,
                           DEVICE_LIMITATION)),
            "target_dll_int8_caveat":
                TARGET_DLL_INT8_CAVEAT,
            "device_limitation": DEVICE_LIMITATION}))
        return
    except Exception as e2:
        try:
            print("RESULT_JSON status=blocked "
                  "verdict=not-run: emit_result failed: "
                  "%s / %r [%s: %s]"
                  % (first_err, e2,
                     "target_dll_int8_identity",
                     TARGET_DLL_INT8_CAVEAT), flush=True)
        except Exception:
            print("RESULT_JSON status=blocked "
                  "verdict=not-run: emit_result failed "
                  "[%s: %s]"
                  % ("target_dll_int8_identity",
                     TARGET_DLL_INT8_CAVEAT),
                  flush=True)


# ---------------- main (install mode) ----------------

def parse_args(argv):
    mode = "install"
    manifest = None
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--restore":
            mode = "restore"
        elif a == "--manifest" and i + 1 < len(argv):
            manifest = argv[i + 1]
            i += 1
        elif a.startswith("--manifest="):
            manifest = a.split("=", 1)[1]
        elif a in ("--install",):
            mode = "install"
        else:
            log("  ignoring unrecognised argument: %r"
                % (a,))
        i += 1
    return mode, manifest


def main():
    mode, manifest_arg = parse_args(sys.argv[1:])
    if mode == "restore":
        try:
            return run_restore(manifest_arg)
        except Exception as e:
            log("ABORT (blocked): unhandled error in "
                "restore mode: %r" % (e,))
            emit_result({"item": "4b-stage2-gate1c",
                         "mode": "restore",
                         "status": "blocked",
                         "verdict": ("not-run: restore "
                                     "error: %r [%s: %s] "
                                     "[device: %s]"
                                     % (e,
                                        "target_dll_int8_identity",
                                        TARGET_DLL_INT8_CAVEAT,
                                        DEVICE_LIMITATION)),
                         "target_dll_int8_caveat":
                             TARGET_DLL_INT8_CAVEAT,
                         "device_limitation":
                             DEVICE_LIMITATION,
                         "gpu_state_start": GPU_STATE_START,
                         "gpu_state_end": None})
            return 0
    log("=== FSR GATE 1c FORCE-ENABLE INSTALL TEST "
        "(item 4b Stage 2 Gate 1c, v1) ===")
    log("  HOST DECISION (Joe's call under Cory's "
        "Dec 9, 2026 autopilot): host = 3DMark "
        "(Steam) -- Gate 1 classified it a suitable "
        "candidate on real FSR evidence "
        "(bin/x64/LICENSES/fidelityfx_spd.txt). AION "
        "2 and every live online game are NEVER "
        "touched (anti-cheat / account risk).")
    log("  This run re-verifies the Gate 1b staged "
        "extract (never re-downloads), locates "
        "3DMark, writes a backup manifest + byte-copy "
        "backups BEFORE any install write, installs "
        "the OptiScaler set reversibly, sets "
        "%s=true in the INSTALLED ini only, and "
        "attempts a launch ONLY via a verifiable "
        "non-interactive route found on disk."
        % TARGET_FORCE_ENABLE_KEY)
    log("  Device limitation: %s" % DEVICE_LIMITATION)
    progress("gate1c", 0, TOTAL_STAGES, "start")

    # ---- stage 1: LM Studio gate (fail-closed) ----
    lm_status, lm_detail = lm_loaded_models()
    if lm_status == "loaded":
        log("ABORT (clean negative): LM Studio has "
            "loaded models %s -- the install test "
            "will not run alongside a loaded model."
            % (lm_detail,))
        emit_result({"item": "4b-stage2-gate1c",
                     "mode": "install",
                     "status": "aborted",
                     "verdict": ("not-run: LM Studio "
                                 "gate: model loaded: "
                                 "%s [%s: %s] "
                                 "[device: %s]"
                                 % (lm_detail,
                                    "target_dll_int8_identity",
                                    TARGET_DLL_INT8_CAVEAT,
                                    DEVICE_LIMITATION)),
                     "target_dll_int8_caveat":
                         TARGET_DLL_INT8_CAVEAT,
                     "device_limitation":
                         DEVICE_LIMITATION,
                     "gpu_state_start": None,
                     "gpu_state_end": None})
        log("=== FSR GATE 1c DONE (aborted: LM Studio "
            "model loaded) ===")
        return 0
    if lm_status == "indeterminate":
        log("ABORT (blocked, gate indeterminate): "
            "LM Studio model state could not be "
            "established -- %s. Install not run."
            % (lm_detail,))
        emit_result({"item": "4b-stage2-gate1c",
                     "mode": "install",
                     "status": "blocked",
                     "verdict": ("not-run: LM Studio "
                                 "gate indeterminate: "
                                 "%s [%s: %s] "
                                 "[device: %s]"
                                 % (lm_detail,
                                    "target_dll_int8_identity",
                                    TARGET_DLL_INT8_CAVEAT,
                                    DEVICE_LIMITATION)),
                     "target_dll_int8_caveat":
                         TARGET_DLL_INT8_CAVEAT,
                     "device_limitation":
                         DEVICE_LIMITATION,
                     "gpu_state_start": None,
                     "gpu_state_end": None})
        log("=== FSR GATE 1c DONE (blocked: LM Studio "
            "gate indeterminate) ===")
        return 0
    log("  LM Studio loaded models: none (gate "
        "positively clear)")
    progress("gate1c", 1, TOTAL_STAGES, "lm-gate-clear")
    try:
        return _stages_2_to_8()
    except Exception as e:
        log("ABORT (blocked): unhandled error in "
            "stages 2-8: %r" % (e,))
        try:
            gpu_end_crash = log_gpu_state(
                "end (crash guard)")
        except Exception as ge:
            gpu_end_crash = (
                "unavailable: end GPU state sample "
                "failed in crash guard: %r" % (ge,))
            log("  crash guard: %s" % gpu_end_crash)
        emit_result({"item": "4b-stage2-gate1c",
                     "mode": "install",
                     "status": "blocked",
                     "verdict": ("not-run: error in "
                                 "stages 2-8: %r "
                                 "[%s: %s] [device: %s]"
                                 % (e,
                                    "target_dll_int8_identity",
                                    TARGET_DLL_INT8_CAVEAT,
                                    DEVICE_LIMITATION)),
                     "target_dll_int8_caveat":
                         TARGET_DLL_INT8_CAVEAT,
                     "device_limitation":
                         DEVICE_LIMITATION,
                     "gpu_state_start": GPU_STATE_START,
                     "gpu_state_end": gpu_end_crash})
        log("=== FSR GATE 1c DONE (blocked: error in "
            "stages 2-8) ===")
        return 0


def _stages_2_to_8():
    # ---- stage 2: environment + devices + GPU start --
    global GPU_STATE_START
    env_info = print_env_header("install")
    gpu_start = log_gpu_state("start")
    GPU_STATE_START = gpu_start
    log("=== DEVICES (by name, read-only routes) ===")
    gpu_devices, gpu_verdicts = enumerate_gpus(env_info)
    gpu_5700_verified = bool(gpu_verdicts.get("5700"))
    progress("gate1c", 2, TOTAL_STAGES, "env+devices")

    state = {"problems": [], "exe_folder": None,
             "host_root": None, "searched": [],
             "manifest_paths": [], "manifest": None,
             "installed": None, "ini_detail": None,
             "launch": None, "staged": None,
             "install_notes": [], "proxy_mentioned": []}

    # ---- stage 3: re-verify the staged extract ----
    log("=== STAGED EXTRACT RE-VERIFICATION "
        "(Gate 1b pins; never re-download) ===")
    staged = verify_staged_extract()
    state["staged"] = staged
    if staged["error"]:
        state["problems"].append(
            "staged extract re-verification failed: %s"
            % staged["error"])
        log("  staged verification FAILED "
            "(fail-closed): %s" % staged["error"])
    elif not gpu_5700_verified:
        state["problems"].append(
            "RX 5700 XT (gfx1010) NOT verified by "
            "name+arch on any enumeration route; the "
            "test targets that card, so the install "
            "will not proceed unverified")
        log("  device gate FAILED: 5700 XT not "
            "verified by name+arch")
    progress("gate1c", 3, TOTAL_STAGES, "staged-verified")

    # ---- stage 4: locate the host ----
    host_root = None
    exe_folder = None
    if not state["problems"]:
        log("=== LOCATE HOST (3DMark, Steam) ===")
        host_root, exe_folder, searched, herr = \
            locate_host()
        state["host_root"] = (str(host_root)
                              if host_root else None)
        state["exe_folder"] = (str(exe_folder)
                                if exe_folder else None)
        state["searched"] = searched
        if herr:
            state["problems"].append(herr)
            log("  host location FAILED (fail-closed, "
                "not-run: host not found / unverified): "
                "%s" % herr)
            log("  searched locations: %s" % searched)
    progress("gate1c", 4, TOTAL_STAGES, "host-located")

    # ---- stage 5: install notes + install map ----
    install_map = None
    if not state["problems"]:
        log("=== INSTALL NOTES (from the extracted "
            "tree itself) ===")
        excerpts, mentioned = read_install_notes(
            staged["install_notes"])
        state["install_notes"] = excerpts
        state["proxy_mentioned"] = sorted(mentioned)
        install_map, perr = plan_install_set(mentioned)
        if perr:
            state["problems"].append(perr)
            log("  install-set planning FAILED "
                "(fail-closed): %s" % perr)
    progress("gate1c", 5, TOTAL_STAGES, "install-planned")

    # ---- stage 6: backup manifest, then install ----
    if not state["problems"]:
        log("=== BACKUP MANIFEST + BACKUPS (before "
            "ANY install write) ===")
        run_stamp = time.strftime("%Y%m%d-%H%M%S")
        manifest, mpaths, merr = \
            build_and_write_manifest(install_map,
                                     exe_folder,
                                     run_stamp)
        state["manifest"] = manifest
        state["manifest_paths"] = mpaths
        if merr:
            state["problems"].append(merr)
            log("  backup/manifest FAILED (aborted "
                "before any install write): %s" % merr)
        else:
            log("=== INSTALL (reversible, per "
                "manifest) ===")
            installed, ierr = perform_install(
                install_map, exe_folder, manifest)
            state["installed"] = installed
            if ierr:
                state["problems"].append(ierr)
                log("  install FAILED: %s" % ierr)
    progress("gate1c", 6, TOTAL_STAGES, "installed")

    # ---- stage 7: ini edit + bounded launch ----
    if not state["problems"]:
        log("=== INSTALLED INI: %s=true (installed "
            "copy only; staged master untouched) ==="
            % TARGET_FORCE_ENABLE_KEY)
        ini_detail, ierr2 = set_force_enable_true(
            exe_folder / OPTISCALER_INI_NAME)
        state["ini_detail"] = ini_detail
        if ierr2:
            state["problems"].append(
                "installed ini edit failed: %s" % ierr2)
            log("  ini edit FAILED (fail-closed): %s"
                % ierr2)
        else:
            log("  ini: %s" % ini_detail)
            # Gate 1c round-trip fix: the edit just
            # changed the installed ini's hash, so
            # record its post-edit hash on the
            # manifest entry and rewrite ALL
            # manifest copies (run + backup full
            # copies, plus the beside copy with its
            # self-entry hash refreshed) BEFORE the
            # verdict can claim reversibility. A
            # refresh failure is a problem: it
            # downgrades the verdict via
            # build_verdict, so the install never
            # claims 'reversible via --restore' on a
            # stale manifest.
            if state["manifest"] is not None:
                rerr = refresh_manifest_after_ini_edit(
                    state["manifest"], exe_folder)
                if rerr:
                    state["problems"].append(
                        "manifest refresh after ini "
                        "edit failed (install NOT "
                        "reversible via --restore as "
                        "recorded): %s" % rerr)
                    log("  manifest refresh FAILED "
                        "(verdict downgraded): %s"
                        % rerr)
            else:
                state["problems"].append(
                    "manifest refresh after ini edit "
                    "failed (install NOT reversible "
                    "via --restore as recorded): no "
                    "manifest in state to refresh")
                log("  manifest refresh FAILED "
                    "(verdict downgraded): no manifest "
                    "in state")
            staged_ini_sha_after = safe_sha256(
                EXTRACT_DIR / OPTISCALER_INI_NAME)
            log("  staged master ini SHA-256 after "
                "the install (evidence it was not "
                "edited by the copy step): %s"
                % staged_ini_sha_after)
            state["staged_ini_sha256"] = \
                staged_ini_sha_after
    if not state["problems"]:
        log("=== BOUNDED LAUNCH ATTEMPT ===")
        state["launch"] = attempt_launch(host_root,
                                          exe_folder)
    progress("gate1c", 7, TOTAL_STAGES, "launch")

    # ---- stage 8: verdict ----
    status, verdict = build_verdict(state)
    gpu_end = log_gpu_state("end")
    progress("gate1c", 8, TOTAL_STAGES, "verdict")
    log("=== GATE 1c VERDICT ===")
    log("VERDICT %s" % verdict)

    summary = {
        "item": "4b-stage2-gate1c",
        "version": "v1-force-enable-install",
        "mode": "install",
        "status": status,
        "verdict": verdict,
        "problems": state["problems"],
        "host_decision": ("host = 3DMark (Steam), "
                          "Joe's call under Cory's "
                          "Dec 9, 2026 autopilot, on "
                          "Gate 1's FSR evidence "
                          "(bin/x64/LICENSES/"
                          "fidelityfx_spd.txt); AION 2 "
                          "and live online games never "
                          "touched"),
        "host_root": state["host_root"],
        "exe_folder": state["exe_folder"],
        "host_searched_locations": state["searched"],
        "staged_verification": {
            "archive_path": str(ARCHIVE_PATH),
            "archive_size": staged["archive_size"],
            "archive_sha256": staged["archive_sha256"],
            "expected_archive_size":
                EXPECTED_ARCHIVE_SIZE,
            "expected_archive_sha256":
                EXPECTED_ARCHIVE_SHA256,
            "extract_dir": str(EXTRACT_DIR),
            "extract_file_count": staged["file_count"],
            "optiscaler_dll": staged["optiscaler_dll"],
            "target_dll": staged["target_dll"],
            "ini_force_line_as_staged":
                staged["ini_force_line"],
            "error": staged["error"]},
        "install_notes_found": staged["install_notes"],
        "install_notes_excerpts": state["install_notes"],
        "proxy_names_mentioned_in_notes":
            state["proxy_mentioned"],
        "proxy_name_used": PROXY_NAME_DEFAULT,
        "manifest_paths": state["manifest_paths"],
        "manifest": state["manifest"],
        "installed_files": state["installed"],
        "ini_edit_detail": state["ini_detail"],
        "staged_ini_sha256_after":
            state.get("staged_ini_sha256"),
        "launch": state["launch"],
        "target_dll_int8_caveat":
            TARGET_DLL_INT8_CAVEAT,
        "target_dll_int8_identity":
            TARGET_DLL_INT8_IDENTITY,
        "device_limitation": DEVICE_LIMITATION,
        "gpu_devices": gpu_devices,
        "gpu_5700_evidence": gpu_verdicts.get("5700", []),
        "gpu_9070_evidence": gpu_verdicts.get("9070", []),
        "gpu_5700_quarantined": gpu_verdicts.get(
            "5700_quarantined", []),
        "gpu_9070_quarantined": gpu_verdicts.get(
            "9070_quarantined", []),
        "gpu_5700_verified": gpu_5700_verified,
        "gpu_state_start": gpu_start,
        "gpu_state_end": gpu_end,
        "elapsed_s": round(elapsed(), 1),
        "mutations": ("install mode: backup manifest "
                      "written to the job run folder "
                      "and beside the install, "
                      "byte-copy backups under the "
                      "staging tree, OptiScaler "
                      "install set copied into the "
                      "3DMark exe folder per the "
                      "manifest, installed ini key "
                      "set to true; --restore unwinds "
                      "exactly per the manifest")}
    emit_result(summary)
    log("=== FSR GATE 1c FORCE-ENABLE INSTALL DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
