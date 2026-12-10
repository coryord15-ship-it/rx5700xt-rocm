# fsr-gate1b-prereq-stage.py
#
# Joe Link job: FSR GATE 1b -- PREREQUISITE STAGING ONLY
# for the RX 5700 XT (gfx1010, RDNA1) rolling queue,
# item 4b Stage 2 Gate 1b, version 1.
#
# Why this exists: the Gate 1 inventory job
# (20261209-104623) found NO OptiScaler installation
# and NO amd_fidelityfx_upscaler_dx12.dll in the
# bounded locations; one suitable host candidate
# (3DMark, Steam); and scans truncated at a 600-file
# cap in exactly 3 trees:
#   c:\program files (x86)\steam\steamapps\common\AION2
#   C:\Program Files\Epic Games\rocketleague
#   E:\UE\MyGame\UE_5.8
# Feasibility source: hidden_files/
# fsr-rdna1-feasibility.md (OptiScaler sections):
# OptiScaler repo is github.com/optiscaler/
# OptiScaler, current release line 0.9.5 bundling
# FFX SDK 2.4 / FSR 4.1.2, exposing
# Fsr4ForceEnableInt8 in OptiScaler.ini.
#
# THIS SCRIPT DOES, AND ONLY DOES:
#   1. Resolve the latest OptiScaler release via
#      the GitHub API at runtime, log EVERY asset
#      name on the release, pick the ONE plausible
#      OptiScaler release archive (.zip or .7z;
#      v0.9.5 ships exactly one asset,
#      Optiscaler_0.9.5-final.20261116.7z), and
#      download that ONE archive into a STAGING
#      folder only, with expected-size verification
#      and SHA-256 checked against the GitHub API
#      digest when the API provides one.
#   2. Extract the archive into a staging
#      subfolder (zip-slip guarded) and inventory
#      the extracted tree. A .7z archive is
#      extracted ONLY with a 7z-capable extractor
#      already present on the PC (found by path;
#      nothing is downloaded); if none exists,
#      extraction is recorded as not-run with that
#      reason while the verified archive stays in
#      staging.
#   3. Deep-rescan ONLY the 3 truncated trees
#      above, with a raised but still bounded cap.
#
# Hard non-actions (by design):
#   - NEVER write into any game folder.
#   - NEVER install into 3DMark (or anywhere).
#   - NEVER launch anything (no game, no installer).
#   - NEVER overwrite an existing verified archive:
#     if a file with the final name already exists
#     in staging, verify size + re-hash and reuse
#     it, or fail closed. Never re-download over it.
#   - No process is killed. LM Studio / Unsloth
#     state is never touched (the loopback LM gate
#     below only READS the LM Studio model list).
#   - The only folder this script may create is
#     the staging folder (and its extraction
#     subfolder inside it). The only files it may
#     write are inside that staging folder.
#
# Staging folder (the ONLY writable location):
#   D:\YourProject\gpu-driver-research\windows\
#   optiscaler\staging
#
# House rules: stdlib only; PROGRESS lines
# throughout (label/done/total/value); environment
# header; GPU clock/power logged at start and end,
# reported in-band as unavailable if no route
# yields data; device verification BY NAME / arch
# (indexes never assumed); LM Studio gate
# fail-closed exactly as in the fixed Gate 1 /
# mtp-sidecar-bench.py version (clear ONLY on a
# well-formed 200 listing no loaded model, or a
# definitive connection-refused on 127.0.0.1:1298;
# loaded or indeterminate aborts cleanly); argv-
# form subprocess only; stdin DEVNULL for every
# child; every child timeout bounded; soft overall
# deadline 1500 s (well under the 7200 s Joe Link
# agent hard cap); crash guard emitting a blocked
# RESULT_JSON. ASCII only.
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
import zipfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

LM_BASE = "http://127.0.0.1:1298"
SOFT_DEADLINE_S = 1500
CHILD_TIMEOUT = 60
VENV_TIMEOUT = 120
SMI_TIMEOUT = 60
HTTP_TIMEOUT = 30
TOTAL_STAGES = 7
START = time.time()
# GPU start state, stored at module level once stage
# 2 samples it so the stages 2-7 crash guard in
# main() can report it instead of a hardcoded None.
GPU_STATE_START = None

GITHUB_API_LATEST = (
    "https://api.github.com/repos/optiscaler/"
    "OptiScaler/releases/latest")
GITHUB_REPO = "github.com/optiscaler/OptiScaler"

TARGET_FORCE_ENABLE_KEY = "Fsr4ForceEnableInt8"
TARGET_DLL_NAME = "amd_fidelityfx_upscaler_dx12.dll"
OPTISCALER_INI_NAME = "OptiScaler.ini"
OPTISCALER_DLL_NAMES = ("optiscaler.dll",
                        "optiscaler.asi")
# Standing caveat, carried VERBATIM in the verdict
# and in RESULT_JSON whenever a target DLL is in
# scope: a DLL filename alone cannot prove the
# INT8 build vs FP8 build.
TARGET_DLL_INT8_CAVEAT = (
    "a DLL filename alone cannot prove the INT8 "
    "build vs FP8 build")
TARGET_DLL_INT8_IDENTITY = (
    "unverified -- filename cannot prove INT8 vs "
    "FP8 build")

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
STAGING_DIR = (BASE / "optiscaler" / "staging")
EXTRACT_DIRNAME = "extracted"

CANDIDATE_VENVS = [
    BASE / "venv-rocm10",
    BASE / "gfx1010-test" / "venv-gfx1010",
    BASE / "igpu-test" / "venv-igpu",
]
LEM_BUILD = Path(r"D:\YourProject\moe-arm2\lemonade-b1392\build")
LEM_EXES = [LEM_BUILD / "llama-cli.exe",
            LEM_BUILD / "llama-speculative.exe"]

# The ONLY trees deep-rescanned (Gate 1 truncations).
DEEP_RESCAN_TREES = [
    r"c:\program files (x86)\steam\steamapps\common\AION2",
    r"C:\Program Files\Epic Games\rocketleague",
    r"E:\UE\MyGame\UE_5.8",
]
DEEP_MAX_FILES_PER_TREE = 20000
DEEP_MAX_DEPTH = 6

# Extraction / download bounds (fail-closed).
MAX_EXTRACT_FILES = 5000
MAX_EXTRACT_TOTAL_BYTES = 2 * 1024 * 1024 * 1024
DOWNLOAD_CHUNK = 262144
MAX_INI_BYTES = 262144

SCAN_TRUNCATIONS = []


def note_truncation(reason):
    if reason not in SCAN_TRUNCATIONS:
        SCAN_TRUNCATIONS.append(reason)
    return reason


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
            chunk = f.read(DOWNLOAD_CHUNK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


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
# Copied from fsr-gate1-force-enable.py, which carries
# mtp-sidecar-bench.py's fixed version.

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
    log("  staging dir (ONLY writable location): %s"
        % STAGING_DIR)
    log("  source repo: %s (latest release resolved "
        "via the GitHub API at runtime; feasibility "
        "doc records release line 0.9.5 bundling "
        "FFX SDK 2.4 / FSR 4.1.2)" % GITHUB_REPO)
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
# Same evidence routes as Gate 1; indexes never assumed.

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


# ---------------- GitHub release resolution ----------------

def http_get_json(url):
    """One bounded HTTPS GET returning parsed JSON.
    Returns (data, error_string); exactly one is set."""
    req = urllib.request.Request(
        url, headers={"Accept": "application/vnd.github+json",
                      "User-Agent": "joe-link-fsr-gate1b"})
    try:
        with urllib.request.urlopen(
                req, timeout=HTTP_TIMEOUT) as r:
            status_code = getattr(r, "status", None)
            if status_code is not None \
                    and status_code != 200:
                return None, "HTTP %s from %s" % (
                    status_code, url)
            raw = r.read()
    except Exception as e:
        return None, "GET %s failed: %r" % (url, e)
    try:
        return json.loads(raw.decode("utf-8")), None
    except Exception as e:
        return None, "JSON parse failed for %s: %r" % (url, e)


def pick_release_asset(release):
    """Pick the OptiScaler release archive asset.

    Ground truth (GitHub API, verified 2026-12-09):
    release v0.9.5 has exactly ONE asset,
    'Optiscaler_0.9.5-final.20261116.7z' (70,418,897
    bytes, digest sha256:77e3ed76...1662) -- a .7z,
    NOT a .zip. The previous '.zip'-only pattern
    therefore matched zero assets and blocked the
    run (job 20261209-110124).

    A PLAUSIBLE release archive is an asset whose
    filename contains 'optiscaler' (any case), ends
    with '.zip' or '.7z', and is not a source-code
    archive (GitHub's auto source archives are NOT
    in 'assets', but guard anyway).

    Returns (asset, all_assets, plausible):
    asset is the single plausible archive, or None
    when the plausible count is not exactly one --
    zero or multiple plausible archives both fail
    closed rather than guessing. all_assets lists
    EVERY asset dict on the release (matched or
    not) so callers can log / record every asset
    name seen as evidence."""
    assets = release.get("assets")
    if not isinstance(assets, list):
        return None, [], []
    all_assets = [a for a in assets
                  if isinstance(a, dict)]
    plausible = []
    for a in all_assets:
        name = str(a.get("name") or "")
        low = name.lower()
        if "optiscaler" not in low:
            continue
        if not (low.endswith(".zip")
                or low.endswith(".7z")):
            continue
        if "source" in low:
            continue
        plausible.append(a)
    if len(plausible) == 1:
        return plausible[0], all_assets, plausible
    return None, all_assets, plausible


def resolve_release():
    """Resolve the latest release. Returns a dict:
    {tag, asset_name, expected_size, download_url,
     expected_sha256, digest, candidates, plausible,
     all_asset_names, error}. 'candidates' records
    EVERY asset on the release (name/size/digest/
    content_type), not only matches. Fail-closed:
    expected_size must be a positive int from the
    API metadata -- no expected size means NO
    download; expected_sha256 is taken from the
    API 'digest' field when it is a sha256 digest."""
    out = {"tag": None, "asset_name": None,
           "expected_size": None, "download_url": None,
           "expected_sha256": None, "digest": None,
           "candidates": [], "plausible": [],
           "all_asset_names": [], "error": None}
    data, err = http_get_json(GITHUB_API_LATEST)
    if err:
        out["error"] = err
        return out
    if not isinstance(data, dict):
        out["error"] = "release payload is not an object"
        return out
    out["tag"] = data.get("tag_name")
    asset, all_assets, plausible = pick_release_asset(data)
    out["all_asset_names"] = [
        str(a.get("name") or "") for a in all_assets]
    out["candidates"] = [
        {"name": a.get("name"), "size": a.get("size"),
         "digest": a.get("digest"),
         "content_type": a.get("content_type")}
        for a in all_assets]
    out["plausible"] = [
        str(a.get("name") or "") for a in plausible]
    log("  release assets (ALL names from API): %s"
        % (out["all_asset_names"],))
    log("  plausible release archive(s): %s"
        % (out["plausible"],))
    if asset is None:
        out["error"] = (
            "no unique OptiScaler release archive "
            "asset (%d plausible candidate(s): %s; "
            "all assets seen: %s)"
            % (len(plausible), out["plausible"],
               out["all_asset_names"]))
        return out
    out["asset_name"] = asset.get("name")
    size = asset.get("size")
    if not isinstance(size, int) or isinstance(size, bool) \
            or size <= 0:
        out["error"] = (
            "asset %r has no usable expected size in "
            "API metadata (%r); no download permitted"
            % (out["asset_name"], size))
        return out
    out["expected_size"] = size
    url = asset.get("browser_download_url")
    if not isinstance(url, str) \
            or not url.startswith("https://"):
        out["error"] = (
            "asset %r has no https browser_download_url"
            % (out["asset_name"],))
        return out
    out["download_url"] = url
    digest = asset.get("digest")
    if isinstance(digest, str) and digest.strip():
        out["digest"] = digest.strip()
        dlow = digest.strip().lower()
        if dlow.startswith("sha256:"):
            hexpart = dlow[len("sha256:"):]
            if re.fullmatch(r"[0-9a-f]{64}", hexpart):
                out["expected_sha256"] = hexpart
            else:
                log("  WARNING: asset digest %r is "
                    "not a usable sha256; falling "
                    "back to size + self-hash "
                    "verification only" % (digest,))
        else:
            log("  note: asset digest uses a "
                "non-sha256 algorithm (%r); falling "
                "back to size + self-hash "
                "verification only" % (digest,))
    else:
        log("  note: release API gave no digest for "
            "asset %r; verification is size + "
            "self-hash only" % (out["asset_name"],))
    return out


# ---------------- download (staging only) ----------------

def safe_asset_filename(name):
    """Reduce an asset name to a bare filename inside
    staging. Any path component fails closed."""
    if not name or Path(name).name != name \
            or "/" in name or "\\" in name \
            or name in (".", ".."):
        return None
    return name


def download_archive(rel):
    """Download (or reuse) the release archive inside
    STAGING_DIR only. Returns a dict:
    {path, size, sha256, reused, error}.
    Rules: create ONLY the staging folder if missing;
    download to '<name>.part'; stream with a running
    size cap -- more bytes than the expected size
    aborts and removes the .part; exact-size match
    required before the .part is renamed to the final
    name; SHA-256 computed over the final bytes and
    printed. If the final file already exists, verify
    size + re-hash and reuse it, or fail closed --
    it is NEVER overwritten and never re-downloaded
    over."""
    out = {"path": None, "size": None, "sha256": None,
           "reused": False, "error": None}
    fname = safe_asset_filename(rel["asset_name"])
    if fname is None:
        out["error"] = ("unsafe asset filename: %r"
                        % (rel["asset_name"],))
        return out
    try:
        STAGING_DIR.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        out["error"] = ("cannot create staging dir %s: %r"
                        % (STAGING_DIR, e))
        return out
    final = STAGING_DIR / fname
    out["path"] = str(final)
    expected = rel["expected_size"]
    if final.is_file():
        existing = file_size_or_none(final)
        log("  archive already present in staging: %s "
            "(%s bytes; expected %s)"
            % (final, existing, expected))
        if existing != expected:
            out["error"] = (
                "existing archive size %s != expected "
                "%s; failing closed (existing file is "
                "never overwritten)"
                % (existing, expected))
            return out
        try:
            digest = sha256_of_file(final)
        except Exception as e:
            out["error"] = ("re-hash of existing archive "
                            "failed: %r" % (e,))
            return out
        log("  SHA-256 (existing archive): %s" % digest)
        exp_sha = rel.get("expected_sha256")
        if exp_sha and digest.lower() != exp_sha:
            out["error"] = (
                "existing archive SHA-256 %s != "
                "GitHub API digest %s; failing closed "
                "(existing file is never overwritten)"
                % (digest, exp_sha))
            return out
        if exp_sha:
            log("  existing archive SHA-256 matches "
                "the GitHub API digest for this asset")
        log("  existing archive verified by size + "
            "re-hash; reusing it (no download)")
        out.update({"size": existing, "sha256": digest,
                    "reused": True})
        return out
    part = STAGING_DIR / (fname + ".part")
    req = urllib.request.Request(
        rel["download_url"],
        headers={"User-Agent": "joe-link-fsr-gate1b",
                 "Accept": "application/octet-stream"})
    written = 0
    h = hashlib.sha256()
    try:
        with urllib.request.urlopen(
                req, timeout=HTTP_TIMEOUT) as r, \
                open(part, "wb") as f:
            while True:
                if deadline_hit():
                    out["error"] = (
                        "soft deadline hit during "
                        "download at %d bytes" % written)
                    break
                chunk = r.read(DOWNLOAD_CHUNK)
                if not chunk:
                    break
                written += len(chunk)
                if written > expected:
                    out["error"] = (
                        "download exceeded expected "
                        "size (%d > %d); aborting"
                        % (written, expected))
                    break
                h.update(chunk)
                f.write(chunk)
                progress("download", written, expected,
                         fname)
    except Exception as e:
        out["error"] = "download failed: %r" % (e,)
    if out["error"]:
        try:
            if part.exists():
                part.unlink()
        except Exception:
            pass
        return out
    if written != expected:
        out["error"] = (
            "exact-size match required: got %d bytes, "
            "expected %d; .part discarded"
            % (written, expected))
        try:
            if part.exists():
                part.unlink()
        except Exception:
            pass
        return out
    digest = h.hexdigest()
    log("  download complete: %d bytes (exact match)"
        % written)
    log("  SHA-256 (downloaded archive): %s" % digest)
    exp_sha = rel.get("expected_sha256")
    if exp_sha and digest.lower() != exp_sha:
        out["error"] = (
            "downloaded archive SHA-256 %s != "
            "GitHub API digest %s; .part discarded, "
            "nothing promoted to the final name"
            % (digest, exp_sha))
        try:
            if part.exists():
                part.unlink()
        except Exception:
            pass
        return out
    if exp_sha:
        log("  downloaded archive SHA-256 matches "
            "the GitHub API digest for this asset")
    try:
        os.replace(str(part), str(final))
    except Exception as e:
        out["error"] = ("rename .part -> final failed: "
                        "%r" % (e,))
        try:
            if part.exists():
                part.unlink()
        except Exception:
            pass
        return out
    # Re-verify the renamed file on disk.
    verify_failed = False
    try:
        verify_failed = (
            file_size_or_none(final) != expected
            or sha256_of_file(final) != digest)
    except Exception:
        verify_failed = True
    if verify_failed:
        # The archive at the final name is proven
        # unverified; it must never be reused by the
        # existing-final path (which trusts size +
        # self-hash alone). Quarantine it under a
        # clearly-marked .bad name inside staging;
        # if that rename fails, remove it outright.
        bad = STAGING_DIR / (fname + ".bad")
        disposition = None
        try:
            os.replace(str(final), str(bad))
            disposition = ("quarantined as %s" % bad)
        except Exception as qe:
            try:
                if final.exists():
                    final.unlink()
                disposition = ("quarantine rename "
                               "failed (%r); unverified "
                               "archive removed" % (qe,))
            except Exception as re_:
                disposition = (
                    "quarantine rename failed (%r) "
                    "and removal failed (%r); "
                    "UNVERIFIED ARCHIVE MAY REMAIN "
                    "AT %s" % (qe, re_, final))
        log("  post-rename verification FAILED; "
            "unverified archive %s" % disposition)
        out["error"] = ("post-rename verification "
                        "failed (size or SHA-256); "
                        "unverified archive %s"
                        % disposition)
        return out
    out.update({"size": written, "sha256": digest,
                "reused": False})
    return out


# ---------------- extraction + inventory ----------------

SEVENZIP_KNOWN_PATHS = [
    r"C:\Program Files\7-Zip\7z.exe",
    r"C:\Program Files (x86)\7-Zip\7z.exe",
]
TAR_KNOWN_PATHS = [r"C:\Windows\System32\tar.exe"]
EXTRACT_TOOL_TIMEOUT = 600


def find_archive_extractor():
    """Locate an EXISTING 7z-capable extractor by
    path. Nothing is downloaded or installed.
    Returns (kind, path, checked) where kind is
    '7z' or 'tar', or (None, None, checked)."""
    checked = []
    for p in SEVENZIP_KNOWN_PATHS:
        checked.append(p)
        if os.path.isfile(p):
            return "7z", p, checked
    for cmd in ("7z", "7zz"):
        w = shutil.which(cmd)
        checked.append("PATH lookup: %s -> %s"
                       % (cmd, w))
        if w:
            return "7z", w, checked
    for p in TAR_KNOWN_PATHS:
        checked.append(p)
        if os.path.isfile(p):
            return "tar", p, checked
    w = shutil.which("tar")
    checked.append("PATH lookup: tar -> %s" % (w,))
    if w:
        return "tar", w, checked
    return None, None, checked


def validate_entry_names(names_sizes, dest_resolved):
    """Shared zip-slip guard for non-zip archives:
    absolute / drive-letter names fail closed for
    EVERY entry including directory entries; every
    non-directory entry's resolved target must stay
    inside the extraction dir; file-count and
    total-bytes caps are enforced from the listing
    sizes (a size of 0 means the listing route
    reported no size). Returns an error string or
    None."""
    total = 0
    files = 0
    for name, size, is_dir in names_sizes:
        norm = str(name).replace("\\", "/")
        if not norm:
            continue
        if norm.startswith("/") \
                or re.match(r"^[A-Za-z]:", norm):
            return ("archive entry with absolute "
                    "path rejected (zip-slip guard): "
                    "%r" % (name,))
        if is_dir:
            continue
        files += 1
        if files > MAX_EXTRACT_FILES:
            return ("archive has more than %d file "
                    "entries (cap); extraction refused"
                    % MAX_EXTRACT_FILES)
        total += max(0, int(size or 0))
        if total > MAX_EXTRACT_TOTAL_BYTES:
            return ("archive uncompressed size "
                    "exceeds cap %d bytes; extraction "
                    "refused" % MAX_EXTRACT_TOTAL_BYTES)
        target = (Path(str(dest_resolved))
                  / norm).resolve()
        try:
            inside = os.path.commonpath(
                [str(dest_resolved), str(target)]) \
                == str(dest_resolved)
        except Exception:
            inside = False
        if not inside:
            return ("archive entry escapes the "
                    "extraction dir (zip-slip "
                    "guard): %r" % (name,))
    return None


def parse_7z_slt_listing(out_text, archive_path):
    """Parse '7z l -slt' output into a list of
    (name, size, is_dir) entries. Blocks carrying
    a 'Type' key are archive headers, not entries,
    and are skipped."""
    entries = []
    block = {}

    def flush():
        if not block or "Type" in block:
            return
        name = block.get("Path")
        if not name:
            return
        if os.path.abspath(name) == os.path.abspath(
                str(archive_path)):
            return
        is_dir = block.get("Folder") == "+" \
            or str(block.get("Attributes", "")) \
            .startswith("D")
        try:
            size = int(block.get("Size") or 0)
        except Exception:
            size = 0
        entries.append((name, size, is_dir))

    for line in (out_text or "").splitlines():
        if not line.strip():
            flush()
            block = {}
            continue
        if " = " in line:
            k, v = line.split(" = ", 1)
            block[k.strip()] = v.strip()
    flush()
    return entries


def extract_7z_archive(archive_path, dest,
                       dest_resolved, out):
    """Extract a .7z archive (stdlib zipfile cannot)
    using ONLY an extractor already present on the
    PC, found by path at runtime; nothing is
    downloaded. The extractor's listing is validated
    with the same zip-slip guard BEFORE extraction.
    If no extractor exists, extraction is recorded
    as not-run with that exact reason -- the archive
    itself was already downloaded and verified and
    remains in staging."""
    kind, exe, checked = find_archive_extractor()
    out["extractor_checked"] = checked
    if kind is None:
        out["error"] = (
            "extraction not-run: archive format is "
            ".7z and Python stdlib (zipfile) cannot "
            "extract .7z; no 7z extractor was found "
            "by path on this PC (checked: %s); no "
            "tool was downloaded. The archive itself "
            "was downloaded and verified (exact size "
            "+ SHA-256) and remains in staging."
            % ("; ".join(checked),))
        return out
    out["extractor"] = exe
    out["extract_approach"] += (
        "; .7z extracted with the pre-existing "
        "extractor found by path: %s (kind=%s); "
        "its listing was zip-slip validated before "
        "extraction" % (exe, kind))
    log("  7z extractor found by path: %s (kind=%s)"
        % (exe, kind))
    if kind == "7z":
        rc, listing = run_capture(
            exe, ["l", "-slt", str(archive_path)],
            EXTRACT_TOOL_TIMEOUT)
        if rc != 0:
            out["error"] = ("7z listing failed "
                            "(rc=%s); extraction "
                            "refused" % (rc,))
            log_tail(listing, 10)
            return out
        entries = parse_7z_slt_listing(
            listing, archive_path)
        if not entries:
            out["error"] = ("7z listing parsed to "
                            "zero entries; extraction "
                            "refused (fail-closed)")
            return out
        err = validate_entry_names(
            entries, dest_resolved)
        if err:
            out["error"] = err
            return out
        total_files = sum(1 for e in entries
                          if not e[2])
        progress("extract", 0, total_files,
                 "7z listing validated")
        rc, xout = run_capture(
            exe, ["x", "-y", "-o%s" % (dest,),
                  str(archive_path)],
            EXTRACT_TOOL_TIMEOUT)
        if rc != 0:
            out["error"] = ("7z extraction failed "
                            "(rc=%s)" % (rc,))
            log_tail(xout, 10)
            return out
        progress("extract", total_files, total_files,
                 "7z extraction complete")
        return out
    # kind == "tar" (Windows bsdtar reads 7z):
    # names-only listing, validated the same way;
    # the byte cap is enforced by a post-extraction
    # walk of the staging extraction dir instead.
    rc, listing = run_capture(
        exe, ["-tf", str(archive_path)],
        EXTRACT_TOOL_TIMEOUT)
    if rc != 0:
        out["error"] = ("tar listing failed "
                        "(rc=%s); extraction refused"
                        % (rc,))
        log_tail(listing, 10)
        return out
    names = [ln.strip() for ln in
             (listing or "").splitlines() if ln.strip()]
    entries = [(n, 0, n.endswith(("/", "\\")))
               for n in names]
    if not entries:
        out["error"] = ("tar listing parsed to zero "
                        "entries; extraction refused "
                        "(fail-closed)")
        return out
    err = validate_entry_names(entries, dest_resolved)
    if err:
        out["error"] = err
        return out
    rc, xout = run_capture(
        exe, ["-xf", str(archive_path),
              "-C", str(dest)], EXTRACT_TOOL_TIMEOUT)
    if rc != 0:
        out["error"] = ("tar extraction failed "
                        "(rc=%s)" % (rc,))
        log_tail(xout, 10)
        return out
    nfiles = 0
    nbytes = 0
    for dirpath, _dirnames, filenames in os.walk(dest):
        for fn in filenames:
            nfiles += 1
            nbytes += file_size_or_none(
                Path(dirpath) / fn) or 0
    if nfiles > MAX_EXTRACT_FILES \
            or nbytes > MAX_EXTRACT_TOTAL_BYTES:
        out["error"] = (
            "extracted tree exceeds caps (files=%d, "
            "bytes=%d); inventory refused"
            % (nfiles, nbytes))
        return out
    progress("extract", nfiles, nfiles,
             "tar extraction complete")
    return out


def extract_archive(archive_path, archive_sha256=None):
    """Extract into a FRESH PER-RUN subfolder of
    STAGING_DIR/extracted named
    '<archive-stem>-<sha256-prefix>' (approach for
    tying the stage-5 inventory to THIS run's
    verified archive: a prior archive's leftovers
    live under a different subfolder and are never
    inventoried), with a zip-slip guard: the
    absolute-path / drive-letter name checks run on
    EVERY entry including directory entries, and
    every non-directory entry's resolved target
    must stay inside the extraction dir; any
    violation fails the whole extraction closed.
    Only entries that passed validation are ever
    extracted. Also bounded by file count and
    total bytes.
    A '.7z' archive branches to extract_7z_archive
    (stdlib zipfile cannot read 7z); any other
    non-'.zip' format fails closed as unsupported.
    Returns {extract_dir, extract_approach, error,
    extractor, extractor_checked}."""
    out = {"extract_dir": None, "error": None,
           "extractor": None, "extractor_checked": [],
           "extract_approach": (
               "fresh per-run subfolder inside "
               "staging: extracted/<archive-stem>-"
               "<sha256-prefix>; the stage-5 "
               "inventory covers only this archive's "
               "contents")}
    stem = Path(str(archive_path)).stem or "archive"
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", stem)
    prefix_src = str(archive_sha256 or "")
    prefix = re.sub(r"[^A-Za-z0-9]", "",
                    prefix_src)[:12] or "unknownsha"
    dest = (STAGING_DIR / EXTRACT_DIRNAME
            / ("%s-%s" % (stem, prefix)))
    log("  extraction approach: %s"
        % out["extract_approach"])
    log("  extraction dir (this run only): %s" % dest)
    try:
        dest.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        out["error"] = "cannot create extract dir: %r" % (e,)
        return out
    dest_resolved = dest.resolve()
    out["extract_dir"] = str(dest)
    suffix = Path(str(archive_path)).suffix.lower()
    if suffix == ".7z":
        return extract_7z_archive(
            archive_path, dest, dest_resolved, out)
    if suffix != ".zip":
        out["error"] = ("unsupported archive format "
                        "%r; extraction not-run "
                        "(fail-closed)" % (suffix,))
        return out
    try:
        zf = zipfile.ZipFile(str(archive_path))
    except Exception as e:
        out["error"] = "archive is not a readable zip: %r" % (e,)
        return out
    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_EXTRACT_FILES:
            out["error"] = (
                "archive has %d entries > cap %d; "
                "extraction refused"
                % (len(infos), MAX_EXTRACT_FILES))
            return out
        total = 0
        validated = []
        for info in infos:
            total += max(0, info.file_size)
            if total > MAX_EXTRACT_TOTAL_BYTES:
                out["error"] = (
                    "archive uncompressed size exceeds "
                    "cap %d bytes; extraction refused"
                    % MAX_EXTRACT_TOTAL_BYTES)
                return out
            name = info.filename.replace("\\", "/")
            # Name checks run on EVERY entry,
            # including directory entries, BEFORE
            # any skip: an absolute or drive-letter
            # name fails the whole archive closed.
            if name.startswith("/") \
                    or re.match(r"^[A-Za-z]:", name):
                out["error"] = (
                    "zip entry with absolute path "
                    "rejected (zip-slip guard): %r"
                    % (info.filename,))
                return out
            if not name or name.endswith("/"):
                # Pure directory entry: the name
                # checks above have passed, so the
                # resolved-target commonpath check
                # is the only check skipped for it.
                validated.append(info)
                continue
            target = (dest / name).resolve()
            try:
                inside = os.path.commonpath(
                    [str(dest_resolved), str(target)]) \
                    == str(dest_resolved)
            except Exception:
                inside = False
            if not inside:
                out["error"] = (
                    "zip entry escapes the extraction "
                    "dir (zip-slip guard): %r"
                    % (info.filename,))
                return out
            validated.append(info)
        for i, info in enumerate(validated):
            if deadline_hit():
                out["error"] = ("soft deadline hit "
                                "during extraction")
                return out
            zf.extract(info, str(dest))
            progress("extract", i + 1, len(validated),
                     info.filename)
    return out


def read_text_bounded(path, max_bytes=MAX_INI_BYTES):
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


def inventory_tree(root):
    """Inventory one extracted tree: every DLL with
    its size, OptiScaler.ini presence + the
    Fsr4ForceEnableInt8 line if readable, the target
    upscaler DLL, and any FSR-related DLLs. Bounded
    by the soft deadline; a deadline stop marks the
    inventory incomplete (verdict must fail closed)."""
    inv = {"root": str(root), "complete": True,
           "file_count": 0, "dlls": [],
           "target_dlls": [], "fsr_related_dlls": [],
           "optiscaler_dlls": [], "inis": [],
           "force_enable_lines": [], "walk_errors": []}
    root = Path(root)
    if not root.is_dir():
        inv["complete"] = False
        return inv

    def _inv_walk_error(e):
        inv["complete"] = False
        inv["walk_errors"].append(repr(e))
        note_truncation(
            "extracted-tree inventory walk error "
            "under %s: %r" % (root, e))
        log("  inventory walk error under %s: %r "
            "(inventory marked incomplete)"
            % (root, e))

    for dirpath, dirnames, filenames in os.walk(
            root, onerror=_inv_walk_error):
        dirnames.sort()
        for fn in sorted(filenames):
            if deadline_hit():
                inv["complete"] = False
                note_truncation(
                    "extracted-tree inventory stopped "
                    "at soft deadline under %s" % root)
                return inv
            inv["file_count"] += 1
            full = Path(dirpath) / fn
            low = fn.lower()
            if low.endswith(".dll"):
                entry = {"path": str(full),
                         "size": file_size_or_none(full)}
                inv["dlls"].append(entry)
                if low == TARGET_DLL_NAME:
                    inv["target_dlls"].append(entry)
                if "fidelityfx" in low or "fsr" in low \
                        or "ffx" in low:
                    inv["fsr_related_dlls"].append(entry)
                if low in OPTISCALER_DLL_NAMES:
                    inv["optiscaler_dlls"].append(entry)
            if low == OPTISCALER_INI_NAME.lower():
                inv["inis"].append(str(full))
                text = read_text_bounded(full)
                if text is not None:
                    for ln in text.splitlines():
                        if TARGET_FORCE_ENABLE_KEY.lower() \
                                in ln.lower():
                            inv["force_enable_lines"].append(
                                {"ini": str(full),
                                 "line": ln.strip()})
    return inv


# ---------------- deep rescan of the 3 truncated trees ----------------

def deep_rescan_tree(tree):
    """Deep-rescan ONE Gate-1-truncated tree for the
    target DLL and OptiScaler files. Raised but still
    bounded: at most DEEP_MAX_FILES_PER_TREE files,
    depth <= DEEP_MAX_DEPTH. Any truncation (cap,
    depth is a bound not a truncation, deadline) is
    logged and recorded; a still-truncated tree keeps
    the verdict indeterminate FOR THAT TREE."""
    res = {"tree": tree, "exists": False,
           "files_seen": 0, "truncated": False,
           "truncation_reason": None,
           "target_dlls": [], "inis": [],
           "optiscaler_dlls": [], "walk_errors": []}
    root = Path(tree)
    if not root.is_dir():
        log("  deep rescan: tree absent: %s" % tree)
        return res
    res["exists"] = True

    def _rescan_walk_error(e):
        res["truncated"] = True
        res["truncation_reason"] = (
            "walk error (unlistable subtree): %r" % (e,))
        res["walk_errors"].append(repr(e))
        note_truncation(
            "deep rescan walk error: %s: %r" % (tree, e))
        log("  deep rescan walk error (%s): %r "
            "(tree marked truncated / indeterminate)"
            % (tree, e))

    for dirpath, dirnames, filenames in os.walk(
            root, onerror=_rescan_walk_error):
        rel = Path(dirpath).relative_to(root)
        depth = len(rel.parts)
        if depth >= DEEP_MAX_DEPTH:
            dirnames[:] = []
        dirnames.sort()
        for fn in sorted(filenames):
            if res["files_seen"] >= DEEP_MAX_FILES_PER_TREE:
                res["truncated"] = True
                res["truncation_reason"] = (
                    "file cap %d reached"
                    % DEEP_MAX_FILES_PER_TREE)
                note_truncation(
                    "deep rescan capped at %d files: %s"
                    % (DEEP_MAX_FILES_PER_TREE, tree))
                log("  deep rescan TRUNCATED (%s): %s"
                    % (res["truncation_reason"], tree))
                return res
            if deadline_hit():
                res["truncated"] = True
                res["truncation_reason"] = (
                    "soft deadline reached")
                note_truncation(
                    "deep rescan stopped at soft "
                    "deadline: %s" % tree)
                log("  deep rescan TRUNCATED (deadline): "
                    "%s" % tree)
                return res
            res["files_seen"] += 1
            low = fn.lower()
            full = str(Path(dirpath) / fn)
            if low == TARGET_DLL_NAME:
                res["target_dlls"].append(
                    {"path": full,
                     "size": file_size_or_none(full)})
            elif low == OPTISCALER_INI_NAME.lower():
                res["inis"].append(full)
            elif low in OPTISCALER_DLL_NAMES:
                res["optiscaler_dlls"].append(full)
        progress("deep-rescan", res["files_seen"],
                 DEEP_MAX_FILES_PER_TREE, tree)
    return res


# ---------------- verdict ----------------

def build_verdict(dl, inv, deep, gpu_verdicts,
                  extract_error=None):
    """Fail-closed verdict. 'staged' ONLY if the
    archive was verified (exact size + SHA-256), the
    extraction succeeded, and the extracted-tree
    inventory is complete. Separately reports whether
    the force-enable prerequisites are now assemblable
    FROM STAGING (OptiScaler files + upscaler DLL
    present in the extracted staging tree) -- this
    script performs NO install, so assemblable never
    means installed. A still-truncated deep-rescan
    tree makes the verdict indeterminate FOR THAT
    TREE (recorded per tree; it does not by itself
    unstage a verified staging, but it is never
    hidden). The INT8 caveat is carried verbatim."""
    problems = []
    if dl.get("error"):
        problems.append("archive not verified: %s"
                        % dl["error"])
    if extract_error:
        problems.append("extraction not-run: %s"
                        % extract_error)
    if not dl.get("sha256") or dl.get("size") is None:
        problems.append("archive SHA-256 / size missing")
    if inv is None:
        problems.append("no extraction inventory")
    elif not inv.get("complete"):
        problems.append("extracted-tree inventory "
                        "incomplete")
    optiscaler_in_staging = bool(
        inv and (inv["inis"] or inv["optiscaler_dlls"]))
    target_in_staging = bool(inv and inv["target_dlls"])
    assemblable = bool(optiscaler_in_staging
                       and target_in_staging)
    truncated_trees = [d["tree"] for d in deep
                       if d.get("truncated")]
    deep_indeterminate = [
        {"tree": d["tree"],
         "reason": d.get("truncation_reason")}
        for d in deep if d.get("truncated")]
    if problems:
        status = "blocked"
        verdict = ("not-run: prerequisite staging "
                   "failed: " + "; ".join(problems)
                   + " [%s: %s]"
                   % ("target_dll_int8_identity",
                      TARGET_DLL_INT8_CAVEAT))
    else:
        status = "staged"
        verdict = (
            "staged: OptiScaler archive verified "
            "(exact size + SHA-256), extracted and "
            "inventoried in staging only (%s); "
            "force-enable prerequisites assemblable "
            "from staging: %s (OptiScaler files in "
            "staging: %s; %s in staging: %s); NO "
            "install was performed, nothing was "
            "written outside staging, nothing was "
            "launched [%s: %s]"
            % (STAGING_DIR, assemblable,
               optiscaler_in_staging, TARGET_DLL_NAME,
               target_in_staging,
               "target_dll_int8_identity",
               TARGET_DLL_INT8_CAVEAT))
        if truncated_trees:
            verdict += (
                "; deep-rescan indeterminate for "
                "still-truncated tree(s): %s"
                % ("; ".join(truncated_trees)))
    return {
        "status": status,
        "verdict": verdict,
        "problems": problems,
        "assemblable_from_staging": assemblable,
        "optiscaler_in_staging": optiscaler_in_staging,
        "target_dll_in_staging": target_in_staging,
        "deep_indeterminate_trees": deep_indeterminate,
        "target_dll_int8_caveat": TARGET_DLL_INT8_CAVEAT,
        "target_dll_int8_identity":
            TARGET_DLL_INT8_IDENTITY,
        "gpu_5700_verified": bool(
            gpu_verdicts.get("5700"))}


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
            "item": "4b-stage2-gate1b",
            "status": "blocked",
            "verdict": ("not-run: RESULT_JSON serialise "
                        "error: %s [%s: %s]"
                        % (first_err,
                           "target_dll_int8_identity",
                           TARGET_DLL_INT8_CAVEAT)),
            "target_dll_int8_caveat":
                TARGET_DLL_INT8_CAVEAT}))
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


# ---------------- main ----------------

def main():
    log("=== FSR GATE 1b PREREQUISITE STAGING "
        "(item 4b Stage 2 Gate 1b, v1) ===")
    log("  This run stages prerequisites ONLY: it "
        "downloads one verified OptiScaler release "
        "archive into staging, extracts and "
        "inventories it there, and deep-rescans the "
        "3 Gate-1-truncated trees. It installs "
        "nothing, writes nothing outside staging, "
        "and launches nothing.")
    progress("gate1b", 0, TOTAL_STAGES, "start")

    # ---- stage 1: LM Studio gate (fail-closed) ----
    lm_status, lm_detail = lm_loaded_models()
    if lm_status == "loaded":
        log("ABORT (clean negative): LM Studio has "
            "loaded models %s -- staging will not run "
            "alongside a loaded model." % (lm_detail,))
        emit_result({"item": "4b-stage2-gate1b",
                     "status": "aborted",
                     "verdict": ("not-run: LM Studio "
                                 "gate: model loaded: "
                                 "%s [%s: %s]"
                                 % (lm_detail,
                                    "target_dll_int8_identity",
                                    TARGET_DLL_INT8_CAVEAT)),
                     "target_dll_int8_caveat":
                         TARGET_DLL_INT8_CAVEAT,
                     "gpu_state_start": None,
                     "gpu_state_end": None})
        log("=== FSR GATE 1b DONE (aborted: LM Studio "
            "model loaded) ===")
        return 0
    if lm_status == "indeterminate":
        log("ABORT (blocked, gate indeterminate): "
            "LM Studio model state could not be "
            "established -- %s. Staging not run."
            % (lm_detail,))
        emit_result({"item": "4b-stage2-gate1b",
                     "status": "blocked",
                     "verdict": ("not-run: LM Studio "
                                 "gate indeterminate: "
                                 "%s [%s: %s]"
                                 % (lm_detail,
                                    "target_dll_int8_identity",
                                    TARGET_DLL_INT8_CAVEAT)),
                     "target_dll_int8_caveat":
                         TARGET_DLL_INT8_CAVEAT,
                     "gpu_state_start": None,
                     "gpu_state_end": None})
        log("=== FSR GATE 1b DONE (blocked: LM Studio "
            "gate indeterminate) ===")
        return 0
    log("  LM Studio loaded models: none (gate "
        "positively clear)")
    progress("gate1b", 1, TOTAL_STAGES, "lm-gate-clear")
    try:
        return _stages_2_to_7()
    except Exception as e:
        log("ABORT (blocked): unhandled error in "
            "stages 2-7: %r" % (e,))
        try:
            gpu_end_crash = log_gpu_state(
                "end (crash guard)")
        except Exception as ge:
            gpu_end_crash = (
                "unavailable: end GPU state sample "
                "failed in crash guard: %r" % (ge,))
            log("  crash guard: %s" % gpu_end_crash)
        emit_result({"item": "4b-stage2-gate1b",
                     "status": "blocked",
                     "verdict": ("not-run: error in "
                                 "stages 2-7: %r [%s: %s]"
                                 % (e,
                                    "target_dll_int8_identity",
                                    TARGET_DLL_INT8_CAVEAT)),
                     "target_dll_int8_caveat":
                         TARGET_DLL_INT8_CAVEAT,
                     "gpu_state_start": GPU_STATE_START,
                     "gpu_state_end": gpu_end_crash})
        log("=== FSR GATE 1b DONE (blocked: error in "
            "stages 2-7) ===")
        return 0


def _stages_2_to_7():
    # ---- stage 2: environment + devices + GPU start --
    global GPU_STATE_START
    env_info = print_env_header()
    gpu_start = log_gpu_state("start")
    GPU_STATE_START = gpu_start
    log("=== DEVICES (by name, read-only routes) ===")
    gpu_devices, gpu_verdicts = enumerate_gpus(env_info)
    progress("gate1b", 2, TOTAL_STAGES, "env+devices")

    # ---- stage 3: resolve the latest release ----
    log("=== OPTISCALER RELEASE (GitHub API) ===")
    rel = resolve_release()
    log("  repo: %s" % GITHUB_REPO)
    log("  release tag: %s" % rel["tag"])
    log("  asset candidates: %s" % rel["candidates"])
    log("  picked asset: %s (expected size from API "
        "metadata: %s)" % (rel["asset_name"],
                           rel["expected_size"]))
    log("  expected SHA-256 (GitHub API digest): %s"
        % (rel["expected_sha256"],))
    if rel["error"]:
        log("  release resolution FAILED (fail-closed, "
            "no download): %s" % rel["error"])
    progress("gate1b", 3, TOTAL_STAGES, "release-resolved")

    # ---- stage 4: download / reuse into staging ----
    dl = {"path": None, "size": None, "sha256": None,
          "reused": False, "error": rel["error"] or
          "download not attempted"}
    if not rel["error"] and not deadline_hit():
        log("=== DOWNLOAD (staging only) ===")
        log("  staging dir: %s" % STAGING_DIR)
        dl = download_archive(rel)
        if dl["error"]:
            log("  download FAILED (fail-closed): %s"
                % dl["error"])
        else:
            log("  archive: %s (%s bytes, reused=%s)"
                % (dl["path"], dl["size"], dl["reused"]))
            log("  SHA-256: %s" % dl["sha256"])
    elif deadline_hit():
        dl["error"] = "soft deadline hit before download"
    progress("gate1b", 4, TOTAL_STAGES, "download")

    # ---- stage 5: extract + inventory staging ----
    inv = None
    extract_error = None
    extract_dir = None
    extract_approach = None
    extract_extractor = None
    if not dl["error"] and dl["path"]:
        log("=== EXTRACT + INVENTORY (staging only) ===")
        ext = extract_archive(dl["path"], dl["sha256"])
        extract_error = ext["error"]
        extract_dir = ext["extract_dir"]
        extract_approach = ext["extract_approach"]
        extract_extractor = ext.get("extractor")
        log("  extract dir (this run's archive only): "
            "%s" % extract_dir)
        log("  extract approach: %s" % extract_approach)
        if extract_error:
            log("  extraction FAILED / not-run "
                "(fail-closed): %s" % extract_error)
        else:
            inv = inventory_tree(ext["extract_dir"])
            log("  extracted files: %d (inventory "
                "complete=%s)"
                % (inv["file_count"], inv["complete"]))
            log("  DLLs in staging (%d): %s"
                % (len(inv["dlls"]), inv["dlls"]))
            log("  OptiScaler.ini in staging: %s"
                % (inv["inis"] or "none"))
            log("  %s line(s) as found: %s"
                % (TARGET_FORCE_ENABLE_KEY,
                   inv["force_enable_lines"] or "none"))
            log("  %s in staging: %s"
                % (TARGET_DLL_NAME,
                   inv["target_dlls"] or "none"))
            log("  FSR-related DLLs in staging: %s"
                % (inv["fsr_related_dlls"] or "none"))
            log("  NOTE: %s. Any follow-up must treat "
                "a found DLL's INT8 identity as "
                "unverified until a version/source "
                "check is done."
                % TARGET_DLL_INT8_CAVEAT)
    progress("gate1b", 5, TOTAL_STAGES, "extract+inventory")

    # ---- stage 6: deep rescan of the 3 trees ----
    log("=== DEEP RESCAN (only the 3 Gate-1-truncated "
        "trees; cap %d files/tree, depth <= %d) ==="
        % (DEEP_MAX_FILES_PER_TREE, DEEP_MAX_DEPTH))
    deep = []
    for tree in DEEP_RESCAN_TREES:
        if deadline_hit():
            note_truncation(
                "deep rescan not run (soft deadline): "
                "%s" % tree)
            deep.append({"tree": tree, "exists": False,
                         "files_seen": 0, "truncated": True,
                         "truncation_reason":
                             "soft deadline before rescan",
                         "target_dlls": [], "inis": [],
                         "optiscaler_dlls": []})
            continue
        r = deep_rescan_tree(tree)
        deep.append(r)
        log("  tree: %s (exists=%s, files seen=%d, "
            "truncated=%s)"
            % (tree, r["exists"], r["files_seen"],
               r["truncated"]))
        log("    %s: %s" % (TARGET_DLL_NAME,
                            r["target_dlls"] or "none"))
        log("    OptiScaler.ini: %s; OptiScaler DLLs: %s"
            % (r["inis"] or "none",
               r["optiscaler_dlls"] or "none"))
        if r["truncated"]:
            log("    INDETERMINATE for this tree: "
                "still truncated (%s); absence cannot "
                "be asserted for it"
                % r["truncation_reason"])
    progress("gate1b", 6, TOTAL_STAGES, "deep-rescan")

    # ---- stage 7: verdict ----
    v = build_verdict(dl, inv, deep, gpu_verdicts,
                      extract_error)
    gpu_end = log_gpu_state("end")
    progress("gate1b", 7, TOTAL_STAGES, "verdict")
    log("=== GATE 1b VERDICT ===")
    log("VERDICT %s" % v["verdict"])
    log("  Assemblable from staging (no install "
        "performed): %s" % v["assemblable_from_staging"])

    summary = {
        "item": "4b-stage2-gate1b",
        "version": "v1-prereq-staging",
        "status": v["status"],
        "verdict": v["verdict"],
        "problems": v["problems"],
        "release_tag": rel["tag"],
        "asset_name": rel["asset_name"],
        "asset_candidates": rel["candidates"],
        "asset_all_names": rel["all_asset_names"],
        "asset_plausible_candidates": rel["plausible"],
        "expected_size": rel["expected_size"],
        "expected_sha256": rel["expected_sha256"],
        "asset_digest": rel["digest"],
        "archive_format": (
            Path(dl["path"]).suffix.lower()
            if dl["path"] else (
                Path(rel["asset_name"]).suffix.lower()
                if rel["asset_name"] else None)),
        "download_url": rel["download_url"],
        "release_error": rel["error"],
        "archive_path": dl["path"],
        "archive_size": dl["size"],
        "archive_sha256": dl["sha256"],
        "archive_reused": dl["reused"],
        "download_error": dl["error"],
        "extract_error": extract_error,
        "extract_dir": extract_dir,
        "extract_approach": extract_approach,
        "extract_extractor": extract_extractor,
        "staging_dir": str(STAGING_DIR),
        "staging_inventory": inv,
        "assemblable_from_staging":
            v["assemblable_from_staging"],
        "optiscaler_in_staging":
            v["optiscaler_in_staging"],
        "target_dll_in_staging":
            v["target_dll_in_staging"],
        "target_dll_int8_caveat":
            TARGET_DLL_INT8_CAVEAT,
        "target_dll_int8_identity":
            TARGET_DLL_INT8_IDENTITY,
        "deep_rescan": deep,
        "deep_indeterminate_trees":
            v["deep_indeterminate_trees"],
        "scan_truncated": bool(SCAN_TRUNCATIONS),
        "truncation_detail": list(SCAN_TRUNCATIONS),
        "gpu_devices": gpu_devices,
        "gpu_5700_evidence": gpu_verdicts.get("5700", []),
        "gpu_9070_evidence": gpu_verdicts.get("9070", []),
        "gpu_5700_quarantined": gpu_verdicts.get(
            "5700_quarantined", []),
        "gpu_9070_quarantined": gpu_verdicts.get(
            "9070_quarantined", []),
        "gpu_5700_verified": v["gpu_5700_verified"],
        "gpu_state_start": gpu_start,
        "gpu_state_end": gpu_end,
        "elapsed_s": round(elapsed(), 1),
        "mutations": ("staging only: staging folder "
                      "created if missing; archive "
                      ".part -> verified final and "
                      "extraction subfolder inside "
                      "staging; no game folder written, "
                      "no install, no launch")}
    emit_result(summary)
    log("=== FSR GATE 1b PREREQUISITE STAGING DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
