# llama-cpp-toolchain-check.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) rolling
# queue, item 10 (llama.cpp from-source build) --
# TOOLCHAIN CHECK FIRST stage only.
#
# WHY THIS JOB EXISTS: items 3b/3c are blocked on
# the lemonade prebuilt llama.cpp, whose draft-mtp
# path crashes. Item 10's pivot is to build
# llama.cpp from upstream source on Cory's PC --
# Vulkan backend first (the 5700 XT's proven road),
# ROCm backend second. Before any build script is
# written, this check answers ONE question with
# evidence: can this PC build llama.cpp from
# source, per backend, and if not, exactly which
# prerequisite is missing?
#
# WHAT THIS JOB DOES: checks and logs, each with a
# found path + bounded version output or an
# explicit not-found:
#   - git (git --version), plus whether a llama.cpp
#     checkout already exists in bounded, NAMED
#     candidate locations under D:\YourProject and
#     the user's home (searched locations are
#     logged; there are NO unbounded disk walks --
#     the only scans beyond exact candidate paths
#     are single-level, capped listings of those
#     two roots looking for llama-named folders).
#   - cmake (cmake --version).
#   - a C++ build system + compiler: ninja and/or
#     MSBuild / Visual Studio (vswhere if present,
#     cl.exe on PATH or under a VS install).
#   - Python (this interpreter + python/py on PATH).
#   - Vulkan SDK / headers / tools (VULKAN_SDK env,
#     C:\VulkanSDK installs, glslc and
#     glslangValidator) -- needed for the Vulkan
#     backend.
#   - ROCm/HIP toolchain presence relevant to a
#     HIP backend build (hipcc presence + version,
#     searched the way prior scripts in this folder
#     search: the project venvs' _rocm_sdk_core
#     trees, PLUS system HIP SDK locations; the two
#     origins are labeled separately because a venv
#     hipcc is not by itself a standalone HIP SDK
#     for a CMake HIP-language build).
#   - disk space on the likely build drive and CPU
#     core count (build feasibility context).
#
# WHAT THIS JOB NEVER DOES: no clone, no build, no
# downloads, no network beyond the localhost LM
# Studio gate check, no process killing, no writes
# outside this job's own console output (it writes
# NO files at all), subprocess.run only (argv-form,
# stdin DEVNULL, bounded timeouts).
#
# VERDICT: per-backend readiness -- Vulkan build
# READY / NOT READY and ROCm build READY / NOT
# READY, each NOT READY naming every missing
# prerequisite; the overall verdict string states
# exactly what the follow-up build script would
# need. A missing tool is an honest not-ready with
# evidence, never a guess. An existing llama.cpp
# checkout is NOT a prerequisite (the follow-up
# would clone); it is recorded because it changes
# what the follow-up needs to do.
#
# READINESS RULES (stated up front, applied as
# written):
#   Common (both backends): git, cmake, Python, a
#   usable compiler+generator (cl.exe found on PATH
#   or under a VS install's VC Tools, or MSBuild
#   under a VS install; ninja strengthens the
#   options but is not required when a VS generator
#   exists), and >= 10 GB free on the build drive
#   (D: if present, else the home drive) -- a
#   llama.cpp clone + two backend builds need real
#   room; the actual free figure is logged either
#   way.
#   Vulkan additionally: a Vulkan SDK layout --
#   vulkan headers (Include\vulkan\vulkan.h) and
#   the import library (Lib\vulkan-1.lib) under
#   VULKAN_SDK or a C:\VulkanSDK install -- AND a
#   shader compiler (glslc or glslangValidator).
#   ROCm additionally: a SYSTEM hipcc (a HIP SDK
#   installation outside the project venvs) whose
#   --version runs. Venv-only hipcc is recorded as
#   partial evidence and does NOT make ROCm READY:
#   llama.cpp's CMake HIP build expects a HIP SDK
#   (hipconfig, headers, libraries) rooted at the
#   hipcc it finds, and whether the venv tree can
#   serve as one is a build-time experiment, not a
#   readiness fact.
#
# House rules: LM Studio gate fail-closed, copied
# from item 9's int4-fused-gemm.py (clear ONLY on a
# well-formed 200 listing no loaded model, or a
# definitive connection-refused on 127.0.0.1:1298;
# indeterminate aborts clean) -- kept even though
# this check needs no GPU, for consistency across
# the queue; environment header (OS, python, script
# name+size, candidate venvs); GPU clock/power
# sampling attempt at start and end with
# unavailable reported in-band (no amdsmi/rocm-smi
# in the venvs is the known state); PROGRESS lines
# (label/done/total/value); soft deadline 1200 s,
# well under the 7200 s Joe Link agent hard cap;
# RESULT_JSON emitted on every exit path;
# stdlib-only; ASCII only.
import json
import os
import platform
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
TOTAL_STAGES = 10
SOFT_DEADLINE_S = 1200
TOOL_TIMEOUT_S = 60
START = time.time()
GPU_STATE_START = None

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
TEST_ROOT = BASE / "gfx1010-test"
TEST_VENV = TEST_ROOT / "venv-gfx1010"

CANDIDATE_VENVS = [
    BASE / "venv-rocm10",
    TEST_VENV,
    BASE / "igpu-test" / "venv-igpu",
]

# Bounded hipcc candidate locations inside a venv
# (existence probe in the env header; the ROCm
# stage runs the authoritative search + version).
HIPCC_CANDIDATE_RELS = [
    r"Lib\site-packages\_rocm_sdk_core\bin\hipcc.exe",
    r"Lib\site-packages\_rocm_sdk_core\bin\hipcc.bat",
    r"Scripts\hipcc.exe",
    r"Scripts\hipcc.bat",
]

USERPROFILE = Path(os.environ.get(
    "USERPROFILE", r"C:\Users\Cory"))
YOURPROJECT = Path(r"D:\YourProject")

# Bounded, NAMED llama.cpp checkout candidates.
# Exact paths only; each is stat'ed, never walked.
CHECKOUT_CANDIDATES = [
    YOURPROJECT / "llama.cpp",
    YOURPROJECT / "llama-cpp",
    YOURPROJECT / "moe-arm2" / "llama.cpp",
    YOURPROJECT / "moe-arm2" / "fork",
    YOURPROJECT / "gpu-driver-research" / "llama.cpp",
    USERPROFILE / "llama.cpp",
    USERPROFILE / "source" / "repos" / "llama.cpp",
    USERPROFILE / "Documents" / "llama.cpp",
]
# Roots whose TOP LEVEL ONLY (single directory
# listing, capped) is also scanned for llama-named
# folders, so a checkout under a slightly different
# name is still found with evidence.
CHECKOUT_SCAN_ROOTS = [YOURPROJECT, USERPROFILE]
CHECKOUT_SCAN_CAP = 200

MIN_FREE_GB = 10.0


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=llama-cpp-toolchain-check "
          "done=%d total=%d value=%s" % (done, total, value),
          flush=True)


def deadline_hit():
    return time.time() - START > SOFT_DEADLINE_S


def file_size_or_none(path):
    try:
        return Path(path).stat().st_size
    except Exception:
        return None


def run_capture(exe, args, timeout_s):
    """argv-form only; stdin DEVNULL; bounded
    timeout via subprocess.run (the only child
    mechanism in this job). Returns (rc, output)."""
    try:
        p = subprocess.run(
            [str(exe)] + list(args), capture_output=True,
            text=True, stdin=subprocess.DEVNULL,
            timeout=timeout_s)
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


def first_line(text, limit=300):
    for ln in (text or "").splitlines():
        if ln.strip():
            return ln.strip()[:limit]
    return ""


def check_tool(name, exe, args, timeout_s=TOOL_TIMEOUT_S):
    """Run one bounded version probe and log it.
    Returns a dict: found path (or None), rc, and
    the first output line as the version evidence."""
    if exe is None:
        log("  %s: NOT FOUND (not on PATH, no candidate "
            "path exists)" % name)
        return {"name": name, "path": None, "rc": None,
                "version_line": None}
    rc, out = run_capture(exe, args, timeout_s)
    line = first_line(out)
    log("  %s: %s" % (name, exe))
    log("    $ %s %s -> rc=%s" % (exe, " ".join(args), rc))
    if line:
        log("    version: %s" % line)
    else:
        log("    version: (no output) raw=%s"
            % (out or "")[:200])
    return {"name": name, "path": str(exe), "rc": rc,
            "version_line": line or None,
            "output_head": (out or "")[:500]}


def tool_ok(tool):
    """A tool counts toward readiness ONLY on probe
    evidence: a located path AND rc == 0 AND a
    non-empty version line. Mere presence on disk
    (a path with a failed or empty probe) does NOT
    satisfy any readiness rule."""
    return bool(tool and tool.get("path")
                and tool.get("rc") == 0
                and tool.get("version_line"))


# ---------------- LM Studio gate ----------------
# Copied from item 9's int4-fused-gemm.py, which
# carries the fixed fail-closed version.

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


def hipcc_existence_probe():
    """Bounded existence-only probe of the known
    hipcc locations in the candidate venvs (env
    header record; the ROCm stage is authoritative
    and adds --version evidence + system SDKs)."""
    lines = []
    for v in CANDIDATE_VENVS:
        for rel in HIPCC_CANDIDATE_RELS:
            p = v / rel
            lines.append("    hipcc candidate: %s "
                         "(present=%s)"
                         % (p, p.is_file()))
    return lines


def print_env_header():
    log("=== ENVIRONMENT ===")
    log("  os: %s" % platform.platform())
    try:
        log("  win32_ver: %s" % (platform.win32_ver(),))
    except Exception as e:
        log("  win32_ver: unavailable: %r" % (e,))
    log("  python (this script, stdlib only): %s (%s)"
        % (sys.version.split()[0], sys.executable))
    log("  script (input file): %s (%s bytes)"
        % (os.path.abspath(__file__),
           file_size_or_none(__file__)))
    log("  candidate venvs (existence only; context "
        "for the ROCm stage's venv hipcc search):")
    for v in CANDIDATE_VENVS:
        py = v / "Scripts" / "python.exe"
        log("    venv: %s (present=%s, python=%s)"
            % (v, v.is_dir(),
               py if py.is_file() else "missing"))
    log("  hipcc existence probe (bounded, venv "
        "candidates only):")
    for ln in hipcc_existence_probe():
        log(ln)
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
    log("  GPUs expected on this PC include the AMD "
        "Radeon RX 5700 XT (gfx1010, RDNA1) and the "
        "RX 9070 XT; this check runs NO GPU compute "
        "and verifies no device -- it inventories "
        "build tools only.")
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
    """Emit RESULT_JSON; on serialise failure fall
    back to a minimal line so this job never dies
    silently."""
    try:
        log("RESULT_JSON " + json.dumps(summary))
        return
    except Exception as e:
        log("  emit_result: full summary failed to "
            "serialise: %r" % (e,))
    try:
        log("RESULT_JSON " + json.dumps({
            "item": "10-toolchain-check",
            "status": "blocked",
            "verdict": ("not-run: RESULT_JSON serialise "
                        "error in parent")}))
    except Exception:
        print("RESULT_JSON status=blocked "
              "verdict=not-run: emit_result failed",
              flush=True)


# ---------------- stage: git + existing checkout ----------------

def describe_checkout(path):
    """Evidence that a candidate path is (or is not)
    a llama.cpp checkout: directory presence plus
    the marker files a real checkout carries. Stats
    only -- no file contents are read, nothing is
    walked."""
    p = Path(path)
    info = {"path": str(p), "is_dir": p.is_dir(),
            "has_cmakelists": (p / "CMakeLists.txt").is_file(),
            "has_git_dir": (p / ".git").is_dir()
            or (p / ".git").is_file(),
            "has_ggml_dir": (p / "ggml").is_dir(),
            "has_llama_cli_src": (p / "tools").is_dir()
            or (p / "examples").is_dir()}
    info["looks_like_checkout"] = bool(
        info["is_dir"] and info["has_cmakelists"]
        and (info["has_ggml_dir"] or info["has_git_dir"]))
    return info


def check_git_and_checkout():
    log("--- git + existing llama.cpp checkout ---")
    git = check_tool("git", shutil.which("git"),
                     ["--version"])
    searched = []
    found = []
    for cand in CHECKOUT_CANDIDATES:
        info = describe_checkout(cand)
        searched.append(info)
        log("  checkout candidate: %s (is_dir=%s, "
            "CMakeLists=%s, .git=%s, ggml=%s -> "
            "checkout=%s)"
            % (info["path"], info["is_dir"],
               info["has_cmakelists"], info["has_git_dir"],
               info["has_ggml_dir"],
               info["looks_like_checkout"]))
        if info["looks_like_checkout"]:
            found.append(info)
    # Single-level, capped scans of the two named
    # roots for llama-named folders not already in
    # the candidate list. NOT a recursive walk.
    known = {str(c).lower() for c in CHECKOUT_CANDIDATES}
    for root in CHECKOUT_SCAN_ROOTS:
        log("  top-level scan (one level, cap %d): %s"
            % (CHECKOUT_SCAN_CAP, root))
        if not root.is_dir():
            log("    (root not present)")
            continue
        try:
            entries = sorted(root.iterdir(),
                             key=lambda e: e.name.lower())
        except Exception as e:
            log("    (listing failed: %r)" % (e,))
            continue
        log("    %d top-level entries examined"
            % min(len(entries), CHECKOUT_SCAN_CAP))
        for entry in entries[:CHECKOUT_SCAN_CAP]:
            if not entry.is_dir():
                continue
            if "llama" not in entry.name.lower():
                continue
            if str(entry).lower() in known:
                continue
            info = describe_checkout(entry)
            searched.append(info)
            log("  checkout candidate (scan): %s "
                "(CMakeLists=%s, .git=%s, ggml=%s -> "
                "checkout=%s)"
                % (info["path"], info["has_cmakelists"],
                   info["has_git_dir"], info["has_ggml_dir"],
                   info["looks_like_checkout"]))
            if info["looks_like_checkout"]:
                found.append(info)
    if found:
        log("  existing checkout(s): %s"
            % [f["path"] for f in found])
    else:
        log("  existing checkout: NONE in the searched "
            "locations (the follow-up build would "
            "clone upstream itself)")
    return {"git": git, "searched": searched,
            "checkouts_found": found}


# ---------------- stage: cmake / build system / python ----------

VSWHERE = Path(r"C:\Program Files (x86)\Microsoft "
               r"Visual Studio\Installer\vswhere.exe")


def vs_installations():
    """Visual Studio installs via vswhere (if
    present): all installs, and the subset carrying
    the VC C++ tools component. Returns (present,
    all_paths, vc_tool_paths, raw detail)."""
    if not VSWHERE.is_file():
        log("  vswhere: NOT FOUND at %s" % VSWHERE)
        return False, [], [], None
    log("  vswhere: %s" % VSWHERE)
    rc, out = run_capture(
        VSWHERE, ["-all", "-property", "installationPath"],
        TOOL_TIMEOUT_S)
    all_paths = [ln.strip() for ln in (out or "").splitlines()
                 if ln.strip()]
    log("    all installs (rc=%s): %s" % (rc, all_paths))
    rc2, out2 = run_capture(
        VSWHERE, ["-products", "*", "-requires",
                  "Microsoft.VisualStudio.Component."
                  "VC.Tools.x86.x64",
                  "-property", "installationPath"],
        TOOL_TIMEOUT_S)
    vc_paths = [ln.strip() for ln in (out2 or "").splitlines()
                if ln.strip()]
    log("    installs with VC Tools x86.x64 (rc=%s): %s"
        % (rc2, vc_paths))
    return True, all_paths, vc_paths, out


def cl_under_vs(vs_paths):
    """Bounded cl.exe search under VS installs:
    <install>/VC/Tools/MSVC/<ver>/bin/Hostx64/x64/
    cl.exe (plus Hostx64/x86 / Hostx86/x64). The
    MSVC version level is one capped listing."""
    hits = []
    for vs in vs_paths:
        msvc_root = Path(vs) / "VC" / "Tools" / "MSVC"
        if not msvc_root.is_dir():
            log("    no VC Tools MSVC dir under %s" % vs)
            continue
        try:
            vers = sorted(msvc_root.iterdir(),
                          key=lambda e: e.name)
        except Exception as e:
            log("    MSVC listing failed under %s: %r"
                % (vs, e))
            continue
        for ver in vers[:8]:
            for host in (r"bin\Hostx64\x64",
                         r"bin\Hostx64\x86",
                         r"bin\Hostx86\x64",
                         r"bin\Hostx86\x86"):
                p = ver / host / "cl.exe"
                if p.is_file():
                    hits.append(str(p))
                    log("    cl.exe found: %s" % p)
    return hits


def msbuild_under_vs(vs_paths):
    hits = []
    for vs in vs_paths:
        p = Path(vs) / "MSBuild" / "Current" / "Bin" \
            / "MSBuild.exe"
        if p.is_file():
            hits.append(str(p))
            log("    MSBuild.exe found: %s" % p)
    return hits


def check_build_system():
    log("--- cmake / build system / compiler / python ---")
    cmake = check_tool("cmake", shutil.which("cmake"),
                       ["--version"])
    ninja_path = shutil.which("ninja")
    ninja = None
    if ninja_path:
        ninja = check_tool("ninja", ninja_path,
                           ["--version"])
    else:
        # Bounded fallback: ninja beside cmake or in
        # a VS install is possible; PATH is the honest
        # primary evidence, so record not-found here
        # and let the VS generator carry the build.
        log("  ninja: NOT FOUND on PATH")
        ninja = {"name": "ninja", "path": None,
                 "rc": None, "version_line": None}
    vs_present, vs_all, vs_vc, _raw = vs_installations()
    cl_hits = cl_under_vs(vs_vc or vs_all)
    cl_path = shutil.which("cl")
    cl = None
    if cl_path:
        cl = check_tool("cl (on PATH)", cl_path, [])
        # cl with no args prints its banner to stderr
        # and exits nonzero by design; the banner IS
        # the version evidence, so re-probe bounded.
        rc, out = run_capture(cl_path, [], TOOL_TIMEOUT_S)
        cl["rc"] = rc
        cl["version_line"] = first_line(out) or cl.get(
            "version_line")
        log("    cl banner: %s" % cl["version_line"])
    elif cl_hits:
        log("  cl: not on PATH, but present under a "
            "VS install (usable via the VS generator "
            "/ vcvars): %s" % cl_hits[0])
        # Probe the located binary too: the banner
        # (first output line) is its probe evidence,
        # exactly as for cl on PATH above. Presence
        # alone, with no banner, does not count.
        rc, out = run_capture(cl_hits[0], [],
                              TOOL_TIMEOUT_S)
        banner = first_line(out)
        log("    cl banner (under VS, rc=%s): %s"
            % (rc, banner))
        cl = {"name": "cl", "path": cl_hits[0],
              "rc": rc, "version_line": banner or None,
              "note": "found under VS install, not PATH; "
                      "probed for its banner"}
    else:
        log("  cl: NOT FOUND (not on PATH, none under "
            "any VS install)")
        cl = {"name": "cl", "path": None, "rc": None,
              "version_line": None}
    msbuild_path = shutil.which("MSBuild.exe") \
        or shutil.which("msbuild")
    msbuild_hits = msbuild_under_vs(vs_all)
    # MSBuild gets the same bounded version probe as
    # every other tool (check_tool / run_capture),
    # and its dict carries rc + version_line.
    msbuild_candidate = msbuild_path or (
        msbuild_hits[0] if msbuild_hits else None)
    if msbuild_candidate:
        msbuild_tool = check_tool(
            "MSBuild", msbuild_candidate, ["-version"])
        msbuild = {"name": "MSBuild",
                   "path": msbuild_candidate,
                   "rc": msbuild_tool.get("rc"),
                   "version_line": msbuild_tool.get(
                       "version_line"),
                   "under_vs": msbuild_hits,
                   "on_path": msbuild_path}
    else:
        log("  MSBuild: NOT FOUND (not on PATH, none "
            "under any VS install)")
        msbuild = {"name": "MSBuild", "path": None,
                   "rc": None, "version_line": None,
                   "under_vs": msbuild_hits,
                   "on_path": msbuild_path}
    log("  MSBuild: on PATH=%s, under VS=%s, rc=%s, "
        "version=%s"
        % (msbuild_path, msbuild_hits,
           msbuild.get("rc"),
           msbuild.get("version_line")))
    clang = check_tool("clang (fallback compiler "
                       "evidence)", shutil.which("clang"),
                       ["--version"])
    log("  python (this interpreter): %s (%s)"
        % (sys.version.split()[0], sys.executable))
    py_path = shutil.which("python")
    py = None
    if py_path and os.path.abspath(py_path) != \
            os.path.abspath(sys.executable):
        py = check_tool("python (on PATH)", py_path,
                        ["--version"])
    else:
        log("  python (on PATH): %s (same interpreter "
            "as this script, or not separately probed)"
            % py_path)
        py = {"name": "python", "path": py_path,
              "rc": 0,
              "version_line": sys.version.split()[0]}
    # The `py` launcher check the header claims:
    # probe `py` on PATH with a bounded version call.
    py_launcher_path = shutil.which("py")
    if py_launcher_path:
        py_launcher = check_tool(
            "py (launcher, on PATH)", py_launcher_path,
            ["--version"])
    else:
        log("  py (launcher): NOT FOUND on PATH")
        py_launcher = {"name": "py", "path": None,
                       "rc": None, "version_line": None}
    # compiler_ready matches the READINESS RULES in
    # the header exactly: an actually located compiler
    # binary -- cl.exe found (on PATH or under a VS
    # install) WITH its probe evidence (a non-empty
    # banner/version line from the bounded probe), or
    # MSBuild located under a VS install. A vswhere
    # VC-Tools component listing alone (vs_vc), an
    # MSBuild found only on PATH, and any bare VS
    # install do NOT make compiler_ready true.
    cl_located_with_evidence = bool(
        cl.get("path") and cl.get("version_line"))
    msbuild_under_vs_located = bool(msbuild_hits)
    compiler_ready = bool(
        cl_located_with_evidence
        or msbuild_under_vs_located)
    generator_note = []
    if tool_ok(ninja):
        generator_note.append("Ninja")
    if vs_vc:
        generator_note.append("Visual Studio generator")
    log("  compiler/build readiness (common): "
        "compiler_ready=%s, generators=%s"
        % (compiler_ready, generator_note or "none"))
    return {"cmake": cmake, "ninja": ninja,
            "vswhere_present": vs_present,
            "vs_all": vs_all, "vs_with_vc_tools": vs_vc,
            "cl": cl, "cl_under_vs": cl_hits,
            "msbuild": msbuild, "clang": clang,
            "python_path_tool": py,
            "python_launcher": py_launcher,
            "python_this": sys.version.split()[0],
            "compiler_ready": compiler_ready,
            "generators": generator_note}


# ---------------- stage: Vulkan SDK ----------------

def vulkan_sdk_at(root):
    """SDK layout evidence at one root: headers,
    import library, bundled shader tools."""
    r = Path(root)
    info = {"root": str(r), "is_dir": r.is_dir(),
            "header": str(r / "Include" / "vulkan"
                          / "vulkan.h"),
            "header_present": (r / "Include" / "vulkan"
                               / "vulkan.h").is_file(),
            "lib": str(r / "Lib" / "vulkan-1.lib"),
            "lib_present": (r / "Lib"
                            / "vulkan-1.lib").is_file(),
            "glslc": str(r / "Bin" / "glslc.exe"),
            "glslc_present": (r / "Bin"
                              / "glslc.exe").is_file(),
            "glslang": str(r / "Bin"
                           / "glslangValidator.exe"),
            "glslang_present": (r / "Bin"
                                / "glslangValidator.exe"
                                ).is_file()}
    info["complete"] = bool(info["is_dir"]
                            and info["header_present"]
                            and info["lib_present"])
    return info


def check_vulkan():
    log("--- Vulkan SDK / headers / shader tools ---")
    sdk_env = os.environ.get("VULKAN_SDK")
    log("  VULKAN_SDK env: %s" % sdk_env)
    roots = []
    if sdk_env:
        roots.append(sdk_env)
    # Bounded: C:\VulkanSDK top-level installs only
    # (one capped listing), plus the env root.
    vk_root = Path(r"C:\VulkanSDK")
    if vk_root.is_dir():
        try:
            for entry in sorted(vk_root.iterdir(),
                                key=lambda e: e.name):
                if entry.is_dir() and str(entry) \
                        not in roots:
                    roots.append(str(entry))
        except Exception as e:
            log("  C:\\VulkanSDK listing failed: %r" % (e,))
    log("  SDK roots probed: %s" % (roots or "none"))
    sdks = []
    for r in roots:
        info = vulkan_sdk_at(r)
        sdks.append(info)
        log("    %s: is_dir=%s header=%s lib=%s "
            "glslc=%s glslangValidator=%s -> "
            "complete=%s"
            % (info["root"], info["is_dir"],
               info["header_present"], info["lib_present"],
               info["glslc_present"],
               info["glslang_present"], info["complete"]))
    glslc = check_tool("glslc", shutil.which("glslc"),
                       ["--version"])
    glslang = check_tool("glslangValidator",
                         shutil.which("glslangValidator"),
                         ["--version"])
    sdk_glslc = next((s for s in sdks
                      if s["glslc_present"]), None)
    sdk_glslang = next((s for s in sdks
                        if s["glslang_present"]), None)
    # SDK-Bin fallbacks are probed whenever the PATH
    # probe does not already satisfy readiness (not
    # just when PATH has no candidate), and a fallback
    # counts only under the same tool_ok rule below.
    if not tool_ok(glslc) and sdk_glslc:
        probe = check_tool("glslc (from SDK)",
                           sdk_glslc["glslc"], ["--version"])
        if tool_ok(probe) or glslc.get("path") is None:
            glslc = probe
    if not tool_ok(glslang) and sdk_glslang:
        probe = check_tool("glslangValidator (from SDK)",
                           sdk_glslang["glslang"],
                           ["--version"])
        if tool_ok(probe) or glslang.get("path") is None:
            glslang = probe
    complete_sdk = next((s for s in sdks if s["complete"]),
                        None)
    # A shader tool satisfies Vulkan readiness ONLY
    # on probe evidence: rc == 0 AND a non-empty
    # version line (tool_ok). A present-but-failing
    # glslc / glslangValidator does NOT count.
    shader_tool = bool(tool_ok(glslc)
                       or tool_ok(glslang))
    log("  Vulkan readiness pieces: complete_sdk=%s, "
        "shader_tool=%s"
        % (complete_sdk["root"] if complete_sdk else None,
           shader_tool))
    return {"vulkan_sdk_env": sdk_env, "sdks": sdks,
            "complete_sdk": complete_sdk,
            "glslc": glslc, "glslang": glslang,
            "shader_tool_present": shader_tool}


# ---------------- stage: ROCm / HIP ----------------

SYSTEM_HIP_ROOTS = [
    Path(r"C:\Program Files\AMD\ROCm"),
    Path(r"C:\Program Files\AMD\HIP SDK"),
]


def system_hipcc_candidates():
    """Bounded system HIP SDK hipcc candidates:
    <root>/<version>/bin/hipcc.exe under the two
    named AMD roots (one capped listing per root),
    plus HIP_PATH/bin/hipcc.exe when HIP_PATH is
    set. Exact paths only beyond that one level."""
    cands = []
    hip_path = os.environ.get("HIP_PATH")
    if hip_path:
        cands.append(Path(hip_path) / "bin" / "hipcc.exe")
        cands.append(Path(hip_path) / "bin" / "hipcc.bat")
    for root in SYSTEM_HIP_ROOTS:
        if not root.is_dir():
            log("    HIP SDK root not present: %s" % root)
            continue
        try:
            vers = sorted(root.iterdir(),
                          key=lambda e: e.name)
        except Exception as e:
            log("    HIP SDK root listing failed (%s): "
                "%r" % (root, e))
            continue
        for ver in vers[:16]:
            if ver.is_dir():
                cands.append(ver / "bin" / "hipcc.exe")
                cands.append(ver / "bin" / "hipcc.bat")
        direct = root / "bin" / "hipcc.exe"
        cands.append(direct)
    return cands


def find_hipcc(candidates, origin_label):
    """First present candidate wins; every candidate
    checked is logged (that list is the evidence if
    hipcc is absent)."""
    found = None
    searched = []
    for p in candidates:
        present = Path(p).is_file()
        searched.append({"path": str(p),
                         "origin": origin_label,
                         "present": present})
        log("    hipcc candidate [%s]: %s (present=%s)"
            % (origin_label, p, present))
        if found is None and present:
            found = Path(p)
    info = {"hipcc": str(found) if found else None,
            "origin": origin_label if found else None,
            "searched": searched,
            "version": None, "version_rc": None}
    if found is not None:
        rc, out = run_capture(found, ["--version"],
                              TOOL_TIMEOUT_S)
        info["version_rc"] = rc
        info["version"] = (out or "").strip()[:1000]
        log("    hipcc --version (rc=%s): %s"
            % (rc, first_line(out)))
    return info


def check_rocm():
    log("--- ROCm / HIP toolchain ---")
    log("  HIP_PATH env: %s" % os.environ.get("HIP_PATH"))
    log("  ROCM_PATH env: %s" % os.environ.get("ROCM_PATH"))
    on_path = shutil.which("hipcc")
    log("  hipcc on PATH: %s" % on_path)
    sys_info = find_hipcc(system_hipcc_candidates(),
                          "system HIP SDK")
    if sys_info["hipcc"] is None and on_path:
        probe = {"hipcc": on_path, "origin": "PATH",
                 "searched": [], "version": None,
                 "version_rc": None}
        rc, out = run_capture(on_path, ["--version"],
                              TOOL_TIMEOUT_S)
        probe["version_rc"] = rc
        probe["version"] = (out or "").strip()[:1000]
        log("    hipcc (PATH) --version (rc=%s): %s"
            % (rc, first_line(out)))
        sys_info = probe
    venv_cands = []
    for v in CANDIDATE_VENVS:
        for rel in HIPCC_CANDIDATE_RELS:
            venv_cands.append(v / rel)
        sp = v / "Lib" / "site-packages"
        if sp.is_dir():
            try:
                for p in sorted(sp.glob(
                        "_rocm_sdk*/bin/hipcc*")):
                    venv_cands.append(p)
            except Exception as e:
                log("    venv glob failed (%s): %r"
                    % (sp, e))
    venv_info = find_hipcc(venv_cands, "project venv")
    log("  ROCm readiness pieces: system hipcc=%s "
        "(version rc=%s), venv hipcc=%s"
        % (sys_info["hipcc"], sys_info["version_rc"],
           venv_info["hipcc"]))
    return {"hip_path_env": os.environ.get("HIP_PATH"),
            "rocm_path_env": os.environ.get("ROCM_PATH"),
            "system": sys_info, "venv": venv_info}


# ---------------- stage: disk + cores ----------------

def check_disk_and_cores():
    log("--- disk space + CPU cores ---")
    if os.path.isdir("D:\\"):
        build_drive_root = "D:\\"
    else:
        build_drive_root = str(USERPROFILE.anchor
                               or "C:\\")
    log("  likely build drive: %s (D: if present, "
        "else the home drive)" % build_drive_root)
    disks = {}
    for label, root in (("build", build_drive_root),
                        ("C:", "C:\\"), ("D:", "D:\\"),
                        ("home", str(USERPROFILE))):
        if root in [d["root"] for d in disks.values()]:
            continue
        try:
            usage = shutil.disk_usage(root)
        except Exception as e:
            log("  disk %s (%s): unavailable: %r"
                % (label, root, e))
            disks[label] = {"root": root, "error": "%r" % e}
            continue
        free_gb = usage.free / 1e9
        disks[label] = {"root": root,
                        "total_gb": usage.total / 1e9,
                        "free_gb": free_gb}
        log("  disk %s (%s): %.1f GB free of %.1f GB"
            % (label, root, free_gb, usage.total / 1e9))
    build_disk = disks.get("build") or {}
    cores = os.cpu_count()
    log("  CPU logical cores (os.cpu_count): %s" % cores)
    log("  NUMBER_OF_PROCESSORS env: %s"
        % os.environ.get("NUMBER_OF_PROCESSORS"))
    try:
        log("  processor: %s"
            % platform.processor())
    except Exception as e:
        log("  processor: unavailable: %r" % (e,))
    return {"disks": disks, "build_drive": build_drive_root,
            "build_free_gb": build_disk.get("free_gb"),
            "cpu_cores": cores}


# ---------------- verdict ----------------

def build_verdicts(git_chk, build, vulkan, rocm, disk):
    """Apply the readiness rules stated in the
    header, exactly as written. Returns (summary
    fields, verdict string)."""
    missing_common = []
    git = git_chk["git"]
    if not git.get("path") or git.get("rc") != 0:
        missing_common.append(
            "git (not found or --version failed)")
    cmake = build["cmake"]
    if not cmake.get("path") or cmake.get("rc") != 0:
        missing_common.append(
            "cmake (not found or --version failed)")
    if not build["compiler_ready"]:
        missing_common.append(
            "a C++ compiler + generator (no cl.exe "
            "with probe evidence on PATH or under a "
            "VS install, and no MSBuild under a VS "
            "install)")
    if not build["generators"]:
        missing_common.append(
            "a CMake generator (no working ninja on "
            "PATH -- rc == 0 with a version line -- "
            "and no Visual Studio install carrying "
            "the VC Tools component for the VS "
            "generator)")
    free = disk.get("build_free_gb")
    if free is None:
        missing_common.append(
            "disk space on the build drive could not "
            "be measured")
    elif free < MIN_FREE_GB:
        missing_common.append(
            "disk space: %.1f GB free on %s, under "
            "the %.0f GB this check requires for a "
            "clone + two backend builds"
            % (free, disk["build_drive"], MIN_FREE_GB))

    missing_vulkan = list(missing_common)
    if not vulkan["complete_sdk"]:
        missing_vulkan.append(
            "Vulkan SDK (no root with Include\\vulkan"
            "\\vulkan.h + Lib\\vulkan-1.lib; probed "
            "VULKAN_SDK=%s and C:\\VulkanSDK installs)"
            % vulkan["vulkan_sdk_env"])
    if not vulkan["shader_tool_present"]:
        missing_vulkan.append(
            "a Vulkan shader compiler (glslc or "
            "glslangValidator, on PATH or in an SDK "
            "Bin folder)")

    missing_rocm = list(missing_common)
    sys_hip = rocm["system"]
    if not sys_hip.get("hipcc"):
        note = ("a system HIP SDK hipcc (none under "
                "C:\\Program Files\\AMD\\ROCm, "
                "C:\\Program Files\\AMD\\HIP SDK, "
                "HIP_PATH, or PATH)")
        if rocm["venv"].get("hipcc"):
            note += (" -- a venv-only hipcc WAS found "
                     "at %s, which is partial evidence, "
                     "not a standalone HIP SDK"
                     % rocm["venv"]["hipcc"])
        missing_rocm.append(note)
    elif sys_hip.get("version_rc") != 0:
        missing_rocm.append(
            "a working system hipcc (%s found but "
            "--version returned rc=%s)"
            % (sys_hip["hipcc"], sys_hip.get("version_rc")))

    vulkan_ready = not missing_vulkan
    rocm_ready = not missing_rocm
    checkouts = git_chk["checkouts_found"]
    checkout_note = (
        "an existing llama.cpp checkout at %s can be "
        "reused/updated" % checkouts[0]["path"]
        if checkouts else
        "no existing checkout in the searched "
        "locations, so it must git clone upstream "
        "(network + disk, follow-up's job)")

    def ready_str(name, ready, missing):
        if ready:
            return "%s build READY" % name
        return "%s build NOT READY (missing: %s)" % (
            name, "; ".join(missing))

    v_str = ready_str("Vulkan", vulkan_ready,
                      missing_vulkan)
    r_str = ready_str("ROCm", rocm_ready, missing_rocm)
    needs = []
    if missing_vulkan:
        needs.append("for Vulkan: " + "; ".join(
            missing_vulkan))
    if missing_rocm:
        needs.append("for ROCm: " + "; ".join(
            missing_rocm))
    if not needs:
        needs.append("nothing -- both backends have "
                     "every prerequisite on evidence")
    verdict = (
        "%s; %s. The follow-up build script would "
        "need: %s. Checkout: %s. Generators available: "
        "%s; CPU cores %s; build drive %s free %s GB."
        % (v_str, r_str, "; ".join(needs),
           checkout_note,
           ", ".join(build["generators"]) or "none",
           disk.get("cpu_cores"),
           disk["build_drive"],
           ("%.1f" % free) if free is not None
           else "unknown"))
    fields = {
        "vulkan_ready": vulkan_ready,
        "rocm_ready": rocm_ready,
        "missing_common": missing_common,
        "missing_vulkan": missing_vulkan,
        "missing_rocm": missing_rocm,
        "checkouts_found": [c["path"] for c in checkouts],
    }
    return fields, verdict


# ---------------- main ----------------

def main():
    global GPU_STATE_START
    log("=== LLAMA.CPP TOOLCHAIN CHECK: item 10, "
        "toolchain-check-first stage (evidence only; "
        "no clone, no build) ===")
    log("  Vulkan backend first, ROCm backend "
        "second; per-backend READY / NOT READY with "
        "every missing prerequisite named.")
    progress(0, TOTAL_STAGES, "start")

    # ---- stage 1: LM Studio gate (fail-closed) ----
    lm_status, lm_detail = lm_loaded_models()
    if lm_status != "clear":
        verdict = ("not-run: LM Studio gate: %s: %s"
                   % (lm_status, lm_detail))
        log("ABORT: %s" % verdict)
        emit_result({"item": "10-toolchain-check",
                     "status": "aborted"
                     if lm_status == "loaded"
                     else "blocked",
                     "verdict": verdict,
                     "gpu_state_start": None,
                     "gpu_state_end": None})
        return 0
    log("  LM Studio gate: clear (no model loaded)")
    progress(1, TOTAL_STAGES, "lm-gate-clear")

    # ---- stage 2: env header + GPU state start ----
    env = print_env_header()
    GPU_STATE_START = log_gpu_state("start")
    progress(2, TOTAL_STAGES, "env-header-done")

    def deadline_abort(stage_name, partial):
        verdict = ("not-run: soft deadline %ds hit "
                   "at stage %s; checks so far are in "
                   "the log, no verdict built"
                   % (SOFT_DEADLINE_S, stage_name))
        log("ABORT: %s" % verdict)
        gpu_end = log_gpu_state("end")
        emit_result({"item": "10-toolchain-check",
                     "status": "blocked",
                     "verdict": verdict,
                     "partial_stages": partial,
                     "gpu_state_start": GPU_STATE_START,
                     "gpu_state_end": gpu_end})
        return 0

    done_stages = []

    # ---- stage 3: git + checkout ----
    git_chk = check_git_and_checkout()
    done_stages.append("git+checkout")
    progress(3, TOTAL_STAGES, "git-checkout-done")
    if deadline_hit():
        return deadline_abort("build-system", done_stages)

    # ---- stage 4: cmake / build system / python ----
    build = check_build_system()
    done_stages.append("build-system")
    progress(4, TOTAL_STAGES, "build-system-done")
    if deadline_hit():
        return deadline_abort("vulkan", done_stages)

    # ---- stage 5: Vulkan ----
    vulkan = check_vulkan()
    done_stages.append("vulkan")
    progress(5, TOTAL_STAGES, "vulkan-done")
    if deadline_hit():
        return deadline_abort("rocm", done_stages)

    # ---- stage 6: ROCm / HIP ----
    rocm = check_rocm()
    done_stages.append("rocm")
    progress(6, TOTAL_STAGES, "rocm-done")
    if deadline_hit():
        return deadline_abort("disk-cores", done_stages)

    # ---- stage 7: disk + cores ----
    disk = check_disk_and_cores()
    done_stages.append("disk-cores")
    progress(7, TOTAL_STAGES, "disk-cores-done")

    # ---- stage 8: verdict ----
    fields, verdict = build_verdicts(
        git_chk, build, vulkan, rocm, disk)
    log("--- verdict ---")
    log("  Vulkan build: %s"
        % ("READY" if fields["vulkan_ready"]
           else "NOT READY"))
    for m in fields["missing_vulkan"]:
        log("    missing (Vulkan): %s" % m)
    log("  ROCm build: %s"
        % ("READY" if fields["rocm_ready"]
           else "NOT READY"))
    for m in fields["missing_rocm"]:
        log("    missing (ROCm): %s" % m)
    log("  verdict: %s" % verdict)
    progress(8, TOTAL_STAGES, "verdict-built")

    # ---- stage 9: GPU state end + emit ----
    gpu_end = log_gpu_state("end")
    progress(9, TOTAL_STAGES, "gpu-state-end-done")
    summary = {
        "item": "10-toolchain-check",
        "status": "done",
        "verdict": verdict,
        "date": time.strftime("%Y-%m-%d"),
        "vulkan_ready": fields["vulkan_ready"],
        "rocm_ready": fields["rocm_ready"],
        "missing_vulkan": fields["missing_vulkan"],
        "missing_rocm": fields["missing_rocm"],
        "checkouts_found": fields["checkouts_found"],
        "git": git_chk["git"],
        "checkout_searched": git_chk["searched"],
        "cmake": build["cmake"],
        "ninja": build["ninja"],
        "vs_all": build["vs_all"],
        "vs_with_vc_tools": build["vs_with_vc_tools"],
        "cl": build["cl"],
        "msbuild": build["msbuild"],
        "python_this": build["python_this"],
        "python_path_tool": build["python_path_tool"],
        "python_launcher": build["python_launcher"],
        "vulkan_sdk_env": vulkan["vulkan_sdk_env"],
        "vulkan_sdks": vulkan["sdks"],
        "glslc": vulkan["glslc"],
        "glslang": vulkan["glslang"],
        "hip_system": rocm["system"],
        "hip_venv": rocm["venv"],
        "disks": disk["disks"],
        "build_drive": disk["build_drive"],
        "build_free_gb": disk["build_free_gb"],
        "cpu_cores": disk["cpu_cores"],
        "env_adapters": env["registry_adapters"],
        "gpu_state_start": GPU_STATE_START,
        "gpu_state_end": gpu_end,
        "elapsed_s": round(time.time() - START, 1),
    }
    emit_result(summary)
    progress(10, TOTAL_STAGES, "done")
    log("=== LLAMA.CPP TOOLCHAIN CHECK DONE "
        "(vulkan_ready=%s, rocm_ready=%s) ==="
        % (fields["vulkan_ready"], fields["rocm_ready"]))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        try:
            emit_result({
                "item": "10-toolchain-check",
                "status": "blocked",
                "verdict": ("not-run: script crashed "
                            "before completion; see "
                            "traceback above"),
                "gpu_state_start": GPU_STATE_START,
                "gpu_state_end": None})
        except Exception:
            pass
        sys.exit(13)
