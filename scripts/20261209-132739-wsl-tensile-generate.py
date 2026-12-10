# wsl-tensile-generate.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) rolling
# queue, item 9c (WSL Tensile GENERATION attempt).
#
# WHY THIS JOB EXISTS: item 9's feasibility study
# (goal hidden_files/tensile-generation-
# feasibility.md) found Tensile generation for
# gfx1010 is a native-Linux-only detour on this
# Windows PC, and item 9b's probe (job
# 20261209-130236) proved the detour's front door
# is open: an Ubuntu-24.04 WSL2 distro is installed,
# python3 3.12.3 runs inside it, the Windows project
# tree is readable in-distro at
# /mnt/d/YourProject/gpu-driver-research/windows,
# and \\wsl$\Ubuntu-24.04 is reachable from Windows.
# Tensile itself is NOT installed in the distro.
# This job makes the bounded generation attempt:
# install Tensile inside the distro (in the ONE
# sanctioned write scope, below), try to generate
# ONE gfx1010 FP16 kernel for ONE LLM shape
# (M=1024, N=K=4096), carry any artifact back to
# Windows, and A/B-load it there (feasibility
# Route A). Cory's framing for the whole set: this
# is a completeness / coverage probe. The Dec 8
# sweep already proved the shipped rocBLAS solution
# -320 is optimal among shipped solutions, so a
# speed win is NOT expected; the deliverable is the
# evidence -- generated-and-loads, generated-but-
# won't-load (the format-skew verdict), or walled,
# with the wall named by the tool's own output.
#
# RESEARCHED INSTALL ROUTE (done Dec 9, 2026,
# before this script was written; sources at the
# end of this header):
#   AMD's Tensile installation docs (4.44.0 /
#   latest) document exactly ONE from-source route,
#   and it is Ubuntu-shaped:
#     1. "Install ROCm" FIRST (ROCm at /opt/rocm is
#        a stated prerequisite, not an option).
#     2. apt OS dependencies: libyaml python3-yaml
#        libomp-dev libboost-program-options-dev
#        libboost-filesystem-dev, plus
#        libmsgpack-dev (or libtinfo-dev), plus
#        build-essential cmake.
#     3. python3 -m venv, then EITHER
#        pip3 install
#          git+https://github.com/ROCmSoftwarePlatform/Tensile.git@develop
#        OR git clone + pip3 install .
#   There is NO documented route that works without
#   ROCm + the apt toolchain, and NO AMD Tensile
#   package on PyPI: the PyPI project named
#   "tensile" is an UNRELATED LLM-agent tool
#   (verified on pypi.org) -- `pip install tensile`
#   would install the wrong software, so this script
#   never does it. The apt packages and a ROCm
#   install are SYSTEM-WIDE changes, which this
#   job's write scope forbids (see below), and item
#   9b already proved the distro has no ROCm, no
#   hipcc, no amdclang++ and no Tensile. So this
#   script attempts the LEAST-HEAVY DOCUMENTED
#   ROUTE THAT FITS THE SCOPE -- step 3 only, the
#   venv + git clone + `pip install .` route,
#   entirely inside ~/tensile-9c/ -- and fails
#   closed with evidence at whichever documented
#   prerequisite wall it actually hits (venv
#   creation, the pip build, the missing compiler /
#   ROCm at generation time, or the logic-file
#   prerequisite below). Every wall is recorded
#   with the tool's own output, verbatim.
#
# THE GENERATION ENTRY POINT AND ITS PREREQUISITE:
#   TensileCreateLibrary's documented CLI takes
#   <LOGIC DIRECTORY> <OUTPUT DIRECTORY> <HIP> and
#   --architecture explicitly lists gfx1010. It
#   documents two no-build modes:
#   --generate-sources-and-exit (sources only) and
#   --generate-manifest-and-exit (dry-run manifest).
#   BUT its input is LOGIC FILES, and per AMD's own
#   docs those come from exactly two places: the
#   Tensile benchmark program's output directory
#   (3_LibraryLogic), or a project hosting
#   pregenerated logic files "such as rocBLAS".
#   The benchmark program (Tensile/bin/Tensile)
#   generates kernels, builds a client, and
#   BENCHMARKS THEM ON THE ACTUAL DEVICE -- that
#   tuning loop needs a GPU, and WSL on this PC
#   cannot give it one (feasibility study section
#   3: WSL GPU paravirtualization targets newer
#   cards; gfx1010 under WSL ROCm is unproven and
#   unlikely). So this job tries, in order:
#     (A) TensileCreateLibrary over any gfx1010
#         logic file discoverable in the cloned
#         Tensile tree (sources-and-exit first --
#         the documented logic-only mode -- then a
#         full run for a code object);
#     (B) the Tensile benchmark program against the
#         example config shipped in the clone,
#         whose on-device step is EXPECTED to fail
#         in WSL -- if it does, its own error output
#         is the tuning-loop wall, recorded as such.
#   If neither produces a code object, the verdict
#   is GENERATION WALLED with that evidence. This
#   script does NOT hand-author a logic file:
#   an invented logic YAML would test this script's
#   YAML, not Tensile's route.
#
# THE FORMAT-SKEW CAUTION (feasibility study
# section 3, stated in EVERY verdict below): even
# a perfectly generated artifact may not load on
# Windows -- a library produced by an upstream /
# Linux Tensile must match the .dat/msgpack
# format, solution indexing, and code-object
# version the TheRock nightly's rocBLAS (HIP 7.16,
# ROCm 10.1) expects, and the community gfx1010
# builds pin code-object V3 while what the TheRock
# Windows runtime accepts is untested. The Windows
# load attempt in this job is exactly the cheap
# experiment that settles it for one kernel.
#
# WRITE SCOPE (the whole job, both sides):
#   - Inside the distro: ONLY ~/tensile-9c/ (the
#     venv, the Tensile clone, generation outputs).
#     NEVER a system-wide apt or pip install, never
#     any other distro state. (Creating the folder
#     and running read-only probes elsewhere --
#     printenv, which, find over the clone, ls --
#     are not writes.)
#   - On Windows: ONLY the staging folder
#     D:\YourProject\gpu-driver-research\windows\
#     tensile-9c-staging\ (carried-back artifacts +
#     this run's folder with the load-test child
#     script and its result JSON).
#   No process killing, no LM Studio / Unsloth
#   state changes, subprocess.run ONLY (argv-form,
#   stdin DEVNULL, per-call timeouts), stdlib-only
#   on the Windows side.
#
# VERDICT CATEGORIES (exactly one is emitted):
#   - "GENERATED + LOADED": a code object was
#     generated in WSL, carried back (size +
#     SHA-256 recorded on both sides), and loaded
#     on the name+arch-verified 5700 XT on Windows.
#     Load success is the measured outcome; NO
#     performance claim is made (a raw module load
#     carries no kernel signature to time against
#     -320, and none is invented).
#   - "GENERATED, LOAD FAILED": an artifact was
#     generated and carried back, but the Windows
#     load attempt failed -- the loader's own error
#     text is the verdict (the format-skew verdict),
#     including the sources-only case, where no
#     code object existed to load at all.
#   - "GENERATION WALLED": the install or the
#     generation step failed; the wall is named
#     with the tool's own output as evidence.
#   - "not-run": the LM Studio gate did not clear,
#     or WSL / the distro was missing.
# Every verdict ALSO states the tuning-loop
# caveat: Tensile's benchmark-on-device tuning
# loop cannot run in WSL (no GPU there), so any
# artifact this route produces is UNTUNED or
# cross-tuned by construction, and the shipped
# -320 remains the proven pick until a generated
# kernel both loads AND beats it in a timed A/B,
# which this job does not claim.
#
# House rules: LM Studio gate fail-closed, copied
# from wsl-tensile-probe.py / llama-cpp-toolchain-
# check.py (clear ONLY on a well-formed 200 listing
# no loaded model, or a definitive connection-
# refused on 127.0.0.1:1298; indeterminate aborts);
# environment header; GPU clock/power sampling at
# start and end (attempted, unavailable reported
# in-band); PROGRESS lines (label/done/total/
# value); soft deadline 5400 s under the 7200 s
# Joe Link hard cap, with per-stage budgets --
# installs can be slow, so stages are skipped
# honestly (and reported as skipped) when the
# remaining budget cannot hold them; RESULT_JSON
# on every exit path; ASCII only.
#
# SOURCES (research, Dec 9, 2026):
#   - https://rocm.docs.amd.com/projects/Tensile/en/latest/src/install/installation.html
#     (the documented install: ROCm first, apt
#     deps, venv + pip git+ / clone + pip install .)
#   - https://rocm.docs.amd.com/projects/Tensile/en/docs-7.1.0/src/install/installation.html
#     (same route, versioned docs)
#   - http://rocm.docs.amd.com/projects/Tensile/en/latest/src/cli-reference/tensile-create-library-cli.html
#     (TensileCreateLibrary CLI: logic-dir input,
#     --architecture lists gfx1010,
#     --generate-sources-and-exit /
#     --generate-manifest-and-exit,
#     --code-object-version={default,V4,V5},
#     logic files "generally found in ...
#     3_LibraryLogic, when generated by the Tensile
#     program" or in "a project that hosts
#     pregenerated logic files, such as rocBLAS")
#   - https://pypi.org/project/tensile/
#     (the PyPI "tensile" project is an unrelated
#     LLM-agent tool -- NOT AMD Tensile)
#   - Item 9 feasibility study, sections 2-4
#     (goal hidden_files/tensile-generation-
#     feasibility.md): [W1] the same install docs,
#     [W4] the assembly / prepAsm Linux-shaped
#     catch, Route A (direct standalone load) as
#     the A/B design this job's load test follows.
import codecs
import hashlib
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
TOTAL_STAGES = 12
SOFT_DEADLINE_S = 5400
WSL_TIMEOUT_S = 120
TOOL_TIMEOUT_S = 60
START = time.time()
GPU_STATE_START = None

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
TEST_VENV = BASE / "gfx1010-test" / "venv-gfx1010"
CANDIDATE_VENVS = [
    BASE / "venv-rocm10",
    TEST_VENV,
    BASE / "igpu-test" / "venv-igpu",
]
STAGING = BASE / "tensile-9c-staging"
RUN_TS = time.strftime("%Y%m%d-%H%M%S")
RUN_DIR = STAGING / ("run-" + RUN_TS)
ARTIFACT_DIR = STAGING / ("artifacts-" + RUN_TS)
MNT_STAGING_ARTIFACTS = (
    "/mnt/d/YourProject/gpu-driver-research/windows"
    "/tensile-9c-staging/artifacts-" + RUN_TS)
WIN_PROJECT_PATH = BASE
MNT_PROJECT_PATH = "/mnt/d/YourProject/gpu-driver-research/windows"

WSL_EXE_CANDIDATES = [
    Path(os.environ.get("SystemRoot", r"C:\Windows"))
    / "System32" / "wsl.exe",
    Path(r"C:\Windows\System32\wsl.exe"),
    Path(r"C:\Windows\Sysnative\wsl.exe"),
]

# The ONE sanctioned in-distro write scope. W_HOME
# is resolved at runtime from `printenv HOME`; the
# work folder is always $HOME/tensile-9c.
DISTRO_WORK_NAME = "tensile-9c"
TENSILE_GIT_URL = "https://github.com/ROCm/Tensile.git"
TENSILE_GIT_BRANCH = "develop"

# Per-stage budgets (seconds). The soft deadline
# governs overall; a stage is only STARTED when
# the remaining budget can hold its timeout plus
# a reserve for carry-back + load + reporting.
BUDGET_VENV_CREATE_S = 300
BUDGET_GIT_CLONE_S = 1200
BUDGET_PIP_UPGRADE_S = 600
BUDGET_PIP_INSTALL_S = 1800
BUDGET_GEN_SOURCES_S = 600
BUDGET_GEN_FULL_S = 900
BUDGET_BENCH_ATTEMPT_S = 600
BUDGET_CARRYBACK_S = 300
BUDGET_LOAD_TEST_S = 300
RESERVE_FINAL_S = 600

# The one problem this probe generates for.
PROBLEM = {"data_type": "FP16", "m": 1024,
           "n": 4096, "k": 4096}

VERBATIM_CAP = 4000
GEN_OUTPUT_CAP = 6000

TUNING_CAVEAT = (
    "Tuning-loop caveat: Tensile's benchmark-on-"
    "device tuning loop cannot run in WSL (WSL "
    "gives it no GPU on this PC), so any artifact "
    "from this route is untuned or cross-tuned by "
    "construction; the shipped rocBLAS solution "
    "-320 remains the proven pick (Dec 8 sweep: "
    "optimal among shipped solutions, FP16 "
    "4.1-4.3 TF) until a generated kernel both "
    "loads AND beats it in a timed A/B, which this "
    "probe does not claim.")

SKEW_NOTE = (
    "Format-skew caution (feasibility study "
    "section 3): a library generated by an "
    "upstream / Linux Tensile may not match the "
    ".dat/msgpack format, solution indexing, or "
    "code-object version the TheRock nightly's "
    "rocBLAS (HIP 7.16, ROCm 10.1) on Windows "
    "expects; community gfx1010 builds pin "
    "code-object V3 and what the TheRock runtime "
    "accepts is untested. The Windows load attempt "
    "in this job is the Route-A experiment that "
    "tests exactly that for one kernel.")


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=wsl-tensile-generate "
          "done=%d total=%d value=%s" % (done, total, value),
          flush=True)


def elapsed():
    return time.time() - START


def deadline_hit():
    return elapsed() > SOFT_DEADLINE_S


def budget_ok(need_s):
    """True when the remaining soft-deadline budget
    can hold a stage of need_s plus the final
    reserve (carry-back / load / reporting)."""
    return elapsed() + need_s + RESERVE_FINAL_S \
        <= SOFT_DEADLINE_S


def file_size_or_none(path):
    try:
        return Path(path).stat().st_size
    except Exception:
        return None


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------- command capture ----------------
# Copied from wsl-tensile-probe.py (item 9b, proven
# job 20261209-130236): wsl.exe emits UTF-16LE when
# its stdout is piped, so all wsl.exe output is
# captured as BYTES and decoded by the detector.

def run_capture(exe, args, timeout_s):
    """argv-form only; stdin DEVNULL; bounded timeout
    via subprocess.run (the only child mechanism in
    this job). Text mode, for ordinary Windows tools.
    Returns (rc, output)."""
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


def decode_wsl_bytes(raw):
    """Decode wsl.exe output captured as bytes.
    Detection, in order: UTF-16 BOM -> utf-16; high
    NUL density in the first 512 bytes -> utf-16-le;
    strict UTF-8; fallback utf-16-le with
    replacement. NULs are stripped in every path."""
    if not raw:
        return ""
    if isinstance(raw, str):
        return raw.replace("\x00", "")
    text = None
    if raw.startswith(codecs.BOM_UTF16_LE) \
            or raw.startswith(codecs.BOM_UTF16_BE):
        try:
            text = raw.decode("utf-16")
        except Exception:
            text = None
    if text is None:
        sample = raw[:512]
        nul_ratio = (sample.count(b"\x00") / len(sample)) \
            if sample else 0.0
        if nul_ratio > 0.10:
            text = raw.decode("utf-16-le", "replace")
    if text is None:
        try:
            text = raw.decode("utf-8")
        except Exception:
            text = raw.decode("utf-16-le", "replace")
    return text.replace("\x00", "")


def run_wsl(wsl_exe, args, timeout_s):
    """Run wsl.exe with argv-form args, capturing
    BYTES (never text mode) and decoding with the
    UTF-16-aware detector. Returns (rc, output)."""
    try:
        p = subprocess.run(
            [str(wsl_exe)] + list(args), capture_output=True,
            stdin=subprocess.DEVNULL, timeout=timeout_s)
        out = decode_wsl_bytes(p.stdout or b"") \
            + decode_wsl_bytes(p.stderr or b"")
        return p.returncode, out
    except subprocess.TimeoutExpired as e:
        out = decode_wsl_bytes(e.stdout or b"") \
            + decode_wsl_bytes(e.stderr or b"")
        return None, out + "\n[TIMEOUT after %ds]" % timeout_s
    except Exception as e:
        return None, "ERROR: %r" % (e,)


def run_in_distro(wsl_exe, distro, argv, timeout_s):
    """Run one command INSIDE a distro:
    wsl.exe -d <distro> -- <argv...>. The distro name
    travels as a single argv element (never through
    a shell). Returns (rc, decoded_output)."""
    return run_wsl(wsl_exe, ["-d", distro, "--"] + list(argv),
                   timeout_s)


def first_line(text, limit=300):
    for ln in (text or "").splitlines():
        if ln.strip():
            return ln.strip()[:limit]
    return ""


def tail_lines(text, n=25, cap=GEN_OUTPUT_CAP):
    """The last n lines of a (possibly long) tool
    output, capped -- install / generation failures
    put their load-bearing error at the END."""
    body = (text or "").rstrip()
    if not body:
        return ""
    lines = body.splitlines()
    shown = "\n".join(lines[-n:])
    if len(shown) > cap:
        shown = shown[-cap:]
    return shown


def log_verbatim(label, rc, out, cap=VERBATIM_CAP):
    """Record a command's output verbatim in the log
    (capped, with the cap stated when it bites)."""
    body = (out or "").rstrip()
    log("  [%s rc=%s]" % (label, rc))
    if not body:
        log("    (no output)")
        return
    shown = body[:cap]
    for ln in shown.splitlines():
        log("    %s" % ln.rstrip())
    if len(body) > cap:
        log("    ... [truncated: %d chars total, first "
            "%d shown]" % (len(body), cap))


def log_tail(label, rc, out):
    """Log the TAIL of a long tool output (install /
    generation commands): the error, if any, lives
    at the end."""
    body = (out or "").rstrip()
    log("  [%s rc=%s, %d chars total]"
        % (label, rc, len(body)))
    if not body:
        log("    (no output)")
        return
    shown = tail_lines(body)
    for ln in shown.splitlines():
        log("    %s" % ln.rstrip())
    if len(body) > len(shown):
        log("    ... [tail shown; full output in "
            "RESULT_JSON evidence where capped]")


# ---------------- LM Studio gate ----------------
# Copied from wsl-tensile-probe.py, which carries
# llama-cpp-toolchain-check.py's fail-closed version.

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
# Copied from wsl-tensile-probe.py (item 9b).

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
                          TOOL_TIMEOUT_S)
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
    log("  python (this script, stdlib only): %s (%s)"
        % (sys.version.split()[0], sys.executable))
    log("  script (input file): %s (%s bytes)"
        % (os.path.abspath(__file__),
           file_size_or_none(__file__)))
    log("  candidate venvs (existence only; the "
        "gfx1010 venv is the Windows consumer for "
        "the load test):")
    for v in CANDIDATE_VENVS:
        py = v / "Scripts" / "python.exe"
        log("    venv: %s (present=%s, python=%s)"
            % (v, v.is_dir(),
               py if py.is_file() else "missing"))
    log("  windows staging folder (this job's only "
        "Windows write scope, with the distro's "
        "~/tensile-9c/): %s" % STAGING)
    log("  run dir: %s" % RUN_DIR)
    log("  artifact dir (carry-back target): %s"
        % ARTIFACT_DIR)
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
    log("  generation target: ONE %s GEMM kernel, "
        "M=%d N=%d K=%d, architecture gfx1010"
        % (PROBLEM["data_type"], PROBLEM["m"],
           PROBLEM["n"], PROBLEM["k"]))
    return {"registry_adapters": adapters,
            "cim_lines": cim_lines}


# ---------------- GPU clock / power ----------------
# Copied from wsl-tensile-probe.py (item 9b).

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
            rc, out = run_capture(exe, [sub], TOOL_TIMEOUT_S)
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
            "item": "9c-wsl-tensile-generate",
            "status": "blocked",
            "verdict": ("not-run: RESULT_JSON serialise "
                        "error in parent")}))
    except Exception:
        print("RESULT_JSON status=blocked "
              "verdict=not-run: emit_result failed",
              flush=True)


# ---------------- stage: WSL presence ----------------
# Copied from wsl-tensile-probe.py (item 9b): the
# distro name comes from `wsl -l -q` and travels as
# a single argv element of every `wsl -d` call.

def locate_wsl_exe():
    found = None
    checked = []
    for cand in WSL_EXE_CANDIDATES:
        present = cand.is_file()
        checked.append({"path": str(cand),
                        "present": present})
        log("  wsl.exe candidate: %s (present=%s)"
            % (cand, present))
        if found is None and present:
            found = cand
    on_path = shutil.which("wsl")
    log("  wsl on PATH: %s" % on_path)
    if found is None and on_path:
        found = Path(on_path)
        log("  wsl.exe: using the PATH hit (no System32 "
            "candidate existed)")
    return found, checked


def parse_distro_list_v(text):
    """Parse `wsl -l -v` output (already decoded):
    optional '*' default marker, then NAME, STATE,
    VERSION parsed from the RIGHT (names may contain
    spaces). Returns [{name, state, version,
    default}]."""
    distros = []
    for raw in (text or "").splitlines():
        ln = raw.strip()
        if not ln:
            continue
        if ln.upper().startswith("NAME"):
            continue
        is_default = False
        if ln.startswith("*"):
            is_default = True
            ln = ln[1:].strip()
        parts = ln.rsplit(None, 2)
        if len(parts) < 3:
            continue
        name, state, version = (parts[0].strip(),
                                parts[1].strip(),
                                parts[2].strip())
        if not name:
            continue
        distros.append({"name": name, "state": state,
                        "version": version,
                        "default": is_default})
    return distros


def parse_distro_list_q(text):
    """Parse `wsl -l -q`: one distro name per line.
    These names are authoritative -- used verbatim
    as the single argv element of `wsl -d` calls."""
    names = []
    for raw in (text or "").splitlines():
        name = raw.strip().strip("\ufeff").strip()
        if name:
            names.append(name)
    return names


def check_wsl_presence(wsl_exe):
    """Host-side WSL inventory: --status, -l -v,
    -l -q, all verbatim, all read-only."""
    log("--- WSL presence (host side) ---")
    rc_s, out_s = run_wsl(wsl_exe, ["--status"],
                          WSL_TIMEOUT_S)
    log_verbatim("wsl --status", rc_s, out_s)
    rc_v, out_v = run_wsl(wsl_exe,
                          ["--list", "--verbose"],
                          WSL_TIMEOUT_S)
    log_verbatim("wsl --list --verbose", rc_v, out_v)
    rc_q, out_q = run_wsl(wsl_exe, ["--list", "--quiet"],
                          WSL_TIMEOUT_S)
    log_verbatim("wsl --list --quiet", rc_q, out_q)
    parsed_v = parse_distro_list_v(out_v)
    names_q = parse_distro_list_q(out_q)
    log("  parsed distros (-l -v): %s" % parsed_v)
    log("  parsed distro names (-l -q): %s" % names_q)
    by_name = {d["name"]: d for d in parsed_v}
    distros = []
    for name in names_q:
        info = dict(by_name.get(name, {}))
        info["name"] = name
        info.setdefault("state", None)
        info.setdefault("version", None)
        info.setdefault("default", False)
        distros.append(info)
    if not distros and parsed_v:
        distros = parsed_v
        log("  NOTE: -l -q was empty/unparseable; "
            "falling back to the -l -v parse")
    return {"status_rc": rc_s,
            "status_output": (out_s or "")[:VERBATIM_CAP],
            "list_v_rc": rc_v,
            "list_v_output": (out_v or "")[:VERBATIM_CAP],
            "list_q_rc": rc_q,
            "list_q_output": (out_q or "")[:VERBATIM_CAP],
            "distros": distros}


def pick_distro(distros):
    """Prefer the Ubuntu-24.04 distro item 9b
    verified; otherwise the default distro;
    otherwise the first listed."""
    for d in distros:
        if "ubuntu-24.04" in d["name"].lower():
            return d
    for d in distros:
        if d.get("default"):
            return d
    return distros[0] if distros else None


# ---------------- in-distro: setup + install ----------------
# Every write below lands inside $HOME/tensile-9c/
# and nowhere else in the distro. No apt, no
# system pip, no sudo -- the documented apt / ROCm
# prerequisites are out of scope BY DESIGN (see
# header) and their absence is recorded as
# evidence, never worked around system-wide.

def distro_home(wsl_exe, distro):
    rc, out = run_in_distro(wsl_exe, distro,
                            ["printenv", "HOME"],
                            TOOL_TIMEOUT_S)
    home = first_line(out, 200)
    log("  in-distro $HOME (printenv rc=%s): %s"
        % (rc, home or "(empty)"))
    if rc == 0 and home.startswith("/"):
        return home
    return None


def stage_setup_workdir(wsl_exe, distro, work):
    """Create the ONE sanctioned in-distro write
    folder and confirm the environment around it:
    python3 version, git presence, and the
    documented-prerequisite probe (compilers /
    cmake / /opt/rocm) whose absences are evidence,
    recorded BEFORE any install attempt."""
    log("--- in-distro setup: %s ---" % work)
    ev = {}
    rc, out = run_in_distro(wsl_exe, distro,
                            ["mkdir", "-p", work],
                            TOOL_TIMEOUT_S)
    log_verbatim("mkdir -p %s" % work, rc, out)
    ev["mkdir"] = {"rc": rc,
                   "output": (out or "")[:VERBATIM_CAP]}
    ev["workdir_created"] = rc == 0

    rc, out = run_in_distro(wsl_exe, distro,
                            ["python3", "--version"],
                            TOOL_TIMEOUT_S)
    log_verbatim("python3 --version", rc, out)
    ev["python3"] = {"rc": rc,
                     "output": (out or "")[:VERBATIM_CAP]}

    rc, out = run_in_distro(wsl_exe, distro,
                            ["git", "--version"],
                            TOOL_TIMEOUT_S)
    log_verbatim("git --version", rc, out)
    ev["git"] = {"rc": rc,
                 "output": (out or "")[:VERBATIM_CAP]}
    ev["git_present"] = bool(rc == 0
                             and "git version" in (out or ""))

    # Documented prerequisites (AMD install docs,
    # step 1 + step 2): a ROCm tree at /opt/rocm and
    # a C++ toolchain. Probed read-only; absence is
    # EXPECTED on this distro (item 9b) and is the
    # context the generation attempt runs against.
    rc, out = run_in_distro(
        wsl_exe, distro,
        ["which", "amdclang++", "hipcc", "clang++",
         "g++", "cmake"],
        TOOL_TIMEOUT_S)
    log_verbatim("which amdclang++ hipcc clang++ "
                 "g++ cmake", rc, out)
    ev["which_toolchain"] = {
        "rc": rc, "output": (out or "")[:VERBATIM_CAP]}
    which_out = out or ""
    ev["compiler_present"] = any(
        t in which_out
        for t in ("amdclang++", "hipcc", "clang++", "g++"))
    ev["cmake_present"] = "cmake" in which_out

    rc, out = run_in_distro(wsl_exe, distro,
                            ["ls", "/opt/rocm"],
                            TOOL_TIMEOUT_S)
    log_verbatim("ls /opt/rocm", rc, out)
    ev["opt_rocm"] = {"rc": rc,
                      "output": (out or "")[:VERBATIM_CAP]}
    ev["rocm_present"] = rc == 0
    log("  documented prerequisites: compiler "
        "present=%s, cmake present=%s, /opt/rocm "
        "present=%s (absences are expected -- the "
        "apt / ROCm steps are system-wide and out "
        "of this job's write scope; the venv route "
        "is attempted anyway and fails closed on "
        "the tool's own output)"
        % (ev["compiler_present"], ev["cmake_present"],
           ev["rocm_present"]))
    return ev


def stage_create_venv(wsl_exe, distro, work):
    """python3 -m venv inside the work folder --
    step 3 of the documented route. On a bare
    Ubuntu this needs the python3-venv package
    (ensurepip); if it is missing, venv's own
    error text is the wall and is recorded
    verbatim. No apt is run to fix it (system-wide,
    out of scope)."""
    log("--- install step: create venv ---")
    venv = work + "/venv"
    ev = {"venv_path": venv}
    if not budget_ok(BUDGET_VENV_CREATE_S):
        ev["skipped"] = ("soft-deadline budget could "
                         "not hold the venv stage")
        log("  SKIPPED: %s" % ev["skipped"])
        return ev
    rc, out = run_in_distro(
        wsl_exe, distro,
        ["python3", "-m", "venv", venv],
        BUDGET_VENV_CREATE_S)
    log_tail("python3 -m venv %s" % venv, rc, out)
    ev["rc"] = rc
    ev["output_tail"] = tail_lines(out)
    ev["venv_created"] = False
    if rc == 0:
        py = venv + "/bin/python"
        rc2, out2 = run_in_distro(
            wsl_exe, distro, [py, "--version"],
            TOOL_TIMEOUT_S)
        log_verbatim("%s --version" % py, rc2, out2)
        ev["venv_python"] = {
            "rc": rc2, "output": (out2 or "")[:VERBATIM_CAP]}
        ev["venv_created"] = rc2 == 0
    log("  venv created: %s" % ev["venv_created"])
    return ev


def stage_clone_tensile(wsl_exe, distro, work):
    """git clone of the Tensile source tree into
    the work folder (documented Option 2's fetch
    step). Shallow, single branch, bounded. The
    clone is data inside the sanctioned folder;
    nothing is built system-wide."""
    log("--- install step: clone Tensile source ---")
    dest = work + "/Tensile"
    ev = {"clone_path": dest, "url": TENSILE_GIT_URL,
          "branch": TENSILE_GIT_BRANCH}
    rc, out = run_in_distro(wsl_exe, distro,
                            ["ls", dest], TOOL_TIMEOUT_S)
    if rc == 0:
        log("  clone destination already exists "
            "(a previous run's clone inside the "
            "sanctioned folder); reusing it -- the "
            "pip install step below still runs "
            "against it")
        ev["reused_existing"] = True
        ev["clone_ok"] = True
        return ev
    if not budget_ok(BUDGET_GIT_CLONE_S):
        ev["skipped"] = ("soft-deadline budget could "
                         "not hold the clone stage")
        log("  SKIPPED: %s" % ev["skipped"])
        ev["clone_ok"] = False
        return ev
    rc, out = run_in_distro(
        wsl_exe, distro,
        ["git", "clone", "--depth", "1", "--branch",
         TENSILE_GIT_BRANCH, TENSILE_GIT_URL, dest],
        BUDGET_GIT_CLONE_S)
    log_tail("git clone --depth 1 --branch %s %s"
             % (TENSILE_GIT_BRANCH, TENSILE_GIT_URL),
             rc, out)
    ev["rc"] = rc
    ev["output_tail"] = tail_lines(out)
    ev["clone_ok"] = rc == 0
    if ev["clone_ok"]:
        rc2, out2 = run_in_distro(
            wsl_exe, distro,
            ["git", "-C", dest, "rev-parse",
             "--short", "HEAD"],
            TOOL_TIMEOUT_S)
        log_verbatim("git rev-parse --short HEAD",
                     rc2, out2)
        ev["head"] = first_line(out2, 100)
    log("  clone ok: %s" % ev["clone_ok"])
    return ev


def stage_pip_install(wsl_exe, distro, work):
    """The documented install, venv-local half:
    upgrade the venv's pip (bounded), then
    `pip install .` from the cloned tree -- the
    venv equivalent of the docs' Option 2. NEVER
    `pip install tensile` (PyPI name collision,
    see header) and never the system pip. Success
    is proven by importing Tensile in the venv and
    locating the TensileCreateLibrary entry point;
    failure is recorded with pip's own tail."""
    log("--- install step: pip install (venv only) ---")
    venv = work + "/venv"
    py = venv + "/bin/python"
    src = work + "/Tensile"
    ev = {}
    if not budget_ok(BUDGET_PIP_UPGRADE_S):
        ev["skipped"] = ("soft-deadline budget could "
                         "not hold the pip stages")
        log("  SKIPPED: %s" % ev["skipped"])
        ev["install_ok"] = False
        return ev
    rc, out = run_in_distro(
        wsl_exe, distro,
        [py, "-m", "pip", "install", "--upgrade", "pip"],
        BUDGET_PIP_UPGRADE_S)
    log_tail("venv pip install --upgrade pip", rc, out)
    ev["pip_upgrade"] = {"rc": rc,
                         "output_tail": tail_lines(out)}
    if not budget_ok(BUDGET_PIP_INSTALL_S):
        ev["skipped"] = ("soft-deadline budget could "
                         "not hold the Tensile pip "
                         "install stage")
        log("  SKIPPED: %s" % ev["skipped"])
        ev["install_ok"] = False
        return ev
    rc, out = run_in_distro(
        wsl_exe, distro,
        [py, "-m", "pip", "install", src],
        BUDGET_PIP_INSTALL_S)
    log_tail("venv pip install %s" % src, rc, out)
    ev["pip_install"] = {"rc": rc,
                         "output_tail": tail_lines(out)}
    ev["install_ok"] = rc == 0
    if not ev["install_ok"]:
        log("  pip install FAILED (rc=%s) -- the "
            "install wall; pip's own output above "
            "is the evidence" % rc)
        return ev
    # Prove the install: import + version + the
    # generation entry point's presence and help.
    code = ("import Tensile, sys\n"
            "print('Tensile file=' + str(getattr("
            "Tensile, '__file__', None)))\n"
            "print('Tensile version=' + str(getattr("
            "Tensile, '__version__', 'unknown')))\n")
    rc, out = run_in_distro(wsl_exe, distro,
                            [py, "-B", "-c", code],
                            TOOL_TIMEOUT_S)
    log_verbatim("venv python -c <import Tensile>",
                 rc, out)
    ev["import"] = {"rc": rc,
                    "output": (out or "")[:VERBATIM_CAP]}
    ev["import_ok"] = bool(rc == 0
                           and "Tensile file=" in (out or ""))
    tcl = venv + "/bin/TensileCreateLibrary"
    rc, out = run_in_distro(wsl_exe, distro,
                            ["ls", "-l", tcl],
                            TOOL_TIMEOUT_S)
    log_verbatim("ls -l %s" % tcl, rc, out)
    ev["tensile_create_library"] = {
        "path": tcl, "rc": rc,
        "output": (out or "")[:VERBATIM_CAP]}
    ev["tcl_present"] = rc == 0
    if ev["tcl_present"]:
        rc, out = run_in_distro(wsl_exe, distro,
                                [tcl, "--help"],
                                TOOL_TIMEOUT_S)
        log_verbatim("TensileCreateLibrary --help",
                     rc, out)
        ev["tcl_help"] = {
            "rc": rc, "output": (out or "")[:VERBATIM_CAP]}
    rc, out = run_in_distro(
        wsl_exe, distro,
        [py, "-m", "pip", "freeze"], TOOL_TIMEOUT_S)
    log_verbatim("venv pip freeze", rc, out)
    ev["pip_freeze"] = (out or "")[:VERBATIM_CAP]
    log("  install ok=%s, import ok=%s, "
        "TensileCreateLibrary present=%s"
        % (ev["install_ok"], ev.get("import_ok"),
           ev.get("tcl_present")))
    return ev


def stage_discover_logic(wsl_exe, distro, work):
    """Look for the generation step's documented
    input -- gfx1010 LOGIC files -- inside the
    cloned tree, and for the shipped example
    benchmark configs. Bounded finds/greps over
    the clone only; every hit is logged, and a
    clean miss is itself the evidence for the
    logic-file prerequisite wall."""
    log("--- discover: logic files + example "
        "configs in the clone ---")
    src = work + "/Tensile"
    ev = {"logic_dir": None, "logic_files": [],
          "example_config": None}
    rc, out = run_in_distro(
        wsl_exe, distro,
        ["find", src, "-maxdepth", "6", "-iname",
         "*gfx1010*"],
        TOOL_TIMEOUT_S)
    log_verbatim("find clone -iname *gfx1010*",
                 rc, out)
    ev["find_gfx1010"] = {
        "rc": rc, "output": (out or "")[:VERBATIM_CAP]}
    gfx_paths = [ln.strip() for ln in (out or "").splitlines()
                 if ln.strip()]

    rc, out = run_in_distro(
        wsl_exe, distro,
        ["grep", "-rl", "--include=*.yaml",
         "--include=*.yml", "gfx1010", src],
        300)
    log_verbatim("grep -rl gfx1010 (yaml) in clone",
                 rc, out)
    ev["grep_gfx1010_yaml"] = {
        "rc": rc, "output": (out or "")[:VERBATIM_CAP]}
    yaml_hits = [ln.strip()
                 for ln in (out or "").splitlines()
                 if ln.strip().endswith((".yaml", ".yml"))]

    # A logic file is a YAML whose path or name
    # says Logic; TensileCreateLibrary consumes a
    # DIRECTORY of them. Prefer a gfx1010-named
    # logic YAML; else any YAML under a Logic path
    # that mentions gfx1010.
    candidates = []
    for p in gfx_paths:
        if p.endswith((".yaml", ".yml")):
            candidates.append(p)
    for p in yaml_hits:
        if "logic" in p.lower() and p not in candidates:
            candidates.append(p)
    ev["logic_files"] = candidates[:20]
    if candidates:
        ev["logic_dir"] = candidates[0].rsplit("/", 1)[0]
    log("  logic candidates: %s" % ev["logic_files"])
    log("  logic dir: %s" % ev["logic_dir"])

    rc, out = run_in_distro(
        wsl_exe, distro,
        ["ls", src + "/Tensile/Configs"],
        TOOL_TIMEOUT_S)
    log_verbatim("ls clone/Tensile/Configs", rc, out)
    ev["configs_ls"] = {
        "rc": rc, "output": (out or "")[:VERBATIM_CAP]}
    for ln in (out or "").splitlines():
        name = ln.strip()
        if name == "rocblas_sgemm_example.yaml":
            ev["example_config"] = \
                src + "/Tensile/Configs/" + name
    if ev["example_config"] is None:
        for ln in (out or "").splitlines():
            name = ln.strip()
            if name.endswith(".yaml"):
                ev["example_config"] = \
                    src + "/Tensile/Configs/" + name
                break
    log("  example benchmark config: %s%s"
        % (ev["example_config"],
           "" if (ev["example_config"] or "").endswith(
               "rocblas_sgemm_example.yaml")
           else " (fallback pick: first .yaml in "
                "Tensile/Configs; "
                "rocblas_sgemm_example.yaml absent)"))
    return ev


# ---------------- in-distro: generation ----------------

def find_code_objects(wsl_exe, distro, root):
    """All .hsaco / .co files under root (two
    bounded finds -- find's -o grouping is avoided
    so the argv stays simple and reviewable)."""
    found = []
    for pat in ("*.hsaco", "*.co"):
        rc, out = run_in_distro(
            wsl_exe, distro,
            ["find", root, "-name", pat], TOOL_TIMEOUT_S)
        log_verbatim("find %s -name %s" % (root, pat),
                     rc, out)
        for ln in (out or "").splitlines():
            p = ln.strip()
            if p:
                found.append(p)
    return found


def stage_generate(wsl_exe, distro, work, install_ev,
                   discover_ev):
    """The generation attempts, in documented
    order. (A) TensileCreateLibrary over a
    discovered gfx1010 logic directory: first the
    documented logic-only mode
    (--generate-sources-and-exit), then a full run
    for a code object. (B) If no code object
    resulted, the Tensile benchmark program against
    the shipped example config -- its on-device
    benchmark step is expected to fail in WSL, and
    its own error is the tuning-loop wall evidence.
    Nothing here is hand-authored: no invented
    logic YAML, no improvised flags beyond the
    documented CLI."""
    log("--- generation attempts ---")
    venv = work + "/venv"
    tcl = venv + "/bin/TensileCreateLibrary"
    ev = {"attempts": [], "code_objects": [],
          "sources_dir": None, "full_dir": None,
          "bench_dir": None}
    logic_dir = discover_ev.get("logic_dir")

    if logic_dir:
        out_src = work + "/library-sources"
        if budget_ok(BUDGET_GEN_SOURCES_S):
            rc, out = run_in_distro(
                wsl_exe, distro,
                [tcl, logic_dir, out_src, "HIP",
                 "--architecture=gfx1010",
                 "--generate-sources-and-exit"],
                BUDGET_GEN_SOURCES_S)
            log_tail("TensileCreateLibrary (sources "
                     "only, gfx1010)", rc, out)
            ev["attempts"].append({
                "mode": "create-library-sources-only",
                "logic_dir": logic_dir, "rc": rc,
                "output_tail": tail_lines(out)})
            ev["sources_dir"] = out_src
            ev["sources_rc"] = rc
            rc2, out2 = run_in_distro(
                wsl_exe, distro, ["ls", "-R", out_src],
                TOOL_TIMEOUT_S)
            log_verbatim("ls -R library-sources",
                         rc2, out2, cap=GEN_OUTPUT_CAP)
            ev["sources_ls_rc"] = rc2
            ev["sources_listing"] = \
                (out2 or "")[:GEN_OUTPUT_CAP]
            src_entries = []
            for ln in (out2 or "").splitlines():
                name = ln.strip()
                if not name or name.endswith(":") \
                        or name.startswith("ls:") \
                        or "cannot access" in name:
                    continue
                if name.lower().endswith((
                        ".cpp", ".hpp", ".h", ".c",
                        ".cc", ".cxx", ".cl", ".s",
                        ".asm", ".inc")):
                    src_entries.append(name)
            ev["sources_file_count"] = len(src_entries)
            ev["sources_files_present"] = \
                bool(src_entries)
            ev["sources_files"] = src_entries[:20]
        else:
            ev["attempts"].append({
                "mode": "create-library-sources-only",
                "skipped": "soft-deadline budget"})
            log("  SKIPPED sources-only run: budget")

        out_full = work + "/library-full"
        if budget_ok(BUDGET_GEN_FULL_S):
            rc, out = run_in_distro(
                wsl_exe, distro,
                [tcl, logic_dir, out_full, "HIP",
                 "--architecture=gfx1010"],
                BUDGET_GEN_FULL_S)
            log_tail("TensileCreateLibrary (full, "
                     "gfx1010)", rc, out)
            ev["attempts"].append({
                "mode": "create-library-full",
                "logic_dir": logic_dir, "rc": rc,
                "output_tail": tail_lines(out)})
            ev["full_dir"] = out_full
            rc2, out2 = run_in_distro(
                wsl_exe, distro, ["ls", "-R", out_full],
                TOOL_TIMEOUT_S)
            log_verbatim("ls -R library-full", rc2,
                         out2, cap=GEN_OUTPUT_CAP)
            ev["full_listing"] = \
                (out2 or "")[:GEN_OUTPUT_CAP]
        else:
            ev["attempts"].append({
                "mode": "create-library-full",
                "skipped": "soft-deadline budget"})
            log("  SKIPPED full run: budget")
    else:
        log("  TensileCreateLibrary NOT attempted: "
            "no gfx1010 logic file was discovered in "
            "the cloned tree, and logic files are "
            "this tool's documented input (they are "
            "outputs of the on-device benchmark run "
            "or pregenerated files hosted by projects "
            "such as rocBLAS -- neither exists inside "
            "this distro). Hand-authoring one was "
            "out of scope by design (see header).")
        ev["attempts"].append({
            "mode": "create-library",
            "skipped": "no logic file discovered in "
                       "the clone; documented input "
                       "missing"})

    ev["code_objects"] = find_code_objects(
        wsl_exe, distro, work)
    log("  code objects under %s: %s"
        % (work, ev["code_objects"]))

    if not ev["code_objects"] \
            and discover_ev.get("example_config") \
            and install_ev.get("tcl_present"):
        tensile_prog = venv + "/bin/Tensile"
        out_bench = work + "/gen-bench"
        if budget_ok(BUDGET_BENCH_ATTEMPT_S):
            rc, out = run_in_distro(
                wsl_exe, distro,
                [tensile_prog,
                 discover_ev["example_config"],
                 out_bench],
                BUDGET_BENCH_ATTEMPT_S)
            log_tail("Tensile benchmark program "
                     "(example config)", rc, out)
            ev["attempts"].append({
                "mode": "tensile-benchmark-program",
                "config": discover_ev["example_config"],
                "rc": rc,
                "output_tail": tail_lines(out)})
            ev["bench_dir"] = out_bench
            ev["code_objects"] = find_code_objects(
                wsl_exe, distro, work)
            log("  code objects after benchmark "
                "attempt: %s" % ev["code_objects"])
        else:
            ev["attempts"].append({
                "mode": "tensile-benchmark-program",
                "skipped": "soft-deadline budget"})
            log("  SKIPPED benchmark attempt: budget")
    return ev


# ---------------- carry-back ----------------

def stage_carryback(wsl_exe, distro, code_objects):
    """Copy each generated code object from the
    distro work folder to the Windows staging
    folder via /mnt/d, recording size + SHA-256 on
    BOTH sides (sha256sum in-distro before the
    copy; hashlib on the Windows copy after). A
    hash mismatch is reported, never hidden."""
    log("--- carry-back: distro -> Windows staging "
        "via /mnt/d ---")
    ev = {"artifacts": [], "all_hashes_match": True}
    if not code_objects:
        log("  nothing to carry back (no code "
            "objects were generated)")
        return ev
    rc, out = run_in_distro(
        wsl_exe, distro,
        ["mkdir", "-p", MNT_STAGING_ARTIFACTS],
        TOOL_TIMEOUT_S)
    log_verbatim("mkdir -p %s" % MNT_STAGING_ARTIFACTS,
                 rc, out)
    ev["mnt_mkdir_rc"] = rc
    if rc != 0:
        ev["all_hashes_match"] = False
        ev["error"] = ("could not create the /mnt/d "
                       "staging artifact folder")
        return ev
    for src in code_objects:
        name = src.rsplit("/", 1)[-1]
        rec = {"distro_path": src, "name": name}
        rc, out = run_in_distro(wsl_exe, distro,
                                ["sha256sum", src],
                                TOOL_TIMEOUT_S)
        rec["distro_sha256"] = first_line(out, 80).split()[0] \
            if rc == 0 and first_line(out, 80) else None
        rc, out = run_in_distro(wsl_exe, distro,
                                ["stat", "-c", "%s", src],
                                TOOL_TIMEOUT_S)
        try:
            rec["distro_size"] = int(first_line(out, 40))
        except Exception:
            rec["distro_size"] = None
        log("  artifact %s: distro size=%s sha256=%s"
            % (name, rec["distro_size"],
               rec["distro_sha256"]))
        rc, out = run_in_distro(
            wsl_exe, distro,
            ["cp", src, MNT_STAGING_ARTIFACTS + "/" + name],
            BUDGET_CARRYBACK_S)
        log_verbatim("cp -> staging/%s" % name, rc, out)
        rec["cp_rc"] = rc
        win_path = ARTIFACT_DIR / name
        rec["windows_path"] = str(win_path)
        if rc == 0 and win_path.is_file():
            rec["windows_size"] = win_path.stat().st_size
            rec["windows_sha256"] = sha256_file(win_path)
            rec["hash_match"] = (
                rec["windows_sha256"] == rec["distro_sha256"]
                and rec["windows_size"] == rec["distro_size"])
        else:
            rec["windows_size"] = None
            rec["windows_sha256"] = None
            rec["hash_match"] = False
        if not rec["hash_match"]:
            ev["all_hashes_match"] = False
        log("  artifact %s: windows size=%s "
            "sha256=%s hash_match=%s"
            % (name, rec["windows_size"],
               rec["windows_sha256"], rec["hash_match"]))
        ev["artifacts"].append(rec)
    return ev


# ---------------- Windows load test (Route A) ----------------
# The child runs under the gfx1010 venv's python
# (torch available there; the PARENT stays
# stdlib-only). Pattern follows fused-attention.py
# / int4-gemm-probe.py: the child verifies the
# device by NAME + gcnArchName (gfx1010 exactly, or
# gfx1010 with a ':' suffix -- the item 8 arch-
# string lesson) BEFORE any GPU touch, then loads
# the code object standalone via the HIP runtime
# (hipModuleLoadData through ctypes on the venv's
# amdhip64) -- feasibility Route A. A module load
# makes NO performance claim and launches nothing.

LOAD_CHILD_CODE = r'''
import ctypes
import glob
import json
import os
import sys

artifact = sys.argv[1]
out_path = sys.argv[2]
venv_root = sys.argv[3]
state = {"artifact": artifact, "loaded": False}


def save():
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1)


try:
    import torch
except Exception as e:
    state["fatal"] = "torch import failed: %r" % (e,)
    save()
    print("CHILD_JSON " + json.dumps(state))
    sys.exit(0)

state["torch_version"] = torch.__version__
if not torch.cuda.is_available():
    state["fatal"] = "torch.cuda.is_available() is False"
    save()
    print("CHILD_JSON " + json.dumps(state))
    sys.exit(0)

dev_idx = None
devices = []
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    name = getattr(p, "name", "") or ""
    arch = getattr(p, "gcnArchName", None)
    devices.append({"index": i, "name": name,
                    "gcnArchName": arch})
    if "5700" in name and isinstance(arch, str) and (
            arch == "gfx1010"
            or arch.startswith("gfx1010:")):
        dev_idx = i
        state["device"] = {"index": i, "name": name,
                           "gcnArchName": arch}
state["devices"] = devices
if dev_idx is None:
    state["fatal"] = ("no device verified as the "
                      "RX 5700 XT (name contains "
                      "'5700' AND gcnArchName gfx1010 "
                      "or gfx1010:...); refusing to "
                      "touch any GPU")
    save()
    print("CHILD_JSON " + json.dumps(state))
    sys.exit(0)

dlls = []
for pat in (os.path.join(
        venv_root, "Lib", "site-packages",
        "_rocm_sdk_core", "bin", "amdhip64*.dll"),
        os.path.join(venv_root, "Lib", "site-packages",
                     "torch", "lib", "amdhip64*.dll"),
        os.path.join(venv_root, "Lib", "site-packages",
                     "_rocm_sdk_core", "bin",
                     "amdhip64.dll")):
    dlls.extend(glob.glob(pat))
state["amdhip64_candidates"] = dlls
if not dlls:
    state["fatal"] = "amdhip64 DLL not found under the venv"
    save()
    print("CHILD_JSON " + json.dumps(state))
    sys.exit(0)

hip = ctypes.CDLL(dlls[0])
state["amdhip64"] = dlls[0]


def err_text(rc):
    try:
        fn = hip.hipGetErrorString
        fn.restype = ctypes.c_char_p
        s = fn(ctypes.c_int(rc))
        return s.decode("utf-8", "replace") if s else ""
    except Exception as e:
        return "hipGetErrorString unavailable: %r" % (e,)


rc = hip.hipInit(0)
state["hipInit_rc"] = rc
if rc != 0:
    state["fatal"] = "hipInit rc=%d (%s)" % (rc, err_text(rc))
    save()
    print("CHILD_JSON " + json.dumps(state))
    sys.exit(0)
rc = hip.hipSetDevice(dev_idx)
state["hipSetDevice_rc"] = rc
if rc != 0:
    state["fatal"] = "hipSetDevice rc=%d (%s)" % (
        rc, err_text(rc))
    save()
    print("CHILD_JSON " + json.dumps(state))
    sys.exit(0)

with open(artifact, "rb") as f:
    image = f.read()
state["artifact_size"] = len(image)
module = ctypes.c_void_p()
fn = hip.hipModuleLoadData
fn.restype = ctypes.c_int
fn.argtypes = [ctypes.POINTER(ctypes.c_void_p),
               ctypes.c_char_p]
rc = fn(ctypes.byref(module), image)
state["hipModuleLoadData_rc"] = rc
if rc != 0:
    state["load_error"] = (
        "hipModuleLoadData rc=%d: %s"
        % (rc, err_text(rc)))
else:
    state["loaded"] = True
    state["module_handle"] = module.value
    try:
        hip.hipModuleUnload(module)
        state["unloaded"] = True
    except Exception as e:
        state["unloaded"] = False
        state["unload_note"] = "%r" % (e,)
save()
print("CHILD_JSON " + json.dumps(state))
'''


def stage_load_test():
    """Write the load-test child into the run dir
    and run it under the gfx1010 venv's python
    against the FIRST carried-back code object.
    Returns the child's evidence dict."""
    log("--- Windows load test (Route A: standalone "
        "hipModuleLoadData on the verified 5700 XT) ---")
    ev = {}
    artifacts = [a for a in CARRY_ARTIFACTS
                 if a.get("hash_match")]
    if not artifacts:
        ev["attempted"] = False
        ev["reason"] = ("no carried-back artifact "
                        "with a matching two-sided "
                        "hash to load")
        log("  load test NOT attempted: %s"
            % ev["reason"])
        return ev
    target = artifacts[0]
    ev["target"] = target["windows_path"]
    ev["loaded_artifact"] = {
        "name": target.get("name"),
        "windows_path": target.get("windows_path"),
        "windows_size": target.get("windows_size"),
        "sha256": target.get("windows_sha256"),
        "distro_sha256": target.get("distro_sha256"),
        "distro_path": target.get("distro_path")}
    py = TEST_VENV / "Scripts" / "python.exe"
    if not py.is_file():
        ev["attempted"] = False
        ev["reason"] = ("gfx1010 venv python missing: "
                        "%s" % py)
        log("  load test NOT attempted: %s" % ev["reason"])
        return ev
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    child_path = RUN_DIR / "load_child.py"
    child_path.write_text(LOAD_CHILD_CODE,
                          encoding="utf-8")
    out_path = RUN_DIR / "load-result.json"
    rc, out = run_capture(
        py, [str(child_path), target["windows_path"],
             str(out_path), str(TEST_VENV)],
        BUDGET_LOAD_TEST_S)
    log_verbatim("load child (venv python)", rc, out,
                 cap=GEN_OUTPUT_CAP)
    ev["child_rc"] = rc
    ev["attempted"] = True
    child_state = None
    try:
        child_state = json.loads(
            out_path.read_text(encoding="utf-8"))
    except Exception as e:
        ev["child_parse_error"] = "%r" % (e,)
    if child_state is None:
        for ln in (out or "").splitlines():
            if ln.startswith("CHILD_JSON "):
                try:
                    child_state = json.loads(
                        ln[len("CHILD_JSON "):])
                except Exception:
                    pass
    ev["child"] = child_state
    if child_state:
        ev["loaded"] = bool(child_state.get("loaded"))
        ev["load_error"] = child_state.get("load_error") \
            or child_state.get("fatal")
        log("  load test: loaded=%s error=%s"
            % (ev["loaded"], ev.get("load_error")))
    else:
        ev["loaded"] = False
        ev["load_error"] = ("load child produced no "
                            "parseable result (rc=%s)"
                            % rc)
    return ev


# Set by main() before stage_load_test() runs.
CARRY_ARTIFACTS = []


# ---------------- verdict ----------------

def build_verdict(ctx):
    """Apply the header's verdict categories to the
    collected evidence. ctx carries every stage's
    evidence dict. Returns (category, verdict)."""
    install = ctx.get("install") or {}
    venv_ev = ctx.get("venv") or {}
    clone_ev = ctx.get("clone") or {}
    gen = ctx.get("generate") or {}
    carry = ctx.get("carryback") or {}
    load = ctx.get("load") or {}
    setup = ctx.get("setup") or {}

    # GENERATED + LOADED
    if load.get("attempted") and load.get("loaded"):
        art = load.get("loaded_artifact") or {}
        if not art:
            matched = [a for a in
                       (carry.get("artifacts") or [])
                       if a.get("hash_match")]
            first = matched[0] if matched else {}
            art = {"name": first.get("name"),
                   "windows_size":
                       first.get("windows_size"),
                   "sha256":
                       first.get("windows_sha256")}
        verdict = (
            "GENERATED + LOADED: a gfx1010 code "
            "object was generated inside WSL "
            "(Tensile, documented venv route, work "
            "folder ~/tensile-9c/), carried back to "
            "Windows staging over /mnt/d with "
            "matching two-sided SHA-256 (%s, %s "
            "bytes, sha256 %s), and hipModuleLoadData "
            "SUCCEEDED on the RX 5700 XT after the "
            "child verified the device by name + "
            "gcnArchName gfx1010 (device: %s). Load "
            "success is the measured outcome; no "
            "performance claim is made and none was "
            "measured -- a raw module load carries "
            "no kernel signature to time against "
            "the shipped -320. %s %s"
            % (art.get("name"), art.get("windows_size"),
               art.get("sha256"),
               (load.get("child") or {}).get("device"),
               TUNING_CAVEAT, SKEW_NOTE))
        return "GENERATED + LOADED", verdict

    code_objects = gen.get("code_objects") or []
    carry_artifacts = carry.get("artifacts") or []
    hash_matched = [a for a in carry_artifacts
                    if a.get("hash_match")]
    if code_objects and hash_matched:
        err = load.get("load_error") or load.get(
            "reason") or "load not attempted"
        verdict = (
            "GENERATED, LOAD FAILED: %d code "
            "object(s) were generated in WSL and "
            "carried back to Windows staging with "
            "two-sided hashes (all match=%s), but "
            "the Route-A standalone load on the "
            "verified 5700 XT failed: %s. This is "
            "the format-skew verdict: the generated "
            "artifact's form does not load under "
            "the TheRock nightly's Windows HIP "
            "runtime as produced. %s %s"
            % (len(code_objects),
               carry.get("all_hashes_match"), err,
               TUNING_CAVEAT, SKEW_NOTE))
        return "GENERATED, LOAD FAILED", verdict

    if code_objects:
        verdict = (
            "GENERATED, LOAD FAILED: %d code "
            "object(s) were generated in WSL, but "
            "carry-back FAILED: no artifact reached "
            "Windows staging with a matching "
            "two-sided SHA-256 (%d artifact "
            "record(s), 0 hash-matched; per-artifact "
            "cp_rc/hash_match in the carry-back "
            "evidence), so there was no verified "
            "artifact to load and the Route-A load "
            "test never ran on one. %s %s"
            % (len(code_objects),
               len(carry_artifacts),
               TUNING_CAVEAT, SKEW_NOTE))
        return "GENERATED, LOAD FAILED", verdict

    if gen.get("sources_rc") == 0 \
            and gen.get("sources_ls_rc") == 0 \
            and gen.get("sources_files_present"):
        verdict = (
            "GENERATED, LOAD FAILED: Tensile's "
            "documented logic-only mode "
            "(--generate-sources-and-exit) produced "
            "kernel SOURCES for gfx1010 in WSL "
            "(%d source file(s) named in the "
            "sources listing), but "
            "no code object (.hsaco/.co) was "
            "produced to carry back or load -- the "
            "full TensileCreateLibrary run's own "
            "output (in the log) is the evidence, "
            "against the recorded prerequisite "
            "state: compiler present=%s, cmake "
            "present=%s, /opt/rocm present=%s. With "
            "no code object in hand there is no "
            "documented Windows load route for bare "
            "sources, so the load step is failed by "
            "absence, not by a loader error. %s %s"
            % (gen.get("sources_file_count"),
               setup.get("compiler_present"),
               setup.get("cmake_present"),
               setup.get("rocm_present"),
               TUNING_CAVEAT, SKEW_NOTE))
        return "GENERATED, LOAD FAILED", verdict

    # GENERATION WALLED -- name the earliest wall
    # with the failing tool's own output.
    walls = []
    if venv_ev and not venv_ev.get("venv_created", True):
        walls.append(
            "venv creation failed -- Ubuntu's "
            "python3 -m venv error (its own output): "
            "%s. The documented fix is the apt "
            "python3-venv package, which is "
            "system-wide and out of this job's "
            "write scope, so it was not attempted."
            % (venv_ev.get("output_tail") or "")[-1200:])
    if clone_ev and not clone_ev.get("clone_ok", True):
        walls.append(
            "git clone of %s failed (rc=%s): %s"
            % (TENSILE_GIT_URL, clone_ev.get("rc"),
               (clone_ev.get("output_tail") or "")[-1200:]))
    if install and not install.get("install_ok", True):
        walls.append(
            "the documented pip install of the "
            "Tensile source tree into the venv "
            "failed (rc=%s) -- pip's own output: %s"
            % ((install.get("pip_install") or {}).get("rc"),
               (install.get("pip_install") or {}).get(
                   "output_tail", ""))[-1500:])
    elif install and install.get("install_ok") \
            and not install.get("tcl_present", True):
        walls.append(
            "pip install reported success but the "
            "TensileCreateLibrary entry point is "
            "absent from the venv, so the documented "
            "generation tool is not actually "
            "available (import ok=%s)"
            % install.get("import_ok"))
    if install.get("install_ok") \
            and install.get("tcl_present"):
        attempts = gen.get("attempts") or []
        desc = []
        for a in attempts:
            if a.get("skipped"):
                desc.append("%s skipped: %s"
                            % (a["mode"], a["skipped"]))
            else:
                desc.append(
                    "%s rc=%s, tool output tail: %s"
                    % (a["mode"], a.get("rc"),
                       (a.get("output_tail") or "")[-1200:]))
        walls.append(
            "Tensile installed (import ok=%s, "
            "TensileCreateLibrary present) but no "
            "code object was generated. Attempts: "
            "%s. Prerequisite state recorded before "
            "the attempts: compiler present=%s, "
            "cmake present=%s, /opt/rocm present=%s "
            "-- ROCm and the apt toolchain are "
            "documented prerequisites (AMD install "
            "docs step 1-2) that are system-wide "
            "installs, out of this job's write "
            "scope, and absent from this distro "
            "(item 9b). Logic files, "
            "TensileCreateLibrary's documented "
            "input, are outputs of the on-device "
            "benchmark loop or pregenerated files "
            "hosted by projects such as rocBLAS; "
            "the discovery stage's finds/greps over "
            "the clone are the evidence for what "
            "was (not) available."
            % (install.get("import_ok"),
               " | ".join(desc) if desc else "none ran",
               setup.get("compiler_present"),
               setup.get("cmake_present"),
               setup.get("rocm_present")))
    if not walls:
        walls.append(
            "generation did not run to a code "
            "object; stage evidence is in the log "
            "and RESULT_JSON (a stage was skipped "
            "on the soft-deadline budget or an "
            "earlier stage ended the run)")
    verdict = ("GENERATION WALLED: %s %s %s"
               % (" ".join(walls), TUNING_CAVEAT,
                  SKEW_NOTE))
    return "GENERATION WALLED", verdict


# ---------------- main ----------------

def main():
    global GPU_STATE_START, CARRY_ARTIFACTS
    log("=== WSL TENSILE GENERATE: item 9c "
        "(bounded generation attempt: install "
        "Tensile in ~/tensile-9c/ only, generate ONE "
        "gfx1010 %s kernel for M=%d N=%d K=%d, carry "
        "back, Route-A load test) ==="
        % (PROBLEM["data_type"], PROBLEM["m"],
           PROBLEM["n"], PROBLEM["k"]))
    progress(0, TOTAL_STAGES, "start")
    ctx = {}

    def finish(category, verdict, status="done",
               extra=None):
        gpu_end = log_gpu_state("end")
        summary = {
            "item": "9c-wsl-tensile-generate",
            "status": status,
            "verdict": verdict,
            "verdict_category": category,
            "date": time.strftime("%Y-%m-%d"),
            "problem": PROBLEM,
            "tuning_caveat": TUNING_CAVEAT,
            "skew_note": SKEW_NOTE,
            "stages": ctx,
            "gpu_state_start": GPU_STATE_START,
            "gpu_state_end": gpu_end,
            "elapsed_s": round(elapsed(), 1),
        }
        if extra:
            summary.update(extra)
        emit_result(summary)
        progress(TOTAL_STAGES, TOTAL_STAGES, "done")
        log("=== WSL TENSILE GENERATE DONE "
            "(category=%s) ===" % category)
        return 0

    # ---- stage 1: LM Studio gate (fail-closed) ----
    lm_status, lm_detail = lm_loaded_models()
    if lm_status != "clear":
        verdict = ("not-run: LM Studio gate: %s: %s "
                   "%s %s"
                   % (lm_status, lm_detail,
                      TUNING_CAVEAT, SKEW_NOTE))
        log("ABORT: %s" % verdict)
        emit_result({"item": "9c-wsl-tensile-generate",
                     "status": "aborted"
                     if lm_status == "loaded"
                     else "blocked",
                     "verdict": verdict,
                     "verdict_category": "not-run",
                     "tuning_caveat": TUNING_CAVEAT,
                     "skew_note": SKEW_NOTE,
                     "gpu_state_start": None,
                     "gpu_state_end": None})
        return 0
    log("  LM Studio gate: clear (no model loaded)")
    progress(1, TOTAL_STAGES, "lm-gate-clear")

    # ---- stage 2: env header + GPU state start ----
    env = print_env_header()
    ctx["env_adapters"] = env["registry_adapters"]
    GPU_STATE_START = log_gpu_state("start")
    progress(2, TOTAL_STAGES, "env-header-done")

    # ---- stage 3: locate wsl.exe + inventory ----
    wsl_exe, wsl_checked = locate_wsl_exe()
    if wsl_exe is None:
        verdict = (
            "not-run: WSL/distro missing: wsl.exe "
            "was not found at any System32 candidate "
            "or on PATH (checked: %s), contradicting "
            "item 9b's verified state -- recorded "
            "as-is. %s"
            % ([c["path"] for c in wsl_checked],
               TUNING_CAVEAT))
        log("--- verdict ---")
        log("  verdict: %s" % verdict)
        ctx["wsl_exe_checked"] = wsl_checked
        return finish("not-run", verdict,
                      extra={"wsl_exe": None})
    log("  wsl.exe: %s" % wsl_exe)
    presence = check_wsl_presence(wsl_exe)
    ctx["presence"] = presence
    distro = pick_distro(presence["distros"])
    progress(3, TOTAL_STAGES, "wsl-presence-done")
    if distro is None:
        verdict = (
            "not-run: WSL/distro missing: wsl.exe "
            "exists at %s but no installed distro "
            "was listed (-l -v rc=%s, -l -q rc=%s; "
            "verbatim output in the log), "
            "contradicting item 9b's verified "
            "Ubuntu-24.04 -- recorded as-is. %s"
            % (wsl_exe, presence["list_v_rc"],
               presence["list_q_rc"], TUNING_CAVEAT))
        log("--- verdict ---")
        log("  verdict: %s" % verdict)
        return finish("not-run", verdict,
                      extra={"wsl_exe": str(wsl_exe)})
    distro_name = distro["name"]
    log("  distro chosen: %s (state=%s, version=%s)"
        % (distro_name, distro.get("state"),
           distro.get("version")))
    ctx["distro"] = distro

    # ---- stage 4: in-distro setup ----
    home = distro_home(wsl_exe, distro_name)
    if home is None:
        verdict = (
            "not-run: the distro '%s' did not yield "
            "a usable $HOME (printenv failed), so "
            "the sanctioned work folder cannot be "
            "located; nothing was written anywhere. "
            "%s" % (distro_name, TUNING_CAVEAT))
        log("--- verdict ---")
        log("  verdict: %s" % verdict)
        return finish("not-run", verdict)
    work = home.rstrip("/") + "/" + DISTRO_WORK_NAME
    ctx["distro_home"] = home
    ctx["distro_work"] = work
    log("  in-distro work folder (the ONE sanctioned "
        "write scope): %s" % work)
    setup = stage_setup_workdir(wsl_exe, distro_name,
                                work)
    ctx["setup"] = setup
    progress(4, TOTAL_STAGES, "distro-setup-done")
    if not setup.get("workdir_created"):
        category, verdict = build_verdict(ctx)
        log("--- verdict ---")
        log("  verdict: %s" % verdict)
        return finish(category, verdict)

    # ---- stage 5: venv ----
    venv_ev = stage_create_venv(wsl_exe, distro_name,
                                work)
    ctx["venv"] = venv_ev
    progress(5, TOTAL_STAGES, "venv-done")
    if not venv_ev.get("venv_created"):
        category, verdict = build_verdict(ctx)
        log("--- verdict ---")
        log("  category: %s" % category)
        log("  verdict: %s" % verdict)
        return finish(category, verdict)

    # ---- stage 6: clone ----
    clone_ev = stage_clone_tensile(wsl_exe,
                                   distro_name, work)
    ctx["clone"] = clone_ev
    progress(6, TOTAL_STAGES, "clone-done")
    if not clone_ev.get("clone_ok"):
        category, verdict = build_verdict(ctx)
        log("--- verdict ---")
        log("  category: %s" % category)
        log("  verdict: %s" % verdict)
        return finish(category, verdict)

    # ---- stage 7: pip install ----
    install_ev = stage_pip_install(wsl_exe,
                                   distro_name, work)
    ctx["install"] = install_ev
    progress(7, TOTAL_STAGES, "install-done")
    if not install_ev.get("install_ok") \
            or not install_ev.get("tcl_present"):
        category, verdict = build_verdict(ctx)
        log("--- verdict ---")
        log("  category: %s" % category)
        log("  verdict: %s" % verdict)
        return finish(category, verdict)

    # ---- stage 8: discover logic + configs ----
    discover_ev = stage_discover_logic(wsl_exe,
                                       distro_name,
                                       work)
    ctx["discover"] = discover_ev
    progress(8, TOTAL_STAGES, "discover-done")

    # ---- stage 9: generation attempts ----
    if deadline_hit():
        ctx["generate"] = {"attempts": [{
            "mode": "all",
            "skipped": "soft deadline %ds already "
                       "hit before the generation "
                       "stage" % SOFT_DEADLINE_S}]}
        log("  generation SKIPPED: soft deadline "
            "already hit; recorded honestly")
    else:
        gen_ev = stage_generate(wsl_exe, distro_name,
                                work, install_ev,
                                discover_ev)
        ctx["generate"] = gen_ev
    progress(9, TOTAL_STAGES, "generation-done")

    # ---- stage 10: carry-back ----
    code_objects = (ctx.get("generate") or {}).get(
        "code_objects") or []
    carry_ev = stage_carryback(wsl_exe, distro_name,
                               code_objects)
    ctx["carryback"] = carry_ev
    CARRY_ARTIFACTS = carry_ev.get("artifacts") or []
    progress(10, TOTAL_STAGES, "carryback-done")

    # ---- stage 11: Windows load test ----
    load_ev = stage_load_test()
    ctx["load"] = load_ev
    progress(11, TOTAL_STAGES, "load-test-done")

    # ---- stage 12: verdict ----
    category, verdict = build_verdict(ctx)
    log("--- verdict ---")
    log("  category: %s" % category)
    log("  verdict: %s" % verdict)
    return finish(category, verdict)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        try:
            emit_result({
                "item": "9c-wsl-tensile-generate",
                "status": "blocked",
                "verdict": ("not-run: script crashed "
                            "before completion; see "
                            "traceback above. "
                            + TUNING_CAVEAT + " "
                            + SKEW_NOTE),
                "verdict_category": "not-run",
                "tuning_caveat": TUNING_CAVEAT,
                "skew_note": SKEW_NOTE,
                "gpu_state_start": GPU_STATE_START,
                "gpu_state_end": None})
        except Exception:
            pass
        sys.exit(13)
