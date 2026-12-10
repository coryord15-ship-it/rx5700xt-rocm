# records-retest.py
#
# Joe Link job: RECORDS RETEST for the RX 5700 XT
# rolling queue, item 4d.
#
# Why this exists: the Dec 9, 2026 reproducibility-
# gap audit (hidden_files/reproducibility-gap-
# audit-20261209.md) closed every recoverable gap in
# the project record EXCEPT G-1: GPU clock/power
# state was never recorded for the Dec 8-9 headline
# performance runs, and that gap is PERMANENT for
# those runs -- it cannot be reconstructed after
# the fact. Cory's order (Dec 9, 10:19): "retest
# what you have to for the numbers." This job
# reruns ONLY the four headline perf measurements,
# now under the full documentation standard, so the
# record gains fully-documented numbers alongside
# the originals. The tuning sweep is NOT rerun:
# its per-solution output was RECOVERED in the
# recovery pass, so it is out of scope by this
# item's own rule.
#
# Stages (each stage fails CLOSED independently --
# one stage failing never kills the others; every
# stage records its own verdict):
#   1. fp16-gemm: rocBLAS FP16 GEMM baseline sweep
#      on the RX 5700 XT (gfx1010), via the gfx1010
#      venv's rocblas.dll exactly as in
#      gfx1010-first-test.py's sweep child: FP16
#      correctness gate at 128^3 (signed +/-1/128
#      inputs, CPU FP32 reference, pass bar
#      max_abs_diff <= 1e-3 + 2e-2 * ref_max -- the
#      original gate), then M in {320, 640, 768,
#      896, 1024, 2048}, N = K = 4096, warmup
#      10 rounds of 3 calls, median of 11 measures
#      of 3 calls, HIP-event timing. Report TF per
#      shape. ORIGINAL (Dec 8, clock state
#      unrecorded): 4.1-4.3 TF.
#   2. int8-gemm: INT8 GEMM sweep via the proven
#      ctypes rocBLAS rocblas_gemm_ex route from
#      int8-gemm-probe.py (R_8I x R_8I -> R_32I,
#      compute R_32I): exact-int64 correctness gate
#      at (256,256,256) and (320,4096,4096) --
#      max_abs_diff MUST be 0 or the shape is never
#      swept -- then the SAME shapes as stage 1.
#      Report TOPS per shape. torch._int_mm /
#      hipBLASLt are NOT used (proven broken /
#      excluded on gfx1010). ORIGINAL (Dec 9, clock
#      state unrecorded): 5.17-5.33 TOPS.
#   3. baseline-27b: llama-cli target-alone on the
#      RX 9070 XT, Qwen3.8-27B UD-IQ4_XS, the same
#      3 fixed prompts x 128 tokens as item 2's
#      final speculative-bench.py arm A (prompts
#      copied verbatim below), non-interactive flag
#      runtime-verified from llama-cli's own
#      --help, device pinned BY NAME (9070 XT ->
#      its ROCm device id from --list-devices),
#      fail-closed tg parse, per-run device
#      evidence gate copied from speculative-
#      bench.py. ORIGINAL (Dec 9, job 20261209-
#      093324, clock state unrecorded): 38.09 tok/s
#      mean tg.
#   4. vulkan-4b: fork llama-bench Vulkan arm
#      copied from vulkan-quant-ab.py arm V:
#      Qwen3.5-4B-UD-Q4_K_XL on the 5700 XT,
#      device matched BY NAME from the fork's own
#      --list-devices (-sm none -dev <VulkanN>),
#      -p 128 -n 64 -ngl 99. ORIGINAL (Dec 9, job
#      20261209-094701, clock state unrecorded):
#      pp128 615.50 t/s, tg64 86.80 t/s.
#
# New numbers are reported ALONGSIDE the originals
# (in the per-stage logs and in RESULT_JSON, under
# "original" keys) -- never silently replacing
# them.
#
# Documentation standard (every stage): environment
# header (ROCm/torch versions, driver if readable,
# venv, GPU name+arch, input file names AND sizes);
# GPU clock/power sampled at start AND end (the
# proven amdsmi/rocm-smi route from fsr-gate1b; if
# no route yields data, that is reported in-band --
# never faked); PROGRESS lines
# (label/done/total/value); per-run timeouts and a
# soft deadline of 6000 s, comfortably under the
# 7200 s Joe Link agent hard cap.
#
# House rules: both GPU stages verify the device
# by name AND arch before measuring (never
# benchmark the wrong card); LM Studio gate
# fail-closed exactly as in mtp-sidecar-bench.py /
# fsr-gate1b (clear ONLY on a well-formed 200 with
# no model loaded, or a definitive connection-
# refused on 127.0.0.1:1298; loaded or
# indeterminate aborts every stage cleanly, with
# the gate result recorded as each stage's
# verdict); no process killing (only
# subprocess.run timeouts on this script's own
# children); no LM Studio / Unsloth state changes;
# no writes outside this job's own run folder
# under gfx1010-test (the GEMM child script + its
# results JSON live there; stages 3-4 write
# nothing); argv-form subprocess only; stdin
# DEVNULL for every child. Stdlib only in this
# parent; the GEMM child runs under the gfx1010
# venv's python and uses its numpy + the venv's
# rocblas.dll / amdhip64 DLLs via ctypes, exactly
# as the proven scripts did. ASCII only.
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

# ---------------- constants ----------------

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
TEST_ROOT = BASE / "gfx1010-test"
TEST_VENV = TEST_ROOT / "venv-gfx1010"
RUN_DIR = TEST_ROOT / ("run-records-retest-"
                       + time.strftime("%Y%m%d-%H%M%S"))

LEM_BUILD = Path(r"D:\YourProject\moe-arm2"
                 r"\lemonade-b1392\build")
CLI_EXE = LEM_BUILD / "llama-cli.exe"

FORK = Path(r"D:\YourProject\moe-arm2\fork")
FORK_CLI = FORK / "llama-cli.exe"
FORK_BENCH = FORK / "llama-bench.exe"

TARGET_PREFERRED = Path(
    r"C:\Users\coryo\.cache\huggingface\hub"
    r"\models--unsloth--Qwen3.8-27B-GGUF\snapshots"
    r"\4ca720788d1e01f1bff70c033e0d0028fd02e502"
    r"\Qwen3.8-27B-UD-IQ4_XS.gguf")
TARGET_FALLBACK = Path(
    r"C:\Users\coryo\.lmstudio\models\unsloth"
    r"\Qwen3.8-27B-GGUF\Qwen3.8-27B-UD-Q4_K_M.gguf")
MODEL_4B = Path(
    r"C:\Users\coryo\.cache\huggingface\hub"
    r"\models--unsloth--Qwen3.5-4B-MTP-GGUF"
    r"\snapshots"
    r"\86835bf9949e4d14d6860f7910b1340ad4f271a9"
    r"\Qwen3.5-4B-UD-Q4_K_XL.gguf")

LM_BASE = "http://127.0.0.1:1298"
SOFT_DEADLINE_S = 6000
GEMM_CHILD_TIMEOUT_S = 2400
RUN_TIMEOUT_S = 420
BENCH_TIMEOUT_S = 600
HELP_TIMEOUT_S = 60
SMI_TIMEOUT_S = 60
CHILD_TIMEOUT_S = 120

CANDIDATE_VENVS = [
    BASE / "venv-rocm10",
    TEST_VENV,
    BASE / "igpu-test" / "venv-igpu",
]

# The originals these reruns sit alongside. Never
# overwritten, never hidden: every stage verdict
# and the final RESULT_JSON carry them.
ORIGINALS = {
    "fp16-gemm": {
        "tf_range": [4.1, 4.3],
        "note": ("Dec 8, 2026, gfx1010-first-test.py; "
                 "GPU clock/power state unrecorded "
                 "(audit gap G-1, permanent)"),
    },
    "int8-gemm": {
        "tops_range": [5.17, 5.33],
        "note": ("Dec 9, 2026, int8-gemm-probe.py "
                 "job 20261209-100249; GPU "
                 "clock/power state unrecorded "
                 "(audit gap G-1, permanent)"),
    },
    "baseline-27b": {
        "tg_mean_tps": 38.09,
        "note": ("Dec 9, 2026, speculative-bench.py "
                 "job 20261209-093324 arm A; GPU "
                 "clock/power state unrecorded "
                 "(audit gap G-1, permanent)"),
    },
    "vulkan-4b": {
        "pp128_tps": 615.50,
        "tg64_tps": 86.80,
        "note": ("Dec 9, 2026, vulkan-quant-ab.py "
                 "job 20261209-094701 arm V; GPU "
                 "clock/power state unrecorded "
                 "(audit gap G-1, permanent)"),
    },
}

STAGE_IDS = ["fp16-gemm", "int8-gemm",
             "baseline-27b", "vulkan-4b"]
TOTAL_STAGES = len(STAGE_IDS)
START = time.time()

# Stage 3: the same 3 fixed prompts as item 2's
# final speculative-bench.py, copied verbatim.
N_PREDICT = 128
CTX = 4096
NONINTERACTIVE_CANDIDATES = [
    "--no-conversation", "-no-cnv",
    "--single-turn", "-st", "--no-cnv"]
VERBOSITY_CANDIDATES = ["--verbose", "-v"]
KNOWN_CARD_NEEDLES = ("9070", "5700")
PROMPTS = [
    ("code",
     "Write a Python function that computes the nth "
     "Fibonacci number iteratively, then explain its "
     "time and space complexity step by step:"),
    ("repetitive",
     "The quick brown fox jumps over the lazy dog. "
     "The quick brown fox jumps over the lazy dog. "
     "The quick brown fox jumps over the lazy dog. "
     "Continue this exact pattern, numbering each "
     "repetition as you go:"),
    ("chat",
     "User: I am planning a weekend trip to the "
     "mountains with my family. What should I pack "
     "and what activities do you recommend?\n"
     "Assistant:"),
]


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


def log_tail(out, n=30):
    for line in (out or "").strip().splitlines()[-n:]:
        log("    %s" % line.rstrip())


# ---------------- subprocess helper ----------------

def run_capture(exe, args, timeout_s, cwd=None):
    """argv-form only; stdin DEVNULL; bounded
    timeout. subprocess.run's timeout terminates
    only that child -- nothing else on the machine
    is ever touched."""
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
# fail-closed version, also carried by fsr-gate1b).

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
                          CHILD_TIMEOUT_S)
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
                          CHILD_TIMEOUT_S)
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
    log("  candidate venvs (existence only; never "
        "created or modified):")
    for v in CANDIDATE_VENVS:
        py = v / "Scripts" / "python.exe"
        log("    venv: %s (present=%s, python=%s)"
            % (v, v.is_dir(),
               py if py.is_file() else "missing"))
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
    log("  input files (name + size):")
    for p in (TARGET_PREFERRED, TARGET_FALLBACK,
              MODEL_4B, CLI_EXE, FORK_CLI, FORK_BENCH):
        log("    %s (%s bytes)"
            % (p, file_size_or_none(p)))
    log("  expected GPUs: AMD Radeon RX 5700 XT "
        "(gfx1010, RDNA1) -- stages 1, 2, 4; AMD "
        "Radeon RX 9070 XT (gfx1201, RDNA4) -- stage "
        "3. Presence counts ONLY when an enumeration "
        "route names the card AND its arch; indexes "
        "are never assumed.")
    return {"venv_probe": probe,
            "registry_adapters": adapters,
            "cim_lines": cim_lines}


# ---------------- GPU clock / power ----------------
# Proven route from fsr-gate1b: amdsmi / rocm-smi
# executables inside the project venvs. If no route
# yields data, the state is reported in-band as
# unavailable -- never faked.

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


# ---------------- GEMM child (stages 1 + 2) ----------------
# Runs under the gfx1010 venv's python. Reuses the
# proven ctypes routes: stage 1 = gfx1010-first-
# test.py's sweep child (rocBLAS gemm_ex FP16,
# F32 compute); stage 2 = int8-gemm-probe.py's
# gemm_ex INT8 route. The two sections are
# independent inside the child as well: a failure
# in one is recorded and the other still runs.
# Results JSON is flushed after every record so a
# hard crash still leaves earlier findings on disk.

GEMM_CHILD_CODE = r'''
import ctypes
import glob
import hashlib
import json
import os
import site
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROC_F16_R = 150
ROC_F32_R = 151
ROC_I8_R = 160
ROC_I32_R = 162
ROC_OP_N = 111
ROC_ALGO_STD = 0

HIPM_H2D = 1
HIPM_D2H = 2

SHAPES = [320, 640, 768, 896, 1024, 2048]
N = 4096
K = 4096
SEED = 20261130
SEED_I8 = 20261209

T0 = time.time()
SECTION_BUDGET_S = 1000


def log(msg=""):
    print(msg, flush=True)


def progress(label, done, total, value):
    print("PROGRESS label=%s done=%d total=%d value=%s"
          % (label, done, total, value), flush=True)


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

    def arch_confirmed(self, idx):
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
        self._alpha_f = ctypes.c_float(1.0)
        self._beta_f = ctypes.c_float(0.0)
        self._paf = ctypes.cast(
            ctypes.byref(self._alpha_f), VP)
        self._pbf = ctypes.cast(
            ctypes.byref(self._beta_f), VP)
        self._alpha_i = ctypes.c_int32(1)
        self._beta_i = ctypes.c_int32(0)
        self._pai = ctypes.cast(
            ctypes.byref(self._alpha_i), VP)
        self._pbi = ctypes.cast(
            ctypes.byref(self._beta_i), VP)

    def gemm_ex_fp16(self, m, n, k, a_ptr, b_ptr, c_ptr):
        """FP16 GEMM as in gfx1010-first-test.py:
        F16 data in/out, F32 compute, alpha/beta as
        float. Column-major, no transposes."""
        VP = ctypes.c_void_p
        return self.lib.rocblas_gemm_ex(
            self.handle, ROC_OP_N, ROC_OP_N, m, n, k,
            self._paf, VP(a_ptr), ROC_F16_R, m,
            VP(b_ptr), ROC_F16_R, k, self._pbf,
            VP(c_ptr), ROC_F16_R, m,
            VP(c_ptr), ROC_F16_R, m,
            ROC_F32_R, ROC_ALGO_STD, 0, 0)

    def gemm_ex_i8(self, m, n, k, a_ptr, b_ptr, c_ptr):
        """INT8 GEMM as in int8-gemm-probe.py:
        R_8I x R_8I -> R_32I, compute R_32I,
        alpha=1 beta=0 (int32 storage). Column-
        major, no transposes: lda=m, ldb=k, ldc=m."""
        VP = ctypes.c_void_p
        return self.lib.rocblas_gemm_ex(
            self.handle, ROC_OP_N, ROC_OP_N, m, n, k,
            self._pai, VP(a_ptr), ROC_I8_R, m,
            VP(b_ptr), ROC_I8_R, k, self._pbi,
            VP(c_ptr), ROC_I32_R, m,
            VP(c_ptr), ROC_I32_R, m,
            ROC_I32_R, ROC_ALGO_STD, 0, 0)


def median(vals):
    s = sorted(vals)
    return s[len(s) // 2]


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


def int_pair(np, m, k, n, seed):
    """Small-range random INTEGER inputs, values in
    [-8, 7]: with K <= 4096 the exact product stays
    far inside int32/int64 range (int8-gemm-probe)."""
    rng = np.random.default_rng(seed)
    a = rng.integers(-8, 8, size=(m, k), dtype=np.int8)
    b = rng.integers(-8, 8, size=(k, n), dtype=np.int8)
    return a, b


def main():
    env_dir = sys.argv[1]
    out_path = sys.argv[2]
    expect_root = Path(env_dir).resolve()
    log("gemm child env_dir=%s" % env_dir)
    state = {"env_dir": env_dir, "device": None,
             "provenance": {},
             "fp16": {"status": "not-run",
                      "records": []},
             "int8": {"status": "not-run",
                      "records": []}}

    def save():
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1)
        os.replace(tmp, out_path)

    save()

    def fatal_both(msg, rc):
        state["fatal"] = msg
        state["fp16"]["status"] = "fail: " + msg
        state["int8"]["status"] = "fail: " + msg
        save()
        log("FATAL: %s" % msg)
        return rc

    # ---------- identity: DLLs + HIP device pin ----
    disc = discover(expect_root)
    log("rocblas.dll: %s" % disc["rocblas"])
    log("amdhip64: %s" % disc["hip"])
    if not disc["rocblas"] or not disc["hip"]:
        return fatal_both("stack DLLs not found", 14)
    if not disc["rocblas_under"] or not disc["hip_under"]:
        return fatal_both(
            "a stack DLL resolved outside the venv", 14)
    tl = os.path.join(os.path.dirname(disc["rocblas"]),
                      "rocblas", "library")
    if os.path.isdir(tl):
        os.environ.setdefault(
            "ROCBLAS_TENSILE_LIBPATH", tl)
        log("ROCBLAS_TENSILE_LIBPATH: %s" % tl)

    import numpy as np
    state["numpy"] = np.__version__
    try:
        import torch
        state["torch"] = torch.__version__
        try:
            state["hip_version"] = torch.version.hip
        except Exception:
            state["hip_version"] = None
    except Exception as e:
        state["torch"] = "unavailable: %r" % (e,)
    save()

    hip = Hip(disc["hip"])
    info, ok = provenance(disc["hip"])
    state["provenance"]["amdhip64"] = info
    save()
    if not ok:
        return fatal_both("amdhip64 provenance failed",
                          14)
    rc = hip.lib.hipInit(0)
    if rc != 0:
        return fatal_both("hipInit rc=%d" % rc, 21)
    cnt = ctypes.c_int(0)
    rc = hip.lib.hipGetDeviceCount(ctypes.byref(cnt))
    if rc != 0 or cnt.value < 1:
        return fatal_both(
            "hipGetDeviceCount rc=%d" % rc, 21)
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
        return fatal_both(
            "no HIP device named 5700; refusing to "
            "benchmark any other card", 21)
    if not hip.arch_confirmed(dev_idx):
        return fatal_both(
            "pinned device arch not confirmed as "
            "gfx1010; refusing to run", 21)
    rc = hip.lib.hipSetDevice(dev_idx)
    if rc != 0:
        return fatal_both("hipSetDevice rc=%d" % rc, 21)
    state["device"] = {"index": dev_idx,
                        "name": dev_name,
                        "arch": "gfx1010",
                        "arch_confirmed": True}
    save()
    log("pinned HIP device %d: %s (arch gfx1010 "
        "confirmed)" % (dev_idx, dev_name))
    progress("gemm-child", 1, 3, "pinned-gfx1010")

    rb = None
    try:
        rb = Rocblas(disc["rocblas"])
        info, ok = provenance(disc["rocblas"])
        state["provenance"]["rocblas.dll"] = info
        save()
        if not ok:
            rb = None
            log("rocblas.dll provenance failed: %s"
                % info)
    except Exception as e:
        log("rocblas handle exception: %r" % (e,))
    if rb is None:
        return fatal_both("rocBLAS path unavailable",
                          14)
    progress("gemm-child", 2, 3, "rocblas-ready")

    def time_gemm(call, hip):
        for _ in range(10):
            for _ in range(3):
                call()
        hip.lib.hipDeviceSynchronize()
        times = []
        for _ in range(11):
            times.append(hip.time_calls(call, 3))
        return median(times)

    # ---------- stage 1 section: FP16 --------------
    try:
        sec = state["fp16"]
        # Correctness gate, exactly the original:
        # 128^3, signed +/-1/128 inputs, CPU FP32
        # reference, pass bar 1e-3 + 2e-2 * ref_max.
        pm = pn = pk = 128
        pa_f, pb_f = signed_pair(np, pm, pk, pn, SEED)
        pref = pa_f @ pb_f
        pref_max = float(np.max(np.abs(pref)))
        da = hip.malloc(pm * pk * 2)
        db = hip.malloc(pk * pn * 2)
        dc = hip.malloc(pm * pn * 2)
        try:
            hip.h2d(da, to_colmajor_bytes(
                np, pa_f, np.float16))
            hip.h2d(db, to_colmajor_bytes(
                np, pb_f, np.float16))
            rc = rb.gemm_ex_fp16(pm, pn, pk, da.value,
                                 db.value, dc.value)
            if rc != 0:
                sec["correctness"] = {
                    "status": "error",
                    "rocblas_status": rc}
                raw = None
            else:
                hip.lib.hipDeviceSynchronize()
                raw = hip.d2h(dc, pm * pn * 2)
        finally:
            hip.free(da)
            hip.free(db)
            hip.free(dc)
        if raw is not None:
            got = np.frombuffer(
                raw, dtype=np.float16).astype(
                np.float32).reshape((pm, pn), order="F")
            md = float(np.max(np.abs(got - pref)))
            passed = md <= 1e-3 + 2e-2 * pref_max
            sec["correctness"] = {
                "status": "pass" if passed else "wrong",
                "max_abs_diff": md,
                "tol": "1e-3 + 2e-2 * ref_max",
                "ref_max": pref_max}
        log("  fp16 correctness: %s"
            % sec.get("correctness"))
        save()
        if sec.get("correctness", {}).get(
                "status") != "pass":
            sec["status"] = (
                "fail: FP16 correctness gate did not "
                "pass; sweep not run")
            save()
        else:
            done = 0
            for m in SHAPES:
                if time.time() - T0 > SECTION_BUDGET_S:
                    sec["status"] = (
                        "incomplete: section time "
                        "budget hit at M=%d" % m)
                    save()
                    break
                a_f, b_f = signed_pair(np, m, K, N,
                                       SEED + m)
                a_bytes = to_colmajor_bytes(
                    np, a_f, np.float16)
                b_bytes = to_colmajor_bytes(
                    np, b_f, np.float16)
                del a_f, b_f
                da = hip.malloc(len(a_bytes))
                db = hip.malloc(len(b_bytes))
                dc = hip.malloc(m * N * 2)
                try:
                    hip.h2d(da, a_bytes)
                    hip.h2d(db, b_bytes)
                    del a_bytes, b_bytes

                    def call(m=m, da=da, db=db, dc=dc):
                        rc = rb.gemm_ex_fp16(
                            m, N, K, da.value,
                            db.value, dc.value)
                        if rc != 0:
                            raise RuntimeError(
                                "gemm_ex_fp16 rc=%d"
                                % rc)

                    med = time_gemm(call, hip)
                finally:
                    hip.free(da)
                    hip.free(db)
                    hip.free(dc)
                tf = 2.0 * m * N * K / (med / 1e3) / 1e12
                rec = {"m": m, "n": N, "k": K,
                       "median_ms": med, "tf": tf}
                sec["records"].append(rec)
                save()
                done += 1
                progress("fp16-sweep", done,
                         len(SHAPES), "M%d" % m)
                log("  fp16 M=%d: %.2f TF (median "
                    "%.3f ms)" % (m, tf, med))
            if sec["status"] == "not-run":
                sec["status"] = (
                    "ok" if len(sec["records"])
                    == len(SHAPES) else "incomplete")
                save()
    except Exception as e:
        state["fp16"]["status"] = (
            "fail: exception %r" % (e,))
        save()
        log("  fp16 section exception: %r" % (e,))
    progress("gemm-child", 3, 3, "fp16-done")

    # ---------- stage 2 section: INT8 --------------
    try:
        sec = state["int8"]

        def rocblas_correct_i8(m, n, k, a, b, ref):
            a_bytes = np.ascontiguousarray(
                a.T).tobytes()
            b_bytes = np.ascontiguousarray(
                b.T).tobytes()
            da = hip.malloc(len(a_bytes))
            db = hip.malloc(len(b_bytes))
            dc = hip.malloc(m * n * 4)
            try:
                hip.h2d(da, a_bytes)
                hip.h2d(db, b_bytes)
                rc = rb.gemm_ex_i8(m, n, k, da.value,
                                   db.value, dc.value)
                if rc != 0:
                    return {"status": "error",
                            "rocblas_status": rc}
                rc2 = hip.lib.hipDeviceSynchronize()
                if rc2 != 0:
                    return {"status": "error",
                            "rocblas_status": rc2,
                            "where": "sync"}
                raw = hip.d2h(dc, m * n * 4)
            finally:
                hip.free(da)
                hip.free(db)
                hip.free(dc)
            got = np.frombuffer(
                raw, dtype=np.int32).reshape(
                (m, n), order="F").astype(np.int64)
            md = int(np.max(np.abs(got - ref)))
            return {"status": "exact" if md == 0
                    else "wrong", "max_abs_diff": md}

        # Exact-int64 correctness gate (original
        # shapes and rule): max_abs_diff MUST be 0.
        res = {}
        gate_ok = True
        for (m, n, k) in [(256, 256, 256),
                          (320, 4096, 4096)]:
            a, b = int_pair(np, m, k, n,
                            SEED_I8 + m + k)
            ref = a.astype(np.int64) @ b.astype(np.int64)
            r = rocblas_correct_i8(m, n, k, a, b, ref)
            res["%dx%dx%d" % (m, n, k)] = r
            log("  int8 correctness %dx%dx%d: %s"
                % (m, n, k, r))
            if r.get("status") != "exact":
                gate_ok = False
                break
        sec["correctness"] = res
        sec["gate"] = ("exact int64, max_abs_diff "
                       "must be 0")
        save()
        if not gate_ok:
            sec["status"] = (
                "fail: INT8 exact correctness gate "
                "did not pass; sweep not run")
            save()
        else:
            done = 0
            for m in SHAPES:
                if time.time() - T0 > \
                        2 * SECTION_BUDGET_S:
                    sec["status"] = (
                        "incomplete: section time "
                        "budget hit at M=%d" % m)
                    save()
                    break
                a, b = int_pair(np, m, K, N,
                                SEED_I8 + m)
                a_bytes = np.ascontiguousarray(
                    a.T).tobytes()
                b_bytes = np.ascontiguousarray(
                    b.T).tobytes()
                del a, b
                da = hip.malloc(len(a_bytes))
                db = hip.malloc(len(b_bytes))
                dc = hip.malloc(m * N * 4)
                try:
                    hip.h2d(da, a_bytes)
                    hip.h2d(db, b_bytes)
                    del a_bytes, b_bytes

                    def call(m=m, da=da, db=db, dc=dc):
                        rc = rb.gemm_ex_i8(
                            m, N, K, da.value,
                            db.value, dc.value)
                        if rc != 0:
                            raise RuntimeError(
                                "gemm_ex_i8 rc=%d"
                                % rc)

                    med = time_gemm(call, hip)
                finally:
                    hip.free(da)
                    hip.free(db)
                    hip.free(dc)
                tops = 2.0 * m * N * K / (med / 1e3) / 1e12
                rec = {"m": m, "n": N, "k": K,
                       "median_ms": med, "tops": tops}
                sec["records"].append(rec)
                save()
                done += 1
                progress("int8-sweep", done,
                         len(SHAPES), "M%d" % m)
                log("  int8 M=%d: %.2f TOPS (median "
                    "%.3f ms)" % (m, tops, med))
            if sec["status"] == "not-run":
                sec["status"] = (
                    "ok" if len(sec["records"])
                    == len(SHAPES) else "incomplete")
                save()
    except Exception as e:
        state["int8"]["status"] = (
            "fail: exception %r" % (e,))
        save()
        log("  int8 section exception: %r" % (e,))
    save()
    log("gemm child done: fp16=%s int8=%s"
        % (state["fp16"]["status"],
           state["int8"]["status"]))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(13)
'''


# ---------------- stages 1 + 2: GEMM child runner ----------------

def run_gemm_child():
    """Run the GEMM child once under the gfx1010
    venv. Returns (state_or_None, detail). The child
    itself keeps stages 1 and 2 independent."""
    venv_py = TEST_VENV / "Scripts" / "python.exe"
    if not venv_py.is_file():
        return None, ("gfx1010 venv python not found "
                      "at %s" % venv_py)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    child_path = RUN_DIR / "gemm_child.py"
    child_path.write_text(GEMM_CHILD_CODE,
                          encoding="utf-8")
    out_path = RUN_DIR / "gemm-results.json"
    log("run dir: %s" % RUN_DIR)
    log("+ %s %s %s %s" % (venv_py, child_path,
                           TEST_VENV, out_path))
    rc, out = run_capture(
        venv_py, [str(child_path), str(TEST_VENV),
                  str(out_path)],
        GEMM_CHILD_TIMEOUT_S)
    log_tail(out, 60)
    log("  gemm child rc=%s" % rc)
    if not out_path.is_file():
        return None, ("gemm child produced no "
                      "results file (rc=%s)" % rc)
    try:
        state = json.loads(
            out_path.read_text(encoding="utf-8"))
    except Exception as e:
        return None, ("gemm results unreadable: %r"
                      % (e,))
    return state, "rc=%s" % rc


def gemm_stage_result(state, detail, key, unit):
    """Build one GEMM stage's verdict from the child
    state. `key` is 'fp16' or 'int8'; `unit` 'tf' or
    'tops'."""
    if state is None:
        return {"status": "fail: %s" % detail,
                "records": [], "correctness": None}
    sec = state.get(key) or {}
    res = {"status": sec.get("status", "not-run"),
           "records": sec.get("records", []),
           "correctness": sec.get("correctness"),
           "device": state.get("device"),
           "child_detail": detail}
    if key == "int8":
        res["gate"] = sec.get("gate")
    vals = [r.get(unit) for r in res["records"]
            if r.get(unit) is not None]
    if vals:
        res["range"] = [min(vals), max(vals)]
    return res


# ---------------- stage 3 helpers (from speculative-bench) ----

def flag_in_help(help_text, spelling):
    """True if `spelling` appears in the help text as
    a standalone token (start-of-token boundary on
    the left, non-word char or end on the right), so
    that e.g. '-m' does not match inside '--model'."""
    pat = r"(?<![\w-])" + re.escape(spelling) \
        + r"(?![\w-])"
    return re.search(pat, help_text) is not None


def pick_flag(help_text, candidates, what):
    """Return the first candidate spelling verified
    in the help text, or None (caller fails closed)."""
    for cand in candidates:
        if flag_in_help(help_text, cand):
            log("  flag verified: %s -> %s" % (what, cand))
            return cand
    log("  flag NOT verified for %s (tried %s)"
        % (what, ", ".join(candidates)))
    return None


def fetch_help(exe):
    rc, out = run_capture(exe, ["--help"],
                          HELP_TIMEOUT_S, cwd=exe.parent)
    log("--- %s --help rc=%s (%d chars)"
        % (exe.name, rc, len(out)))
    if rc is None:
        # Timeout or spawn error: the captured text
        # (e.g. a "[TIMEOUT after 60s]" marker) is not
        # help text. Return "" so the caller fails
        # closed instead of trusting it.
        log("  %s --help failed/timed out; treating "
            "as no help text" % exe.name)
        return ""
    return out


def list_devices(exe):
    """Parse the binary's --list-devices into
    {device_id_token: name}. Lines look like
    'ROCm0: AMD Radeon RX 5700 XT (8176 MiB)'."""
    rc, out = run_capture(exe, ["--list-devices"],
                          HELP_TIMEOUT_S, cwd=exe.parent)
    log("--- %s --list-devices rc=%s" % (exe.name, rc))
    devs = {}
    for line in out.splitlines():
        if line.strip():
            log("    %s" % line.rstrip())
        m = re.match(r"\s*([A-Za-z]+\d+):\s*(.+)", line)
        if m and ("Radeon" in m.group(2)
                  or "Graphics" in m.group(2)):
            devs[m.group(1)] = m.group(2).strip()
    return devs


def find_device(devs, needle):
    for dev_id, name in devs.items():
        if needle in name:
            return dev_id, name
    return None, None


def parse_perf(out):
    """Return (tg_tps, pp_tps) from llama.cpp timing
    lines. Fails closed: tg stays None unless a line
    containing 'eval time' but not 'prompt eval'
    matched -- an unlabelled 'tokens per second'
    figure is never promoted to the generation
    rate."""
    tg = pp = None
    for line in out.splitlines():
        m = re.search(r"([\d]+\.[\d]+)\s*tokens per second",
                      line)
        if not m:
            continue
        val = float(m.group(1))
        if "prompt eval" in line:
            pp = val
        elif "eval time" in line:
            tg = val
    return tg, pp


def check_device_evidence(out, args, banner_needles,
                          pinned):
    """Decide whether a finished run's device
    evidence is trustworthy (copied from
    speculative-bench.py). Rules, in order:
      1. Output names every expected card: trusted.
      2. Output names a known card NOT expected:
         NOT trusted (contradicts the pinning).
      3. Output names no known card: trusted ONLY
         if pinning covers every expected needle AND
         each (flag, device_id) pair is present,
         flag immediately followed by its device id,
         in the run's real command line."""
    named = [n for n in KNOWN_CARD_NEEDLES if n in out]
    missing = [n for n in banner_needles if n not in out]
    if not missing:
        return True, ("banner names expected "
                      "card(s): %s"
                      % ", ".join(banner_needles))
    unexpected = [n for n in named
                  if n not in banner_needles]
    if unexpected:
        return False, ("run output names unexpected "
                       "card(s) %s instead of %s; "
                       "contradicts the pinned device"
                       % (", ".join(unexpected),
                          ", ".join(missing)))
    if not pinned:
        return False, ("run output names no card and "
                       "no pinned-device evidence was "
                       "supplied for %s"
                       % ", ".join(missing))
    pinned_needles = [p[2] for p in pinned]
    for needle in banner_needles:
        if needle not in pinned_needles:
            return False, ("run output names no card "
                           "and pinning does not cover "
                           "the %s card" % needle)
    for (flag, dev_id, needle) in pinned:
        if flag is None or dev_id is None:
            return False, ("pinned evidence for the "
                           "%s card is incomplete "
                           "(flag=%s, device=%s)"
                           % (needle, flag, dev_id))
        try:
            idx = args.index(flag)
        except ValueError:
            return False, ("device flag %s for the "
                           "%s card (%s) is not on the "
                           "run command line"
                           % (flag, needle, dev_id))
        if idx + 1 >= len(args) \
                or args[idx + 1] != dev_id:
            return False, ("device flag %s on the run "
                           "command line is not "
                           "followed by the by-name "
                           "device id %s for the %s card"
                           % (flag, dev_id, needle))
    return True, ("no card named in run output; "
                  "trusted via setup pinning: %s"
                  % "; ".join("%s=%s (by-name device "
                              "for %s)" % (flag, dev_id,
                                           needle)
                              for (flag, dev_id, needle)
                              in pinned))


# ---------------- stage 3: 27B baseline ----------------

def stage_baseline_27b():
    """llama-cli target-alone on the 9070 XT --
    item 2 arm A, rerun for the record."""
    res = {"status": "not-run", "runs": [],
           "tg_mean": None, "device": None}
    if not CLI_EXE.is_file():
        res["status"] = ("not-run: llama-cli missing "
                         "at %s" % CLI_EXE)
        log("  %s" % res["status"])
        return res
    target = None
    for cand in (TARGET_PREFERRED, TARGET_FALLBACK):
        if cand.is_file():
            target = cand
            break
        log("  target candidate missing: %s" % cand)
    if target is None:
        res["status"] = ("not-run: no target GGUF "
                         "exists (IQ4_XS preferred, "
                         "Q4_K_M fallback)")
        log("  %s" % res["status"])
        return res
    log("  target: %s (%s bytes)"
        % (target, file_size_or_none(target)))
    help_text = fetch_help(CLI_EXE)
    if not help_text:
        res["status"] = ("not-run: llama-cli --help "
                         "produced nothing usable")
        log("  %s" % res["status"])
        return res
    flags = {
        "model": pick_flag(help_text, ["-m", "--model"],
                           "llama-cli target model"),
        "prompt": pick_flag(help_text, ["-p", "--prompt"],
                            "llama-cli prompt"),
        "n": pick_flag(help_text,
                       ["-n", "--n-predict", "--predict"],
                       "llama-cli n-predict"),
        "dev": pick_flag(help_text, ["-dev", "--device"],
                         "llama-cli target device"),
        "ngl": pick_flag(help_text,
                         ["-ngl", "--gpu-layers",
                          "--n-gpu-layers"],
                         "llama-cli gpu layers"),
        "ctx": pick_flag(help_text, ["-c", "--ctx-size"],
                         "llama-cli context size"),
        "sm": pick_flag(help_text,
                        ["-sm", "--split-mode"],
                        "llama-cli split mode"),
    }
    missing = [name for name in ("model", "prompt",
                                 "n", "dev")
               if flags[name] is None]
    if missing:
        res["status"] = ("not-run: llama-cli core "
                         "flags could not be verified "
                         "from its --help: %s"
                         % ", ".join(missing))
        log("  %s" % res["status"])
        return res
    # Fail closed on interactivity (job 20261209-
    # 083647: without a verified non-interactive
    # flag, llama-cli sits at its ">" prompt until
    # the timeout). The flag spelling is verified
    # from THIS binary's --help at runtime.
    flag_ni = pick_flag(help_text,
                        NONINTERACTIVE_CANDIDATES,
                        "llama-cli non-interactive")
    if flag_ni is None:
        res["status"] = ("not-run: no verified "
                         "non-interactive flag in "
                         "llama-cli --help")
        log("  %s" % res["status"])
        return res
    log("  non-interactive flag (runtime-verified "
        "from --help): %s" % flag_ni)
    flag_verbose = pick_flag(help_text,
                             VERBOSITY_CANDIDATES,
                             "llama-cli verbosity")
    devs = list_devices(CLI_EXE)
    dev_9070, name_9070 = find_device(devs, "9070")
    if dev_9070 is None:
        res["status"] = ("not-run: 9070 XT not found "
                         "in llama-cli --list-devices "
                         "%s -- refusing to benchmark "
                         "an unverified card" % (devs,))
        log("  %s" % res["status"])
        return res
    res["device"] = "%s: %s" % (dev_9070, name_9070)
    log("  9070 XT device (by name): %s" % res["device"])
    base_args = [flags["model"], str(target),
                 flags["n"], str(N_PREDICT)]
    if flags["ctx"]:
        base_args += [flags["ctx"], str(CTX)]
    if flags["ngl"]:
        base_args += [flags["ngl"], "99"]
    base_args += [flags["dev"], dev_9070]
    if flags["sm"]:
        base_args += [flags["sm"], "none"]
    base_args += [flag_ni]
    if flag_verbose is not None:
        base_args += [flag_verbose]
    pinned = [(flags["dev"], dev_9070, "9070")]
    done = 0
    for (pname, ptext) in PROMPTS:
        if deadline_hit():
            res["status"] = ("not-run: soft deadline "
                             "%ds reached during "
                             "stage 3 (%d/%d runs "
                             "launched)"
                             % (SOFT_DEADLINE_S,
                                len(res["runs"]),
                                len(PROMPTS)))
            log("  %s" % res["status"])
            return res
        args = base_args + [flags["prompt"], ptext]
        run = {"prompt": pname, "tg": None,
               "pp": None, "status": "not-run"}
        rc, out = run_capture(CLI_EXE, args,
                              RUN_TIMEOUT_S,
                              cwd=CLI_EXE.parent)
        log_tail(out, 20)
        log("    run rc=%s" % rc)
        if rc is None:
            run["status"] = ("timed out after %ds"
                             % RUN_TIMEOUT_S)
        elif rc != 0:
            run["status"] = "exited rc=%s" % rc
        else:
            trusted, evidence = check_device_evidence(
                out, args, ["9070"], pinned)
            log("  device evidence: %s" % evidence)
            if not trusted:
                run["status"] = ("DISCARDED: %s; "
                                 "numbers not trusted"
                                 % evidence)
            else:
                tg, pp = parse_perf(out)
                if tg is None:
                    run["status"] = ("no tokens-per-"
                                     "second parsed "
                                     "(fail-closed)")
                else:
                    run["tg"] = tg
                    run["pp"] = pp
                    run["status"] = "ok"
        res["runs"].append(run)
        done += 1
        progress("baseline-27b-runs", done,
                 len(PROMPTS), pname)
        log("  [27b/%s] tg=%s status=%s"
            % (pname,
               ("%.2f" % run["tg"]) if run["tg"]
               else "--", run["status"]))
    oks = [r for r in res["runs"] if r["status"] == "ok"]
    if len(oks) == len(PROMPTS):
        res["tg_mean"] = sum(r["tg"] for r in oks) \
            / len(oks)
        res["status"] = "ok"
    else:
        res["status"] = ("incomplete: %d/%d runs ok"
                         % (len(oks), len(PROMPTS)))
    return res


# ---------------- stage 4: Vulkan 4B (vulkan-quant-ab arm V) ---

def parse_bench(out):
    """Extract (pp128, tg64) t/s from llama-bench's
    markdown table (copied from vulkan-quant-ab.py).
    The t/s cell is the last cell of the row and
    reads 'mean +- std'; take the first float."""
    pp = tg = None
    for line in out.splitlines():
        if "|" not in line:
            continue
        cells = [c.strip() for c in line.split("|")]
        cells = [c for c in cells if c]
        if not cells:
            continue
        joined = " ".join(cells)
        m = re.search(r"([\d]+\.[\d]+)", cells[-1])
        if not m:
            continue
        if "pp128" in joined:
            pp = float(m.group(1))
        elif "tg64" in joined:
            tg = float(m.group(1))
    return pp, tg


def stage_vulkan_4b():
    """Fork llama-bench Vulkan on the 5700 XT --
    vulkan-quant-ab.py arm V, rerun for the record."""
    res = {"status": "not-run", "device": None,
           "pp": None, "tg": None}
    if not FORK_BENCH.is_file() or not FORK_CLI.is_file():
        res["status"] = ("not-run: fork binaries "
                         "missing in %s" % FORK)
        log("  %s" % res["status"])
        return res
    if not MODEL_4B.is_file():
        res["status"] = ("not-run: model missing: %s"
                         % MODEL_4B)
        log("  %s" % res["status"])
        return res
    log("  model: %s (%s bytes)"
        % (MODEL_4B, file_size_or_none(MODEL_4B)))
    rc, out = run_capture(FORK_CLI, ["--list-devices"],
                          HELP_TIMEOUT_S, cwd=FORK)
    log("--- fork llama-cli --list-devices rc=%s" % rc)
    devs = {}
    for line in out.splitlines():
        if line.strip():
            log("    %s" % line.rstrip())
        m = re.match(r"\s*(Vulkan\d+):\s*(.+)", line)
        if m:
            devs[m.group(1)] = m.group(2).strip()
    target = None
    for dev, name in devs.items():
        if "5700" in name:
            target = dev
            res["device"] = "%s: %s" % (dev, name)
            break
    if target is None:
        res["status"] = ("fail: 5700 XT not found in "
                         "fork Vulkan device list %s"
                         % (devs,))
        log("  %s" % res["status"])
        return res
    log("  5700 XT Vulkan device (by name): %s"
        % res["device"])
    args = ["-m", str(MODEL_4B), "-p", "128",
            "-n", "64", "-ngl", "99", "-sm", "none",
            "-dev", target]
    log("--- stage 4 cmd: %s %s"
        % (FORK_BENCH, " ".join(args)))
    rc, out = run_capture(FORK_BENCH, args,
                          BENCH_TIMEOUT_S, cwd=FORK)
    log_tail(out, 25)
    log("    stage 4 rc=%s" % rc)
    res["pp"], res["tg"] = parse_bench(out)
    if rc is None:
        res["status"] = ("timed out after %ds"
                         % BENCH_TIMEOUT_S)
    elif rc != 0:
        res["status"] = "bench exited rc=%s" % rc
    elif res["tg"] is None:
        res["status"] = "no tg64 row parsed from output"
    else:
        res["status"] = "ok"
        if "5700" not in out:
            log("  NOTE: bench output does not itself "
                "name the 5700; isolation rests on "
                "-dev %s from the name-matched device "
                "list." % target)
    return res


# ---------------- RESULT_JSON ----------------

def emit_result(summary):
    """Emit RESULT_JSON; on serialise failure fall
    back to a minimal blocked line (fsr-gate style)."""
    try:
        log("RESULT_JSON " + json.dumps(summary))
    except Exception as e:
        log("RESULT_JSON " + json.dumps({
            "job": "records-retest",
            "verdict": ("not-run: RESULT_JSON serialise "
                        "failed: %r" % (e,)),
            "stages": {}}))


# ---------------- main ----------------

def main():
    log("=== RECORDS RETEST (item 4d): headline perf "
        "reruns with the full documentation "
        "standard ===")
    log("Scope: ONLY the 4 headline measurements "
        "whose Dec 8-9 clock/power state is "
        "permanently unrecorded (audit gap G-1). "
        "The tuning sweep was recovered and is NOT "
        "rerun. New numbers are reported alongside "
        "the originals, never replacing them.")
    for sid in STAGE_IDS:
        log("  original %s: %s (%s)"
            % (sid, {k: v for k, v in
                     ORIGINALS[sid].items()
                     if k != "note"},
               ORIGINALS[sid]["note"]))
    progress("stages", 0, TOTAL_STAGES, "setup")

    env = {}
    gpu_start = None
    stages = {}
    try:
        env = print_env_header()
        gpu_start = log_gpu_state("start")

        # LM Studio gate: fail-closed. Anything but
        # "clear" blocks every stage, with the gate
        # result recorded as each stage's verdict.
        gate_status, gate_detail = lm_loaded_models()
        log("LM Studio gate: %s (%s)"
            % (gate_status, gate_detail))
        gate_block = None
        if gate_status == "loaded":
            gate_block = ("blocked: LM Studio has a "
                          "model loaded %s -- benches "
                          "must not compete for VRAM"
                          % (gate_detail,))
        elif gate_status != "clear":
            gate_block = ("blocked: LM Studio gate "
                          "indeterminate (%s) -- "
                          "fail-closed abort"
                          % (gate_detail,))

        done = 0
        gemm_state = None
        gemm_detail = "not run"
        gemm_attempted = False
        for sid in STAGE_IDS:
            if gate_block is not None:
                stages[sid] = {"status": gate_block}
            elif deadline_hit():
                stages[sid] = {
                    "status": ("not-run: soft "
                               "deadline %ds reached "
                               "before this stage"
                               % SOFT_DEADLINE_S)}
            elif sid in ("fp16-gemm", "int8-gemm"):
                if not gemm_attempted:
                    gemm_attempted = True
                    log("=== STAGES 1-2: GEMM child "
                        "(fp16 + int8, gfx1010) ===")
                    try:
                        gemm_state, gemm_detail = \
                            run_gemm_child()
                    except Exception as e:
                        gemm_state = None
                        gemm_detail = ("gemm child "
                                       "runner exception: "
                                       "%r" % (e,))
                        log("  %s" % gemm_detail)
                if sid == "fp16-gemm":
                    stages[sid] = gemm_stage_result(
                        gemm_state, gemm_detail,
                        "fp16", "tf")
                else:
                    stages[sid] = gemm_stage_result(
                        gemm_state, gemm_detail,
                        "int8", "tops")
            elif sid == "baseline-27b":
                log("=== STAGE 3: 27B baseline "
                    "(llama-cli, 9070 XT) ===")
                try:
                    stages[sid] = stage_baseline_27b()
                except Exception as e:
                    stages[sid] = {
                        "status": "fail: exception %r"
                                  % (e,)}
                    log("  stage 3 exception: %r" % (e,))
            else:
                log("=== STAGE 4: Vulkan 4B "
                    "(fork llama-bench, 5700 XT) ===")
                try:
                    stages[sid] = stage_vulkan_4b()
                except Exception as e:
                    stages[sid] = {
                        "status": "fail: exception %r"
                                  % (e,)}
                    log("  stage 4 exception: %r" % (e,))
            done += 1
            progress("stages", done, TOTAL_STAGES, sid)
            log("  stage %s verdict: %s"
                % (sid, stages[sid].get("status")))
    except Exception as e:
        import traceback
        traceback.print_exc()
        log("TOP-LEVEL EXCEPTION: %r" % (e,))
        for sid in STAGE_IDS:
            stages.setdefault(
                sid, {"status": ("blocked: top-level "
                                 "exception %r" % (e,))})
    gpu_end = None
    try:
        gpu_end = log_gpu_state("end")
    except Exception as e:
        gpu_end = "unavailable: exception %r" % (e,)
        log("  GPU clock/power (end): %s" % gpu_end)

    # Per-stage comparison lines: new vs original.
    log("=== COMPARISON (new vs original) ===")
    for sid in STAGE_IDS:
        st = stages.get(sid, {})
        orig = ORIGINALS[sid]
        if sid == "fp16-gemm" and st.get("range"):
            log("  fp16-gemm: NEW %.2f-%.2f TF | "
                "ORIGINAL 4.1-4.3 TF (%s)"
                % (st["range"][0], st["range"][1],
                   orig["note"]))
        elif sid == "int8-gemm" and st.get("range"):
            log("  int8-gemm: NEW %.2f-%.2f TOPS | "
                "ORIGINAL 5.17-5.33 TOPS (%s)"
                % (st["range"][0], st["range"][1],
                   orig["note"]))
        elif sid == "baseline-27b" \
                and st.get("tg_mean") is not None:
            log("  baseline-27b: NEW %.2f tok/s mean "
                "tg | ORIGINAL 38.09 tok/s (%s)"
                % (st["tg_mean"], orig["note"]))
        elif sid == "vulkan-4b" \
                and st.get("tg") is not None:
            log("  vulkan-4b: NEW pp128 %s t/s, "
                "tg64 %.2f t/s | ORIGINAL pp128 "
                "615.50 t/s, tg64 86.80 t/s (%s)"
                % (("%.2f" % st["pp"])
                   if st.get("pp") is not None else "--",
                   st["tg"], orig["note"]))
        else:
            log("  %s: no new number (status: %s) | "
                "ORIGINAL %s (%s)"
                % (sid, st.get("status"),
                   {k: v for k, v in orig.items()
                    if k != "note"}, orig["note"]))

    ok_count = sum(1 for sid in STAGE_IDS
                   if stages.get(sid, {}).get("status")
                   == "ok")
    verdict = ("%d/%d stages ok; per-stage verdicts "
               "above and in RESULT_JSON"
               % (ok_count, TOTAL_STAGES))
    log("VERDICT: %s" % verdict)
    summary = {
        "job": "records-retest",
        "item": "4d",
        "verdict": verdict,
        "elapsed_s": round(elapsed(), 1),
        "soft_deadline_s": SOFT_DEADLINE_S,
        "run_dir": str(RUN_DIR),
        "gpu_clock_power_start": gpu_start,
        "gpu_clock_power_end": gpu_end,
        "stages": {
            sid: dict(stages.get(sid, {}),
                      original=ORIGINALS[sid])
            for sid in STAGE_IDS},
    }
    emit_result(summary)
    log("=== RECORDS RETEST DONE ===")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        print("RESULT_JSON status=blocked "
              "job=records-retest reason=top-level-"
              "exception", flush=True)
        sys.exit(0)
