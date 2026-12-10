# canary-service.py
#
# Joe Link job: CROSS-CARD ERROR-CHECKING CANARY
# SERVICE (rolling queue OFF-LABEL item E4).
#
# THE CONCEPT (Cory, Dec 9, 2026, promoted from the
# one-off canary test to a standing service pattern):
# in production-style serving, one GPU does the math
# and a SECOND GPU continuously error-checks a SAMPLE
# of that math. If the checker agrees within the
# project's calibrated rulers, the production output
# is trusted; if it ever disagrees, the service has
# caught a silent data corruption that no crash would
# ever announce. This job proves (or walls) that
# service pattern end to end, once, with honest
# numbers.
#
# DESIGN (concrete shape, following the house
# patterns of canary-rescore.py / fused-attention.py
# / second-seat-serving.py):
#   * A stream of TOTAL_UNITS work units runs on the
#     PRODUCTION card. A work unit is either a GEMM
#     (LLM linear-layer shaped) or an ATTENTION-shaped
#     unit (scores + softmax + weighted sum, the
#     unfused torch form -- this job tests the CANARY
#     pattern, not a kernel). Unit kinds cycle
#     gemm, gemm, attn, gemm by index; GEMM shapes
#     cycle the GEMM_SHAPES list below. Every unit's
#     inputs are generated on CPU from a per-unit
#     seed (SEED + unit_index * 7919, FP64 master,
#     cast to FP16 for the GPU), so the production
#     child and the checker child regenerate BIT-
#     IDENTICAL inputs independently -- that is what
#     makes a cross-process, cross-card re-execution
#     comparable at all.
#   * The production child times every unit (sync
#     before/after, perf_counter), and saves every
#     unit's output (cast to FP32) into one .npz in
#     the run folder, plus a production JSON.
#   * The CHECKER child re-executes every Nth unit
#     (SAMPLING: SAMPLE_EVERY = 8, i.e. 1 in 8 units,
#     indices 0, 8, 16, ... -- 8 of 64 units) on the
#     CHECKER device, loads the production outputs,
#     and compares each checked pair with the
#     calibrated rulers below, computed in float64.
#   * FAULT-INJECTION LEG (a canary that never
#     catches an injected fault proves nothing): the
#     checker takes the production output of
#     FAULT_UNIT (a checked unit, index 24), makes an
#     in-memory corrupted copy -- the sign of every
#     second element is flipped (a corruption that
#     changes the vector's DIRECTION, so the cosine
#     ruler cannot be fooled the way a pure positive
#     rescale would fool it) -- and compares THAT
#     against its own clean re-execution. The fault
#     is counted DETECTED only if the corrupted pair
#     FAILS the rulers. The clean comparison of the
#     same unit is recorded separately and must pass.
#     The corruption lives only in the checker
#     child's memory; the saved production outputs
#     are never modified.
#
# TWO-GPU ROUTE AND THE HONEST FALLBACK:
#   Preferred: production on the RX 9070 XT
#   (gfx1201), checker on the RX 5700 XT (gfx1010).
#   Item E1 already found that the gfx1010 venv's
#   torch raises 'invalid kernel file' for gfx1201,
#   so the parent probes BOTH project venvs for a
#   gfx1201 device package (venv-rocm10 first, then
#   the gfx1010 venv) and, if one claims coverage,
#   still requires the production child itself to
#   enumerate the 9070 BY NAME + arch and complete
#   the stream before the two-GPU claim is made.
#   If no venv covers gfx1201, or the production
#   child fails on it, the run FALLS BACK, labeled
#   as such in every record: production on the
#   5700 XT (gfx1010, FP16), checker on CPU in FP64
#   (the project's usual FP64-reference ruler, run
#   by the checker child inside the gfx1010 venv).
#   The fallback proves the service pattern and the
#   fault detection; it does NOT prove cross-GPU
#   checking, and the verdict says exactly which
#   route ran. A two-GPU claim is never faked.
#
# THE CALIBRATED RULERS (constants set BEFORE any
# measuring, from project precedent; never tuned
# after seeing data):
#     cosine >= 0.999 AND rel RMS <= 0.01
#   where rel RMS = sqrt(mean((prod - check)^2)) /
#   sqrt(mean(check^2)), both computed in float64.
#   (0.999 cosine is the canary's own gate since the
#   original Dec 9 canary; rel RMS 0.01 is item 8's
#   FP16-path bar -- fused-attention.py -- applied
#   here because both routes compare an FP16 GPU
#   result against an independent re-execution.)
#
# OVERHEAD (measured honestly, defined up front):
#   production_total_s = the production child's
#     summed per-unit GPU time for all 64 units
#     (the solo, unchecked cost of the stream).
#   checker_total_s = the checker child's wall time
#     spent re-executing the checked units (input
#     regeneration + compute + comparison).
#   overhead_ms_per_unit = checker_total_s * 1000 /
#     TOTAL_UNITS (the added cost amortised over
#     every production unit, checked or not).
#   overhead_pct = 100 * checker_total_s /
#     production_total_s.
#   OVERHEAD BAR (stated before measuring):
#   OVERHEAD_BAR_PCT = 25.0. At a 1-in-8 sampling
#   rate a checker of equal per-unit cost should add
#   roughly 12.5%; 25% allows a 2x slower checker
#   before the pattern is called too expensive.
#
# VERDICT CATEGORIES (stated before measuring):
#   * "SERVICE WORKS" -- the stream completed, every
#     clean checked unit passes both rulers (false
#     alarms == 0), the injected fault is DETECTED,
#     and overhead_pct <= OVERHEAD_BAR_PCT.
#   * "SERVICE WORKS BUT OVERHEAD TOO HIGH" -- all
#     correctness conditions above hold, but
#     overhead_pct > OVERHEAD_BAR_PCT (numbers
#     reported; the pattern works, the price does
#     not -- at this sampling rate).
#   * "SERVICE DOES NOT WORK" -- the stream ran but
#     a clean checked unit failed a ruler (false
#     alarm) or the injected fault was NOT detected.
#     (Named plainly, not folded into "walled":
#     the hardware ran; the service failed its job.)
#   * "WALLED" -- the run could not complete on
#     either route (no usable venv/device, child
#     error, missing data), with the evidence
#     recorded. A walled verdict is a finding, not
#     a crash: RESULT_JSON still emits.
#   The verdict string also always states the route
#   (two-GPU 9070->5700, or FALLBACK 5700->CPU FP64).
#
# House rules honoured:
#   - LM Studio gate FAIL-CLOSED (proven gate copied
#     from canary-rescore.py / int8-weight-path.py):
#     clear ONLY on a well-formed HTTP 200 (status
#     exactly 200) listing no loaded model, or a
#     definitive connection-refused on
#     127.0.0.1:1298 (LM Studio not running). Loaded
#     OR indeterminate aborts the job clean (exit 0,
#     RESULT_JSON verdict not-run) before any GPU
#     work. The gate is a read-only GET; LM Studio
#     is never touched beyond it.
#   - Devices verified BY NAME + arch in the
#     children before any measuring: the 5700 XT
#     counts only if its name contains "5700 XT" AND
#     its gcnArchName is gfx1010 or starts with
#     "gfx1010:"; the 9070 XT counts only if its
#     name contains "9070" AND its gcnArchName is
#     gfx1201 or starts with "gfx1201:". Indexes are
#     never assumed; no other device is computed on.
#   - Environment header (versions, GPU names/archs
#     as seen by the parent, input shapes and sizes,
#     venv coverage probes).
#   - GPU clock/power sampled at start AND end via
#     the proven amdsmi / rocm-smi route, reported
#     in-band as an explicit unavailable-with-reason
#     string when no route yields data. The clock/
#     power fields in RESULT_JSON are NEVER bare
#     None on ANY exit path (LM abort, crash
#     handler included): the start-state global is
#     initialised to an explicit unavailable string
#     before anything runs.
#   - PROGRESS lines (label/done/total/value).
#   - RESULT_JSON on every exit path, including the
#     top-level crash handler.
#   - subprocess.run ONLY, in the parent, for the
#     bench children (argv form, stdin DEVNULL,
#     bounded timeouts; subprocess.run's own timeout
#     semantics terminate only that child). NO
#     server/daemon is used at all -- this is a pure
#     torch-child design -- so no Popen, no signals,
#     no process killing of any kind appears in this
#     script.
#   - Soft deadline 3600 s, well under the Joe Link
#     agent's 7200 s hard cap; each child timeout
#     1500 s.
#   - Writes ONLY inside this job's own run folder
#     (run-canary-service-<timestamp> under the
#     gfx1010 test root): the child script copies,
#     the production .npz, and the JSON records.
#     NO ship path: nothing is copied into any venv,
#     and catalog_entry is None -- E4 is a service
#     PATTERN proof, not a library file.
#   - No downloads, no installs. Parent is stdlib
#     only; torch/numpy are imported only by the
#     children, inside the project venvs.
#   - ASCII only.
import errno
import json
import os
import platform
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

LM_BASE = "http://127.0.0.1:1298"
TOTAL_STAGES = 8
SOFT_DEADLINE_S = 3600
CHILD_TIMEOUT_S = 1500
START = time.time()

# GPU clock/power state. Initialised to an explicit
# unavailable string so NO exit path (LM abort,
# crash handler) can ever emit a bare None here.
GPU_STATE_START = ("unavailable: GPU clock/power "
                   "not sampled yet (initial state; "
                   "no sample taken)")

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
TEST_ROOT = BASE / "gfx1010-test"
GFX1010_VENV = TEST_ROOT / "venv-gfx1010"
ROCM10_VENV = BASE / "venv-rocm10"
RUN_DIR = TEST_ROOT / ("run-canary-service-"
                       + time.strftime("%Y%m%d-%H%M%S"))

SEED = 20261209

# ---- the stream (constants, set before any run) ----
TOTAL_UNITS = 64
SAMPLE_EVERY = 8            # check 1 in 8 units
FAULT_UNIT = 24             # a checked unit (24 % 8 == 0)
# GEMM shapes (M, N, K), cycled by unit index among
# the gemm units in stream order.
GEMM_SHAPES = [
    (512, 1024, 1024),
    (320, 1024, 512),
    (1024, 512, 512),
    (256, 512, 1024),
]
# Attention-shaped unit: (heads, seq, seq_kv, d).
ATTN_SHAPE = (4, 64, 64, 64)

# ---- the calibrated rulers (see header) ----
COSINE_MIN = 0.999          # cosine >= 0.999
REL_RMS_TOL = 0.01          # rel RMS <= 0.01
OVERHEAD_BAR_PCT = 25.0     # overhead_pct bar

# ---- devices ----
PROD_PREFERRED = {"arch": "gfx1201",
                  "name_part": "9070",
                  "label": "RX 9070 XT (gfx1201)"}
PROD_FALLBACK = {"arch": "gfx1010",
                 "name_part": "5700 XT",
                 "label": "RX 5700 XT (gfx1010)"}
CHECKER_GPU = {"arch": "gfx1010",
               "name_part": "5700 XT",
               "label": "RX 5700 XT (gfx1010)"}


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=canary-service done=%d "
          "total=%d value=%s" % (done, total, value),
          flush=True)


def deadline_hit():
    return time.time() - START > SOFT_DEADLINE_S


def file_size_or_none(path):
    try:
        return Path(path).stat().st_size
    except Exception:
        return None


def run_capture(exe, args, timeout_s, cwd=None):
    """argv-form only; stdin DEVNULL; bounded timeout.
    subprocess.run semantics terminate only that
    child on timeout; this script kills nothing
    itself and never uses Popen."""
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
# Proven fail-closed gate, copied from
# canary-rescore.py (which carries
# int8-weight-path.py's / fsr-gate1b's fixed version).
# Clear ONLY on a well-formed 200 (status exactly
# 200) with no loaded model, or a definitive
# connection-refused on 127.0.0.1:1298.

def lm_loaded_models():
    """Returns (status, detail): "loaded" / "clear" /
    "indeterminate". Connection-refused on the
    loopback port counts as "clear" (LM Studio not
    running); every other failure is "indeterminate"
    and callers MUST abort on it."""
    try:
        req = urllib.request.Request(
            LM_BASE + "/api/v0/models",
            headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            status_code = getattr(r, "status", None)
            if status_code != 200:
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
                          ["-NoProfile", "-Command", ps], 60)
    body = (out or "").strip()
    if rc is None or not body or body.startswith("ERROR"):
        return [], ("unavailable (rc=%s): %s"
                    % (rc, body[:200] if body
                       else "no output"))
    return [ln.rstrip() for ln in body.splitlines()
            if ln.strip()], "ok"


def probe_venv(py):
    """Return the set of gfx archs this venv carries
    amd-torch-device packages for (empty on error).
    Copied from canary-rescore.py."""
    code = ("import importlib.metadata as md, json;"
            "print(json.dumps(sorted("
            "d.metadata['Name'] for d in md.distributions() "
            "if (d.metadata['Name'] or '').startswith("
            "'amd-torch-device-'))))")
    try:
        p = subprocess.run([str(py), "-c", code],
                           capture_output=True, text=True,
                           stdin=subprocess.DEVNULL,
                           timeout=120)
        names = json.loads(p.stdout.strip().splitlines()[-1])
        return set(n.replace("amd-torch-device-", "")
                   for n in names)
    except Exception as e:
        log("  probe failed for %s: %r" % (py, e))
        return set()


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
        "children from inside their venvs (the parent "
        "never imports torch).")
    for v in (ROCM10_VENV, GFX1010_VENV):
        py = v / "Scripts" / "python.exe"
        log("  venv: %s (present=%s, python=%s)"
            % (v, v.is_dir(),
               py if py.is_file() else "missing"))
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
    log("  expected GPUs: AMD Radeon RX 9070 XT "
        "(gfx1201, preferred production) and AMD "
        "Radeon RX 5700 XT (gfx1010, checker / "
        "fallback production). The children verify "
        "their device by NAME + gcnArchName before "
        "measuring and fail closed otherwise; "
        "indexes are never assumed.")
    log("  stream (input spec): %d units; kinds cycle "
        "gemm,gemm,attn,gemm; GEMM shapes (M,N,K) "
        "cycle %s in FP16; attention shape "
        "(heads,seq,seq_kv,d) = %s in FP16; per-unit "
        "CPU seed = %d + index*7919, FP64 master "
        "inputs cast to FP16."
        % (TOTAL_UNITS, GEMM_SHAPES, ATTN_SHAPE, SEED))
    log("  sampling: every %dth unit checked "
        "(indices 0, %d, %d, ...); fault unit = %d; "
        "fault = sign flip of every second element "
        "of that unit's production output, in the "
        "checker child's memory only."
        % (SAMPLE_EVERY, SAMPLE_EVERY,
           2 * SAMPLE_EVERY, FAULT_UNIT))
    log("  rulers (constants, set before any run): "
        "cosine >= %g AND rel RMS <= %g; overhead "
        "bar: overhead_pct <= %g%%"
        % (COSINE_MIN, REL_RMS_TOL, OVERHEAD_BAR_PCT))
    log("  run dir (the only writable location): %s"
        % RUN_DIR)
    return {"registry_adapters": adapters,
            "cim_lines": cim_lines}


# ---------------- GPU clock / power ----------------

def find_smi_exes():
    found = []
    for root in (str(GFX1010_VENV), str(ROCM10_VENV)):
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
            "item": "E4-canary-service",
            "status": "blocked",
            "gpu_state_start": GPU_STATE_START,
            "verdict": ("not-run: RESULT_JSON serialise "
                        "error in parent")}))
    except Exception:
        print("RESULT_JSON status=blocked "
              "verdict=not-run: emit_result failed",
              flush=True)


# ---------------- the children ----------------
# One generic child source, written into the run
# folder and run (via subprocess.run only) in the
# role the parent assigns:
#   role=production: regenerate every unit's inputs
#     from the per-unit seeds, execute the stream on
#     the pinned GPU device, time each unit, save
#     all outputs (FP32) to the .npz, write a
#     production JSON.
#   role=checker-gpu: regenerate the CHECKED units'
#     inputs, re-execute them on the pinned checker
#     GPU, compare against the production .npz with
#     the rulers (float64 metrics), run the fault-
#     injection comparison, write a checker JSON.
#   role=checker-cpu: same as checker-gpu, except
#     the re-execution is the FP64 CPU reference of
#     the same math from the FP64 master inputs (the
#     fallback route's checker; no GPU is touched).
# Device verification in the GPU roles: an
# enumerated device counts only if its gcnArchName
# base equals the target arch AND its name contains
# the target name part; computation happens on that
# device only. Any failure is a JSON record with
# status != "measured", never a silent fallback to
# another device.

CHILD_CODE = r'''
import json
import math
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SEED = 20261209
TOTAL_UNITS = 64
SAMPLE_EVERY = 8
FAULT_UNIT = 24
GEMM_SHAPES = [
    (512, 1024, 1024),
    (320, 1024, 512),
    (1024, 512, 512),
    (256, 512, 1024),
]
ATTN_SHAPE = (4, 64, 64, 64)
COSINE_MIN = 0.999
REL_RMS_TOL = 0.01


def unit_kind(i):
    return "attn" if i % 4 == 2 else "gemm"


def unit_gemm_shape(i):
    gemm_ordinal = sum(1 for j in range(i + 1)
                       if unit_kind(j) == "gemm") - 1
    return GEMM_SHAPES[gemm_ordinal % len(GEMM_SHAPES)]


def gen_inputs(torch, i):
    """FP64 master inputs for unit i, from its own
    CPU generator. Both children call this with the
    same i and get bit-identical tensors."""
    g = torch.Generator(device="cpu")
    g.manual_seed(SEED + i * 7919)
    if unit_kind(i) == "gemm":
        m, n, k = unit_gemm_shape(i)
        a = torch.randn(m, k, generator=g,
                        dtype=torch.float64)
        b = torch.randn(k, n, generator=g,
                        dtype=torch.float64)
        return (a, b)
    h, s, skv, d = ATTN_SHAPE
    q = torch.randn(h, s, d, generator=g,
                    dtype=torch.float64)
    kk = torch.randn(h, skv, d, generator=g,
                     dtype=torch.float64)
    v = torch.randn(h, skv, d, generator=g,
                    dtype=torch.float64)
    return (q, kk, v)


def run_unit_gpu(torch, i, inputs, dev):
    """Execute unit i on the pinned GPU device from
    FP64 master inputs (cast to FP16). Returns the
    output as a float32 CPU tensor."""
    if unit_kind(i) == "gemm":
        a, b = inputs
        out = a.to(torch.float16).to(dev) \
            @ b.to(torch.float16).to(dev)
        return out.cpu().to(torch.float32)
    q, kk, v = inputs
    qf = q.to(torch.float16).to(dev).float()
    kf = kk.to(torch.float16).to(dev).float()
    vf = v.to(torch.float16).to(dev).float()
    d = qf.shape[-1]
    s = torch.matmul(qf, kf.transpose(-1, -2)) \
        * (1.0 / math.sqrt(float(d)))
    p = torch.softmax(s, dim=-1)
    out = torch.matmul(p, vf)
    return out.cpu().to(torch.float32)


def run_unit_cpu_fp64(torch, i, inputs):
    """The fallback checker: the same math in FP64
    on CPU, from the FP64 master inputs."""
    if unit_kind(i) == "gemm":
        a, b = inputs
        return (a @ b).to(torch.float32)
    q, kk, v = inputs
    d = q.shape[-1]
    s = torch.matmul(q, kk.transpose(-1, -2)) \
        * (1.0 / math.sqrt(float(d)))
    p = torch.softmax(s, dim=-1)
    return torch.matmul(p, v).to(torch.float32)


def metrics(np, prod_f32, check_f32):
    """The calibrated rulers, in float64. prod is
    the production output, check the checker's
    re-execution (the reference side of rel RMS)."""
    a = prod_f32.astype(np.float64).ravel()
    b = check_f32.astype(np.float64).ravel()
    diff = a - b
    rms_err = float(np.sqrt(np.mean(diff * diff)))
    rms_ref = float(np.sqrt(np.mean(b * b)))
    rel = (rms_err / rms_ref) if rms_ref > 0 else None
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    cos = float(np.dot(a, b) / denom) if denom > 0 \
        else None
    ok = (cos is not None and cos >= COSINE_MIN
          and rel is not None and rel <= REL_RMS_TOL)
    return {"cosine": cos, "rel_rms_err": rel,
            "rms_err": rms_err, "rms_ref": rms_ref,
            "pass": bool(ok)}


def find_device(torch, arch, name_part):
    """Verify BY NAME + arch. Returns (index, name,
    arch_seen, devices_seen) or (None, ...) if no
    enumerated device matches BOTH."""
    seen = []
    hit = None
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        a = getattr(p, "gcnArchName", "") or ""
        seen.append({"index": i, "name": p.name,
                     "arch": a})
        print("  device %d: %s arch %s"
              % (i, p.name, a), flush=True)
        if a.split(":")[0] == arch \
                and name_part in p.name:
            hit = (i, p.name, a)
    if hit is None:
        return None, "", "", seen
    return hit[0], hit[1], hit[2], seen


def main():
    (role, arch, name_part, npz_path, out_path) = \
        sys.argv[1:6]
    result = {"role": role, "arch": arch,
              "name_part": name_part,
              "status": "not-run"}
    try:
        import numpy as np
        import torch
    except Exception as e:
        result["status"] = "import-error"
        result["error"] = "%r" % (e,)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)
        print("CHILD-RESULT " + json.dumps(
            {"role": role, "status": "import-error"}),
            flush=True)
        return 0
    result["torch_version"] = torch.__version__
    try:
        result["hip_version"] = torch.version.hip
    except Exception:
        result["hip_version"] = "unavailable"
    result["numpy_version"] = np.__version__
    print("CHILD role=%s arch=%s torch=%s hip=%s"
          % (role, arch, result["torch_version"],
             result["hip_version"]), flush=True)

    dev = None
    idx = None
    if role in ("production", "checker-gpu"):
        if not torch.cuda.is_available():
            result["status"] = "no-device"
            with open(out_path, "w",
                      encoding="utf-8") as f:
                json.dump(result, f, indent=1)
            print("CHILD-RESULT " + json.dumps(
                {"role": role, "status": "no-device"}),
                flush=True)
            return 0
        idx, dname, darch, seen = find_device(
            torch, arch, name_part)
        result["devices_seen"] = seen
        if idx is None:
            result["status"] = "arch-not-enumerated"
            with open(out_path, "w",
                      encoding="utf-8") as f:
                json.dump(result, f, indent=1)
            print("CHILD-RESULT " + json.dumps(
                {"role": role,
                 "status": "arch-not-enumerated"}),
                flush=True)
            return 0
        result["device"] = {"index": idx, "name": dname,
                            "arch": darch}
        torch.cuda.set_device(idx)
        dev = "cuda:%d" % idx
        print("  pinned device %d: %s (%s)"
              % (idx, dname, darch), flush=True)

    if role == "production":
        outputs = {}
        per_unit_ms = []
        total_s = 0.0
        try:
            for i in range(TOTAL_UNITS):
                inputs = gen_inputs(torch, i)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = run_unit_gpu(torch, i, inputs, dev)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                total_s += dt
                per_unit_ms.append(round(dt * 1000.0, 4))
                outputs["unit_%03d" % i] = \
                    out.numpy()
                if i % 16 == 0:
                    print("PROGRESS "
                          "label=canary-service-child "
                          "done=%d total=%d value=prod-%d"
                          % (i, TOTAL_UNITS, i),
                          flush=True)
        except Exception as e:
            result["status"] = "compute-error"
            result["error"] = "%r" % (e,)
            with open(out_path, "w",
                      encoding="utf-8") as f:
                json.dump(result, f, indent=1)
            print("CHILD-RESULT " + json.dumps(
                {"role": role,
                 "status": "compute-error",
                 "error": "%r" % (e,)}), flush=True)
            return 0
        np.savez(npz_path, **outputs)
        result["status"] = "measured"
        result["units_run"] = TOTAL_UNITS
        result["production_total_s"] = total_s
        result["production_mean_ms"] = \
            (total_s * 1000.0 / TOTAL_UNITS)
        result["per_unit_ms"] = per_unit_ms
        result["npz_path"] = npz_path
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)
        print("CHILD-RESULT " + json.dumps(
            {"role": role, "status": "measured",
             "units_run": TOTAL_UNITS,
             "production_total_s": total_s}),
            flush=True)
        return 0

    # ---- checker roles ----
    checked_idx = [i for i in range(TOTAL_UNITS)
                   if i % SAMPLE_EVERY == 0]
    try:
        data = np.load(npz_path)
    except Exception as e:
        result["status"] = "npz-error"
        result["error"] = "%r" % (e,)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)
        print("CHILD-RESULT " + json.dumps(
            {"role": role, "status": "npz-error"}),
            flush=True)
        return 0
    records = []
    false_alarms = 0
    checker_total_s = 0.0
    fault_record = None
    try:
        for i in checked_idx:
            key = "unit_%03d" % i
            if key not in data:
                result["status"] = "npz-missing-unit"
                result["error"] = "missing %s" % key
                with open(out_path, "w",
                          encoding="utf-8") as f:
                    json.dump(result, f, indent=1)
                print("CHILD-RESULT " + json.dumps(
                    {"role": role,
                     "status": "npz-missing-unit"}),
                    flush=True)
                return 0
            prod = data[key]
            t0 = time.perf_counter()
            inputs = gen_inputs(torch, i)
            if role == "checker-gpu":
                chk = run_unit_gpu(torch, i, inputs,
                                   dev)
                torch.cuda.synchronize()
            else:
                chk = run_unit_cpu_fp64(torch, i,
                                        inputs)
            m = metrics(np, prod, chk.numpy())
            m["unit"] = i
            m["kind"] = unit_kind(i)
            fm = None
            if i == FAULT_UNIT:
                # Fault injection: corrupt a COPY of
                # the production output in memory --
                # flip the sign of every second
                # element -- and compare it against
                # the same clean re-execution. The
                # saved production data is untouched.
                corrupt = prod.astype(np.float64).copy()
                flat = corrupt.ravel()
                flat[::2] *= -1.0
                fm = metrics(np, corrupt,
                             chk.numpy())
                fm["unit"] = i
                fm["injection"] = ("sign flip of "
                                    "every second "
                                    "element of the "
                                    "production output "
                                    "copy, in memory "
                                    "only")
                fm["detected"] = bool(not fm["pass"])
                fault_record = fm
            # Timer stops only after the metrics()
            # comparison above -- and, on the fault
            # unit, after the fault-injection
            # comparison too -- so checker_ms and
            # checker_total_s cover input
            # regeneration + compute + comparison,
            # as defined in the header.
            dt = time.perf_counter() - t0
            checker_total_s += dt
            m["checker_ms"] = round(dt * 1000.0, 4)
            records.append(m)
            if not m["pass"]:
                false_alarms += 1
            print("  checked unit %d (%s): cos=%s "
                  "rel_rms=%s -> %s"
                  % (i, m["kind"],
                     ("%.9f" % m["cosine"])
                     if m["cosine"] is not None
                     else "None",
                     ("%.6e" % m["rel_rms_err"])
                     if m["rel_rms_err"] is not None
                     else "None",
                     "PASS" if m["pass"] else "FAIL"),
                  flush=True)
            if fm is not None:
                print("  FAULT-INJECT unit %d: "
                      "corrupted cos=%s rel_rms=%s "
                      "-> %s"
                      % (i,
                         ("%.9f" % fm["cosine"])
                         if fm["cosine"] is not None
                         else "None",
                         ("%.6e" % fm["rel_rms_err"])
                         if fm["rel_rms_err"] is not None
                         else "None",
                         "DETECTED" if fm["detected"]
                         else "NOT-DETECTED"),
                      flush=True)
    except Exception as e:
        result["status"] = "compute-error"
        result["error"] = "%r" % (e,)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)
        print("CHILD-RESULT " + json.dumps(
            {"role": role, "status": "compute-error",
             "error": "%r" % (e,)}), flush=True)
        return 0
    result["status"] = "measured"
    result["checker_mode"] = (
        "gpu" if role == "checker-gpu" else "cpu-fp64")
    result["units_checked"] = len(records)
    result["checked_indices"] = checked_idx
    result["records"] = records
    result["false_alarms"] = false_alarms
    result["fault"] = fault_record
    result["fault_detected"] = bool(
        fault_record and fault_record["detected"])
    result["checker_total_s"] = checker_total_s
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print("CHILD-RESULT " + json.dumps(
        {"role": role, "status": "measured",
         "units_checked": len(records),
         "false_alarms": false_alarms,
         "fault_detected": result["fault_detected"],
         "checker_total_s": checker_total_s}),
        flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def run_child(venv, role, arch, name_part, npz_path,
              out_json, tag):
    """Write the child source into the run folder and
    run it in `venv` via subprocess.run only. Returns
    (child_dict_or_empty, raw_output). The child dict
    is read back from its JSON record in the run
    folder; a missing/unparseable record yields {}
    and the caller fails closed."""
    py = venv / "Scripts" / "python.exe"
    if not py.is_file():
        return {}, ("no venv python at %s" % py)
    child_path = RUN_DIR / ("canary-service-child-%s.py"
                            % tag)
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    log("  child script written: %s (%s bytes)"
        % (child_path, file_size_or_none(child_path)))
    log("  child role=%s arch=%s venv=%s"
        % (role, arch, venv))
    rc, out = run_capture(
        py, [child_path, role, arch, name_part,
             str(npz_path), str(out_json)],
        CHILD_TIMEOUT_S, cwd=RUN_DIR)
    for ln in (out or "").splitlines():
        log("  " + ln)
    log("  child rc=%s" % rc)
    try:
        return json.loads(Path(out_json).read_text(
            encoding="utf-8")), out
    except Exception as e:
        log("  child record unreadable (%s): %r"
            % (out_json, e))
        return {}, out


# ---------------- main ----------------

def main():
    global GPU_STATE_START
    log("=== CANARY SERVICE (item E4) ===")
    summary = {"item": "E4-canary-service",
               "status": "not-run",
               "verdict": "not-run",
               "verdict_category": "not-run",
               "route": "not-run",
               "rulers": {
                   "cosine": ">= %g" % COSINE_MIN,
                   "rel_rms": "<= %g" % REL_RMS_TOL,
                   "overhead_bar_pct": OVERHEAD_BAR_PCT,
                   "source": "cosine 0.999 from the "
                             "original canary's own "
                             "gate; rel RMS 0.01 = "
                             "item 8's FP16-path bar"},
               "stream": {
                   "total_units": TOTAL_UNITS,
                   "sample_every": SAMPLE_EVERY,
                   "fault_unit": FAULT_UNIT,
                   "gemm_shapes": GEMM_SHAPES,
                   "attn_shape": ATTN_SHAPE,
                   "seed": SEED},
               "units_run": 0,
               "units_checked": 0,
               "false_alarms": 0,
               "fault_detected": False,
               "fault": {},
               "checked_records": [],
               "production": {},
               "checker": {},
               "overhead_ms_per_unit": "",
               "overhead_pct": "",
               "two_gpu_evidence": "",
               "gpu_state_start": GPU_STATE_START,
               "gpu_state_end": ("unavailable: GPU "
                                 "clock/power end "
                                 "sample not taken "
                                 "yet"),
               "lm_gate": "",
               "catalog_entry": None,
               "ship": "none (pattern proof only)"}
    try:
        env = print_env_header()
        summary["environment"] = env
        progress(0, TOTAL_STAGES, "lm-gate")
        GPU_STATE_START = log_gpu_state("start")
        summary["gpu_state_start"] = GPU_STATE_START
        lm_status, lm_detail = lm_loaded_models()
        log("  LM Studio gate: %s (%s)"
            % (lm_status, lm_detail))
        summary["lm_gate"] = "%s: %s" % (lm_status,
                                         lm_detail)
        if lm_status != "clear":
            summary["verdict"] = (
                "not-run: LM Studio gate %s (%s) -- "
                "fail-closed, no GPU work attempted"
                % (lm_status, lm_detail))
            summary["verdict_category"] = "not-run"
            summary["gpu_state_end"] = \
                log_gpu_state("end")
            emit_result(summary)
            log("=== CANARY SERVICE DONE (gate) ===")
            return 0
        progress(1, TOTAL_STAGES, "venv-probe")
        try:
            RUN_DIR.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            summary["verdict"] = (
                "walled: cannot create run dir %s: %r"
                % (RUN_DIR, e))
            summary["verdict_category"] = "walled"
            summary["status"] = "blocked"
            summary["gpu_state_end"] = \
                log_gpu_state("end")
            emit_result(summary)
            log("=== CANARY SERVICE DONE (run-dir) ===")
            return 0
        coverage = {}
        for v in (ROCM10_VENV, GFX1010_VENV):
            py = v / "Scripts" / "python.exe"
            if py.is_file():
                coverage[str(v)] = sorted(probe_venv(py))
            else:
                coverage[str(v)] = []
            log("  venv %s covers archs: %s"
                % (v, coverage[str(v)]))
        summary["venv_coverage"] = coverage

        npz_path = RUN_DIR / "production-outputs.npz"
        prod = {}
        checker = {}
        route = ""
        two_gpu_evidence = ""

        # ---- route selection: two-GPU first ----
        prod_candidates = [
            v for v in (ROCM10_VENV, GFX1010_VENV)
            if PROD_PREFERRED["arch"]
            in coverage.get(str(v), [])]
        if deadline_hit():
            summary["verdict"] = (
                "walled: soft deadline (%ds) hit "
                "before any child ran" % SOFT_DEADLINE_S)
            summary["verdict_category"] = "walled"
            summary["status"] = "blocked"
            summary["gpu_state_end"] = \
                log_gpu_state("end")
            emit_result(summary)
            log("=== CANARY SERVICE DONE (deadline) ===")
            return 0
        if prod_candidates:
            progress(2, TOTAL_STAGES, "production-9070")
            log("--- production attempt: %s in %s ---"
                % (PROD_PREFERRED["label"],
                   prod_candidates[0]))
            prod, _raw = run_child(
                prod_candidates[0], "production",
                PROD_PREFERRED["arch"],
                PROD_PREFERRED["name_part"],
                npz_path,
                RUN_DIR / "production-9070.json",
                "prod9070")
            if prod.get("status") == "measured":
                route = "two-gpu"
                two_gpu_evidence = (
                    "production child measured on %s "
                    "in venv %s (device verified by "
                    "name + arch in the child)"
                    % (prod.get("device", {}), 
                       prod_candidates[0]))
            else:
                two_gpu_evidence = (
                    "two-GPU production attempt in "
                    "venv %s did NOT measure: child "
                    "status %r, error %r -- falling "
                    "back (see job output for the "
                    "child's own lines)"
                    % (prod_candidates[0],
                       prod.get("status"),
                       prod.get("error", "")))
                log("  %s" % two_gpu_evidence)
                prod = {}
        else:
            two_gpu_evidence = (
                "no project venv carries a %s device "
                "package (coverage: %s), so the 9070 "
                "cannot be driven by torch on this "
                "PC today (E1's 'invalid kernel "
                "file' wall, at the package level) "
                "-- falling back"
                % (PROD_PREFERRED["arch"], coverage))
            log("  %s" % two_gpu_evidence)
        summary["two_gpu_evidence"] = two_gpu_evidence

        # ---- fallback production: 5700 + CPU ----
        if route == "":
            if GFX1010_VENV is None or not (
                    GFX1010_VENV / "Scripts"
                    / "python.exe").is_file():
                summary["verdict"] = (
                    "walled: gfx1010 venv python "
                    "missing; neither route can run. "
                    "Two-GPU evidence: %s"
                    % two_gpu_evidence)
                summary["verdict_category"] = "walled"
                summary["status"] = "blocked"
                summary["gpu_state_end"] = \
                    log_gpu_state("end")
                emit_result(summary)
                log("=== CANARY SERVICE DONE "
                    "(walled) ===")
                return 0
            progress(2, TOTAL_STAGES, "production-5700")
            log("--- FALLBACK production: %s in %s "
                "(checker will be CPU FP64) ---"
                % (PROD_FALLBACK["label"],
                   GFX1010_VENV))
            prod, _raw = run_child(
                GFX1010_VENV, "production",
                PROD_FALLBACK["arch"],
                PROD_FALLBACK["name_part"],
                npz_path,
                RUN_DIR / "production-5700.json",
                "prod5700")
            if prod.get("status") == "measured":
                route = "fallback-5700-cpu"
            else:
                summary["verdict"] = (
                    "walled: fallback production on "
                    "the 5700 XT did not measure "
                    "(child status %r, error %r). "
                    "Two-GPU evidence: %s"
                    % (prod.get("status"),
                       prod.get("error", ""),
                       two_gpu_evidence))
                summary["verdict_category"] = "walled"
                summary["status"] = "blocked"
                summary["production"] = prod
                summary["gpu_state_end"] = \
                    log_gpu_state("end")
                emit_result(summary)
                log("=== CANARY SERVICE DONE "
                    "(walled) ===")
                return 0
        summary["route"] = route
        summary["production"] = prod
        summary["units_run"] = prod.get("units_run", 0)
        log("  production measured: %d units, "
            "total %.3f s, mean %.3f ms/unit"
            % (summary["units_run"],
               prod.get("production_total_s", 0.0),
               prod.get("production_mean_ms", 0.0)))
        progress(3, TOTAL_STAGES, "production-done")

        # ---- checker ----
        if deadline_hit():
            summary["verdict"] = (
                "walled: soft deadline (%ds) hit "
                "after production, before the "
                "checker ran" % SOFT_DEADLINE_S)
            summary["verdict_category"] = "walled"
            summary["status"] = "blocked"
            summary["gpu_state_end"] = \
                log_gpu_state("end")
            emit_result(summary)
            log("=== CANARY SERVICE DONE (deadline) ===")
            return 0
        if route == "two-gpu":
            progress(4, TOTAL_STAGES, "checker-5700")
            log("--- checker: %s in %s ---"
                % (CHECKER_GPU["label"], GFX1010_VENV))
            checker, _raw = run_child(
                GFX1010_VENV, "checker-gpu",
                CHECKER_GPU["arch"],
                CHECKER_GPU["name_part"],
                npz_path,
                RUN_DIR / "checker-5700.json",
                "check5700")
        else:
            progress(4, TOTAL_STAGES, "checker-cpu")
            log("--- FALLBACK checker: CPU FP64 in "
                "%s (no GPU touched by the checker) ---"
                % GFX1010_VENV)
            checker, _raw = run_child(
                GFX1010_VENV, "checker-cpu",
                "cpu", "cpu",
                npz_path,
                RUN_DIR / "checker-cpu.json",
                "checkcpu")
        summary["checker"] = checker
        if checker.get("status") != "measured":
            summary["verdict"] = (
                "walled: production measured on "
                "route %s (%d units) but the checker "
                "did not measure (child status %r, "
                "error %r); the service pattern is "
                "unproven on this run"
                % (route, summary["units_run"],
                   checker.get("status"),
                   checker.get("error", "")))
            summary["verdict_category"] = "walled"
            summary["status"] = "blocked"
            summary["gpu_state_end"] = \
                log_gpu_state("end")
            emit_result(summary)
            log("=== CANARY SERVICE DONE (walled) ===")
            return 0
        progress(5, TOTAL_STAGES, "checker-done")
        summary["units_checked"] = checker.get(
            "units_checked", 0)
        summary["false_alarms"] = checker.get(
            "false_alarms", 0)
        summary["fault"] = checker.get("fault") or {}
        summary["fault_detected"] = bool(
            checker.get("fault_detected"))
        summary["checked_records"] = checker.get(
            "records", [])

        # ---- overhead + verdict ----
        prod_total = float(prod.get(
            "production_total_s", 0.0))
        chk_total = float(checker.get(
            "checker_total_s", 0.0))
        if prod_total > 0:
            overhead_pct = 100.0 * chk_total / prod_total
            summary["overhead_pct"] = round(
                overhead_pct, 3)
        else:
            overhead_pct = None
            summary["overhead_pct"] = (
                "unavailable: production_total_s "
                "was not positive, so no percentage "
                "can be computed")
        summary["overhead_ms_per_unit"] = round(
            chk_total * 1000.0 / TOTAL_UNITS, 4)
        route_label = (
            "two-GPU: production RX 9070 XT "
            "(gfx1201), checker RX 5700 XT (gfx1010)"
            if route == "two-gpu" else
            "FALLBACK (labeled, not a two-GPU claim): "
            "production RX 5700 XT (gfx1010) FP16, "
            "checker CPU FP64")
        checks_ok = (summary["false_alarms"] == 0
                     and summary["fault_detected"]
                     and summary["units_checked"] > 0)
        if not (prod_total > 0) \
                or overhead_pct is None:
            summary["verdict"] = (
                "walled: checker overhead is "
                "unmeasurable on route %s "
                "(production_total_s %r, "
                "overhead_pct %r); the service "
                "pattern is unproven on this run "
                "and an unmeasurable overhead "
                "cannot yield SERVICE WORKS"
                % (route, prod_total,
                   summary["overhead_pct"]))
            summary["verdict_category"] = "walled"
            summary["status"] = "blocked"
            summary["gpu_state_end"] = \
                log_gpu_state("end")
            emit_result(summary)
            log("=== CANARY SERVICE DONE (walled) ===")
            return 0
        if not checks_ok:
            category = "does-not-work"
            verdict = (
                "SERVICE DOES NOT WORK (%s): units "
                "run %d, checked %d (1 in %d), false "
                "alarms %d (bar: 0), injected fault "
                "on unit %d %s, checker overhead "
                "%.3f ms/unit (%s%% of production "
                "time, bar %g%%)"
                % (route_label, summary["units_run"],
                   summary["units_checked"],
                   SAMPLE_EVERY, summary["false_alarms"],
                   FAULT_UNIT,
                   "DETECTED" if summary["fault_detected"]
                   else "NOT DETECTED",
                   summary["overhead_ms_per_unit"],
                   summary["overhead_pct"],
                   OVERHEAD_BAR_PCT))
        elif overhead_pct is not None \
                and overhead_pct > OVERHEAD_BAR_PCT:
            category = "works-but-overhead-too-high"
            verdict = (
                "SERVICE WORKS BUT OVERHEAD TOO HIGH "
                "(%s): all %d checked units (1 in %d "
                "of %d) pass cosine >= %g AND rel RMS "
                "<= %g, false alarms 0, injected fault "
                "on unit %d DETECTED -- but checker "
                "overhead is %.3f ms/unit = %.3f%% of "
                "production time, over the %g%% bar "
                "stated up front"
                % (route_label,
                   summary["units_checked"],
                   SAMPLE_EVERY, summary["units_run"],
                   COSINE_MIN, REL_RMS_TOL, FAULT_UNIT,
                   summary["overhead_ms_per_unit"],
                   overhead_pct, OVERHEAD_BAR_PCT))
        else:
            category = "service-works"
            verdict = (
                "SERVICE WORKS (%s): all %d checked "
                "units (1 in %d of %d) pass cosine "
                ">= %g AND rel RMS <= %g, false "
                "alarms 0, injected fault on unit %d "
                "DETECTED, checker overhead %.3f "
                "ms/unit = %s%% of production time "
                "(bar %g%%)"
                % (route_label,
                   summary["units_checked"],
                   SAMPLE_EVERY, summary["units_run"],
                   COSINE_MIN, REL_RMS_TOL, FAULT_UNIT,
                   summary["overhead_ms_per_unit"],
                   summary["overhead_pct"],
                   OVERHEAD_BAR_PCT))
        summary["verdict_category"] = category
        summary["verdict"] = verdict
        summary["status"] = "done"
        log("=== CANARY SERVICE VERDICT ===")
        log("  %s" % verdict)
        progress(6, TOTAL_STAGES, "verdict")
        try:
            out_path = RUN_DIR / "canary-service-summary.json"
            out_path.write_text(json.dumps(
                summary, indent=2), encoding="utf-8")
            log("  summary written: %s (%s bytes)"
                % (out_path, file_size_or_none(out_path)))
        except Exception as e:
            log("  summary write failed (verdict "
                "above still stands): %r" % (e,))
        summary["gpu_state_end"] = log_gpu_state("end")
        progress(7, TOTAL_STAGES, "done")
        emit_result(summary)
        log("=== CANARY SERVICE DONE ===")
        return 0
    except Exception as e:
        # Crash handler: RESULT_JSON still emits, and
        # the clock/power fields are explicit strings
        # (GPU_STATE_START was initialised to an
        # unavailable-with-reason string, and the end
        # field is filled with one here), never None.
        log("  parent crashed: %r" % (e,))
        summary["status"] = "blocked"
        summary["verdict_category"] = "walled"
        summary["verdict"] = (
            "walled: parent crashed before a verdict "
            "could be measured: %r" % (e,))
        if not summary.get("gpu_state_end") \
                or summary["gpu_state_end"].startswith(
                    "unavailable: GPU clock/power end "
                    "sample not taken"):
            summary["gpu_state_end"] = (
                "unavailable: parent crashed (%r) "
                "before the end GPU clock/power "
                "sample could be taken" % (e,))
        summary["gpu_state_start"] = GPU_STATE_START
        emit_result(summary)
        log("=== CANARY SERVICE DONE (crash) ===")
        return 0


if __name__ == "__main__":
    sys.exit(main())
