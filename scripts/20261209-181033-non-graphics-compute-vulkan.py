# non-graphics-compute-vulkan.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) rolling
# queue, OFF-LABEL item E5b -- NON-GRAPHICS COMPUTE,
# THE VULKAN ARM. This script is the dual-stack
# companion to item E5 (non-graphics-compute.py,
# job 20261209-180345).
#
# WHY THIS SCRIPT EXISTS (the rule it answers):
# Cory's DUAL-STACK RULE (Dec 9, 2026, 18:00): every
# capability claim for the 5700 XT carries evidence
# from BOTH stacks (ROCm and Vulkan), or the claim
# is not made. E5 was built single-stack (ROCm/HIP
# torch) BEFORE that rule posted, so per the rule
# E5 is NOT rebuilt -- E5b adds the missing VULKAN
# arm for the same legs, so every E5 capability
# claim carries both stacks' evidence.
#
# QUESTION: the same three non-graphics, non-LLM
# workload classes E5 measured on the RX 5700 XT
# via ROCm/HIP torch -- (a) FFT round trip,
# (b1) SAXPY stream, (b2) Monte Carlo pi -- now
# attempted via a VULKAN compute route on the SAME
# card, under the SAME correctness gates, against a
# CPU baseline RE-MEASURED IN THIS JOB (verdicts
# for the Vulkan arm are computed from in-job
# numbers only). E5's ROCm numbers are carried in
# this header as ORIGINALS context for the
# stack-comparison record and are NEVER used to
# compute a Vulkan-arm verdict:
#   E5 ORIGINALS (ROCm/HIP torch, job
#   20261209-180345): FFT GPU 353.39 vs CPU 19.18
#   roundtrips/s; SAXPY GPU 392.1 vs CPU 158.6
#   GB/s; Monte Carlo pi GPU 5.70e9 vs CPU 1.21e8
#   samples/s (GPU estimate 3.141734); SHA-256
#   not-run (no GPU-callable route). All E5
#   correctness gates passed.
#
# PER-LEG ROUTE PLAN (stated here, before any
# measurement; each leg independently follows it):
# A Vulkan number is credited to the 5700 XT ONLY
# if a route VERIFIES in-job, in this order:
#   ROUTE A -- torch Vulkan backend, inside the
#     gfx1010 venv. Candidate ONLY if a probe in
#     the child proves the backend present AND able
#     to run the leg's op. Torch's Vulkan device
#     naming is weak: this PC carries THREE
#     Vulkan-capable AMD devices (5700 XT, 9070 XT,
#     iGPU), so a Vulkan measurement is credited
#     ONLY if the device the op ran on is verified
#     as the 5700 XT by name (or arch-equivalent
#     evidence) through a torch-accessible API. An
#     index is never assumed to be the 5700 XT. If
#     identity cannot be proven, the leg is not-run
#     with the probe evidence recorded -- a number
#     from an unnamed Vulkan device is NEVER
#     labeled as the 5700 XT's, and no ROCm/HIP or
#     CPU number is ever labeled Vulkan.
#   ROUTE B -- hand-written Vulkan compute shaders.
#     Requires ALL of: a shader compiler verified
#     in-job (glslc or glslangValidator found AND
#     --version rc=0 with a version line), Vulkan
#     headers (Include\vulkan\vulkan.h under a
#     probed SDK root), AND a host runner able to
#     load and dispatch a compiled shader. Prior
#     queue evidence (item 10 toolchain check)
#     found NO Vulkan SDK and NO glslc on this PC;
#     this job re-searches in-job and records what
#     it finds. A compiler by itself is not a
#     route, and no host runner ships with this
#     script, so this route verifies only if every
#     piece is found on disk.
#   ROUTE C -- a Vulkan-capable binary already on
#     disk that exposes these ops. The known Vulkan
#     binaries (llama.cpp b12843 vulkan-official,
#     the fork, the lemonade builds) expose LLM
#     inference ops only; the child checks their
#     --help output for fft / saxpy / monte / sha
#     surface and records the result. Their
#     --list-devices output IS used for one thing:
#     Vulkan-side device enumeration by name (see
#     DEVICE VERIFICATION below).
# If no route verifies for a leg, that leg is
# recorded not-run with the searched locations and
# evidence. NEVER fake a Vulkan number.
#
# DEVICE VERIFICATION (Vulkan side): before any
# Vulkan measurement is credited, the 5700 XT must
# be identified BY NAME on the Vulkan side -- a
# Vulkan device enumeration listing 'AMD Radeon RX
# 5700 XT' from a real callable/binary output (the
# child runs --list-devices on the first existing
# llama-cli candidate and also probes vulkaninfo
# if present). Enumeration proves the Vulkan stack
# sees the card; it does NOT by itself prove that
# a given compute route ran on it -- Route A still
# needs its own per-route identity proof, because
# enumeration order is not a binding to the device
# a framework selects.
#
# LEGS (constants identical to E5, stated before
# measuring):
#   (a) FFT: torch.fft.rfft then irfft round trip,
#       FFT_N = 1048576, FFT_BATCH = 8, FP32; probe
#       65536 x 2 vs a CPU FP64 reference under the
#       calibrated rulers before any timing; logical
#       bytes per round trip 2 * FFT_BATCH * FFT_N
#       * 4, exactly as E5.
#   (b1) SAXPY: in-place y += a * x, SAXPY_N =
#       16777216 FP32, a = 2.5; probe 1048576 vs a
#       CPU FP64 reference under the rulers; 12
#       bytes and 2 flops per element, as E5.
#   (b2) Monte Carlo pi: MC_N = 20000000 points,
#       generation inside the timing on both sides,
#       samples/s reported; statistical gate stated
#       in advance: |estimate - pi| <= MC_ABS_TOL =
#       0.01 (about 25+ standard errors at MC_N; a
#       miss means a broken generator or reduction).
#       Timed values are WITHHELD (recorded for
#       evidence, no verdict drawn) if the gate
#       fails, exactly as E5.
#   (c) SHA-256: included ONLY if a real
#       Vulkan-callable route verifies in-job under
#       the route plan above; otherwise not-run
#       with evidence (the same honesty as E5: a
#       compiler alone is not a callable route, and
#       CPU hashlib is never labeled GPU work).
#
# THE CALIBRATED RULERS (from project precedent,
# identical to E5, never tuned after):
#     cosine >= 0.999 AND rel RMS <= 0.01
#   computed in float64 against the CPU FP64
#   reference. Legs (a) and (b1) use the rulers;
#   leg (b2) uses its statistical tolerance; leg
#   (c), if it ever runs, is gated on a known-answer
#   test vs hashlib before any timing.
#
# PER-LEG VERDICTS (applied mechanically, from
# in-job numbers only):
#   "GPU wins": Vulkan throughput > 1.05 x CPU.
#   "CPU wins": Vulkan throughput < CPU / 1.05.
#   "parity":   within that 5 percent band.
#   "not-run":  no honest Vulkan route verified,
#               with reason and evidence recorded.
#   "correctness-failed": the correctness gate
#               failed; the leg is NOT timed and no
#               throughput is reported for it.
# STACK COMPARISON: each leg also records a
# context-only comparison of the Vulkan number
# against E5's ROCm ORIGINALS number for the same
# leg (FFT 353.39 roundtrips/s, SAXPY 392.1 GB/s,
# MC 5.70e9 samples/s). Context only: it never
# feeds a verdict.
# OVERALL VERDICT: a plain summary naming each
# leg's Vulkan-arm verdict and key numbers, or
# "walled" if the HIP device gate fails, the child
# cannot complete, or the soft deadline is hit. An
# honest not-run on the Vulkan arm is a FINDING
# (it is exactly what the dual-stack rule needs on
# record), not a failure of the job.
#
# JUDGMENT CALLS (flagged for reviewers):
#   J1. CPU baseline is RE-MEASURED in-job (same
#       shapes, same reps as E5) rather than carried
#       from E5, so any Vulkan verdict is computed
#       from same-run, same-machine numbers. The CPU
#       baseline runs even when a leg's Vulkan route
#       does not verify; it is then recorded as
#       context and no verdict is drawn from it.
#   J2. Route A op probes (tiny, correctness-scale,
#       NEVER timed, no throughput recorded) may run
#       on torch's Vulkan device BEFORE identity is
#       resolved, purely as presence/op-support
#       evidence. Their outputs are labeled
#       UNVERIFIED-DEVICE evidence and are never
#       credited to the 5700 XT. No timed Vulkan
#       measurement runs without identity proof.
#   J3. Hand-assembling SPIR-V bytecode by hand (to
#       bypass the missing shader compiler) was
#       considered and REJECTED: unverifiable,
#       unmaintainable, and exactly the kind of
#       stunt that produces a number nobody can
#       trust. It is not attempted.
#   J4. The llama.cpp Vulkan binaries are used for
#       device enumeration ONLY (--list-devices /
#       --help reads). They are never used to
#       produce a compute number for these legs:
#       LLM inference throughput is not FFT, SAXPY,
#       or Monte Carlo, and relabeling it would be
#       faking a Vulkan leg.
#   J5. No server is started by this script (no
#       llama-server, no daemon), so no process
#       stop ladder is needed and none is present.
#       Every child invocation is a bounded
#       subprocess.run.
#   J6. Torch Vulkan timing, in the event Route A
#       ever fully verifies on some future run,
#       uses wall-clock timing with a .cpu()
#       materialisation as the synchronisation
#       point (torch Vulkan has no CUDA-event
#       equivalent); the method is recorded in the
#       leg record whenever it is used.
#
# NO SHIP GATE AND NO CATALOG ENTRY: nothing is
# copied anywhere; ship and catalog keys are None
# in RESULT_JSON on every path.
#
# House rules (mirroring E5 exactly): fail-closed
# LM Studio gate (clear ONLY on a well-formed HTTP
# 200, status exactly 200, from 127.0.0.1:1298
# /api/v0/models listing no loaded model, OR a
# definitive connection-refused on that loopback
# port; a status of None or anything else is
# indeterminate and aborts); environment header
# (versions reported by the child from inside the
# gfx1010 venv, GPU name + arch); GPU clock/power
# sampled at start and end with explicit
# unavailable-with-reason strings on EVERY exit
# path including the LM abort and the parent crash
# handler (never a bare None); PROGRESS lines
# (label/done/total/value); RESULT_JSON on every
# exit path; children ONLY via subprocess.run (no
# other child-process mechanism anywhere in this
# file); stdlib-only parent; pure ASCII; timeouts
# under the 7200 s agent cap (parent child timeout
# 3600 s, child soft deadline 3000 s); writes
# confined to the job run folder; no downloads; LM
# Studio and Unsloth state is never touched (the
# gate only reads); no process killing anywhere.
#
# Device gate (HIP side, context): the child pins
# the RX 5700 XT BY NAME (name contains "5700 XT")
# AND arch (gcnArchName gfx1010 or gfx1010:<feat>)
# through torch BEFORE any measurement, exactly as
# E5, and fails closed otherwise. This establishes
# the card under test on the machine; Vulkan-side
# credit additionally needs the route plan above.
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
TOTAL_STAGES = 7
CHILD_TIMEOUT_S = 3600
START = time.time()
GPU_STATE_START = ("unavailable: GPU clock/power "
                   "not sampled yet (initial state; "
                   "no sample taken)")

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
TEST_ROOT = BASE / "gfx1010-test"
TEST_VENV = TEST_ROOT / "venv-gfx1010"
RUN_DIR = TEST_ROOT / ("run-non-graphics-compute-vulkan-"
                       + time.strftime("%Y%m%d-%H%M%S"))

CANDIDATE_VENVS = [
    BASE / "venv-rocm10",
    TEST_VENV,
    BASE / "igpu-test" / "venv-igpu",
]

# Bounded, NAMED Vulkan binary candidates (existence
# only in this parent header; the child runs the
# --list-devices / --help reads). These are the
# llama.cpp Vulkan builds prior queue items proved
# can serve the 5700 XT as a Vulkan device.
VK_BINARY_CANDIDATES = [
    Path(r"D:\YourProject\moe-arm2\vulkan-official"
         r"\b12843\llama-cli.exe"),
    Path(r"D:\YourProject\moe-arm2\vulkan-official"
         r"\b12843\llama-bench.exe"),
    Path(r"D:\YourProject\moe-arm2\fork\llama-cli.exe"),
    Path(r"D:\YourProject\moe-arm2\lemonade-b1391"
         r"\build\llama-cli.exe"),
    Path(r"D:\YourProject\moe-arm2\lemonade-b1392"
         r"\build\llama-cli.exe"),
]


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=non-graphics-compute-vulkan "
          "done=%d total=%d value=%s"
          % (done, total, value), flush=True)


def file_size_or_none(path):
    try:
        return Path(path).stat().st_size
    except Exception:
        return None


def run_capture(exe, args, timeout_s, cwd=None):
    """argv-form only; stdin DEVNULL; bounded
    timeout via subprocess.run (the only child
    mechanism in this job)."""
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
# Fail-closed gate, copied from E5 (which copied it
# from vram-cache-tier.py / canary-service.py).
# Clear ONLY on a well-formed HTTP 200 (status
# exactly 200; a status of None is indeterminate)
# with no loaded model, or a definitive
# connection-refused on 127.0.0.1:1298.

def lm_loaded_models():
    """Returns (status, detail): "loaded" / "clear"
    / "indeterminate". Connection-refused on the
    loopback port counts as "clear" (LM Studio not
    running); every other failure is
    "indeterminate" and callers MUST abort on it."""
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
    log("  Vulkan binary candidates (existence only; "
        "the child runs the --list-devices / --help "
        "reads on the first existing llama-cli):")
    for b in VK_BINARY_CANDIDATES:
        log("    vk binary: %s (present=%s)"
            % (b, b.is_file()))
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
        "The child verifies it by NAME (5700 XT) + "
        "gcnArchName (gfx1010) on the HIP side "
        "before any measurement, and credits a "
        "Vulkan number to it only under the route "
        "plan in the header; indexes are never "
        "assumed on either stack.")
    log("  run dir (writable): %s" % RUN_DIR)
    log("  deliverables: NONE -- E5b ships nothing "
        "and writes no catalog entry; the numbers "
        "(and the not-run evidence) are the "
        "deliverable")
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
    silently. ship / catalog keys are None on
    every path (E5b has no ship gate and writes no
    catalog entry). Clock/power fields are explicit
    unavailable-with-reason strings, never None."""
    summary.setdefault("ship", None)
    summary.setdefault("catalog_entry", None)
    summary.setdefault("catalog_candidate", None)
    if not summary.get("gpu_state_start"):
        summary["gpu_state_start"] = (
            "unavailable: parent crashed before the "
            "start GPU clock/power state could be "
            "sampled")
    if not summary.get("gpu_state_end"):
        summary["gpu_state_end"] = (
            "unavailable: end GPU clock/power state "
            "not sampled")
    try:
        log("RESULT_JSON " + json.dumps(summary))
        return
    except Exception as e:
        log("  emit_result: full summary failed to "
            "serialise: %r" % (e,))
    try:
        log("RESULT_JSON " + json.dumps({
            "item": "E5b",
            "status": "blocked",
            "ship": None,
            "catalog_entry": None,
            "catalog_candidate": None,
            "gpu_state_start":
                summary.get("gpu_state_start")
                or ("unavailable: parent crashed "
                    "before the start GPU clock/power "
                    "state could be sampled"),
            "gpu_state_end":
                summary.get("gpu_state_end")
                or ("unavailable: end GPU clock/power "
                    "state not sampled"),
            "verdict": ("walled: RESULT_JSON serialise "
                        "error in parent")}))
    except Exception:
        print("RESULT_JSON status=blocked "
              "verdict=walled: emit_result failed",
              flush=True)



# ---------------- the child ----------------
# Runs INSIDE the gfx1010 venv (torch available).
# Stage 1 HIP device gate (context, as E5) ->
# stage 2 Vulkan route inventory (enumeration by
# name, torch Vulkan probe + identity attempts,
# shader compiler / header search, binary op
# surface) -> stage 3 FFT -> stage 4 SAXPY ->
# stage 5 Monte Carlo pi -> stage 6 hashing probe
# -> stage 7 verdict + stack comparison. Every leg
# is correctness-gated BEFORE timing, and a Vulkan
# leg is timed ONLY if its route verified with
# name-level device identity. Results JSON is
# flushed after every stage so a hard crash still
# leaves earlier findings on disk. NOTE: embedded
# verbatim as CHILD_CODE by the parent; it must
# never contain a triple-single-quote sequence or
# a triple-double-quote sequence.

CHILD_CODE = r'''
# non_graphics_compute_vulkan_child.py -- child of
# non-graphics-compute-vulkan.py (item E5b). Runs
# inside the gfx1010 venv.
import glob as globmod
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SOFT_DEADLINE_S = 3000
T0 = time.time()

COSINE_MIN = 0.999
REL_RMS_TOL = 0.01
WIN_BAND = 1.05

FFT_N = 1048576
FFT_BATCH = 8
FFT_PROBE_N = 65536
FFT_PROBE_BATCH = 2
FFT_VK_REPS = 10
FFT_CPU_REPS = 3

SAXPY_N = 16777216
SAXPY_PROBE_N = 1048576
SAXPY_A = 2.5
SAXPY_VK_REPS = 20
SAXPY_CPU_REPS = 5

MC_N = 20000000
MC_SEED = 20261209
MC_ABS_TOL = 0.01
MC_CHUNK = 5000000

# E5 ORIGINALS (ROCm/HIP torch, job
# 20261209-180345): context for the stack
# comparison ONLY. Never used for a verdict here.
E5_ROCM = {
    "fft_gpu_roundtrips_per_s": 353.39,
    "fft_cpu_roundtrips_per_s": 19.18,
    "saxpy_gpu_gbs": 392.1,
    "saxpy_cpu_gbs": 158.6,
    "mc_gpu_samples_per_s": 5.70e9,
    "mc_cpu_samples_per_s": 1.21e8,
    "mc_gpu_estimate": 3.141734,
}

VK_CLI_CANDIDATES = [
    r"D:\YourProject\moe-arm2\vulkan-official"
    r"\b12843\llama-cli.exe",
    r"D:\YourProject\moe-arm2\fork\llama-cli.exe",
    r"D:\YourProject\moe-arm2\lemonade-b1391\build"
    r"\llama-cli.exe",
    r"D:\YourProject\moe-arm2\lemonade-b1392\build"
    r"\llama-cli.exe",
]
VK_BENCH_CANDIDATES = [
    r"D:\YourProject\moe-arm2\vulkan-official"
    r"\b12843\llama-bench.exe",
]
LM_VK_BACKEND_GLOB = (
    r"C:\Users\coryo\.lmstudio\extensions\backends"
    r"\llama.cpp-win-x86_64-vulkan-avx2-*")


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=non-graphics-compute-vulkan "
          "done=%d total=%d value=%s"
          % (done, total, value), flush=True)


def deadline_hit():
    return time.time() - T0 > SOFT_DEADLINE_S


def median(vals):
    s = sorted(vals)
    return s[len(s) // 2]


def leg_verdict(vk_rate, cpu_rate):
    if vk_rate is None or cpu_rate is None \
            or cpu_rate <= 0:
        return "not-run"
    if vk_rate > WIN_BAND * cpu_rate:
        return "GPU wins"
    if vk_rate * WIN_BAND < cpu_rate:
        return "CPU wins"
    return "parity"


def run_capture(exe, args, timeout_s):
    # argv-form only; stdin DEVNULL; bounded timeout
    # via subprocess.run (the only child-process
    # mechanism in this file).
    try:
        p = subprocess.run(
            [str(exe)] + list(args), capture_output=True,
            text=True, stdin=subprocess.DEVNULL,
            timeout=timeout_s)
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


def rulers(torch, got, ref):
    # got and ref: same-shape tensors, any device.
    # Metrics are computed in float64 on CPU.
    a = got.detach().cpu().to(torch.float64).ravel()
    b = ref.detach().cpu().to(torch.float64).ravel()
    diff = a - b
    rms_err = float(torch.sqrt(torch.mean(diff * diff)))
    rms_ref = float(torch.sqrt(torch.mean(b * b)))
    rel = (rms_err / rms_ref) if rms_ref > 0 else None
    denom = float(torch.linalg.vector_norm(a)
                  * torch.linalg.vector_norm(b))
    cos = float(torch.dot(a, b) / denom) \
        if denom > 0 else None
    ok = (cos is not None and cos >= COSINE_MIN
          and rel is not None and rel <= REL_RMS_TOL)
    return {"cosine": cos, "rel_rms": rel,
            "rms_err": rms_err, "rms_ref": rms_ref,
            "pass": bool(ok)}


def main():
    env_dir = sys.argv[1]
    out_path = sys.argv[2]
    run_dir = Path(sys.argv[3])
    expect_root = Path(env_dir).resolve()
    log("non-graphics compute VULKAN child env_dir=%s"
        % env_dir)
    log("run dir: %s" % run_dir)
    state = {"env_dir": env_dir,
             "run_dir": str(run_dir),
             "e5_rocm_originals": E5_ROCM,
             "vulkan_routes": {}, "fft": {},
             "saxpy": {}, "monte_carlo": {},
             "hashing": {}, "per_leg_verdicts": {},
             "stack_comparison": {},
             "ship": None, "catalog_entry": None,
             "catalog_candidate": None}

    def save():
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1)
        os.replace(tmp, out_path)

    def walled(reason):
        state["fatal"] = reason
        state["verdict"] = "walled: %s" % reason
        save()
        log("RESULT: %s" % state["verdict"])
        return 0

    save()

    # ---------- stage 1: torch + HIP device gate --
    # Context gate, identical to E5: pins the card
    # under test on the HIP side. Vulkan credit is
    # decided separately in stage 2 and per leg.
    try:
        import torch
    except Exception as e:
        return walled("torch import failed in the "
                      "gfx1010 venv: %r" % (e,))
    state["torch_version"] = torch.__version__
    try:
        state["hip_version"] = torch.version.hip
    except Exception:
        state["hip_version"] = (
            "unavailable: torch.version.hip raised")
    try:
        tfile = Path(torch.__file__).resolve()
        try:
            tfile.relative_to(expect_root)
            state["torch_under_venv"] = True
        except ValueError:
            state["torch_under_venv"] = False
    except Exception:
        state["torch_under_venv"] = False
    try:
        state["cpu_threads"] = torch.get_num_threads()
    except Exception:
        state["cpu_threads"] = (
            "unavailable: torch.get_num_threads raised")
    log("torch %s hip %s (under venv: %s, cpu "
        "threads: %s)"
        % (state["torch_version"],
           state["hip_version"],
           state["torch_under_venv"],
           state["cpu_threads"]))
    if not torch.cuda.is_available():
        return walled("torch reports no HIP/CUDA "
                      "device available")
    dev_idx = None
    dev_name = None
    dev_arch = None
    devices = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        arch = getattr(props, "gcnArchName", None)
        devices.append({"index": i,
                        "name": props.name,
                        "arch": arch,
                        "total_bytes":
                            int(props.total_memory)})
        if "5700 XT" in props.name \
                and (arch == "gfx1010"
                     or (isinstance(arch, str)
                         and arch.startswith(
                             "gfx1010:"))):
            dev_idx = i
            dev_name = props.name
            dev_arch = arch
    state["devices_seen"] = devices
    if dev_idx is None:
        return walled(
            "device gate failed: no HIP device "
            "named 5700 XT with arch gfx1010 (or "
            "gfx1010:<features>); refusing to "
            "benchmark any other card (saw: %s)"
            % (devices,))
    hip_dev = torch.device("cuda", dev_idx)
    state["device"] = {"index": dev_idx,
                       "name": dev_name,
                       "arch": dev_arch,
                       "total_vram_bytes":
                           int(torch.cuda
                               .get_device_properties(
                                   dev_idx).total_memory)}
    log("HIP device gate PASS: pinned %s (index %d, "
        "arch %s) BEFORE any measurement"
        % (dev_name, dev_idx, dev_arch))
    save()
    progress(1, 7, "hip-device-gate-pass")

    # ---------- stage 2: Vulkan route inventory ---
    # Everything in this stage is evidence
    # gathering. No timed Vulkan measurement runs
    # anywhere in this script unless a leg's route
    # verifies WITH name-level device identity.
    routes = {"enumeration": {}, "torch_vulkan": {},
              "shader_route": {}, "binary_route": {}}

    # (2a) Vulkan device enumeration BY NAME via a
    # real binary: --list-devices on the first
    # existing llama-cli candidate; vulkaninfo if
    # present is probed the same way.
    enum_rec = {"candidates_checked": [],
                "tool_used": None, "rc": None,
                "device_lines": [],
                "names_5700_xt": False,
                "raw_excerpt": None}
    cli_used = None
    for cand in VK_CLI_CANDIDATES:
        present = Path(cand).is_file()
        enum_rec["candidates_checked"].append(
            {"path": cand, "present": present})
        if present and cli_used is None:
            cli_used = cand
    if cli_used is not None:
        rc, out = run_capture(cli_used,
                              ["--list-devices"], 60)
        enum_rec["tool_used"] = cli_used
        enum_rec["rc"] = rc
        lines = [ln.rstrip() for ln in
                 (out or "").splitlines() if ln.strip()]
        enum_rec["device_lines"] = lines[:40]
        enum_rec["raw_excerpt"] = (out or "")[:2000]
        enum_rec["names_5700_xt"] = any(
            "5700 XT" in ln for ln in lines)
        log("  Vulkan enumeration via %s "
            "--list-devices rc=%s: %s"
            % (cli_used, rc, lines[:12]))
    else:
        log("  Vulkan enumeration: no llama-cli "
            "candidate exists on disk")
    vkinfo = shutil.which("vulkaninfo")
    if vkinfo is None and Path(
            r"C:\Windows\System32\vulkaninfo.exe"
            ).is_file():
        vkinfo = r"C:\Windows\System32\vulkaninfo.exe"
    enum_rec["vulkaninfo_path"] = vkinfo
    if vkinfo:
        rc, out = run_capture(vkinfo, ["--summary"], 60)
        names = [ln.strip() for ln in
                 (out or "").splitlines()
                 if "deviceName" in ln
                 or "5700" in ln or "9070" in ln]
        enum_rec["vulkaninfo_rc"] = rc
        enum_rec["vulkaninfo_device_lines"] = names[:20]
        if any("5700 XT" in ln for ln in names):
            enum_rec["names_5700_xt"] = True
        log("  vulkaninfo %s rc=%s device lines: %s"
            % (vkinfo, rc, names[:10]))
    routes["enumeration"] = enum_rec
    log("  Vulkan enumeration names the 5700 XT: %s"
        % enum_rec["names_5700_xt"])

    # (2b) torch Vulkan backend probe + identity
    # attempts. Presence and op support are probed;
    # identity must come from a torch-accessible API
    # returning the device NAME for the device the
    # ops would run on. Enumeration order from (2a)
    # is NOT accepted as identity (see header).
    tv = {"torch_attrs_with_vulkan":
          [n for n in dir(torch) if "vulkan" in n.lower()],
          "available": None, "available_evidence": None,
          "device_count": None,
          "identity_verified": False,
          "identity_attempts": [],
          "identity_evidence": None}
    avail_fn = getattr(getattr(torch, "_C", None),
                       "_vulkan_available", None)
    if callable(avail_fn):
        try:
            tv["available"] = bool(avail_fn())
            tv["available_evidence"] = (
                "torch._C._vulkan_available() -> %s"
                % tv["available"])
        except Exception as e:
            tv["available"] = False
            tv["available_evidence"] = (
                "torch._C._vulkan_available() raised: "
                "%r" % (e,))
    else:
        tv["available_evidence"] = (
            "torch._C._vulkan_available not present "
            "in this torch build")
        # Fallback presence probe: try to create a
        # 1-element vulkan tensor. Success here is
        # presence evidence only.
        try:
            probe_t = torch.empty(1, device="vulkan")
            tv["available"] = True
            tv["available_evidence"] += (
                "; fallback probe torch.empty(1, "
                "device='vulkan') succeeded (tensor "
                "device: %s)" % (probe_t.device,))
            del probe_t
        except Exception as e:
            tv["available"] = False
            tv["available_evidence"] += (
                "; fallback probe torch.empty(1, "
                "device='vulkan') raised: %r" % (e,))
    vk_ns = getattr(torch, "vulkan", None)
    tv["torch_vulkan_namespace"] = (
        [n for n in dir(vk_ns) if not n.startswith("__")]
        if vk_ns is not None else None)
    if vk_ns is not None:
        dc_fn = getattr(vk_ns, "device_count", None)
        if callable(dc_fn):
            try:
                tv["device_count"] = int(dc_fn())
            except Exception as e:
                tv["identity_attempts"].append(
                    "torch.vulkan.device_count() "
                    "raised: %r" % (e,))
        # Identity attempts: any torch-accessible
        # per-device name/property API.
        for attr in ("get_device_properties",
                     "get_device_name",
                     "get_device_capability"):
            fn = getattr(vk_ns, attr, None)
            if callable(fn):
                try:
                    val = fn(0)
                    sval = str(val)
                    tv["identity_attempts"].append(
                        "torch.vulkan.%s(0) -> %s"
                        % (attr, sval[:300]))
                    if "5700 XT" in sval:
                        tv["identity_verified"] = True
                        tv["identity_evidence"] = (
                            "torch.vulkan.%s(0) named "
                            "the 5700 XT" % attr)
                except Exception as e:
                    tv["identity_attempts"].append(
                        "torch.vulkan.%s(0) raised: %r"
                        % (attr, e))
            else:
                tv["identity_attempts"].append(
                    "torch.vulkan.%s: not present"
                    % attr)
    else:
        tv["identity_attempts"].append(
            "torch.vulkan namespace: not present in "
            "this torch build")
    if not tv["identity_verified"] \
            and tv["identity_evidence"] is None:
        tv["identity_evidence"] = (
            "no torch-accessible API returned a "
            "Vulkan device name; torch Vulkan device "
            "selection is by index only, and this PC "
            "has multiple Vulkan-capable AMD devices "
            "(5700 XT, 9070 XT, iGPU per the HIP "
            "device list and the Vulkan enumeration), "
            "so an index can never be assumed to be "
            "the 5700 XT")
    routes["torch_vulkan"] = tv
    log("  torch Vulkan: available=%s (%s); device "
        "identity verified=%s"
        % (tv["available"], tv["available_evidence"],
           tv["identity_verified"]))

    # (2c) Shader route pieces: compiler (found AND
    # probed), headers, host runner.
    sh = {"compilers": [], "compiler_verified": False,
          "sdk_roots_probed": [], "headers_present": False,
          "host_runner": None, "verified": False}
    sdk_roots = []
    sdk_env = os.environ.get("VULKAN_SDK")
    if sdk_env:
        sdk_roots.append(sdk_env)
    vk_root = Path(r"C:\VulkanSDK")
    if vk_root.is_dir():
        try:
            for entry in sorted(vk_root.iterdir(),
                                key=lambda e: e.name):
                if entry.is_dir() \
                        and str(entry) not in sdk_roots:
                    sdk_roots.append(str(entry))
        except Exception as e:
            sh["sdk_roots_probed"].append(
                "C:\\VulkanSDK listing failed: %r" % (e,))
    for tool_name in ("glslc", "glslangValidator"):
        cands = []
        on_path = shutil.which(tool_name)
        if on_path:
            cands.append(on_path)
        for root in sdk_roots:
            p = str(Path(root) / "Bin"
                    / (tool_name + ".exe"))
            if p not in cands:
                cands.append(p)
        for cand in cands:
            rec = {"tool": tool_name, "path": cand,
                   "present": Path(cand).is_file(),
                   "rc": None, "version_line": None}
            if rec["present"]:
                rc, out = run_capture(cand,
                                      ["--version"], 60)
                rec["rc"] = rc
                for ln in (out or "").splitlines():
                    if ln.strip():
                        rec["version_line"] = \
                            ln.strip()[:200]
                        break
                if rc == 0 and rec["version_line"]:
                    sh["compiler_verified"] = True
            sh["compilers"].append(rec)
            log("  shader compiler %s: %s present=%s "
                "rc=%s version=%s"
                % (tool_name, cand, rec["present"],
                   rec["rc"], rec["version_line"]))
    for root in sdk_roots:
        hdr = Path(root) / "Include" / "vulkan" \
            / "vulkan.h"
        present = hdr.is_file()
        sh["sdk_roots_probed"].append(
            {"root": root, "header": str(hdr),
             "header_present": present})
        if present:
            sh["headers_present"] = True
    sh["host_runner"] = (
        "none: no prebuilt Vulkan compute host "
        "runner exists in the searched locations "
        "(the llama.cpp binaries are LLM programs, "
        "not a general compute runner), and building "
        "one needs the Vulkan headers above plus a "
        "C++ toolchain; no runner ships with this "
        "script")
    sh["verified"] = bool(sh["compiler_verified"]
                          and sh["headers_present"]
                          and False)
    # The False above is deliberate and stated: the
    # host-runner piece is absent, so Route B cannot
    # verify on this run regardless of the other two
    # pieces. Recorded here so the logic is auditable
    # rather than implied.
    sh["verified_note"] = (
        "Route B verifies only if compiler AND "
        "headers AND a host runner are all present; "
        "host runner is absent, so verified=False "
        "by construction on this run")
    routes["shader_route"] = sh
    log("  shader route: compiler_verified=%s "
        "headers=%s verified=%s"
        % (sh["compiler_verified"],
           sh["headers_present"], sh["verified"]))

    # (2d) Binary route op surface: --help of the
    # enumeration binary, searched for the leg ops.
    br = {"tool": enum_rec["tool_used"],
          "help_keywords": {}, "exposes_leg_ops": False,
          "note": ("llama.cpp binaries expose LLM "
                   "inference (prompt processing / "
                   "token generation) only; an FFT, "
                   "SAXPY, Monte Carlo, or SHA-256 "
                   "surface in --help would be "
                   "recorded here if one existed")}
    if enum_rec["tool_used"] is not None:
        rc, out = run_capture(enum_rec["tool_used"],
                              ["--help"], 60)
        low = (out or "").lower()
        for kw in ("fft", "saxpy", "monte", "sha-256",
                   "sha256"):
            br["help_keywords"][kw] = (kw in low)
        br["help_rc"] = rc
        br["exposes_leg_ops"] = any(
            br["help_keywords"].values())
    routes["binary_route"] = br
    log("  binary route: exposes leg ops=%s "
        "(help keywords: %s)"
        % (br["exposes_leg_ops"], br["help_keywords"]))

    state["vulkan_routes"] = routes
    save()
    progress(2, 7, "vulkan-route-inventory-done")

    vk_route_verified = bool(
        tv["available"] and tv["identity_verified"])
    route_note = (
        "torch Vulkan route verified for timed "
        "measurement"
        if vk_route_verified else
        "no Vulkan route verified for timed "
        "measurement: torch Vulkan available=%s, "
        "identity verified=%s; shader route "
        "verified=%s; binary route exposes leg "
        "ops=%s. Legs whose route did not verify "
        "are recorded not-run with this evidence; "
        "CPU baselines are still measured in-job "
        "as context (judgment call J1)."
        % (tv["available"], tv["identity_verified"],
           sh["verified"], br["exposes_leg_ops"]))
    state["route_note"] = route_note
    log("  %s" % route_note)
    save()

    def time_cpu_ms(fn, reps):
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0)
                         * 1000.0)
        return median(times)

    def time_vk_ms(fn, reps):
        # Wall-clock timing; the .cpu() transfer in
        # fn's result materialisation is the sync
        # point (judgment call J6). Only called when
        # the torch Vulkan route verified WITH
        # device identity.
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            out = fn()
            _ = out.cpu()
            times.append((time.perf_counter() - t0)
                         * 1000.0)
        return median(times)


    # ---------- stage 3: (a) FFT, Vulkan arm -----
    if deadline_hit():
        return walled("soft deadline hit before "
                      "the FFT leg")
    fft_rec = {"n": FFT_N, "batch": FFT_BATCH,
               "dtype": "float32",
               "op": "rfft then irfft round trip",
               "stack": "Vulkan (torch Vulkan route "
                        "if verified)",
               "logical_bytes_per_roundtrip":
                   2 * FFT_BATCH * FFT_N * 4,
               "route_verified": vk_route_verified}
    # CPU FP64 reference probe (same as E5).
    g = torch.Generator(device="cpu")
    g.manual_seed(MC_SEED)
    probe_cpu = torch.randn(
        FFT_PROBE_BATCH, FFT_PROBE_N,
        generator=g, dtype=torch.float64)
    ref = torch.fft.irfft(
        torch.fft.rfft(probe_cpu),
        n=FFT_PROBE_N, dim=-1)
    # Route A op probe on the Vulkan device
    # (judgment call J2): tiny, untimed, evidence
    # only; its output is NEVER credited to the
    # 5700 XT unless identity verified.
    if tv["available"]:
        try:
            probe_vk_in = probe_cpu.to(
                torch.float32).to("vulkan")
            got = torch.fft.irfft(
                torch.fft.rfft(probe_vk_in),
                n=FFT_PROBE_N, dim=-1)
            m = rulers(torch, got,
                       ref.to(torch.float32))
            fft_rec["vulkan_probe"] = m
            fft_rec["vulkan_probe_device"] = str(
                probe_vk_in.device)
            log("  FFT Vulkan probe (UNVERIFIED "
                "device %s): cosine=%s rel_rms=%s "
                "-> %s"
                % (probe_vk_in.device,
                   ("%.9f" % m["cosine"])
                   if m["cosine"] is not None else "None",
                   ("%.6e" % m["rel_rms"])
                   if m["rel_rms"] is not None else "None",
                   "PASS" if m["pass"] else "FAIL"))
            del probe_vk_in, got
        except Exception as e:
            fft_rec["vulkan_probe"] = {
                "pass": False, "error": "%r" % (e,)}
            log("  FFT Vulkan probe raised: %r" % (e,))
    else:
        fft_rec["vulkan_probe"] = {
            "pass": False,
            "error": "torch Vulkan backend not "
                     "available: %s"
                     % tv["available_evidence"]}
    # In-job CPU baseline (judgment call J1).
    gin = torch.Generator(device="cpu")
    gin.manual_seed(MC_SEED + 1)
    x_cpu = torch.randn(FFT_BATCH, FFT_N,
                        generator=gin,
                        dtype=torch.float32)

    def fft_cpu():
        return torch.fft.irfft(
            torch.fft.rfft(x_cpu),
            n=FFT_N, dim=-1)

    for _ in range(1):
        fft_cpu()
    cpu_ms = time_cpu_ms(fft_cpu, FFT_CPU_REPS)
    lb = fft_rec["logical_bytes_per_roundtrip"]
    fft_rec["cpu_median_ms"] = cpu_ms
    fft_rec["cpu_roundtrips_per_s"] = 1000.0 / cpu_ms
    fft_rec["cpu_gbs"] = lb / (cpu_ms / 1000.0) / 1e9
    fft_rec["cpu_reps"] = FFT_CPU_REPS
    log("  FFT CPU baseline (in-job): %.3f ms "
        "(%.2f roundtrips/s, %.1f GB/s)"
        % (cpu_ms, fft_rec["cpu_roundtrips_per_s"],
           fft_rec["cpu_gbs"]))
    if vk_route_verified \
            and fft_rec["vulkan_probe"].get("pass"):
        x_vk = x_cpu.to("vulkan")

        def fft_vk():
            return torch.fft.irfft(
                torch.fft.rfft(x_vk),
                n=FFT_N, dim=-1)

        for _ in range(3):
            _ = fft_vk().cpu()
        vk_ms = time_vk_ms(fft_vk, FFT_VK_REPS)
        fft_rec["correctness"] = fft_rec["vulkan_probe"]
        fft_rec["timing_method"] = (
            "wall clock with .cpu() materialisation "
            "as sync (J6)")
        fft_rec["vulkan_median_ms"] = vk_ms
        fft_rec["vulkan_roundtrips_per_s"] = \
            1000.0 / vk_ms
        fft_rec["vulkan_ffts_per_s"] = \
            2.0 * FFT_BATCH * 1000.0 / vk_ms
        fft_rec["vulkan_gbs"] = \
            lb / (vk_ms / 1000.0) / 1e9
        fft_rec["vulkan_reps"] = FFT_VK_REPS
        fft_rec["verdict"] = leg_verdict(
            fft_rec["vulkan_roundtrips_per_s"],
            fft_rec["cpu_roundtrips_per_s"])
        log("  FFT Vulkan: %.3f ms (%.2f "
            "roundtrips/s, %.1f GB/s) -> %s"
            % (vk_ms,
               fft_rec["vulkan_roundtrips_per_s"],
               fft_rec["vulkan_gbs"],
               fft_rec["verdict"]))
        del x_vk
    elif vk_route_verified:
        fft_rec["correctness"] = fft_rec["vulkan_probe"]
        fft_rec["verdict"] = "correctness-failed"
        log("  FFT leg NOT timed (Vulkan correctness "
            "gate failed)")
    else:
        fft_rec["verdict"] = "not-run"
        fft_rec["reason"] = (
            "no Vulkan route verified with "
            "name-level device identity for the FFT "
            "leg: %s" % route_note)
        log("  FFT Vulkan leg: not-run -- %s"
            % fft_rec["reason"])
    del x_cpu
    state["fft"] = fft_rec
    state["per_leg_verdicts"]["fft"] = \
        fft_rec["verdict"]
    state["stack_comparison"]["fft"] = {
        "rocm_original_gpu_roundtrips_per_s":
            E5_ROCM["fft_gpu_roundtrips_per_s"],
        "vulkan_gpu_roundtrips_per_s":
            fft_rec.get("vulkan_roundtrips_per_s"),
        "note": "context only (dual-stack record); "
                "the Vulkan verdict above is computed "
                "from in-job numbers only"}
    save()
    progress(3, 7, "fft-leg-done")

    # ---------- stage 4: (b1) SAXPY, Vulkan arm --
    if deadline_hit():
        return walled("soft deadline hit before "
                      "the SAXPY leg")
    sax_rec = {"n": SAXPY_N, "a": SAXPY_A,
               "dtype": "float32",
               "op": "in-place y += a * x (add_ alpha)",
               "stack": "Vulkan (torch Vulkan route "
                        "if verified)",
               "bytes_per_element": 12,
               "flops_per_element": 2,
               "route_verified": vk_route_verified}
    g = torch.Generator(device="cpu")
    g.manual_seed(MC_SEED + 2)
    px64 = torch.randn(SAXPY_PROBE_N,
                       generator=g, dtype=torch.float64)
    py64 = torch.randn(SAXPY_PROBE_N,
                       generator=g, dtype=torch.float64)
    ref = py64 + SAXPY_A * px64
    if tv["available"]:
        try:
            y_vk = py64.to(torch.float32).to("vulkan")
            x_vk = px64.to(torch.float32).to("vulkan")
            y_vk.add_(x_vk, alpha=SAXPY_A)
            m = rulers(torch, y_vk,
                       ref.to(torch.float32))
            sax_rec["vulkan_probe"] = m
            sax_rec["vulkan_probe_device"] = str(
                y_vk.device)
            log("  SAXPY Vulkan probe (UNVERIFIED "
                "device %s): cosine=%s rel_rms=%s "
                "-> %s"
                % (y_vk.device,
                   ("%.9f" % m["cosine"])
                   if m["cosine"] is not None else "None",
                   ("%.6e" % m["rel_rms"])
                   if m["rel_rms"] is not None else "None",
                   "PASS" if m["pass"] else "FAIL"))
            del x_vk, y_vk
        except Exception as e:
            sax_rec["vulkan_probe"] = {
                "pass": False, "error": "%r" % (e,)}
            log("  SAXPY Vulkan probe raised: %r" % (e,))
    else:
        sax_rec["vulkan_probe"] = {
            "pass": False,
            "error": "torch Vulkan backend not "
                     "available: %s"
                     % tv["available_evidence"]}
    g = torch.Generator(device="cpu")
    g.manual_seed(MC_SEED + 3)
    x_cpu = torch.randn(SAXPY_N, generator=g,
                        dtype=torch.float32)
    y_cpu = torch.randn(SAXPY_N, generator=g,
                        dtype=torch.float32)

    def sax_cpu():
        y_cpu.add_(x_cpu, alpha=SAXPY_A)

    for _ in range(2):
        sax_cpu()
    cpu_ms = time_cpu_ms(sax_cpu, SAXPY_CPU_REPS)
    total_bytes = SAXPY_N * 12
    total_flops = SAXPY_N * 2
    sax_rec["cpu_median_ms"] = cpu_ms
    sax_rec["cpu_gbs"] = \
        total_bytes / (cpu_ms / 1000.0) / 1e9
    sax_rec["cpu_gflops"] = \
        total_flops / (cpu_ms / 1000.0) / 1e9
    sax_rec["cpu_reps"] = SAXPY_CPU_REPS
    log("  SAXPY CPU baseline (in-job): %.3f ms "
        "(%.1f GB/s, %.1f GFLOP/s)"
        % (cpu_ms, sax_rec["cpu_gbs"],
           sax_rec["cpu_gflops"]))
    if vk_route_verified \
            and sax_rec["vulkan_probe"].get("pass"):
        x_vk = x_cpu.to("vulkan")
        y_vk = y_cpu.to("vulkan")

        def sax_vk():
            y_vk.add_(x_vk, alpha=SAXPY_A)
            return y_vk

        for _ in range(3):
            _ = sax_vk().cpu()
        vk_ms = time_vk_ms(sax_vk, SAXPY_VK_REPS)
        sax_rec["correctness"] = sax_rec["vulkan_probe"]
        sax_rec["timing_method"] = (
            "wall clock with .cpu() materialisation "
            "as sync (J6)")
        sax_rec["vulkan_median_ms"] = vk_ms
        sax_rec["vulkan_gbs"] = \
            total_bytes / (vk_ms / 1000.0) / 1e9
        sax_rec["vulkan_gflops"] = \
            total_flops / (vk_ms / 1000.0) / 1e9
        sax_rec["vulkan_reps"] = SAXPY_VK_REPS
        sax_rec["verdict"] = leg_verdict(
            sax_rec["vulkan_gbs"], sax_rec["cpu_gbs"])
        log("  SAXPY Vulkan: %.3f ms (%.1f GB/s, "
            "%.1f GFLOP/s) -> %s"
            % (vk_ms, sax_rec["vulkan_gbs"],
               sax_rec["vulkan_gflops"],
               sax_rec["verdict"]))
        del x_vk, y_vk
    elif vk_route_verified:
        sax_rec["correctness"] = sax_rec["vulkan_probe"]
        sax_rec["verdict"] = "correctness-failed"
        log("  SAXPY leg NOT timed (Vulkan "
            "correctness gate failed)")
    else:
        sax_rec["verdict"] = "not-run"
        sax_rec["reason"] = (
            "no Vulkan route verified with "
            "name-level device identity for the "
            "SAXPY leg: %s" % route_note)
        log("  SAXPY Vulkan leg: not-run -- %s"
            % sax_rec["reason"])
    del x_cpu, y_cpu
    state["saxpy"] = sax_rec
    state["per_leg_verdicts"]["saxpy"] = \
        sax_rec["verdict"]
    state["stack_comparison"]["saxpy"] = {
        "rocm_original_gpu_gbs":
            E5_ROCM["saxpy_gpu_gbs"],
        "vulkan_gpu_gbs": sax_rec.get("vulkan_gbs"),
        "note": "context only (dual-stack record); "
                "the Vulkan verdict above is computed "
                "from in-job numbers only"}
    save()
    progress(4, 7, "saxpy-leg-done")

    # ---------- stage 5: (b2) Monte Carlo pi -----
    if deadline_hit():
        return walled("soft deadline hit before "
                      "the Monte Carlo leg")
    mc_rec = {"n": MC_N, "seed": MC_SEED,
              "abs_tol": MC_ABS_TOL,
              "stack": "Vulkan (torch Vulkan route "
                       "if verified)",
              "route_verified": vk_route_verified,
              "op": ("torch.rand points in the unit "
                     "square, count x^2 + y^2 <= 1, "
                     "estimate 4 * count / n; point "
                     "generation is inside the "
                     "timing on both sides")}
    p_hit = math.pi / 4.0
    mc_rec["sigma_theoretical"] = \
        4.0 * math.sqrt(p_hit * (1.0 - p_hit) / MC_N)

    def mc_run(target):
        # target: "cpu" or "vulkan". Chunked so peak
        # memory stays bounded; generation + compare
        # + sum are all timed by the caller.
        gen = torch.Generator(device=target)
        gen.manual_seed(MC_SEED)
        inside = 0
        done = 0
        while done < MC_N:
            cnt = min(MC_CHUNK, MC_N - done)
            x = torch.rand(cnt, generator=gen,
                           dtype=torch.float32,
                           device=target)
            y = torch.rand(cnt, generator=gen,
                           dtype=torch.float32,
                           device=target)
            inside += int(((x * x + y * y) <= 1.0
                           ).sum().item())
            done += cnt
        return 4.0 * inside / float(MC_N)

    # CPU baseline always runs in-job (J1).
    try:
        est_cpu = mc_run("cpu")
        err_cpu = abs(est_cpu - math.pi)
        t0 = time.perf_counter()
        est_cpu_t = mc_run("cpu")
        cpu_s = time.perf_counter() - t0
        mc_rec["cpu_estimate"] = est_cpu_t
        mc_rec["cpu_abs_err"] = abs(est_cpu_t - math.pi)
        mc_rec["cpu_check_estimate"] = est_cpu
        mc_rec["cpu_seconds"] = cpu_s
        mc_rec["cpu_samples_per_s"] = MC_N / cpu_s
        log("  MC pi CPU baseline (in-job): est "
            "%.6f (err %.6f), %.3f s (%.1f samples/s)"
            % (est_cpu_t, mc_rec["cpu_abs_err"],
               cpu_s, mc_rec["cpu_samples_per_s"]))
    except Exception as e:
        mc_rec["cpu_error"] = "%r" % (e,)
        log("  MC CPU baseline raised: %r" % (e,))
    if vk_route_verified:
        try:
            est_vk = mc_run("vulkan")
            err_vk = abs(est_vk - math.pi)
            t0 = time.perf_counter()
            est_vk_t = mc_run("vulkan")
            vk_s = time.perf_counter() - t0
            mc_rec["vulkan_estimate"] = est_vk_t
            mc_rec["vulkan_abs_err"] = \
                abs(est_vk_t - math.pi)
            mc_rec["vulkan_check_estimate"] = est_vk
            mc_rec["correctness"] = {
                "pass": bool(err_vk <= MC_ABS_TOL
                             and err_cpu <= MC_ABS_TOL),
                "vulkan_abs_err_first_run": err_vk,
                "cpu_abs_err_first_run": err_cpu,
                "tolerance": MC_ABS_TOL,
                "note": ("statistical gate stated in "
                         "the header: both estimates "
                         "must land within MC_ABS_TOL "
                         "of pi")}
            log("  MC pi Vulkan: est %.6f (err "
                "%.6f), tol %g, sigma %.6f -> %s"
                % (est_vk, err_vk, MC_ABS_TOL,
                   mc_rec["sigma_theoretical"],
                   "PASS" if mc_rec["correctness"]["pass"]
                   else "FAIL"))
            if not mc_rec["correctness"]["pass"]:
                mc_rec["verdict"] = "correctness-failed"
                mc_rec["vulkan_seconds_recorded"] = vk_s
                log("  MC leg timed values withheld: "
                    "the statistical gate failed")
            else:
                mc_rec["vulkan_seconds"] = vk_s
                mc_rec["vulkan_samples_per_s"] = \
                    MC_N / vk_s
                mc_rec["verdict"] = leg_verdict(
                    mc_rec["vulkan_samples_per_s"],
                    mc_rec["cpu_samples_per_s"])
                log("  MC pi Vulkan timing: %.3f s "
                    "(%.1f samples/s) -> %s"
                    % (vk_s,
                       mc_rec["vulkan_samples_per_s"],
                       mc_rec["verdict"]))
        except Exception as e:
            mc_rec["correctness"] = {
                "pass": False, "error": "%r" % (e,)}
            mc_rec["verdict"] = "correctness-failed"
            log("  MC Vulkan leg raised: %r" % (e,))
    else:
        # Op-support probe only (J2): a small,
        # untimed rand run on the UNVERIFIED Vulkan
        # device, recorded as evidence. Its estimate
        # is never credited to the 5700 XT and no
        # throughput is derived from it.
        if tv["available"]:
            try:
                gen = torch.Generator(device="vulkan")
                gen.manual_seed(MC_SEED)
                x = torch.rand(1000000, generator=gen,
                               dtype=torch.float32,
                               device="vulkan")
                y = torch.rand(1000000, generator=gen,
                               dtype=torch.float32,
                               device="vulkan")
                inside = int(((x * x + y * y) <= 1.0
                              ).sum().item())
                mc_rec["vulkan_probe"] = {
                    "ran": True,
                    "device": str(x.device),
                    "probe_estimate_unverified_device":
                        4.0 * inside / 1000000.0,
                    "note": ("op-support evidence on "
                             "an UNVERIFIED Vulkan "
                             "device only; NOT a "
                             "5700 XT measurement, no "
                             "timing taken")}
                log("  MC Vulkan probe (UNVERIFIED "
                    "device): rand+compare+sum ran")
                del x, y
            except Exception as e:
                mc_rec["vulkan_probe"] = {
                    "ran": False, "error": "%r" % (e,)}
                log("  MC Vulkan probe raised: %r" % (e,))
        else:
            mc_rec["vulkan_probe"] = {
                "ran": False,
                "error": "torch Vulkan backend not "
                         "available: %s"
                         % tv["available_evidence"]}
        mc_rec["verdict"] = "not-run"
        mc_rec["reason"] = (
            "no Vulkan route verified with "
            "name-level device identity for the "
            "Monte Carlo leg: %s" % route_note)
        log("  MC Vulkan leg: not-run -- %s"
            % mc_rec["reason"])
    state["monte_carlo"] = mc_rec
    state["per_leg_verdicts"]["monte_carlo"] = \
        mc_rec.get("verdict", "correctness-failed")
    state["stack_comparison"]["monte_carlo"] = {
        "rocm_original_gpu_samples_per_s":
            E5_ROCM["mc_gpu_samples_per_s"],
        "rocm_original_gpu_estimate":
            E5_ROCM["mc_gpu_estimate"],
        "vulkan_gpu_samples_per_s":
            mc_rec.get("vulkan_samples_per_s"),
        "note": "context only (dual-stack record); "
                "the Vulkan verdict above is computed "
                "from in-job numbers only"}
    save()
    progress(5, 7, "monte-carlo-leg-done")

    # ---------- stage 6: (c) hashing probe -------
    # Runs ONLY if a real Vulkan-callable SHA-256
    # route verified in stage 2. None does unless
    # the shader route verified AND a pre-validated
    # kernel is available; neither holds by
    # construction here, and the evidence is
    # recorded either way. hashlib is CPU-only and
    # is never timed as GPU work.
    searched = []
    searched.append(
        "torch Vulkan route verified in stage 2: %s "
        "(available=%s, identity verified=%s)"
        % (vk_route_verified, tv["available"],
           tv["identity_verified"]))
    searched.append(
        "shader route verified in stage 2: %s "
        "(compiler verified=%s, headers=%s, host "
        "runner absent)"
        % (routes["shader_route"]["verified"],
           routes["shader_route"]["compiler_verified"],
           routes["shader_route"]["headers_present"]))
    searched.append(
        "binary route exposes a sha surface: %s "
        "(llama-cli --help keyword sha256=%s)"
        % (routes["binary_route"]["exposes_leg_ops"],
           routes["binary_route"]["help_keywords"]
           .get("sha256")))
    searched.append(
        "no pre-validated Vulkan SHA-256 kernel or "
        "shader ships with this script; a compiler "
        "alone is not a callable hashing route")
    kat = hashlib.sha256(b"abc").hexdigest()
    kat_expected = ("ba7816bf8f01cfea414140de5dae"
                    "2223b00361a396177a9cb410ff"
                    "61f20015ad")
    hash_rec = {
        "searched": searched,
        "cpu_reference_kat": {
            "input": "abc",
            "hashlib_sha256": kat,
            "expected": kat_expected,
            "match": bool(kat == kat_expected),
            "note": ("CPU hashlib known-answer "
                     "check only; recorded as the "
                     "gate target for any future "
                     "Vulkan route, never as a GPU "
                     "measurement")},
        "vulkan_route_found": False,
        "verdict": "not-run",
        "reason": ("no Vulkan-callable SHA-256 "
                   "route verified in-job: the torch "
                   "Vulkan route carries no device "
                   "identity, the shader route has "
                   "no host runner (and per stage 2 "
                   "evidence its compiler/header "
                   "state is recorded above), and no "
                   "on-disk Vulkan binary exposes a "
                   "SHA-256 surface. Recorded not-run "
                   "with the search above as "
                   "evidence; no CPU hash is labeled "
                   "as GPU work.")}
    state["hashing"] = hash_rec
    state["per_leg_verdicts"]["hashing"] = "not-run"
    log("  hashing leg: not-run -- %s"
        % hash_rec["reason"])
    save()
    progress(6, 7, "hashing-leg-done")

    # ---------- stage 7: verdict -----------------
    pv = state["per_leg_verdicts"]
    parts = []
    f = state["fft"]
    if f.get("vulkan_roundtrips_per_s") is not None:
        parts.append(
            "FFT %s (Vulkan %.2f vs CPU %.2f "
            "roundtrips/s; ROCm original %.2f)"
            % (pv.get("fft"),
               f["vulkan_roundtrips_per_s"],
               f["cpu_roundtrips_per_s"],
               E5_ROCM["fft_gpu_roundtrips_per_s"]))
    else:
        parts.append(
            "FFT %s (CPU baseline in-job %.2f "
            "roundtrips/s; ROCm original GPU %.2f)"
            % (pv.get("fft"),
               f.get("cpu_roundtrips_per_s", 0.0),
               E5_ROCM["fft_gpu_roundtrips_per_s"]))
    s = state["saxpy"]
    if s.get("vulkan_gbs") is not None:
        parts.append(
            "SAXPY %s (Vulkan %.1f vs CPU %.1f GB/s; "
            "ROCm original %.1f)"
            % (pv.get("saxpy"), s["vulkan_gbs"],
               s["cpu_gbs"], E5_ROCM["saxpy_gpu_gbs"]))
    else:
        parts.append(
            "SAXPY %s (CPU baseline in-job %.1f "
            "GB/s; ROCm original GPU %.1f)"
            % (pv.get("saxpy"),
               s.get("cpu_gbs", 0.0),
               E5_ROCM["saxpy_gpu_gbs"]))
    mc = state["monte_carlo"]
    if mc.get("vulkan_samples_per_s") is not None:
        parts.append(
            "Monte Carlo pi %s (Vulkan %.1f vs CPU "
            "%.1f samples/s, Vulkan est %.6f; ROCm "
            "original %.1f)"
            % (pv.get("monte_carlo"),
               mc["vulkan_samples_per_s"],
               mc["cpu_samples_per_s"],
               mc["vulkan_estimate"],
               E5_ROCM["mc_gpu_samples_per_s"]))
    else:
        parts.append(
            "Monte Carlo pi %s (CPU baseline in-job "
            "%.1f samples/s; ROCm original GPU %.1f)"
            % (pv.get("monte_carlo"),
               mc.get("cpu_samples_per_s", 0.0),
               E5_ROCM["mc_gpu_samples_per_s"]))
    parts.append("SHA-256 not-run (no "
                 "Vulkan-callable route verified; "
                 "see hashing evidence)")
    state["verdict"] = (
        "Vulkan arm on RX 5700 XT (gfx1010), "
        "dual-stack companion to E5: "
        + "; ".join(parts))
    save()
    log("RESULT: %s" % state["verdict"])
    progress(7, 7, "verdict-done")
    return 0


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
    log("=== NON-GRAPHICS COMPUTE, VULKAN ARM: RX "
        "5700 XT (gfx1010) -- item E5b, off-label, "
        "dual-stack companion to E5 ===")
    log("  Question: do E5's three legs (FFT, "
        "SAXPY, Monte Carlo pi) have an honest "
        "Vulkan route on the same card? Each leg "
        "runs gated only if a Vulkan route verifies "
        "in-job with name-level device identity; "
        "otherwise the leg is recorded not-run with "
        "evidence. CPU baselines are re-measured "
        "in-job. Verdict bars are stated in the "
        "file header before any measurement.")
    progress(0, TOTAL_STAGES, "start")

    # ---- stage 1: LM Studio gate (fail-closed) ----
    lm_status, lm_detail = lm_loaded_models()
    if lm_status != "clear":
        verdict = ("walled: LM Studio gate: %s: %s"
                   % (lm_status, lm_detail))
        log("ABORT: %s" % verdict)
        emit_result({"item": "E5b",
                     "status": "aborted"
                     if lm_status == "loaded"
                     else "blocked",
                     "verdict": verdict,
                     "gpu_state_start":
                         "unavailable: run aborted at "
                         "the LM Studio gate before "
                         "GPU state sampling",
                     "gpu_state_end":
                         "unavailable: run aborted at "
                         "the LM Studio gate before "
                         "GPU state sampling"})
        return 0
    log("  LM Studio gate: clear (no model loaded)")
    progress(1, TOTAL_STAGES, "lm-gate-clear")

    # ---- stage 2: env header + GPU state start ----
    print_env_header()
    GPU_STATE_START = log_gpu_state("start")
    progress(2, TOTAL_STAGES, "env-header-done")

    venv_py = TEST_VENV / "Scripts" / "python.exe"
    if not venv_py.is_file():
        verdict = ("walled: gfx1010 test venv python "
                   "not found at %s -- nothing tested"
                   % venv_py)
        log("RESULT: %s" % verdict)
        gpu_end = log_gpu_state("end")
        emit_result({"item": "E5b", "status": "blocked",
                     "verdict": verdict,
                     "gpu_state_start": GPU_STATE_START,
                     "gpu_state_end": gpu_end})
        return 0

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    child_path = RUN_DIR / "non_graphics_compute_vulkan_child.py"
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    out_path = RUN_DIR / "non-graphics-compute-vulkan-results.json"
    log("run dir: %s" % RUN_DIR)
    log("+ %s %s" % (venv_py, child_path))
    progress(3, TOTAL_STAGES, "child-launching")
    rc = None
    child_out = ""
    timed_out = False
    try:
        p = subprocess.run(
            [str(venv_py), str(child_path),
             str(TEST_VENV), str(out_path),
             str(RUN_DIR)],
            capture_output=True,
            stdin=subprocess.DEVNULL,
            text=True, encoding="utf-8",
            errors="replace",
            timeout=CHILD_TIMEOUT_S)
        rc = p.returncode
        child_out = (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired as e:
        timed_out = True
        parts = []
        for chunk in (e.stdout, e.stderr):
            if chunk:
                parts.append(
                    chunk.decode("utf-8", "replace")
                    if isinstance(chunk, bytes)
                    else chunk)
        child_out = "".join(parts)
    if child_out:
        for ln in child_out.splitlines():
            log("  [child] %s" % ln)
    if timed_out:
        log("child timed out after %ds "
            "(subprocess.run timeout handling only)"
            % CHILD_TIMEOUT_S)
    else:
        log("child exit %s" % rc)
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
    if timed_out:
        verdict = ("walled: child timed out after "
                   "%d s; partial results (if any) "
                   "are in %s" % (CHILD_TIMEOUT_S,
                                  out_path))
        emit_result({"item": "E5b", "status": "blocked",
                     "verdict": verdict,
                     "job_id": RUN_DIR.name,
                     "date": time.strftime("%Y-%m-%d"),
                     "run_dir": str(RUN_DIR),
                     "results_file": str(out_path),
                     "gpu_state_start": GPU_STATE_START,
                     "gpu_state_end": gpu_end})
        progress(6, TOTAL_STAGES, "done")
        return 0
    if state:
        log("--- summary ---")
        if state.get("device"):
            log("device (HIP context): %s (index %s, "
                "arch %s)"
                % (state["device"].get("name"),
                   state["device"].get("index"),
                   state["device"].get("arch")))
        vr = state.get("vulkan_routes") or {}
        en = vr.get("enumeration") or {}
        log("  Vulkan enumeration names 5700 XT: %s "
            "(tool: %s)"
            % (en.get("names_5700_xt"),
               en.get("tool_used")))
        tv = vr.get("torch_vulkan") or {}
        log("  torch Vulkan: available=%s, identity "
            "verified=%s"
            % (tv.get("available"),
               tv.get("identity_verified")))
        f = state.get("fft") or {}
        if f.get("vulkan_gbs") is not None:
            log("  FFT: Vulkan %.1f GB/s (%.2f "
                "roundtrips/s), CPU %.1f GB/s "
                "(%.2f roundtrips/s) -> %s"
                % (f["vulkan_gbs"],
                   f["vulkan_roundtrips_per_s"],
                   f["cpu_gbs"],
                   f["cpu_roundtrips_per_s"],
                   f.get("verdict")))
        else:
            log("  FFT: %s (CPU baseline in-job: %s "
                "roundtrips/s)"
                % (f.get("verdict"),
                   f.get("cpu_roundtrips_per_s")))
        s = state.get("saxpy") or {}
        if s.get("vulkan_gbs") is not None:
            log("  SAXPY: Vulkan %.1f GB/s (%.1f "
                "GFLOP/s), CPU %.1f GB/s (%.1f "
                "GFLOP/s) -> %s"
                % (s["vulkan_gbs"],
                   s["vulkan_gflops"],
                   s["cpu_gbs"], s["cpu_gflops"],
                   s.get("verdict")))
        else:
            log("  SAXPY: %s (CPU baseline in-job: %s "
                "GB/s)"
                % (s.get("verdict"), s.get("cpu_gbs")))
        mc = state.get("monte_carlo") or {}
        if mc.get("vulkan_samples_per_s") is not None:
            log("  Monte Carlo pi: Vulkan %.1f "
                "samples/s (est %.6f), CPU %.1f "
                "samples/s (est %.6f) -> %s"
                % (mc["vulkan_samples_per_s"],
                   mc["vulkan_estimate"],
                   mc["cpu_samples_per_s"],
                   mc["cpu_estimate"],
                   mc.get("verdict")))
        else:
            log("  Monte Carlo pi: %s (CPU baseline "
                "in-job: %s samples/s)"
                % (mc.get("verdict"),
                   mc.get("cpu_samples_per_s")))
        h = state.get("hashing") or {}
        log("  SHA-256: %s (%s)"
            % (h.get("verdict"), h.get("reason")))
        if state.get("verdict"):
            log("verdict: %s" % state["verdict"])
        if state.get("fatal"):
            log("fatal: %s" % state["fatal"])
        log("results: %s" % out_path)
    verdict = (state or {}).get(
        "verdict",
        "walled: child produced no verdict "
        "(exit %s)" % rc)
    status = "done"
    if (state or {}).get("fatal"):
        status = "blocked"
    elif not (state or {}).get("verdict"):
        status = "failed"
    summary = {"item": "E5b", "status": status,
               "verdict": verdict,
               "per_leg_verdicts": (state or {}).get(
                   "per_leg_verdicts"),
               "stack_comparison": (state or {}).get(
                   "stack_comparison"),
               "job_id": RUN_DIR.name,
               "date": time.strftime("%Y-%m-%d"),
               "run_dir": str(RUN_DIR),
               "results_file": str(out_path),
               "gpu_state_start": GPU_STATE_START,
               "gpu_state_end": gpu_end,
               "ship": None,
               "catalog_entry": None,
               "catalog_candidate": None}
    if state:
        summary["device"] = state.get("device")
        summary["vulkan_routes"] = state.get(
            "vulkan_routes")
        summary["fft"] = state.get("fft")
        summary["saxpy"] = state.get("saxpy")
        summary["monte_carlo"] = state.get(
            "monte_carlo")
        summary["hashing"] = state.get("hashing")
    emit_result(summary)
    progress(6, TOTAL_STAGES, "done")
    log("=== NON-GRAPHICS COMPUTE VULKAN ARM DONE "
        "(status=%s) ===" % status)
    return 0 if rc == 0 else (rc or 0)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        try:
            emit_result({
                "item": "E5b", "status": "blocked",
                "verdict": ("walled: parent crashed "
                            "before completion; see "
                            "traceback above"),
                "gpu_state_start": GPU_STATE_START
                    or ("unavailable: parent crashed "
                        "before the start GPU "
                        "clock/power state could be "
                        "sampled"),
                "gpu_state_end":
                    "unavailable: parent crashed "
                    "before end-of-run GPU state "
                    "sampling"})
        except Exception:
            pass
        sys.exit(13)
