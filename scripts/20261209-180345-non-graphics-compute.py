# non-graphics-compute.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) rolling
# queue, OFF-LABEL item E5 -- NON-GRAPHICS COMPUTE
# the cards were never sold for, measured honestly.
#
# QUESTION: what is the 5700 XT actually good for
# outside graphics and outside LLM inference? This
# job measures three non-graphics, non-inference
# workload classes on the 5700 XT against the same
# work on CPU (same torch, CPU device), each leg
# gated on correctness BEFORE any timing, and each
# leg reported win or lose. The numbers are the
# deliverable.
#
# LEGS (constants stated here, before measuring):
#   (a) SIGNAL PROCESSING -- FFT throughput.
#       torch.fft.rfft followed by torch.fft.irfft
#       (a round trip) on 1D batches of
#       FFT_N = 1048576 points, FFT_BATCH = 8,
#       FP32. Correctness gate first, on a smaller
#       probe (65536 points, batch 2): the GPU
#       round-trip output is compared against a
#       CPU FP64 reference round trip under the
#       calibrated rulers below. Timing then
#       reports round trips per second, FFTs per
#       second (one round trip = FFT_BATCH rfft +
#       FFT_BATCH irfft), and GB/s, where logical
#       bytes per round trip are defined as
#       2 * FFT_BATCH * FFT_N * 4 (the FP32 input
#       read once by rfft and the FP32 output
#       written once by irfft; the complex spectrum
#       in between is internal and not counted).
#       GPU and CPU run the identical shape.
#   (b1) SCIENTIFIC KERNEL -- SAXPY stream.
#       In-place y += a * x over SAXPY_N =
#       16777216 FP32 elements (a = 2.5), via
#       torch add_ with alpha. Correctness gate
#       first, on a 1048576-element probe: GPU
#       result vs a CPU FP64 reference under the
#       calibrated rulers. Timing reports
#       GFLOP/s (2 flops per element) and GB/s
#       (12 bytes per element: x read, y read,
#       y written, 4 bytes each). GPU and CPU run
#       the identical size.
#   (b2) SCIENTIFIC SAMPLING -- Monte Carlo pi.
#       MC_N = 20000000 uniform points in the unit
#       square, generated and reduced on the device
#       under test (torch.rand + compare + sum);
#       the generation is part of the workload and
#       is inside the timing on both sides. Report
#       is samples per second (points per second).
#       Correctness is statistical, stated here in
#       advance: the estimate must land within
#       MC_ABS_TOL = 0.01 of pi. At MC_N the
#       standard error of the estimator is about
#       0.00037, so 0.01 is more than 25 standard
#       errors -- a miss means a broken generator
#       or reduction, not bad luck. The measured
#       standard error is reported alongside.
#   (c) HASHING probe -- SHA-256 throughput.
#       This leg runs ONLY if a real GPU-callable
#       SHA-256 route exists in the gfx1010 venv.
#       The child searches, and records the search
#       as evidence: torch attributes containing
#       sha or hash, importable hash modules, and
#       compiler presence. hashlib is a CPU stdlib
#       module: its presence is recorded as a CPU
#       route only and is NEVER timed or reported
#       as GPU work. A compiler by itself is not a
#       callable hashing route. If no GPU-callable
#       route is found, this leg is recorded
#       not-run with the searched evidence. No CPU
#       hash is ever labeled as GPU work, and no
#       throughput number is invented for it.
#
# THE CALIBRATED RULERS (from project precedent,
# set before measuring, never tuned after):
#     cosine >= 0.999 AND rel RMS <= 0.01
#   where rel RMS = sqrt(mean((gpu - ref)^2)) /
#   sqrt(mean(ref^2)), computed in float64, ref
#   being the CPU FP64 reference. The rulers apply
#   to legs (a) and (b1). Leg (b2) uses its stated
#   statistical tolerance instead. Leg (c), if it
#   ever runs, would be gated on a known-answer
#   test (SHA-256 of a known input matching
#   hashlib exactly) before any timing.
#
# PER-LEG VERDICTS (applied mechanically):
#   "GPU wins": GPU throughput > 1.05 x CPU.
#   "CPU wins": GPU throughput < CPU / 1.05.
#   "parity":   within that 5 percent band.
#   "not-run":  the leg had no honest route, with
#               the reason and evidence recorded.
#   "correctness-failed": the correctness gate
#               failed; the leg is NOT timed, and
#               no throughput is reported for it.
# OVERALL VERDICT: a plain summary naming each
# leg's verdict and its key numbers, or "walled"
# if the device gate fails, the child cannot
# complete, or the soft deadline is hit. There
# is no single pass/fail bar for the item: an
# honest CPU win on a leg is a finding, not a
# failure of the job.
#
# NO SHIP GATE AND NO CATALOG ENTRY: nothing is
# copied anywhere; ship and catalog keys are None
# in RESULT_JSON on every path.
#
# House rules (mirroring vram-cache-tier.py and
# canary-service.py): fail-closed LM Studio gate
# (clear ONLY on a well-formed HTTP 200, status
# exactly 200, from 127.0.0.1:1298 /api/v0/models
# listing no loaded model, OR a definitive
# connection-refused on that loopback port; a
# status of None or anything else is
# indeterminate and aborts); environment header
# (versions reported by the child from inside the
# gfx1010 venv, GPU name + arch); GPU clock/power
# sampled at start and end with explicit
# unavailable-with-reason strings on EVERY exit
# path including the LM abort and the parent
# crash handler (never a bare None); PROGRESS
# lines (label/done/total/value); RESULT_JSON on
# every exit path; children ONLY via
# subprocess.run (no other child-process
# mechanism anywhere in this file); stdlib-only
# parent; pure ASCII; timeouts under the 7200 s
# agent cap (parent child timeout 3600 s, child
# soft deadline 3000 s); writes confined to the
# job run folder; no downloads; LM Studio and
# Unsloth state is never touched (the gate only
# reads).
#
# Device gate: the child pins the RX 5700 XT BY
# NAME (name contains "5700 XT") AND arch
# (gcnArchName gfx1010 or gfx1010:<features>)
# through torch BEFORE any measurement, and fails
# closed otherwise. No other card is ever
# benchmarked; indexes are never assumed.
import errno
import hashlib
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
RUN_DIR = TEST_ROOT / ("run-non-graphics-compute-"
                       + time.strftime("%Y%m%d-%H%M%S"))

CANDIDATE_VENVS = [
    BASE / "venv-rocm10",
    TEST_VENV,
    BASE / "igpu-test" / "venv-igpu",
]


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=non-graphics-compute "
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
# Fail-closed gate, copied from vram-cache-tier.py
# / canary-service.py. Clear ONLY on a well-formed
# HTTP 200 (status exactly 200; a status of None
# is indeterminate) with no loaded model, or a
# definitive connection-refused on 127.0.0.1:1298.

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
        "gcnArchName (gfx1010) before any "
        "measurement and fails closed otherwise; "
        "indexes are never assumed.")
    log("  run dir (writable): %s" % RUN_DIR)
    log("  deliverables: NONE -- E5 ships nothing "
        "and writes no catalog entry; the numbers "
        "are the deliverable")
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
    every path (E5 has no ship gate and writes no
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
            "item": "E5",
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
# Stage 1 device gate -> stage 2 FFT (a) ->
# stage 3 SAXPY (b1) -> stage 4 Monte Carlo pi
# (b2) -> stage 5 hashing probe (c) -> verdict.
# Every leg is correctness-gated BEFORE timing.
# Results JSON is flushed after every stage so a
# hard crash still leaves earlier findings on
# disk. NOTE: embedded verbatim as CHILD_CODE by
# the parent; it must never contain a
# triple-single-quote sequence or a
# triple-double-quote sequence.

CHILD_CODE = r'''
# non_graphics_compute_child.py -- child of
# non-graphics-compute.py (item E5). Runs inside
# the gfx1010 venv.
import hashlib
import json
import math
import os
import shutil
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
FFT_GPU_REPS = 10
FFT_CPU_REPS = 3

SAXPY_N = 16777216
SAXPY_PROBE_N = 1048576
SAXPY_A = 2.5
SAXPY_GPU_REPS = 20
SAXPY_CPU_REPS = 5

MC_N = 20000000
MC_SEED = 20261209
MC_ABS_TOL = 0.01
MC_CHUNK = 5000000


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=non-graphics-compute "
          "done=%d total=%d value=%s"
          % (done, total, value), flush=True)


def deadline_hit():
    return time.time() - T0 > SOFT_DEADLINE_S


def median(vals):
    s = sorted(vals)
    return s[len(s) // 2]


def leg_verdict(gpu_rate, cpu_rate):
    if gpu_rate is None or cpu_rate is None \
            or cpu_rate <= 0:
        return "not-run"
    if gpu_rate > WIN_BAND * cpu_rate:
        return "GPU wins"
    if gpu_rate * WIN_BAND < cpu_rate:
        return "CPU wins"
    return "parity"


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
    log("non-graphics compute child env_dir=%s"
        % env_dir)
    log("run dir: %s" % run_dir)
    state = {"env_dir": env_dir,
             "run_dir": str(run_dir),
             "fft": {}, "saxpy": {},
             "monte_carlo": {}, "hashing": {},
             "per_leg_verdicts": {},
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

    # ---------- stage 1: torch + device gate ----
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
    dev = torch.device("cuda", dev_idx)
    torch.cuda.set_device(dev_idx)
    total_vram = int(torch.cuda.get_device_properties(
        dev_idx).total_memory)
    state["device"] = {"index": dev_idx,
                       "name": dev_name,
                       "arch": dev_arch,
                       "total_vram_bytes": total_vram}
    log("device gate PASS: pinned %s (index %d, "
        "arch %s, VRAM %.2f GiB) BEFORE any "
        "measurement"
        % (dev_name, dev_idx, dev_arch,
           total_vram / float(1024 ** 3)))
    save()
    progress(1, 6, "device-gate-pass")

    def sync():
        torch.cuda.synchronize(dev_idx)

    def time_gpu_ms(fn, reps):
        times = []
        for _ in range(reps):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            e.synchronize()
            times.append(float(s.elapsed_time(e)))
        return median(times)

    def time_cpu_ms(fn, reps):
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0)
                         * 1000.0)
        return median(times)

    # ---------- stage 2: (a) FFT ----------------
    # Correctness probe first: GPU rfft/irfft round
    # trip vs a CPU FP64 round trip, under the
    # rulers. Timing only if the probe passes.
    if deadline_hit():
        return walled("soft deadline hit before "
                      "the FFT leg")
    fft_rec = {"n": FFT_N, "batch": FFT_BATCH,
               "dtype": "float32",
               "op": "rfft then irfft round trip",
               "logical_bytes_per_roundtrip":
                   2 * FFT_BATCH * FFT_N * 4}
    try:
        g = torch.Generator(device="cpu")
        g.manual_seed(MC_SEED)
        probe_cpu = torch.randn(
            FFT_PROBE_BATCH, FFT_PROBE_N,
            generator=g, dtype=torch.float64)
        ref = torch.fft.irfft(
            torch.fft.rfft(probe_cpu),
            n=FFT_PROBE_N, dim=-1)
        probe_gpu_in = probe_cpu.to(
            torch.float32).to(dev)
        got = torch.fft.irfft(
            torch.fft.rfft(probe_gpu_in),
            n=FFT_PROBE_N, dim=-1)
        sync()
        m = rulers(torch, got,
                   ref.to(torch.float32))
        fft_rec["correctness"] = m
        log("  FFT probe: cosine=%s rel_rms=%s -> %s"
            % (("%.9f" % m["cosine"])
               if m["cosine"] is not None else "None",
               ("%.6e" % m["rel_rms"])
               if m["rel_rms"] is not None else "None",
               "PASS" if m["pass"] else "FAIL"))
        del probe_gpu_in, got
        sync()
    except Exception as e:
        fft_rec["correctness"] = {
            "pass": False, "error": "%r" % (e,)}
        log("  FFT probe raised: %r" % (e,))
    if not fft_rec["correctness"].get("pass"):
        fft_rec["verdict"] = "correctness-failed"
        state["fft"] = fft_rec
        state["per_leg_verdicts"]["fft"] = \
            "correctness-failed"
        save()
        log("  FFT leg NOT timed (correctness gate "
            "failed)")
    else:
        gin = torch.Generator(device="cpu")
        gin.manual_seed(MC_SEED + 1)
        x_cpu = torch.randn(FFT_BATCH, FFT_N,
                            generator=gin,
                            dtype=torch.float32)
        x_gpu = x_cpu.to(dev)

        def fft_gpu():
            return torch.fft.irfft(
                torch.fft.rfft(x_gpu),
                n=FFT_N, dim=-1)

        def fft_cpu():
            return torch.fft.irfft(
                torch.fft.rfft(x_cpu),
                n=FFT_N, dim=-1)

        for _ in range(3):
            fft_gpu()
        sync()
        gpu_ms = time_gpu_ms(fft_gpu, FFT_GPU_REPS)
        for _ in range(1):
            fft_cpu()
        cpu_ms = time_cpu_ms(fft_cpu, FFT_CPU_REPS)
        lb = fft_rec["logical_bytes_per_roundtrip"]
        fft_rec["gpu_median_ms"] = gpu_ms
        fft_rec["cpu_median_ms"] = cpu_ms
        fft_rec["gpu_roundtrips_per_s"] = \
            1000.0 / gpu_ms
        fft_rec["cpu_roundtrips_per_s"] = \
            1000.0 / cpu_ms
        fft_rec["gpu_ffts_per_s"] = \
            2.0 * FFT_BATCH * 1000.0 / gpu_ms
        fft_rec["cpu_ffts_per_s"] = \
            2.0 * FFT_BATCH * 1000.0 / cpu_ms
        fft_rec["gpu_gbs"] = lb / (gpu_ms / 1000.0) / 1e9
        fft_rec["cpu_gbs"] = lb / (cpu_ms / 1000.0) / 1e9
        fft_rec["gpu_reps"] = FFT_GPU_REPS
        fft_rec["cpu_reps"] = FFT_CPU_REPS
        fft_rec["verdict"] = leg_verdict(
            fft_rec["gpu_roundtrips_per_s"],
            fft_rec["cpu_roundtrips_per_s"])
        state["fft"] = fft_rec
        state["per_leg_verdicts"]["fft"] = \
            fft_rec["verdict"]
        log("  FFT %d x %d: GPU %.3f ms (%.2f "
            "roundtrips/s, %.1f GB/s), CPU %.3f ms "
            "(%.2f roundtrips/s, %.1f GB/s) -> %s"
            % (FFT_BATCH, FFT_N, gpu_ms,
               fft_rec["gpu_roundtrips_per_s"],
               fft_rec["gpu_gbs"], cpu_ms,
               fft_rec["cpu_roundtrips_per_s"],
               fft_rec["cpu_gbs"],
               fft_rec["verdict"]))
        del x_gpu, x_cpu
        sync()
        save()
    progress(2, 6, "fft-leg-done")

    # ---------- stage 3: (b1) SAXPY -------------
    if deadline_hit():
        return walled("soft deadline hit before "
                      "the SAXPY leg")
    sax_rec = {"n": SAXPY_N, "a": SAXPY_A,
               "dtype": "float32",
               "op": "in-place y += a * x (add_ alpha)",
               "bytes_per_element": 12,
               "flops_per_element": 2}
    try:
        g = torch.Generator(device="cpu")
        g.manual_seed(MC_SEED + 2)
        px64 = torch.randn(SAXPY_PROBE_N,
                           generator=g,
                           dtype=torch.float64)
        py64 = torch.randn(SAXPY_PROBE_N,
                           generator=g,
                           dtype=torch.float64)
        ref = py64 + SAXPY_A * px64
        y_gpu = py64.to(torch.float32).to(dev)
        x_gpu = px64.to(torch.float32).to(dev)
        y_gpu.add_(x_gpu, alpha=SAXPY_A)
        sync()
        m = rulers(torch, y_gpu, ref.to(torch.float32))
        sax_rec["correctness"] = m
        log("  SAXPY probe: cosine=%s rel_rms=%s "
            "-> %s"
            % (("%.9f" % m["cosine"])
               if m["cosine"] is not None else "None",
               ("%.6e" % m["rel_rms"])
               if m["rel_rms"] is not None else "None",
               "PASS" if m["pass"] else "FAIL"))
        del x_gpu, y_gpu
        sync()
    except Exception as e:
        sax_rec["correctness"] = {
            "pass": False, "error": "%r" % (e,)}
        log("  SAXPY probe raised: %r" % (e,))
    if not sax_rec["correctness"].get("pass"):
        sax_rec["verdict"] = "correctness-failed"
        state["saxpy"] = sax_rec
        state["per_leg_verdicts"]["saxpy"] = \
            "correctness-failed"
        save()
        log("  SAXPY leg NOT timed (correctness "
            "gate failed)")
    else:
        g = torch.Generator(device="cpu")
        g.manual_seed(MC_SEED + 3)
        x_cpu = torch.randn(SAXPY_N, generator=g,
                            dtype=torch.float32)
        y_cpu = torch.randn(SAXPY_N, generator=g,
                            dtype=torch.float32)
        x_gpu = x_cpu.to(dev)
        y_gpu = y_cpu.to(dev)
        sync()

        def sax_gpu():
            y_gpu.add_(x_gpu, alpha=SAXPY_A)

        def sax_cpu():
            y_cpu.add_(x_cpu, alpha=SAXPY_A)

        for _ in range(3):
            sax_gpu()
        sync()
        gpu_ms = time_gpu_ms(sax_gpu, SAXPY_GPU_REPS)
        for _ in range(2):
            sax_cpu()
        cpu_ms = time_cpu_ms(sax_cpu, SAXPY_CPU_REPS)
        total_bytes = SAXPY_N * 12
        total_flops = SAXPY_N * 2
        sax_rec["gpu_median_ms"] = gpu_ms
        sax_rec["cpu_median_ms"] = cpu_ms
        sax_rec["gpu_gbs"] = \
            total_bytes / (gpu_ms / 1000.0) / 1e9
        sax_rec["cpu_gbs"] = \
            total_bytes / (cpu_ms / 1000.0) / 1e9
        sax_rec["gpu_gflops"] = \
            total_flops / (gpu_ms / 1000.0) / 1e9
        sax_rec["cpu_gflops"] = \
            total_flops / (cpu_ms / 1000.0) / 1e9
        sax_rec["gpu_reps"] = SAXPY_GPU_REPS
        sax_rec["cpu_reps"] = SAXPY_CPU_REPS
        sax_rec["verdict"] = leg_verdict(
            sax_rec["gpu_gbs"], sax_rec["cpu_gbs"])
        state["saxpy"] = sax_rec
        state["per_leg_verdicts"]["saxpy"] = \
            sax_rec["verdict"]
        log("  SAXPY %d elements: GPU %.3f ms "
            "(%.1f GB/s, %.1f GFLOP/s), CPU %.3f "
            "ms (%.1f GB/s, %.1f GFLOP/s) -> %s"
            % (SAXPY_N, gpu_ms, sax_rec["gpu_gbs"],
               sax_rec["gpu_gflops"], cpu_ms,
               sax_rec["cpu_gbs"],
               sax_rec["cpu_gflops"],
               sax_rec["verdict"]))
        del x_gpu, y_gpu, x_cpu, y_cpu
        sync()
        save()
    progress(3, 6, "saxpy-leg-done")

    # ---------- stage 4: (b2) Monte Carlo pi ----
    if deadline_hit():
        return walled("soft deadline hit before "
                      "the Monte Carlo leg")
    mc_rec = {"n": MC_N, "seed": MC_SEED,
              "abs_tol": MC_ABS_TOL,
              "op": ("torch.rand points in the unit "
                     "square, count x^2 + y^2 <= 1, "
                     "estimate 4 * count / n; point "
                     "generation is inside the "
                     "timing on both sides")}
    # Theoretical standard error of the estimator:
    # p = pi/4, est = 4 * Binomial(n, p) / n, so
    # sigma = 4 * sqrt(p * (1 - p) / n).
    p_hit = math.pi / 4.0
    mc_rec["sigma_theoretical"] = \
        4.0 * math.sqrt(p_hit * (1.0 - p_hit) / MC_N)

    def mc_run(on_gpu):
        # Chunked so peak memory stays bounded;
        # generation + compare + sum are all timed
        # by the caller.
        gen = torch.Generator(
            device=dev if on_gpu else "cpu")
        gen.manual_seed(MC_SEED)
        inside = 0
        done = 0
        while done < MC_N:
            cnt = min(MC_CHUNK, MC_N - done)
            if on_gpu:
                x = torch.rand(cnt, generator=gen,
                               dtype=torch.float32,
                               device=dev)
                y = torch.rand(cnt, generator=gen,
                               dtype=torch.float32,
                               device=dev)
            else:
                x = torch.rand(cnt, generator=gen,
                               dtype=torch.float32)
                y = torch.rand(cnt, generator=gen,
                               dtype=torch.float32)
            inside += int(((x * x + y * y) <= 1.0
                           ).sum().item())
            done += cnt
        if on_gpu:
            sync()
        return 4.0 * inside / float(MC_N)

    try:
        est_gpu = mc_run(True)
        err_gpu = abs(est_gpu - math.pi)
        t0 = time.perf_counter()
        est_gpu_t = mc_run(True)
        gpu_s = time.perf_counter() - t0
        est_cpu = mc_run(False)
        err_cpu = abs(est_cpu - math.pi)
        t0 = time.perf_counter()
        est_cpu_t = mc_run(False)
        cpu_s = time.perf_counter() - t0
        mc_rec["gpu_estimate"] = est_gpu_t
        mc_rec["cpu_estimate"] = est_cpu_t
        mc_rec["gpu_abs_err"] = abs(est_gpu_t - math.pi)
        mc_rec["cpu_abs_err"] = abs(est_cpu_t - math.pi)
        mc_rec["gpu_check_estimate"] = est_gpu
        mc_rec["cpu_check_estimate"] = est_cpu
        mc_rec["correctness"] = {
            "pass": bool(err_gpu <= MC_ABS_TOL
                         and err_cpu <= MC_ABS_TOL),
            "gpu_abs_err_first_run": err_gpu,
            "cpu_abs_err_first_run": err_cpu,
            "tolerance": MC_ABS_TOL,
            "note": ("statistical gate stated in "
                     "the header: both estimates "
                     "must land within MC_ABS_TOL "
                     "of pi")}
        log("  MC pi: GPU est %.6f (err %.6f), "
            "CPU est %.6f (err %.6f), tol %g, "
            "sigma %.6f -> %s"
            % (est_gpu, err_gpu, est_cpu, err_cpu,
               MC_ABS_TOL,
               mc_rec["sigma_theoretical"],
               "PASS" if mc_rec["correctness"]["pass"]
               else "FAIL"))
        if not mc_rec["correctness"]["pass"]:
            mc_rec["verdict"] = "correctness-failed"
            log("  MC leg timed values withheld: "
                "the statistical gate failed, so "
                "the timed runs are recorded for "
                "evidence but no verdict is drawn "
                "from them")
            mc_rec["gpu_seconds_recorded"] = gpu_s
            mc_rec["cpu_seconds_recorded"] = cpu_s
        else:
            mc_rec["gpu_seconds"] = gpu_s
            mc_rec["cpu_seconds"] = cpu_s
            mc_rec["gpu_samples_per_s"] = MC_N / gpu_s
            mc_rec["cpu_samples_per_s"] = MC_N / cpu_s
            mc_rec["verdict"] = leg_verdict(
                mc_rec["gpu_samples_per_s"],
                mc_rec["cpu_samples_per_s"])
            log("  MC pi timing: GPU %.3f s (%.1f "
                "samples/s), CPU %.3f s (%.1f "
                "samples/s) -> %s"
                % (gpu_s,
                   mc_rec["gpu_samples_per_s"],
                   cpu_s,
                   mc_rec["cpu_samples_per_s"],
                   mc_rec["verdict"]))
    except Exception as e:
        mc_rec["correctness"] = {
            "pass": False, "error": "%r" % (e,)}
        mc_rec["verdict"] = "correctness-failed"
        log("  MC leg raised: %r" % (e,))
    state["monte_carlo"] = mc_rec
    state["per_leg_verdicts"]["monte_carlo"] = \
        mc_rec.get("verdict", "correctness-failed")
    save()
    progress(4, 6, "monte-carlo-leg-done")

    # ---------- stage 5: (c) hashing probe ------
    # Search for a real GPU-callable SHA-256 route.
    # Evidence is recorded either way. hashlib is
    # CPU-only and is never timed as GPU work.
    searched = []
    torch_hits = []
    for name in dir(torch):
        low = name.lower()
        if "sha" in low or "hash" in low:
            torch_hits.append(name)
    searched.append(
        "torch attributes containing sha/hash: %s"
        % (torch_hits if torch_hits else "none"))
    for mod_name in ("hashlib",):
        try:
            mod = __import__(mod_name)
            has = hasattr(mod, "sha256")
            searched.append(
                "%s importable, sha256 present=%s -- "
                "CPU stdlib module, not a GPU route"
                % (mod_name, has))
        except Exception as e:
            searched.append(
                "%s not importable: %r" % (mod_name, e))
    for sub in ("", ".fft", ".special"):
        try:
            mod = getattr(torch, sub[1:]) if sub \
                else torch
            hits = [n for n in dir(mod)
                    if "sha" in n.lower()]
            searched.append(
                "torch%s attributes containing sha: %s"
                % (sub, hits if hits else "none"))
        except Exception as e:
            searched.append(
                "torch%s probe raised: %r" % (sub, e))
    hipcc = shutil.which("hipcc")
    searched.append(
        "hipcc on PATH: %s (a compiler alone is "
        "not a callable hashing route; no "
        "pre-validated GPU SHA-256 kernel ships "
        "with this script)"
        % (hipcc if hipcc else "not found"))
    # Known-answer sanity of the CPU reference
    # itself, recorded so a future GPU route has
    # its gate target on file. This is a CPU
    # correctness check only; it is NOT timed and
    # NOT a GPU measurement.
    kat = hashlib.sha256(b"abc").hexdigest()
    kat_expected = ("ba7816bf8f01cfea414140de5dae"
                    "2223b00361a396177a9cb410ff"
                    "61f20015ad")
    hash_rec = {
        "searched": searched,
        "torch_sha_or_hash_attributes": torch_hits,
        "cpu_reference_kat": {
            "input": "abc",
            "hashlib_sha256": kat,
            "expected": kat_expected,
            "match": bool(kat == kat_expected),
            "note": ("CPU hashlib known-answer "
                     "check only; recorded as the "
                     "gate target for any future "
                     "GPU route, never as a GPU "
                     "measurement")},
        "gpu_route_found": False,
        "verdict": "not-run",
        "reason": ("no GPU-callable SHA-256 route "
                   "exists in the gfx1010 venv: "
                   "torch exposes no sha/hash "
                   "callable, hashlib is CPU-only, "
                   "and no pre-validated GPU SHA-256 "
                   "kernel is available to this "
                   "script. The leg is recorded "
                   "not-run with the search above "
                   "as evidence; no CPU hash is "
                   "labeled as GPU work.")}
    state["hashing"] = hash_rec
    state["per_leg_verdicts"]["hashing"] = "not-run"
    log("  hashing leg: not-run -- %s"
        % hash_rec["reason"])
    save()
    progress(5, 6, "hashing-leg-done")

    # ---------- verdict --------------------------
    pv = state["per_leg_verdicts"]
    parts = []
    f = state["fft"]
    if f.get("gpu_roundtrips_per_s") is not None:
        parts.append(
            "FFT %s (GPU %.2f vs CPU %.2f "
            "roundtrips/s)"
            % (pv.get("fft"),
               f["gpu_roundtrips_per_s"],
               f["cpu_roundtrips_per_s"]))
    else:
        parts.append("FFT %s" % pv.get("fft"))
    s = state["saxpy"]
    if s.get("gpu_gbs") is not None:
        parts.append(
            "SAXPY %s (GPU %.1f vs CPU %.1f GB/s)"
            % (pv.get("saxpy"), s["gpu_gbs"],
               s["cpu_gbs"]))
    else:
        parts.append("SAXPY %s" % pv.get("saxpy"))
    mc = state["monte_carlo"]
    if mc.get("gpu_samples_per_s") is not None:
        parts.append(
            "Monte Carlo pi %s (GPU %.1f vs CPU "
            "%.1f samples/s, GPU est %.6f)"
            % (pv.get("monte_carlo"),
               mc["gpu_samples_per_s"],
               mc["cpu_samples_per_s"],
               mc["gpu_estimate"]))
    else:
        parts.append(
            "Monte Carlo pi %s"
            % pv.get("monte_carlo"))
    parts.append("SHA-256 not-run (no GPU-callable "
                 "route in the venv; see hashing "
                 "evidence)")
    state["verdict"] = (
        "measured on RX 5700 XT (gfx1010): "
        + "; ".join(parts))
    save()
    log("RESULT: %s" % state["verdict"])
    progress(6, 6, "verdict-done")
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
    log("=== NON-GRAPHICS COMPUTE: RX 5700 XT "
        "(gfx1010) -- item E5, off-label ===")
    log("  Question: what is the 5700 XT good for "
        "outside graphics and LLM inference? FFT, "
        "SAXPY, and Monte Carlo pi are measured "
        "against CPU with correctness gates first; "
        "the SHA-256 leg runs only if a real "
        "GPU-callable route exists. Verdict bars "
        "are stated in the file header before any "
        "measurement.")
    progress(0, TOTAL_STAGES, "start")

    # ---- stage 1: LM Studio gate (fail-closed) ----
    lm_status, lm_detail = lm_loaded_models()
    if lm_status != "clear":
        verdict = ("walled: LM Studio gate: %s: %s"
                   % (lm_status, lm_detail))
        log("ABORT: %s" % verdict)
        emit_result({"item": "E5",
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
        emit_result({"item": "E5", "status": "blocked",
                     "verdict": verdict,
                     "gpu_state_start": GPU_STATE_START,
                     "gpu_state_end": gpu_end})
        return 0

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    child_path = RUN_DIR / "non_graphics_compute_child.py"
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    out_path = RUN_DIR / "non-graphics-compute-results.json"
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
        emit_result({"item": "E5", "status": "blocked",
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
            log("device: %s (index %s, arch %s)"
                % (state["device"].get("name"),
                   state["device"].get("index"),
                   state["device"].get("arch")))
        f = state.get("fft") or {}
        if f.get("gpu_gbs") is not None:
            log("  FFT: GPU %.1f GB/s (%.2f "
                "roundtrips/s), CPU %.1f GB/s "
                "(%.2f roundtrips/s) -> %s"
                % (f["gpu_gbs"],
                   f["gpu_roundtrips_per_s"],
                   f["cpu_gbs"],
                   f["cpu_roundtrips_per_s"],
                   f.get("verdict")))
        else:
            log("  FFT: %s" % f.get("verdict"))
        s = state.get("saxpy") or {}
        if s.get("gpu_gbs") is not None:
            log("  SAXPY: GPU %.1f GB/s (%.1f "
                "GFLOP/s), CPU %.1f GB/s (%.1f "
                "GFLOP/s) -> %s"
                % (s["gpu_gbs"], s["gpu_gflops"],
                   s["cpu_gbs"], s["cpu_gflops"],
                   s.get("verdict")))
        else:
            log("  SAXPY: %s" % s.get("verdict"))
        mc = state.get("monte_carlo") or {}
        if mc.get("gpu_samples_per_s") is not None:
            log("  Monte Carlo pi: GPU %.1f "
                "samples/s (est %.6f), CPU %.1f "
                "samples/s (est %.6f) -> %s"
                % (mc["gpu_samples_per_s"],
                   mc["gpu_estimate"],
                   mc["cpu_samples_per_s"],
                   mc["cpu_estimate"],
                   mc.get("verdict")))
        else:
            log("  Monte Carlo pi: %s"
                % mc.get("verdict"))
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
    summary = {"item": "E5", "status": status,
               "verdict": verdict,
               "per_leg_verdicts": (state or {}).get(
                   "per_leg_verdicts"),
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
        summary["fft"] = state.get("fft")
        summary["saxpy"] = state.get("saxpy")
        summary["monte_carlo"] = state.get(
            "monte_carlo")
        summary["hashing"] = state.get("hashing")
    emit_result(summary)
    progress(6, TOTAL_STAGES, "done")
    log("=== NON-GRAPHICS COMPUTE DONE "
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
                "item": "E5", "status": "blocked",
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
