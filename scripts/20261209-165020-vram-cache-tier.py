# vram-cache-tier.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) rolling
# queue, OFF-LABEL item E2 -- the 5700 XT's 8 GB
# GDDR6 as a VRAM-RESIDENT CACHE TIER.
#
# QUESTION: can data parked in the 5700 XT's VRAM
# be re-used fast enough, end to end, to beat both
# (i) re-staging it from host RAM on every use and
# (ii) just working on it in CPU system RAM? If
# yes, the card earns a second life as a cache /
# scratch tier for workloads whose hot set fits in
# 8 GB, even where its compute is not the point.
#
# MEASUREMENTS (all in this one job, honest
# accounting -- the three routes are timed and
# reported SEPARATELY, never blended):
#   (a) VRAM-resident bandwidth: copy and add over
#       large blocks already resident on the 5700
#       XT, reported in GB/s. No host transfer is
#       inside these timings.
#   (b) Staged transfer cost: host->device fill
#       and device->host evict for the SAME block
#       sizes, reported separately in ms and GB/s.
#       These numbers are never folded into the
#       resident numbers of (a).
#   (c) CPU system-RAM baseline: the same copy /
#       add block operations on CPU tensors.
#   (d) End-to-end cache workload: a 512 MiB
#       dataset (8 blocks x 64 MiB, stated here in
#       advance, well under the card's 8 GB) is
#       re-used for 20 full passes of an element-
#       wise add over every block. Three routes:
#       CACHED (fill once, all 20 passes served
#       from VRAM, fill cost included in the
#       route's total), UNCACHED (every block of
#       every pass is staged host->device, used
#       once, evicted device->host), and CPU
#       (all passes in system RAM). Hit pattern,
#       wall time, and effective throughput
#       (logical bytes processed / wall time) are
#       reported per route.
#
# VERDICT BARS -- DEFINED HERE, BEFORE ANY
# MEASUREMENT, and applied mechanically by the
# child:
#   "cache tier wins end-to-end": the CACHED
#     route's effective throughput beats BOTH
#     the UNCACHED route's and the CPU route's
#     effective throughput on workload (d).
#   "VRAM fast but transfer-bound": the workload
#     completes and resident bandwidth (a) exceeds
#     the staged transfer bandwidth (b), but the
#     CACHED route does NOT beat both other
#     routes end to end -- the resident speed is
#     real, the transfer/staging path eats it.
#   "walled": the 5700 XT device gate fails, or
#     any of (a)-(d) cannot complete, or a
#     correctness check fails (staged round-trip
#     not bit-exact, or a cached block's computed
#     values are wrong), or the soft deadline is
#     hit -- with the evidence recorded.
#
# NO SHIP GATE AND NO CATALOG ENTRY: nothing is
# copied anywhere; ship and catalog keys are
# None in RESULT_JSON on every path. The numbers
# are the deliverable.
#
# House rules (mirroring upscale-coprocessor.py
# and int8-weight-path.py): fail-closed LM Studio
# gate (clear ONLY on a well-formed HTTP 200 from
# 127.0.0.1:1298 /api/v0/models listing no loaded
# model, OR a definitive connection-refused on
# that loopback port; anything else is
# indeterminate and aborts); environment header
# (ROCm/torch versions reported by the child from
# inside the gfx1010 venv, GPU name + arch);
# GPU clock/power sampled at start + end with
# explicit unavailable-with-reason strings (never
# a bare None); PROGRESS lines (label/done/total/
# value); RESULT_JSON on every exit path;
# children ONLY via subprocess.run (no Popen, no
# process killing); stdlib-only parent; pure
# ASCII; timeouts under the 7200 s agent cap
# (parent child timeout 5400 s, child soft
# deadline 4800 s); writes confined to the job
# run folder; no downloads; LM Studio / Unsloth
# state is never touched (the gate only reads).
#
# Device gate: the child pins the RX 5700 XT BY
# NAME (name contains "5700 XT") AND arch
# (gcnArchName gfx1010 or gfx1010:<features>)
# through torch BEFORE any measurement, and fails
# closed otherwise. No other card is ever
# benchmarked; indexes are never assumed.
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

LM_BASE = "http://127.0.0.1:1298"
TOTAL_STAGES = 6
CHILD_TIMEOUT_S = 5400
START = time.time()
GPU_STATE_START = ("unavailable: parent crashed / "
                   "not yet sampled")

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
TEST_ROOT = BASE / "gfx1010-test"
TEST_VENV = TEST_ROOT / "venv-gfx1010"
RUN_DIR = TEST_ROOT / ("run-vram-cache-tier-" + time.strftime("%Y%m%d-%H%M%S"))

CANDIDATE_VENVS = [
    BASE / "venv-rocm10",
    TEST_VENV,
    BASE / "igpu-test" / "venv-igpu",
]


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=vram-cache-tier done=%d "
          "total=%d value=%s" % (done, total, value),
          flush=True)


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
# Copied from upscale-coprocessor.py, which carries
# the fixed fail-closed version.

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
    log("  deliverables: NONE -- E2 ships nothing "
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
    every path (E2 has no ship gate and writes no
    catalog entry)."""
    summary.setdefault("ship", None)
    summary.setdefault("catalog_entry", None)
    summary.setdefault("catalog_candidate", None)
    if "gpu_state_start" in summary \
            and not summary["gpu_state_start"]:
        summary["gpu_state_start"] = (
            "unavailable: parent crashed before the "
            "start GPU clock/power state could be "
            "sampled")
    if "gpu_state_end" in summary \
            and not summary["gpu_state_end"]:
        summary["gpu_state_end"] = (
            "unavailable: parent crashed before the "
            "end GPU clock/power state could be "
            "sampled")
    try:
        log("RESULT_JSON " + json.dumps(summary))
        return
    except Exception as e:
        log("  emit_result: full summary failed to "
            "serialise: %r" % (e,))
    try:
        log("RESULT_JSON " + json.dumps({
            "item": "E2",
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
# Stage 1 device gate -> stage 2 resident
# bandwidth (a) -> stage 3 staged transfers (b)
# -> stage 4 CPU baseline (c) -> stage 5 cache
# workload (d) -> verdict. Results JSON is
# flushed after every stage so a hard crash
# still leaves the earlier findings on disk.
# NOTE: embedded verbatim as CHILD_CODE by the
# parent; it must never contain a triple-single-
# quote sequence or a triple-double-quote
# sequence.

CHILD_CODE = r'''
# vram_cache_tier_child.py -- child of
# vram-cache-tier.py (item E2). Runs inside the
# gfx1010 venv.
import json
import os
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SOFT_DEADLINE_S = 4800
T0 = time.time()

MIB = 1024 * 1024
# (a)/(b)/(c) block sizes, FP32. 16 MiB is far
# beyond any cache on the path; 256 MiB streams
# long enough that launch overhead is noise.
BLOCK_BYTES = [16 * MIB, 64 * MIB, 256 * MIB]
# (d) cache workload, stated in the parent
# header BEFORE any run: 8 blocks x 64 MiB =
# 512 MiB total, well under the 8 GB card;
# 20 full re-use passes.
CACHE_BLOCKS = 8
CACHE_BLOCK_BYTES = 64 * MIB
CACHE_PASSES = 20
WARMUP = 3


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=vram-cache-tier "
          "done=%d total=%d value=%s"
          % (done, total, value), flush=True)


def deadline_hit():
    return time.time() - T0 > SOFT_DEADLINE_S


def median(vals):
    s = sorted(vals)
    return s[len(s) // 2]


def reps_for(nbytes, gpu=True):
    # Keep each timed series near a second or
    # less of device work per op.
    if nbytes >= 256 * MIB:
        return 10
    if nbytes >= 64 * MIB:
        return 20
    return 30


def main():
    env_dir = sys.argv[1]
    out_path = sys.argv[2]
    run_dir = Path(sys.argv[3])
    expect_root = Path(env_dir).resolve()
    log("vram cache tier child env_dir=%s" % env_dir)
    log("run dir: %s" % run_dir)
    state = {"env_dir": env_dir,
             "run_dir": str(run_dir),
             "resident": [], "staged": [],
             "cpu_baseline": [], "workload": {},
             "correctness": {}, "ship": None,
             "catalog_entry": None,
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
    log("torch %s hip %s (under venv: %s)"
        % (state["torch_version"],
           state["hip_version"],
           state["torch_under_venv"]))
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
        # HIP-event timing of fn alone; the caller
        # guarantees all inputs are already where
        # the timing claims they are.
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

    def time_wall_ms(fn, reps):
        times = []
        for _ in range(reps):
            sync()
            t0 = time.perf_counter()
            fn()
            sync()
            times.append((time.perf_counter() - t0)
                         * 1000.0)
        return median(times)

    # ---------- stage 2: (a) resident bandwidth -
    # Blocks are allocated and filled on the 5700
    # XT first; only the op itself is timed.
    # copy moves 2x block bytes (read + write);
    # add moves 3x (two reads + one write).
    for nbytes in BLOCK_BYTES:
        if deadline_hit():
            return walled("soft deadline hit during "
                          "resident bandwidth stage")
        n = nbytes // 4
        src = torch.empty(n, dtype=torch.float32,
                          device=dev)
        dst = torch.empty(n, dtype=torch.float32,
                          device=dev)
        src.fill_(1.25)
        dst.fill_(0.0)
        sync()
        reps = reps_for(nbytes)
        for _ in range(WARMUP):
            dst.copy_(src)
        copy_ms = time_gpu_ms(
            lambda: dst.copy_(src), reps)
        for _ in range(WARMUP):
            torch.add(src, src, out=dst)
        add_ms = time_gpu_ms(
            lambda: torch.add(src, src, out=dst),
            reps)
        ok = bool(torch.equal(
            dst[:1024],
            torch.full_like(dst[:1024], 2.5)))
        state["correctness"]["resident_add_%d"
                              % nbytes] = ok
        rec = {"block_bytes": nbytes,
               "copy_median_ms": copy_ms,
               "copy_gbs": (2.0 * nbytes)
               / (copy_ms / 1000.0) / 1e9,
               "add_median_ms": add_ms,
               "add_gbs": (3.0 * nbytes)
               / (add_ms / 1000.0) / 1e9,
               "reps": reps}
        state["resident"].append(rec)
        log("  resident %d MiB: copy %.3f ms "
            "(%.1f GB/s), add %.3f ms (%.1f GB/s)"
            % (nbytes // MIB, copy_ms,
               rec["copy_gbs"], add_ms,
               rec["add_gbs"]))
        del src, dst
        sync()
        save()
        if not ok:
            return walled("resident add correctness "
                          "check failed at %d bytes"
                          % nbytes)
    progress(2, 6, "resident-bandwidth-done")

    # ---------- stage 3: (b) staged transfers ---
    # Same block sizes. Fill = host->device,
    # evict = device->host, timed and reported
    # SEPARATELY, wall clock with sync on both
    # sides of each single transfer.
    for nbytes in BLOCK_BYTES:
        if deadline_hit():
            return walled("soft deadline hit during "
                          "staged transfer stage")
        n = nbytes // 4
        pinned = True
        try:
            host = torch.empty(n, dtype=torch.float32,
                               pin_memory=True)
        except Exception as e:
            pinned = False
            host = torch.empty(n, dtype=torch.float32)
            log("  pinned host alloc failed (%r); "
                "using pageable host memory, "
                "recorded as such" % (e,))
        host.fill_(3.5)
        gpu = torch.empty(n, dtype=torch.float32,
                          device=dev)
        # Round-trip gate target: a DISTINCT host
        # buffer holding a different sentinel (0.0),
        # so a D2H copy that never lands cannot pass
        # by leaving the source value in place.
        try:
            host_back = torch.empty(
                n, dtype=torch.float32,
                pin_memory=pinned)
        except Exception:
            host_back = torch.empty(
                n, dtype=torch.float32)
        host_back.fill_(0.0)
        reps = reps_for(nbytes)
        h2d_ms = time_wall_ms(
            lambda: gpu.copy_(host, non_blocking=False),
            reps)
        d2h_ms = time_wall_ms(
            lambda: host_back.copy_(gpu,
                                    non_blocking=False),
            reps)
        rt_ok = bool(torch.equal(
            host_back,
            torch.full_like(host_back, 3.5)))
        state["correctness"]["staged_roundtrip_%d"
                              % nbytes] = rt_ok
        rec = {"block_bytes": nbytes,
               "host_pinned": pinned,
               "h2d_median_ms": h2d_ms,
               "h2d_gbs": nbytes / (h2d_ms / 1000.0) / 1e9,
               "d2h_median_ms": d2h_ms,
               "d2h_gbs": nbytes / (d2h_ms / 1000.0) / 1e9,
               "reps": reps}
        state["staged"].append(rec)
        log("  staged %d MiB (pinned=%s): H2D %.3f "
            "ms (%.2f GB/s), D2H %.3f ms (%.2f GB/s)"
            % (nbytes // MIB, pinned, h2d_ms,
               rec["h2d_gbs"], d2h_ms,
               rec["d2h_gbs"]))
        del host, host_back, gpu
        sync()
        save()
        if not rt_ok:
            return walled("staged round-trip not "
                          "bit-exact at %d bytes"
                          % nbytes)
    progress(3, 6, "staged-transfers-done")

    # ---------- stage 4: (c) CPU baseline -------
    # Same ops, same block sizes, CPU tensors,
    # wall clock. Thread count recorded.
    try:
        state["cpu_threads"] = torch.get_num_threads()
    except Exception:
        state["cpu_threads"] = (
            "unavailable: torch.get_num_threads raised")
    for nbytes in BLOCK_BYTES:
        if deadline_hit():
            return walled("soft deadline hit during "
                          "CPU baseline stage")
        n = nbytes // 4
        src = torch.empty(n, dtype=torch.float32)
        dst = torch.empty(n, dtype=torch.float32)
        src.fill_(1.25)
        reps = 5 if nbytes >= 256 * MIB else 10
        for _ in range(2):
            dst.copy_(src)
        ctimes = []
        for _ in range(reps):
            t0 = time.perf_counter()
            dst.copy_(src)
            ctimes.append(
                (time.perf_counter() - t0) * 1000.0)
        copy_ms = median(ctimes)
        for _ in range(2):
            torch.add(src, src, out=dst)
        atimes = []
        for _ in range(reps):
            t0 = time.perf_counter()
            torch.add(src, src, out=dst)
            atimes.append(
                (time.perf_counter() - t0) * 1000.0)
        add_ms = median(atimes)
        rec = {"block_bytes": nbytes,
               "copy_median_ms": copy_ms,
               "copy_gbs": (2.0 * nbytes)
               / (copy_ms / 1000.0) / 1e9,
               "add_median_ms": add_ms,
               "add_gbs": (3.0 * nbytes)
               / (add_ms / 1000.0) / 1e9,
               "reps": reps}
        state["cpu_baseline"].append(rec)
        log("  cpu %d MiB: copy %.3f ms (%.1f GB/s), "
            "add %.3f ms (%.1f GB/s)"
            % (nbytes // MIB, copy_ms,
               rec["copy_gbs"], add_ms,
               rec["add_gbs"]))
        del src, dst
        save()
    progress(4, 6, "cpu-baseline-done")

    # ---------- stage 5: (d) cache workload ----
    # Dataset: CACHE_BLOCKS blocks of
    # CACHE_BLOCK_BYTES FP32 each (512 MiB
    # total). Block i is filled with the constant
    # (i + 1); one pass = add(block, block) into
    # a scratch block for every block, so the
    # expected scratch value after touching block
    # i is 2 * (i + 1) -- checked at the end.
    # Logical bytes per pass = blocks * 3 * block
    # bytes (two reads + one write per block).
    if deadline_hit():
        return walled("soft deadline hit before "
                      "the cache workload stage")
    nb = CACHE_BLOCK_BYTES // 4
    dataset_bytes = CACHE_BLOCKS * CACHE_BLOCK_BYTES
    logical_per_pass = (CACHE_BLOCKS * 3
                        * CACHE_BLOCK_BYTES)
    logical_total = logical_per_pass * CACHE_PASSES
    host_blocks = []
    for i in range(CACHE_BLOCKS):
        hb = torch.empty(nb, dtype=torch.float32)
        hb.fill_(float(i + 1))
        host_blocks.append(hb)

    # CACHED route: fill once (timed, included),
    # then CACHE_PASSES passes served entirely
    # from VRAM.
    gpu_blocks = [torch.empty(nb, dtype=torch.float32,
                              device=dev)
                  for _ in range(CACHE_BLOCKS)]
    scratch = torch.empty(nb, dtype=torch.float32,
                          device=dev)
    sync()
    t0 = time.perf_counter()
    for i in range(CACHE_BLOCKS):
        gpu_blocks[i].copy_(host_blocks[i],
                            non_blocking=False)
    sync()
    fill_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _p in range(CACHE_PASSES):
        for i in range(CACHE_BLOCKS):
            torch.add(gpu_blocks[i], gpu_blocks[i],
                      out=scratch)
    sync()
    passes_s = time.perf_counter() - t0
    cached_total_s = fill_s + passes_s
    cached_ok = bool(torch.equal(
        scratch[:1024],
        torch.full_like(scratch[:1024],
                        2.0 * CACHE_BLOCKS)))
    state["correctness"]["cached_workload"] = cached_ok
    cached = {
        "fill_s": fill_s,
        "passes_s": passes_s,
        "total_s": cached_total_s,
        "effective_gbs": logical_total
        / cached_total_s / 1e9,
        "passes_only_gbs": logical_total
        / passes_s / 1e9,
        "hit_pattern": {
            "misses": CACHE_BLOCKS,
            "hits": CACHE_BLOCKS * CACHE_PASSES,
            "hit_rate": (CACHE_BLOCKS * CACHE_PASSES)
            / float(CACHE_BLOCKS * CACHE_PASSES
                    + CACHE_BLOCKS),
            "note": ("one miss per block for the "
                     "initial fill; every block of "
                     "every pass after that is "
                     "served from VRAM")}}
    log("  workload CACHED: fill %.3f s + passes "
        "%.3f s = %.3f s, effective %.1f GB/s "
        "(passes only %.1f GB/s)"
        % (fill_s, passes_s, cached_total_s,
           cached["effective_gbs"],
           cached["passes_only_gbs"]))
    del gpu_blocks, scratch
    sync()
    if not cached_ok:
        return walled("cached workload produced "
                      "wrong values in the scratch "
                      "block")

    # UNCACHED route: every block of every pass
    # is staged in, used once, evicted back.
    stage_gpu = torch.empty(nb, dtype=torch.float32,
                            device=dev)
    stage_scratch = torch.empty(
        nb, dtype=torch.float32, device=dev)
    evict_host = torch.empty(nb, dtype=torch.float32)
    sync()
    t0 = time.perf_counter()
    for _p in range(CACHE_PASSES):
        for i in range(CACHE_BLOCKS):
            stage_gpu.copy_(host_blocks[i],
                            non_blocking=False)
            torch.add(stage_gpu, stage_gpu,
                      out=stage_scratch)
            evict_host.copy_(stage_scratch,
                             non_blocking=False)
    sync()
    uncached_total_s = time.perf_counter() - t0
    uncached_ok = bool(torch.equal(
        evict_host[:1024],
        torch.full_like(evict_host[:1024],
                        2.0 * CACHE_BLOCKS)))
    state["correctness"]["uncached_workload"] = \
        uncached_ok
    uncached = {
        "total_s": uncached_total_s,
        "effective_gbs": logical_total
        / uncached_total_s / 1e9,
        "hit_pattern": {
            "misses": CACHE_BLOCKS * CACHE_PASSES,
            "hits": 0,
            "hit_rate": 0.0,
            "note": ("no block is ever re-used "
                     "from VRAM; each use pays a "
                     "full stage-in and evict")}}
    log("  workload UNCACHED: %.3f s, effective "
        "%.1f GB/s"
        % (uncached_total_s,
           uncached["effective_gbs"]))
    del stage_gpu, stage_scratch
    sync()
    if not uncached_ok:
        return walled("uncached workload produced "
                      "wrong values after evict")

    # CPU route: the same passes in system RAM.
    cpu_scratch = torch.empty(nb, dtype=torch.float32)
    t0 = time.perf_counter()
    for _p in range(CACHE_PASSES):
        for i in range(CACHE_BLOCKS):
            torch.add(host_blocks[i], host_blocks[i],
                      out=cpu_scratch)
    cpu_total_s = time.perf_counter() - t0
    cpu_ok = bool(torch.equal(
        cpu_scratch[:1024],
        torch.full_like(cpu_scratch[:1024],
                        2.0 * CACHE_BLOCKS)))
    state["correctness"]["cpu_workload"] = cpu_ok
    cpu_route = {
        "total_s": cpu_total_s,
        "effective_gbs": logical_total
        / cpu_total_s / 1e9,
        "hit_pattern": {
            "misses": 0, "hits": 0, "hit_rate": None,
            "note": ("no VRAM involved; the data "
                     "lives in system RAM the "
                     "whole time")}}
    log("  workload CPU: %.3f s, effective %.1f "
        "GB/s" % (cpu_total_s,
                  cpu_route["effective_gbs"]))
    if not cpu_ok:
        return walled("CPU workload produced wrong "
                      "values (baseline itself is "
                      "untrustworthy)")
    state["workload"] = {
        "dataset_bytes": dataset_bytes,
        "dataset_mib": dataset_bytes // MIB,
        "blocks": CACHE_BLOCKS,
        "block_bytes": CACHE_BLOCK_BYTES,
        "passes": CACHE_PASSES,
        "op": "elementwise add(block, block) per "
              "block per pass",
        "logical_bytes_total": logical_total,
        "cached": cached,
        "uncached": uncached,
        "cpu": cpu_route}
    save()
    progress(5, 6, "cache-workload-done")

    # ---------- verdict (bars in the header) ----
    resident_best = max(
        max(r["copy_gbs"], r["add_gbs"])
        for r in state["resident"])
    staged_best = max(
        max(r["h2d_gbs"], r["d2h_gbs"])
        for r in state["staged"])
    if cached["effective_gbs"] > uncached["effective_gbs"] \
            and cached["effective_gbs"] \
            > cpu_route["effective_gbs"]:
        verdict = "cache tier wins end-to-end"
    elif resident_best > staged_best:
        verdict = "VRAM fast but transfer-bound"
    else:
        verdict = "walled"
    state["verdict"] = (
        "%s: cached effective %.1f GB/s vs "
        "uncached %.1f GB/s vs CPU %.1f GB/s on "
        "the %d MiB x %d-pass workload; best "
        "resident %.1f GB/s vs best staged %.2f "
        "GB/s"
        % (verdict, cached["effective_gbs"],
           uncached["effective_gbs"],
           cpu_route["effective_gbs"],
           dataset_bytes // MIB, CACHE_PASSES,
           resident_best, staged_best))
    state["verdict_category"] = verdict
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
    log("=== VRAM CACHE TIER: RX 5700 XT (gfx1010) "
        "-- item E2, off-label ===")
    log("  Question: can the 5700 XT's 8 GB GDDR6 "
        "serve as a VRAM-resident cache tier? "
        "Resident, staged, and CPU routes are "
        "measured and reported separately; verdict "
        "bars are stated in the file header before "
        "any measurement.")
    progress(0, TOTAL_STAGES, "start")

    # ---- stage 1: LM Studio gate (fail-closed) ----
    lm_status, lm_detail = lm_loaded_models()
    if lm_status != "clear":
        verdict = ("walled: LM Studio gate: %s: %s"
                   % (lm_status, lm_detail))
        log("ABORT: %s" % verdict)
        emit_result({"item": "E2",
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
        emit_result({"item": "E2", "status": "blocked",
                     "verdict": verdict,
                     "gpu_state_start": GPU_STATE_START,
                     "gpu_state_end": gpu_end})
        return 0

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    child_path = RUN_DIR / "vram_cache_tier_child.py"
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    out_path = RUN_DIR / "vram-cache-tier-results.json"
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
            "(subprocess.run timeout; no process "
            "was killed by this parent beyond "
            "subprocess.run's own timeout handling)"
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
        emit_result({"item": "E2", "status": "blocked",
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
        for rec in state.get("resident", []):
            log("  resident %d bytes: copy %.1f GB/s, "
                "add %.1f GB/s"
                % (rec["block_bytes"], rec["copy_gbs"],
                   rec["add_gbs"]))
        for rec in state.get("staged", []):
            log("  staged %d bytes: H2D %.2f GB/s, "
                "D2H %.2f GB/s"
                % (rec["block_bytes"], rec["h2d_gbs"],
                   rec["d2h_gbs"]))
        for rec in state.get("cpu_baseline", []):
            log("  cpu %d bytes: copy %.1f GB/s, "
                "add %.1f GB/s"
                % (rec["block_bytes"], rec["copy_gbs"],
                   rec["add_gbs"]))
        wl = state.get("workload") or {}
        if wl:
            log("  workload (%s MiB, %s passes): "
                "cached %.1f GB/s, uncached %.1f "
                "GB/s, cpu %.1f GB/s"
                % (wl.get("dataset_mib"),
                   wl.get("passes"),
                   wl["cached"]["effective_gbs"],
                   wl["uncached"]["effective_gbs"],
                   wl["cpu"]["effective_gbs"]))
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
    summary = {"item": "E2", "status": status,
               "verdict": verdict,
               "verdict_category": (state or {}).get(
                   "verdict_category"),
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
        summary["resident"] = state.get("resident")
        summary["staged"] = state.get("staged")
        summary["cpu_baseline"] = state.get(
            "cpu_baseline")
        summary["workload"] = state.get("workload")
        summary["correctness"] = state.get(
            "correctness")
    emit_result(summary)
    progress(6, TOTAL_STAGES, "done")
    log("=== VRAM CACHE TIER DONE (status=%s) ==="
        % status)
    return 0 if rc == 0 else (rc or 0)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        try:
            emit_result({
                "item": "E2", "status": "blocked",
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
