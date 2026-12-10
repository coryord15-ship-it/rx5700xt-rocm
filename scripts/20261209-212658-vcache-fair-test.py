# vcache-fair-test.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) rolling
# queue, item E11 -- V-CACHE FAIR TEST (Cory's call,
# Dec 9, 2026, 19:51: "V-Cache 100% please").
#
# QUESTION: does a cache-sized hot working set
# actually run faster when its threads sit on the
# Ryzen 9 9900X3D's V-Cache CCD (96 MB L3) vs the
# plain CCD (32 MB L3)? This is a CPU-side test; it
# runs under Joe Link like everything else. No GPU
# is benchmarked. The gpu_state fields are kept (as
# explicit strings) only because the house RESULT
# schema carries them; the header records the CPU.
#
# THE THREE NOVEMBER CORRECTIONS ARE DESIGN
# REQUIREMENTS (Grok/Bob's pushbacks, accepted
# Nov 28, 2026), implemented here as follows:
# (1) PINNING: threads are PINNED by affinity to
#     the named CCD in every pinned arm. An
#     unpinned run is not evidence for a CCD claim;
#     the unpinned arm exists only as a control.
#     The CCD topology is DISCOVERED on the PC at
#     runtime with evidence (see TOPOLOGY below);
#     no core map is hardcoded. If the CCD split
#     cannot be established with evidence, the
#     pinned arms are recorded not-run with that
#     reason -- never guessed.
# (2) TIGHT RESOLVER: the November resolver's
#     Python/numpy per-query overhead (~0.8-21
#     us/query) swamped memory time. Here the
#     resolver is a batch-vectorized numpy gather
#     (fancy-indexing a hot uint64 store in batches
#     of 65536 queries), and the overhead is
#     MEASURED AND REPORTED in every record: an
#     L1-resident control runs the IDENTICAL query
#     path (same batch size, same gather + checksum
#     code) over a 32768-byte store, so its
#     per-query time is the query-path overhead
#     with memory time ~zero. If numpy is not
#     importable in the child interpreter, the job
#     is WALLED: a pure-Python per-query loop is
#     exactly the November failure and is not run
#     as evidence.
#     GIL CAVEAT: numpy fancy-index gathering may
#     partially hold the GIL (the CPython
#     interpreter lock) during a gather, which can
#     compress thread scaling; that compression
#     applies to all arms equally, so per-size
#     ratios between arms remain like-for-like.
#     This caveat is also carried as a top-level
#     field in the child's emitted state, in the
#     verdict string the child builds, and in
#     every arm record.
# (3) REAL MEMORY TRAFFIC: the queries genuinely
#     read a hot store, sized to discriminate:
#       SIZE_A = 37748736 bytes (36 MiB,
#         4718592 uint64 entries): fits BOTH CCDs'
#         L3 (32 MB plain / 96 MB V-Cache).
#       SIZE_B = 67108864 bytes (64 MiB,
#         8388608 entries): fits the V-Cache CCD's
#         96 MB L3 ONLY -- the discriminating size.
#       SIZE_C = 303038464 bytes (289 MiB,
#         37879808 entries): spills BOTH L3s (the
#         November big-store size).
#     Store values are deterministic (seeded numpy
#     RNG, seed stated below); query indices are
#     deterministic seeded uniform random over the
#     whole store, identical for every arm at a
#     given size (same indices, same store, same
#     thread count -- only the affinity changes).
#
# TOPOLOGY DISCOVERY (runtime, evidence-based):
#   Primary route: the Win32 API
#   GetLogicalProcessorInformation (ctypes,
#   kernel32). RelationCache entries at level 3
#   give, per L3 cache, its size in bytes and the
#   logical-processor mask that shares it;
#   RelationProcessorCore entries (one per physical
#   core, each carrying that core's LP mask) count
#   physical cores. The split is ESTABLISHED only
#   if all of these evidence-structure invariants
#   hold: exactly two L3 entries; their sizes are
#   exactly 100663296 bytes (96 MiB) and 33554432
#   bytes (32 MiB) in some order; the masks are
#   disjoint; the two mask popcounts are EQUAL,
#   even, and >= 2 (the two CCDs of one CPU model
#   carry the same number of LPs, in SMT pairs);
#   the union popcount equals os.cpu_count() (the
#   two CCDs together cover every LP the OS
#   reports -- nothing hidden, nothing extra); and
#   the physical cores COUNTED from the
#   RelationProcessorCore entries equal half the
#   union popcount overall and half of each CCD's
#   popcount within that CCD. No core or LP count
#   is hardcoded: the gate derives the machine's
#   shape from the evidence and records it (LPs
#   per CCD, total LPs, physical cores total and
#   per CCD, os.cpu_count()). Attempt-1 lesson,
#   recorded: the original gate hardcoded the
#   Ryzen 9 9950X3D's shape (16 LPs per CCD, 32
#   total, 16 cores) and so refused this 9900X3D's
#   clean split (12 LPs per CCD, 24 total, 12
#   cores) -- the gate's discipline was right, the
#   encoded expectation was wrong; the invariants
#   above are the fix. The 96 MiB mask is then the
#   V-Cache CCD and the 32 MiB mask is the plain
#   CCD -- assigned BY MEASURED CACHE SIZE, never
#   by position. Every raw L3 entry (size + mask,
#   hex) is recorded.
#   Corroboration recorded alongside: Win32_Processor
#   CIM (name, cores, logical processors, L3 size)
#   and os.cpu_count(). If any check fails, the
#   pinned arms are not-run with the failed checks
#   named, and the verdict says so.
#
# PINNING MECHANISM: each worker thread calls
# SetThreadAffinityMask (kernel32, ctypes) with the
# arm's full CCD mask as its first action, and
# records the call's return (the previous mask;
# nonzero = success) plus the mask applied. An arm
# is credited ONLY if every worker reports success
# with the intended mask. Pinning to the full CCD
# mask (not one LP per thread) is deliberate: the
# claim under test is about which CCD's L3 the work
# sits on, and the OS may place the thread on any
# LP inside the named CCD. N_THREADS = 8 worker
# threads share the arm's full CCD mask. The
# unpinned control makes no affinity call at all.
#
# CORRECTNESS GATE (before any timing is credited,
# in EVERY arm): the resolver's checksum (uint64
# XOR-fold + sum of the gathered values, computed
# by the timed code path) must match an independent
# recomputation that uses a DIFFERENT batch
# partition of the same indices, AND a spot check
# of 1024 indices compared one by one in plain
# Python ints against the store. A failed gate
# withholds that arm's timing from the verdict
# (recorded for evidence only).
#
# TIMING DISCIPLINE: per arm/size: the untimed
# correctness gate pass is the warmup (2097152
# queries total; per thread share 2097152 / 8 =
# 262144 queries, exactly 4 batches of 65536),
# then REPS = 5 timed repeats of
# BATCHES_PER_REP = 32 batches x BATCH = 65536
# queries = 2097152 queries per repeat. The
# reported per-query ns is the MEDIAN repeat's
# elapsed wall seconds / queries per repeat /
# 1e-9, where elapsed is the wall time for all
# N_THREADS workers to finish their shares (the
# shares partition the repeat's queries evenly).
# Ratios are computed ONLY from recorded medians:
#   ratio_plain_over_vcache = plain_ns / vcache_ns
#   (> 1 means the V-Cache arm was faster).
# The overhead control runs once per size-shape
# (same batch geometry, tiny store) and its
# per-query ns is reported next to every arm.
#
# VERDICT (stated here, before measuring, applied
# mechanically): per size, the per-query ns for
# each credited arm and the plain/V-Cache ratio.
# At the discriminating SIZE_B: ratio >= 1.05 is
# "V-Cache faster at 64 MiB"; ratio <= 1/1.05 is
# "plain CCD faster at 64 MiB"; anything between
# is "no difference at 64 MiB" -- a real answer,
# because all three corrections are in. If the
# topology gate fails, the verdict is that the
# pinned arms were not run and why. If any arm's
# correctness gate fails, that arm is excluded and
# the verdict says so. There is no ship gate and
# no catalog entry: ship / catalog keys are None.
#
# TIME BUDGET (arithmetic stated in advance):
#   Queries per arm/size repeat: 2097152. Repeats:
#   5 timed + warmup. Even at a pessimistic
#   1000 ns/query of AGGREGATE throughput the full
#   timed volume (9 arm-sizes x 5 x 2097152 =
#   94371840 queries) is ~95 s; store builds are
#   50.9M uint64 generations (~seconds); the
#   overhead controls are ~1M queries each. A
#   generous worst case is 900 s end to end. Child
#   soft deadline 1800 s, parent child timeout
#   2400 s -- both well under the 7200 s agent cap.
#
# House rules (mirroring math-seat-stage1.py /
# non-graphics-compute.py): fail-closed LM Studio
# gate (clear ONLY on a well-formed HTTP 200,
# status exactly 200, from 127.0.0.1:1298
# /api/v0/models listing no loaded model, OR a
# definitive connection-refused on that loopback
# port; anything else is indeterminate and aborts);
# environment header (versions, CPU name, core
# counts, input parameters); GPU clock/power
# attempted at start and end with explicit
# unavailable-with-reason strings, never a bare
# None (CPU test: the attempt is still made and
# its result recorded as a string either way);
# PROGRESS lines (label/done/total/value);
# RESULT_JSON on every exit path incl. the crash
# guard; children ONLY via subprocess.run (no other
# child-process mechanism anywhere in this file);
# stdlib-only parent; pure ASCII; writes confined
# to the job's own run folder; no downloads; no
# network beyond the localhost LM Studio check;
# LM Studio / Unsloth state is never touched.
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
CHILD_TIMEOUT_S = 2400
START = time.time()
GPU_STATE_START = ("unavailable: GPU clock/power "
                   "not sampled yet (initial state; "
                   "no sample taken)")

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
TEST_ROOT = BASE / "gfx1010-test"
TEST_VENV = TEST_ROOT / "venv-gfx1010"
RUN_DIR = TEST_ROOT / ("run-vcache-fair-test-"
                       + time.strftime("%Y%m%d-%H%M%S"))

CANDIDATE_VENVS = [
    BASE / "venv-rocm10",
    TEST_VENV,
    BASE / "igpu-test" / "venv-igpu",
]


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=vcache-fair-test "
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
# Fail-closed gate, copied from
# non-graphics-compute.py (E5). Clear ONLY on a
# well-formed HTTP 200 (status exactly 200; a
# status of None is indeterminate) with no loaded
# model, or a definitive connection-refused on
# 127.0.0.1:1298.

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


def cpu_via_cim():
    ps = ("Get-CimInstance Win32_Processor | "
          "Select-Object Name,NumberOfCores,"
          "NumberOfLogicalProcessors,L2CacheSize,"
          "L3CacheSize,MaxClockSpeed | Format-List")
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


def pick_child_python():
    """The child needs numpy (the tight resolver).
    Prefer the gfx1010 venv python (the project
    stack, numpy present alongside torch), then the
    other candidate venvs, then the interpreter
    running this parent. Existence only is checked
    here; the child itself verifies the numpy
    import and walls the job if it is missing."""
    tried = []
    for v in CANDIDATE_VENVS:
        py = v / "Scripts" / "python.exe"
        tried.append(str(py))
        if py.is_file():
            return str(py), tried
    return sys.executable, tried


def print_env_header(child_py, tried_pys):
    log("=== ENVIRONMENT ===")
    log("  os: %s" % platform.platform())
    try:
        log("  win32_ver: %s" % (platform.win32_ver(),))
    except Exception as e:
        log("  win32_ver: unavailable: %r" % (e,))
    log("  python (parent, stdlib only): %s (%s)"
        % (sys.version.split()[0], sys.executable))
    log("  os.cpu_count (parent): %s" % os.cpu_count())
    log("  script (input file): %s (%s bytes)"
        % (os.path.abspath(__file__),
           file_size_or_none(__file__)))
    log("  child interpreter (numpy resolver runs "
        "there): %s" % child_py)
    log("  child interpreter candidates tried in "
        "order: %s" % ("; ".join(tried_pys)
                       + "; " + sys.executable))
    log("  candidate venvs (existence only):")
    for v in CANDIDATE_VENVS:
        py = v / "Scripts" / "python.exe"
        log("    venv: %s (present=%s, python=%s)"
            % (v, v.is_dir(),
               py if py.is_file() else "missing"))
    cpu_lines, cpu_detail = cpu_via_cim()
    if cpu_lines:
        for ln in cpu_lines:
            log("  cpu (CIM): %s" % ln)
    else:
        log("  cpu (CIM): %s" % cpu_detail)
    log("  expected CPU: AMD Ryzen 9 9900X3D -- "
        "2 CCDs x 6 cores (12 cores / 24 threads), "
        "V-Cache CCD 96 MB L3, "
        "plain CCD 32 MB L3. The child DISCOVERS "
        "the split at runtime via "
        "GetLogicalProcessorInformation and assigns "
        "CCDs by measured L3 size; no core map is "
        "hardcoded and a failed discovery means the "
        "pinned arms are not run.")
    log("  input parameters: store sizes 37748736 / "
        "67108864 / 303038464 bytes (36 / 64 / 289 "
        "MiB, uint64 entries 4718592 / 8388608 / "
        "37879808); batch 65536 queries; 32 batches "
        "per repeat; 5 timed repeats; 8 worker "
        "threads; seeds stated in the child header")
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
    log("  run dir (writable): %s" % RUN_DIR)
    log("  deliverables: NONE -- E11 ships nothing "
        "and writes no catalog entry; the per-query "
        "ratios are the deliverable")
    return {"registry_adapters": adapters,
            "cim_lines": cim_lines,
            "cpu_cim_lines": cpu_lines}


# ---------------- GPU clock / power ----------------
# This is a CPU test; the attempt is still made so
# the RESULT schema's gpu_state fields carry an
# explicit string (captured-via or
# unavailable-with-reason) on every path.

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
               "on this run (CPU-side test; GPU state "
               "is recorded for the schema only)")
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
    silently. ship / catalog keys are None on every
    path (E11 has no ship gate and writes no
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
            "item": "E11",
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
            "verdict": ("WALLED: RESULT_JSON serialise "
                        "error in parent")}))
    except Exception:
        print("RESULT_JSON status=blocked "
              "verdict=WALLED: emit_result failed",
              flush=True)



# ---------------- the child ----------------
# Runs in the interpreter the parent picked (numpy
# required; verified inside). Stage 1: topology
# discovery (GetLogicalProcessorInformation via
# ctypes) -> stage 2: resolver overhead control
# (L1-resident store, identical query path) ->
# stages 3-5: the three store sizes, each with
# pinned V-Cache / pinned plain / unpinned arms,
# every arm correctness-gated before timing ->
# stage 6: ratios + verdict. Results JSON is
# flushed after every stage so a hard crash still
# leaves earlier findings on disk. NOTE: embedded
# verbatim as CHILD_CODE by the parent; it must
# never contain a triple-single-quote sequence or
# a triple-double-quote sequence.

CHILD_CODE = r'''
# vcache_fair_test_child.py -- child of
# vcache-fair-test.py (item E11). Needs numpy.
import ctypes
import json
import os
import sys
import threading
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SOFT_DEADLINE_S = 1800
T0 = time.time()

# Workload constants (stated in the parent header
# before measuring; identical for every arm).
STORE_SEED = 20261209
QUERY_SEED = 20261210
SIZES = [
    {"label": "36MiB", "bytes": 37748736,
     "entries": 4718592,
     "fits": "fits both CCDs L3 (32 MB and 96 MB)"},
    {"label": "64MiB", "bytes": 67108864,
     "entries": 8388608,
     "fits": "fits the V-Cache CCD 96 MB L3 only; "
             "the discriminating size"},
    {"label": "289MiB", "bytes": 303038464,
     "entries": 37879808,
     "fits": "spills both L3s (November big store)"},
]
BATCH = 65536
BATCHES_PER_REP = 32
QUERIES_PER_REP = BATCH * BATCHES_PER_REP
REPS = 5
# There is no separate warmup loop and no
# separate warmup-batches constant: the
# correctness gate pass in run_arm is the
# warmup, sized exactly 4 batches per thread
# share (see run_arm).
N_THREADS = 8
SPOT_CHECKS = 1024
# Overhead control: identical query path over an
# L1-resident store (4096 uint64 = 32768 bytes).
CTRL_ENTRIES = 4096
CTRL_BATCHES_PER_REP = 16
CTRL_REPS = 3
# Expected topology facts, checked against the
# runtime evidence (never assumed from them).
# Only the two L3 sizes are fixed expectations --
# they are what identify which CCD is which. All
# core / LP counts are DERIVED from the evidence
# at runtime (see discover_topology): attempt 1
# hardcoded the 9950X3D's 16 / 32 / 16 shape here
# and the gate refused this 9900X3D's clean
# 12 / 24 / 12 split.
EXP_L3_VCACHE_BYTES = 100663296
EXP_L3_PLAIN_BYTES = 33554432
WIN_BAND = 1.05
GIL_CAVEAT = ("GIL caveat: numpy fancy-index "
              "gathering may partially hold the "
              "GIL (the CPython interpreter lock) "
              "during a gather, which can compress "
              "thread scaling; that compression "
              "applies to all arms equally, so "
              "per-size ratios between arms remain "
              "like-for-like.")


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=vcache-fair-test "
          "done=%d total=%d value=%s"
          % (done, total, value), flush=True)


def deadline_hit():
    return time.time() - T0 > SOFT_DEADLINE_S


def median(vals):
    s = sorted(vals)
    return s[len(s) // 2]


def popcount(x):
    return bin(int(x)).count("1")


def mask_lps(mask):
    out = []
    i = 0
    m = int(mask)
    while m:
        if m & 1:
            out.append(i)
        m >>= 1
        i += 1
    return out


# ---------- topology discovery -----------------
# GetLogicalProcessorInformation (classic API,
# fixed-size records). Layout (64-bit Windows):
#   ULONG_PTR ProcessorMask; DWORD Relationship;
#   union of 16 bytes. For RelationCache (2) the
#   union starts with CACHE_DESCRIPTOR: BYTE Level,
#   BYTE Associativity, WORD LineSize, DWORD Size,
#   DWORD Type. For RelationProcessorCore (0) the
#   union starts with BYTE Flags. Record size from
#   ctypes.sizeof on this interpreter is recorded
#   as evidence; parsing uses ctypes structures,
#   not hand offsets.

class CacheDescriptor(ctypes.Structure):
    _fields_ = [("Level", ctypes.c_ubyte),
                ("Associativity", ctypes.c_ubyte),
                ("LineSize", ctypes.c_ushort),
                ("Size", ctypes.c_uint32),
                ("Type", ctypes.c_uint32)]


class SlpiUnion(ctypes.Union):
    _fields_ = [("Flags", ctypes.c_ubyte),
                ("Cache", CacheDescriptor),
                ("Reserved", ctypes.c_ulonglong * 2)]


class Slpi(ctypes.Structure):
    _fields_ = [("ProcessorMask", ctypes.c_size_t),
                ("Relationship", ctypes.c_uint32),
                ("Union", SlpiUnion)]


def discover_topology(np):
    rec = {"route": ("Win32 "
                     "GetLogicalProcessorInformation "
                     "via ctypes (kernel32), "
                     "RelationCache + "
                     "RelationProcessorCore entries"),
           "record_size_bytes": ctypes.sizeof(Slpi),
           "established": False,
           "checks": {}, "l3_entries": []}
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    except Exception as e:
        rec["error"] = "kernel32 load failed: %r" % (e,)
        return rec
    fn = k32.GetLogicalProcessorInformation
    fn.argtypes = [ctypes.POINTER(Slpi),
                   ctypes.POINTER(ctypes.c_uint32)]
    fn.restype = ctypes.c_int
    needed = ctypes.c_uint32(0)
    fn(None, ctypes.byref(needed))
    err = ctypes.get_last_error()
    # ERROR_INSUFFICIENT_BUFFER = 122 is the
    # expected outcome of the sizing call.
    rec["sizing_call_error"] = err
    if needed.value == 0:
        rec["error"] = ("sizing call returned 0 "
                        "bytes (last error %s)" % err)
        return rec
    count = needed.value // ctypes.sizeof(Slpi)
    buf = (Slpi * count)()
    size2 = ctypes.c_uint32(needed.value)
    ok = fn(buf, ctypes.byref(size2))
    if not ok:
        rec["error"] = ("GetLogicalProcessorInformation "
                        "failed, last error %s"
                        % ctypes.get_last_error())
        return rec
    rec["records_returned"] = count
    core_masks = []
    l3 = []
    for i in range(count):
        e = buf[i]
        if e.Relationship == 0:
            # RelationProcessorCore: one entry per
            # physical core; its ProcessorMask covers
            # that core's LPs (its SMT siblings).
            core_masks.append(int(e.ProcessorMask))
        elif e.Relationship == 2 and e.Union.Cache.Level == 3:
            l3.append({"size_bytes": int(e.Union.Cache.Size),
                       "mask": int(e.ProcessorMask),
                       "mask_hex": hex(int(e.ProcessorMask)),
                       "lps": mask_lps(e.ProcessorMask),
                       "line_size": int(e.Union.Cache.LineSize),
                       "type": int(e.Union.Cache.Type)})
    cores = len(core_masks)
    rec["physical_cores_seen"] = cores
    rec["l3_entries"] = l3
    rec["os_cpu_count"] = os.cpu_count()
    # Derived shape, from the evidence only (no
    # hardcoded core / LP counts anywhere): LPs per
    # CCD and physical cores per CCD are aligned
    # with rec["l3_entries"] order; a physical core
    # is attributed to a CCD when its core-entry
    # mask intersects that CCD's L3 mask (a core's
    # LPs all sit behind one L3, and the two L3
    # masks are checked disjoint below, so the
    # attribution is unambiguous when it matters).
    lps_per_ccd = [popcount(x["mask"]) for x in l3]
    cores_per_ccd = [sum(1 for cm in core_masks
                         if cm & x["mask"])
                     for x in l3]
    union_mask = 0
    for x in l3:
        union_mask |= x["mask"]
    total_lps = popcount(union_mask)
    rec["lps_per_ccd"] = lps_per_ccd
    rec["total_lps"] = total_lps
    rec["physical_cores_total"] = cores
    rec["physical_cores_per_ccd"] = cores_per_ccd
    checks = {}
    checks["exactly_two_l3_entries"] = (len(l3) == 2)
    sizes = sorted([x["size_bytes"] for x in l3])
    checks["l3_sizes_are_96MiB_and_32MiB"] = (
        sizes == [EXP_L3_PLAIN_BYTES, EXP_L3_VCACHE_BYTES])
    if len(l3) == 2:
        m0 = l3[0]["mask"]
        m1 = l3[1]["mask"]
        checks["masks_disjoint"] = ((m0 & m1) == 0)
        checks["ccd_popcounts_equal_and_even"] = (
            lps_per_ccd[0] == lps_per_ccd[1]
            and lps_per_ccd[0] >= 2
            and lps_per_ccd[0] % 2 == 0)
        checks["union_popcount_equals_os_cpu_count"] = (
            os.cpu_count() is not None
            and total_lps == os.cpu_count())
        checks["physical_cores_equal_half_union"] = (
            cores * 2 == total_lps
            and cores_per_ccd[0] * 2 == lps_per_ccd[0]
            and cores_per_ccd[1] * 2 == lps_per_ccd[1])
    else:
        checks["masks_disjoint"] = False
        checks["ccd_popcounts_equal_and_even"] = False
        checks["union_popcount_equals_os_cpu_count"] = False
        checks["physical_cores_equal_half_union"] = False
    rec["checks"] = checks
    rec["established"] = all(checks.values())
    if rec["established"]:
        for x in l3:
            if x["size_bytes"] == EXP_L3_VCACHE_BYTES:
                rec["vcache_ccd"] = x
            else:
                rec["plain_ccd"] = x
    return rec


def set_thread_affinity(mask):
    # Called INSIDE each worker thread. Returns
    # (ok, previous_mask_or_error). A nonzero
    # previous mask means the call succeeded.
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        fn = k32.SetThreadAffinityMask
        fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        fn.restype = ctypes.c_size_t
        get = k32.GetCurrentThread
        get.restype = ctypes.c_void_p
        prev = fn(get(), ctypes.c_size_t(mask))
        if prev == 0:
            return False, ("SetThreadAffinityMask "
                           "returned 0, last error %s"
                           % ctypes.get_last_error())
        return True, int(prev)
    except Exception as e:
        return False, "affinity call raised: %r" % (e,)


# ---------- the resolver --------------------------
# One code path for every arm and for the overhead
# control: numpy fancy-index gather in batches,
# folded into a uint64 checksum (sum + XOR). The
# checksum is the correctness gate's subject and
# also keeps the gathers from being optimised
# away: every gathered value is consumed.

def resolve_range(np, store, idx, start, stop):
    total_sum = np.uint64(0)
    total_xor = np.uint64(0)
    pos = start
    while pos < stop:
        end = min(pos + BATCH, stop)
        vals = store[idx[pos:end]]
        total_sum = total_sum + np.sum(vals, dtype=np.uint64)
        total_xor = total_xor ^ np.bitwise_xor.reduce(vals)
        pos = end
    return int(total_sum), int(total_xor)


def run_arm(np, store, idx, mask, label):
    # mask None = unpinned control (no affinity
    # call at all). Otherwise every worker pins
    # itself to mask before touching work.
    rec = {"arm": label,
           "affinity_mask": (None if mask is None
                             else hex(int(mask))),
           "n_threads": N_THREADS,
           "gil_caveat": GIL_CAVEAT}
    n = len(idx)
    bounds = []
    per = n // N_THREADS
    for t in range(N_THREADS):
        s = t * per
        e = n if t == N_THREADS - 1 else (t + 1) * per
        bounds.append((s, e))
    results = [None] * N_THREADS
    errors = [None] * N_THREADS
    barrier = threading.Barrier(N_THREADS)

    def worker(t):
        try:
            if mask is not None:
                ok, prev = set_thread_affinity(mask)
                results[t] = {"pin_ok": ok, "pin_prev": prev}
                if not ok:
                    errors[t] = ("thread %d pin failed: %s"
                                 % (t, prev))
                    return
            else:
                results[t] = {"pin_ok": None,
                              "pin_prev": None}
            barrier.wait(timeout=120)
            s, e = bounds[t]
            results[t]["sum"], results[t]["xor"] = \
                resolve_range(np, store, idx, s, e)
        except Exception as ex:
            errors[t] = "thread %d raised: %r" % (t, ex)

    def one_pass():
        for t in range(N_THREADS):
            results[t] = None
            errors[t] = None
        threads = []
        t0 = time.perf_counter()
        for t in range(N_THREADS):
            th = threading.Thread(target=worker, args=(t,))
            th.start()
            threads.append(th)
        for th in threads:
            th.join()
        return time.perf_counter() - t0

    # Warmup + correctness gate in one untimed
    # pass: the gate pass is the warmup. It runs
    # the full query set once on the pinned
    # threads: 2097152 queries total, so each
    # thread share is 2097152 / 8 = 262144
    # queries, which is exactly 4 batches of
    # 65536 queries per thread share. That pass
    # warms the store
    # into the arm CCD cache and produces the
    # checksum the gate verifies. Timed repeats
    # follow only if the gate passes.
    elapsed_gate = one_pass()
    errs = [e for e in errors if e]
    rec["thread_errors"] = errs
    pin_reports = []
    for t in range(N_THREADS):
        r = results[t] or {}
        pin_reports.append({"thread": t,
                            "pin_ok": r.get("pin_ok"),
                            "pin_prev": r.get("pin_prev")})
    rec["pin_reports"] = pin_reports
    if mask is not None:
        rec["all_threads_pinned"] = bool(
            not errs and all(
                (p["pin_ok"] is True) for p in pin_reports))
    else:
        rec["all_threads_pinned"] = None
    if errs:
        rec["correctness"] = {"pass": False,
                              "error": "; ".join(errs)}
        rec["timing_withheld"] = ("worker thread "
                                  "errors; arm not timed")
        return rec
    tot_sum = 0
    tot_xor = 0
    for t in range(N_THREADS):
        tot_sum = (tot_sum + int(results[t]["sum"])) \
            & 0xFFFFFFFFFFFFFFFF
        tot_xor = tot_xor ^ int(results[t]["xor"])
    rec["gate_pass_elapsed_s"] = elapsed_gate
    rec["checksum_sum"] = tot_sum
    rec["checksum_xor"] = tot_xor
    # Independent recomputation: single-threaded,
    # different batch partition (BATCH // 2 + 1
    # batches boundaries differ), unpinned (the
    # main thread) -- values only, never timed.
    alt_sum = np.uint64(0)
    alt_xor = np.uint64(0)
    alt_batch = BATCH // 2 + 1
    pos = 0
    while pos < n:
        end = min(pos + alt_batch, n)
        vals = store[idx[pos:end]]
        alt_sum = alt_sum + np.sum(vals, dtype=np.uint64)
        alt_xor = alt_xor ^ np.bitwise_xor.reduce(vals)
        pos = end
    match_partition = (int(alt_sum) == tot_sum
                        and int(alt_xor) == tot_xor)
    # Spot check: SPOT_CHECKS sampled positions,
    # summed one by one in plain Python ints,
    # compared against the numpy gather of exactly
    # the same sampled positions (two independent
    # routes to the same values).
    step = max(1, n // SPOT_CHECKS)
    sample_pos = list(range(0, n, step))[:SPOT_CHECKS]
    py_sum = 0
    for i in sample_pos:
        py_sum = (py_sum + int(store[int(idx[i])])) \
            & 0xFFFFFFFFFFFFFFFF
    np_sum = int(np.sum(
        store[idx[np.array(sample_pos, dtype=np.int64)]],
        dtype=np.uint64))
    spot_ok = (py_sum == np_sum)
    checked = len(sample_pos)
    rec["correctness"] = {
        "pass": bool(match_partition and spot_ok),
        "recompute_different_partition_match":
            bool(match_partition),
        "spot_checks_compared": checked,
        "spot_check_pass": bool(spot_ok),
        "note": ("checksum from the timed code path "
                 "vs an independent recomputation "
                 "with a different batch partition, "
                 "plus one-by-one spot checks; a "
                 "failed gate withholds timing from "
                 "the verdict")}
    if not rec["correctness"]["pass"]:
        rec["timing_withheld"] = ("correctness gate "
                                  "failed; arm not "
                                  "timed for the verdict")
        return rec
    times = []
    for _ in range(REPS):
        times.append(one_pass())
        errs2 = [e for e in errors if e]
        if errs2:
            rec["timing_withheld"] = (
                "worker thread errors during timed "
                "repeats: %s" % "; ".join(errs2))
            rec["repeat_seconds_partial"] = times
            return rec
    rec["repeat_seconds"] = times
    med = median(times)
    rec["median_seconds"] = med
    rec["queries_per_rep"] = QUERIES_PER_REP
    rec["per_query_ns"] = med / QUERIES_PER_REP * 1e9
    rec["queries_per_s"] = QUERIES_PER_REP / med
    return rec


def main():
    env_dir = sys.argv[1]
    out_path = sys.argv[2]
    run_dir = Path(sys.argv[3])
    log("vcache fair test child env_dir=%s" % env_dir)
    log("run dir: %s" % run_dir)
    state = {"env_dir": env_dir,
             "run_dir": str(run_dir),
             "gil_caveat": GIL_CAVEAT,
             "sizes": {}, "ship": None,
             "catalog_entry": None,
             "catalog_candidate": None}

    def save():
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1)
        os.replace(tmp, out_path)

    def walled(reason):
        state["fatal"] = reason
        state["verdict"] = "WALLED: %s" % reason
        save()
        log("RESULT: %s" % state["verdict"])
        return 0

    save()

    # ---------- stage 1: numpy + topology --------
    try:
        import numpy as np
    except Exception as e:
        return walled("numpy import failed in the "
                      "child interpreter (%s): %r -- "
                      "the tight batch-vectorized "
                      "resolver cannot run, and a "
                      "pure-Python per-query loop is "
                      "the November failure mode, not "
                      "evidence" % (sys.executable, e))
    state["numpy_version"] = np.__version__
    state["child_python"] = sys.executable
    state["child_python_version"] = sys.version.split()[0]
    log("numpy %s (child python %s)"
        % (np.__version__, sys.executable))
    topo = discover_topology(np)
    state["topology"] = topo
    for x in topo.get("l3_entries", []):
        log("  L3 entry: %d bytes, mask %s, LPs %s"
            % (x["size_bytes"], x["mask_hex"], x["lps"]))
    log("  topology checks: %s -> established=%s"
        % (topo.get("checks"), topo.get("established")))
    if topo.get("error"):
        log("  topology error: %s" % topo["error"])
    save()
    progress(1, 7, "topology-established-%s"
             % topo.get("established"))

    # ---------- stage 2: overhead control --------
    # Identical query path, L1-resident store. Its
    # per-query time is the query-path overhead,
    # reported next to every arm.
    rng_c = np.random.default_rng(QUERY_SEED + 7)
    ctrl_store = np.frombuffer(
        np.random.default_rng(STORE_SEED + 7).bytes(
            CTRL_ENTRIES * 8), dtype=np.uint64).copy()
    ctrl_idx = rng_c.integers(
        0, CTRL_ENTRIES,
        size=BATCH * CTRL_BATCHES_PER_REP, dtype=np.int64)
    ctrl_times = []
    ctrl_sum = None
    for r in range(CTRL_REPS + 1):
        t0 = time.perf_counter()
        s, x = resolve_range(
            np, ctrl_store, ctrl_idx, 0, len(ctrl_idx))
        el = time.perf_counter() - t0
        if ctrl_sum is None:
            ctrl_sum = (s, x)
        if r > 0:
            ctrl_times.append(el)
    ctrl_med = median(ctrl_times)
    ctrl_rec = {
        "store_bytes": CTRL_ENTRIES * 8,
        "store_entries": CTRL_ENTRIES,
        "queries_per_rep": BATCH * CTRL_BATCHES_PER_REP,
        "reps": CTRL_REPS,
        "median_seconds": ctrl_med,
        "per_query_ns": (ctrl_med
                         / (BATCH * CTRL_BATCHES_PER_REP)
                         * 1e9),
        "single_threaded": True,
        "note": ("identical gather + checksum code "
                 "path over an L1-resident store, "
                 "single main thread, no affinity "
                 "call: this is the query-path "
                 "overhead floor, reported beside "
                 "every arm; the pinned arms run "
                 "8 threads, so their aggregate "
                 "per-query figures are throughput, "
                 "not latency -- ratios between arms "
                 "at the same size are the evidence")}
    state["overhead_control"] = ctrl_rec
    log("  overhead control: %.1f ns/query "
        "(L1-resident, single thread)"
        % ctrl_rec["per_query_ns"])
    save()
    progress(2, 7, "overhead-control-done")

    # ---------- stages 3-5: the sizes ------------
    stage = 3
    for spec in SIZES:
        if deadline_hit():
            return walled("soft deadline hit before "
                          "size %s" % spec["label"])
        entries = spec["entries"]
        log("size %s: %d bytes, %d entries (%s)"
            % (spec["label"], spec["bytes"], entries,
               spec["fits"]))
        rng_s = np.random.default_rng(STORE_SEED)
        store = np.frombuffer(
            rng_s.bytes(entries * 8),
            dtype=np.uint64).copy()
        rng_q = np.random.default_rng(QUERY_SEED)
        idx = rng_q.integers(
            0, entries, size=QUERIES_PER_REP, dtype=np.int64)
        srec = {"bytes": spec["bytes"],
                "entries": entries,
                "fits": spec["fits"],
                "arms": {}}
        arms = []
        if topo.get("established"):
            arms.append(("vcache_pinned",
                         int(topo["vcache_ccd"]["mask"])))
            arms.append(("plain_pinned",
                         int(topo["plain_ccd"]["mask"])))
        else:
            srec["pinned_arms_not_run"] = (
                "CCD topology not established with "
                "evidence (checks: %s; error: %s); "
                "pinned arms are not run and no CCD "
                "assignment is guessed"
                % (topo.get("checks"), topo.get("error")))
            log("  %s" % srec["pinned_arms_not_run"])
        arms.append(("unpinned_control", None))
        for arm_label, mask in arms:
            if deadline_hit():
                return walled("soft deadline hit in "
                              "size %s arm %s"
                              % (spec["label"], arm_label))
            log("  arm %s (mask %s)"
                % (arm_label,
                   hex(mask) if mask is not None else "none"))
            arec = run_arm(np, store, idx, mask, arm_label)
            arec["overhead_control_per_query_ns"] = \
                ctrl_rec["per_query_ns"]
            arec["overhead_control_caveat"] = \
                ctrl_rec["note"]
            arec["gil_caveat"] = GIL_CAVEAT
            srec["arms"][arm_label] = arec
            if arec.get("per_query_ns") is not None:
                log("    %s: %.2f ns/query median "
                    "(correctness %s, pinned %s)"
                    % (arm_label, arec["per_query_ns"],
                       arec["correctness"]["pass"],
                       arec.get("all_threads_pinned")))
            else:
                log("    %s: not timed (%s)"
                    % (arm_label,
                       arec.get("timing_withheld")))
            save()
        # Ratios, only from recorded medians of
        # correctness-passed, fully pinned arms.
        def credited(name):
            a = srec["arms"].get(name) or {}
            if a.get("per_query_ns") is None:
                return None
            if not (a.get("correctness") or {}).get("pass"):
                return None
            if name != "unpinned_control" \
                    and a.get("all_threads_pinned") is not True:
                return None
            return a["per_query_ns"]
        v = credited("vcache_pinned")
        p = credited("plain_pinned")
        u = credited("unpinned_control")
        ratios = {"vcache_ns": v, "plain_ns": p,
                  "unpinned_ns": u}
        if v is not None and p is not None and v > 0:
            ratios["plain_over_vcache"] = p / v
        if v is not None and u is not None and v > 0:
            ratios["unpinned_over_vcache"] = u / v
        if p is not None and u is not None and p > 0:
            ratios["unpinned_over_plain"] = u / p
        srec["ratios"] = ratios
        state["sizes"][spec["label"]] = srec
        save()
        progress(stage, 7, "size-%s-done" % spec["label"])
        stage += 1
        del store, idx

    # ---------- stage 6: verdict -----------------
    def fmt(x):
        return ("%.2f" % x) if x is not None else "not-run"

    parts = []
    for spec in SIZES:
        r = (state["sizes"].get(spec["label"]) or {}
             ).get("ratios") or {}
        parts.append(
            "%s: V-Cache %s ns/query, plain %s, "
            "unpinned %s, plain/V-Cache ratio %s"
            % (spec["label"], fmt(r.get("vcache_ns")),
               fmt(r.get("plain_ns")),
               fmt(r.get("unpinned_ns")),
               ("%.3f" % r["plain_over_vcache"])
               if r.get("plain_over_vcache") is not None
               else "not-run"))
    disc = (state["sizes"].get("64MiB") or {}).get("ratios") or {}
    ratio = disc.get("plain_over_vcache")
    if not topo.get("established"):
        head = ("PINNED ARMS NOT RUN: the CCD split "
                "could not be established with "
                "runtime evidence (checks: %s), so "
                "no V-Cache claim is made; the "
                "unpinned controls ran as a harness "
                "check only. " % (topo.get("checks"),))
    elif ratio is None:
        head = ("DISCRIMINATING SIZE INCOMPLETE: at "
                "64 MiB a pinned arm was not credited "
                "(correctness or pinning gate), so "
                "no V-Cache verdict is drawn at the "
                "discriminating size. ")
    elif ratio >= WIN_BAND:
        head = ("V-CACHE FASTER AT 64 MiB: plain / "
                "V-Cache per-query ratio %.3f at the "
                "discriminating size, with pinning, "
                "the tight resolver, and real memory "
                "traffic all in. " % ratio)
    elif ratio <= 1.0 / WIN_BAND:
        head = ("PLAIN CCD FASTER AT 64 MiB: plain "
                "/ V-Cache per-query ratio %.3f at "
                "the discriminating size, with all "
                "three November corrections in. "
                % ratio)
    else:
        head = ("NO DIFFERENCE AT 64 MiB: plain / "
                "V-Cache per-query ratio %.3f at the "
                "discriminating size, with pinning, "
                "the tight resolver, and real memory "
                "traffic all in -- a real null, "
                "unlike November's. " % ratio)
    state["verdict"] = head + "; ".join(parts) + (
        ". " + GIL_CAVEAT + " Overhead control "
        "(identical query path, L1-resident store, "
        "single thread): %.1f ns/query."
        % ctrl_rec["per_query_ns"])
    save()
    log("RESULT: %s" % state["verdict"])
    progress(6, 7, "verdict-done")
    progress(7, 7, "done")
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
    log("=== V-CACHE FAIR TEST: Ryzen 9 9900X3D "
        "CCD L3 -- item E11 ===")
    log("  Question: does a cache-sized hot working "
        "set run faster pinned to the V-Cache CCD "
        "(96 MB L3) than pinned to the plain CCD "
        "(32 MB L3)? Arms per size (36 / 64 / 289 "
        "MiB): pinned V-Cache / pinned plain / "
        "unpinned control. The CCD split is "
        "discovered at runtime with evidence, never "
        "hardcoded; the resolver is a batch-"
        "vectorized numpy gather with a measured "
        "L1-resident overhead control; every arm is "
        "correctness-gated before timing. Verdict "
        "bars are stated in the file header before "
        "any measurement.")
    progress(0, TOTAL_STAGES, "start")

    # ---- stage 1: LM Studio gate (fail-closed) ----
    lm_status, lm_detail = lm_loaded_models()
    if lm_status != "clear":
        verdict = ("WALLED: LM Studio gate: %s: %s"
                   % (lm_status, lm_detail))
        log("ABORT: %s" % verdict)
        emit_result({"item": "E11",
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
    child_py, tried_pys = pick_child_python()
    env_info = print_env_header(child_py, tried_pys)
    GPU_STATE_START = log_gpu_state("start")
    progress(2, TOTAL_STAGES, "env-header-done")

    # ---- stage 3: launch the child ----------------
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    child_path = RUN_DIR / "vcache_fair_test_child.py"
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    out_path = RUN_DIR / "vcache-fair-test-results.json"
    log("run dir: %s" % RUN_DIR)
    log("+ %s %s" % (child_py, child_path))
    progress(3, TOTAL_STAGES, "child-launching")
    rc = None
    child_out = ""
    timed_out = False
    try:
        p = subprocess.run(
            [str(child_py), str(child_path),
             str(RUN_DIR), str(out_path),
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
        verdict = ("WALLED: child timed out after "
                   "%d s; partial results (if any) "
                   "are in %s" % (CHILD_TIMEOUT_S,
                                  out_path))
        emit_result({"item": "E11", "status": "blocked",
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
        topo = state.get("topology") or {}
        log("topology established: %s (checks: %s)"
            % (topo.get("established"),
               topo.get("checks")))
        oc = state.get("overhead_control") or {}
        if oc.get("per_query_ns") is not None:
            log("  overhead control: %.1f ns/query "
                "(L1-resident store, identical query "
                "path)" % oc["per_query_ns"])
        for label in ("36MiB", "64MiB", "289MiB"):
            srec = (state.get("sizes") or {}).get(label) or {}
            r = srec.get("ratios") or {}
            log("  %s: V-Cache %s ns/query, plain %s, "
                "unpinned %s, plain/V-Cache %s"
                % (label, r.get("vcache_ns"),
                   r.get("plain_ns"),
                   r.get("unpinned_ns"),
                   r.get("plain_over_vcache")))
            if srec.get("pinned_arms_not_run"):
                log("    pinned arms not run: %s"
                    % srec["pinned_arms_not_run"])
        if state.get("verdict"):
            log("verdict: %s" % state["verdict"])
        if state.get("fatal"):
            log("fatal: %s" % state["fatal"])
        log("results: %s" % out_path)
    verdict = (state or {}).get(
        "verdict",
        "WALLED: child produced no verdict "
        "(exit %s)" % rc)
    status = "done"
    if (state or {}).get("fatal"):
        status = "blocked"
    elif not (state or {}).get("verdict"):
        status = "failed"
    summary = {"item": "E11", "status": status,
               "verdict": verdict,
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
        summary["gil_caveat"] = state.get("gil_caveat")
        summary["topology"] = state.get("topology")
        summary["overhead_control"] = state.get(
            "overhead_control")
        summary["sizes"] = state.get("sizes")
        summary["numpy_version"] = state.get(
            "numpy_version")
    emit_result(summary)
    progress(6, TOTAL_STAGES, "done")
    log("=== V-CACHE FAIR TEST DONE (status=%s) ==="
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
                "item": "E11", "status": "blocked",
                "verdict": ("WALLED: parent crashed "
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
