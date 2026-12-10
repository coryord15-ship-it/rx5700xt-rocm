# int4-fused-gemm-v2.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) SPEED
# SET item S2 -- INT4 FUSED GEMM v2: a TILED
# hand-written HIP kernel (shared-memory staging
# with in-kernel nibble unpack + register
# blocking) that keeps INT4-packed operands packed
# in global memory. Library candidate #6 under the
# project's capability-parity principle (Cory,
# Dec 9, 2026).
#
# TILE GEOMETRY (stated up front, mirrored as
# constants in the kernel source):
#   - Workgroup tile of C: 64 x 64
#     (I42_TILE_M x I42_TILE_N).
#   - K-tile step: 32 values (I42_TILE_K); A/B
#     tiles are staged through shared memory
#     (LDS) once per K step, and the nibble unpack
#     happens DURING the staging load -- packed
#     bytes stay packed in global memory, LDS
#     holds unpacked INT8 values.
#   - Workgroup: 256 threads (I42_THREADS),
#     arranged as a 16 x 16 thread tile.
#   - Register blocking: each thread computes a
#     4 x 4 micro-tile (I42_MICRO_M x I42_MICRO_N)
#     with INT32 accumulators held in registers.
#   - Staging loads: each thread loads 4
#     consecutive packed bytes per operand tile;
#     when the global address is 4-byte aligned
#     and all 4 bytes are in bounds, the load is a
#     single uint32 load (8 INT4 values), else
#     guarded scalar byte loads (out-of-range
#     bytes stage as zero, which contributes 0 to
#     the INT32 sum, so edge tiles stay exact).
#
# WHY THIS JOB EXISTS: item 4e (job
# 20261209-114459-int4-gemm-probe, DONE) proved
# INT4 GEMM works EMULATED on gfx1010 -- packed
# INT4 storage unpacked HOST-side to INT8, then
# rocBLAS gemm_ex INT8 in / INT32 out, EXACT vs
# the int64 reference, GEMM-only 5.18-5.33 TOPS at
# M=320/576/1024/2048 (N=K=4096) -- but the host
# unpack costs 48.0-79.5 ms per shape, so the
# emulated route's true end-to-end cost is unpack
# + GEMM. Item 9 (job 20261209-124442-int4-fused-
# gemm, DONE, library #4) shipped a v1 fused
# kernel with in-kernel unpack, EXACT, but one
# thread per output element with no shared
# memory / tiling: only 0.103-0.105 TOPS, i.e.
# end-to-end 0.48x / 0.31x / 0.22x / 0.14x of the
# emulated route at M=320/576/1024/2048. S2's
# target is to beat the emulated route END-TO-END
# with the tiled redesign above. The host-unpack
# cost is the target. There is NO speed gate and
# no tuned threshold: the verdict states plainly,
# per shape, whether v2 beats the emulated route
# end-to-end, either way.
#
# HONEST COMPARISON DISCIPLINE (this run): the
# emulated route is RE-MEASURED in this same job
# (host unpack ms + INT8 gemm_ex TOPS, item
# 4c/4e's proven ctypes rocBLAS route) so the
# headline comparison is same-job, same-card,
# same-clock-state. Item 4e's originals AND item
# 9's v1 originals are ALSO carried verbatim in
# RESULT_JSON for cross-job context; they are
# never substituted for the same-job numbers.
#
# PACKING CONVENTION (matched EXACTLY to items
# 4e/9): values are integers in INT4 range
# [-8, 7]; BOTH operands packed 2-per-byte --
# A (M x K) packed along K, B (K x N) packed
# along N; low nibble = even index, high nibble =
# odd index; each nibble is the two's-complement
# low 4 bits of the value (v & 0xF), sign-extended
# back from 4 bits on unpack (nibble >= 8 means
# value = nibble - 16). The host pack/unpack
# roundtrip is asserted in-script before the
# kernel is trusted with the packed bytes.
#
# WHAT THIS JOB DOES, in stages (mirrors item 9's
# proven structure):
#   Stage 0 (child): TOOLCHAIN CHECK FIRST, with
#     evidence (bounded hipcc search, --version,
#     compiler evidence). If hipcc is genuinely
#     absent: verdict "blocked: hipcc not
#     available" WITH the searched locations,
#     remaining stages not-run, RESULT_JSON still
#     emits. Nothing is downloaded.
#   Stage 1 (child): THE KERNEL. Embedded HIP C++
#     (KERNEL_CODE) written to the run folder,
#     compiled by hipcc -shared
#     --offload-arch=gfx1010 -O2 into a DLL
#     exporting a plain extern "C" host launcher.
#     Artifact verified two ways: DLL bytes
#     scanned for the gfx1010 fatbin marker, and
#     the functional gate -- a smoke launch on the
#     device pinned as gfx1010.
#   Stage 2 (child): CORRECTNESS, EXACT GATE
#     FIRST, before any timing: max_abs_diff == 0
#     vs the int64 reference over the INT4 values
#     at 256x256x256 and 320x4096x4096. Any
#     mismatch = FAIL: no timing, no ship,
#     catalog_entry None.
#   Stage 3 (child): TIMING at M=320/576/1024/
#     2048, N=K=4096: (a) v2 kernel end-to-end --
#     the timed region is the gemm_into call with
#     caller-supplied pre-allocated output and
#     packed inputs already resident on the
#     device (no host unpack, no H2D copies, no
#     allocation inside the timed region; the
#     gemm_into code path performs no output
#     allocation, so the pre-allocated claim is
#     true of the code); (b) the emulated route
#     re-measured in the same job (host unpack
#     timed on the host wall clock, median of 5;
#     INT8 gemm_ex timed with HIP events, item
#     4e's discipline); (c) per-shape verdict:
#     does v2's end-to-end beat the same-job
#     emulated end-to-end (unpack + gemm)?
#   Stage 4 (child): DELIVERABLE, gated. ONLY on
#     the exact gate passing: the loader module
#     (gfx1010_int4_v2.py, MODULE_CODE -- the
#     exact text tested from the run folder) AND
#     the compiled DLL (gfx1010_int42.dll) ship
#     into the gfx1010 venv's site-packages under
#     the items 8/9/S1 ship discipline (in-venv
#     commonpath resolution with NO fallback,
#     pre-write commonpath re-verification, an
#     existing different-content file is NEVER
#     overwritten, post-copy SHA-256
#     verification), and a catalog_entry for
#     library-catalog.md entry #6 is emitted in
#     RESULT_JSON. The DISTINCT names are
#     deliberate: v1's pair (gfx1010_int4.py /
#     gfx1010_int4.dll) is already in
#     site-packages with different content and
#     must never be overwritten; the v2 DLL also
#     exports DISTINCT symbols (gfx1010_int42_*)
#     so both DLLs can be loaded in one process
#     without symbol collision. On correctness
#     FAIL nothing ships and catalog_entry is
#     None -- gated in BOTH child and parent.
#
# LOAD ROUTE (chosen, stated up front): ctypes --
# the same proven route as items 8/9. The child
# imports the loader module from the run folder;
# the module loads gfx1010_int42.dll with
# ctypes.CDLL and calls its extern "C" host
# launcher with raw device pointers taken from
# torch tensors on the verified gfx1010 device,
# on torch's current HIP stream. If the DLL
# cannot be loaded or the smoke launch fails,
# that is a recorded blocked outcome with
# evidence -- the kernel is never silently
# re-implemented in torch ops. (The emulated
# comparison route is separate: item 4e's raw
# HIP + rocBLAS ctypes route, with its own
# device pinning cross-checked against the
# torch-pinned index; a mismatch records the
# emulated re-measure as not-run with evidence
# rather than risking the wrong card.)
#
# DEVICE GATE: a device qualifies only if its
# name contains "5700" AND its gcnArchName is
# exactly "gfx1010" OR starts with "gfx1010:"
# (this card reports "gfx1010:xnack-"). The gate
# runs in BOTH the child (before any measuring)
# and the loader module (before any launch), and
# the emulated route's raw-HIP gate must agree.
# Fail closed otherwise. Indexes never assumed.
#
# OVERFLOW DISCIPLINE: INT32 accumulation. Each
# product of two INT4 values in [-8, 7] has
# |product| <= 64 (worst case (-8)*(-8) = 64), so
# K = 4096 bounds |sum| <= 4096 * 64 = 262144,
# far inside INT32. The launcher still rejects
# any K whose worst-case sum could approach
# INT32 limits (64 * K must stay under
# 2,000,000,000).
#
# House rules: full documentation standard
# (environment header: ROCm/torch versions,
# driver, venv, GPU name+arch, hipcc version +
# compiler evidence, input file names AND sizes;
# GPU clock + power state at start and end,
# reported in-band as unavailable if no SMI tool
# yields data, never faked); LM Studio gate
# fail-closed (no loaded model during benches;
# clear ONLY on a well-formed 200 listing no
# loaded model, or a definitive connection-
# refused on 127.0.0.1:1298); PROGRESS lines
# (label/done/total/value); no process killing
# (children run ONLY via subprocess.run with
# timeouts -- the parent never uses Popen);
# compile time bounded by its own timeout; a
# soft deadline in the child keeps the whole job
# well under the 7200 s Joe Link agent hard cap
# (parent child timeout 4500 s, child soft
# deadline 4200 s, compile timeout 900 s); no
# writes outside this job's run folder plus the
# conditional site-packages ship (module + DLL,
# correctness-gated); argv-form subprocess only,
# stdin DEVNULL for children; stdlib-only
# parent; ASCII only.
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
TOTAL_STAGES = 8
CHILD_TIMEOUT_S = 4500
START = time.time()
GPU_STATE_START = None

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
TEST_ROOT = BASE / "gfx1010-test"
TEST_VENV = TEST_ROOT / "venv-gfx1010"
RUN_DIR = TEST_ROOT / ("run-int4fusedv2-" + time.strftime("%Y%m%d-%H%M%S"))
MODULE_NAME = "gfx1010_int4_v2.py"
KERNEL_NAME = "gfx1010_int4_v2.hip.cpp"
DLL_NAME = "gfx1010_int42.dll"

CANDIDATE_VENVS = [
    BASE / "venv-rocm10",
    TEST_VENV,
    BASE / "igpu-test" / "venv-igpu",
]

HIPCC_CANDIDATE_RELS = [
    r"Lib\site-packages\_rocm_sdk_core\bin\hipcc.exe",
    r"Lib\site-packages\_rocm_sdk_core\bin\hipcc.bat",
    r"Scripts\hipcc.exe",
    r"Scripts\hipcc.bat",
]


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=int4-fused-gemm-v2 done=%d "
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
# Item 8/9's fixed fail-closed version (item 3b).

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
    log("  hipcc existence probe (bounded, "
        "parent-side; the child's stage 0 records "
        "--version + compiler evidence):")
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
    log("  expected GPU: AMD Radeon RX 5700 XT "
        "(gfx1010, RDNA1) -- the card under test. "
        "The child verifies it by NAME + gcnArchName "
        "(gfx1010 or gfx1010:<features>) before any "
        "measuring and fails closed otherwise; "
        "indexes are never assumed.")
    log("  run dir (writable): %s" % RUN_DIR)
    log("  conditional ship targets (ONLY if the "
        "exact correctness gate passes): <gfx1010 "
        "venv site-packages>\\%s and \\%s"
        % (MODULE_NAME, DLL_NAME))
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
            "item": "S2-speed-int4-fused-v2",
            "status": "blocked",
            "verdict": ("not-run: RESULT_JSON serialise "
                        "error in parent")}))
    except Exception:
        print("RESULT_JSON status=blocked "
              "verdict=not-run: emit_result failed",
              flush=True)



# ---------------- the kernel source ----------------
# This exact text is written by the parent into the
# job run folder as gfx1010_int4_v2.hip.cpp, compiled
# there by the child with hipcc --offload-arch=
# gfx1010 into gfx1010_int42.dll, and the loader
# module below calls its extern "C" host launcher.
# Export symbols are gfx1010_int42_* (DISTINCT from
# v1's gfx1010_int4_*) so both DLLs can coexist.

KERNEL_CODE = r"""
// gfx1010_int4_v2.hip.cpp -- TILED fused INT4-packed
// GEMM with IN-KERNEL unpack for the RX 5700 XT
// (gfx1010, RDNA1), v2 (SPEED SET item S2).
// Project library candidate #6 (rolling queue).
//
// PACKING (items 4e/9 convention, matched exactly):
// values are integers in [-8, 7]; BOTH operands
// are packed 2-per-byte along their LAST axis.
// A is M x K, packed along K: A_packed is
// M x (K/2) bytes; byte A_packed[m][k>>1] holds
// A[m][k] with k even in its LOW nibble and A[m][k]
// with k odd in its HIGH nibble. B is K x N, packed
// along N: B_packed is K x (N/2) bytes; byte
// B_packed[k][n>>1] holds B[k][n] with n even in
// its LOW nibble and B[k][n] with n odd in its
// HIGH nibble. Each nibble is the two's-complement
// low 4 bits of the value (v & 0xF); unpacking
// sign-extends from 4 bits (nibble >= 8 means
// value = nibble - 16).
//
// TILE GEOMETRY (the v2 redesign; v1 was one
// thread per output element, no shared memory):
//   - Workgroup tile of C: TILE_M x TILE_N
//     = 64 x 64.
//   - K step: TILE_K = 32 values. Per K step, the
//     A tile (64 x 32 values, from 64 x 16 packed
//     bytes) and the B tile (32 x 64 values, from
//     32 x 32 packed bytes) are staged through
//     shared memory (LDS); the nibble unpack
//     happens DURING the staging load, so global
//     memory only ever holds / moves packed bytes
//     and LDS holds unpacked INT8 values.
//   - Workgroup: 256 threads as a 16 x 16 thread
//     tile; each thread computes a MICRO_M x
//     MICRO_N = 4 x 4 micro-tile of C with INT32
//     accumulators in registers (16 per thread).
//   - Staging loads: 1024 packed bytes per operand
//     tile / 256 threads = 4 consecutive packed
//     bytes per thread. When the thread's global
//     address is 4-byte aligned AND all 4 bytes
//     are in bounds, the 4 bytes are fetched with
//     ONE uint32 load (8 INT4 values); otherwise
//     guarded scalar byte loads are used and
//     out-of-range bytes stage as 0 (a zero value
//     contributes 0 to the sum, so partial edge
//     tiles -- M, N or K not a multiple of the
//     tile geometry -- stay exact). The 4 bytes a
//     thread loads never cross a packed-row
//     boundary: A's packed segment per K step is
//     16 bytes (16 % 4 == 0) and B's packed row
//     segment per tile is 32 bytes (32 % 4 == 0),
//     and each thread's start offset is a multiple
//     of 4 within its row segment.
//   - LDS layout: sA is [TILE_M][TILE_K + 1] and
//     sB is [TILE_K][TILE_N + 1] signed char; the
//     +1 padding breaks the stride pattern that
//     would otherwise make the compute phase's
//     column reads (sA[row][kk] across the 16
//     thread rows, sB[kk][col] across a row) hit
//     the same LDS banks in lockstep.
//   - Sync discipline: exactly two __syncthreads()
//     per K step -- one after staging (no thread
//     computes from LDS until every staged value
//     is visible) and one after compute (no thread
//     overwrites LDS for the next K step until
//     every thread has finished reading it). All
//     256 threads reach both barriers on every K
//     step: the staging and compute loops have no
//     data-dependent early exit, and the only
//     bounds guards are INSIDE the loads/stores,
//     never around a barrier.
//   - INT32 accumulate: |term| <= 64 and the
//     launcher rejects any K with 64 * K near
//     INT32 limits, so the sum cannot overflow
//     for any accepted shape (K = 4096 bounds
//     |sum| <= 262144).
//   - C is INT32 out, row-major M x N, matching
//     items 4e/9's INT32-out GEMM contract.
#include <hip/hip_runtime.h>
#include <stdint.h>

#define I42_TILE_M 64
#define I42_TILE_N 64
#define I42_TILE_K 32
#define I42_MICRO_M 4
#define I42_MICRO_N 4
#define I42_THREADS 256
#define I42_SA_STRIDE (I42_TILE_K + 1)
#define I42_SB_STRIDE (I42_TILE_N + 1)
#define I42_A_BYTES_PER_ROW (I42_TILE_K / 2)
#define I42_B_BYTES_PER_ROW (I42_TILE_N / 2)

#ifdef _WIN32
#define I42_EXPORT __declspec(dllexport)
#else
#define I42_EXPORT
#endif

__device__ __forceinline__ int i42_unpack(
        unsigned char byte, int odd) {
    int nib = odd ? (int)(byte >> 4) : (int)(byte & 0x0F);
    return (nib >= 8) ? (nib - 16) : nib;
}

__global__ void gfx1010_int42_gemm_kernel(
        const unsigned char* __restrict__ A,
        const unsigned char* __restrict__ B,
        int* __restrict__ C,
        int M, int N, int K) {
    __shared__ signed char sA[I42_TILE_M * I42_SA_STRIDE];
    __shared__ signed char sB[I42_TILE_K * I42_SB_STRIDE];
    const int tid = (int)threadIdx.x;
    const int m0 = (int)blockIdx.y * I42_TILE_M;
    const int n0 = (int)blockIdx.x * I42_TILE_N;
    // Thread tile: 16 x 16 threads, 4 x 4 each.
    const int tm = tid >> 4;
    const int tn = tid & 15;
    const int khalf = K >> 1;
    const int nhalf = N >> 1;
    int acc[I42_MICRO_M][I42_MICRO_N];
    #pragma unroll
    for (int r = 0; r < I42_MICRO_M; r++)
        #pragma unroll
        for (int c = 0; c < I42_MICRO_N; c++)
            acc[r][c] = 0;
    for (int kt = 0; kt < K; kt += I42_TILE_K) {
        // ---- stage A tile: 64 rows x 16 packed
        // bytes; thread loads bytes [p0, p0+4) of
        // the 1024-byte tile, p0 = tid * 4.
        {
            const int p0 = tid * 4;
            const int r = p0 / I42_A_BYTES_PER_ROW;
            const int cb = p0 % I42_A_BYTES_PER_ROW;
            const int gm = m0 + r;
            const int gkb = (kt >> 1) + cb;
            unsigned char bytes[4];
            const unsigned char* src =
                A + (size_t)gm * (size_t)khalf
                  + (size_t)gkb;
            if (gm < M && gkb + 3 < khalf
                    && (((uintptr_t)src) & 3u) == 0u) {
                const unsigned int w =
                    *(const unsigned int*)src;
                bytes[0] = (unsigned char)(w & 0xFFu);
                bytes[1] = (unsigned char)(
                    (w >> 8) & 0xFFu);
                bytes[2] = (unsigned char)(
                    (w >> 16) & 0xFFu);
                bytes[3] = (unsigned char)(
                    (w >> 24) & 0xFFu);
            } else {
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    bytes[j] = (gm < M
                                && gkb + j < khalf)
                        ? src[j] : (unsigned char)0;
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const int kk = (cb + j) * 2;
                sA[r * I42_SA_STRIDE + kk] =
                    (signed char)i42_unpack(bytes[j], 0);
                sA[r * I42_SA_STRIDE + kk + 1] =
                    (signed char)i42_unpack(bytes[j], 1);
            }
        }
        // ---- stage B tile: 32 rows (k) x 32 packed
        // bytes (n); thread loads bytes [p0, p0+4)
        // of the 1024-byte tile, p0 = tid * 4.
        {
            const int p0 = tid * 4;
            const int kr = p0 / I42_B_BYTES_PER_ROW;
            const int cb = p0 % I42_B_BYTES_PER_ROW;
            const int gk = kt + kr;
            const int gnb = (n0 >> 1) + cb;
            unsigned char bytes[4];
            const unsigned char* src =
                B + (size_t)gk * (size_t)nhalf
                  + (size_t)gnb;
            if (gk < K && gnb + 3 < nhalf
                    && (((uintptr_t)src) & 3u) == 0u) {
                const unsigned int w =
                    *(const unsigned int*)src;
                bytes[0] = (unsigned char)(w & 0xFFu);
                bytes[1] = (unsigned char)(
                    (w >> 8) & 0xFFu);
                bytes[2] = (unsigned char)(
                    (w >> 16) & 0xFFu);
                bytes[3] = (unsigned char)(
                    (w >> 24) & 0xFFu);
            } else {
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    bytes[j] = (gk < K
                                && gnb + j < nhalf)
                        ? src[j] : (unsigned char)0;
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const int nn = (cb + j) * 2;
                sB[kr * I42_SB_STRIDE + nn] =
                    (signed char)i42_unpack(bytes[j], 0);
                sB[kr * I42_SB_STRIDE + nn + 1] =
                    (signed char)i42_unpack(bytes[j], 1);
            }
        }
        __syncthreads();
        // ---- compute: 4 x 4 register micro-tile.
        #pragma unroll
        for (int kk = 0; kk < I42_TILE_K; kk++) {
            int av[I42_MICRO_M];
            int bv[I42_MICRO_N];
            #pragma unroll
            for (int r = 0; r < I42_MICRO_M; r++)
                av[r] = (int)sA[(tm * I42_MICRO_M + r)
                                * I42_SA_STRIDE + kk];
            #pragma unroll
            for (int c = 0; c < I42_MICRO_N; c++)
                bv[c] = (int)sB[kk * I42_SB_STRIDE
                                + tn * I42_MICRO_N + c];
            #pragma unroll
            for (int r = 0; r < I42_MICRO_M; r++)
                #pragma unroll
                for (int c = 0; c < I42_MICRO_N; c++)
                    acc[r][c] += av[r] * bv[c];
        }
        __syncthreads();
    }
    // ---- store the micro-tile (bounds-guarded;
    // no barrier in this phase).
    #pragma unroll
    for (int r = 0; r < I42_MICRO_M; r++) {
        const int gm = m0 + tm * I42_MICRO_M + r;
        if (gm >= M) continue;
        #pragma unroll
        for (int c = 0; c < I42_MICRO_N; c++) {
            const int gn = n0 + tn * I42_MICRO_N + c;
            if (gn < N)
                C[(size_t)gm * (size_t)N
                  + (size_t)gn] = acc[r][c];
        }
    }
}

extern "C" I42_EXPORT int gfx1010_int42_abi(void) {
    return 1;
}

extern "C" I42_EXPORT const char*
gfx1010_int42_error_string(int code) {
    return hipGetErrorString((hipError_t)code);
}

// Host launcher. All pointers are HIP device
// pointers owned by the caller (torch tensors):
// A is the PACKED A (M x K/2 uint8), B is the
// PACKED B (K x N/2 uint8), C is INT32 M x N.
// stream is the caller's HIP stream handle (the
// loader passes torch's current stream), so kernel
// ordering composes with torch work. Returns 0 on
// success, else the hipError_t code. K and N must
// be even (the packing pairs along those axes).
extern "C" I42_EXPORT int gfx1010_int42_launch(
        int device,
        const void* a, const void* b, void* c,
        int M, int N, int K, void* stream) {
    if (M < 1 || N < 1 || K < 1) return (int)hipErrorInvalidValue;
    if ((K & 1) != 0 || (N & 1) != 0)
        return (int)hipErrorInvalidValue;
    if ((long long)K * 64LL > 2000000000LL)
        return (int)hipErrorInvalidValue;
    hipError_t e = hipSetDevice(device);
    if (e != hipSuccess) return (int)e;
    dim3 block(I42_THREADS);
    dim3 grid((unsigned)((N + I42_TILE_N - 1)
                         / I42_TILE_N),
              (unsigned)((M + I42_TILE_M - 1)
                         / I42_TILE_M));
    hipStream_t st = (hipStream_t)stream;
    gfx1010_int42_gemm_kernel<<<grid, block, 0, st>>>(
        (const unsigned char*)a,
        (const unsigned char*)b, (int*)c, M, N, K);
    return (int)hipGetLastError();
}
"""


# ---------------- the deliverable module ----------------
# This exact text is written by the parent into the
# job run folder as gfx1010_int4_v2.py, imported from
# there for the tests, and copied (together with
# the compiled gfx1010_int42.dll) into the venv's
# site-packages ONLY if the exact correctness gate
# passes. Distinct names from v1's pair by design.

MODULE_CODE = r"""
# gfx1010_int4_v2.py -- TILED fused INT4-packed
# GEMM with in-kernel unpack for the RX 5700 XT
# (gfx1010, RDNA1), via the hand-written HIP
# kernel in gfx1010_int42.dll (compiled by hipcc
# --offload-arch=gfx1010 from
# gfx1010_int4_v2.hip.cpp; kernel source + build
# log live in the job run folder that produced
# this module).
#
# Project library entry #6 for Cory's RX 5700 XT
# ROCm project (rolling queue SPEED SET item S2).
# Item 4e proved INT4 GEMM works EMULATED on this
# card (host-side unpack to INT8 + rocBLAS
# gemm_ex) but paid 48.0-79.5 ms of host unpack
# per shape; item 9's v1 fused kernel (library
# #4, gfx1010_int4.py / gfx1010_int4.dll -- a
# DIFFERENT module/DLL pair, never overwritten
# by this one) removed the host unpack but its
# one-thread-per-output design reached only
# 0.103-0.105 TOPS. This v2 kernel is the tiled
# redesign: 64x64 workgroup tile of C, 32-value
# K steps staged through shared memory with the
# nibble unpack during the staging load, 256
# threads, 4x4 register-blocked micro-tile per
# thread, INT32 accumulate. Proven EXACT against
# an int64 reference over the INT4 values
# (max_abs_diff 0 at 256^3 and 320x4096x4096) by
# the job that built it; its measured end-to-end
# speed vs the same-job re-measured emulated
# route is recorded in the catalog entry,
# honestly, whatever it was.
#
# PACKING (items 4e/9 convention): values in
# [-8, 7]; A (M x K) packed along K into
# M x (K/2) uint8 (low nibble = even k, high
# nibble = odd k, two's-complement v & 0xF);
# B (K x N) packed along N into K x (N/2) uint8
# (low nibble = even n, high nibble = odd n).
# Helpers pack_int4 / unpack_int4 below implement
# the host side of the same convention (numpy),
# identical to item 4e's probe functions.
#
# Interface:
#   g = Gfx1010Int4V2Gemm()   # verifies the
#       device by NAME (contains 5700) AND arch
#       (gcnArchName is gfx1010, optionally with a
#       :feature suffix, e.g. gfx1010:xnack-) via
#       torch, loads the DLL, checks its ABI;
#       fails closed otherwise, before any launch.
#   c = g.gemm(a_packed, b_packed, M, N, K)
#       a_packed: [M, K/2] uint8 on the pinned
#           device; b_packed: [K, N/2] uint8, same
#           device; M, N, K positive ints, N and K
#           even. Allocates a fresh output on every
#           call and returns that fresh [M, N] int32
#           tensor on the pinned device.
#   g.gemm_into(a_packed, b_packed, out, M, N, K)
#       Same a_packed / b_packed / M, N, K contract
#           as gemm(); out is a caller-supplied
#           [M, N] int32 contiguous tensor on the
#           pinned device. Writes the result into
#           out (NO output allocation anywhere in
#           this call path) and returns out.
#           Callers that time the kernel allocate
#           out once outside the timed region and
#           call gemm_into inside it.
#
# Requires: torch (the venv's ROCm build) and
# gfx1010_int42.dll beside this module (or at an
# explicit dll_path). The DLL's HIP runtime
# dependency is satisfied by registering the
# venv's _rocm_sdk_core bin dirs for DLL search
# before the load (torch has normally loaded
# amdhip64 already by then).
import ctypes
import glob
import os
import site as _site

import torch

_DLL_NAME = "gfx1010_int42.dll"
_ABI_EXPECTED = 1


def pack_int4(vals):
    # Host packing, item 4e's exact convention:
    # an int array of INT4-range values packed
    # 2-per-byte along its LAST axis (which must be
    # even): low nibble = even index, high nibble =
    # odd index, two's-complement nibble (v & 0xF).
    import numpy as np
    v = np.ascontiguousarray(vals, dtype=np.int8)
    if v.shape[-1] % 2 != 0:
        raise ValueError("pack axis must be even")
    u = (v.astype(np.uint8) & 0x0F)
    lo = u[..., 0::2]
    hi = u[..., 1::2]
    return (lo | (hi << 4)).astype(np.uint8)


def unpack_int4(packed, out_last):
    # Inverse of pack_int4: sign-extend each nibble
    # back to an int8 value in [-8, 7].
    import numpy as np
    p = np.ascontiguousarray(packed, dtype=np.uint8)
    lo = (p & 0x0F).astype(np.int16)
    hi = ((p >> 4) & 0x0F).astype(np.int16)
    lo = np.where(lo >= 8, lo - 16, lo)
    hi = np.where(hi >= 8, hi - 16, hi)
    out = np.empty(p.shape[:-1] + (out_last,),
                   dtype=np.int8)
    out[..., 0::2] = lo.astype(np.int8)
    out[..., 1::2] = hi.astype(np.int8)
    return out


def _register_sdk_bin_dirs():
    roots = []
    try:
        roots += _site.getsitepackages()
    except Exception:
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    roots.append(os.path.dirname(here))
    for r in roots:
        if not r:
            continue
        for d in glob.glob(
                os.path.join(r, "_rocm_sdk*", "bin")):
            if os.path.isdir(d):
                try:
                    os.add_dll_directory(d)
                except Exception:
                    pass


def _find_dll():
    here = os.path.dirname(os.path.abspath(__file__))
    p = os.path.join(here, _DLL_NAME)
    if os.path.isfile(p):
        return p
    try:
        roots = _site.getsitepackages()
    except Exception:
        roots = []
    for r in roots:
        p = os.path.join(r, _DLL_NAME)
        if os.path.isfile(p):
            return p
    return None


class Gfx1010Int4V2Gemm:
    # Verified context: the HIP device is pinned by
    # name (contains 5700) AND arch (gfx1010 or
    # gfx1010:<features>) through torch BEFORE the
    # DLL is loaded, and the DLL's ABI is checked
    # before any launch. Any failure raises; there
    # is no fallback device and no torch-ops
    # re-implementation.

    def __init__(self, dll_path=None):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "torch reports no HIP/CUDA device; "
                "refusing to run")
        self.device_index = None
        self.device_name = None
        self.arch = None
        self.devices = []
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            arch = getattr(props, "gcnArchName", None)
            self.devices.append(
                {"index": i, "name": props.name,
                 "arch": arch})
            if "5700" in props.name \
                    and (arch == "gfx1010"
                         or (isinstance(arch, str)
                             and arch.startswith(
                                 "gfx1010:"))):
                self.device_index = i
                self.device_name = props.name
                self.arch = arch
        if self.device_index is None:
            raise RuntimeError(
                "no HIP device named 5700 with arch "
                "gfx1010 (or gfx1010:<features>); "
                "refusing to use any other "
                "card (saw: %s)" % (self.devices,))
        _register_sdk_bin_dirs()
        path = dll_path or _find_dll()
        if not path or not os.path.isfile(path):
            raise RuntimeError(
                "%s not found beside the module or "
                "in site-packages" % _DLL_NAME)
        self.dll_path = os.path.abspath(path)
        lib = ctypes.CDLL(self.dll_path)
        VP = ctypes.c_void_p
        lib.gfx1010_int42_abi.restype = ctypes.c_int
        lib.gfx1010_int42_abi.argtypes = []
        lib.gfx1010_int42_error_string.restype = \
            ctypes.c_char_p
        lib.gfx1010_int42_error_string.argtypes = \
            [ctypes.c_int]
        lib.gfx1010_int42_launch.restype = ctypes.c_int
        lib.gfx1010_int42_launch.argtypes = [
            ctypes.c_int, VP, VP, VP,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            VP]
        self._lib = lib
        abi = lib.gfx1010_int42_abi()
        if abi != _ABI_EXPECTED:
            raise RuntimeError(
                "gfx1010_int42.dll ABI %s, expected %s"
                % (abi, _ABI_EXPECTED))
        self.abi = abi

    def _err(self, rc):
        try:
            s = self._lib.gfx1010_int42_error_string(rc)
            return s.decode("utf-8", "replace") \
                if s else "unknown"
        except Exception:
            return "unknown"

    def _check_packed(self, t, name, rows, cols_bytes):
        if not isinstance(t, torch.Tensor):
            raise TypeError("%s is not a torch tensor"
                            % name)
        if t.dtype != torch.uint8:
            raise TypeError(
                "%s must be uint8 (packed INT4), got %s"
                % (name, t.dtype))
        if not t.is_cuda:
            raise TypeError("%s is not on a HIP device"
                            % name)
        idx = t.device.index
        if idx is None:
            idx = torch.cuda.current_device()
        if idx != self.device_index:
            raise RuntimeError(
                "%s is on device %s, not the pinned "
                "gfx1010 device %s"
                % (name, idx, self.device_index))
        if tuple(t.shape) != (rows, cols_bytes):
            raise ValueError(
                "%s must be [%d, %d] packed bytes, got "
                "shape %s"
                % (name, rows, cols_bytes,
                   tuple(t.shape)))

    def _check_out(self, out, M, N):
        if not isinstance(out, torch.Tensor):
            raise TypeError("out is not a torch tensor")
        if out.dtype != torch.int32:
            raise TypeError(
                "out must be int32, got %s"
                % (out.dtype,))
        if not out.is_cuda:
            raise TypeError("out is not on a HIP device")
        idx = out.device.index
        if idx is None:
            idx = torch.cuda.current_device()
        if idx != self.device_index:
            raise RuntimeError(
                "out is on device %s, not the pinned "
                "gfx1010 device %s"
                % (idx, self.device_index))
        if tuple(out.shape) != (M, N):
            raise ValueError(
                "out must be [%d, %d], got shape %s"
                % (M, N, tuple(out.shape)))
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")

    def gemm_into(self, a_packed, b_packed, out,
                  M, N, K):
        M = int(M)
        N = int(N)
        K = int(K)
        if M < 1 or N < 1 or K < 1:
            raise ValueError("M, N, K must be positive")
        if K % 2 != 0 or N % 2 != 0:
            raise ValueError(
                "K and N must be even (the packing "
                "pairs values along K for A and along "
                "N for B)")
        self._check_packed(a_packed, "a_packed", M,
                           K // 2)
        self._check_packed(b_packed, "b_packed", K,
                           N // 2)
        self._check_out(out, M, N)
        a_packed = a_packed.contiguous()
        b_packed = b_packed.contiguous()
        stream = torch.cuda.current_stream(
            self.device_index).cuda_stream
        rc = self._lib.gfx1010_int42_launch(
            self.device_index,
            ctypes.c_void_p(a_packed.data_ptr()),
            ctypes.c_void_p(b_packed.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            M, N, K, ctypes.c_void_p(int(stream)))
        if rc != 0:
            raise RuntimeError(
                "gfx1010_int42_launch rc=%d (%s)"
                % (rc, self._err(rc)))
        return out

    def gemm(self, a_packed, b_packed, M, N, K):
        # Allocating convenience wrapper: allocates
        # a fresh output on every call, then delegates
        # to gemm_into (which validates all inputs,
        # including the fresh output, before launch).
        M = int(M)
        N = int(N)
        K = int(K)
        if M < 1 or N < 1 or K < 1:
            raise ValueError("M, N, K must be positive")
        if K % 2 != 0 or N % 2 != 0:
            raise ValueError(
                "K and N must be even (the packing "
                "pairs values along K for A and along "
                "N for B)")
        self._check_packed(a_packed, "a_packed", M,
                           K // 2)
        self._check_packed(b_packed, "b_packed", K,
                           N // 2)
        dev = torch.device("cuda", self.device_index)
        out = torch.empty((M, N), dtype=torch.int32,
                          device=dev)
        return self.gemm_into(a_packed, b_packed,
                              out, M, N, K)
"""


# ---------------- the child ----------------
# Runs INSIDE the gfx1010 venv (torch available).
# Stage 0 toolchain -> stage 1 compile -> stage 1b
# load + smoke -> stage 2 exact correctness ->
# stage 3 timing (v2 kernel + same-job emulated
# re-measure) -> stage 4 gated ship + catalog.
# Writes its results JSON after every stage;
# verdicts on every exit path.

CHILD_CODE = r"""
# int4fusedv2_child.py -- child of
# int4-fused-gemm-v2.py (SPEED SET item S2). Runs
# inside the gfx1010 venv.
import ctypes
import glob
import hashlib
import importlib.util
import json
import os
import shutil
import site
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SEED = 20261209
SOFT_DEADLINE_S = 4200
COMPILE_TIMEOUT_S = 900
TOOL_TIMEOUT_S = 120

# THE EXACT GATE, stated up front: the fused v2
# kernel must reproduce the int64 reference
# computed over the INT4 values EXACTLY
# (max_abs_diff == 0) at BOTH correctness shapes
# before any timing runs. No tolerance to tune:
# integer math is exact or it is wrong.
CORRECTNESS_SHAPES = [(256, 256, 256),
                      (320, 4096, 4096)]

# Timing shapes: M swept, N = K = 4096 (items
# 4e/9's sweep shapes, apples to apples).
TIMING_MS = [320, 576, 1024, 2048]
TIMING_N = 4096
TIMING_K = 4096
TIMING_WARMUP = 10
TIMING_REPS = 15

# Item 4e's emulated route, ORIGINAL numbers from
# job 20261209-114459-int4-gemm-probe (Dec 9,
# 2026), carried verbatim for cross-job context:
# per M (N=K=4096): GEMM median ms, GEMM TOPS,
# host unpack median ms. The emulated end-to-end
# is gemm_ms + unpack_ms. These are CONTEXT only;
# the headline comparison uses this job's own
# re-measurement (records_timing emulated fields).
ITEM4E_ORIGINALS = {
    320: {"gemm_ms": 2.0732666651407876,
          "gemm_tops": 5.178985617496947,
          "unpack_ms": 47.99962043762207},
    576: {"gemm_ms": 3.706000010172526,
          "gemm_tops": 5.215151856165335,
          "unpack_ms": 54.00228500366211},
    1024: {"gemm_ms": 6.485833485921224,
           "gemm_tops": 5.297659652006881,
           "unpack_ms": 64.01586532592773},
    2048: {"gemm_ms": 12.88943354288737,
           "gemm_tops": 5.331458245030534,
           "unpack_ms": 79.50592041015625},
}
ITEM4E_JOB = "20261209-114459-int4-gemm-probe"

# Item 9's v1 fused kernel, ORIGINAL numbers from
# job 20261209-124442-int4-fused-gemm (Dec 9,
# 2026), carried verbatim: per M (N=K=4096) the
# v1 kernel's median ms and TOPS (one thread per
# output element, no shared memory / tiling).
ITEM9_ORIGINALS = {
    320: {"fused_kernel_ms": 103.94670104980469,
          "fused_tops": 0.10329734500044699},
    576: {"fused_kernel_ms": 184.16461181640625,
          "fused_tops": 0.10494607319709957},
    1024: {"fused_kernel_ms": 326.99609375,
           "fused_tops": 0.10507690772070577},
    2048: {"fused_kernel_ms": 651.85400390625,
           "fused_tops": 0.10542157649442507},
}
ITEM9_JOB = "20261209-124442-int4-fused-gemm"

# rocBLAS / HIP constants for the emulated
# re-measure (item 4e's proven values, copied --
# the enum values were read from the installed
# headers by item 4e's probe, never guessed here).
ROC_I8_R = 160
ROC_I32_R = 162
ROC_OP_N = 111
ROC_ALGO_STD = 0
HIPM_H2D = 1
HIPM_D2H = 2

T0 = time.time()


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=int4-fused-gemm-v2 done=%d "
          "total=%d value=%s" % (done, total, value),
          flush=True)


def deadline_hit():
    return time.time() - T0 > SOFT_DEADLINE_S


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_capture(exe, args, timeout_s, cwd=None):
    # argv-form only; stdin DEVNULL; bounded timeout
    # via subprocess.run. Used for hipcc --version
    # and the bounded compile.
    try:
        p = subprocess.run(
            [str(exe)] + list(args), capture_output=True,
            text=True, stdin=subprocess.DEVNULL,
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


def median(vals):
    s = sorted(vals)
    return s[len(s) // 2]


# ---------- INT4 packing (items 4e/9, verbatim) --
# Pack along the LAST axis, low nibble = even
# index, high nibble = odd index, two's-complement
# nibble (v & 0xF).

def pack_int4(np, vals):
    v = np.ascontiguousarray(vals, dtype=np.int8)
    if v.shape[-1] % 2 != 0:
        raise ValueError("pack axis must be even")
    u = (v.astype(np.uint8) & 0x0F)
    lo = u[..., 0::2]
    hi = u[..., 1::2]
    return (lo | (hi << 4)).astype(np.uint8)


def unpack_int4(np, packed, out_last):
    p = np.ascontiguousarray(packed, dtype=np.uint8)
    lo = (p & 0x0F).astype(np.int16)
    hi = ((p >> 4) & 0x0F).astype(np.int16)
    lo = np.where(lo >= 8, lo - 16, lo)
    hi = np.where(hi >= 8, hi - 16, hi)
    out = np.empty(p.shape[:-1] + (out_last,),
                   dtype=np.int8)
    out[..., 0::2] = lo.astype(np.int8)
    out[..., 1::2] = hi.astype(np.int8)
    return out


def int4_pair(np, m, k, n, seed):
    # Random INTEGER inputs with values in INT4
    # range [-8, 7] (item 4e's generation: the
    # quantization is the data itself; no float
    # step anywhere).
    rng = np.random.default_rng(seed)
    a = rng.integers(-8, 8, size=(m, k), dtype=np.int8)
    b = rng.integers(-8, 8, size=(k, n), dtype=np.int8)
    return a, b


def exact_ref(np, a, b):
    return a.astype(np.int64) @ b.astype(np.int64)


# ---------- emulated route: raw HIP + rocBLAS ---
# Item 4e's proven ctypes route, copied: DLLs are
# discovered under the venv's site-packages,
# rocblas.dll provenance is verified (the loaded
# module must BE the installed file, by path and
# SHA-256), the device is pinned by NAME (5700)
# with the arch confirmed from the raw
# hipGetDeviceProperties bytes (gfx1010), and the
# caller cross-checks the HIP index against the
# torch-pinned index before any emulated timing.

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


def discover_emu_dlls(expect_root):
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


def dll_provenance(dll_path):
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
    # Item 4e's raw-HIP ctypes wrapper (proven).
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

    def arch_confirmed_gfx1010(self, idx):
        # The gcnArchName string lives verbatim in
        # the raw properties struct bytes
        # (offset-independent search, item 4e).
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
    # Item 4e's rocBLAS ctypes wrapper (proven).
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
        self._alpha_i = ctypes.c_int32(1)
        self._beta_i = ctypes.c_int32(0)
        self._pai = ctypes.cast(
            ctypes.byref(self._alpha_i), VP)
        self._pbi = ctypes.cast(
            ctypes.byref(self._beta_i), VP)

    def gemm_ex(self, m, n, k, a_ptr, a_type, lda,
                b_ptr, b_type, ldb, c_ptr,
                out_type=ROC_I32_R,
                compute_type=ROC_I32_R):
        # gemm_ex, column-major, no transposes,
        # alpha=1 beta=0 (int32 storage). Item 4e's
        # proven INT8 call when a_type == b_type ==
        # ROC_I8_R.
        VP = ctypes.c_void_p
        return self.lib.rocblas_gemm_ex(
            self.handle, ROC_OP_N, ROC_OP_N, m, n, k,
            self._pai, VP(a_ptr), a_type, lda,
            VP(b_ptr), b_type, ldb, self._pbi,
            VP(c_ptr), out_type, m,
            VP(c_ptr), out_type, m,
            compute_type, ROC_ALGO_STD, 0, 0)

    def gemm_ex_i8(self, m, n, k, a_ptr, b_ptr, c_ptr):
        return self.gemm_ex(m, n, k, a_ptr, ROC_I8_R, m,
                            b_ptr, ROC_I8_R, k, c_ptr)


# ---------------- stage 0: toolchain ----------------

HIPCC_RELS = [
    r"Lib\site-packages\_rocm_sdk_core\bin\hipcc.exe",
    r"Lib\site-packages\_rocm_sdk_core\bin\hipcc.bat",
    r"Scripts\hipcc.exe",
    r"Scripts\hipcc.bat",
    r"bin\hipcc.exe",
]


def find_toolchain(expect_root, base_dir):
    # Bounded, logged search (items 8/9 stage 0).
    # Order: the gfx1010 venv FIRST, then the
    # sibling project venvs. Every candidate path
    # checked is recorded -- that list is the
    # evidence if hipcc turns out to be absent.
    searched = []
    roots = [("gfx1010 venv (under test)", expect_root),
             ("sibling venv-rocm10",
              base_dir / "venv-rocm10"),
             ("sibling igpu venv",
              base_dir / "igpu-test" / "venv-igpu")]
    found = None
    found_origin = None
    for label, root in roots:
        for rel in HIPCC_RELS:
            p = root / rel
            searched.append({"path": str(p),
                             "origin": label,
                             "present": p.is_file()})
            if found is None and p.is_file():
                found = p
                found_origin = label
        sp = root / "Lib" / "site-packages"
        if sp.is_dir():
            try:
                for p in sorted(sp.glob(
                        "_rocm_sdk*/bin/hipcc*")):
                    searched.append(
                        {"path": str(p), "origin": label,
                         "present": p.is_file()})
                    if found is None and p.is_file():
                        found = p
                        found_origin = label
            except Exception as e:
                searched.append(
                    {"path": str(sp) + " (glob failed)",
                     "origin": label,
                     "present": False,
                     "error": "%r" % (e,)})
    info = {"hipcc": str(found) if found else None,
            "hipcc_origin": found_origin,
            "searched": searched,
            "hipcc_version": None,
            "hipcc_version_rc": None,
            "compiler_evidence": {}}
    if found is None:
        return info
    rc, out = run_capture(found, ["--version"],
                          TOOL_TIMEOUT_S)
    info["hipcc_version_rc"] = rc
    info["hipcc_version"] = (out or "").strip()[:2000]
    log("  hipcc --version (rc=%s):" % rc)
    for ln in (out or "").strip().splitlines()[:12]:
        log("    %s" % ln.rstrip())
    ev = {}
    sdk_core = None
    for parent in found.parents:
        if parent.name.startswith("_rocm_sdk"):
            sdk_core = parent
            break
    if sdk_core is not None:
        for rel in (r"lib\llvm\bin\clang++.exe",
                    r"lib\llvm\bin\amdclang++.exe",
                    r"lib\llvm\bin\clang.exe",
                    r"lib\llvm\bin\amdclang.exe",
                    r"bin\clang++.exe"):
            p = sdk_core / rel
            ev[str(p)] = p.is_file()
    ev["shutil.which(cl)"] = shutil.which("cl")
    ev["shutil.which(clang++)"] = shutil.which("clang++")
    ev["shutil.which(clang)"] = shutil.which("clang")
    info["compiler_evidence"] = ev
    for kk, vv in ev.items():
        log("  compiler evidence: %s -> %s" % (kk, vv))
    try:
        spec = importlib.util.find_spec(
            "torch.utils.cpp_extension")
        info["cpp_extension_available"] = spec is not None
    except Exception as e:
        info["cpp_extension_available"] = False
        info["cpp_extension_error"] = "%r" % (e,)
    log("  torch.utils.cpp_extension available: %s "
        "(evidence only; not the load route)"
        % info.get("cpp_extension_available"))
    return info


def main():
    env_dir = sys.argv[1]
    out_path = sys.argv[2]
    run_dir = Path(sys.argv[3])
    module_name = sys.argv[4]
    kernel_name = sys.argv[5]
    dll_name = sys.argv[6]
    base_dir = Path(sys.argv[7])
    expect_root = Path(env_dir).resolve()
    log("int4 fused gemm v2 child env_dir=%s" % env_dir)
    log("run dir: %s" % run_dir)
    state = {"env_dir": env_dir,
             "run_dir": str(run_dir),
             "tests": {},
             "correctness_shapes": [],
             "records_timing": [],
             "tile_geometry": {
                 "tile_m": 64, "tile_n": 64,
                 "tile_k": 32, "threads": 256,
                 "thread_tile": "16x16",
                 "micro_m": 4, "micro_n": 4,
                 "lds": ("A tile 64x32 INT8 + B tile "
                         "32x64 INT8, unpacked "
                         "during the staging load; "
                         "packed bytes stay packed "
                         "in global memory"),
                 "staging_loads": ("4 consecutive "
                         "packed bytes per thread per "
                         "operand tile; single uint32 "
                         "load when 4-byte aligned "
                         "and fully in bounds, else "
                         "guarded scalar loads")},
             "item4e_originals": {
                 "job": ITEM4E_JOB,
                 "route": ("EMULATED: packed-INT4 "
                           "storage unpacked HOST-side "
                           "to INT8, rocBLAS gemm_ex "
                           "INT8 in / INT32 out"),
                 "per_m": {str(k): v for k, v
                           in ITEM4E_ORIGINALS.items()}},
             "item9_originals": {
                 "job": ITEM9_JOB,
                 "route": ("FUSED v1: hand-written HIP "
                           "kernel, in-kernel unpack, "
                           "one thread per output "
                           "element, no shared memory "
                           "/ tiling"),
                 "per_m": {str(k): v for k, v
                           in ITEM9_ORIGINALS.items()}},
             "catalog_entry": None}

    def save():
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1)
        os.replace(tmp, out_path)

    save()

    import numpy as np
    state["numpy_version"] = np.__version__

    try:
        import torch
    except Exception as e:
        state["fatal"] = ("torch unavailable in the "
                          "gfx1010 venv: %r" % (e,))
        state["verdict"] = ("not-run: %s"
                             % state["fatal"])
        save()
        log("FATAL: %s" % state["fatal"])
        return 21
    state["torch_version"] = torch.__version__
    try:
        state["hip_version"] = torch.version.hip
    except Exception:
        state["hip_version"] = None
    tfile = Path(torch.__file__).resolve()
    try:
        tfile.relative_to(expect_root)
        state["torch_under_venv"] = True
    except ValueError:
        state["torch_under_venv"] = False
    log("torch %s hip %s (under venv: %s)"
        % (state["torch_version"], state["hip_version"],
           state["torch_under_venv"]))
    save()

    # ---------- device gate (before anything) -----
    # Name contains "5700" AND gcnArchName ==
    # "gfx1010" OR starts with "gfx1010:" (this
    # card reports "gfx1010:xnack-"). Never an
    # assumed index. The loader module re-verifies
    # independently, and the emulated route's
    # raw-HIP gate must agree on the index.
    if not torch.cuda.is_available():
        state["fatal"] = ("torch reports no HIP/CUDA "
                          "device available")
        state["verdict"] = ("not-run: %s"
                            % state["fatal"])
        save()
        log("FATAL: %s" % state["fatal"])
        return 21
    dev_index = None
    dev_name = None
    dev_arch = None
    devices = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        arch = getattr(props, "gcnArchName", None)
        devices.append({"index": i, "name": props.name,
                        "arch": arch})
        if "5700" in props.name and (
                arch == "gfx1010"
                or (isinstance(arch, str)
                    and arch.startswith("gfx1010:"))):
            dev_index = i
            dev_name = props.name
            dev_arch = arch
    state["devices_seen"] = devices
    if dev_index is None:
        state["fatal"] = ("no HIP device named 5700 "
                          "with arch gfx1010 (or "
                          "gfx1010:<features>); saw %s"
                          % (devices,))
        state["verdict"] = ("not-run: %s"
                            % state["fatal"])
        save()
        log("FATAL: %s" % state["fatal"])
        return 21
    torch.cuda.set_device(dev_index)
    state["device"] = {"index": dev_index,
                       "name": dev_name,
                       "arch": dev_arch,
                       "arch_confirmed": True}
    log("device gate: pinned HIP device %d: %s "
        "(gcnArchName %s confirmed)"
        % (dev_index, dev_name, dev_arch))
    save()
    progress(1, 8, "device-verified")

    # ---------- stage 0: toolchain ----------------
    log("--- stage 0: toolchain check (hipcc) ---")
    tc = find_toolchain(expect_root, base_dir)
    state["toolchain"] = tc
    for s in tc["searched"]:
        log("  searched: %s (present=%s)"
            % (s["path"], s["present"]))
    if tc["hipcc"] is None:
        state["blocked_reason"] = (
            "hipcc not available: bounded search of "
            "the gfx1010 venv ROCm tree and the "
            "sibling project venvs found no hipcc; "
            "searched locations are recorded in "
            "toolchain.searched")
        state["tests"] = {
            "toolchain": {"pass": False,
                          "blocked": True},
            "compile": {"pass": False,
                        "not_run": "no hipcc"},
            "correctness": {"pass": False,
                            "not_run": "no hipcc"},
            "timing": {"pass": False,
                       "not_run": "no hipcc"}}
        state["verdict"] = (
            "blocked: hipcc not available -- %s. "
            "Kernel not built, nothing shipped, "
            "catalog_entry None. Searched: %s"
            % (state["blocked_reason"],
               [s["path"] for s in tc["searched"]
                if not s["present"]][:24]))
        save()
        log("RESULT: %s" % state["verdict"])
        progress(7, 8, "toolchain-blocked")
        return 0
    log("  hipcc: %s (origin: %s)"
        % (tc["hipcc"], tc["hipcc_origin"]))
    state["tests"]["toolchain"] = {
        "pass": True, "hipcc": tc["hipcc"],
        "origin": tc["hipcc_origin"]}
    save()
    progress(2, 8, "toolchain-ok")

    # ---------- stage 1: compile ------------------
    log("--- stage 1: compile kernel for gfx1010 ---")
    src_path = run_dir / kernel_name
    dll_path = run_dir / dll_name
    if not src_path.is_file():
        state["fatal"] = ("kernel source missing: %s"
                          % src_path)
        state["verdict"] = ("not-run: %s"
                            % state["fatal"])
        save()
        log("FATAL: %s" % state["fatal"])
        return 14
    state["kernel_file"] = {
        "path": str(src_path),
        "size": src_path.stat().st_size,
        "sha256": sha256_file(src_path)}
    log("kernel source: %s (%d bytes, sha256 %s)"
        % (src_path, state["kernel_file"]["size"],
           state["kernel_file"]["sha256"]))
    compile_args = ["-shared", "--offload-arch=gfx1010",
                    "-O2", "-o", str(dll_path),
                    str(src_path)]
    log("+ %s %s" % (tc["hipcc"],
                     " ".join(compile_args)))
    c_rc, c_out = run_capture(tc["hipcc"], compile_args,
                              COMPILE_TIMEOUT_S,
                              cwd=run_dir)
    build_log_path = run_dir / "hipcc-build.log"
    build_log_path.write_text(
        "command: %s %s\nrc: %s\n%s"
        % (tc["hipcc"], " ".join(compile_args), c_rc,
           c_out or ""), encoding="utf-8")
    compile_rec = {"rc": c_rc,
                   "args": compile_args,
                   "hipcc": tc["hipcc"],
                   "build_log": str(build_log_path),
                   "log_tail": (c_out or "")[-4000:],
                   "dll": None,
                   "arch_marker_in_dll": None}
    log("  hipcc rc=%s; build log tail:" % c_rc)
    for ln in (c_out or "").strip().splitlines()[-20:]:
        log("    %s" % ln.rstrip())
    if c_rc != 0 or not dll_path.is_file():
        compile_rec["pass"] = False
        state["tests"]["compile"] = compile_rec
        state["tests"]["correctness"] = {
            "pass": False,
            "not_run": "compile failed"}
        state["tests"]["timing"] = {
            "pass": False,
            "not_run": "compile failed"}
        state["verdict"] = (
            "FAIL: hipcc compile failed (rc=%s); "
            "kernel not built, nothing shipped, "
            "catalog_entry None. Build log: %s"
            % (c_rc, build_log_path))
        save()
        log("RESULT: %s" % state["verdict"])
        progress(7, 8, "compile-failed")
        return 0
    dll_bytes = dll_path.read_bytes()
    compile_rec["dll"] = {
        "path": str(dll_path),
        "size": len(dll_bytes),
        "sha256": sha256_bytes(dll_bytes)}
    compile_rec["arch_marker_in_dll"] = \
        b"gfx1010" in dll_bytes
    log("  DLL: %s (%d bytes, sha256 %s); gfx1010 "
        "fatbin marker in DLL bytes: %s"
        % (dll_path, len(dll_bytes),
           compile_rec["dll"]["sha256"],
           compile_rec["arch_marker_in_dll"]))
    compile_rec["pass"] = True
    state["tests"]["compile"] = compile_rec
    save()
    progress(3, 8, "compile-done")

    # ---------- stage 1b: load + smoke ------------
    log("--- stage 1b: load route (ctypes DLL) + "
        "smoke launch on the pinned device ---")
    module_path = run_dir / module_name
    if not module_path.is_file():
        state["fatal"] = ("loader module missing: %s"
                          % module_path)
        state["verdict"] = ("not-run: %s"
                            % state["fatal"])
        save()
        log("FATAL: %s" % state["fatal"])
        return 14
    state["module_file"] = {
        "path": str(module_path),
        "size": module_path.stat().st_size,
        "sha256": sha256_file(module_path)}
    load_rec = {"route": ("ctypes.CDLL of the hipcc-"
                          "built DLL + extern C host "
                          "launcher, raw torch device "
                          "pointers, torch current HIP "
                          "stream"),
                "pass": False}
    gemm = None
    try:
        spec = importlib.util.spec_from_file_location(
            "gfx1010_int4_v2", str(module_path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        gemm = mod.Gfx1010Int4V2Gemm(
            dll_path=str(dll_path))
        load_rec["module_device"] = {
            "index": gemm.device_index,
            "name": gemm.device_name,
            "arch": gemm.arch}
        load_rec["dll_path"] = gemm.dll_path
        load_rec["abi"] = gemm.abi
        # Smoke launch: the functional arch proof --
        # a wrong-arch image cannot launch on the
        # pinned gfx1010 device. Tiny exact case:
        # A = [[-8, 7], [1, -1]] (2x2), B = identity
        # in INT4 values [[1, 0], [0, 1]] (2x2), so
        # C must equal A exactly. (2x2 also exercises
        # the kernel's edge-tile guards: the shape
        # is far smaller than one 64x64 tile.)
        dev = torch.device("cuda", dev_index)
        a_vals = np.array([[-8, 7], [1, -1]],
                          dtype=np.int8)
        b_vals = np.array([[1, 0], [0, 1]],
                          dtype=np.int8)
        a_pk = torch.from_numpy(
            pack_int4(np, a_vals)).to(dev)
        b_pk = torch.from_numpy(
            pack_int4(np, b_vals)).to(dev)
        out_s = gemm.gemm(a_pk, b_pk, 2, 2, 2)
        torch.cuda.synchronize()
        got_s = out_s.cpu().numpy().astype(np.int64)
        smoke_exact = bool(np.array_equal(
            got_s, a_vals.astype(np.int64)))
        load_rec["smoke"] = {
            "shape": "M=2 N=2 K=2 identity-B case",
            "exact": smoke_exact,
            "got": got_s.tolist()}
        load_rec["pass"] = smoke_exact
        log("  load route OK: module pinned device "
            "%s (%s, arch %s), DLL %s, ABI %s; smoke "
            "launch exact=%s"
            % (gemm.device_index, gemm.device_name,
               gemm.arch, gemm.dll_path, gemm.abi,
               smoke_exact))
    except Exception as e:
        load_rec["error"] = "%r" % (e,)
        log("  load route FAILED: %r" % (e,))
    state["tests"]["load_route"] = load_rec
    save()
    if not load_rec["pass"]:
        state["blocked_reason"] = (
            "no load route verified: the hipcc-built "
            "DLL did not load / smoke-launch exactly "
            "through the ctypes route: %s"
            % load_rec.get("error",
                           load_rec.get("smoke")))
        state["tests"]["correctness"] = {
            "pass": False,
            "not_run": "load route unverified"}
        state["tests"]["timing"] = {
            "pass": False,
            "not_run": "load route unverified"}
        state["verdict"] = (
            "blocked: %s. The kernel was NOT "
            "re-implemented in torch ops; nothing "
            "shipped, catalog_entry None."
            % state["blocked_reason"])
        save()
        log("RESULT: %s" % state["verdict"])
        progress(7, 8, "load-route-blocked")
        return 0
    progress(4, 8, "load-route-ok")


    # ---------- stage 2: correctness (EXACT) ------
    log("--- stage 2: correctness vs int64 "
        "reference over the INT4 values (EXACT gate: "
        "max_abs_diff == 0 at every shape, before "
        "any timing) ---")
    dev = torch.device("cuda", dev_index)
    corr_all_pass = True
    corr_done = 0
    for (m, n, k) in CORRECTNESS_SHAPES:
        if deadline_hit():
            log("  correctness stopped: soft deadline")
            corr_all_pass = False
            break
        a_vals, b_vals = int4_pair(np, m, k, n,
                                   SEED + m + k)
        # Roundtrip evidence: the packed bytes the
        # kernel receives must unpack (host-side,
        # items 4e/9's unpack) to exactly the values
        # the reference is computed over.
        a_pk_np = pack_int4(np, a_vals)
        b_pk_np = pack_int4(np, b_vals)
        roundtrip_ok = bool(
            np.array_equal(unpack_int4(np, a_pk_np, k),
                           a_vals)
            and np.array_equal(
                unpack_int4(np, b_pk_np, n), b_vals))
        ref = exact_ref(np, a_vals, b_vals)
        a_pk = torch.from_numpy(a_pk_np).to(dev)
        b_pk = torch.from_numpy(b_pk_np).to(dev)
        got = gemm.gemm(a_pk, b_pk, m, n, k)
        torch.cuda.synchronize()
        got_np = got.cpu().numpy().astype(np.int64)
        md = int(np.max(np.abs(got_np - ref))) \
            if got_np.size else 0
        ok = bool(roundtrip_ok and md == 0
                  and got_np.shape == ref.shape)
        rec = {"m": m, "n": n, "k": k,
               "max_abs_diff": md,
               "pack_roundtrip_exact": roundtrip_ok,
               "a_packed_bytes": int(a_pk_np.size),
               "a_int8_bytes": int(a_vals.size),
               "b_packed_bytes": int(b_pk_np.size),
               "b_int8_bytes": int(b_vals.size),
               "reference": ("int64 CPU matmul over "
                             "the INT4 values "
                             "themselves"),
               "gate": "max_abs_diff == 0 (exact)",
               "pass": ok}
        state["correctness_shapes"].append(rec)
        corr_done += 1
        if not ok:
            corr_all_pass = False
        log("  shape M=%d N=%d K=%d: max_abs_diff %d, "
            "pack roundtrip exact=%s -> %s"
            % (m, n, k, md, roundtrip_ok,
               "PASS" if ok else "FAIL"))
        save()
    corr_pass = bool(corr_all_pass
                     and corr_done
                     == len(CORRECTNESS_SHAPES))
    state["tests"]["correctness"] = {
        "pass": corr_pass,
        "shapes_run": corr_done,
        "shapes_total": len(CORRECTNESS_SHAPES),
        "gate": ("max_abs_diff == 0 vs the int64 "
                 "reference over the INT4 values, at "
                 "256x256x256 and 320x4096x4096")}
    log("  correctness: %s (%d/%d shapes)"
        % ("PASS" if corr_pass else "FAIL", corr_done,
           len(CORRECTNESS_SHAPES)))
    save()
    progress(5, 8, "correctness-done")

    # ---------- stage 3: timing -------------------
    # Runs ONLY if the exact gate passed. Per shape:
    # (a) v2 kernel end-to-end (gemm_into launch
    # only; packed inputs resident; output
    # pre-allocated by the caller -- gemm_into
    # performs no allocation, so that claim is true
    # of the code); (b) the emulated route
    # RE-MEASURED in this job (host unpack + INT8
    # gemm_ex) for the honest same-job comparison.
    timing_rec = {"pass": False}
    if not corr_pass:
        timing_rec["not_run"] = (
            "correctness did not pass the exact "
            "gate; timing a kernel that is not proven "
            "exact would produce a meaningless "
            "catalog number")
        log("  timing: not-run (correctness FAIL)")
    else:
        log("--- stage 3: timing (M in %s, N=K=%d) ---"
            % (TIMING_MS, TIMING_N))
        log("  v2 timed region: the gemm_into kernel "
            "launch ONLY -- packed inputs already "
            "resident on the device, output buffer "
            "pre-allocated by the caller outside the "
            "timed region; no host unpack, no H2D "
            "copies, no allocation inside the timed "
            "region (gemm_into allocates nothing)")
        log("  emulated re-measure: host unpack "
            "timed on the host wall clock (median of "
            "5, both matrices, item 4e's method) + "
            "INT8 gemm_ex timed with HIP events "
            "(warmup 10 rounds of 3 calls, median of "
            "11 measurements of 3 calls, item 4e's "
            "discipline); emulated end-to-end = "
            "unpack_ms + gemm_ms")
        timing_done = True

        # ----- emulated route setup (item 4e) -----
        emu = {"status": "not-run",
               "detail": None}
        hip = None
        rb = None
        try:
            disc = discover_emu_dlls(expect_root)
            emu["discovery"] = disc
            if not disc["rocblas"] or not disc["hip"]:
                emu["status"] = "unavailable"
                emu["detail"] = (
                    "rocblas.dll or amdhip64 DLL not "
                    "found under the venv "
                    "site-packages; discovery recorded")
            elif not disc["rocblas_under"] \
                    or not disc["hip_under"]:
                emu["status"] = "unavailable"
                emu["detail"] = (
                    "discovered DLLs are not under "
                    "the gfx1010 venv; refusing to use "
                    "another tree's DLLs")
            else:
                hip = Hip(disc["hip"])
                hip.lib.hipInit(0)
                cnt = ctypes.c_int(0)
                hip.lib.hipGetDeviceCount(
                    ctypes.byref(cnt))
                hip_idx = None
                hip_name = None
                for i in range(cnt.value):
                    nm = hip.device_name(i)
                    if nm and "5700" in nm \
                            and hip.arch_confirmed_gfx1010(i):
                        hip_idx = i
                        hip_name = nm
                emu["hip_device"] = {"index": hip_idx,
                                     "name": hip_name,
                                     "count": cnt.value}
                if hip_idx is None:
                    emu["status"] = "unavailable"
                    emu["detail"] = (
                        "raw-HIP gate found no device "
                        "named 5700 with gfx1010 arch "
                        "confirmed; emulated re-measure "
                        "refused")
                    hip = None
                elif hip_idx != dev_index:
                    emu["status"] = "unavailable"
                    emu["detail"] = (
                        "raw-HIP pinned index %s "
                        "disagrees with the torch-"
                        "pinned index %s; refusing to "
                        "risk benchmarking through a "
                        "mismatched index"
                        % (hip_idx, dev_index))
                    hip = None
                else:
                    rc = hip.lib.hipSetDevice(hip_idx)
                    if rc != 0:
                        raise RuntimeError(
                            "hipSetDevice rc=%d" % rc)
                    rb = Rocblas(disc["rocblas"])
                    info, ok = dll_provenance(
                        disc["rocblas"])
                    emu["rocblas_provenance"] = info
                    if not ok:
                        emu["status"] = "unavailable"
                        emu["detail"] = (
                            "rocblas.dll provenance "
                            "check failed: %s" % (info,))
                        rb = None
                    else:
                        # Exactness spot-check of the
                        # emulated route itself at
                        # 256^3 before it is timed:
                        # a route that is not exact
                        # here is not timed either.
                        a_s, b_s = int4_pair(
                            np, 256, 256, 256,
                            SEED + 256 + 256)
                        ref_s = exact_ref(np, a_s, b_s)
                        a_up_s = unpack_int4(
                            np, pack_int4(np, a_s), 256)
                        b_up_s = unpack_int4(
                            np, pack_int4(np, b_s), 256)
                        a_by = np.ascontiguousarray(
                            a_up_s.T).tobytes()
                        b_by = np.ascontiguousarray(
                            b_up_s.T).tobytes()
                        da = hip.malloc(len(a_by))
                        db = hip.malloc(len(b_by))
                        dc = hip.malloc(256 * 256 * 4)
                        try:
                            hip.h2d(da, a_by)
                            hip.h2d(db, b_by)
                            rc = rb.gemm_ex_i8(
                                256, 256, 256,
                                da.value, db.value,
                                dc.value)
                            if rc != 0:
                                raise RuntimeError(
                                    "gemm_ex_i8 spot "
                                    "check rc=%d" % rc)
                            hip.lib.hipDeviceSynchronize()
                            raw_s = hip.d2h(
                                dc, 256 * 256 * 4)
                        finally:
                            hip.free(da)
                            hip.free(db)
                            hip.free(dc)
                        got_s = np.frombuffer(
                            raw_s, dtype=np.int32) \
                            .reshape((256, 256),
                                     order="F") \
                            .astype(np.int64)
                        md_s = int(np.max(
                            np.abs(got_s - ref_s)))
                        emu["spot_check"] = {
                            "shape": "256x256x256",
                            "max_abs_diff": md_s,
                            "exact": bool(md_s == 0)}
                        if md_s != 0:
                            emu["status"] = "unavailable"
                            emu["detail"] = (
                                "emulated route spot "
                                "check NOT exact "
                                "(max_abs_diff %d); not "
                                "timed" % md_s)
                            rb = None
                        else:
                            emu["status"] = "ready"
                            log("  emulated route ready: "
                                "raw-HIP device %d (%s) "
                                "agrees with torch pin; "
                                "rocblas provenance OK; "
                                "256^3 spot check exact"
                                % (hip_idx, hip_name))
        except Exception as e:
            emu["status"] = "unavailable"
            emu["detail"] = ("emulated route setup "
                             "exception: %r" % (e,))
            rb = None
            log("  emulated route unavailable: %r"
                % (e,))
        state["emulated_remeasure"] = emu
        save()

        def run_i8_gemm_ms(m, n, k, a, b):
            # Item 4e's time_i8_gemm, verbatim
            # discipline: logical row-major int8
            # arrays are stored column-major by
            # uploading the transposed bytes; HIP
            # events; warmup 10 rounds of 3 calls;
            # median of 11 measurements of 3 calls.
            a_bytes = np.ascontiguousarray(a.T).tobytes()
            b_bytes = np.ascontiguousarray(b.T).tobytes()
            da = hip.malloc(len(a_bytes))
            db = hip.malloc(len(b_bytes))
            dc = hip.malloc(m * n * 4)
            try:
                hip.h2d(da, a_bytes)
                hip.h2d(db, b_bytes)

                def call():
                    rc = rb.gemm_ex_i8(
                        m, n, k, da.value, db.value,
                        dc.value)
                    if rc != 0:
                        raise RuntimeError(
                            "gemm_ex_i8 rc=%d" % rc)

                for _ in range(10):
                    for _ in range(3):
                        call()
                hip.lib.hipDeviceSynchronize()
                times = []
                for _ in range(11):
                    times.append(hip.time_calls(call, 3))
                return median(times)
            finally:
                hip.free(da)
                hip.free(db)
                hip.free(dc)

        def time_fn(fn):
            for _ in range(TIMING_WARMUP):
                fn()
            torch.cuda.synchronize()
            times = []
            for _ in range(TIMING_REPS):
                st = torch.cuda.Event(
                    enable_timing=True)
                en = torch.cuda.Event(
                    enable_timing=True)
                st.record()
                fn()
                en.record()
                en.synchronize()
                times.append(st.elapsed_time(en))
            return median(times)

        for m in TIMING_MS:
            if deadline_hit():
                log("  timing stopped: soft deadline")
                timing_done = False
                break
            a_vals, b_vals = int4_pair(
                np, m, TIMING_K, TIMING_N, SEED + m)
            a_pk_np = pack_int4(np, a_vals)
            b_pk_np = pack_int4(np, b_vals)
            a_pk = torch.from_numpy(a_pk_np).to(dev)
            b_pk = torch.from_numpy(b_pk_np).to(dev)
            out_buf = torch.empty(
                (m, TIMING_N), dtype=torch.int32,
                device=dev)

            def fused_fn():
                return gemm.gemm_into(
                    a_pk, b_pk, out_buf, m,
                    TIMING_N, TIMING_K)

            fused_ms = time_fn(fused_fn)
            ops = 2.0 * m * TIMING_N * TIMING_K
            fused_tops = ops / (fused_ms / 1e3) / 1e12
            # --- emulated re-measure, same shape --
            emu_rec = None
            if rb is not None:
                try:
                    u_times = []
                    a_up = None
                    b_up = None
                    for _ in range(5):
                        t_u = time.time()
                        a_up = unpack_int4(
                            np, a_pk_np, TIMING_K)
                        b_up = unpack_int4(
                            np, b_pk_np, TIMING_N)
                        u_times.append(
                            (time.time() - t_u) * 1e3)
                    emu_unpack_ms = median(u_times)
                    emu_gemm_ms = run_i8_gemm_ms(
                        m, TIMING_N, TIMING_K, a_up,
                        b_up)
                    emu_e2e_ms = emu_gemm_ms \
                        + emu_unpack_ms
                    emu_rec = {
                        "gemm_ms": emu_gemm_ms,
                        "gemm_tops": ops
                        / (emu_gemm_ms / 1e3) / 1e12,
                        "unpack_ms": emu_unpack_ms,
                        "end_to_end_ms": emu_e2e_ms,
                        "end_to_end_tops": ops
                        / (emu_e2e_ms / 1e3) / 1e12,
                        "measured_in_this_job": True,
                        "discipline": (
                            "unpack: host wall clock, "
                            "median of 5 unpacks of "
                            "BOTH matrices; gemm: HIP "
                            "events, warmup 10 rounds "
                            "of 3 calls, median of 11 "
                            "measurements of 3 calls "
                            "(item 4e)")}
                except Exception as e:
                    emu_rec = {
                        "error": "%r" % (e,),
                        "measured_in_this_job": False}
                    log("  M=%d emulated re-measure "
                        "failed: %r" % (m, e))
            orig4e = ITEM4E_ORIGINALS[m]
            orig4e_e2e = orig4e["gemm_ms"] \
                + orig4e["unpack_ms"]
            orig9 = ITEM9_ORIGINALS[m]
            rec = {"m": m, "n": TIMING_N, "k": TIMING_K,
                   "fused_v2_kernel_ms": fused_ms,
                   "fused_v2_tops": fused_tops,
                   "timed_region": (
                       "gemm_into kernel launch only; "
                       "packed inputs already on "
                       "device; output pre-allocated "
                       "by the caller outside the "
                       "timed region; no host unpack, "
                       "no copies, no allocation "
                       "(gemm_into allocates nothing)"),
                   "emulated_remeasured": emu_rec,
                   "item4e_emulated_original": {
                       "gemm_ms": orig4e["gemm_ms"],
                       "gemm_tops": orig4e["gemm_tops"],
                       "unpack_ms": orig4e["unpack_ms"],
                       "end_to_end_ms": orig4e_e2e,
                       "end_to_end_tops": ops
                       / (orig4e_e2e / 1e3) / 1e12},
                   "item9_fused_v1_original": {
                       "fused_kernel_ms":
                           orig9["fused_kernel_ms"],
                       "fused_tops": orig9["fused_tops"]},
                   "discipline": (
                       "v2: HIP/CUDA events, warmup "
                       "%d, median of %d single calls"
                       % (TIMING_WARMUP, TIMING_REPS))}
            if emu_rec and "end_to_end_ms" in emu_rec:
                rec["end_to_end_speedup_vs_emulated"
                    "_same_job"] = (
                        emu_rec["end_to_end_ms"]
                        / fused_ms) if fused_ms else None
                rec["v2_beats_emulated_end_to_end"] = \
                    bool(fused_ms
                         < emu_rec["end_to_end_ms"])
            else:
                rec["end_to_end_speedup_vs_emulated"
                    "_same_job"] = None
                rec["v2_beats_emulated_end_to_end"] = None
                rec["comparison_note"] = (
                    "emulated route not re-measured "
                    "in this job (see "
                    "emulated_remeasure); the "
                    "same-job end-to-end verdict for "
                    "this shape is unavailable and "
                    "item 4e's originals are carried "
                    "as context only, NOT as a "
                    "substitute")
            rec["speedup_vs_item9_v1"] = (
                orig9["fused_kernel_ms"] / fused_ms) \
                if fused_ms else None
            rec["end_to_end_speedup_vs_item4e"
                "_original"] = (
                    orig4e_e2e / fused_ms) \
                if fused_ms else None
            state["records_timing"].append(rec)
            log("  M=%d: v2 %.3f ms (%.3f TOPS) vs "
                "emulated same-job %s; vs item 9 v1 "
                "%.3f ms (%.3f TOPS); vs item 4e "
                "original e2e %.3f ms"
                % (m, fused_ms, fused_tops,
                   ("%.3f ms (GEMM %.3f ms / %.3f "
                    "TOPS + unpack %.3f ms) -> beats="
                    "%s speedup %s"
                    % (emu_rec["end_to_end_ms"],
                       emu_rec["gemm_ms"],
                       emu_rec["gemm_tops"],
                       emu_rec["unpack_ms"],
                       rec["v2_beats_emulated_end_to"
                           "_end"],
                       ("%.2fx" % rec[
                           "end_to_end_speedup_vs_"
                           "emulated_same_job"])
                       if rec["end_to_end_speedup_vs"
                              "_emulated_same_job"]
                       is not None else "n/a"))
                   if emu_rec
                   and "end_to_end_ms" in emu_rec
                   else "not re-measured (%s)"
                   % emu.get("detail"),
                   orig9["fused_kernel_ms"],
                   orig9["fused_tops"], orig4e_e2e))
            del a_vals, b_vals
            save()
        timing_rec = {
            "pass": bool(
                timing_done
                and len(state["records_timing"])
                == len(TIMING_MS)),
            "configs": len(state["records_timing"]),
            "emulated_remeasured": bool(
                emu.get("status") == "ready"),
            "note": ("no speed gate: the numbers are "
                     "reported honestly either way; "
                     "the claim tested is whether the "
                     "tiled v2 kernel beats the "
                     "emulated route END-TO-END "
                     "(same-job re-measurement is the "
                     "headline comparison)")}
    state["tests"]["timing"] = timing_rec
    save()
    progress(6, 8, "timing-done")

    # ---------- stage 4: ship + catalog -----------
    log("--- stage 4: ship decision + catalog ---")
    ship = {"attempted": False, "shipped": False,
            "reason": None, "targets": None}
    if not corr_pass:
        ship["reason"] = ("correctness did not pass "
                          "the exact gate; nothing "
                          "ships (module and DLL stay "
                          "in the run folder)")
    else:
        ship["attempted"] = True
        try:
            sps = [p for p in site.getsitepackages()
                   if os.path.isdir(p)]
            root_s = str(expect_root)
            in_venv = [p for p in sps
                       if os.path.commonpath(
                           [root_s,
                            os.path.realpath(p)])
                       == root_s]
            target_dir = in_venv[0] if in_venv else None
            if target_dir is None:
                ship["reason"] = (
                    "no site-packages directory inside "
                    "the venv; not shipped")
            else:
                pairs = [(module_path,
                          Path(target_dir) / module_name),
                         (dll_path,
                          Path(target_dir) / dll_name)]
                ship["targets"] = [str(t)
                                   for _, t in pairs]
                srcs = []
                blocked = None
                for src_p, tgt_p in pairs:
                    data = src_p.read_bytes()
                    srcs.append((src_p, tgt_p, data,
                                 sha256_bytes(data)))
                    if tgt_p.is_file():
                        old = sha256_file(tgt_p)
                        if old != srcs[-1][3]:
                            blocked = (
                                "site-packages already "
                                "holds a DIFFERENT %s; "
                                "never overwritten"
                                % tgt_p.name)
                if blocked:
                    ship["reason"] = blocked
                else:
                    ok_ship = True
                    for src_p, tgt_p, data, h in srcs:
                        if os.path.commonpath(
                                [root_s,
                                 str(tgt_p.resolve())]) \
                                != root_s:
                            ship["reason"] = (
                                "ship target %s is not "
                                "inside the venv; not "
                                "shipped" % tgt_p)
                            ok_ship = False
                            break
                    if ok_ship:
                        for src_p, tgt_p, data, h in srcs:
                            if not tgt_p.is_file():
                                tgt_p.write_bytes(data)
                            if sha256_file(tgt_p) != h:
                                ship["reason"] = (
                                    "post-copy SHA-256 "
                                    "mismatch on %s; "
                                    "ship not trusted"
                                    % tgt_p)
                                ok_ship = False
                                break
                        if ok_ship:
                            ship["shipped"] = True
                            ship["reason"] = (
                                "exact correctness "
                                "gate passed; module + "
                                "DLL copied into "
                                "site-packages and "
                                "verified by SHA-256")
        except Exception as e:
            ship["reason"] = "ship exception: %r" % (e,)
    state["ship"] = ship
    log("  ship: attempted=%s shipped=%s reason=%s "
        "targets=%s" % (ship["attempted"],
                        ship["shipped"], ship["reason"],
                        ship["targets"]))
    save()

    # Catalog entry #6: built ONLY on correctness
    # PASS in the child; the parent forwards it
    # only on the same gate.
    if corr_pass:
        state["catalog_entry"] = {
            "entry": 6,
            "item": "S2-speed-int4-fused-v2",
            "module": module_name,
            "module_sha256":
                state["module_file"]["sha256"],
            "dll": dll_name,
            "dll_sha256":
                state["tests"]["compile"]["dll"]
                ["sha256"],
            "kernel_path": (
                "hand-written HIP kernel v2 (hipcc "
                "--offload-arch=gfx1010, DLL + ctypes "
                "extern C launcher): INT4-packed "
                "operands stay packed in global "
                "memory; 64x64 workgroup tile of C, "
                "32-value K steps staged through "
                "shared memory with in-kernel nibble "
                "unpack during the staging load, "
                "256 threads, 4x4 register-blocked "
                "micro-tile per thread, INT32 "
                "accumulate"),
            "tile_geometry": state["tile_geometry"],
            "packing": (
                "items 4e/9 convention: values in "
                "[-8, 7]; A (M x K) packed along K, "
                "B (K x N) packed along N; low "
                "nibble = even index, high nibble = "
                "odd index; two's-complement "
                "v & 0xF nibbles"),
            "device": state["device"]["name"],
            "arch": "gfx1010",
            "toolchain": {
                "hipcc": tc["hipcc"],
                "hipcc_origin": tc["hipcc_origin"],
                "hipcc_version": tc["hipcc_version"]},
            "shapes": {
                "correctness": [
                    {"m": s["m"], "n": s["n"],
                     "k": s["k"],
                     "max_abs_diff": s["max_abs_diff"]}
                    for s in
                    state["correctness_shapes"]],
                "timing": {"m": TIMING_MS,
                           "n": TIMING_N, "k": TIMING_K}},
            "measured": {
                "correctness": "exact (max_abs_diff "
                               "0 at every gated "
                               "shape)",
                "timing": state["records_timing"],
                "emulated_remeasured_in_job":
                    state.get("emulated_remeasure"),
                "item4e_emulated_originals":
                    state["item4e_originals"],
                "item9_fused_v1_originals":
                    state["item9_originals"]},
            "shipped_to_site_packages":
                ship["shipped"],
            "ship_targets": ship["targets"],
            "date": time.strftime("%Y-%m-%d"),
            "job_id": run_dir.name}
    else:
        state["catalog_entry"] = None

    if corr_pass:
        beats = [r for r in state["records_timing"]
                 if r["v2_beats_emulated_end_to_end"]
                 is True]
        known = [r for r in state["records_timing"]
                 if r["v2_beats_emulated_end_to_end"]
                 is not None]
        speedups = [r["end_to_end_speedup_vs_emulated"
                       "_same_job"]
                    for r in known
                    if r["end_to_end_speedup_vs_emulated"
                          "_same_job"] is not None]
        per_shape = "; ".join(
            "M=%d: v2 %.3f ms vs emulated same-job "
            "%s -> %s"
            % (r["m"], r["fused_v2_kernel_ms"],
               ("%.3f ms"
                % r["emulated_remeasured"]
                ["end_to_end_ms"])
               if r["emulated_remeasured"]
               and "end_to_end_ms"
               in r["emulated_remeasured"]
               else "not re-measured",
               ("BEATS (%.2fx)"
                % r["end_to_end_speedup_vs_emulated"
                      "_same_job"])
               if r["v2_beats_emulated_end_to_end"]
               is True
               else ("does NOT beat"
                     if r["v2_beats_emulated_end_to"
                            "_end"] is False
                     else "no same-job comparison"))
            for r in state["records_timing"])
        if known and len(beats) == len(known) \
                and len(known) \
                == len(state["records_timing"]):
            claim = ("v2 BEATS the emulated route "
                     "end-to-end at EVERY timed shape "
                     "(same-job re-measurement; "
                     "speedups %s)"
                     % ["%.2fx" % s for s in speedups])
        elif beats:
            claim = ("v2 beats the emulated route "
                     "end-to-end at %d of %d "
                     "comparable shapes (same-job "
                     "re-measurement; speedups %s)"
                     % (len(beats), len(known),
                        ["%.2fx" % s for s in speedups]))
        elif known:
            claim = ("v2 does NOT beat the emulated "
                     "route end-to-end at any "
                     "comparable shape (same-job "
                     "re-measurement; speedups %s)"
                     % ["%.2fx" % s for s in speedups])
        else:
            claim = ("no same-job end-to-end "
                     "comparison was possible (the "
                     "emulated route could not be "
                     "re-measured in this job; see "
                     "emulated_remeasure) -- item "
                     "4e's originals are context only "
                     "and are NOT used to claim a win")
        state["verdict"] = (
            "PASS: fused INT4 GEMM v2 (tiled) EXACT "
            "on gfx1010 -- max_abs_diff 0 vs the "
            "int64 reference over the INT4 values at "
            "%s. End-to-end verdict vs the emulated "
            "route: %s. Per shape: %s. Ship: %s"
            % (["%dx%dx%d" % (s["m"], s["n"], s["k"])
                for s in state["correctness_shapes"]],
               claim, per_shape, ship["reason"]))
    elif state["tests"]["correctness"].get("not_run"):
        state["verdict"] = (
            "not-run: correctness not run (%s); "
            "nothing shipped, catalog_entry None"
            % state["tests"]["correctness"]
            ["not_run"])
    else:
        failed = ["%dx%dx%d (max_abs_diff %s)"
                  % (s["m"], s["n"], s["k"],
                     s["max_abs_diff"])
                  for s in state["correctness_shapes"]
                  if not s["pass"]]
        state["verdict"] = (
            "FAIL: fused INT4 GEMM v2 kernel NOT "
            "exact -- failing shapes: %s (gate: "
            "max_abs_diff == 0 vs the int64 reference "
            "over the INT4 values). No timing run; "
            "nothing shipped; module + DLL remain in "
            "the run folder: %s" % (failed, run_dir))
    save()
    progress(7, 8, "catalog-entry-done")
    log("RESULT: %s" % state["verdict"])
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(13)
"""


# ---------------- parent main ----------------

def main():
    global GPU_STATE_START
    log("=== FUSED INT4 GEMM v2 (TILED): RX 5700 XT "
        "(gfx1010) -- SPEED SET item S2, library "
        "candidate #6 ===")
    log("  Tiled HIP kernel (hipcc, gfx1010 only): "
        "64x64 workgroup tile, LDS staging with "
        "in-kernel INT4 unpack, 4x4 register "
        "blocking. Item 9's v1 fused kernel was "
        "exact but 0.103-0.105 TOPS (0.14-0.48x of "
        "the emulated route end-to-end); item 4e's "
        "emulated route pays 48.0-79.5 ms of host "
        "unpack per shape. S2 tests whether the "
        "tiled v2 beats the emulated route "
        "END-TO-END, with the emulated route "
        "re-measured in the same job. Exact "
        "correctness gate first; ships as a library "
        "file ONLY on PASS.")
    progress(0, TOTAL_STAGES, "start")

    # ---- stage 1: LM Studio gate (fail-closed) ----
    lm_status, lm_detail = lm_loaded_models()
    if lm_status != "clear":
        verdict = ("not-run: LM Studio gate: %s: %s"
                   % (lm_status, lm_detail))
        log("ABORT: %s" % verdict)
        emit_result({"item": "S2-speed-int4-fused-v2",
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
    print_env_header()
    GPU_STATE_START = log_gpu_state("start")
    progress(2, TOTAL_STAGES, "env-header-done")

    venv_py = TEST_VENV / "Scripts" / "python.exe"
    if not venv_py.is_file():
        verdict = ("not-run: gfx1010 test venv python "
                   "not found at %s -- nothing tested"
                   % venv_py)
        log("RESULT: %s" % verdict)
        gpu_end = log_gpu_state("end")
        emit_result({"item": "S2-speed-int4-fused-v2",
                     "status": "blocked",
                     "verdict": verdict,
                     "gpu_state_start": GPU_STATE_START,
                     "gpu_state_end": gpu_end})
        return 0

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    kernel_path = RUN_DIR / KERNEL_NAME
    kernel_path.write_text(KERNEL_CODE, encoding="utf-8")
    log("  kernel source written to run folder: %s "
        "(%d bytes)" % (kernel_path,
                        kernel_path.stat().st_size))
    module_path = RUN_DIR / MODULE_NAME
    module_path.write_text(MODULE_CODE, encoding="utf-8")
    log("  module written to run folder: %s (%d bytes)"
        % (module_path, module_path.stat().st_size))
    child_path = RUN_DIR / "int4fusedv2_child.py"
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    out_path = RUN_DIR / "int4-fused-gemm-v2-results.json"
    log("run dir: %s" % RUN_DIR)
    log("+ %s %s" % (venv_py, child_path))
    progress(3, TOTAL_STAGES, "child-launching")
    rc, child_out = run_capture(
        venv_py,
        [str(child_path), str(TEST_VENV),
         str(out_path), str(RUN_DIR), MODULE_NAME,
         KERNEL_NAME, DLL_NAME, str(BASE)],
        CHILD_TIMEOUT_S)
    if child_out:
        log(child_out)
    log("child exit %s" % rc)
    progress(7, TOTAL_STAGES, "child-done")

    gpu_end = log_gpu_state("end")
    state = None
    if out_path.is_file():
        try:
            state = json.loads(
                out_path.read_text(encoding="utf-8"))
        except Exception as e:
            log("results file unreadable: %r" % (e,))
    if state:
        log("--- summary ---")
        if state.get("device"):
            log("device: %s (index %s, arch %s)"
                % (state["device"].get("name"),
                   state["device"].get("index"),
                   state["device"].get("arch")))
        tc = state.get("toolchain") or {}
        log("toolchain: hipcc=%s origin=%s"
            % (tc.get("hipcc"), tc.get("hipcc_origin")))
        log("tests: %s"
            % {k: v.get("pass")
               for k, v in state.get("tests",
                                     {}).items()})
        for rec in state.get("correctness_shapes", []):
            log("  correctness M=%d N=%d K=%d: "
                "max_abs_diff %s -> %s"
                % (rec["m"], rec["n"], rec["k"],
                   rec["max_abs_diff"],
                   "PASS" if rec["pass"] else "FAIL"))
        emu_state = state.get("emulated_remeasure") or {}
        log("emulated re-measure: status=%s detail=%s"
            % (emu_state.get("status"),
               emu_state.get("detail")))
        for rec in state.get("records_timing", []):
            emu_r = rec.get("emulated_remeasured") or {}
            orig9 = rec.get("item9_fused_v1_original") \
                or {}
            if "end_to_end_ms" in emu_r:
                emu_txt = (
                    "emulated same-job e2e %.3f ms "
                    "(GEMM %.3f ms / %.3f TOPS + "
                    "unpack %.3f ms) -> v2 beats=%s "
                    "speedup %s"
                    % (emu_r["end_to_end_ms"],
                       emu_r["gemm_ms"],
                       emu_r["gemm_tops"],
                       emu_r["unpack_ms"],
                       rec.get("v2_beats_emulated_end"
                               "_to_end"),
                       rec.get("end_to_end_speedup_vs"
                               "_emulated_same_job")))
            else:
                emu_txt = ("emulated NOT re-measured "
                           "for this shape")
            log("  timing M=%d: v2 %.3f ms (%.3f "
                "TOPS) vs %s; item 9 v1 original "
                "%.3f ms (%.3f TOPS)"
                % (rec["m"], rec["fused_v2_kernel_ms"],
                   rec["fused_v2_tops"], emu_txt,
                   orig9.get("fused_kernel_ms", -1),
                   orig9.get("fused_tops", -1)))
        log("ship: %s" % state.get("ship"))
        if state.get("verdict"):
            log("verdict: %s" % state["verdict"])
        if state.get("fatal"):
            log("fatal: %s" % state["fatal"])
        if state.get("blocked_reason"):
            log("blocked_reason: %s"
                % state["blocked_reason"])
        log("results: %s" % out_path)
    verdict = (state or {}).get(
        "verdict",
        "not-run: child produced no verdict "
        "(exit %s)" % rc)
    status = "done"
    if (state or {}).get("fatal") \
            or (state or {}).get("blocked_reason"):
        status = "blocked"
    elif not (state or {}).get("verdict", "") \
            .startswith("PASS"):
        status = "failed"
    summary = {"item": "S2-speed-int4-fused-v2",
               "status": status,
               "verdict": verdict,
               "job_id": RUN_DIR.name,
               "date": time.strftime("%Y-%m-%d"),
               "run_dir": str(RUN_DIR),
               "results_file": str(out_path),
               "gpu_state_start": GPU_STATE_START,
               "gpu_state_end": gpu_end}
    if state:
        summary["tests"] = {
            k: v.get("pass")
            for k, v in state.get("tests", {}).items()}
        summary["ship"] = state.get("ship")
        summary["device"] = state.get("device")
        summary["toolchain"] = {
            "hipcc": (state.get("toolchain") or {})
            .get("hipcc"),
            "hipcc_origin": (state.get("toolchain")
                             or {}).get("hipcc_origin"),
            "hipcc_version": (state.get("toolchain")
                              or {}).get("hipcc_version")}
        summary["tile_geometry"] = state.get(
            "tile_geometry")
        summary["correctness_shapes"] = state.get(
            "correctness_shapes")
        summary["records_timing"] = state.get(
            "records_timing")
        summary["emulated_remeasure"] = state.get(
            "emulated_remeasure")
        summary["item4e_originals"] = state.get(
            "item4e_originals")
        summary["item9_originals"] = state.get(
            "item9_originals")
        # Catalog forwarding gate: forward ONLY when
        # the child emitted an entry AND correctness
        # passed the exact gate.
        corr_pass = bool(
            (state.get("tests", {}).get("correctness")
             or {}).get("pass"))
        if corr_pass and state.get("catalog_entry"):
            summary["catalog_entry"] = state[
                "catalog_entry"]
        else:
            summary["catalog_entry"] = None
    emit_result(summary)
    progress(8, TOTAL_STAGES, "done")
    log("=== FUSED INT4 GEMM v2 DONE (status=%s) ==="
        % status)
    return 0 if rc == 0 else rc


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        try:
            emit_result({
                "item": "S2-speed-int4-fused-v2",
                "status": "blocked",
                "verdict": ("not-run: parent crashed "
                            "before completion; see "
                            "traceback above"),
                "gpu_state_start": GPU_STATE_START,
                "gpu_state_end": None})
        except Exception:
            pass
        sys.exit(13)
