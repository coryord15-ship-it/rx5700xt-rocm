# int4-fused-gemm.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) rolling
# queue, item 9 FIRST FALLBACK BUILD -- FUSED INT4
# GEMM KERNEL: a hand-written HIP kernel that does
# INT4-packed GEMM with IN-KERNEL unpack, library
# candidate #4 under the project's capability-parity
# principle (Cory, Dec 9, 2026).
#
# WHY THIS JOB EXISTS: item 4e (job
# 20261209-114459-int4-gemm-probe, DONE) proved INT4
# GEMM works EMULATED on gfx1010 -- packed INT4
# storage (2 values per byte) unpacked HOST-side to
# INT8, then rocBLAS gemm_ex INT8 in / INT32 out,
# EXACT vs the int64 reference (max_abs_diff 0 at
# 256^3 and 320x4096x4096), GEMM speed 5.18-5.33
# TOPS at M=320/576/1024/2048 (N=K=4096). BUT the
# host unpack costs 48.0-79.5 ms per shape, so the
# GEMM number is NOT end-to-end: the emulated route's
# true per-shape cost is unpack_ms + gemm_ms, i.e.
# roughly 50-92 ms for a 2-13 ms GEMM. Native INT4
# datatype: not available (item 4e route A). This
# job attacks exactly that cost: the packed bytes go
# to the device AS PACKED, and the kernel unpacks
# nibbles in-register during the GEMM. The claim
# tested is "in-kernel unpack removes the host-
# unpack cost"; the verdict says whether the
# end-to-end comparison supports it, honestly,
# either way. There is NO speed gate.
#
# PACKING CONVENTION (matched EXACTLY to item 4e's
# int4-gemm-probe.py pack_int4/unpack_int4):
#   - Values are integers in INT4 range [-8, 7].
#   - BOTH operands are packed: A (M x K) packed
#     along its LAST axis (K), B (K x N) packed along
#     its LAST axis (N). Packed shapes: A_packed is
#     M x (K/2) bytes, B_packed is K x (N/2) bytes.
#   - Each byte holds two values along the packed
#     axis: LOW nibble = even index, HIGH nibble =
#     odd index; each nibble is the two's-complement
#     low 4 bits of the value (v & 0xF), sign-extended
#     back from 4 bits on unpack (nibble >= 8 means
#     value = nibble - 16).
#   - The kernel therefore reads, for C[m][n] =
#     sum_k A[m][k] * B[k][n]: A nibble (k & 1) of
#     byte A_packed[m][k >> 1], and B nibble (n & 1)
#     of byte B_packed[k][n >> 1]. B being packed
#     along N (not K) is item 4e's convention and is
#     preserved, not "fixed".
#
# WHAT THIS JOB DOES, in stages (mirrors item 8's
# proven fused-attention.py structure):
#   Stage 0 (child): TOOLCHAIN CHECK FIRST, with
#     evidence. hipcc is located by a bounded, logged
#     search of the gfx1010 venv's ROCm tree (then
#     the sibling project venvs, in order); hipcc
#     --version output and the C++ compiler evidence
#     beside it are recorded. If hipcc is genuinely
#     absent, the verdict is "blocked: hipcc not
#     available" WITH the searched locations as
#     evidence, the remaining stages record not-run,
#     and RESULT_JSON still emits. A designed
#     outcome, not a crash. Nothing is downloaded.
#   Stage 1 (child): THE KERNEL. Embedded HIP C++
#     source (KERNEL_CODE below) is written to the
#     run folder and compiled by hipcc for gfx1010
#     ONLY (--offload-arch=gfx1010, explicit) into a
#     DLL exporting a plain extern "C" host launcher.
#     The build log is recorded and the artifact's
#     target is verified two ways: the DLL bytes are
#     scanned for the gfx1010 fatbin marker, and --
#     the functional gate -- the kernel is smoke-
#     launched on the device the gate pinned as
#     gfx1010 (a wrong-arch image cannot launch
#     there). Kernel v1 is correctness-first and
#     deliberately simple (like item 8's v1): one
#     thread per output element C[m][n]; the K loop
#     unpacks both nibbles in-register per term;
#     INT32 accumulate; no shared memory, no tiling,
#     no wave intrinsics. The redundancy/simplicity
#     cost is measured, not hidden.
#   Stage 2 (child): CORRECTNESS, EXACT GATE.
#     Outputs must match an int64 reference computed
#     over the INT4 values EXACTLY (max_abs_diff
#     == 0) at 256x256x256 and at 320x4096x4096
#     before any timing. Any mismatch = FAIL: no
#     timing, no ship, catalog_entry None.
#   Stage 3 (child): TIMING at M=320/576/1024/2048,
#     N=K=4096. Reported per shape: (a) the fused
#     kernel's end-to-end time -- the timed region
#     is the gemm_into kernel launch ONLY, with the
#     PACKED inputs already resident on the device
#     and the output buffer pre-allocated by the
#     caller outside the timed region (the timing
#     loop calls gemm_into, which writes into that
#     caller-supplied buffer; no host unpack, no
#     H2D copies, no allocation inside the timed
#     region; that is precisely the point of the
#     design, and it is stated here so the number is
#     never misread); (b) the implied TOPS
#     (2*M*N*K / time); (c) item 4e's emulated
#     route's ORIGINAL numbers for the same shapes
#     (GEMM TOPS + GEMM ms + host unpack ms, and
#     their sum as the emulated end-to-end), carried
#     verbatim in RESULT_JSON for side-by-side
#     comparison. Timing discipline: HIP/CUDA
#     events, warmup, median of repeats.
#   Stage 4 (child): DELIVERABLE, gated. ONLY on
#     correctness PASS (the exact gate): the loader
#     module (gfx1010_int4.py, MODULE_CODE below --
#     the exact text tested from the run folder) AND
#     the compiled DLL (gfx1010_int4.dll) ship into
#     the gfx1010 venv's site-packages under the
#     item 4c ship discipline (in-venv commonpath
#     resolution with NO fallback, pre-write
#     commonpath re-verification, an existing
#     different-content file is NEVER overwritten,
#     post-copy SHA-256 verification), and a
#     catalog_entry for library-catalog.md entry #4
#     is emitted. On correctness FAIL nothing ships
#     and catalog_entry is None -- gated in BOTH the
#     child and the parent (item 7's F4 fix).
#
# LOAD ROUTE (chosen, stated up front): ctypes --
# the same proven route as item 8. The child imports
# the loader module from the run folder; the module
# loads gfx1010_int4.dll with ctypes.CDLL and calls
# its extern "C" host launcher with raw device
# pointers taken from torch tensors on the verified
# gfx1010 device, on torch's current HIP stream. If
# the DLL cannot be loaded or the smoke launch
# fails, that is a recorded blocked outcome with
# evidence -- the kernel is never silently
# re-implemented in torch ops.
#
# DEVICE GATE (item 8's FIXED predicate, copied):
# a device qualifies only if its name contains
# "5700" AND its gcnArchName is exactly "gfx1010"
# OR starts with "gfx1010:" (this card reports
# "gfx1010:xnack-"; an exact-equality check killed
# item 8's first run). The gate runs in BOTH the
# child (before any measuring) and the loader
# module (before any launch). Indexes are never
# assumed.
#
# House rules: full documentation standard
# (environment header: ROCm/torch versions, driver,
# venv, GPU name+arch, hipcc version + compiler
# evidence, input file names AND sizes; GPU clock +
# power state at start and end, reported in-band as
# unavailable if no SMI tool yields data, never
# faked); LM Studio gate fail-closed (no loaded
# model during benches; clear ONLY on a well-formed
# 200 listing no loaded model, or a definitive
# connection-refused on 127.0.0.1:1298); PROGRESS
# lines (label/done/total/value); no process killing
# (children run ONLY via subprocess.run with
# timeouts -- the parent never uses Popen); compile
# time bounded by its own timeout; a soft deadline
# in the child keeps the whole job well under the
# 7200 s Joe Link agent hard cap (parent child
# timeout 4500 s, child soft deadline 4200 s,
# compile timeout 900 s); no writes outside this
# job's run folder plus the conditional
# site-packages ship (module + DLL, correctness-
# gated); argv-form subprocess only, stdin DEVNULL
# for children; stdlib-only parent; ASCII only.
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
RUN_DIR = TEST_ROOT / ("run-int4fused-" + time.strftime("%Y%m%d-%H%M%S"))
MODULE_NAME = "gfx1010_int4.py"
KERNEL_NAME = "gfx1010_int4.hip.cpp"
DLL_NAME = "gfx1010_int4.dll"

CANDIDATE_VENVS = [
    BASE / "venv-rocm10",
    TEST_VENV,
    BASE / "igpu-test" / "venv-igpu",
]

# Bounded hipcc candidate locations probed (existence
# only) by the parent's env header; the child runs
# the full stage-0 search with --version evidence.
HIPCC_CANDIDATE_RELS = [
    r"Lib\site-packages\_rocm_sdk_core\bin\hipcc.exe",
    r"Lib\site-packages\_rocm_sdk_core\bin\hipcc.bat",
    r"Scripts\hipcc.exe",
    r"Scripts\hipcc.bat",
]


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=int4-fused-gemm done=%d "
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
    mechanism in this job; subprocess.run's own
    timeout semantics terminate only that child)."""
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
# Copied from item 8's fused-attention.py, which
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
    hipcc locations in the candidate venvs. The
    child's stage 0 runs the authoritative search
    with --version evidence; this is the parent's
    up-front record."""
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
            "item": "9-fallback-int4-fused",
            "status": "blocked",
            "verdict": ("not-run: RESULT_JSON serialise "
                        "error in parent")}))
    except Exception:
        print("RESULT_JSON status=blocked "
              "verdict=not-run: emit_result failed",
              flush=True)




# ---------------- the kernel source ----------------
# This exact text is written by the parent into the
# job run folder as gfx1010_int4.hip.cpp, compiled
# there by the child with hipcc --offload-arch=
# gfx1010 into gfx1010_int4.dll, and the loader
# module below calls its extern "C" host launcher.

KERNEL_CODE = r"""
// gfx1010_int4.hip.cpp -- fused INT4-packed GEMM
// with IN-KERNEL unpack for the RX 5700 XT
// (gfx1010, RDNA1), v1: correctness-first. Project
// library candidate #4 (rolling queue item 9,
// first fallback build).
//
// PACKING (item 4e's convention, matched exactly):
// values are integers in [-8, 7]; BOTH operands
// are packed 2-per-byte along their LAST axis.
// A is M x K, packed along K: A_packed is
// M x (K/2) bytes; byte A_packed[m][k>>1] holds
// A[m][k] with k even in its LOW nibble and A[m][k]
// with k odd in its HIGH nibble. B is K x N, packed
// along N (item 4e packed B along its last axis
// too -- preserved, not "fixed"): B_packed is
// K x (N/2) bytes; byte B_packed[k][n>>1] holds
// B[k][n] with n even in its LOW nibble and B[k][n]
// with n odd in its HIGH nibble. Each nibble is the
// two's-complement low 4 bits of the value
// (v & 0xF); unpacking sign-extends from 4 bits
// (nibble >= 8 means value = nibble - 16).
//
// Design (deliberately simple; speed is measured,
// not promised):
//   - One thread per output element C[m][n];
//     block 16x16, grid covers (N, M). Each thread
//     loops k = 0..K-1 and unpacks BOTH nibbles
//     in-register per term: A's byte is re-read for
//     every n (redundant across the row) and B's
//     byte for every m -- no shared memory, no
//     tiling, no wave intrinsics, nothing to get
//     subtly wrong. v2 can tile/pack-load; v1's job
//     is to be CORRECT and to remove the host
//     unpack from the end-to-end path.
//   - INT32 accumulate: |term| <= 64 and K <= 4096
//     in the tested shapes bounds |sum| <= 262144,
//     far inside INT32; the launcher still rejects
//     any K whose worst-case sum could overflow
//     (64 * K must fit in INT32 with margin).
//   - C is INT32 out, row-major M x N, matching
//     item 4e's INT32-out GEMM contract.
#include <hip/hip_runtime.h>

#define I4_BLOCK_X 16
#define I4_BLOCK_Y 16

#ifdef _WIN32
#define I4_EXPORT __declspec(dllexport)
#else
#define I4_EXPORT
#endif

__device__ __forceinline__ int i4_unpack(
        unsigned char byte, int odd) {
    int nib = odd ? (int)(byte >> 4) : (int)(byte & 0x0F);
    return (nib >= 8) ? (nib - 16) : nib;
}

__global__ void gfx1010_int4_gemm_kernel(
        const unsigned char* __restrict__ A,
        const unsigned char* __restrict__ B,
        int* __restrict__ C,
        int M, int N, int K) {
    const int n = (int)(blockIdx.x * blockDim.x)
                  + (int)threadIdx.x;
    const int m = (int)(blockIdx.y * blockDim.y)
                  + (int)threadIdx.y;
    if (m >= M || n >= N) return;
    const int khalf = K >> 1;
    const int nhalf = N >> 1;
    const unsigned char* arow = A + (size_t)m
                                    * (size_t)khalf;
    const int bnib = n & 1;
    const int bcol = n >> 1;
    int acc = 0;
    for (int k = 0; k < K; k++) {
        const int av = i4_unpack(arow[k >> 1], k & 1);
        const int bv = i4_unpack(
            B[(size_t)k * (size_t)nhalf
              + (size_t)bcol], bnib);
        acc += av * bv;
    }
    C[(size_t)m * (size_t)N + (size_t)n] = acc;
}

extern "C" I4_EXPORT int gfx1010_int4_abi(void) {
    return 1;
}

extern "C" I4_EXPORT const char*
gfx1010_int4_error_string(int code) {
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
extern "C" I4_EXPORT int gfx1010_int4_launch(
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
    dim3 block(I4_BLOCK_X, I4_BLOCK_Y);
    dim3 grid((unsigned)((N + I4_BLOCK_X - 1)
                         / I4_BLOCK_X),
              (unsigned)((M + I4_BLOCK_Y - 1)
                         / I4_BLOCK_Y));
    hipStream_t st = (hipStream_t)stream;
    gfx1010_int4_gemm_kernel<<<grid, block, 0, st>>>(
        (const unsigned char*)a,
        (const unsigned char*)b, (int*)c, M, N, K);
    return (int)hipGetLastError();
}
"""


# ---------------- the deliverable module ----------------
# This exact text is written by the parent into the
# job run folder as gfx1010_int4.py, imported from
# there for the tests, and copied (together with
# the compiled gfx1010_int4.dll) into the venv's
# site-packages ONLY if the exact correctness gate
# passes.

MODULE_CODE = r"""
# gfx1010_int4.py -- fused INT4-packed GEMM with
# in-kernel unpack for the RX 5700 XT (gfx1010,
# RDNA1), via the hand-written HIP kernel in
# gfx1010_int4.dll (compiled by hipcc
# --offload-arch=gfx1010 from gfx1010_int4.hip.cpp;
# kernel source + build log live in the job run
# folder that produced this module).
#
# Project library entry #4 for Cory's RX 5700 XT
# ROCm project (rolling queue item 9, first
# fallback build). Item 4e proved INT4 GEMM works
# EMULATED on this card (host-side unpack to INT8 +
# rocBLAS gemm_ex) but paid 48.0-79.5 ms of host
# unpack per shape; this kernel keeps both operands
# PACKED in device memory and unpacks nibbles
# in-register during the GEMM, removing that cost
# from the end-to-end path. Proven EXACT against
# an int64 reference over the INT4 values
# (max_abs_diff 0 at 256^3 and 320x4096x4096) by
# the job that built it; its measured end-to-end
# speed vs the emulated route is recorded in the
# catalog entry, honestly, whatever it was.
#
# PACKING (item 4e's convention): values in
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
#   g = Gfx1010Int4Gemm()   # verifies the device
#       by NAME (contains 5700) AND arch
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
#           out (no output allocation) and returns
#           out. Callers that time the kernel
#           allocate out once outside the timed
#           region and call gemm_into inside it.
#
# Requires: torch (the venv's ROCm build) and
# gfx1010_int4.dll beside this module (or at an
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

_DLL_NAME = "gfx1010_int4.dll"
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


class Gfx1010Int4Gemm:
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
        lib.gfx1010_int4_abi.restype = ctypes.c_int
        lib.gfx1010_int4_abi.argtypes = []
        lib.gfx1010_int4_error_string.restype = \
            ctypes.c_char_p
        lib.gfx1010_int4_error_string.argtypes = \
            [ctypes.c_int]
        lib.gfx1010_int4_launch.restype = ctypes.c_int
        lib.gfx1010_int4_launch.argtypes = [
            ctypes.c_int, VP, VP, VP,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            VP]
        self._lib = lib
        abi = lib.gfx1010_int4_abi()
        if abi != _ABI_EXPECTED:
            raise RuntimeError(
                "gfx1010_int4.dll ABI %s, expected %s"
                % (abi, _ABI_EXPECTED))
        self.abi = abi

    def _err(self, rc):
        try:
            s = self._lib.gfx1010_int4_error_string(rc)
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
        rc = self._lib.gfx1010_int4_launch(
            self.device_index,
            ctypes.c_void_p(a_packed.data_ptr()),
            ctypes.c_void_p(b_packed.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            M, N, K, ctypes.c_void_p(int(stream)))
        if rc != 0:
            raise RuntimeError(
                "gfx1010_int4_launch rc=%d (%s)"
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
# stage 3 timing vs item 4e originals -> stage 4
# gated ship + catalog. Writes its results JSON
# after every stage; verdicts on every exit path.

CHILD_CODE = r"""
# int4fused_child.py -- child of int4-fused-gemm.py
# (item 9, first fallback build). Runs inside the
# gfx1010 venv.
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

# THE EXACT GATE, stated up front: the fused kernel
# must reproduce the int64 reference computed over
# the INT4 values EXACTLY (max_abs_diff == 0) at
# BOTH correctness shapes before any timing runs.
# There is no tolerance to tune: integer math is
# exact or it is wrong.
CORRECTNESS_SHAPES = [(256, 256, 256),
                      (320, 4096, 4096)]

# Timing shapes: M swept, N = K = 4096 (item 4e's
# sweep shapes, so the comparison is apples to
# apples).
TIMING_MS = [320, 576, 1024, 2048]
TIMING_N = 4096
TIMING_K = 4096
TIMING_WARMUP = 10
TIMING_REPS = 15

# Item 4e's emulated route, ORIGINAL numbers from
# job 20261209-114459-int4-gemm-probe (Dec 9, 2026),
# carried verbatim for the side-by-side comparison:
# per M (N=K=4096): GEMM median ms, GEMM TOPS, and
# host unpack median ms. The emulated end-to-end is
# gemm_ms + unpack_ms; its effective TOPS divides
# 2*M*N*K by that sum.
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

T0 = time.time()


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=int4-fused-gemm done=%d "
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
    # via subprocess.run (its own timeout semantics
    # terminate only that child). Used for hipcc
    # --version and the bounded compile.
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


# ---------- INT4 packing (item 4e, verbatim) ------
# Copied from int4-gemm-probe.py so the fused kernel
# is tested against the SAME storage convention the
# emulated route used: pack along the LAST axis,
# low nibble = even index, high nibble = odd index,
# two's-complement nibble (v & 0xF).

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


# ---------------- stage 0: toolchain ----------------

HIPCC_RELS = [
    r"Lib\site-packages\_rocm_sdk_core\bin\hipcc.exe",
    r"Lib\site-packages\_rocm_sdk_core\bin\hipcc.bat",
    r"Scripts\hipcc.exe",
    r"Scripts\hipcc.bat",
    r"bin\hipcc.exe",
]


def find_toolchain(expect_root, base_dir):
    # Bounded, logged search (item 8's stage 0).
    # Order: the gfx1010 venv FIRST (its own ROCm
    # tree), then the sibling project venvs. Every
    # candidate path checked is recorded -- that
    # list is the evidence if hipcc turns out to be
    # absent.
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
    log("int4 fused gemm child env_dir=%s" % env_dir)
    log("run dir: %s" % run_dir)
    state = {"env_dir": env_dir,
             "run_dir": str(run_dir),
             "tests": {},
             "correctness_shapes": [],
             "records_timing": [],
             "item4e_originals": {
                 "job": ITEM4E_JOB,
                 "route": ("EMULATED: packed-INT4 "
                           "storage unpacked HOST-side "
                           "to INT8, rocBLAS gemm_ex "
                           "INT8 in / INT32 out"),
                 "per_m": {str(k): v for k, v
                           in ITEM4E_ORIGINALS.items()}},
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
    # Item 8's FIXED predicate: name contains "5700"
    # AND gcnArchName == "gfx1010" OR starts with
    # "gfx1010:" (this card reports
    # "gfx1010:xnack-"). Never an assumed index. The
    # loader module re-verifies independently.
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
            "gfx1010_int4", str(module_path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        gemm = mod.Gfx1010Int4Gemm(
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
        # C must equal A exactly.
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
        # item 4e's unpack) to exactly the values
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
    # Runs ONLY if the exact gate passed (timing a
    # wrong kernel would catalog a meaningless
    # number); on correctness FAIL timing records
    # not-run.
    timing_rec = {"pass": False}
    if not corr_pass:
        timing_rec["not_run"] = (
            "correctness did not pass the exact "
            "gate; timing a kernel that is not proven "
            "exact would produce a meaningless "
            "catalog number")
        log("  timing: not-run (correctness FAIL)")
    else:
        log("--- stage 3: timing (M in %s, N=K=%d, "
            "events, warmup %d, median of %d) ---"
            % (TIMING_MS, TIMING_N, TIMING_WARMUP,
               TIMING_REPS))
        log("  timed region: the gemm_into kernel "
            "launch ONLY -- packed inputs already "
            "resident on the device, output buffer "
            "pre-allocated by the caller outside the "
            "timed region; no host unpack, no H2D "
            "copies, no allocation inside the timed "
            "region")
        timing_done = True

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
            a_pk = torch.from_numpy(
                pack_int4(np, a_vals)).to(dev)
            b_pk = torch.from_numpy(
                pack_int4(np, b_vals)).to(dev)
            del a_vals, b_vals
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
            orig = ITEM4E_ORIGINALS[m]
            emu_e2e_ms = orig["gemm_ms"] \
                + orig["unpack_ms"]
            emu_e2e_tops = ops / (emu_e2e_ms / 1e3) \
                / 1e12
            rec = {"m": m, "n": TIMING_N, "k": TIMING_K,
                   "fused_kernel_ms": fused_ms,
                   "fused_tops": fused_tops,
                   "timed_region": (
                       "gemm_into kernel launch only; "
                       "packed inputs already on "
                       "device; output pre-allocated "
                       "by the caller outside the "
                       "timed region; no host unpack, "
                       "no copies, no allocation"),
                   "item4e_emulated_original": {
                       "gemm_ms": orig["gemm_ms"],
                       "gemm_tops": orig["gemm_tops"],
                       "unpack_ms": orig["unpack_ms"],
                       "end_to_end_ms": emu_e2e_ms,
                       "end_to_end_tops": emu_e2e_tops},
                   "end_to_end_speedup_vs_emulated":
                       (emu_e2e_ms / fused_ms)
                       if fused_ms else None,
                   "fused_faster_end_to_end":
                       bool(fused_ms < emu_e2e_ms),
                   "discipline": (
                       "HIP/CUDA events, warmup %d, "
                       "median of %d single calls"
                       % (TIMING_WARMUP, TIMING_REPS))}
            state["records_timing"].append(rec)
            log("  M=%d: fused %.3f ms (%.3f TOPS) vs "
                "item 4e emulated end-to-end %.3f ms "
                "(GEMM %.3f ms / %.3f TOPS + host "
                "unpack %.3f ms) -> end-to-end speedup "
                "%s"
                % (m, fused_ms, fused_tops, emu_e2e_ms,
                   orig["gemm_ms"], orig["gemm_tops"],
                   orig["unpack_ms"],
                   ("%.2fx" % rec[
                       "end_to_end_speedup_vs_emulated"])
                   if rec["end_to_end_speedup_vs_emulated"]
                   is not None else "n/a"))
            save()
        timing_rec = {
            "pass": bool(
                timing_done
                and len(state["records_timing"])
                == len(TIMING_MS)),
            "configs": len(state["records_timing"]),
            "note": ("no speed gate: the numbers are "
                     "reported honestly either way; "
                     "the claim tested is whether "
                     "in-kernel unpack removes the "
                     "host-unpack cost end-to-end")}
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

    # Catalog entry #4: built ONLY on correctness
    # PASS in the child (item 7 F4 gate); the parent
    # forwards it only on the same gate.
    if corr_pass:
        state["catalog_entry"] = {
            "entry": 4,
            "item": "9-fallback-int4-fused",
            "module": module_name,
            "module_sha256":
                state["module_file"]["sha256"],
            "dll": dll_name,
            "dll_sha256":
                state["tests"]["compile"]["dll"]
                ["sha256"],
            "kernel_path": (
                "hand-written HIP kernel (hipcc "
                "--offload-arch=gfx1010, DLL + ctypes "
                "extern C launcher): INT4-packed "
                "operands stay packed in device "
                "memory, nibbles unpacked in-register "
                "during the GEMM, INT32 accumulate; "
                "v1 one thread per output element, "
                "no shared memory / tiling / wave "
                "intrinsics"),
            "packing": (
                "item 4e convention: values in "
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
                "item4e_emulated_originals":
                    state["item4e_originals"]},
            "shipped_to_site_packages":
                ship["shipped"],
            "ship_targets": ship["targets"],
            "date": time.strftime("%Y-%m-%d"),
            "job_id": run_dir.name}
    else:
        state["catalog_entry"] = None

    if corr_pass:
        faster = [r for r in state["records_timing"]
                  if r["fused_faster_end_to_end"]]
        speedups = [r["end_to_end_speedup_vs_emulated"]
                    for r in state["records_timing"]
                    if r["end_to_end_speedup_vs_emulated"]
                    is not None]
        if len(faster) == len(state["records_timing"]) \
                and speedups:
            claim = ("the end-to-end comparison "
                     "SUPPORTS the claim at every "
                     "timed shape (speedups %s)"
                     % ["%.2fx" % s for s in speedups])
        elif faster:
            claim = ("the end-to-end comparison "
                     "PARTIALLY supports the claim "
                     "(fused faster at %d/%d shapes; "
                     "speedups %s)"
                     % (len(faster),
                        len(state["records_timing"]),
                        ["%.2fx" % s for s in speedups]))
        else:
            claim = ("the end-to-end comparison does "
                     "NOT support the claim at any "
                     "timed shape (the simple v1 "
                     "kernel's own cost exceeds the "
                     "host unpack it removes; speedups "
                     "%s)"
                     % ["%.2fx" % s for s in speedups])
        state["verdict"] = (
            "PASS: fused INT4 GEMM kernel EXACT on "
            "gfx1010 -- max_abs_diff 0 vs the int64 "
            "reference over the INT4 values at %s. "
            "In-kernel unpack removes the host unpack "
            "from the timed path entirely; %s. "
            "Per-shape fused vs item 4e emulated "
            "end-to-end numbers are in "
            "records_timing. Ship: %s"
            % (["%dx%dx%d" % (s["m"], s["n"], s["k"])
                for s in state["correctness_shapes"]],
               claim, ship["reason"]))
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
            "FAIL: fused INT4 GEMM kernel NOT exact "
            "-- failing shapes: %s (gate: "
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
    log("=== FUSED INT4 GEMM: RX 5700 XT (gfx1010) "
        "-- item 9 first fallback build, library "
        "candidate #4 ===")
    log("  Hand-written HIP kernel (hipcc, gfx1010 "
        "only) with IN-KERNEL INT4 unpack; item 4e "
        "proved the emulated route exact at "
        "5.18-5.33 TOPS but paid 48.0-79.5 ms of host "
        "unpack per shape -- this build attacks that "
        "cost. Exact correctness gate first; ships "
        "as a library file ONLY on PASS.")
    progress(0, TOTAL_STAGES, "start")

    # ---- stage 1: LM Studio gate (fail-closed) ----
    lm_status, lm_detail = lm_loaded_models()
    if lm_status != "clear":
        verdict = ("not-run: LM Studio gate: %s: %s"
                   % (lm_status, lm_detail))
        log("ABORT: %s" % verdict)
        emit_result({"item": "9-fallback-int4-fused",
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
        emit_result({"item": "9-fallback-int4-fused",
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
    child_path = RUN_DIR / "int4fused_child.py"
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    out_path = RUN_DIR / "int4-fused-gemm-results.json"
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
        for rec in state.get("records_timing", []):
            orig = rec["item4e_emulated_original"]
            log("  timing M=%d: fused %.3f ms "
                "(%.3f TOPS) vs item 4e emulated "
                "end-to-end %.3f ms (GEMM %.3f TOPS + "
                "unpack %.3f ms) -> speedup %s"
                % (rec["m"], rec["fused_kernel_ms"],
                   rec["fused_tops"],
                   orig["end_to_end_ms"],
                   orig["gemm_tops"], orig["unpack_ms"],
                   rec["end_to_end_speedup_vs_emulated"]))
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
    summary = {"item": "9-fallback-int4-fused",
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
        summary["correctness_shapes"] = state.get(
            "correctness_shapes")
        summary["records_timing"] = state.get(
            "records_timing")
        summary["item4e_originals"] = state.get(
            "item4e_originals")
        # Catalog forwarding gate (item 7 F4 fix):
        # forward ONLY when the child emitted an
        # entry AND correctness passed the exact
        # gate.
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
    log("=== FUSED INT4 GEMM DONE (status=%s) ==="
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
                "item": "9-fallback-int4-fused",
                "status": "blocked",
                "verdict": ("not-run: parent crashed "
                            "before completion; see "
                            "traceback above"),
                "gpu_state_start": GPU_STATE_START,
                "gpu_state_end": None})
        except Exception:
            pass
        sys.exit(13)
