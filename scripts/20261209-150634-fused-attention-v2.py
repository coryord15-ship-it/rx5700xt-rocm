# fused-attention-v2.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) rolling
# queue, SPEED SET item S1 -- FUSED ATTENTION V2:
# close the decode gap left by item 8's v1 kernel
# (library entry #3). v1 was correctness-first and
# SLOW by design: one block per (row, query), every
# thread redundantly computing the full head_dim
# score, no shared memory. Its measured decode
# numbers (catalog entry #3, job 20261209-123435):
# fused v1 2.28 / 11.00 / 21.75 ms at d=64 and
# 4.42 / 21.61 / 43.21 ms at d=128 (skv 512 / 2048 /
# 4096, sq=1, rows=8) vs unfused torch 0.14-0.84 ms
# and SDPA 0.19-0.96 ms -- 16-50x slower. v2 is the
# redesign: shared-memory tiling, cooperative score
# computation, flash-style online softmax (see the
# kernel comment). Same correctness discipline,
# same rulers, NO speed gate: ratios are reported
# honestly either way, with v1's original numbers
# carried alongside in RESULT_JSON as ORIGINALS.
# Library candidate #5 (next catalog entry) under
# the capability-parity principle.
#
# WHAT THIS JOB DOES, in stages:
#   Stage 0 (child): TOOLCHAIN CHECK FIRST, with
#     evidence. hipcc is located by a bounded,
#     logged search of the gfx1010 venv's ROCm tree
#     (then the sibling project venvs, in order);
#     hipcc --version output and the C++ compiler
#     evidence beside it (the SDK's bundled clang++
#     / amdclang++, and whether cl.exe is on PATH)
#     are recorded. If hipcc is genuinely absent,
#     the verdict is "blocked: hipcc not available"
#     WITH the searched locations as evidence, the
#     remaining stages record not-run, and
#     RESULT_JSON still emits. That is a designed
#     outcome, not a crash. Nothing is downloaded.
#   Stage 1 (child): THE V2 KERNEL. Embedded HIP
#     C++ source (KERNEL_CODE below) is written to
#     the run folder and compiled by hipcc for
#     gfx1010 ONLY (--offload-arch=gfx1010,
#     explicit) into a DLL exporting a plain extern
#     "C" host launcher. The build log is recorded
#     and the artifact's target is verified two
#     ways: the DLL bytes are scanned for the
#     gfx1010 fatbin marker, and -- the functional
#     gate -- the kernel is smoke-launched on the
#     device the gate pinned as gfx1010 (a wrong-
#     arch image cannot launch there).
#   Stage 2 (child): CORRECTNESS vs an FP64 CPU
#     reference of the same math, computed from the
#     exact FP16 inputs (the project's calibrated
#     rulers, stated UP FRONT in the child code and
#     never tuned to pass): cosine >= 0.999 AND
#     rel RMS <= 0.01 for the FP16 kernel vs the
#     FP64 reference -- the same bars v1 passed.
#     Small shapes, head_dim 64 and 128, causal and
#     non-causal, every shape reported individually;
#     ANY shape failing means the kernel is NOT
#     correct and the verdict says so. torch SDPA
#     on the card is cross-checked against the same
#     reference as INFORMATION ONLY.
#   Stage 3 (child): DECODE-STEP TIMING. Single
#     query row (sq=1) against KV lengths 512 /
#     2048 / 4096, head_dim 64 and 128, rows=8
#     flattened batch*heads: the fused v2 kernel vs
#     (a) the unfused torch path and (b) torch SDPA
#     if it runs. Timing discipline: HIP/CUDA
#     events, warmup, median of repeats. DISCLOSURE:
#     the fused path is timed through the loader's
#     attention_into() with the output tensor
#     allocated ONCE before warmup, so the fused
#     figure is the kernel launch only (item 9's
#     proven *_into discipline); the unfused and
#     SDPA figures are full calls including their
#     output allocation, exactly as v1 timed them.
#     That asymmetry is stated in every timing
#     record. v1's original numbers ride along as
#     ORIGINALS for the v2-vs-v1 comparison.
#   Stage 4 (child): DELIVERABLE, gated. ONLY on
#     correctness PASS: the loader module
#     (gfx1010_attention_v2.py, MODULE_CODE below --
#     the exact text tested from the run folder)
#     AND the compiled DLL (gfx1010_attn2.dll) ship
#     into the gfx1010 venv's site-packages under
#     the item 4c ship discipline (in-venv
#     commonpath resolution with NO fallback, pre-
#     write commonpath re-verification, an existing
#     different-content file is NEVER overwritten,
#     post-copy SHA-256 verification), and a
#     catalog_entry for library-catalog.md entry #5
#     is emitted. The v2 names are DISTINCT from
#     v1's shipped gfx1010_attention.py /
#     gfx1010_attn.dll, so v2 can never overwrite
#     or be blocked by the v1 pair. On correctness
#     FAIL nothing ships and catalog_entry is None
#     -- gated in BOTH the child and the parent.
#
# LOAD ROUTE (chosen, stated up front): ctypes.
# The child imports the loader module from the run
# folder; the module loads gfx1010_attn2.dll with
# ctypes.CDLL and calls its extern "C" host
# launcher with raw device pointers taken from
# torch tensors on the verified gfx1010 device,
# on torch's current HIP stream. This mirrors the
# proven ctypes DLL route of items 4/4c/8. If the
# DLL cannot be loaded or the smoke launch fails,
# that is a recorded blocker with evidence -- the
# kernel is never silently re-implemented in
# torch ops.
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
# well under the 7200 s Joe Link agent hard cap;
# no writes outside this job's run folder plus
# the conditional site-packages ship (module +
# DLL, correctness-gated); argv-form subprocess
# only, stdin DEVNULL for children; stdlib-only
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
RUN_DIR = TEST_ROOT / ("run-fusedattnv2-" + time.strftime("%Y%m%d-%H%M%S"))
MODULE_NAME = "gfx1010_attention_v2.py"
KERNEL_NAME = "gfx1010_attn2.hip.cpp"
DLL_NAME = "gfx1010_attn2.dll"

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
    print("PROGRESS label=fused-attention done=%d "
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
# Copied from fsr-gate1b-prereq-stage.py, which
# carries mtp-sidecar-bench.py's fixed version.

def lm_loaded_models():
    """Fail-closed LM Studio gate check. Returns
    (status, detail): "loaded" / "clear" /
    "indeterminate" -- see fsr-gate1b for the full
    rationale. Connection-refused on the loopback
    port counts as "clear" (LM Studio not running);
    every other failure is "indeterminate" and
    callers MUST abort on it."""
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
        "before any kernel use and fails closed "
        "otherwise; indexes are never assumed.")
    log("  run dir (writable): %s" % RUN_DIR)
    log("  conditional ship targets (ONLY if "
        "correctness passes): <gfx1010 venv "
        "site-packages>\\%s and \\%s"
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
            "item": "S1",
            "status": "blocked",
            "verdict": ("not-run: RESULT_JSON serialise "
                        "error in parent")}))
    except Exception:
        print("RESULT_JSON status=blocked "
              "verdict=not-run: emit_result failed",
              flush=True)



# ---------------- the kernel source ----------------
# This exact text is written by the parent into the
# job run folder as gfx1010_attn2.hip.cpp, compiled
# there by the child with hipcc --offload-arch=
# gfx1010 into gfx1010_attn2.dll, and the loader
# module below calls its extern "C" host launcher.

KERNEL_CODE = r"""
// gfx1010_attn2.hip.cpp -- fused attention forward
// for the RX 5700 XT (gfx1010, RDNA1), v2 (SPEED
// SET item S1): the shared-memory / flash-style
// redesign of item 8's v1 kernel (library #3).
//
// What v1 did wrong for decode speed: one 64-thread
// block per (row, query); EVERY thread redundantly
// computed the full head_dim score for every key
// (64x redundant dot products), all loads went
// straight to global memory, no shared memory, no
// cooperation. Measured: 16-50x slower than the
// unfused torch path at decode.
//
// v2 design (the redesign is the deliverable):
//   - One workgroup of ATTN2_BLOCK (256) threads
//     per (row, query position); grid = (sq, rows).
//     Rows are batch*heads flattened by the caller.
//   - head_dim d <= ATTN2_MAX_D (256): thread t
//     OWNS dimension t (threads t >= d idle in the
//     dim-parallel steps and contribute 0.0f to
//     reductions). Each thread keeps exactly ONE
//     FP32 accumulator for its own dim -- the
//     output row is distributed across the block.
//   - Q row is loaded cooperatively into shared
//     memory (s_q) once per block.
//   - K and V are processed in tiles of ATTN2_TK
//     (16) keys. Each tile is loaded cooperatively
//     into shared memory (s_tile, FP16): every
//     thread loads a strided share of the tile's
//     TK*d elements, so each global element is
//     read exactly once per block (v1 re-read K
//     and V once per THREAD). The same LDS buffer
//     is reused for the V tile after the scores
//     for the tile are final.
//   - COOPERATIVE SCORES: for each key in the
//     tile, all 256 threads form the partial
//     product s_q[t] * K[j][t] for their own dim
//     simultaneously and a shared-memory tree
//     reduction (s_part) sums them -- the dot
//     product is computed ONCE, cooperatively,
//     instead of 64x redundantly as in v1.
//     Thread 0 scales and stores the score.
//   - FLASH-STYLE ONLINE SOFTMAX across tiles:
//     thread 0 maintains the FP32 running max m
//     and running sum l. Per tile: tile max ->
//     m_new = max(m, tile_max); correction
//     corr = exp(m - m_new) rescales l AND every
//     thread's accumulator; per-key weights
//     w_j = exp(s_j - m_new) are kept in shared
//     memory (s_score) for the V step. m/l/corr
//     are broadcast through shared scalars. This
//     is exactly v1's online-softmax math, lifted
//     from per-thread state to block state -- the
//     numerics (FP32 throughout, FP16 in/out) and
//     the correctness rulers are unchanged.
//   - V step: each thread accumulates its own
//     dim over the tile's keys from LDS:
//     acc = acc*corr + sum_j w_j * V[j][t].
//   - Causal masking is exact via position, as
//     v1: key j is visible to query position
//     p = qpos_offset + iq iff j <= p. Tiles past
//     the visible range are never entered and
//     keys past p inside the last tile are
//     excluded from the score/weight/V steps, so
//     causal cost is exact, never masked-after.
//   - head_dim support: 1..ATTN2_MAX_D (256). The
//     launcher rejects d outside that range. (v1
//     accepted up to 1024 via per-thread dim
//     subsets; v2 trades that range for the
//     dim-per-thread LDS design -- the tested and
//     catalogued shapes are d = 64 and 128, and
//     v1's module remains shipped for larger d.)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <math.h>

#define ATTN2_BLOCK 256
#define ATTN2_TK 16
#define ATTN2_MAX_D 256

#ifdef _WIN32
#define ATTN_EXPORT __declspec(dllexport)
#else
#define ATTN_EXPORT
#endif

template <typename T>
__device__ __forceinline__ T attn2_from_float(float x);
template <>
__device__ __forceinline__ float
attn2_from_float<float>(float x) { return x; }
template <>
__device__ __forceinline__ __half
attn2_from_float<__half>(float x) {
    return __float2half(x);
}

template <typename OUT_T>
__global__ void gfx1010_attn2_kernel(
        const __half* __restrict__ Q,
        const __half* __restrict__ K,
        const __half* __restrict__ V,
        OUT_T* __restrict__ Out,
        int sq, int skv, int d,
        float scale, int causal, int qpos_offset) {
    const int iq = (int)blockIdx.x;
    const int r = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const __half* q = Q + ((size_t)r * (size_t)sq
                           + (size_t)iq) * (size_t)d;
    const __half* kk = K + (size_t)r * (size_t)skv
                           * (size_t)d;
    const __half* vv = V + (size_t)r * (size_t)skv
                           * (size_t)d;
    OUT_T* o = Out + ((size_t)r * (size_t)sq
                      + (size_t)iq) * (size_t)d;
    const int qpos = qpos_offset + iq;
    const int nvis_total = causal
        ? min(skv, qpos + 1) : skv;

    __shared__ float s_q[ATTN2_MAX_D];
    __shared__ __half s_tile[ATTN2_TK][ATTN2_MAX_D];
    __shared__ float s_part[ATTN2_BLOCK];
    __shared__ float s_score[ATTN2_TK];
    __shared__ float s_m;
    __shared__ float s_l;
    __shared__ float s_corr;

    // Cooperative Q load: one element per thread.
    s_q[tid] = (tid < d) ? __half2float(q[tid]) : 0.0f;
    if (tid == 0) {
        s_m = -INFINITY;
        s_l = 0.0f;
        s_corr = 1.0f;
    }
    float acc = 0.0f;
    __syncthreads();

    for (int t0 = 0; t0 < nvis_total; t0 += ATTN2_TK) {
        const int tk = min(ATTN2_TK, nvis_total - t0);
        const int elems = tk * d;
        // Cooperative K tile load into LDS: each
        // global element read once per block.
        for (int e = tid; e < elems; e += ATTN2_BLOCK)
            s_tile[e / d][e % d] =
                kk[(size_t)(t0 + e / d) * (size_t)d
                   + (size_t)(e % d)];
        __syncthreads();
        // Cooperative scores: one LDS tree
        // reduction per key; the dot product is
        // computed once, by all threads together.
        for (int j = 0; j < tk; j++) {
            s_part[tid] = (tid < d)
                ? s_q[tid]
                  * __half2float(s_tile[j][tid])
                : 0.0f;
            __syncthreads();
            for (int stride = ATTN2_BLOCK / 2;
                 stride > 0; stride >>= 1) {
                if (tid < stride)
                    s_part[tid] += s_part[tid + stride];
                __syncthreads();
            }
            if (tid == 0)
                s_score[j] = s_part[0] * scale;
            __syncthreads();
        }
        // Flash-style online-softmax tile update
        // (thread 0 owns m/l; broadcast via LDS).
        if (tid == 0) {
            float tmax = s_score[0];
            for (int j = 1; j < tk; j++)
                tmax = fmaxf(tmax, s_score[j]);
            const float mn = fmaxf(s_m, tmax);
            const float corr = expf(s_m - mn);
            float sum = 0.0f;
            for (int j = 0; j < tk; j++) {
                s_score[j] = expf(s_score[j] - mn);
                sum += s_score[j];
            }
            s_l = s_l * corr + sum;
            s_m = mn;
            s_corr = corr;
        }
        __syncthreads();
        // Cooperative V tile load into the SAME
        // LDS buffer (scores are final in s_score).
        for (int e = tid; e < elems; e += ATTN2_BLOCK)
            s_tile[e / d][e % d] =
                vv[(size_t)(t0 + e / d) * (size_t)d
                   + (size_t)(e % d)];
        __syncthreads();
        // Each thread accumulates its own dim.
        if (tid < d) {
            float a = acc * s_corr;
            for (int j = 0; j < tk; j++)
                a += s_score[j]
                     * __half2float(s_tile[j][tid]);
            acc = a;
        }
        __syncthreads();
    }
    if (tid < d) {
        const float inv = (s_l > 0.0f)
            ? (1.0f / s_l) : 0.0f;
        o[tid] = attn2_from_float<OUT_T>(acc * inv);
    }
}

extern "C" ATTN_EXPORT int gfx1010_attn2_abi(void) {
    return 1;
}

extern "C" ATTN_EXPORT const char*
gfx1010_attn2_error_string(int code) {
    return hipGetErrorString((hipError_t)code);
}

// Host launcher. All pointers are HIP device
// pointers owned by the caller (torch tensors).
// stream is the caller's HIP stream handle (the
// loader passes torch's current stream), so kernel
// ordering composes with torch work. Returns 0 on
// success, else the hipError_t code.
extern "C" ATTN_EXPORT int gfx1010_attn2_launch(
        int device,
        const void* q, const void* k, const void* v,
        void* out, int out_fp32,
        int rows, int sq, int skv, int d,
        float scale, int causal, int qpos_offset,
        void* stream) {
    if (d < 1 || d > ATTN2_MAX_D)
        return (int)hipErrorInvalidValue;
    if (rows < 1 || sq < 1 || skv < 1)
        return (int)hipErrorInvalidValue;
    if (causal && qpos_offset < 0)
        return (int)hipErrorInvalidValue;
    hipError_t e = hipSetDevice(device);
    if (e != hipSuccess) return (int)e;
    dim3 grid((unsigned)sq, (unsigned)rows);
    dim3 block(ATTN2_BLOCK);
    hipStream_t st = (hipStream_t)stream;
    if (out_fp32) {
        gfx1010_attn2_kernel<float><<<grid, block, 0,
            st>>>((const __half*)q, (const __half*)k,
                  (const __half*)v, (float*)out,
                  sq, skv, d, scale, causal,
                  qpos_offset);
    } else {
        gfx1010_attn2_kernel<__half><<<grid, block, 0,
            st>>>((const __half*)q, (const __half*)k,
                  (const __half*)v, (__half*)out,
                  sq, skv, d, scale, causal,
                  qpos_offset);
    }
    return (int)hipGetLastError();
}
"""


# ---------------- the deliverable module ----------------
# This exact text is written by the parent into the
# job run folder as gfx1010_attention_v2.py, imported
# from there for the tests, and copied (together
# with the compiled gfx1010_attn2.dll) into the
# venv's site-packages ONLY if correctness passes.

MODULE_CODE = r"""
# gfx1010_attention_v2.py -- fused attention forward
# for the RX 5700 XT (gfx1010, RDNA1), via the
# hand-written HIP kernel in gfx1010_attn2.dll
# (compiled by hipcc --offload-arch=gfx1010 from
# gfx1010_attn2.hip.cpp; kernel source + build log
# live in the job run folder that produced this
# module).
#
# Project library entry #5 for Cory's RX 5700 XT
# ROCm project (SPEED SET item S1; the v2 of
# item 8 / library entry #3). The v2
# kernel is the shared-memory / flash-style
# redesign of v1: one 256-thread workgroup per
# (row, query position); Q row and K/V tiles of
# 16 keys loaded cooperatively into shared memory
# (each global element read once per block);
# scores computed cooperatively by a shared-memory
# tree reduction over dims (v1 recomputed the full
# score redundantly in every thread); flash-style
# online softmax with FP32 running max/sum and
# per-tile rescaling; each thread accumulates
# exactly one head_dim element. Q/K/V FP16 in,
# FP16 out (FP32-out variant available), head_dim
# 1..256 (v1's module remains the route for
# larger head_dim). Proven correct against an
# FP64 CPU reference at cosine >= 0.999 / rel RMS
# <= 0.01 by the job that built it; decode-step
# speed vs the unfused torch path and vs v1's
# recorded numbers is in the catalog entry,
# honestly, whatever it was.
#
# Interface:
#   attn = Gfx1010Attention()   # verifies the
#       device by NAME (contains 5700) AND arch
#       (gcnArchName is gfx1010, optionally with
#       a :feature suffix, e.g. gfx1010:xnack-)
#       via torch, loads
#       the DLL, checks its ABI; fails closed
#       otherwise, before any launch.
#   out = attn.attention(q, k, v, causal=False,
#       qpos_offset=0, scale=None, out_dtype=None)
#       q: [rows, sq, d] FP16 on the pinned device
#       k, v: [rows, skv, d] FP16, same device
#       rows = batch*heads flattened by the caller.
#       scale defaults to 1/sqrt(d). out_dtype is
#       FP16 (default) or FP32. Causal masking:
#       key j visible to query position
#       qpos_offset + iq iff j <= that position
#       (decode step: sq=1, qpos_offset=skv-1).
#   attn.attention_into(q, k, v, out, ...) writes
#       into a caller-supplied out tensor (shape
#       [rows, sq, d], FP16 or FP32, on the pinned
#       device; q, k, v and out must all be
#       contiguous -- non-contiguous tensors are
#       rejected, never silently copied) and
#       returns it -- for callers that
#       allocate the output once and reuse it
#       (e.g. timing loops); attention() is the
#       allocating wrapper over it.
#
# Requires: torch (the venv's ROCm build) and
# gfx1010_attn2.dll beside this module (or at an
# explicit dll_path). The DLL's HIP runtime
# dependency is satisfied by registering the
# venv's _rocm_sdk_core bin dirs for DLL search
# before the load (torch has normally loaded
# amdhip64 already by then).
import ctypes
import glob
import math
import os
import site as _site

import torch

_DLL_NAME = "gfx1010_attn2.dll"
_ABI_EXPECTED = 1
_MAX_D = 256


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


class Gfx1010Attention:
    # Verified context: the HIP device is pinned by
    # name (contains 5700) AND arch (gfx1010)
    # through torch BEFORE the DLL is loaded, and
    # the DLL's ABI is checked before any launch.
    # Any failure raises; there is no fallback
    # device and no torch-ops re-implementation.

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
        lib.gfx1010_attn2_abi.restype = ctypes.c_int
        lib.gfx1010_attn2_abi.argtypes = []
        lib.gfx1010_attn2_error_string.restype = \
            ctypes.c_char_p
        lib.gfx1010_attn2_error_string.argtypes = \
            [ctypes.c_int]
        lib.gfx1010_attn2_launch.restype = ctypes.c_int
        lib.gfx1010_attn2_launch.argtypes = [
            ctypes.c_int, VP, VP, VP, VP,
            ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_float,
            ctypes.c_int, ctypes.c_int, VP]
        self._lib = lib
        abi = lib.gfx1010_attn2_abi()
        if abi != _ABI_EXPECTED:
            raise RuntimeError(
                "gfx1010_attn2.dll ABI %s, expected %s"
                % (abi, _ABI_EXPECTED))
        self.abi = abi

    def _err(self, rc):
        try:
            s = self._lib.gfx1010_attn2_error_string(rc)
            return s.decode("utf-8", "replace") \
                if s else "unknown"
        except Exception:
            return "unknown"

    def _check_tensor(self, t, name):
        if not isinstance(t, torch.Tensor):
            raise TypeError("%s is not a torch tensor"
                            % name)
        if t.dtype != torch.float16:
            raise TypeError(
                "%s must be FP16, got %s"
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
        if t.dim() != 3:
            raise ValueError(
                "%s must be [rows, seq, d], got shape "
                "%s" % (name, tuple(t.shape)))

    def attention_into(self, q, k, v, out,
                       causal=False, qpos_offset=0,
                       scale=None):
        # Caller-supplied output: out must already
        # be a [rows, sq, d] FP16 or FP32 tensor on
        # the pinned device; it is written in place
        # and returned. The kernel launch is the
        # only work done here -- no allocation --
        # which is what timing loops should call.
        # The kernel's pointer arithmetic assumes a
        # contiguous [rows, seq, d] layout for every
        # tensor, so q, k, v and out must ALL be
        # contiguous: a non-contiguous tensor is
        # rejected with ValueError, never silently
        # copied (a copy of out would leave the
        # caller's tensor unwritten). For causal
        # attention qpos_offset must be >= 0, so
        # every query position sees at least one
        # key; a negative offset is rejected before
        # any launch.
        self._check_tensor(q, "q")
        self._check_tensor(k, "k")
        self._check_tensor(v, "v")
        for _t, _name in ((q, "q"), (k, "k"),
                          (v, "v")):
            if not _t.is_contiguous():
                raise ValueError(
                    "%s must be contiguous "
                    "[rows, seq, d]; got a "
                    "non-contiguous tensor (no silent "
                    "copy is made)" % _name)
        rows, sq, d = (int(q.shape[0]), int(q.shape[1]),
                       int(q.shape[2]))
        if int(k.shape[0]) != rows \
                or int(v.shape[0]) != rows \
                or int(k.shape[2]) != d \
                or int(v.shape[2]) != d:
            raise ValueError(
                "q/k/v row and head_dim mismatch: "
                "q %s k %s v %s"
                % (tuple(q.shape), tuple(k.shape),
                   tuple(v.shape)))
        skv = int(k.shape[1])
        if int(v.shape[1]) != skv:
            raise ValueError("k/v seq mismatch")
        if rows < 1 or sq < 1 or skv < 1:
            raise ValueError(
                "rows, sq and skv must all be >= 1, "
                "got rows=%d sq=%d skv=%d"
                % (rows, sq, skv))
        if causal and int(qpos_offset) < 0:
            raise ValueError(
                "qpos_offset must be >= 0 for causal "
                "attention, got %d"
                % int(qpos_offset))
        if d < 1 or d > _MAX_D:
            raise ValueError(
                "head_dim %d outside 1..%d"
                % (d, _MAX_D))
        if not isinstance(out, torch.Tensor):
            raise TypeError("out is not a torch tensor")
        if out.dtype not in (torch.float16,
                             torch.float32):
            raise TypeError(
                "out must be FP16 or FP32, got %s"
                % (out.dtype,))
        if not out.is_cuda:
            raise TypeError("out is not on a HIP device")
        oidx = out.device.index
        if oidx is None:
            oidx = torch.cuda.current_device()
        if oidx != self.device_index:
            raise RuntimeError(
                "out is on device %s, not the pinned "
                "gfx1010 device %s"
                % (oidx, self.device_index))
        if tuple(out.shape) != (rows, sq, d):
            raise ValueError(
                "out must be [rows, sq, d] = %s, got "
                "shape %s"
                % ((rows, sq, d), tuple(out.shape)))
        if not out.is_contiguous():
            raise ValueError(
                "out must be contiguous "
                "[rows, sq, d]; got a non-contiguous "
                "tensor (it is written in place, so "
                "no silent copy is made)")
        out_dtype = out.dtype
        if scale is None:
            scale = 1.0 / math.sqrt(float(d))
        stream = torch.cuda.current_stream(
            self.device_index).cuda_stream
        rc = self._lib.gfx1010_attn2_launch(
            self.device_index,
            ctypes.c_void_p(q.data_ptr()),
            ctypes.c_void_p(k.data_ptr()),
            ctypes.c_void_p(v.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            1 if out_dtype == torch.float32 else 0,
            rows, sq, skv, d, float(scale),
            1 if causal else 0, int(qpos_offset),
            ctypes.c_void_p(int(stream)))
        if rc != 0:
            raise RuntimeError(
                "gfx1010_attn2_launch rc=%d (%s)"
                % (rc, self._err(rc)))
        return out

    def attention(self, q, k, v, causal=False,
                  qpos_offset=0, scale=None,
                  out_dtype=None):
        # Allocating wrapper over attention_into:
        # validates out_dtype, allocates the output
        # once for this call, and delegates. Timing
        # code should call attention_into directly
        # with a pre-allocated output.
        if out_dtype is None:
            out_dtype = torch.float16
        if out_dtype not in (torch.float16,
                             torch.float32):
            raise ValueError(
                "out_dtype must be FP16 or FP32")
        if not isinstance(q, torch.Tensor) \
                or q.dim() != 3:
            raise ValueError(
                "q must be a [rows, sq, d] tensor")
        dev = torch.device("cuda", self.device_index)
        out = torch.empty(
            (int(q.shape[0]), int(q.shape[1]),
             int(q.shape[2])), dtype=out_dtype,
            device=dev)
        return self.attention_into(
            q, k, v, out, causal=causal,
            qpos_offset=qpos_offset, scale=scale)
"""



# ---------------- the child ----------------
# Runs INSIDE the gfx1010 venv (torch available).
# Stage 0 toolchain -> stage 1 compile -> stage 2
# correctness -> stage 3 decode timing -> stage 4
# gated ship + catalog. Writes its results JSON
# after every stage; RESULT-worthy verdicts on
# every exit path.

CHILD_CODE = r"""
# fusedattn_child.py -- child of
# fused-attention-v2.py (SPEED SET item S1). Runs
# inside the gfx1010 venv.
import hashlib
import importlib.util
import json
import math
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

# The calibrated rulers, stated UP FRONT (see the
# parent header for the justification): the FP16
# kernel vs an FP64 CPU reference of the same math
# computed from the exact FP16 inputs must reach
# cosine >= 0.999 AND rel RMS <= 0.01 on EVERY
# correctness shape. Never tuned to pass.
COS_TOL = 0.999
REL_RMS_TOL = 0.01

# Correctness shapes: (batch, heads, sq, skv,
# head_dim, causal, qpos_offset). Rows fed to the
# kernel = batch*heads flattened.
CORRECTNESS_SHAPES = [
    (1, 4, 64, 64, 64, False, 0),
    (1, 4, 64, 64, 64, True, 0),
    (2, 4, 128, 128, 64, True, 0),
    (1, 8, 256, 256, 128, False, 0),
    (2, 8, 96, 96, 128, True, 0),
    (1, 4, 1, 256, 64, True, 255),
    (1, 4, 33, 129, 128, True, 0),
    (2, 4, 128, 128, 128, False, 0),
    (1, 4, 1, 512, 128, False, 0),
]
# One shape is re-run with the FP32-output variant
# of the same kernel, same rulers.
FP32_OUT_SHAPE = (1, 4, 64, 64, 64, True, 0)

# Decode-step timing: rows=8 flattened batch*heads,
# sq=1, qpos_offset=skv-1, causal=True.
TIMING_ROWS = 8
TIMING_SKVS = [512, 2048, 4096]
TIMING_DS = [64, 128]
TIMING_WARMUP = 10
TIMING_REPS = 15

# ORIGINALS: item S1's predecessor numbers, from
# library catalog entry #3 (item 8, job
# 20261209-123435-fused-attention, same timing
# discipline: sq=1, rows=8, HIP/CUDA events, warmup
# 10, median of 15). Fused v1 was recorded per
# config; the unfused torch and SDPA figures were
# recorded in the catalog only as ranges across
# all six configs, so they are carried here as
# ranges -- no per-config unfused/SDPA original is
# invented. These ride along in every timing
# record and in the parent's RESULT_JSON summary
# (as ORIGINALS) for the v2-vs-v1 comparison.
V1_FUSED_MS = {
    (64, 512): 2.28, (64, 2048): 11.00,
    (64, 4096): 21.75,
    (128, 512): 4.42, (128, 2048): 21.61,
    (128, 4096): 43.21,
}
ORIGINALS = {
    "source": ("library catalog entry #3 (item 8, "
               "job 20261209-123435-fused-attention)"),
    "fused_v1_ms_by_d_skv": {
        "64/512": 2.28, "64/2048": 11.00,
        "64/4096": 21.75,
        "128/512": 4.42, "128/2048": 21.61,
        "128/4096": 43.21},
    "fused_v1_ms_range": [2.28, 43.21],
    "unfused_torch_ms_range": [0.14, 0.84],
    "sdpa_ms_range": [0.19, 0.96],
}

T0 = time.time()


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=fused-attention done=%d "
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


def err_metrics(np, got_f32, ref_f32):
    diff = got_f32.astype(np.float64) \
        - ref_f32.astype(np.float64)
    rms_err = float(np.sqrt(np.mean(diff * diff)))
    rms_ref = float(np.sqrt(np.mean(
        ref_f32.astype(np.float64) ** 2)))
    rel = rms_err / rms_ref if rms_ref > 0 else None
    denom = float(np.linalg.norm(got_f32)
                  * np.linalg.norm(ref_f32))
    cos = float(np.sum(got_f32.astype(np.float64)
                       * ref_f32.astype(np.float64))
                / denom) if denom > 0 else None
    return {"max_abs_err": float(np.max(np.abs(diff))),
            "rms_err": rms_err,
            "rms_ref": rms_ref,
            "rel_rms_err": rel,
            "cosine": cos,
            "finite": bool(np.all(np.isfinite(got_f32)))}


# ---------------- stage 0: toolchain ----------------

HIPCC_RELS = [
    r"Lib\site-packages\_rocm_sdk_core\bin\hipcc.exe",
    r"Lib\site-packages\_rocm_sdk_core\bin\hipcc.bat",
    r"Scripts\hipcc.exe",
    r"Scripts\hipcc.bat",
    r"bin\hipcc.exe",
]


def find_toolchain(expect_root, base_dir):
    # Bounded, logged search. Order: the gfx1010
    # venv FIRST (its own ROCm tree), then the
    # sibling project venvs (venv-rocm10 is where
    # the ext-e4 probes found and used this SDK's
    # hipcc). Every candidate path checked is
    # recorded -- that list is the evidence if
    # hipcc turns out to be absent.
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
        # bounded glob for other _rocm_sdk* layouts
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
    # C++ compiler evidence: hipcc on this SDK
    # drives its bundled clang; record what is
    # actually beside it, plus PATH compilers.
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
    # torch.utils.cpp_extension availability is
    # recorded as evidence only; the load route is
    # the ctypes DLL route (see parent header).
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



# ---------------- references ----------------

def ref_attention_fp64(torch, q_cpu, k_cpu, v_cpu,
                       scale, causal, qpos_offset):
    # The ruler: the same math in FP64 on CPU, from
    # the exact FP16 inputs the kernel received.
    qd = q_cpu.double()
    kd = k_cpu.double()
    vd = v_cpu.double()
    s = torch.matmul(qd, kd.transpose(-1, -2)) * scale
    if causal:
        sq = q_cpu.shape[1]
        skv = k_cpu.shape[1]
        qi = (torch.arange(sq).view(-1, 1)
              + int(qpos_offset))
        kj = torch.arange(skv).view(1, -1)
        s = s.masked_fill(kj > qi, float("-inf"))
    p = torch.softmax(s, dim=-1)
    return torch.matmul(p, vd)


def unfused_decode_torch(torch, q, k, v, scale):
    # The unfused comparison path for the timing
    # stage: explicit scores + softmax + weighted
    # sum in torch on the card, FP32 internal math,
    # FP16 out. This is a torch-ops BASELINE for
    # timing only -- never a substitute for the
    # kernel in the correctness gate.
    s = torch.matmul(q.float(),
                     k.float().transpose(-1, -2)) * scale
    p = torch.softmax(s, dim=-1)
    return torch.matmul(p, v.float()).to(torch.float16)


def main():
    env_dir = sys.argv[1]
    out_path = sys.argv[2]
    run_dir = Path(sys.argv[3])
    module_name = sys.argv[4]
    kernel_name = sys.argv[5]
    dll_name = sys.argv[6]
    base_dir = Path(sys.argv[7])
    expect_root = Path(env_dir).resolve()
    log("fused attention child env_dir=%s" % env_dir)
    log("run dir: %s" % run_dir)
    state = {"env_dir": env_dir,
             "run_dir": str(run_dir),
             "tests": {},
             "correctness_shapes": [],
             "records_timing": [],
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
    # NAME + arch, never an assumed index. The
    # loader module re-verifies independently; this
    # gate protects the toolchain/compile stages'
    # smoke work too.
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
                       "arch": "gfx1010",
                       "arch_confirmed": True}
    log("device gate: pinned HIP device %d: %s "
        "(gcnArchName gfx1010 confirmed)"
        % (dev_index, dev_name))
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
    try:
        spec = importlib.util.spec_from_file_location(
            "gfx1010_attention_v2", str(module_path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        attn = mod.Gfx1010Attention(
            dll_path=str(dll_path))
        load_rec["module_device"] = {
            "index": attn.device_index,
            "name": attn.device_name,
            "arch": attn.arch}
        load_rec["dll_path"] = attn.dll_path
        load_rec["abi"] = attn.abi
        # Smoke launch: the functional arch proof --
        # a wrong-arch image cannot launch on the
        # pinned gfx1010 device.
        g = torch.Generator(device="cpu")
        g.manual_seed(SEED + 1)
        qs = torch.randn((1, 1, 64), generator=g) \
            .half()
        ks = torch.randn((1, 4, 64), generator=g) \
            .half()
        vs = torch.randn((1, 4, 64), generator=g) \
            .half()
        dev = torch.device("cuda", dev_index)
        out_s = attn.attention(qs.to(dev), ks.to(dev),
                               vs.to(dev))
        torch.cuda.synchronize()
        load_rec["smoke"] = {
            "shape": [1, 1, 64],
            "finite": bool(
                torch.all(torch.isfinite(
                    out_s.float().cpu())))}
        load_rec["pass"] = bool(load_rec["smoke"]
                                ["finite"])
        log("  load route OK: module pinned device "
            "%s (%s), DLL %s, ABI %s; smoke launch "
            "finite=%s"
            % (attn.device_index, attn.device_name,
               attn.dll_path, attn.abi,
               load_rec["smoke"]["finite"]))
    except Exception as e:
        load_rec["error"] = "%r" % (e,)
        log("  load route FAILED: %r" % (e,))
    state["tests"]["load_route"] = load_rec
    save()
    if not load_rec["pass"]:
        state["blocked_reason"] = (
            "no load route verified: the hipcc-built "
            "DLL did not load / smoke-launch through "
            "the ctypes route: %s"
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


    # ---------- stage 2: correctness --------------
    log("--- stage 2: correctness vs FP64 CPU "
        "reference (rulers: cosine >= %.3f, rel RMS "
        "<= %.3f, every shape) ---"
        % (COS_TOL, REL_RMS_TOL))
    dev = torch.device("cuda", dev_index)
    corr_all_pass = True
    corr_done = 0

    def run_correctness_shape(shape, out_dtype, tag):
        (b, h, sq, skv, d, causal, off) = shape
        rows = b * h
        scale = 1.0 / math.sqrt(float(d))
        g = torch.Generator(device="cpu")
        g.manual_seed(SEED + 1000 + corr_done * 17
                      + (0 if out_dtype
                           == torch.float16 else 500000))
        q_cpu = torch.randn((rows, sq, d),
                            generator=g).half()
        k_cpu = torch.randn((rows, skv, d),
                            generator=g).half()
        v_cpu = torch.randn((rows, skv, d),
                            generator=g).half()
        ref = ref_attention_fp64(
            torch, q_cpu, k_cpu, v_cpu, scale, causal,
            off)
        got = attn.attention(
            q_cpu.to(dev), k_cpu.to(dev),
            v_cpu.to(dev), causal=causal,
            qpos_offset=off, scale=scale,
            out_dtype=out_dtype)
        torch.cuda.synchronize()
        met = err_metrics(
            np, got.float().cpu().numpy(),
            ref.float().numpy())
        ok = bool(met["finite"]
                  and met["cosine"] is not None
                  and met["cosine"] >= COS_TOL
                  and met["rel_rms_err"] is not None
                  and met["rel_rms_err"] <= REL_RMS_TOL)
        rec = {"tag": tag, "batch": b, "heads": h,
               "rows": rows, "sq": sq, "skv": skv,
               "head_dim": d, "causal": causal,
               "qpos_offset": off,
               "out_dtype": str(out_dtype),
               "reference": ("FP64 CPU attention from "
                             "the exact FP16 inputs"),
               "metrics": met, "pass": ok}
        # SDPA cross-check: information only, never
        # the gate. is_causal in SDPA means offset-0
        # causal, so it is only comparable when
        # causal is False, or causal with offset 0
        # and sq == skv.
        sdpa_info = {"attempted": False}
        try:
            if (not causal) or (off == 0 and sq == skv):
                sdpa_info["attempted"] = True
                with torch.no_grad():
                    got_s = torch.nn.functional \
                        .scaled_dot_product_attention(
                            q_cpu.to(dev).float(),
                            k_cpu.to(dev).float(),
                            v_cpu.to(dev).float(),
                            is_causal=bool(causal))
                torch.cuda.synchronize()
                met_s = err_metrics(
                    np, got_s.cpu().numpy(),
                    ref.float().numpy())
                sdpa_info["metrics_vs_fp64_ref"] = met_s
            else:
                sdpa_info["note"] = (
                    "not comparable: SDPA is_causal "
                    "has no qpos_offset form")
        except Exception as e:
            sdpa_info["error"] = "%r" % (e,)
        rec["sdpa_fp32_info_only"] = sdpa_info
        state["correctness_shapes"].append(rec)
        log("  shape %s b=%d h=%d sq=%d skv=%d d=%d "
            "causal=%s off=%d out=%s: cosine %s, "
            "rel RMS %s, max abs %s -> %s"
            % (tag, b, h, sq, skv, d, causal, off,
               out_dtype, met["cosine"],
               met["rel_rms_err"], met["max_abs_err"],
               "PASS" if ok else "FAIL"))
        return ok

    for shape in CORRECTNESS_SHAPES:
        if deadline_hit():
            log("  correctness stopped: soft deadline")
            corr_all_pass = False
            break
        ok = run_correctness_shape(
            shape, torch.float16, "fp16")
        corr_done += 1
        if not ok:
            corr_all_pass = False
        save()
    if corr_all_pass and not deadline_hit():
        ok32 = run_correctness_shape(
            FP32_OUT_SHAPE, torch.float32, "fp32-out")
        corr_done += 1
        if not ok32:
            corr_all_pass = False
        save()
    state["tests"]["correctness"] = {
        "pass": bool(corr_all_pass and corr_done
                     == len(CORRECTNESS_SHAPES) + 1),
        "shapes_run": corr_done,
        "shapes_total": len(CORRECTNESS_SHAPES) + 1,
        "rulers": {"cosine_min": COS_TOL,
                   "rel_rms_max": REL_RMS_TOL,
                   "reference": ("FP64 CPU attention "
                                 "from the exact FP16 "
                                 "inputs")}}
    log("  correctness: %s (%d/%d shapes)"
        % ("PASS" if state["tests"]["correctness"]
           ["pass"] else "FAIL", corr_done,
           len(CORRECTNESS_SHAPES) + 1))
    save()
    progress(5, 8, "correctness-done")

    # ---------- stage 3: decode timing ------------
    # Runs regardless of the correctness verdict
    # ONLY if correctness passed (timing a wrong
    # kernel would catalog a meaningless number);
    # on correctness FAIL timing records not-run.
    timing_rec = {"pass": False}
    if not state["tests"]["correctness"]["pass"]:
        timing_rec["not_run"] = (
            "correctness did not pass; timing a "
            "kernel that is not proven correct would "
            "produce a meaningless catalog number")
        log("  timing: not-run (correctness FAIL)")
    else:
        log("--- stage 3: decode-step timing "
            "(sq=1, rows=%d, events, warmup %d, "
            "median of %d) ---"
            % (TIMING_ROWS, TIMING_WARMUP, TIMING_REPS))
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

        for d in TIMING_DS:
            for skv in TIMING_SKVS:
                if deadline_hit():
                    log("  timing stopped: soft "
                        "deadline")
                    timing_done = False
                    break
                scale = 1.0 / math.sqrt(float(d))
                g = torch.Generator(device="cpu")
                g.manual_seed(SEED + 5000 + d + skv)
                q_cpu = torch.randn(
                    (TIMING_ROWS, 1, d),
                    generator=g).half()
                k_cpu = torch.randn(
                    (TIMING_ROWS, skv, d),
                    generator=g).half()
                v_cpu = torch.randn(
                    (TIMING_ROWS, skv, d),
                    generator=g).half()
                q = q_cpu.to(dev)
                k = k_cpu.to(dev)
                v = v_cpu.to(dev)

                # Fused v2 timed region: the
                # attention_into kernel launch ONLY,
                # with the output tensor allocated
                # ONCE here, before warmup (item 9's
                # *_into discipline). The unfused and
                # SDPA regions below are full calls
                # including their output allocation,
                # exactly as v1 timed them; the
                # asymmetry is recorded in each
                # timing record's discipline text.
                fused_out = torch.empty(
                    (TIMING_ROWS, 1, d),
                    dtype=torch.float16, device=dev)

                def fused_fn():
                    return attn.attention_into(
                        q, k, v, fused_out, causal=True,
                        qpos_offset=skv - 1,
                        scale=scale)

                def unfused_fn():
                    return unfused_decode_torch(
                        torch, q, k, v, scale)

                fused_ms = time_fn(fused_fn)
                unfused_ms = time_fn(unfused_fn)
                sdpa_ms = None
                sdpa_err = None
                try:
                    def sdpa_fn():
                        return torch.nn.functional \
                            .scaled_dot_product_attention(
                                q, k, v)
                    sdpa_ms = time_fn(sdpa_fn)
                except Exception as e:
                    sdpa_err = "%r" % (e,)
                rec = {"rows": TIMING_ROWS, "sq": 1,
                       "skv": skv, "head_dim": d,
                       "causal": True,
                       "qpos_offset": skv - 1,
                       "fused_ms": fused_ms,
                       "unfused_torch_ms": unfused_ms,
                       "ratio_unfused_over_fused":
                           (unfused_ms / fused_ms)
                           if fused_ms else None,
                       "sdpa_ms": sdpa_ms,
                       "sdpa_error": sdpa_err,
                       "fused_v1_original_ms":
                           V1_FUSED_MS[(d, skv)],
                       "ratio_v1_over_v2":
                           (V1_FUSED_MS[(d, skv)]
                            / fused_ms)
                           if fused_ms else None,
                       "originals": ORIGINALS,
                       "discipline": (
                           "HIP/CUDA events, warmup "
                           "%d, median of %d single "
                           "calls; fused v2 region is "
                           "the attention_into kernel "
                           "launch only (output "
                           "pre-allocated once before "
                           "warmup), unfused and SDPA "
                           "regions are full calls "
                           "including output allocation"
                           % (TIMING_WARMUP,
                              TIMING_REPS))}
                state["records_timing"].append(rec)
                log("  decode d=%d skv=%d: fused v2 "
                    "%.4f ms, unfused torch %.4f ms "
                    "(ratio %s), SDPA %s, fused v1 "
                    "original %.2f ms (v1/v2 %s)"
                    % (d, skv, fused_ms, unfused_ms,
                       rec["ratio_unfused_over_fused"],
                       ("%.4f ms" % sdpa_ms)
                       if sdpa_ms is not None
                       else "n/a (%s)" % sdpa_err,
                       rec["fused_v1_original_ms"],
                       rec["ratio_v1_over_v2"]))
                save()
            if not timing_done:
                break
        timing_rec = {
            "pass": bool(
                timing_done
                and len(state["records_timing"])
                == len(TIMING_DS) * len(TIMING_SKVS)),
            "configs": len(state["records_timing"]),
            "note": ("speed is reported honestly; "
                     "no speed threshold gates this "
                     "stage -- v2 may still lose to "
                     "the unfused path at some "
                     "configs, and if it does the "
                     "numbers say so"),
            "originals": ORIGINALS}
    state["tests"]["timing"] = timing_rec
    save()
    progress(6, 8, "timing-done")

    # ---------- stage 4: ship + catalog -----------
    log("--- stage 4: ship decision + catalog ---")
    corr_pass = bool(state["tests"]["correctness"]
                     ["pass"])
    ship = {"attempted": False, "shipped": False,
            "reason": None, "targets": None}
    if not corr_pass:
        ship["reason"] = ("correctness did not pass; "
                          "nothing ships (module and "
                          "DLL stay in the run folder)")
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
                                "correctness passed; "
                                "module + DLL copied "
                                "into site-packages "
                                "and verified by "
                                "SHA-256")
        except Exception as e:
            ship["reason"] = "ship exception: %r" % (e,)
    state["ship"] = ship
    log("  ship: attempted=%s shipped=%s reason=%s "
        "targets=%s" % (ship["attempted"],
                        ship["shipped"], ship["reason"],
                        ship["targets"]))
    save()

    # Catalog entry #5: built ONLY on correctness
    # PASS in the child (item 7 F4 gate); the
    # parent forwards it only on the same gate.
    if corr_pass:
        state["catalog_entry"] = {
            "entry": 5,
            "item": "S1",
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
                "extern C launcher): one 256-thread "
                "workgroup per (row, query position), "
                "thread-per-dim output, Q row + K/V "
                "tiles of 16 keys cooperatively "
                "loaded into shared memory, scores "
                "computed cooperatively by a shared-"
                "memory tree reduction, flash-style "
                "online softmax with FP32 running "
                "max/sum and per-tile rescaling, "
                "FP16 in/out (FP32-out variant), "
                "head_dim 1..256, exact causal via "
                "qpos_offset. Supersedes entry #3's "
                "v1 kernel for head_dim <= 256; v1 "
                "remains the route above that"),
            "originals_v1": ORIGINALS,
            "device": state["device"]["name"],
            "arch": "gfx1010",
            "toolchain": {
                "hipcc": tc["hipcc"],
                "hipcc_origin": tc["hipcc_origin"],
                "hipcc_version": tc["hipcc_version"]},
            "shapes": {
                "correctness": [
                    {"batch": s["batch"],
                     "heads": s["heads"],
                     "sq": s["sq"], "skv": s["skv"],
                     "head_dim": s["head_dim"],
                     "causal": s["causal"],
                     "qpos_offset": s["qpos_offset"],
                     "out_dtype": s["out_dtype"]}
                    for s in
                    state["correctness_shapes"]],
                "timing": {"rows": TIMING_ROWS,
                           "sq": 1,
                           "skv": TIMING_SKVS,
                           "head_dim": TIMING_DS}},
            "measured": {
                "correctness_worst": {
                    "cosine_min": min(
                        s["metrics"]["cosine"]
                        for s in
                        state["correctness_shapes"]),
                    "rel_rms_max": max(
                        s["metrics"]["rel_rms_err"]
                        for s in
                        state["correctness_shapes"])},
                "decode_timing":
                    state["records_timing"]},
            "shipped_to_site_packages":
                ship["shipped"],
            "ship_targets": ship["targets"],
            "date": time.strftime("%Y-%m-%d"),
            "job_id": run_dir.name}
    else:
        state["catalog_entry"] = None

    if corr_pass:
        worst_cos = min(
            s["metrics"]["cosine"]
            for s in state["correctness_shapes"])
        worst_rel = max(
            s["metrics"]["rel_rms_err"]
            for s in state["correctness_shapes"])
        ratios = [r["ratio_unfused_over_fused"]
                  for r in state["records_timing"]
                  if r["ratio_unfused_over_fused"]
                  is not None]
        v1_ratios = [r["ratio_v1_over_v2"]
                     for r in state["records_timing"]
                     if r.get("ratio_v1_over_v2")
                     is not None]
        state["verdict"] = (
            "PASS: fused attention v2 kernel CORRECT "
            "on gfx1010 -- all %d shapes within the "
            "stated rulers vs the FP64 CPU reference "
            "(worst cosine %.6f, worst rel RMS %.6f; "
            "bars %.3f / %.3f). Decode timing "
            "measured at %d configs (unfused/v2 "
            "ratios %s; v1-original/v2 ratios %s -- "
            "v1 originals from catalog entry #3, "
            "fused v1 2.28-43.21 ms, unfused "
            "0.14-0.84 ms). Ship: %s"
            % (len(state["correctness_shapes"]),
               worst_cos, worst_rel, COS_TOL,
               REL_RMS_TOL, len(state["records_timing"]),
               (["%.2f" % r for r in ratios]
                if ratios else "none"),
               (["%.2f" % r for r in v1_ratios]
                if v1_ratios else "none"),
               ship["reason"]))
    elif state["tests"]["correctness"].get("not_run"):
        state["verdict"] = (
            "not-run: correctness not run (%s); "
            "nothing shipped, catalog_entry None"
            % state["tests"]["correctness"]
            ["not_run"])
    else:
        failed = [s["tag"] + "/sq" + str(s["sq"])
                  + "/skv" + str(s["skv"]) + "/d"
                  + str(s["head_dim"])
                  for s in state["correctness_shapes"]
                  if not s["pass"]]
        state["verdict"] = (
            "FAIL: fused attention kernel NOT "
            "correct -- failing shapes: %s (rulers "
            "cosine >= %.3f, rel RMS <= %.3f vs the "
            "FP64 CPU reference). Nothing shipped; "
            "module + DLL remain in the run folder: "
            "%s" % (failed, COS_TOL, REL_RMS_TOL,
                    run_dir))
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
    log("=== FUSED ATTENTION: RX 5700 XT (gfx1010) "
        "-- item S1, library candidate #5 ===")
    log("  Hand-written HIP kernel v2 (hipcc, "
        "gfx1010 only): shared-memory tiling, "
        "cooperative scores, flash-style online "
        "softmax; toolchain checked FIRST with "
        "evidence; ships as a library file ONLY on "
        "correctness PASS.")
    progress(0, TOTAL_STAGES, "start")

    # ---- stage 1: LM Studio gate (fail-closed) ----
    lm_status, lm_detail = lm_loaded_models()
    if lm_status != "clear":
        verdict = ("not-run: LM Studio gate: %s: %s"
                   % (lm_status, lm_detail))
        log("ABORT: %s" % verdict)
        emit_result({"item": "S1",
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
        emit_result({"item": "S1", "status": "blocked",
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
    child_path = RUN_DIR / "fusedattn_child.py"
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    out_path = RUN_DIR / "fused-attention-results.json"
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
            log("  correctness %s sq=%d skv=%d d=%d "
                "causal=%s: cosine %s rel RMS %s -> %s"
                % (rec["tag"], rec["sq"], rec["skv"],
                   rec["head_dim"], rec["causal"],
                   rec["metrics"].get("cosine"),
                   rec["metrics"].get("rel_rms_err"),
                   "PASS" if rec["pass"] else "FAIL"))
        for rec in state.get("records_timing", []):
            log("  decode d=%d skv=%d: fused %.4f ms "
                "vs unfused %.4f ms (ratio %s)"
                % (rec["head_dim"], rec["skv"],
                   rec["fused_ms"],
                   rec["unfused_torch_ms"],
                   rec["ratio_unfused_over_fused"]))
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
    summary = {"item": "S1", "status": status,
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
        # Catalog forwarding gate (item 7 F4 fix):
        # forward ONLY when the child emitted an
        # entry AND correctness passed.
        corr_pass = bool(
            (state.get("tests", {}).get("correctness")
             or {}).get("pass"))
        if corr_pass and state.get("catalog_entry"):
            summary["catalog_entry"] = state[
                "catalog_entry"]
        else:
            summary["catalog_entry"] = None
        # ORIGINALS: v1's numbers (catalog entry
        # #3), forwarded from the child's timing
        # stage whenever it recorded them, so the
        # v2-vs-v1 comparison rides in RESULT_JSON.
        t_orig = ((state.get("tests", {})
                   .get("timing") or {})
                  .get("originals"))
        if t_orig:
            summary["ORIGINALS"] = t_orig
    emit_result(summary)
    progress(8, TOTAL_STAGES, "done")
    log("=== FUSED ATTENTION DONE (status=%s) ==="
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
                "item": "S1", "status": "blocked",
                "verdict": ("not-run: parent crashed "
                            "before completion; see "
                            "traceback above"),
                "gpu_state_start": GPU_STATE_START,
                "gpu_state_end": None})
        except Exception:
            pass
        sys.exit(13)
