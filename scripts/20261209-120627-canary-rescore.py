# canary-rescore.py
#
# Joe Link job: CANARY RE-SCORE (rolling queue item 6).
#
# Re-judges the Dec 9 canary GEMM harness (job
# 20261209-005653-canary-gemm, judged FAIL as written)
# under the calibrated rulers this project has used
# since, alongside the original ruler, on the SAME
# outputs, per shape.
#
# WHY A RERUN (record-only path assessed, honestly):
#   The recovered original output (VM copy:
#   hidden_files/20261209-005653-canary-gemm-output.txt)
#   retains, per shape, ONLY max_rel_err and cosine.
#   It does NOT retain the raw output tensors, and it
#   does NOT retain an RMS error. RMS-relative error
#   CANNOT be derived from max_rel_err + cosine (they
#   are independent statistics of the error vector),
#   so a complete calibrated re-judge from the record
#   alone is mathematically impossible. Cosine alone
#   could be re-judged from the record; rel-RMS cannot.
#   Additionally, that recovered file lives on Joe's
#   VM, not on this PC, so a Joe Link job cannot read
#   it at all.
#   This script therefore: (1) checks a small, explicit
#   list of PC-side candidate paths for a retained
#   record file, FAIL-CLOSED -- it uses the record
#   path ONLY if a candidate file parses completely
#   AND carries, for every one of the 6 canary shapes
#   on gfx1010, max_rel_err AND cosine AND rel_rms_err
#   (the recovered output fails that completeness test
#   by construction, because it has no rel_rms_err);
#   (2) otherwise RERUNS the canary shapes on the RX
#   5700 XT (gfx1010 only -- item 6's scope) computing
#   BOTH rulers side by side on the same outputs.
#
# THE TWO RULERS (constants set BEFORE any run, from
# precedent; never tuned after seeing data):
#
#   (a) ORIGINAL ruler -- copied exactly from the
#       original canary script
#       (script-versions/20261209-005653-canary-gemm.py):
#         FP32 shapes: max elementwise rel < 1e-4
#         FP16 shapes: max elementwise rel < 2e-2
#         AND cosine > 0.999 (both dtypes)
#       where max elementwise rel uses the original
#       denominator: |ref| clamped to a minimum of 1.0.
#       A shape passes the original ruler only if BOTH
#       parts pass, exactly as the original harness
#       judged it (ok = max_rel < tol and cos > 0.999).
#
#   (b) CALIBRATED rulers -- the project's precedent
#       since the original canary:
#         cosine >= 0.999
#           (the same 0.999 cosine value the original
#           canary itself required; overnight-loop-state
#           records both discrete cards at cosine
#           0.9999999+ at every shape, and the follow-up
#           note recorded there is verbatim: 'judge FP16
#           by cosine + RMS-rel instead of max
#           elementwise rel')
#         AND rel RMS error <= 0.05 (5%)
#           (REL_RMS_TOL = 0.05 from item 4c,
#           int8-weight-path.py test (a): 'the quantized
#           linear's output RMS error, relative to the
#           FP32 reference's RMS, must be <= 0.05',
#           stated up front in that job before any
#           measurement and never adjusted to pass.
#           Item 4c measured 0.01117 against it.)
#       rel RMS here = sqrt(mean((out-ref)^2)) /
#       sqrt(mean(ref^2)), computed in float64 against
#       the same CPU FP64 reference as the original.
#       NOTE (judgment call, stated plainly): 0.05 is
#       item 4c's INT8-quantization tolerance, applied
#       here uniformly to every shape including the
#       FP32 ones, because item 6 asks for ONE calibrated
#       ruler pair and 0.05 is the only rel-RMS
#       tolerance this project has ever stated up
#       front. It is conservative (loose) for FP32;
#       the measured values are reported either way,
#       so a reader can re-judge against any tighter
#       bound without a retest.
#
# VERDICT: reported per shape and overall for BOTH
# rulers, e.g. 'FAIL under the original ruler (as
# recorded Dec 9), PASS under the calibrated rulers
# (cosine >= 0.999, rel RMS <= 0.05)' -- or whatever
# the numbers actually say. No threshold in this file
# is adjusted after data is seen.
#
# Scope: gfx1010 (RX 5700 XT) ONLY. The original
# canary also ran gfx1201; item 6's rerun spec is the
# 5700. The record-path completeness check likewise
# requires the gfx1010 shape set.
#
# House rules honoured:
#   - LM Studio gate FAIL-CLOSED (proven gate copied
#     from int8-weight-path.py / fsr-gate1b): clear
#     only on a well-formed 200 with no loaded model,
#     or a definitive connection-refused on
#     127.0.0.1:1298 (LM Studio not running). Loaded
#     OR indeterminate aborts the job clean (exit 0,
#     RESULT_JSON verdict not-run) before any GPU work.
#   - Device verified by NAME + gcnArchName (gfx1010)
#     in the child before any measuring; indexes are
#     never assumed; any other arch is never computed
#     on.
#   - Environment header; GPU clock/power at start
#     AND end ('unavailable' in-band if no route).
#   - PROGRESS lines throughout.
#   - subprocess.run timeouts only; no Popen, no
#     process killing at all in this script (there is
#     no server here). argv-form only, stdin DEVNULL.
#   - Soft deadline 2400 s, well under the agent's
#     7200 s hard cap; child timeout 1800 s.
#   - Writes ONLY inside its own run folder
#     (run-canary-rescore-<timestamp> under the
#     gfx1010 test root): the child script copy and
#     the summary JSON. Nothing else on the PC is
#     written; no downloads; no installs.
#   - Parent is stdlib only; torch is imported only
#     by the child, inside the gfx1010 venv.
#
# Fixed-seed discipline mirrors the original exactly:
# seed 20261209, one CPU generator consumed in the
# same shape order, FP64 CPU reference, inputs cast
# FP64 -> target dtype -> device.
#
# ASCII only.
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
SOFT_DEADLINE_S = 2400
CHILD_TIMEOUT_S = 1800
START = time.time()

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
TEST_ROOT = BASE / "gfx1010-test"
TEST_VENV = TEST_ROOT / "venv-gfx1010"
RUN_DIR = TEST_ROOT / ("run-canary-rescore-"
                       + time.strftime("%Y%m%d-%H%M%S"))

TARGET_ARCH = "gfx1010"
TARGET_NAME_PART = "5700 XT"
SEED = 20261209

# ---- ruler (a): ORIGINAL, copied exactly ----
ORIG_TOL_REL = {"fp32": 1e-4, "fp16": 2e-2}
ORIG_COSINE_MIN = 0.999          # original: cos > 0.999
# ---- ruler (b): CALIBRATED, precedent above ----
CAL_COSINE_MIN = 0.999           # cosine >= 0.999
CAL_REL_RMS_TOL = 0.05           # item 4c REL_RMS_TOL

# The 6 canary shapes, in the original's exact order:
# (kind, M, N, K, dtype, batch)
SHAPES = [
    ("gemm", 320, 4096, 4096, "fp32", 1),
    ("gemm", 320, 4096, 4096, "fp16", 1),
    ("gemm", 1024, 4096, 4096, "fp16", 1),
    ("gemm", 2048, 4096, 4096, "fp16", 1),
    ("bmm", 512, 512, 256, "fp32", 8),
    ("bmm", 512, 512, 256, "fp16", 8),
]

# PC-side candidate locations for a retained record
# of the original job's output. Checked fail-closed;
# a candidate is used ONLY if it parses completely
# (see parse_record). None of these is written to.
RECORD_CANDIDATES = [
    BASE / "20261209-005653-canary-gemm-output.txt",
    TEST_ROOT / "20261209-005653-canary-gemm-output.txt",
    Path(__file__).resolve().parent
    / "20261209-005653-canary-gemm-output.txt",
]


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=canary-rescore done=%d "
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
    subprocess.run semantics kill only that child on
    timeout; this script kills nothing itself."""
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
# int8-weight-path.py (which carries fsr-gate1b's /
# mtp-sidecar-bench.py's fixed version).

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
                          ["-NoProfile", "-Command", ps], 60)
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
    log("  original job: 20261209-005653-canary-gemm "
        "(verdict as written: FAIL on both discrete "
        "cards, driven by the max-elementwise-rel ruler)")
    log("  record candidates (input files, read-only):")
    for c in RECORD_CANDIDATES:
        log("    %s (present=%s, size=%s)"
            % (c, c.is_file(), file_size_or_none(c)))
    log("  ROCm/torch versions are reported by the "
        "child from inside the gfx1010 venv (the "
        "parent never imports torch).")
    py = TEST_VENV / "Scripts" / "python.exe"
    log("  venv under test: %s (present=%s, python=%s)"
        % (TEST_VENV, TEST_VENV.is_dir(),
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
    log("  expected GPU: AMD Radeon RX 5700 XT "
        "(gfx1010, RDNA1) -- the only card under test "
        "in item 6. The child verifies it by NAME + "
        "gcnArchName before measuring and fails closed "
        "otherwise; indexes are never assumed.")
    log("  run dir (the only writable location): %s"
        % RUN_DIR)
    log("  rulers (constants, set before any run):")
    log("    original:   fp32 max_rel < %g, fp16 "
        "max_rel < %g, AND cosine > %g"
        % (ORIG_TOL_REL["fp32"], ORIG_TOL_REL["fp16"],
           ORIG_COSINE_MIN))
    log("    calibrated: cosine >= %g AND rel RMS <= %g"
        % (CAL_COSINE_MIN, CAL_REL_RMS_TOL))
    return {"registry_adapters": adapters,
            "cim_lines": cim_lines}


# ---------------- GPU clock / power ----------------

def find_smi_exes():
    found = []
    for root in (str(TEST_VENV),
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
            "item": "6-canary-rescore",
            "status": "blocked",
            "verdict": ("not-run: RESULT_JSON serialise "
                        "error in parent")}))
    except Exception:
        print("RESULT_JSON status=blocked "
              "verdict=not-run: emit_result failed",
              flush=True)


# ---------------- the two rulers ----------------

def judge_shape(rec):
    """Apply BOTH rulers to one shape record carrying
    max_rel_err, cosine and rel_rms_err. Returns the
    record annotated with per-ruler outcomes. Pure
    function of the constants above; no tuning."""
    tol = ORIG_TOL_REL[rec["dtype"]]
    max_rel_ok = rec["max_rel_err"] < tol
    orig_cos_ok = rec["cosine"] > ORIG_COSINE_MIN
    cal_cos_ok = rec["cosine"] >= CAL_COSINE_MIN
    rms_ok = (rec["rel_rms_err"] is not None
              and rec["rel_rms_err"] <= CAL_REL_RMS_TOL)
    rec = dict(rec)
    rec["orig_tol_rel"] = tol
    rec["orig_max_rel_pass"] = bool(max_rel_ok)
    rec["orig_cosine_pass"] = bool(orig_cos_ok)
    rec["original_pass"] = bool(max_rel_ok and orig_cos_ok)
    rec["cal_cosine_pass"] = bool(cal_cos_ok)
    rec["cal_rel_rms_pass"] = bool(rms_ok)
    rec["calibrated_pass"] = bool(cal_cos_ok and rms_ok)
    return rec


def shape_key(rec):
    return (rec["kind"], rec["M"], rec["N"], rec["K"],
            rec["dtype"], rec["batch"])


def overall_verdict(judged, source):
    orig_all = all(r["original_pass"] for r in judged)
    cal_all = all(r["calibrated_pass"] for r in judged)
    orig_word = "PASS" if orig_all else "FAIL"
    cal_word = "PASS" if cal_all else "FAIL"
    verdict = (
        "%s under the original ruler (max elementwise "
        "rel: fp32 < %g, fp16 < %g, AND cosine > %g), "
        "%s under the calibrated rulers (cosine >= %g, "
        "rel RMS <= %g) -- source: %s"
        % (orig_word, ORIG_TOL_REL["fp32"],
           ORIG_TOL_REL["fp16"], ORIG_COSINE_MIN,
           cal_word, CAL_COSINE_MIN, CAL_REL_RMS_TOL,
           source))
    return verdict, orig_all, cal_all


def log_judged(judged):
    for r in judged:
        log("  %s M=%d N=%d K=%d %s batch=%d "
            "max_rel=%.6e (orig tol %g: %s) "
            "cos=%.9f (orig >%g: %s; cal >=%g: %s) "
            "rel_rms=%s (cal <=%g: %s) -> "
            "original=%s calibrated=%s"
            % (r["kind"], r["M"], r["N"], r["K"],
               r["dtype"], r["batch"], r["max_rel_err"],
               r["orig_tol_rel"],
               "PASS" if r["orig_max_rel_pass"] else "FAIL",
               r["cosine"], ORIG_COSINE_MIN,
               "PASS" if r["orig_cosine_pass"] else "FAIL",
               CAL_COSINE_MIN,
               "PASS" if r["cal_cosine_pass"] else "FAIL",
               ("%.6e" % r["rel_rms_err"])
               if r["rel_rms_err"] is not None else "None",
               CAL_REL_RMS_TOL,
               "PASS" if r["cal_rel_rms_pass"] else "FAIL",
               "PASS" if r["original_pass"] else "FAIL",
               "PASS" if r["calibrated_pass"] else "FAIL"))


# ---------------- record path (fail-closed) ----------------

def parse_record(path):
    """Parse a retained original-output file. Returns
    a list of judged shape records ONLY if the file
    parses COMPLETELY: a CHILD-RESULT line for arch
    gfx1010 whose shapes cover every expected canary
    shape exactly, each carrying numeric max_rel_err,
    cosine AND rel_rms_err. Any gap -> None (the
    caller then reruns). The recovered Dec 9 output
    has no rel_rms_err anywhere, so it can never pass
    this test -- which is the honest point: rel RMS
    is not recoverable from the retained record."""
    try:
        text = Path(path).read_text(
            encoding="utf-8", errors="replace")
    except Exception as e:
        log("  record candidate unreadable %s: %r"
            % (path, e))
        return None
    found = None
    for line in text.splitlines():
        if line.startswith("CHILD-RESULT "):
            try:
                res = json.loads(
                    line[len("CHILD-RESULT "):])
            except Exception:
                continue
            if res.get("arch") == TARGET_ARCH \
                    and isinstance(res.get("shapes"), list):
                found = res["shapes"]
    if found is None:
        log("  record candidate %s: no complete "
            "gfx1010 CHILD-RESULT block" % path)
        return None
    by_key = {}
    for s in found:
        try:
            rec = {"kind": s["kind"], "M": int(s["M"]),
                   "N": int(s["N"]), "K": int(s["K"]),
                   "dtype": s["dtype"],
                   "batch": int(s["batch"]),
                   "max_rel_err": float(s["max_rel_err"]),
                   "cosine": float(s["cosine"]),
                   "rel_rms_err": s.get("rel_rms_err")}
        except Exception:
            log("  record candidate %s: a shape record "
                "does not parse completely" % path)
            return None
        if rec["rel_rms_err"] is None:
            log("  record candidate %s: shape %s has "
                "NO rel_rms_err -- RMS-relative error "
                "is not retained in the record and "
                "cannot be derived from max_rel_err + "
                "cosine; record path rejected"
                % (path, shape_key(rec)))
            return None
        try:
            rec["rel_rms_err"] = float(rec["rel_rms_err"])
        except Exception:
            log("  record candidate %s: rel_rms_err "
                "not numeric" % path)
            return None
        by_key[shape_key(rec)] = rec
    expected = {(k, m, n, kk, dt, b)
                for (k, m, n, kk, dt, b) in SHAPES}
    if set(by_key) != expected:
        log("  record candidate %s: shape set %s does "
            "not exactly cover the 6 canary shapes"
            % (path, sorted(set(by_key))))
        return None
    return [by_key[shape_key(
        {"kind": k, "M": m, "N": n, "K": kk,
         "dtype": dt, "batch": b})]
        for (k, m, n, kk, dt, b) in SHAPES]


def try_record_path():
    for cand in RECORD_CANDIDATES:
        if not cand.is_file():
            log("  record candidate absent: %s" % cand)
            continue
        log("  record candidate present: %s (%s bytes)"
            % (cand, file_size_or_none(cand)))
        judged_src = parse_record(cand)
        if judged_src is not None:
            return [judge_shape(r) for r in judged_src], \
                str(cand)
        log("  record candidate rejected (fail-closed); "
            "continuing")
    return None, None


# ---------------- venv probe ----------------

def probe_venv(py):
    """Return the set of gfx archs this venv carries
    amd-torch-device packages for (empty on error).
    Copied from the original canary."""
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


# ---------------- child (runs in the gfx1010 venv) ----------------
# Mirrors the original canary's child exactly (same
# seed, same generator consumption order, same FP64
# reference, same max_rel denominator clamp), and
# ADDITIONALLY computes rel RMS error per shape.
# Device verification: an enumerated device counts
# only if its gcnArchName base is gfx1010 AND its
# name contains '5700 XT'; computation happens on
# that device only.

CHILD_CODE = r'''
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ARCH = "gfx1010"
NAME_PART = "5700 XT"
SEED = 20261209
SHAPES = [
    ("gemm", 320, 4096, 4096, "fp32", 1),
    ("gemm", 320, 4096, 4096, "fp16", 1),
    ("gemm", 1024, 4096, 4096, "fp16", 1),
    ("gemm", 2048, 4096, 4096, "fp16", 1),
    ("bmm", 512, 512, 256, "fp32", 8),
    ("bmm", 512, 512, 256, "fp16", 8),
]


def main():
    import torch
    print("CHILD arch=%s torch=%s hip=%s"
          % (ARCH, torch.__version__, torch.version.hip),
          flush=True)
    if not torch.cuda.is_available():
        print("CHILD-RESULT " + json.dumps(
            {"arch": ARCH, "status": "no-device"}),
            flush=True)
        return 0
    idx = None
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print("  device %d: %s arch %s"
              % (i, p.name, p.gcnArchName), flush=True)
        if p.gcnArchName.split(":")[0] == ARCH \
                and NAME_PART in p.name:
            idx = i
    if idx is None:
        print("CHILD-RESULT " + json.dumps(
            {"arch": ARCH,
             "status": "arch-not-enumerated"}),
            flush=True)
        return 0
    dev = "cuda:%d" % idx
    torch.cuda.set_device(idx)
    g = torch.Generator(device="cpu")
    g.manual_seed(SEED)
    results = []
    for kind, m, n, k, dt, batch in SHAPES:
        dtyp = torch.float32 if dt == "fp32" \
            else torch.float16
        if kind == "gemm":
            a64 = torch.randn(m, k, generator=g,
                              dtype=torch.float64)
            b64 = torch.randn(k, n, generator=g,
                              dtype=torch.float64)
            ref = a64 @ b64
            a = a64.to(dtyp).to(dev)
            b = b64.to(dtyp).to(dev)
            out = (a @ b).cpu().to(torch.float64)
        else:
            a64 = torch.randn(batch, m, k, generator=g,
                              dtype=torch.float64)
            b64 = torch.randn(batch, k, n, generator=g,
                              dtype=torch.float64)
            ref = torch.bmm(a64, b64)
            a = a64.to(dtyp).to(dev)
            b = b64.to(dtyp).to(dev)
            out = torch.bmm(a, b).cpu().to(torch.float64)
        torch.cuda.synchronize()
        diff = out - ref
        denom = ref.abs().clamp_min(1.0)
        max_rel = (diff.abs() / denom).max().item()
        cos = torch.nn.functional.cosine_similarity(
            out.flatten(), ref.flatten(), dim=0).item()
        rms_err = diff.pow(2).mean().sqrt().item()
        rms_ref = ref.pow(2).mean().sqrt().item()
        rel_rms = (rms_err / rms_ref) if rms_ref > 0 \
            else None
        rec = {"kind": kind, "M": m, "N": n, "K": k,
               "dtype": dt, "batch": batch,
               "max_rel_err": max_rel, "cosine": cos,
               "rel_rms_err": rel_rms,
               "rms_err": rms_err, "rms_ref": rms_ref}
        results.append(rec)
        print("  %s M=%d N=%d K=%d %s batch=%d "
              "max_rel=%.6e cos=%.9f rel_rms=%s"
              % (kind, m, n, k, dt, batch, max_rel, cos,
                 ("%.6e" % rel_rms)
                 if rel_rms is not None else "None"),
              flush=True)
        del a, b, out, ref, a64, b64
        torch.cuda.empty_cache()
    print("CHILD-RESULT " + json.dumps(
        {"arch": ARCH, "status": "measured",
         "device_index": idx, "shapes": results}),
        flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def run_rerun():
    """Run the child in the gfx1010 venv. Returns
    (judged_records, child_status) or (None, reason)."""
    py = TEST_VENV / "Scripts" / "python.exe"
    if not py.is_file():
        return None, ("no-venv: gfx1010 venv python "
                      "missing at %s" % py)
    archs = probe_venv(py)
    log("  venv %s covers archs: %s"
        % (TEST_VENV.name,
           sorted(archs) if archs else "none"))
    if TARGET_ARCH not in archs:
        return None, ("no-venv: venv %s does not carry "
                      "the %s device package (covers %s)"
                      % (TEST_VENV, TARGET_ARCH,
                         sorted(archs)))
    child_path = RUN_DIR / "canary-rescore-child.py"
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    log("  child script written: %s (%s bytes)"
        % (child_path, file_size_or_none(child_path)))
    log("  gfx1010 (RX 5700 XT): child in %s" % TEST_VENV)
    rc, out = run_capture(py, [child_path],
                          CHILD_TIMEOUT_S, cwd=RUN_DIR)
    for ln in (out or "").splitlines():
        log("  " + ln)
    res = None
    for line in (out or "").splitlines():
        s = line.strip()
        if s.startswith("CHILD-RESULT "):
            try:
                res = json.loads(s[len("CHILD-RESULT "):])
            except Exception:
                res = None
    if res is None:
        return None, ("child-error: no CHILD-RESULT "
                      "line (rc=%s)" % rc)
    if res.get("status") != "measured":
        return None, ("child status %r (rc=%s)"
                      % (res.get("status"), rc))
    shapes = res.get("shapes")
    if not isinstance(shapes, list) \
            or len(shapes) != len(SHAPES):
        return None, ("child-error: shapes list "
                      "incomplete")
    judged = []
    for s in shapes:
        try:
            rec = {"kind": s["kind"], "M": int(s["M"]),
                   "N": int(s["N"]), "K": int(s["K"]),
                   "dtype": s["dtype"],
                   "batch": int(s["batch"]),
                   "max_rel_err": float(s["max_rel_err"]),
                   "cosine": float(s["cosine"]),
                   "rel_rms_err":
                       (float(s["rel_rms_err"])
                        if s.get("rel_rms_err") is not None
                        else None)}
        except Exception as e:
            return None, ("child-error: shape record "
                          "does not parse: %r" % (e,))
        if rec["rel_rms_err"] is None:
            return None, ("child-error: a shape carries "
                          "no rel_rms_err; refusing to "
                          "judge the calibrated ruler on "
                          "missing data")
        judged.append(judge_shape(rec))
    expected = {(k, m, n, kk, dt, b)
                for (k, m, n, kk, dt, b) in SHAPES}
    if {shape_key(r) for r in judged} != expected:
        return None, ("child-error: measured shape set "
                      "does not exactly cover the 6 "
                      "canary shapes")
    return judged, "measured"


# ---------------- main ----------------

def main():
    log("=== CANARY RE-SCORE (item 6) ===")
    summary = {"item": "6-canary-rescore",
               "original_job": "20261209-005653-canary-gemm",
               "target_arch": TARGET_ARCH,
               "rulers": {
                   "original": {
                       "tol_rel": ORIG_TOL_REL,
                       "cosine": "> %g" % ORIG_COSINE_MIN,
                       "source": "original canary script, "
                                 "copied exactly"},
                   "calibrated": {
                       "cosine": ">= %g" % CAL_COSINE_MIN,
                       "rel_rms": "<= %g" % CAL_REL_RMS_TOL,
                       "source": "cosine 0.999 from the "
                                 "original canary's own "
                                 "cosine gate; rel RMS 0.05 "
                                 "= item 4c REL_RMS_TOL, "
                                 "stated up front there"}},
               "path": None, "shapes": [],
               "gpu_state_start": None,
               "gpu_state_end": None,
               "status": "not-run", "verdict": None}
    env = print_env_header()
    summary["environment"] = env
    progress(0, TOTAL_STAGES, "lm-gate")
    summary["gpu_state_start"] = log_gpu_state("start")
    lm_status, lm_detail = lm_loaded_models()
    log("  LM Studio gate: %s (%s)"
        % (lm_status, lm_detail))
    summary["lm_gate"] = {"status": lm_status,
                          "detail": str(lm_detail)}
    if lm_status != "clear":
        summary["verdict"] = (
            "not-run: LM Studio gate %s (%s) -- "
            "fail-closed, no GPU work attempted"
            % (lm_status, lm_detail))
        summary["gpu_state_end"] = log_gpu_state("end")
        emit_result(summary)
        log("=== CANARY RE-SCORE DONE (gate) ===")
        return 0
    progress(1, TOTAL_STAGES, "record-check")
    judged, record_source = try_record_path()
    if judged is not None:
        summary["path"] = "record"
        source = "retained record at %s" % record_source
        log("  record path ACCEPTED: %s parses "
            "completely with all three metrics for "
            "every shape" % record_source)
    else:
        log("  record path NOT usable (see above): "
            "the retained record carries max_rel_err "
            "+ cosine only -- no rel_rms_err, no raw "
            "tensors -- so the calibrated re-judge "
            "cannot be completed from the record. "
            "RERUNNING the canary shapes on the 5700 "
            "XT with both rulers side by side.")
        summary["path"] = "rerun"
        if deadline_hit():
            summary["verdict"] = (
                "not-run: soft deadline (%ds) hit "
                "before the rerun child"
                % SOFT_DEADLINE_S)
            summary["gpu_state_end"] = log_gpu_state("end")
            emit_result(summary)
            log("=== CANARY RE-SCORE DONE (deadline) ===")
            return 0
        progress(2, TOTAL_STAGES, "venv-probe")
        try:
            RUN_DIR.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            summary["verdict"] = (
                "not-run: cannot create run dir %s: %r"
                % (RUN_DIR, e))
            summary["gpu_state_end"] = log_gpu_state("end")
            emit_result(summary)
            log("=== CANARY RE-SCORE DONE (run-dir) ===")
            return 0
        progress(3, TOTAL_STAGES, "rerun-gfx1010")
        judged, child_status = run_rerun()
        if judged is None:
            summary["status"] = "blocked"
            summary["verdict"] = (
                "not-run: rerun failed -- %s; record "
                "path also unusable (no rel_rms_err "
                "retained)" % child_status)
            summary["gpu_state_end"] = log_gpu_state("end")
            emit_result(summary)
            log("=== CANARY RE-SCORE DONE (rerun "
                "failed) ===")
            return 0
        source = ("rerun of the canary shapes on the "
                  "RX 5700 XT (gfx1010), seed %d, both "
                  "rulers on the same outputs" % SEED)
    progress(4, TOTAL_STAGES, "judged")
    log("=== PER-SHAPE, BOTH RULERS ===")
    log_judged(judged)
    verdict, orig_all, cal_all = overall_verdict(
        judged, source)
    summary["shapes"] = judged
    summary["original_all_pass"] = orig_all
    summary["calibrated_all_pass"] = cal_all
    summary["status"] = "done"
    summary["verdict"] = verdict
    log("=== CANARY RE-SCORE VERDICT ===")
    log("  gfx1010 RX 5700 XT: %s" % verdict)
    log("  (Dec 9 record, for reference: the original "
        "job's gfx1010 shapes all carried cosine "
        "0.99999994+ and max_rel 3.5e-4 fp32 / "
        "0.071-0.088 fp16 / bmm fp16 0.0217 -- FAIL "
        "under the original ruler as written; no "
        "rel_rms was retained, which is why this "
        "re-score reran.)")
    progress(5, TOTAL_STAGES, "summary")
    try:
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        out_path = RUN_DIR / "canary-rescore-summary.json"
        out_path.write_text(json.dumps(summary, indent=2),
                            encoding="utf-8")
        log("  summary written: %s (%s bytes)"
            % (out_path, file_size_or_none(out_path)))
    except Exception as e:
        log("  summary write failed (verdict above "
            "still stands): %r" % (e,))
    summary["gpu_state_end"] = log_gpu_state("end")
    progress(6, TOTAL_STAGES, "done")
    emit_result(summary)
    log("=== CANARY RE-SCORE DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
