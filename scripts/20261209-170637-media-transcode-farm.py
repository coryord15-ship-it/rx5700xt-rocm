# media-transcode-farm.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) rolling
# queue, OFF-LABEL item E3 -- the 5700 XT's media
# engine as a BATCH TRANSCODE FARM (sidecar duty
# while the main card is busy elsewhere).
#
# QUESTION: can the 5700 XT's fixed-function media
# engine (AMF on Windows) do useful batch transcode
# work -- the kind of job that could run on the old
# card as a sidecar while the 9070 XT does the real
# compute? Or is the media path walled off (no
# ffmpeg, no AMD hardware encoder) on this box?
#
# METHOD (all in this one job, honest accounting):
#   Stage 3 INVENTORY FIRST, with evidence: ffmpeg
#     is located by a bounded named-location / PATH
#     search and every searched location is
#     recorded. Its hardware encoders (h264_amf,
#     hevc_amf, av1_amf, ...) are listed from the
#     binary's own -encoders output, and AMF device
#     options are read from its own -hwaccels and
#     per-encoder -help output. Nothing is ever
#     downloaded. If there is no ffmpeg or no AMD
#     hardware encoder, the verdict is walled WITH
#     that evidence -- a software encode is never
#     dressed up as a hardware encode.
#   Stage 4 SOURCE: a short synthetic test clip is
#     generated IN the job (ffmpeg lavfi testsrc2,
#     deterministic parameters recorded below) so
#     no user media is ever touched.
#   Stage 5 HARDWARE TRANSCODE: the clip is
#     hardware-encoded with the AMD encoder found
#     in stage 3. Card attribution rule, stated
#     here BEFORE measuring: the encode is credited
#     to the 5700 XT specifically ONLY IF an actual
#     device-selection option (a device/index
#     parameter taking a value) is parsed from the
#     encoder's own -help output at runtime AND an
#     encode using that option with a value
#     identifying the 5700 XT succeeds AND its
#     output verifies (probe + decode-back). A
#     local device NAME alone -- for example
#     -init_hw_device amf=amf5700, which carries no
#     device index, ID or selector among this
#     box's AMD adapters and no -filter_hw_device
#     binding -- is NOT a device selection and can
#     never verify attribution. Otherwise the run
#     is reported as
#     "encoder present, card attribution unverified"
#     -- AMF with no device selection encodes on
#     SOME AMD adapter in this 3-GPU box, and this
#     script will not claim it was the 5700 XT
#     without evidence. Output is verified: file
#     exists, size > 0, duration/stream probed via
#     ffprobe when present (else parsed from
#     ffmpeg -i), and a decode-back pass must
#     complete without errors.
#   Stage 6 CPU CONTROL: the same clip is encoded
#     with a CPU software encoder (libx264 when
#     present, else the native mpeg4 encoder --
#     whichever is used is recorded) at the same
#     resolution / frame rate / target bitrate as
#     feasible. Wall time and speed factor are
#     reported SEPARATELY from the hardware route.
#   Stage 7 CONCURRENCY (the "while the main card
#     is busy" angle), kept honest and simple: TWO
#     hardware transcodes of the same clip are run
#     at the same time (two threads, each driving
#     its own subprocess.run child -- the only
#     child mechanism in this job) and their wall
#     times and combined throughput are compared
#     with the single-run numbers from stage 5.
#     The concurrency encodes use the plain
#     unattributed invocation (no device
#     selection), and the concurrency record in
#     RESULT_JSON labels its combined numbers
#     media-engine-only and unattributed; both
#     outputs are verified (size, probe,
#     decode-back) and the combined speed factor
#     is presented only when both verify.
#     This tests media-engine contention only. No
#     gaming or compute load is invented, and no
#     claim is made about a busy 9070 XT -- that
#     interaction is recorded as not-tested.
#
# VERDICT CATEGORIES -- DEFINED HERE, BEFORE ANY
# MEASUREMENT, and applied mechanically:
#   "farm works": a hardware encode completes AND
#     is verified (output probe + decode-back pass)
#     AND card attribution is verified per the rule
#     above. Numbers reported.
#   "encoder present, card attribution unverified":
#     a hardware encode completes and is verified,
#     but no device-selection mechanism could be
#     verified from the binary's own help, so the
#     numbers are labeled as belonging to an
#     unattributed AMD adapter in this box.
#   "walled": no ffmpeg found, or no AMD hardware
#     encoder present, or the hardware encode /
#     its verification fails, or the soft deadline
#     is hit -- with the evidence recorded.
#
# SOURCE CLIP (deterministic, stated in advance):
#   testsrc2, 1280x720, 30 fps, 10 s, encoded to
#   the run folder as source.mp4 with the native
#   mpeg4 encoder at 8000 kbps (source generation
#   is not a measurement; the encoder used is
#   recorded). Transcode target for BOTH routes:
#   same 1280x720 / 30 fps, video bitrate 4000
#   kbps, no audio (the synthetic source has none).
#
# NO SHIP GATE AND NO CATALOG ENTRY: nothing is
# copied anywhere; ship and catalog keys are None
# in RESULT_JSON on every path. The numbers are
# the deliverable.
#
# House rules (mirroring vram-cache-tier.py /
# upscale-coprocessor.py): fail-closed LM Studio
# gate (clear ONLY on a well-formed HTTP 200 from
# 127.0.0.1:1298 /api/v0/models listing no loaded
# model, OR a definitive connection-refused on
# that loopback port; anything else is
# indeterminate and aborts); environment header
# (OS, python, script name + size, display
# adapters + driver versions from the registry
# and CIM, ffmpeg version once found); GPU
# clock/power sampled at start + end with explicit
# unavailable-with-reason strings (never a bare
# None, including on the LM-abort and crash
# paths); PROGRESS lines (label/done/total/value);
# RESULT_JSON on every exit path; children ONLY
# via subprocess.run (no Popen, no process
# killing); stdlib-only parent, no embedded child
# (ffmpeg does the work; no venv is needed);
# pure ASCII; timeouts under the 7200 s agent cap
# (soft deadline 5400 s, every child call bounded
# well under it); writes confined to the job run
# folder; no downloads; LM Studio / Unsloth state
# is never touched (the gate only reads).
#
# Device evidence: the environment header records
# every display adapter by name + driver, so the
# presence of an RX 5700 XT in the box is on the
# record. That is presence evidence only -- it is
# NOT encode attribution (see the rule above).
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

LM_BASE = "http://127.0.0.1:1298"
TOTAL_STAGES = 7
SOFT_DEADLINE_S = 5400
START = time.time()
GPU_STATE_START = ("unavailable: parent crashed / "
                   "not yet sampled")

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
TEST_ROOT = BASE / "gfx1010-test"
TEST_VENV = TEST_ROOT / "venv-gfx1010"
RUN_DIR = TEST_ROOT / ("run-media-transcode-farm-"
                       + time.strftime("%Y%m%d-%H%M%S"))

# Source clip + transcode target (see header).
SRC_SIZE = "1280x720"
SRC_FPS = 30
SRC_SECONDS = 10
SRC_BITRATE_KBPS = 8000
TGT_BITRATE_KBPS = 4000

# Bounded ffmpeg search: PATH first (via which),
# then these named locations, in this order. Every
# location searched is recorded in the results.
NAMED_FFMPEG_DIRS = [
    Path(r"C:\ffmpeg\bin"),
    Path(r"C:\Program Files\ffmpeg\bin"),
    Path(r"C:\Program Files (x86)\ffmpeg\bin"),
    Path(r"C:\tools\ffmpeg\bin"),
    Path(r"C:\ProgramData\chocolatey\bin"),
    BASE / "ffmpeg" / "bin",
    BASE / "tools" / "ffmpeg" / "bin",
    TEST_ROOT / "ffmpeg" / "bin",
]


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=media-transcode-farm "
          "done=%d total=%d value=%s"
          % (done, total, value), flush=True)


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


def deadline_hit():
    return time.time() - START > SOFT_DEADLINE_S


def run_capture(exe, args, timeout_s, cwd=None):
    """argv-form only; stdin DEVNULL; bounded
    timeout via subprocess.run (the only child
    mechanism in this job). Returns (rc, text);
    rc is None on timeout / launch error, with the
    reason folded into the text."""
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
# Copied from vram-cache-tier.py, which carries the
# fixed fail-closed version.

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
    has_5700 = any("5700 XT" in a["name"]
                   for a in adapters) or any(
                       "5700 XT" in ln for ln in cim_lines)
    log("  RX 5700 XT present in adapter list: %s "
        "(presence evidence only -- NOT encode "
        "attribution; see the header rule)"
        % has_5700)
    log("  run dir (writable): %s" % RUN_DIR)
    log("  deliverables: NONE -- E3 ships nothing "
        "and writes no catalog entry; the numbers "
        "are the deliverable")
    return {"registry_adapters": adapters,
            "cim_lines": cim_lines,
            "rx5700xt_present": has_5700}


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
    every path (E3 has no ship gate and writes no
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
            "item": "E3",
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


# ---------------- ffmpeg helpers ----------------

def find_ffmpeg():
    """Bounded search: PATH via shutil.which, then
    the named locations. Returns (ffmpeg_path,
    ffprobe_path, searched) where searched records
    every location checked, in order."""
    searched = []
    which = shutil.which("ffmpeg")
    searched.append({"location": "PATH (shutil.which)",
                     "found": bool(which),
                     "path": which})
    if which:
        ffprobe = shutil.which("ffprobe")
        return Path(which), (Path(ffprobe)
                             if ffprobe else None), searched
    for d in NAMED_FFMPEG_DIRS:
        cand = d / "ffmpeg.exe"
        found = cand.is_file()
        searched.append({"location": str(d),
                         "found": found,
                         "path": str(cand) if found
                         else None})
        if found:
            probe = d / "ffprobe.exe"
            return cand, (probe if probe.is_file()
                          else None), searched
    return None, None, searched


def parse_ffmpeg_speed(text):
    """Last speed=<float>x token in ffmpeg output,
    or None. ffmpeg prints progress lines ending
    with speed=...x; the final one is the run's
    average-ish figure and is labeled as parsed
    from ffmpeg's own progress output."""
    vals = re.findall(r"speed=\s*([0-9]*\.?[0-9]+)x",
                      text or "")
    if not vals:
        return None
    try:
        return float(vals[-1])
    except Exception:
        return None


def parse_duration_s(text):
    """Duration: HH:MM:SS.cc from ffmpeg -i output,
    or None."""
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.?\d*)",
                  text or "")
    if not m:
        return None
    try:
        return (int(m.group(1)) * 3600
                + int(m.group(2)) * 60
                + float(m.group(3)))
    except Exception:
        return None


def parse_device_option(help_text):
    """Parse an actual device-selection option from
    an encoder's own -help output. Returns a dict
    only for an option whose NAME contains 'device'
    and which takes a value (an <int>/<string>-style
    argument -- a boolean/flags switch takes no
    identifying value and does not qualify), else
    None. A bare mention of the word 'device' in
    help text, an amf entry in -hwaccels, or a
    locally chosen -init_hw_device NAME (no index,
    ID or selector) is NOT a device-selection
    option and never qualifies here."""
    for raw in (help_text or "").splitlines():
        line = raw.strip()
        m = re.match(
            r"-([A-Za-z0-9_]+)\s+<([^>]+)>\s*(.*)",
            line)
        if m is None:
            m = re.match(
                r"-([A-Za-z0-9_]+)\s+"
                r"(int|integer|int64|string)\b\s*(.*)",
                line, re.IGNORECASE)
        if m is None:
            continue
        name = m.group(1)
        arg_type = m.group(2).strip()
        if "device" not in name.lower():
            continue
        if arg_type.lower() in ("boolean", "bool",
                                "flags"):
            continue
        low_type = arg_type.lower()
        if low_type in ("int", "integer", "int64",
                        "uint64"):
            value_kind = "integer"
        elif low_type == "string":
            value_kind = "string"
        else:
            value_kind = "other"
        return {"option": name,
                "argument_type": arg_type,
                "value_kind": value_kind,
                "help_line": line,
                "source": ("encoder -help output "
                           "of this binary")}
    return None


def probe_output(ffmpeg, ffprobe, path):
    """Probe an output file: existence, size,
    duration and stream summary. ffprobe JSON when
    ffprobe is present; else parse ffmpeg -i.
    Returns a dict; never raises."""
    info = {"path": str(path),
            "exists": path.is_file(),
            "size_bytes": file_size_or_none(path),
            "probe_method": None,
            "duration_s": None,
            "streams": []}
    if not info["exists"]:
        return info
    if ffprobe is not None:
        rc, out = run_capture(
            ffprobe,
            ["-v", "error", "-show_format",
             "-show_streams", "-of", "json",
             str(path)], 120)
        if rc == 0:
            try:
                data = json.loads(out)
                info["probe_method"] = "ffprobe-json"
                fmt = data.get("format") or {}
                if fmt.get("duration") is not None:
                    info["duration_s"] = float(
                        fmt["duration"])
                for s in data.get("streams") or []:
                    info["streams"].append({
                        "codec_type": s.get("codec_type"),
                        "codec_name": s.get("codec_name"),
                        "width": s.get("width"),
                        "height": s.get("height")})
                return info
            except Exception as e:
                info["probe_error"] = (
                    "ffprobe JSON parse failed: %r" % (e,))
    rc, out = run_capture(ffmpeg, ["-i", str(path)], 120)
    info["probe_method"] = "ffmpeg-i-parse"
    info["duration_s"] = parse_duration_s(out)
    for ln in (out or "").splitlines():
        ln = ln.strip()
        if ln.startswith("Stream "):
            info["streams"].append({"raw": ln})
    return info


def decode_check(ffmpeg, path):
    """Decode the whole output to null; success =
    rc 0. Returns (ok, detail)."""
    rc, out = run_capture(
        ffmpeg, ["-v", "error", "-i", str(path),
                 "-f", "null", "-"], 600)
    tail = (out or "").strip().splitlines()
    detail = tail[-1] if tail else ""
    return rc == 0, ("rc=%s %s" % (rc, detail[:200]))


def timed_encode(ffmpeg, args, timeout_s):
    """One encode via subprocess.run, timed on the
    wall clock. Returns a record dict."""
    t0 = time.perf_counter()
    rc, out = run_capture(ffmpeg, args, timeout_s)
    wall = time.perf_counter() - t0
    speed = parse_ffmpeg_speed(out)
    rec = {"rc": rc, "wall_s": wall,
           "ffmpeg_speed_x": speed,
           "speed_factor": (SRC_SECONDS / wall
                            if wall > 0 else None),
           "output_tail": (out or "").strip()
           .splitlines()[-3:]}
    return rec


# ---------------- parent main ----------------

def main():
    global GPU_STATE_START
    log("=== MEDIA TRANSCODE FARM: RX 5700 XT "
        "(gfx1010) -- item E3, off-label ===")
    log("  Question: can the 5700 XT's media engine "
        "do useful batch transcode work as a "
        "sidecar? Inventory first, with evidence; "
        "verdict categories are stated in the file "
        "header before any measurement.")
    progress(0, TOTAL_STAGES, "start")

    # ---- stage 1: LM Studio gate (fail-closed) ----
    lm_status, lm_detail = lm_loaded_models()
    if lm_status != "clear":
        verdict = ("walled: LM Studio gate: %s: %s"
                   % (lm_status, lm_detail))
        log("ABORT: %s" % verdict)
        emit_result({"item": "E3",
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
    env = print_env_header()
    GPU_STATE_START = log_gpu_state("start")
    progress(2, TOTAL_STAGES, "env-header-done")

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    state = {"item": "E3",
             "run_dir": str(RUN_DIR),
             "date": time.strftime("%Y-%m-%d"),
             "rx5700xt_present": env.get(
                 "rx5700xt_present"),
             "ship": None, "catalog_entry": None,
             "catalog_candidate": None}
    results_path = RUN_DIR / "media-transcode-farm-results.json"

    def save():
        tmp = str(results_path) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1)
        os.replace(tmp, results_path)

    def finish(status, verdict, category):
        state["verdict"] = verdict
        state["verdict_category"] = category
        save()
        gpu_end = log_gpu_state("end")
        summary = dict(state)
        summary["status"] = status
        summary["job_id"] = RUN_DIR.name
        summary["results_file"] = str(results_path)
        summary["gpu_state_start"] = GPU_STATE_START
        summary["gpu_state_end"] = gpu_end
        emit_result(summary)
        log("=== MEDIA TRANSCODE FARM DONE "
            "(status=%s) ===" % status)
        return 0

    save()

    # ---- stage 3: ffmpeg inventory (evidence) ----
    if deadline_hit():
        return finish("blocked",
                      "walled: soft deadline hit "
                      "before the inventory stage",
                      "walled")
    ffmpeg, ffprobe, searched = find_ffmpeg()
    state["ffmpeg_search"] = searched
    log("--- ffmpeg search (bounded, recorded) ---")
    for s in searched:
        log("  searched %s -> found=%s %s"
            % (s["location"], s["found"],
               s["path"] or ""))
    if ffmpeg is None:
        save()
        return finish(
            "blocked",
            "walled: no ffmpeg found in PATH or any "
            "of the %d named locations searched "
            "(see ffmpeg_search evidence); nothing "
            "was downloaded and nothing was tested"
            % len(searched),
            "walled")
    state["ffmpeg_path"] = str(ffmpeg)
    state["ffprobe_path"] = (str(ffprobe)
                             if ffprobe else None)
    rc, ver_out = run_capture(ffmpeg, ["-version"], 60)
    ver_lines = [ln.rstrip() for ln in
                 (ver_out or "").splitlines()[:4]
                 if ln.strip()]
    state["ffmpeg_version_output"] = ver_lines
    for ln in ver_lines:
        log("  ffmpeg: %s" % ln)
    log("  ffprobe: %s"
        % (ffprobe if ffprobe else
           "not found (probing falls back to "
           "ffmpeg -i parsing)"))

    rc, enc_out = run_capture(ffmpeg, ["-encoders"], 60)
    amf_encoders = []
    sw_encoders = {}
    for ln in (enc_out or "").splitlines():
        parts = ln.split()
        if len(parts) < 2:
            continue
        name = parts[1]
        if "_amf" in name:
            amf_encoders.append(name)
        if name in ("libx264", "libx265", "mpeg4"):
            sw_encoders[name] = ln.strip()
    state["amf_encoders"] = amf_encoders
    state["software_encoders_seen"] = sw_encoders
    log("  AMD hardware encoders (-encoders): %s"
        % (amf_encoders if amf_encoders else "NONE"))

    rc, hw_out = run_capture(ffmpeg, ["-hwaccels"], 60)
    hwaccels = [ln.strip() for ln in
                (hw_out or "").splitlines()
                if ln.strip()
                and not ln.startswith("Hardware")]
    state["hwaccels"] = hwaccels
    log("  hwaccels: %s" % hwaccels)

    # Pick the hardware encoder: h264_amf preferred
    # (the target is an h264 batch farm), hevc_amf
    # second, any other *_amf last.
    hw_encoder = None
    for cand in ("h264_amf", "hevc_amf"):
        if cand in amf_encoders:
            hw_encoder = cand
            break
    if hw_encoder is None and amf_encoders:
        hw_encoder = sorted(amf_encoders)[0]
    state["hw_encoder_chosen"] = hw_encoder
    if hw_encoder is None:
        save()
        return finish(
            "blocked",
            "walled: ffmpeg is present (%s) but its "
            "-encoders output lists NO AMD hardware "
            "encoder (no *_amf entry); the media "
            "engine is unreachable from this ffmpeg "
            "and no software encode was substituted"
            % (ver_lines[0] if ver_lines
               else str(ffmpeg)),
            "walled")

    # Device-selection evidence: the encoder's own
    # -help, plus whether an amf hwdevice type is
    # offered. Attribution is verified ONLY if a
    # device mechanism is visible here AND an
    # encode using it succeeds in stage 5.
    rc, help_out = run_capture(
        ffmpeg, ["-h", "encoder=" + hw_encoder], 60)
    state["hw_encoder_help"] = [
        ln.rstrip() for ln in
        (help_out or "").splitlines() if ln.strip()]
    for ln in state["hw_encoder_help"][:30]:
        log("  [help %s] %s" % (hw_encoder, ln))
    help_text = (help_out or "").lower()
    help_mentions_device = "device" in help_text
    amf_hwdevice = "amf" in [h.lower() for h in hwaccels]
    # Fix 2: actually USE the encoder-help evidence.
    # Parse a real device/index option (name +
    # value-taking argument) out of the encoder's
    # own -help; a bare 'device' mention, an amf
    # entry in -hwaccels, or a local -init_hw_device
    # NAME does not qualify.
    parsed_device_option = parse_device_option(
        help_out or "")
    # The only identifying value this script can
    # supply for an integer device option is the
    # position of the RX 5700 XT in the registry
    # adapter enumeration recorded in the env
    # header; that basis is recorded, not hidden.
    adapter_index_5700 = None
    for idx, ad in enumerate(
            env.get("registry_adapters") or []):
        if "5700 XT" in str(ad.get("name", "")):
            adapter_index_5700 = idx
            break
    if parsed_device_option is None:
        attribution_unverifiable_reason = (
            "encoder -help lists no device/index "
            "option taking a value: no parsed "
            "device-selection option exists in the "
            "encoder's own -help output, so no "
            "encode can be pinned to the 5700 XT "
            "and attribution is unverifiable "
            "(help mentions 'device'=%s, amf in "
            "-hwaccels=%s -- neither is a device "
            "selection)"
            % (help_mentions_device, amf_hwdevice))
    elif parsed_device_option["value_kind"] \
            != "integer" \
            or adapter_index_5700 is None:
        attribution_unverifiable_reason = (
            "encoder -help device option %r was "
            "parsed, but no integer value "
            "identifying the 5700 XT could be "
            "established (option value_kind=%s, "
            "5700 XT registry adapter index=%s), "
            "so it cannot be used to pin an encode "
            "to the 5700 XT"
            % (parsed_device_option["option"],
               parsed_device_option["value_kind"],
               adapter_index_5700))
    else:
        attribution_unverifiable_reason = None
    state["device_selection_evidence"] = {
        "encoder_help_mentions_device":
            help_mentions_device,
        "amf_in_hwaccels": amf_hwdevice,
        "parsed_device_option": parsed_device_option,
        "rx5700xt_registry_adapter_index":
            adapter_index_5700,
        "device_value_basis": (
            "position of the RX 5700 XT in the "
            "registry adapter enumeration from the "
            "environment header; supplied as the "
            "value of the parsed device option "
            "only when that option is integer-typed"),
        "attribution_unverifiable_reason":
            attribution_unverifiable_reason,
        "note": ("attribution is verified only if "
                 "a device option parsed from the "
                 "encoder's own -help is used, with "
                 "a value identifying the 5700 XT, "
                 "in an encode that succeeds AND "
                 "whose output verifies; help text, "
                 "-hwaccels entries and local "
                 "-init_hw_device names alone are "
                 "not proof")}
    state["attribution_unverifiable_reason"] = (
        attribution_unverifiable_reason)
    log("  device-selection evidence: encoder help "
        "mentions 'device'=%s, amf in hwaccels=%s, "
        "parsed device option=%s, 5700 XT adapter "
        "index=%s"
        % (help_mentions_device, amf_hwdevice,
           parsed_device_option, adapter_index_5700))
    if attribution_unverifiable_reason:
        log("  attribution unverifiable (recorded "
            "reason): %s"
            % attribution_unverifiable_reason)
    save()
    progress(3, TOTAL_STAGES, "inventory-done")

    # ---- stage 4: synthetic source clip ----
    if deadline_hit():
        return finish("blocked",
                      "walled: soft deadline hit "
                      "before the source stage",
                      "walled")
    src_path = RUN_DIR / "source.mp4"
    src_args = ["-hide_banner", "-y",
                "-f", "lavfi",
                "-i", "testsrc2=size=%s:rate=%d:"
                "duration=%d" % (SRC_SIZE, SRC_FPS,
                                 SRC_SECONDS),
                "-c:v", "mpeg4",
                "-b:v", "%dk" % SRC_BITRATE_KBPS,
                str(src_path)]
    state["source_spec"] = {
        "generator": "ffmpeg lavfi testsrc2",
        "size": SRC_SIZE, "fps": SRC_FPS,
        "seconds": SRC_SECONDS,
        "encoder": "mpeg4 (native, source "
                   "generation only -- not a "
                   "measurement)",
        "bitrate_kbps": SRC_BITRATE_KBPS,
        "path": str(src_path)}
    log("--- generating synthetic source clip ---")
    log("+ ffmpeg %s" % " ".join(src_args))
    src_rec = timed_encode(ffmpeg, src_args, 600)
    state["source_encode"] = src_rec
    if src_rec["rc"] != 0 or not src_path.is_file() \
            or (file_size_or_none(src_path) or 0) <= 0:
        save()
        return finish(
            "blocked",
            "walled: synthetic source generation "
            "failed (rc=%s); no transcode was "
            "attempted. Tail: %s"
            % (src_rec["rc"], src_rec["output_tail"]),
            "walled")
    state["source_size_bytes"] = file_size_or_none(
        src_path)
    state["source_sha256"] = sha256_of_file(src_path)
    state["source_probe"] = probe_output(
        ffmpeg, ffprobe, src_path)
    log("  source: %s bytes, sha256 %s..."
        % (state["source_size_bytes"],
           state["source_sha256"][:16]))
    save()
    progress(4, TOTAL_STAGES, "source-done")

    # ---- stage 5: hardware transcode ----
    if deadline_hit():
        return finish("blocked",
                      "walled: soft deadline hit "
                      "before the hardware transcode "
                      "stage", "walled")
    # Device-selection attempt, evidence-driven:
    # ONLY an encode using a device option parsed
    # from the encoder's own -help (stage 3), with
    # a value identifying the 5700 XT, can ever be
    # an attribution candidate -- and even then
    # attribution is set only AFTER that encode's
    # output verifies below. There is deliberately
    # NO -init_hw_device amf=amf5700 attempt: that
    # string is only a local device NAME, with no
    # device index/ID/selector among this box's 3
    # AMD adapters and no -filter_hw_device
    # binding, so a successful encode through it
    # would prove nothing about which adapter ran.
    # If no usable parsed option/value exists, the
    # plain encode runs and attribution stays
    # unverified for the reason recorded in stage 3.
    attribution_verified = False
    attribution_candidate = False
    device_value = None
    if parsed_device_option is not None \
            and parsed_device_option["value_kind"] \
            == "integer" \
            and adapter_index_5700 is not None:
        device_value = str(adapter_index_5700)
    hw_rec = None
    hw_out_path = RUN_DIR / "hw-single.mp4"
    attempts = []
    if parsed_device_option is not None \
            and device_value is not None:
        pinned_args = [
            "-hide_banner", "-y",
            "-i", str(src_path),
            "-c:v", hw_encoder,
            "-" + parsed_device_option["option"],
            device_value,
            "-b:v", "%dk" % TGT_BITRATE_KBPS,
            str(hw_out_path)]
        log("--- hardware transcode attempt: "
            "device-selected via encoder -help "
            "option -%s %s ---"
            % (parsed_device_option["option"],
               device_value))
        log("+ ffmpeg %s" % " ".join(pinned_args))
        rec = timed_encode(ffmpeg, pinned_args, 1800)
        rec["mode"] = "encoder_help_device_option"
        rec["device_option"] = parsed_device_option
        rec["device_value"] = device_value
        attempts.append(rec)
        if rec["rc"] == 0 and hw_out_path.is_file() \
                and (file_size_or_none(hw_out_path)
                     or 0) > 0:
            hw_rec = rec
            attribution_candidate = True
            log("  device-selected encode SUCCEEDED; "
                "attribution is a CANDIDATE only -- "
                "it becomes verified only if this "
                "output passes probe + decode-back "
                "verification below")
        else:
            log("  device-selected encode failed "
                "(rc=%s); falling back to the plain "
                "encoder invocation -- attribution "
                "will be UNVERIFIED"
                % rec["rc"])
    if hw_rec is None:
        plain_args = ["-hide_banner", "-y",
                      "-i", str(src_path),
                      "-c:v", hw_encoder,
                      "-b:v", "%dk" % TGT_BITRATE_KBPS,
                      str(hw_out_path)]
        log("--- hardware transcode: plain %s "
            "(no verified device selection) ---"
            % hw_encoder)
        log("+ ffmpeg %s" % " ".join(plain_args))
        rec = timed_encode(ffmpeg, plain_args, 1800)
        rec["mode"] = "plain_encoder_no_device_selection"
        attempts.append(rec)
        hw_rec = rec
    state["hw_attempts"] = attempts
    state["hw_transcode"] = hw_rec
    state["attribution_candidate"] = (
        attribution_candidate)
    state["attribution_verified"] = False
    if hw_rec["rc"] != 0 or not hw_out_path.is_file() \
            or (file_size_or_none(hw_out_path)
                or 0) <= 0:
        save()
        return finish(
            "blocked",
            "walled: hardware encode with %s failed "
            "(rc=%s) or produced no output; tail: %s"
            % (hw_encoder, hw_rec["rc"],
               hw_rec["output_tail"]),
            "walled")
    hw_probe = probe_output(ffmpeg, ffprobe, hw_out_path)
    state["hw_output_probe"] = hw_probe
    dec_ok, dec_detail = decode_check(ffmpeg, hw_out_path)
    state["hw_decode_check"] = {"ok": dec_ok,
                                 "detail": dec_detail}
    log("  hw output: %s bytes, duration %s s, "
        "decode-back %s"
        % (hw_probe["size_bytes"],
           hw_probe["duration_s"], dec_ok))
    hw_verified = bool(
        hw_probe["exists"]
        and (hw_probe["size_bytes"] or 0) > 0
        and hw_probe["duration_s"] is not None
        and abs(hw_probe["duration_s"] - SRC_SECONDS)
        <= 1.5
        and dec_ok)
    state["hw_output_verified"] = hw_verified
    # Attribution is verified ONLY now: a parsed
    # device option was used with an identifying
    # value, that encode succeeded, AND its output
    # verified (probe + decode-back, in hw_verified).
    attribution_verified = bool(
        attribution_candidate and hw_verified)
    state["attribution_verified"] = attribution_verified
    if attribution_candidate and not hw_verified:
        state["attribution_unverifiable_reason"] = (
            "device-selected encode ran but its "
            "output failed verification, so "
            "attribution is not verified")
    if not hw_verified:
        save()
        return finish(
            "blocked",
            "walled: hardware encode with %s "
            "produced an output that failed "
            "verification (probe=%s, decode-back=%s); "
            "the numbers are not trusted"
            % (hw_encoder, hw_probe, dec_detail),
            "walled")
    log("  hw transcode: wall %.2f s, speed factor "
        "%.2fx realtime (ffmpeg reported %s)"
        % (hw_rec["wall_s"], hw_rec["speed_factor"],
           hw_rec["ffmpeg_speed_x"]))
    save()
    progress(5, TOTAL_STAGES, "hw-transcode-done")

    # ---- stage 6: CPU software control ----
    if deadline_hit():
        return finish("blocked",
                      "walled: soft deadline hit "
                      "before the CPU control stage "
                      "(hardware numbers already "
                      "recorded)", "walled")
    sw_encoder = None
    for cand in ("libx264", "mpeg4"):
        if cand in sw_encoders:
            sw_encoder = cand
            break
    state["sw_encoder_chosen"] = sw_encoder
    cpu_rec = None
    if sw_encoder is None:
        state["cpu_control"] = {
            "status": "not-run: neither libx264 nor "
                      "the native mpeg4 encoder "
                      "appeared in -encoders output"}
        log("  CPU control: not run (no known "
            "software encoder in -encoders)")
    else:
        cpu_out_path = RUN_DIR / "cpu-single.mp4"
        cpu_args = ["-hide_banner", "-y",
                    "-i", str(src_path),
                    "-c:v", sw_encoder,
                    "-b:v", "%dk" % TGT_BITRATE_KBPS,
                    str(cpu_out_path)]
        if sw_encoder == "libx264":
            cpu_args[6:6] = ["-preset", "medium"]
        log("--- CPU control transcode: %s ---"
            % sw_encoder)
        log("+ ffmpeg %s" % " ".join(cpu_args))
        cpu_rec = timed_encode(ffmpeg, cpu_args, 1800)
        cpu_rec["encoder"] = sw_encoder
        cpu_rec["output_size_bytes"] = file_size_or_none(
            cpu_out_path)
        state["cpu_control"] = cpu_rec
        if cpu_rec["rc"] == 0:
            log("  cpu transcode: wall %.2f s, speed "
                "factor %.2fx realtime"
                % (cpu_rec["wall_s"],
                   cpu_rec["speed_factor"]))
        else:
            log("  cpu transcode FAILED (rc=%s); "
                "recorded as a failed control, the "
                "hardware verdict does not depend on "
                "it" % cpu_rec["rc"])
    save()
    progress(6, TOTAL_STAGES, "cpu-control-done")

    # ---- stage 7: concurrency (two at once) ----
    # Two hardware transcodes of the same clip at
    # the same time: two threads, each driving its
    # own subprocess.run child. Media-engine
    # contention only -- no gaming/compute load is
    # invented, and interaction with a busy 9070 XT
    # is recorded as not-tested.
    conc = {"status": "not-tested",
            "reason": None,
            "scope": "media-engine-only",
            "combined_numbers_scope":
                "media-engine-only",
            "attribution": ("unattributed AMD "
                            "adapter -- plain "
                            "invocation, no device "
                            "selection"),
            "device_selection": "none"}
    if deadline_hit():
        conc["reason"] = ("soft deadline hit before "
                          "the concurrency stage")
    else:
        conc_paths = [RUN_DIR / "hw-conc-a.mp4",
                      RUN_DIR / "hw-conc-b.mp4"]
        conc_args = []
        for p in conc_paths:
            conc_args.append(
                ["-hide_banner", "-y",
                 "-i", str(src_path),
                 "-c:v", hw_encoder,
                 "-b:v", "%dk" % TGT_BITRATE_KBPS,
                 str(p)])
        results = [None, None]

        def worker(i):
            results[i] = timed_encode(
                ffmpeg, conc_args[i], 1800)

        log("--- concurrency: two simultaneous %s "
            "transcodes ---" % hw_encoder)
        t0 = time.perf_counter()
        threads = [threading.Thread(target=worker,
                                     args=(i,))
                   for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        conc_wall = time.perf_counter() - t0
        ok_both = all(r is not None and r["rc"] == 0
                      for r in results)
        # Verify BOTH concurrency outputs before
        # any combined number is presented: size > 0
        # at minimum, plus probe + decode-back via
        # the existing helpers where they can run.
        conc_verification = []
        for idx, p in enumerate(conc_paths):
            sz = file_size_or_none(p)
            entry = {"path": str(p),
                     "run_rc": (results[idx]["rc"]
                                if results[idx]
                                else None),
                     "exists": p.is_file(),
                     "size_bytes": sz,
                     "probe": None,
                     "decode_ok": None,
                     "decode_detail": None,
                     "verified": False}
            if entry["exists"] and (sz or 0) > 0 \
                    and entry["run_rc"] == 0:
                pr = probe_output(ffmpeg, ffprobe, p)
                entry["probe"] = pr
                d_ok, d_detail = decode_check(
                    ffmpeg, p)
                entry["decode_ok"] = d_ok
                entry["decode_detail"] = d_detail
                dur_ok = (
                    pr["duration_s"] is None
                    or abs(pr["duration_s"]
                           - SRC_SECONDS) <= 1.5)
                entry["verified"] = bool(
                    pr["exists"]
                    and (pr["size_bytes"] or 0) > 0
                    and dur_ok and d_ok)
            conc_verification.append(entry)
        both_verified = bool(
            len(conc_verification) == 2
            and all(e["verified"]
                    for e in conc_verification))
        combined_factor = None
        combined_withheld = None
        if ok_both and both_verified \
                and conc_wall > 0:
            combined_factor = (
                2.0 * SRC_SECONDS / conc_wall)
        else:
            combined_withheld = (
                "combined_speed_factor withheld: "
                "presented only when both "
                "concurrency encodes succeed AND "
                "both outputs verify (size > 0, "
                "probe, decode-back); ok_both=%s, "
                "both_outputs_verified=%s"
                % (ok_both, both_verified))
        conc = {
            "status": "tested" if ok_both
                      else "failed",
            "scope": "media-engine-only",
            "combined_numbers_scope":
                "media-engine-only",
            "attribution": ("unattributed AMD "
                            "adapter -- plain "
                            "invocation, no device "
                            "selection"),
            "device_selection": "none",
            "mode": ("two threads, each driving its "
                     "own subprocess.run hardware "
                     "transcode of the same clip; "
                     "plain unattributed invocation "
                     "(no device selection)"),
            "combined_wall_s": conc_wall,
            "runs": results,
            "output_sizes": [file_size_or_none(p)
                             for p in conc_paths],
            "output_verification":
                conc_verification,
            "both_outputs_verified": both_verified,
            "combined_speed_factor": combined_factor,
            "combined_speed_factor_withheld_reason":
                combined_withheld,
            "single_run_wall_s": hw_rec["wall_s"],
            "not_tested": ("interaction with a busy "
                           "9070 XT / gaming load: "
                           "not tested -- no such "
                           "load was invented for "
                           "this job")}
        log("  concurrency (media-engine-only, "
            "unattributed AMD adapter): combined "
            "wall %.2f s for two encodes (single "
            "run %.2f s), both outputs verified=%s, "
            "combined speed factor %s"
            % (conc_wall, hw_rec["wall_s"],
               both_verified,
               conc["combined_speed_factor"]))
    state["concurrency"] = conc
    save()
    progress(7, TOTAL_STAGES, "concurrency-done")

    # ---- verdict (categories in the header) ----
    hw_speed = hw_rec["speed_factor"]
    cpu_speed = (cpu_rec or {}).get("speed_factor")
    # CPU comparison text ONLY for a successful
    # control with a valid speed factor. A failed
    # control is reported as failed -- its wall
    # time is never presented as a measured
    # comparison.
    cpu_ok = bool(
        cpu_rec is not None
        and cpu_rec.get("rc") == 0
        and isinstance(cpu_speed, (int, float))
        and cpu_speed > 0)
    cmp_txt = ""
    if cpu_ok:
        cmp_txt = ("; CPU control (%s) %.2fx "
                   "realtime, hardware is %.2fx the "
                   "CPU route"
                   % (sw_encoder, cpu_speed,
                      hw_speed / cpu_speed))
    elif cpu_rec is not None:
        cmp_txt = ("; CPU control (%s) FAILED "
                   "(rc=%s) -- no measured CPU "
                   "comparison is available and "
                   "none is claimed"
                   % (sw_encoder,
                      cpu_rec.get("rc")))
    else:
        cmp_txt = ("; CPU control not run -- no "
                   "measured CPU comparison is "
                   "available and none is claimed")
    if attribution_verified:
        return finish(
            "done",
            "farm works: %s hardware-encoded the "
            "%ds %s clip in %.2f s (%.2fx realtime), "
            "output verified (probe + decode-back), "
            "card attribution VERIFIED via the "
            "device option parsed from the "
            "encoder's own -help and recorded in "
            "device_selection_evidence%s"
            % (hw_encoder, SRC_SECONDS, SRC_SIZE,
               hw_rec["wall_s"], hw_speed, cmp_txt),
            "farm works")
    unverified_reason = (
        state.get("attribution_unverifiable_reason")
        or attribution_unverifiable_reason
        or ("no device-selection option could be "
            "parsed from the encoder's own -help"))
    return finish(
        "done",
        "encoder present, card attribution "
        "unverified: %s hardware-encoded the %ds "
        "%s clip in %.2f s (%.2fx realtime) and "
        "the output verified (probe + decode-back), "
        "but card attribution is unverified -- %s "
        "-- so these numbers belong to an "
        "unattributed AMD adapter in this box -- "
        "NOT proven to be the 5700 XT%s"
        % (hw_encoder, SRC_SECONDS, SRC_SIZE,
           hw_rec["wall_s"], hw_speed,
           unverified_reason, cmp_txt),
        "encoder present, card attribution unverified")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        try:
            emit_result({
                "item": "E3", "status": "blocked",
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
