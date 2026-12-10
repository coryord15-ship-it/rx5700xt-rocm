# second-seat-serving.py
#
# Joe Link job: SECOND-SEAT SERVING SMOKE for the
# RX 5700 XT rolling queue, item 5.
#
# Question: can the RX 5700 XT serve a model ON ITS
# OWN -- an independent second servant, not a draft
# helper for the 9070 XT? This job serves
# Qwen3.5-4B-UD-Q4_K_XL.gguf from the 5700 XT ALONE
# via a Vulkan llama-server, answers ONE fixed
# prompt over the server's localhost HTTP API, and
# reports the standalone generation tok/s from the
# SERVER'S OWN reported timings. Item 3 (job
# 20261209-094701-vulkan-quant-ab) already proved
# the fork llama-bench Vulkan route works on this
# card (5700 XT = Vulkan2 by name, tg64 86.80 t/s
# on this same model); this job proves the SERVING
# route on the same backend.
#
# Discovery: the fork llama-server is located the
# same way vulkan-quant-ab.py locates the fork
# llama-bench -- the fork tree at
# D:\YourProject\moe-arm2\fork (which carries
# ggml-vulkan.dll). The fork's llama-server.exe is
# looked for in that tree first (top level, then a
# bounded recursive search). If NO llama-server
# exists in the fork tree, the honest fallback is
# the other already-on-disk Vulkan llama.cpp tree
# (vulkan-official b12843, the tree batch2 jobs
# served from): its llama-server is acceptable ONLY
# if its own --list-devices shows Vulkan devices
# AND the 5700 XT matches BY NAME in that output;
# the verdict records which binary was used and
# why. A ROCm llama-server is NEVER substituted:
# item 3 proved the ROCm llama.cpp build cannot
# launch a gfx1010 kernel at all (rc=3221226505,
# "ROCm error: device kernel image is invalid").
# If no candidate verifies, the run is recorded
# not-run with every searched location listed --
# that is the honest verdict, not a failure to hide.
#
# Device discipline: the 5700 XT is isolated BY
# NAME from the chosen server binary's own
# --list-devices output (device ids are never
# assumed; item 3 saw it as Vulkan2, this job
# re-derives it). The server is started with its
# --help-verified device flag pinned to that id,
# split mode "none" when that flag verifies, and
# all layers offloaded (-ngl 99). Device evidence
# follows item 2's check_device_evidence standard:
# the server log naming the 5700 XT is the
# strongest evidence; a log naming a DIFFERENT
# card discards the run; a silent log is trusted
# only via the pinned flag + the by-name
# --list-devices mapping on the server's real
# command line.
#
# SERVER LIFECYCLE / STOP MECHANISM (the safety-
# sensitive part -- read before reviewing):
#   * The server is started as THIS script's own
#     child via subprocess.Popen (argv form, cwd =
#     the binary's own folder so it finds its
#     sibling DLLs, stdin = DEVNULL -- llama-server
#     never reads stdin; it is an HTTP daemon, so
#     no stdin needs to be held open). Its combined
#     stdout/stderr go to server.log inside this
#     job's own run folder.
#   * The script tracks the child ONLY through the
#     Popen object it created (proc.pid is recorded
#     for the report). It NEVER enumerates processes,
#     NEVER signals by name or image, and NEVER
#     uses taskkill / kill-by-name. The only process
#     that can ever be signalled or terminated is
#     the exact child this script started.
#   * Stop sequence (runs in a finally block, so
#     the server is stopped on EVERY exit path,
#     including errors and the soft deadline):
#       1. If the child already exited on its own:
#          report "already-exited" with its rc.
#       2. Graceful signal to the child ONLY:
#          on Windows the child is started in its
#          own process group (CREATE_NEW_PROCESS_
#          GROUP) and is sent CTRL_BREAK_EVENT --
#          a console control signal delivered to
#          that group, i.e. to this child and
#          nothing else; llama-server treats it as
#          a shutdown request. On POSIX, SIGTERM
#          via proc.terminate(). Wait up to
#          GRACEFUL_WAIT_S for exit -> report
#          "graceful-signal".
#       3. If still running: proc.terminate() on
#          the child handle only (Windows:
#          TerminateProcess on THIS child's handle),
#          wait TERMINATE_WAIT_S -> report
#          "terminated-by-script".
#       4. If STILL running: proc.kill() on the
#          child handle only, wait KILL_WAIT_S ->
#          report "killed-by-script" (or
#          "FAILED-still-running" if even that did
#          not reap it -- reported, never hidden).
#     llama-server exposes no HTTP shutdown route,
#     so no API shutdown is attempted; the graceful
#     step is the console signal above.
#   * After the child is reaped, the script proves
#     the port is closed: it retries a bare TCP
#     connect to 127.0.0.1:PORT for up to
#     PORT_CLOSE_WAIT_S and requires connection
#     refusal (nothing listening) before claiming
#     a clean stop. The stop report (how it
#     stopped, child rc, port_closed) is part of
#     RESULT_JSON and of the verdict.
#
# Gates: LM Studio gate is FAIL-CLOSED (the proven
# gate copied from mtp-sidecar-bench.py): a loaded
# LM model means the PC is busy and this smoke does
# not run; an indeterminate check aborts too. LM
# Studio's own server is NOT the server under test
# and is never touched -- the gate is a read-only
# GET. The server under test binds 127.0.0.1 only,
# on the fixed uncommon port below.
#
# Timing claim discipline: tg tok/s comes ONLY
# from the completion response's own "timings"
# object (predicted_n / predicted_per_second, or
# the tokens_predicted / predicted_per_second
# spellings). Parse is fail-closed: no timing
# fields = no tg claim, verdict says so.
#
# House rules: PROGRESS lines; environment header;
# GPU clock/power sampled at start AND end via the
# proven amdsmi / rocm-smi route (reported in-band
# as unavailable if no route yields data); every
# wait bounded; soft deadline 1800 s (this smoke
# should take minutes; the Joe Link agent hard cap
# is 7200 s); writes ONLY inside this job's own run
# folder (server.log + result.json there); stdlib
# only; ASCII only.
import json
import os
import platform
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

START = time.time()

# ---------------- constants ----------------

FORK = Path(r"D:\YourProject\moe-arm2\fork")
FORK_BENCH = FORK / "llama-bench.exe"
FORK_CLI = FORK / "llama-cli.exe"
# Fallback Vulkan tree (already on disk; batch2
# jobs served from it). Used ONLY if the fork tree
# has no llama-server AND this binary verifies.
ALT_TREE = Path(r"D:\YourProject\moe-arm2"
                r"\vulkan-official\b12843")
MODEL = Path(
    r"C:\Users\coryo\.cache\huggingface\hub"
    r"\models--unsloth--Qwen3.5-4B-MTP-GGUF"
    r"\snapshots"
    r"\86835bf9949e4d14d6860f7910b1340ad4f271a9"
    r"\Qwen3.5-4B-UD-Q4_K_XL.gguf")

RUN_DIR = FORK.parent / (
    "run-second-seat-" + time.strftime("%Y%m%d-%H%M%S"))
SERVER_LOG = RUN_DIR / "server.log"
RESULT_FILE = RUN_DIR / "result.json"

HOST = "127.0.0.1"
PORT = 18173
BASE = "http://%s:%d" % (HOST, PORT)

PROMPT = ("Explain, in a few sentences, why the "
          "sky appears blue during the day and "
          "orange near sunset:")
N_PREDICT = 128
CTX_SIZE = 4096

LM_BASE = "http://127.0.0.1:1298"

SOFT_DEADLINE_S = 1800
PROBE_TIMEOUT_S = 60
HEALTH_DEADLINE_S = 300
HEALTH_POLL_S = 2
REQUEST_TIMEOUT_S = 600
GRACEFUL_WAIT_S = 20
TERMINATE_WAIT_S = 10
KILL_WAIT_S = 10
PORT_CLOSE_WAIT_S = 15
SMI_TIMEOUT_S = 30

KNOWN_CARD_NEEDLES = ("9070", "5700")
EXPECTED_NEEDLE = "5700"

# GPU clock/power route (proven in fp8-emulation-
# probe.py): amdsmi / rocm-smi inside the project
# venvs under gpu-driver-research.
SMI_ROOTS = (
    r"D:\YourProject\gpu-driver-research\windows"
    r"\gfx1010-test\venv-gfx1010",
    r"D:\YourProject\gpu-driver-research\windows"
    r"\venv-rocm10",
)

TOTAL_STEPS = 7


def log(msg):
    print(msg, flush=True)


def progress(label, done, value):
    print("PROGRESS label=%s done=%d total=%d value=%s"
          % (label, done, TOTAL_STEPS, value),
          flush=True)


def elapsed():
    return time.time() - START


def deadline_hit():
    return elapsed() > SOFT_DEADLINE_S


# ---------------- LM Studio gate ----------------
# Proven fail-closed gate, copied from
# mtp-sidecar-bench.py (item 3b, dual-review PASS).

def lm_loaded_models():
    """Fail-closed LM Studio gate check.

    Returns (status, detail) where status is one of:
      "loaded"       -- a model is positively known
                        to be loaded; detail is the
                        list of loaded model ids.
      "clear"        -- positively established that
                        no model is loaded (well-
                        formed response listing no
                        loaded model, or LM Studio
                        definitively not running).
      "indeterminate" -- the state cannot be
                        established; callers MUST
                        abort on this.
    A connection-refused error on the LM Studio
    port counts as "clear" (not running): LM Studio
    serves its API from that exact loopback port, so
    a refusal means nothing is listening there, hence
    no LM Studio model can be loaded. Every other
    failure is "indeterminate", never "clear".
    NOTE: this gate is a read-only GET against LM
    Studio's API. LM Studio's own server is not the
    server under test and is never touched beyond
    this read.
    """
    import errno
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


# ---------------- subprocess helpers ----------------

def run_capture(exe, args, timeout_s, cwd=None):
    """Run one short-lived child this script spawned
    and capture combined output. Used ONLY for
    probes (--help, --list-devices, smi tools) --
    never for the server. subprocess.run's timeout
    kills only that child. stdin is DEVNULL."""
    try:
        p = subprocess.run([str(exe)] + args,
                           capture_output=True, text=True,
                           stdin=subprocess.DEVNULL,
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


def flag_in_help(help_text, spelling):
    """True if `spelling` appears in the help text as
    a standalone token, so '-m' does not match inside
    '--model'."""
    pat = r"(?<![\w-])" + re.escape(spelling) + r"(?![\w-])"
    return re.search(pat, help_text) is not None


def pick_flag(help_text, candidates, what):
    """First candidate spelling verified in the help
    text, or None (caller fails closed)."""
    for cand in candidates:
        if flag_in_help(help_text, cand):
            log("  flag verified: %s -> %s" % (what, cand))
            return cand
    log("  flag NOT verified for %s (tried %s)"
        % (what, ", ".join(candidates)))
    return None


def fetch_help(exe):
    rc, out = run_capture(exe, ["--help"], PROBE_TIMEOUT_S,
                          cwd=exe.parent)
    log("--- %s --help rc=%s (%d chars)"
        % (exe.name, rc, len(out)))
    if rc is None:
        log("  %s --help failed/timed out; treating as "
            "no help text" % exe.name)
        return ""
    return out


def list_devices(exe):
    """Parse the binary's --list-devices into
    {device_id_token: name}. Same by-name standard
    as vulkan-quant-ab.py / speculative-bench.py."""
    rc, out = run_capture(exe, ["--list-devices"],
                          PROBE_TIMEOUT_S, cwd=exe.parent)
    log("--- %s --list-devices rc=%s" % (exe.name, rc))
    devs = {}
    for line in out.splitlines():
        if line.strip():
            log("    %s" % line.rstrip())
        m = re.match(r"\s*([A-Za-z]+\d+):\s*(.+)", line)
        if m and ("Radeon" in m.group(2)
                  or "Graphics" in m.group(2)):
            devs[m.group(1)] = m.group(2).strip()
    return devs


def find_device(devs, needle):
    for dev_id, name in devs.items():
        if needle in name:
            return dev_id, name
    return None, None


# ---------------- GPU clock / power ----------------

def find_smi_exes():
    found = []
    for root in SMI_ROOTS:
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
    if deadline_hit():
        msg = ("skipped: soft deadline reached before "
               "the %s GPU state could be sampled" % tag)
        log("  %s" % msg)
        return msg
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
            if deadline_hit():
                break
            rc, out = run_capture(exe, [sub], SMI_TIMEOUT_S)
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


# ---------------- device evidence ----------------

def check_device_evidence(out, args, pinned):
    """Item 2's evidence standard, applied to the
    server log. `pinned` is (device_flag, device_id)
    for the 5700 XT: device_id is the id THIS job's
    setup mapped BY NAME from the server binary's
    own --list-devices, device_flag is that binary's
    --help-verified device flag. Rules, in order:
      1. The log names the 5700: trusted (banner).
      2. The log names a known card that is NOT the
         5700 (and does not name the 5700): NOT
         trusted -- contradicts the pinning.
      3. The log names no known card: trusted ONLY
         if the (flag, device_id) pair is present,
         flag immediately followed by its id, on the
         server's real command line."""
    if EXPECTED_NEEDLE in out:
        return True, ("server log names the expected "
                      "card (5700 XT)")
    named = [n for n in KNOWN_CARD_NEEDLES if n in out]
    if named:
        return False, ("server log names unexpected "
                       "card(s) %s and not the 5700 XT; "
                       "contradicts the pinned device"
                       % ", ".join(named))
    flag, dev_id = pinned
    if flag is None or dev_id is None:
        return False, ("server log names no card and "
                       "pinned-device evidence is "
                       "incomplete (flag=%s, device=%s)"
                       % (flag, dev_id))
    try:
        idx = args.index(flag)
    except ValueError:
        return False, ("device flag %s is not on the "
                       "server command line" % flag)
    if idx + 1 >= len(args) or args[idx + 1] != dev_id:
        return False, ("device flag %s on the server "
                       "command line is not followed "
                       "by the by-name device id %s"
                       % (flag, dev_id))
    return True, ("no card named in server log; "
                  "trusted via setup pinning: %s %s "
                  "(by-name device for the 5700 XT)"
                  % (flag, dev_id))


# ---------------- server discovery ----------------

def discover_server(searched):
    """Return (exe, route_note) for the first
    llama-server candidate that verifies, else
    (None, reason). A candidate verifies ONLY if
    its own --list-devices shows at least one
    Vulkan device AND a device whose name matches
    the 5700 XT. Every location tried is appended
    to `searched` for the honest not-run record."""
    candidates = []
    fork_top = FORK / "llama-server.exe"
    searched.append(str(fork_top))
    if fork_top.is_file():
        candidates.append((fork_top, "fork tree (top level)"))
    else:
        # Bounded recursive search of the fork tree,
        # the same tree the fork llama-bench lives in.
        try:
            hits = sorted(FORK.rglob("llama-server.exe"))
        except Exception as e:
            hits = []
            log("  fork tree search failed: %r" % (e,))
        for h in hits[:4]:
            searched.append(str(h))
            candidates.append(
                (h, "fork tree (recursive find)"))
        if not hits:
            log("  no llama-server.exe anywhere in the "
                "fork tree %s" % FORK)
    alt = ALT_TREE / "llama-server.exe"
    searched.append(str(alt))
    if alt.is_file():
        candidates.append(
            (alt, "fallback Vulkan tree "
                  "(vulkan-official b12843)"))
    for exe, where in candidates:
        if deadline_hit():
            return None, ("soft deadline reached during "
                          "server discovery")
        log("--- candidate llama-server: %s (%s)"
            % (exe, where))
        devs = list_devices(exe)
        vulkan = {d: n for d, n in devs.items()
                  if d.startswith("Vulkan")}
        if not vulkan:
            log("  candidate rejected: --list-devices "
                "shows no Vulkan devices (%s)" % (devs,))
            continue
        dev_id, name = find_device(devs, EXPECTED_NEEDLE)
        if dev_id is None:
            log("  candidate rejected: no device name "
                "matches the 5700 XT in %s" % (devs,))
            continue
        note = ("binary=%s via %s; Vulkan devices %s; "
                "5700 XT matched BY NAME as %s: %s"
                % (exe, where, sorted(vulkan), dev_id, name))
        log("  candidate VERIFIED: %s" % note)
        return exe, note
    return None, ("no llama-server candidate verified; "
                  "searched: %s" % "; ".join(searched))


# ---------------- HTTP helpers ----------------

def http_get_json(url, timeout_s):
    req = urllib.request.Request(
        url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        return getattr(r, "status", 200), \
            json.loads(r.read().decode("utf-8"))


def http_post_json(url, payload, timeout_s):
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": "application/json",
                 "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        return getattr(r, "status", 200), \
            json.loads(r.read().decode("utf-8"))


def port_is_open():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(2)
    try:
        return s.connect_ex((HOST, PORT)) == 0
    except Exception:
        return False
    finally:
        s.close()


# ---------------- server lifecycle ----------------

def wait_for_health(proc, deadline_s):
    """Poll the server's /health endpoint until it
    answers 200, the child exits, or the deadline
    passes. Returns (ok, detail)."""
    t0 = time.time()
    last = "no answer yet"
    while time.time() - t0 < deadline_s:
        if deadline_hit():
            return False, "soft deadline reached " \
                          "while waiting for health"
        rc = proc.poll()
        if rc is not None:
            return False, ("server child exited early "
                           "with rc=%s" % rc)
        try:
            status, _ = http_get_json(BASE + "/health", 5)
            if status == 200:
                return True, "health 200 after %.1fs" \
                             % (time.time() - t0)
            last = "health HTTP %s" % status
        except Exception as e:
            last = "%r" % (e,)
        time.sleep(HEALTH_POLL_S)
    return False, ("health endpoint never answered 200 "
                   "within %ds (last: %s)"
                   % (deadline_s, last))


def stop_server(proc):
    """Stop ONLY the exact child process this script
    started, via the Popen object it created. See the
    header for the full stop contract. Returns a
    report dict; never raises."""
    report = {"child_pid": proc.pid,
              "how": None, "child_rc": None,
              "port_closed": None}
    rc = proc.poll()
    if rc is not None:
        report["how"] = "already-exited"
        report["child_rc"] = rc
    else:
        # Step 1: graceful signal to our own child.
        try:
            if os.name == "nt":
                # Child was started with
                # CREATE_NEW_PROCESS_GROUP, so this
                # control signal goes to its group
                # only -- this child and nothing else.
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                proc.terminate()
        except Exception as e:
            log("  graceful signal failed: %r" % (e,))
        try:
            rc = proc.wait(timeout=GRACEFUL_WAIT_S)
            report["how"] = "graceful-signal"
            report["child_rc"] = rc
        except subprocess.TimeoutExpired:
            pass
        # Step 2: terminate our own child handle.
        if report["how"] is None:
            try:
                proc.terminate()
            except Exception as e:
                log("  terminate failed: %r" % (e,))
            try:
                rc = proc.wait(timeout=TERMINATE_WAIT_S)
                report["how"] = "terminated-by-script"
                report["child_rc"] = rc
            except subprocess.TimeoutExpired:
                pass
        # Step 3: last resort, kill our own child.
        if report["how"] is None:
            try:
                proc.kill()
            except Exception as e:
                log("  kill failed: %r" % (e,))
            try:
                rc = proc.wait(timeout=KILL_WAIT_S)
                report["how"] = "killed-by-script"
                report["child_rc"] = rc
            except subprocess.TimeoutExpired:
                report["how"] = "FAILED-still-running"
                report["child_rc"] = proc.poll()
    # Prove the port is closed: nothing may still be
    # listening on our port once the child is reaped.
    t0 = time.time()
    closed = False
    while time.time() - t0 < PORT_CLOSE_WAIT_S:
        if not port_is_open():
            closed = True
            break
        time.sleep(1)
    report["port_closed"] = closed
    log("  stop report: how=%s child_rc=%s "
        "port_closed=%s"
        % (report["how"], report["child_rc"], closed))
    return report


def read_server_log():
    try:
        return SERVER_LOG.read_text(encoding="utf-8",
                                    errors="replace")
    except Exception as e:
        log("  could not read server log: %r" % (e,))
        return ""


def parse_timings(resp):
    """Fail-closed: tg comes ONLY from the response's
    own timings object. Returns (tg, predicted_n,
    timings_dict) with tg None if the fields are
    absent or not numeric."""
    if not isinstance(resp, dict):
        return None, None, None
    t = resp.get("timings")
    if not isinstance(t, dict):
        return None, None, None
    tg = t.get("predicted_per_second")
    n = t.get("predicted_n")
    if n is None:
        n = t.get("tokens_predicted")
    if not isinstance(tg, (int, float)) \
            or isinstance(tg, bool):
        return None, None, t
    if not isinstance(n, (int, float)) \
            or isinstance(n, bool):
        n = None
    return float(tg), n, t


# ---------------- main ----------------

def main():
    summary = {
        "item": "5-second-seat-serving",
        "status": "not-run",
        "verdict": None,
        "binary": None, "binary_route": None,
        "binary_size": None,
        "model": str(MODEL), "model_size": None,
        "port": PORT,
        "device_evidence": None,
        "device_pinned": None,
        "prompt": PROMPT,
        "response": None, "response_len": None,
        "tokens_predicted": None,
        "tg_tok_s": None,
        "timings": None,
        "stop_report": None,
        "gpu_clock_power_start": None,
        "gpu_clock_power_end": None,
        "lm_gate": None,
        "run_dir": str(RUN_DIR),
        "elapsed_s": None,
    }
    proc = None
    log_file = None
    try:
        log("=== SECOND-SEAT SERVING SMOKE "
            "(5700 XT alone, Vulkan llama-server) ===")
        log("  python: %s" % sys.version.split()[0])
        log("  platform: %s" % platform.platform())
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        log("  run dir (ONLY writable location): %s"
            % RUN_DIR)
        if MODEL.is_file():
            summary["model_size"] = MODEL.stat().st_size
        log("  model: %s (%s bytes)"
            % (MODEL, summary["model_size"]))
        log("  fork tree: %s (llama-bench present: %s, "
            "llama-cli present: %s)"
            % (FORK, FORK_BENCH.is_file(),
               FORK_CLI.is_file()))
        progress("setup", 1, "env-header")

        # --- LM Studio gate (fail-closed) ---
        lm_status, lm_detail = lm_loaded_models()
        summary["lm_gate"] = "%s: %s" % (lm_status, lm_detail)
        log("  LM Studio gate: %s (%s)"
            % (lm_status, lm_detail))
        if lm_status == "loaded":
            summary["verdict"] = (
                "ABORT (clean negative): LM Studio has "
                "a loaded model %s -- the PC is busy; "
                "the smoke does not compete for VRAM."
                % (lm_detail,))
            log(summary["verdict"])
            return summary
        if lm_status == "indeterminate":
            summary["verdict"] = (
                "ABORT (blocked, gate indeterminate): "
                "LM Studio state could not be "
                "established: %s" % (lm_detail,))
            log(summary["verdict"])
            return summary
        progress("lm-gate", 2, "clear")

        summary["gpu_clock_power_start"] = \
            log_gpu_state("start")

        if not MODEL.is_file():
            summary["verdict"] = (
                "NOT-RUN: model file missing on disk: "
                "%s" % MODEL)
            log(summary["verdict"])
            return summary

        # --- discovery ---
        searched = []
        exe, route = discover_server(searched)
        if exe is None:
            summary["verdict"] = (
                "NOT-RUN: no usable Vulkan llama-server "
                "on disk. %s" % route)
            log(summary["verdict"])
            return summary
        summary["binary"] = str(exe)
        summary["binary_route"] = route
        try:
            summary["binary_size"] = exe.stat().st_size
        except Exception:
            summary["binary_size"] = None
        log("  server binary: %s (%s bytes)"
            % (exe, summary["binary_size"]))
        progress("discovery", 3, exe.name)

        # --- flags, verified from this binary's help ---
        help_text = fetch_help(exe)
        if not help_text:
            summary["verdict"] = (
                "NOT-RUN: %s --help produced no usable "
                "help text; flags cannot be verified, "
                "failing closed." % exe)
            log(summary["verdict"])
            return summary
        f_model = pick_flag(help_text,
                            ["--model", "-m"], "model")
        f_dev = pick_flag(help_text,
                          ["--device", "-dev"], "device")
        f_ngl = pick_flag(help_text,
                          ["--n-gpu-layers", "-ngl",
                           "--gpu-layers"], "gpu layers")
        f_host = pick_flag(help_text, ["--host"], "host")
        f_port = pick_flag(help_text, ["--port"], "port")
        f_sm = pick_flag(help_text,
                         ["--split-mode", "-sm"],
                         "split mode")
        f_ctx = pick_flag(help_text,
                          ["--ctx-size", "-c"], "ctx size")
        missing = [name for name, f in (
            ("model", f_model), ("device", f_dev),
            ("gpu layers", f_ngl), ("host", f_host),
            ("port", f_port)) if f is None]
        if missing:
            summary["verdict"] = (
                "NOT-RUN: required server flag(s) not "
                "verified in %s --help: %s. Failing "
                "closed; flags are never guessed."
                % (exe.name, ", ".join(missing)))
            log(summary["verdict"])
            return summary

        # --- device, matched BY NAME on THIS binary ---
        devs = list_devices(exe)
        dev_id, dev_name = find_device(devs,
                                       EXPECTED_NEEDLE)
        if dev_id is None or not dev_id.startswith("Vulkan"):
            summary["verdict"] = (
                "NOT-RUN: 5700 XT not matched BY NAME "
                "as a Vulkan device in %s "
                "--list-devices: %s" % (exe.name, devs))
            log(summary["verdict"])
            return summary
        summary["device_pinned"] = "%s %s=%s (%s)" \
            % (f_dev, f_dev, dev_id, dev_name)
        log("  5700 XT pinned BY NAME: %s %s -> %s"
            % (f_dev, dev_id, dev_name))
        progress("devices", 4, dev_id)

        # --- start the server (our own child) ---
        args = [f_model, str(MODEL),
                f_dev, dev_id,
                f_ngl, "99",
                f_host, HOST,
                f_port, str(PORT)]
        if f_sm is not None:
            args += [f_sm, "none"]
        else:
            log("  NOTE: split-mode flag unverified; "
                "isolation rests on the single pinned "
                "device flag.")
        if f_ctx is not None:
            args += [f_ctx, str(CTX_SIZE)]
        if port_is_open():
            summary["verdict"] = (
                "NOT-RUN: port %d is already in use "
                "before the server starts; refusing to "
                "touch whatever is listening there."
                % PORT)
            log(summary["verdict"])
            return summary
        log("--- starting server: %s %s"
            % (exe, " ".join(args)))
        log_file = open(SERVER_LOG, "w",
                        encoding="utf-8", errors="replace")
        popen_kw = {}
        if os.name == "nt":
            popen_kw["creationflags"] = \
                subprocess.CREATE_NEW_PROCESS_GROUP
        proc = subprocess.Popen(
            [str(exe)] + args,
            cwd=str(exe.parent),
            stdin=subprocess.DEVNULL,
            stdout=log_file, stderr=subprocess.STDOUT,
            **popen_kw)
        log("  server child pid=%s (this script's own "
            "child; the only process it may ever stop)"
            % proc.pid)
        progress("server-start", 5, "pid-%s" % proc.pid)

        ok, detail = wait_for_health(proc,
                                     HEALTH_DEADLINE_S)
        log("  health: ok=%s (%s)" % (ok, detail))
        if not ok:
            summary["status"] = "server-failed"
            summary["verdict"] = (
                "SERVER DID NOT COME UP: %s. Server "
                "log tail follows in the job output."
                % detail)
            log(summary["verdict"])
            for line in read_server_log() \
                    .strip().splitlines()[-30:]:
                log("    %s" % line.rstrip())
            return summary

        # --- ONE fixed prompt over the HTTP API ---
        payload = {"prompt": PROMPT,
                   "n_predict": N_PREDICT,
                   "temperature": 0,
                   "cache_prompt": False}
        log("--- POST %s/completion (n_predict=%d, "
            "temperature=0)" % (BASE, N_PREDICT))
        try:
            status, resp = http_post_json(
                BASE + "/completion", payload,
                REQUEST_TIMEOUT_S)
            log("  completion HTTP %s" % status)
        except Exception as e:
            summary["status"] = "request-failed"
            summary["verdict"] = (
                "REQUEST FAILED: %r -- no completion "
                "response, no tg claim." % (e,))
            log(summary["verdict"])
            return summary
        content = resp.get("content") \
            if isinstance(resp, dict) else None
        if isinstance(content, str):
            summary["response_len"] = len(content)
            if len(content) <= 400:
                summary["response"] = content
            else:
                summary["response"] = {
                    "first": content[:200],
                    "last": content[-100:]}
        tg, n_pred, timings = parse_timings(resp)
        summary["timings"] = timings
        summary["tokens_predicted"] = n_pred
        summary["tg_tok_s"] = tg
        progress("request", 6, "tg=%s" % tg)

        # --- device evidence from the server log ---
        server_log_text = read_server_log()
        trusted, evidence = check_device_evidence(
            server_log_text, args, (f_dev, dev_id))
        summary["device_evidence"] = evidence
        log("  device evidence: trusted=%s (%s)"
            % (trusted, evidence))
        for line in server_log_text.splitlines():
            low = line.lower()
            if "vulkan" in low or "5700" in line \
                    or "device" in low:
                log("    log: %s" % line.rstrip())

        if not trusted:
            summary["status"] = "discarded"
            summary["tg_tok_s"] = None
            summary["verdict"] = (
                "DISCARDED: device evidence failed -- "
                "%s. Any numbers from this run are not "
                "trusted and tg is not claimed."
                % evidence)
            log(summary["verdict"])
            return summary
        if tg is None:
            summary["status"] = "no-timings"
            summary["verdict"] = (
                "NO TG CLAIM: the server answered but "
                "its response carried no usable timing "
                "fields (timings=%s); standalone tg "
                "cannot be reported. Device evidence "
                "was accepted: %s."
                % (timings, evidence))
            log(summary["verdict"])
            return summary
        summary["status"] = "ok"
        summary["verdict"] = (
            "SECOND SEAT PROVEN: Qwen3.5-4B served "
            "from the RX 5700 XT ALONE via %s "
            "(%s) at %.2f tok/s standalone "
            "(server-reported timings, %s tokens "
            "predicted). Device evidence: %s."
            % (exe.name, summary["binary_route"], tg,
               n_pred, evidence))
        log(summary["verdict"])
        return summary
    finally:
        # The server child is stopped on EVERY path.
        if proc is not None:
            summary["stop_report"] = stop_server(proc)
            progress("stop", 7,
                     summary["stop_report"]["how"])
        if log_file is not None:
            try:
                log_file.close()
            except Exception:
                pass
        if summary["status"] == "ok" \
                and summary["stop_report"] is not None:
            sr = summary["stop_report"]
            if sr["how"] == "FAILED-still-running" \
                    or not sr["port_closed"]:
                summary["verdict"] += (
                    " CAVEAT: clean stop NOT proven "
                    "(how=%s, port_closed=%s)."
                    % (sr["how"], sr["port_closed"]))
            else:
                summary["verdict"] += (
                    " Server stopped cleanly: %s, "
                    "port %d verified closed."
                    % (sr["how"], PORT))
        summary["gpu_clock_power_end"] = \
            log_gpu_state("end")
        summary["elapsed_s"] = round(elapsed(), 1)
        try:
            RUN_DIR.mkdir(parents=True, exist_ok=True)
            with open(RESULT_FILE, "w",
                      encoding="utf-8") as f:
                json.dump(summary, f, indent=1)
        except Exception as e:
            log("  could not write result.json: %r" % (e,))
        log("RESULT_JSON " + json.dumps(summary))
        log("=== SECOND-SEAT SERVING SMOKE DONE "
            "(status=%s) ===" % summary["status"])


if __name__ == "__main__":
    main()
    sys.exit(0)
