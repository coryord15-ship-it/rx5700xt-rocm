# speculative-bench.py
#
# Joe Link job: SPECULATIVE-DECODING BENCH for the
# RX 5700 XT rolling queue, item 2.
#
# Question: with the Qwen3.8-27B target generating on
# the RX 9070 XT, does speculative decoding speed it
# up -- in particular with the draft model running on
# the otherwise-idle RX 5700 XT (the "second seat"
# earning its keep)?
#
# Target: Qwen3.8-27B UD-IQ4_XS (14.25 GB, inventory
# path below). The Q4_K_M file is 16.46 GB -- larger
# than the 9070 XT's 16 GB before any KV cache -- so
# IQ4_XS is the primary target and Q4_K_M is only a
# fallback if the IQ4_XS file is missing.
# Draft: Qwen3.5-4B-UD-Q4_K_XL (2.99 GB), the item-2b
# candidate: arch qwen35, vocab 248320, SAME vocab and
# tokenizer family as the target.
#
# Arms (each: same 3 fixed prompts, 128 tokens each):
#   A baseline : target alone on the 9070 XT, run via
#                llama-cli -- NEVER llama-speculative.
#                Job 20261209-081310 proved the
#                speculative binary demands a draft
#                model even for target-alone runs
#                (rc=1 "main: --model-draft is
#                required"), so a baseline can never
#                come out of that binary.
#   B xcard    : target on 9070 XT + draft model on
#                the 5700 XT (cross-card speculative),
#                routed via a VULKAN binary only. The
#                ROCm route is evidenced broken for
#                this path (job 20261209-081310 arm B:
#                rc=3221226505 "ROCm error: invalid
#                kernel file" on ROCm0, the 5700 XT,
#                at kernel launch -- the ROCm build
#                carries no valid gfx1010 kernel here),
#                so arm B is NOT attempted on ROCm. If
#                no Vulkan binary can be discovered
#                AND verified, arm B is reported
#                not-run with that evidence recorded.
#   C ngram    : target on 9070 XT + --spec-type
#                ngram-simple (no draft model).
#   D mtp      : target on 9070 XT + --spec-type
#                draft-mtp (self-draft via the 27B's
#                retained nextn head).
#   C and D run ONLY if a draft-free path is verified
#   in the speculative binary's --help. This build's
#   speculative binary demands --model-draft for
#   every arm (job 20261209-081310, rc=1), and --help
#   does not mark that flag optional, so no draft-free
#   path is verifiable for it: C and D then report
#   not-run with that reason. The target is never
#   passed as its own draft and no dummy draft is
#   ever passed to fake a run.
#
# Arm A non-interactive fix (job 20261209-083647:
# all 3 baseline runs timed out at 420 s while
# generating at ~37.7 t/s because llama-cli stayed
# in interactive/conversation mode at a ">" prompt
# awaiting stdin instead of exiting): arm A adds a
# non-interactive flag ONLY if one is verified in
# llama-cli's own --help (see NONINTERACTIVE_
# CANDIDATES / the arm A gate in main); if none
# verifies, arm A is not-run, never interactive.
# Defense in depth: run_capture gives EVERY child
# stdin=DEVNULL, so no child (llama-cli included,
# and a Vulkan llama-cli in arm B) can block on
# console input.
#
# Flag discipline: NOTHING about the speculative
# interface is assumed. At runtime the script runs
# --help on EACH binary it uses (llama-cli for arm A,
# llama-speculative for arms C/D, a discovered
# Vulkan binary for arm B) and verifies the exact
# spelling of every flag it uses (model, draft model,
# device, draft device, spec-type + its values,
# prompt, n-predict). An arm whose flags cannot be
# verified fails CLOSED with a recorded reason --
# flags are never guessed silently.
#
# Device discipline: devices are enumerated with the
# binary's own --list-devices and matched BY NAME
# ("9070" / "5700"); indexes are never assumed.
# Device evidence for a run (see
# check_device_evidence): the run's own output
# naming the expected card (9070 for A/C/D, both
# cards for B) is the strongest evidence and is
# always accepted. Job 20261209-091515 proved
# llama-cli's per-run output may name NO card at
# all even when generation ran on the pinned card
# (all 3 arm A runs rc=0 at 37.8 t/s, every one
# discarded by the old banner-only check), so a
# run that names no card is ALSO trusted when its
# device was pinned by a verified device flag
# whose value is the device id that this job's
# own --list-devices mapped BY NAME to the
# expected card, and that flag+id pair is present
# on the run's actual command line. A run whose
# output names a DIFFERENT card than the one
# pinned is still DISCARDED as untrusted, and a
# run with neither banner nor verified pinning is
# still DISCARDED. To try to get the banner back,
# each arm first attempts a --help-verified
# verbosity flag (see VERBOSITY_CANDIDATES) so the
# per-run output may name the device itself.
#
# Gates: if LM Studio reports a loaded model, abort
# before any run (clean negative, exit 0). Per-run
# timeout 420 s, per-arm budget enforced by the run
# timeouts, plus a soft overall deadline: if 6000 s
# have elapsed, remaining arms are reported not-run
# (the Joe Link agent hard cap is 7200 s). Only
# child processes this script spawns are ever
# waited on / killed (subprocess.run timeouts).
# No downloads, no installs, no writes outside this
# job's log. Stdlib only. ASCII only.
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BUILD = Path(r"D:\YourProject\moe-arm2\lemonade-b1392\build")
SPEC_EXE = BUILD / "llama-speculative.exe"
CLI_EXE = BUILD / "llama-cli.exe"

TARGET_PREFERRED = Path(
    r"C:\Users\coryo\.cache\huggingface\hub"
    r"\models--unsloth--Qwen3.8-27B-GGUF\snapshots"
    r"\4ca720788d1e01f1bff70c033e0d0028fd02e502"
    r"\Qwen3.8-27B-UD-IQ4_XS.gguf")
TARGET_FALLBACK = Path(
    r"C:\Users\coryo\.lmstudio\models\unsloth"
    r"\Qwen3.8-27B-GGUF\Qwen3.8-27B-UD-Q4_K_M.gguf")
DRAFT_MODEL = Path(
    r"C:\Users\coryo\.cache\huggingface\hub"
    r"\models--unsloth--Qwen3.5-4B-MTP-GGUF\snapshots"
    r"\86835bf9949e4d14d6860f7910b1340ad4f271a9"
    r"\Qwen3.5-4B-UD-Q4_K_XL.gguf")

LM_BASE = "http://127.0.0.1:1298"
N_PREDICT = 128
CTX = 4096
RUN_TIMEOUT = 420
HELP_TIMEOUT = 60
# Non-interactive flag spellings for llama-cli, in
# preference order. NONE is assumed: at runtime a
# spelling is used only if pick_flag verifies it
# (token-boundary match) in that binary's --help.
NONINTERACTIVE_CANDIDATES = [
    "--no-conversation", "-no-cnv",
    "--single-turn", "-st", "--no-cnv"]
# Verbosity / log-level flag spellings, in
# preference order. Boolean spellings only (no
# value argument needed). NONE is assumed: at
# runtime a spelling is used only if pick_flag
# verifies it (token-boundary match) in that
# binary's own --help. Purpose: raise per-run
# output detail so llama-cli's output may name
# the device it ran on (job 20261209-091515:
# arm A output named no card at all). The
# pinned-device evidence in check_device_evidence
# applies whether or not this flag verifies.
VERBOSITY_CANDIDATES = ["--verbose", "-v"]
# Card needles this bench knows about, for the
# contradiction check in check_device_evidence:
# a run naming one of these when it is not an
# expected card for that arm is untrusted.
KNOWN_CARD_NEEDLES = ("9070", "5700")
SOFT_DEADLINE_S = 6000
START = time.time()

PROMPTS = [
    ("code",
     "Write a Python function that computes the nth "
     "Fibonacci number iteratively, then explain its "
     "time and space complexity step by step:"),
    ("repetitive",
     "The quick brown fox jumps over the lazy dog. "
     "The quick brown fox jumps over the lazy dog. "
     "The quick brown fox jumps over the lazy dog. "
     "Continue this exact pattern, numbering each "
     "repetition as you go:"),
    ("chat",
     "User: I am planning a weekend trip to the "
     "mountains with my family. What should I pack "
     "and what activities do you recommend?\n"
     "Assistant:"),
]

TOTAL_RUNS = 4 * len(PROMPTS)  # upper bound (4 arms)
RUN_COUNTER = [0]

# Arms that use a draft / speculative decoding. A
# speculative speedup may only be claimed for these
# arms when a non-None acceptance stat proves the
# draft actually engaged. Arm A (baseline, llama-cli,
# no draft) is deliberately NOT in this set and never
# requires acceptance stats.
SPECULATIVE_ARMS = frozenset(["B", "C", "D"])


def log(msg):
    print(msg, flush=True)


def progress(label, done, total, value):
    print("PROGRESS label=%s done=%d total=%d value=%s"
          % (label, done, total, value), flush=True)


def elapsed():
    return time.time() - START


# ---------------- LM Studio gate ----------------

def lm_loaded_models():
    try:
        req = urllib.request.Request(
            LM_BASE + "/api/v0/models",
            headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            data = json.loads(r.read().decode("utf-8"))
        return [m.get("id") for m in data.get("data", [])
                if m.get("state") == "loaded"]
    except Exception as e:
        log("  LM Studio API check failed: %r" % (e,))
        return None


# ---------------- subprocess helper ----------------

def run_capture(exe, args, timeout_s, cwd=None):
    """Run one child process this script spawned and
    capture combined output. subprocess.run's timeout
    kills only that child tree root -- nothing else
    on the machine is ever touched. stdin is DEVNULL
    for every child: no child ever needs console
    input, and a llama-cli left in interactive mode
    can never block awaiting stdin (it gets EOF)."""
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


def log_tail(out, n=30):
    for line in out.strip().splitlines()[-n:]:
        log("    %s" % line.rstrip())


# ---------------- help / flag verification ----------------

def flag_in_help(help_text, spelling):
    """True if `spelling` appears in the help text as
    a standalone token (start-of-token boundary on the
    left, non-word char or end on the right), so that
    e.g. '-m' does not match inside '--model'."""
    pat = r"(?<![\w-])" + re.escape(spelling) + r"(?![\w-])"
    return re.search(pat, help_text) is not None


def pick_flag(help_text, candidates, what):
    """Return the first candidate spelling verified in
    the help text, or None (caller fails closed)."""
    for cand in candidates:
        if flag_in_help(help_text, cand):
            log("  flag verified: %s -> %s" % (what, cand))
            return cand
    log("  flag NOT verified for %s (tried %s)"
        % (what, ", ".join(candidates)))
    return None


def fetch_help(exe):
    # cwd = the binary's own directory, so a binary
    # discovered outside BUILD (e.g. a Vulkan build in
    # its own folder) still finds its sibling DLLs.
    rc, out = run_capture(exe, ["--help"], HELP_TIMEOUT,
                          cwd=exe.parent)
    log("--- %s --help rc=%s (%d chars)"
        % (exe.name, rc, len(out)))
    if rc is None:
        # Timeout or spawn error: the captured text
        # (e.g. a "[TIMEOUT after 60s]" marker) is not
        # help text. Return "" so the caller's
        # selection loop moves on to the next binary
        # candidate instead of trusting it.
        log("  %s --help failed/timed out; treating "
            "as no help text" % exe.name)
        return ""
    return out


# ---------------- device enumeration ----------------

def list_devices(exe):
    """Parse the binary's --list-devices into
    {device_id_token: name}. Lines look like
    'Vulkan0: AMD Radeon RX 9070 XT (16304 MiB)' or
    'ROCm0: AMD Radeon RX 5700 XT (8176 MiB)'."""
    rc, out = run_capture(exe, ["--list-devices"],
                          HELP_TIMEOUT, cwd=exe.parent)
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


# ---------------- output parsing ----------------

def parse_perf(out):
    """Return (tg_tps, pp_tps) from llama.cpp timing
    lines:
      'prompt eval time = ... (X tokens per second)'
      '       eval time = ... (Y tokens per second)'
    The generation ('eval time', not 'prompt eval')
    rate is the tg number. Fails closed: tg stays
    None unless a line containing 'eval time' but
    not 'prompt eval' matched -- an unlabelled
    'tokens per second' figure is never promoted
    to the generation rate."""
    tg = pp = None
    for line in out.splitlines():
        m = re.search(r"([\d]+\.[\d]+)\s*tokens per second",
                      line)
        if not m:
            continue
        val = float(m.group(1))
        if "prompt eval" in line:
            pp = val
        elif "eval time" in line:
            tg = val
    return tg, pp


def parse_acceptance(out):
    """Draft acceptance, percent or None. Tries the
    spellings llama.cpp builds have used; absence is
    reported as None, never invented."""
    # Only patterns bound to an explicit acceptance
    # stat label are tried. A bare "accept ... NN.N%"
    # fallback was removed: it could harvest any
    # unrelated percentage printed near the word
    # "accept" and invent an acceptance stat that was
    # never reported. The counts form below is the
    # remaining fallback. No match -> None (fail-closed).
    pats = [
        r"acceptance rate[^0-9]*([\d]+\.[\d]+)\s*%",
        r"draft acceptance[^0-9]*([\d]+\.[\d]+)\s*%",
    ]
    for pat in pats:
        m = re.search(pat, out, re.IGNORECASE)
        if m:
            return float(m.group(1))
    # counts form: 'accepted 123 of 456' style stats
    m = re.search(r"accepted\s*[=:]\s*(\d+)\D{0,40}?"
                  r"(?:drafted|proposed|total)\s*[=:]\s*(\d+)",
                  out, re.IGNORECASE)
    if m and int(m.group(2)) > 0:
        return 100.0 * int(m.group(1)) / int(m.group(2))
    return None


# ---------------- one bench run ----------------

def check_device_evidence(out, args, banner_needles,
                          pinned):
    """Decide whether a finished run's device
    evidence is trustworthy. Returns (trusted,
    detail). `pinned` is a sequence of
    (device_flag, device_id, needle) triples built
    by the caller: device_id is the id that THIS
    job's setup mapped BY NAME from the binary's
    own --list-devices to the card `needle` names,
    and device_flag is that binary's --help-verified
    device flag for it (the draft-device flag for a
    draft pin). Evidence rules, in order:
      1. The run's output names every expected
         card: trusted (banner evidence).
      2. The run's output names a known card that
         is NOT expected for this arm (and does not
         name every expected card): NOT trusted --
         the output contradicts the pinning, no
         matter what was pinned.
      3. The run's output names no known card at
         all: trusted ONLY if pinning covers every
         expected needle AND each (flag, device_id)
         pair is actually present, flag immediately
         followed by its device id, in `args` (the
         run's real command line). Otherwise NOT
         trusted (the old banner-only discard)."""
    named = [n for n in KNOWN_CARD_NEEDLES if n in out]
    missing = [n for n in banner_needles if n not in out]
    if not missing:
        return True, ("banner names expected "
                      "card(s): %s"
                      % ", ".join(banner_needles))
    unexpected = [n for n in named
                  if n not in banner_needles]
    if unexpected:
        return False, ("run output names unexpected "
                       "card(s) %s instead of %s; "
                       "contradicts the pinned device"
                       % (", ".join(unexpected),
                          ", ".join(missing)))
    # No known card named in the output at all:
    # fall back to the verified pinning evidence.
    if not pinned:
        return False, ("run output names no card and "
                       "no pinned-device evidence was "
                       "supplied for %s"
                       % ", ".join(missing))
    pinned_needles = [p[2] for p in pinned]
    for needle in banner_needles:
        if needle not in pinned_needles:
            return False, ("run output names no card "
                           "and pinning does not cover "
                           "the %s card" % needle)
    for (flag, dev_id, needle) in pinned:
        if flag is None or dev_id is None:
            return False, ("pinned evidence for the "
                           "%s card is incomplete "
                           "(flag=%s, device=%s)"
                           % (needle, flag, dev_id))
        try:
            idx = args.index(flag)
        except ValueError:
            return False, ("device flag %s for the "
                           "%s card (%s) is not on the "
                           "run command line"
                           % (flag, needle, dev_id))
        if idx + 1 >= len(args) or args[idx + 1] != dev_id:
            return False, ("device flag %s on the run "
                           "command line is not "
                           "followed by the by-name "
                           "device id %s for the %s card"
                           % (flag, dev_id, needle))
    return True, ("no card named in run output; "
                  "trusted via setup pinning: %s"
                  % "; ".join("%s %s=%s (by-name "
                              "device for %s)"
                              % ("device flag", flag,
                                 dev_id, needle)
                              for (flag, dev_id, needle)
                              in pinned))


def run_one(exe, args, prompt_name, banner_needles,
            pinned=()):
    """Run a single (arm, prompt) generation. `args`
    is the full arg list (the caller built it with
    the help-verified prompt flag + prompt text).
    `pinned` carries the caller's by-name pinned
    device evidence for check_device_evidence.
    Returns a dict; numbers are only filled when the
    run is trusted (rc 0, tg parsed, and device
    evidence accepted by check_device_evidence)."""
    RUN_COUNTER[0] += 1
    progress("runs", RUN_COUNTER[0], TOTAL_RUNS,
             prompt_name)
    res = {"prompt": prompt_name, "tg": None, "pp": None,
           "accept_pct": None, "status": "not-run"}
    rc, out = run_capture(exe, args, RUN_TIMEOUT,
                          cwd=exe.parent)
    log_tail(out, 20)
    log("    run rc=%s" % rc)
    if rc is None:
        res["status"] = "timed out after %ds" % RUN_TIMEOUT
        return res
    if rc != 0:
        res["status"] = "exited rc=%s" % rc
        return res
    trusted, evidence = check_device_evidence(
        out, args, banner_needles, pinned)
    log("  device evidence: %s" % evidence)
    if not trusted:
        res["status"] = ("DISCARDED: %s; numbers not "
                         "trusted" % evidence)
        log("  run numbers discarded: %s" % evidence)
        return res
    tg, pp = parse_perf(out)
    if tg is None:
        res["status"] = "no tokens-per-second parsed"
        return res
    res["tg"] = tg
    res["pp"] = pp
    res["accept_pct"] = parse_acceptance(out)
    res["status"] = "ok"
    return res


def run_arm(arm_id, label, exe, args_for_prompt,
            banner_needles, speculative=False,
            pinned=()):
    """args_for_prompt(pname, ptext) -> full arg list
    for one run (prompt flag + text included).
    `speculative` is True for arms that use a draft /
    speculative decoding (B, and C/D when they run):
    such an arm cannot count as ok for verdict
    purposes without a non-None acceptance stat.
    `pinned` is the by-name pinned device evidence
    (see check_device_evidence), forwarded to every
    run of this arm."""
    res = {"arm": arm_id, "label": label, "runs": [],
           "tg_mean": None, "accept_mean": None,
           "status": "not-run"}
    log("=== ARM %s: %s ===" % (arm_id, label))
    if elapsed() > SOFT_DEADLINE_S:
        res["status"] = ("not-run: soft deadline %ds "
                         "reached before this arm"
                         % SOFT_DEADLINE_S)
        log("  %s" % res["status"])
        return res
    for (pname, ptext) in PROMPTS:
        if elapsed() > SOFT_DEADLINE_S:
            res["status"] = ("not-run: soft deadline "
                             "%ds reached during this "
                             "arm (%d/%d runs launched)"
                             % (SOFT_DEADLINE_S,
                                len(res["runs"]),
                                len(PROMPTS)))
            log("  %s" % res["status"])
            return res
        r = run_one(exe, args_for_prompt(pname, ptext),
                    pname, banner_needles, pinned=pinned)
        res["runs"].append(r)
        log("  [%s/%s] tg=%s accept=%s status=%s"
            % (arm_id, pname,
               ("%.2f" % r["tg"]) if r["tg"] else "--",
               ("%.1f%%" % r["accept_pct"])
               if r["accept_pct"] is not None else "--",
               r["status"]))
    oks = [r for r in res["runs"] if r["status"] == "ok"]
    if len(oks) == len(PROMPTS):
        res["tg_mean"] = sum(r["tg"] for r in oks) / len(oks)
        accs = [r["accept_pct"] for r in oks
                if r["accept_pct"] is not None]
        if accs:
            res["accept_mean"] = sum(accs) / len(accs)
        if speculative and res["accept_mean"] is None:
            # tg numbers alone prove nothing about a
            # speculative arm: with no acceptance stat
            # there is no evidence the draft engaged,
            # so the arm is incomplete, never ok, and
            # no speedup verdict may be printed for it.
            res["status"] = ("incomplete: no acceptance "
                             "stats - speculative "
                             "engagement unverified")
        else:
            res["status"] = "ok"
    else:
        res["status"] = ("incomplete: %d/%d runs ok"
                         % (len(oks), len(PROMPTS)))
    return res


# ---------------- Vulkan discovery (arm B) ------

# Evidence from job 20261209-081310, arm B on the
# ROCm build: every run died rc=3221226505 with
# "ROCm error: invalid kernel file" on device ROCm0
# (the 5700 XT) at kernel launch. Recorded verbatim
# in arm B's not-run reason whenever no Vulkan route
# verifies, instead of crashing the runs again.
ROCM_B_EVIDENCE = (
    "ROCm route evidenced broken by job "
    "20261209-081310: arm B rc=3221226505 'ROCm "
    "error: invalid kernel file' on ROCm0 (5700 XT) "
    "at kernel launch -- the lemonade-b1392 ROCm "
    "build carries no valid gfx1010 kernel for this "
    "path")


def discover_vulkan_candidates():
    """Candidate Vulkan llama binaries, best first.
    Sources: the lemonade-b1392 build tree (BUILD and
    its parent, searched recursively) and PATH.
    The two known ROCm binaries at the BUILD root
    are excluded by exact path. Discovery alone
    proves NOTHING: every candidate is verified by
    --help flags and a --list-devices pass showing
    Vulkan device ids before it may run arm B."""
    found = []
    seen = set()

    def add(p):
        try:
            key = str(p.resolve()).lower()
        except Exception:
            key = str(p).lower()
        if key in seen:
            return
        seen.add(key)
        if p not in (SPEC_EXE, CLI_EXE) and p.is_file():
            found.append(p)

    for root in (BUILD, BUILD.parent):
        if not root.is_dir():
            continue
        for name in ("llama-speculative.exe",
                     "llama-cli.exe"):
            try:
                for hit in root.rglob(name):
                    add(hit)
            except Exception as e:
                log("  vulkan search: rglob %s in %s "
                    "failed: %r" % (name, root, e))
    for name in ("llama-speculative", "llama-cli",
                 "llama-speculative.exe",
                 "llama-cli.exe"):
        w = shutil.which(name)
        if w:
            add(Path(w))
    for entry in os.environ.get("PATH", "").split(
            os.pathsep):
        if not entry:
            continue
        d = Path(entry)
        for name in ("llama-speculative.exe",
                     "llama-cli.exe"):
            add(d / name)

    def rank(p):
        low = str(p).lower()
        return (0 if "vulkan" in low else 1,
                0 if "speculative" in p.name else 1,
                low)

    found.sort(key=rank)
    return found


def verify_flags(help_text, label):
    """Verify the full flag bundle one binary needs,
    from ITS OWN --help (fail-closed: a spelling that
    is not in the help text comes back None)."""
    log("  verifying flags from %s --help" % label)
    return {
        "model": pick_flag(help_text, ["-m", "--model"],
                           label + " target model"),
        "prompt": pick_flag(help_text,
                            ["-p", "--prompt"],
                            label + " prompt"),
        "n": pick_flag(help_text,
                       ["-n", "--n-predict", "--predict"],
                       label + " n-predict"),
        "dev": pick_flag(help_text, ["-dev", "--device"],
                         label + " target device"),
        "ngl": pick_flag(help_text,
                         ["-ngl", "--gpu-layers",
                          "--n-gpu-layers"],
                         label + " gpu layers"),
        "ctx": pick_flag(help_text, ["-c", "--ctx-size"],
                         label + " context size"),
        "sm": pick_flag(help_text, ["-sm", "--split-mode"],
                        label + " split mode"),
        "md": pick_flag(help_text,
                        ["-md", "--model-draft"],
                        label + " draft model"),
        "devd": pick_flag(
            help_text,
            ["--device-draft", "-devd", "--draft-device",
             "--spec-draft-device",
             "--spec-device-draft"],
            label + " draft device"),
        "spec": pick_flag(help_text, ["--spec-type"],
                          label + " spec type"),
    }


def core_missing(flags):
    return [n for (n, k) in (("model", "model"),
                             ("prompt", "prompt"),
                             ("n-predict", "n"),
                             ("device", "dev"))
            if flags[k] is None]


def make_arg_builder(flags, target_path, dev_target):
    """common_args() for one verified binary: target
    model + n-predict + (verified) ctx/gpu-layers +
    the BY-NAME target device + (verified) split
    mode none."""
    def common_args():
        args = [flags["model"], str(target_path),
                flags["n"], str(N_PREDICT)]
        if flags["ctx"]:
            args += [flags["ctx"], str(CTX)]
        if flags["ngl"]:
            args += [flags["ngl"], "99"]
        args += [flags["dev"], dev_target]
        if flags["sm"]:
            args += [flags["sm"], "none"]
        return args
    return common_args


def with_prompt(args, prompt_flag):
    def build(_pname, ptext):
        return args + [prompt_flag, ptext]
    return build


def not_run_result(arm_id, label, reason):
    log("=== ARM %s skipped: %s" % (arm_id, reason))
    return {"arm": arm_id, "label": label, "runs": [],
            "tg_mean": None, "accept_mean": None,
            "status": "not-run: " + reason}


# ---------------- main ----------------

def fmt(v):
    return "%.2f" % v if v is not None else "  --  "


def main():
    log("=== SPECULATIVE DECODING BENCH (item 2) ===")
    log("PROGRESS label=setup done=0 total=4 value=gate")
    loaded = lm_loaded_models()
    if loaded:
        log("ABORT (clean negative): LM Studio has "
            "loaded models %s -- bench will not "
            "compete for VRAM." % (loaded,))
        log("=== SPEC BENCH DONE (aborted) ===")
        return 0
    log("  LM Studio loaded models: %s"
        % ("API unreachable (logged, not blocking)"
           if loaded is None else "none"))

    # ---- model files (existence only; nothing is
    # downloaded or written) ----
    target = None
    for cand in (TARGET_PREFERRED, TARGET_FALLBACK):
        if cand.is_file():
            target = cand
            break
        log("  target candidate missing: %s" % cand)
    if target is None:
        log("ABORT (clean negative): no target GGUF "
            "exists. Nothing benched.")
        log("=== SPEC BENCH DONE (no target) ===")
        return 0
    log("  target: %s" % target)
    if target == TARGET_PREFERRED:
        log("  target choice: IQ4_XS 14.25 GB preferred "
            "over Q4_K_M 16.46 GB (Q4_K_M exceeds the "
            "9070 XT's 16 GB before KV cache).")
    draft_exists = DRAFT_MODEL.is_file()
    log("  draft: %s (%s)"
        % (DRAFT_MODEL, "present" if draft_exists
           else "MISSING"))
    progress("setup", 1, 4, "models")

    # ---- binaries + per-binary help ----
    # Arm A runs on llama-cli, arms C/D on
    # llama-speculative, arm B on a Vulkan binary
    # discovered below. Each binary's flags and
    # devices are verified from ITS OWN --help /
    # --list-devices -- nothing carries over between
    # binaries.
    cli_help = ""
    if CLI_EXE.is_file():
        cli_help = fetch_help(CLI_EXE)
    else:
        log("  binary missing: %s" % CLI_EXE)
    spec_help = ""
    if SPEC_EXE.is_file():
        spec_help = fetch_help(SPEC_EXE)
    else:
        log("  binary missing: %s" % SPEC_EXE)
    if not cli_help and not spec_help:
        log("ABORT (clean negative): neither "
            "llama-cli nor llama-speculative in %s "
            "produced --help text." % BUILD)
        log("=== SPEC BENCH DONE (no binary) ===")
        return 0
    log("  baseline binary (arm A): %s" % CLI_EXE)
    log("  speculative binary (arms C/D): %s" % SPEC_EXE)
    progress("setup", 2, 4, "help")

    cli_flags = (verify_flags(cli_help, "llama-cli")
                 if cli_help else None)
    spec_flags = (verify_flags(spec_help,
                               "llama-speculative")
                  if spec_help else None)
    if spec_help:
        log("  spec values in llama-speculative "
            "help: ngram-simple=%s draft-mtp=%s "
            "draft-simple=%s"
            % (flag_in_help(spec_help, "ngram-simple"),
               flag_in_help(spec_help, "draft-mtp"),
               flag_in_help(spec_help, "draft-simple")))
    progress("setup", 3, 4, "flags")

    # ---- device verification by name (llama-cli) ----
    cli_devs = list_devices(CLI_EXE) if cli_help else {}
    dev_9070, name_9070 = find_device(cli_devs, "9070")
    dev_5700_cli, name_5700_cli = find_device(
        cli_devs, "5700")
    log("  llama-cli 9070 XT device: %s (%s)"
        % (dev_9070, name_9070))
    log("  llama-cli 5700 XT device: %s (%s)"
        % (dev_5700_cli, name_5700_cli))
    progress("setup", 4, 4, "devices")

    results = []

    # ---- ARM A: baseline via llama-cli ----
    # llama-speculative is NEVER used for the
    # baseline: job 20261209-081310 proved it demands
    # --model-draft even for a target-alone run.
    label_a = "target alone on 9070 XT (llama-cli)"
    if cli_flags is None:
        results.append(not_run_result(
            "A", label_a,
            "llama-cli missing or its --help produced "
            "nothing; baseline cannot run"))
    elif core_missing(cli_flags):
        results.append(not_run_result(
            "A", label_a,
            "llama-cli core flags could not be "
            "verified from its --help: %s"
            % ", ".join(core_missing(cli_flags))))
    elif dev_9070 is None:
        results.append(not_run_result(
            "A", label_a,
            "9070 XT not found in llama-cli "
            "--list-devices %s -- refusing to "
            "benchmark an unverified card"
            % (cli_devs,)))
    else:
        # Fail closed on interactivity: without a
        # --help-verified non-interactive flag,
        # llama-cli would sit at its ">" prompt until
        # the 420 s timeout (job 20261209-083647), so
        # arm A is not-run instead of run interactively.
        flag_a = pick_flag(
            cli_help, NONINTERACTIVE_CANDIDATES,
            "llama-cli non-interactive (arm A)")
        if flag_a is None:
            results.append(not_run_result(
                "A", label_a,
                "no verified non-interactive flag "
                "in llama-cli --help"))
        else:
            log("  arm A: using verified "
                "non-interactive flag %s (stdin is "
                "DEVNULL via run_capture)" % flag_a)
            # Try to make the per-run output name
            # the device: a --help-verified verbosity
            # flag, used only if one verifies. The
            # pinned evidence below covers the run
            # either way (job 20261209-091515).
            flag_a_verbose = pick_flag(
                cli_help, VERBOSITY_CANDIDATES,
                "llama-cli verbosity (arm A)")
            common_cli = make_arg_builder(
                cli_flags, target, dev_9070)
            args_a = common_cli() + [flag_a]
            if flag_a_verbose is not None:
                args_a += [flag_a_verbose]
            results.append(run_arm(
                "A", label_a, CLI_EXE,
                with_prompt(args_a,
                            cli_flags["prompt"]),
                ["9070"],
                pinned=[(cli_flags["dev"], dev_9070,
                         "9070")]))

    # ---- ARM B: cross-card draft, Vulkan only ----
    # The ROCm route is not attempted again: it is
    # evidenced broken for gfx1010 on this path (see
    # ROCM_B_EVIDENCE). Arm B runs only on a Vulkan
    # binary that is discovered AND verified (help
    # flags + both cards listed as Vulkan devices by
    # name); otherwise it is not-run with the ROCm
    # evidence recorded -- never a crash, never
    # bogus numbers.
    label_b = ("target 9070 XT + draft 5700 XT "
               "(Vulkan)")
    arm_b_route = "none"
    if not draft_exists:
        res_b = not_run_result(
            "B", label_b,
            "draft model file missing: %s"
            % DRAFT_MODEL)
    else:
        candidates = discover_vulkan_candidates()
        log("  arm B: %d Vulkan candidate(s) in "
            "build tree / PATH" % len(candidates))
        tried = []
        vk_exe = None
        vk_flags = None
        vk_nonint = None
        vk_verbose = None
        vk_9070 = vk_5700 = None
        for cand in candidates[:6]:
            if elapsed() > SOFT_DEADLINE_S:
                log("  arm B: soft deadline reached "
                    "during Vulkan discovery; "
                    "stopping the search")
                tried.append("search stopped at the "
                             "soft deadline")
                break
            log("  arm B: verifying candidate %s"
                % cand)
            h = fetch_help(cand)
            if not h:
                tried.append("%s: no --help text"
                             % cand)
                continue
            fl = verify_flags(
                h, "vulkan %s" % cand.name)
            need = ["model", "prompt", "n", "dev",
                    "md", "devd"]
            if "speculative" not in cand.name:
                # A Vulkan llama-cli needs the
                # verified draft-simple spec mode.
                need.append("spec")
                if not flag_in_help(h, "draft-simple"):
                    tried.append(
                        "%s: llama-cli without a "
                        "verified draft-simple value "
                        "in --help" % cand)
                    continue
            missing = [k for k in need
                       if fl[k] is None]
            if missing:
                tried.append("%s: flags unverified: "
                             "%s" % (cand,
                                     ", ".join(missing)))
                continue
            devs_v = list_devices(cand)
            d_t, n_t = find_device(devs_v, "9070")
            d_d, n_d = find_device(devs_v, "5700")
            if (d_t is None or d_d is None
                    or not d_t.startswith("Vulkan")
                    or not d_d.startswith("Vulkan")):
                tried.append(
                    "%s: --list-devices does not "
                    "show both cards as Vulkan "
                    "devices: %s" % (cand, devs_v))
                continue
            vk_exe, vk_flags = cand, fl
            vk_9070, vk_5700 = d_t, d_d
            # Same verbosity attempt as arm A, from
            # THIS candidate's own --help: raise
            # per-run detail so its output may name
            # the devices (pinned evidence in
            # run_arm covers it either way).
            vk_verbose = pick_flag(
                h, VERBOSITY_CANDIDATES,
                "vulkan %s verbosity (arm B)"
                % cand.name)
            if "speculative" not in cand.name:
                # A Vulkan llama-cli shares arm A's
                # interactive-mode risk: use its own
                # --help-verified non-interactive flag
                # when one verifies (stdin is DEVNULL
                # via run_capture either way).
                vk_nonint = pick_flag(
                    h, NONINTERACTIVE_CANDIDATES,
                    "vulkan llama-cli non-interactive "
                    "(arm B)")
            log("  arm B: Vulkan binary VERIFIED: "
                "%s (target %s = %s; draft %s = %s)"
                % (cand, d_t, n_t, d_d, n_d))
            break
        if vk_exe is None:
            res_b = not_run_result(
                "B", label_b,
                "no Vulkan llama binary discovered "
                "and verified in the lemonade-b1392 "
                "build tree or PATH (tried: %s); %s"
                % ("; ".join(tried)
                   if tried else "no candidates found",
                   ROCM_B_EVIDENCE))
        else:
            common_vk = make_arg_builder(
                vk_flags, target, vk_9070)
            args_b = common_vk() + [
                vk_flags["md"], str(DRAFT_MODEL),
                vk_flags["devd"], vk_5700]
            if "speculative" not in vk_exe.name:
                args_b += [vk_flags["spec"],
                           "draft-simple"]
                if vk_nonint is not None:
                    args_b += [vk_nonint]
            if vk_verbose is not None:
                args_b += [vk_verbose]
            arm_b_route = str(vk_exe)
            res_b = run_arm(
                "B", label_b, vk_exe,
                with_prompt(args_b, vk_flags["prompt"]),
                ["9070", "5700"], speculative=True,
                pinned=[(vk_flags["dev"], vk_9070,
                         "9070"),
                        (vk_flags["devd"], vk_5700,
                         "5700")])
    results.append(res_b)

    # ---- ARMS C/D: draft-free path gate ----
    # llama-speculative on this build demands
    # --model-draft for EVERY arm (job
    # 20261209-081310: arms A/C/D all rc=1 "main:
    # --model-draft is required" without one). A
    # draft-free path counts as verified ONLY if the
    # binary's --help shows no draft-model flag it
    # could demand. If the flag IS in the help, the
    # help does not mark it optional and the job
    # evidence says it is required, so the arm
    # cannot run as designed: not-run, reason
    # recorded. The target is never passed as its
    # own draft and no dummy draft is ever passed.
    spec_cd_reason = None
    spec_common = None
    spec_pinned_dev = None
    spec_verbose = None
    if spec_flags is None:
        spec_cd_reason = ("llama-speculative missing "
                          "or its --help produced "
                          "nothing")
    elif core_missing(spec_flags):
        spec_cd_reason = ("llama-speculative core "
                          "flags could not be "
                          "verified from its --help: "
                          "%s" % ", ".join(
                              core_missing(spec_flags)))
    elif spec_flags["md"] is not None:
        spec_cd_reason = (
            "llama-speculative requires "
            "--model-draft for this arm (job "
            "20261209-081310: rc=1 'main: "
            "--model-draft is required' when it was "
            "omitted) and its --help verifies no "
            "draft-free path; the arm cannot run as "
            "designed (no draft model belongs on "
            "this arm) -- run not faked")
    else:
        spec_devs = list_devices(SPEC_EXE)
        spec_9070, _sn = find_device(spec_devs,
                                     "9070")
        if spec_9070 is None:
            spec_cd_reason = (
                "9070 XT not found in "
                "llama-speculative --list-devices %s"
                % (spec_devs,))
        else:
            spec_common = make_arg_builder(
                spec_flags, target, spec_9070)
            spec_pinned_dev = spec_9070
            # Same verbosity attempt as arm A, from
            # llama-speculative's own --help (pinned
            # evidence covers the runs either way).
            spec_verbose = pick_flag(
                spec_help, VERBOSITY_CANDIDATES,
                "llama-speculative verbosity "
                "(arms C/D)")
    for (arm_id, spec_value, label_cd) in (
            ("C", "ngram-simple",
             "target 9070 XT + ngram-simple"),
            ("D", "draft-mtp",
             "target 9070 XT + draft-mtp "
             "(self-draft)")):
        if spec_cd_reason is not None:
            results.append(not_run_result(
                arm_id, label_cd, spec_cd_reason))
        elif (spec_flags["spec"] is None
              or not flag_in_help(spec_help,
                                  spec_value)):
            results.append(not_run_result(
                arm_id, label_cd,
                "--spec-type / %s not verified in "
                "llama-speculative --help"
                % spec_value))
        else:
            args_cd = spec_common() + [
                spec_flags["spec"], spec_value]
            if spec_verbose is not None:
                args_cd += [spec_verbose]
            results.append(run_arm(
                arm_id, label_cd, SPEC_EXE,
                with_prompt(args_cd,
                            spec_flags["prompt"]),
                ["9070"], speculative=True,
                pinned=[(spec_flags["dev"],
                         spec_pinned_dev, "9070")]))

    # ---- verdict ----
    log("=== COMPARISON (mean tg tok/s over %d prompts "
        "x %d tokens) ===" % (len(PROMPTS), N_PREDICT))
    for r in results:
        log("  arm %s  %-34s tg=%s  accept=%s  %s"
            % (r["arm"], r["label"][:34], fmt(r["tg_mean"]),
               ("%.1f%%" % r["accept_mean"])
               if r["accept_mean"] is not None else " -- ",
               r["status"]))
    base = results[0]
    if base["status"] == "ok" and base["tg_mean"]:
        for r in results[1:]:
            if (r["arm"] in SPECULATIVE_ARMS
                    and r["accept_mean"] is None):
                # Defense in depth (run_arm already
                # refuses ok status here): a speculative
                # arm with tg numbers but no acceptance
                # stat gets NO speedup verdict -- there
                # is no evidence the draft engaged.
                log("VERDICT arm %s: no verdict -- no "
                    "acceptance stats - speculative "
                    "engagement unverified (%s)"
                    % (r["arm"], r["status"]))
            elif r["status"] == "ok" and r["tg_mean"]:
                log("VERDICT arm %s: %.2f tok/s vs "
                    "baseline %.2f tok/s = %.2fx %s"
                    % (r["arm"], r["tg_mean"],
                       base["tg_mean"],
                       r["tg_mean"] / base["tg_mean"],
                       "(FASTER)" if r["tg_mean"]
                       > base["tg_mean"] else "(not faster)"))
            else:
                log("VERDICT arm %s: no verdict -- arm "
                    "did not complete (%s)"
                    % (r["arm"], r["status"]))
    else:
        log("VERDICT: no baseline -- arm A did not "
            "complete (%s); no winner claimed."
            % base["status"])
    summary = {"target": str(target),
               "draft": str(DRAFT_MODEL),
               "binary": str(CLI_EXE),
               "spec_binary": str(SPEC_EXE),
               "arm_b_vulkan_binary": arm_b_route,
               "devices": {"9070": [dev_9070, name_9070],
                           "5700": [dev_5700_cli,
                                    name_5700_cli]},
               "arms": [{"arm": r["arm"],
                         "label": r["label"],
                         "tg_mean": r["tg_mean"],
                         "accept_mean": r["accept_mean"],
                         "status": r["status"],
                         "runs": r["runs"]}
                        for r in results]}
    log("RESULT_JSON " + json.dumps(summary))
    log("=== SPECULATIVE DECODING BENCH DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
