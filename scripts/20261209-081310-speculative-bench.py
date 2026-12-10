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
#   A baseline : target alone on the 9070 XT.
#   B xcard    : target on 9070 XT + draft model on
#                the 5700 XT (cross-card speculative).
#   C ngram    : target on 9070 XT + --spec-type
#                ngram-simple (no draft model).
#   D mtp      : target on 9070 XT + --spec-type
#                draft-mtp (self-draft via the 27B's
#                retained nextn head). Included ONLY
#                if the binary's own --help verifies
#                the draft-mtp spelling at runtime;
#                otherwise reported not-run + reason.
#
# Flag discipline: NOTHING about the speculative
# interface is assumed. At runtime the script runs
# --help on the chosen binary (llama-speculative if
# present, else llama-cli) and verifies the exact
# spelling of every flag it uses (model, draft model,
# device, draft device, spec-type + its values,
# prompt, n-predict). An arm whose flags cannot be
# verified fails CLOSED with a recorded reason --
# flags are never guessed silently.
#
# Device discipline: devices are enumerated with the
# binary's own --list-devices and matched BY NAME
# ("9070" / "5700"); indexes are never assumed. Each
# run's own output must also name the expected card
# (9070 for A/C/D, both cards for B) or that run's
# numbers are DISCARDED as untrusted.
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
    on the machine is ever touched."""
    try:
        p = subprocess.run([str(exe)] + args,
                           capture_output=True, text=True,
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
    rc, out = run_capture(exe, ["--help"], HELP_TIMEOUT,
                          cwd=BUILD)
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
                          HELP_TIMEOUT, cwd=BUILD)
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
    pats = [
        r"acceptance rate[^0-9]*([\d]+\.[\d]+)\s*%",
        r"draft acceptance[^0-9]*([\d]+\.[\d]+)\s*%",
        r"accept[^0-9]*([\d]+\.[\d]+)\s*%",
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

def run_one(exe, args, prompt_name, banner_needles):
    """Run a single (arm, prompt) generation. `args`
    is the full arg list (the caller built it with
    the help-verified prompt flag + prompt text).
    Returns a dict; numbers are only filled when the
    run is trusted (rc 0, tg parsed, banner names
    the expected card(s))."""
    RUN_COUNTER[0] += 1
    progress("runs", RUN_COUNTER[0], TOTAL_RUNS,
             prompt_name)
    res = {"prompt": prompt_name, "tg": None, "pp": None,
           "accept_pct": None, "status": "not-run"}
    rc, out = run_capture(exe, args, RUN_TIMEOUT,
                          cwd=BUILD)
    log_tail(out, 20)
    log("    run rc=%s" % rc)
    if rc is None:
        res["status"] = "timed out after %ds" % RUN_TIMEOUT
        return res
    if rc != 0:
        res["status"] = "exited rc=%s" % rc
        return res
    for needle in banner_needles:
        if needle not in out:
            res["status"] = ("DISCARDED: run output does "
                              "not name the %s card; "
                              "numbers not trusted" % needle)
            log("  run numbers discarded: banner check "
                "failed for %s" % needle)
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
            banner_needles):
    """args_for_prompt(pname, ptext) -> full arg list
    for one run (prompt flag + text included)."""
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
                    pname, banner_needles)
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
        res["status"] = "ok"
    else:
        res["status"] = ("incomplete: %d/%d runs ok"
                         % (len(oks), len(PROMPTS)))
    return res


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

    # ---- binary + help verification ----
    exe = None
    help_text = ""
    for cand in (SPEC_EXE, CLI_EXE):
        if cand.is_file():
            h = fetch_help(cand)
            if h:
                exe, help_text = cand, h
                break
        else:
            log("  binary missing: %s" % cand)
    if exe is None:
        log("ABORT (clean negative): neither "
            "llama-speculative nor llama-cli in %s, "
            "or --help produced nothing." % BUILD)
        log("=== SPEC BENCH DONE (no binary) ===")
        return 0
    log("  binary: %s" % exe)
    progress("setup", 2, 4, "help")

    f_model = pick_flag(help_text, ["-m", "--model"],
                        "target model")
    f_prompt = pick_flag(help_text, ["-p", "--prompt"],
                         "prompt")
    f_n = pick_flag(help_text,
                    ["-n", "--n-predict", "--predict"],
                    "n-predict")
    f_dev = pick_flag(help_text, ["-dev", "--device"],
                      "target device")
    f_ngl = pick_flag(help_text,
                      ["-ngl", "--gpu-layers",
                       "--n-gpu-layers"],
                      "gpu layers")
    f_ctx = pick_flag(help_text, ["-c", "--ctx-size"],
                      "context size")
    f_sm = pick_flag(help_text, ["-sm", "--split-mode"],
                     "split mode")
    f_md = pick_flag(help_text,
                     ["-md", "--model-draft"],
                     "draft model")
    f_devd = pick_flag(
        help_text,
        ["--device-draft", "-devd", "--draft-device",
         "--spec-draft-device", "--spec-device-draft"],
        "draft device")
    f_spec = pick_flag(help_text, ["--spec-type"],
                       "spec type")
    has_ngram = flag_in_help(help_text, "ngram-simple")
    has_mtp = flag_in_help(help_text, "draft-mtp")
    has_draft_simple = flag_in_help(help_text,
                                    "draft-simple")
    log("  spec values in help: ngram-simple=%s "
        "draft-mtp=%s draft-simple=%s"
        % (has_ngram, has_mtp, has_draft_simple))
    core_missing = [n for (n, v) in
                    (("model", f_model),
                     ("prompt", f_prompt),
                     ("n-predict", f_n),
                     ("device", f_dev)) if v is None]
    if core_missing:
        log("ABORT (clean negative): core flags could "
            "not be verified from --help: %s. No arm "
            "can run without guessing; bench not run."
            % (", ".join(core_missing),))
        log("=== SPEC BENCH DONE (flags unverified) ===")
        return 0
    progress("setup", 3, 4, "flags")

    # ---- device verification by name ----
    devs = list_devices(exe)
    dev_9070, name_9070 = find_device(devs, "9070")
    dev_5700, name_5700 = find_device(devs, "5700")
    log("  9070 XT device: %s (%s)" % (dev_9070, name_9070))
    log("  5700 XT device: %s (%s)" % (dev_5700, name_5700))
    if dev_9070 is None:
        log("ABORT (clean negative): 9070 XT not found "
            "in the binary's device list %s -- refusing "
            "to benchmark an unverified card." % (devs,))
        log("=== SPEC BENCH DONE (no 9070) ===")
        return 0
    progress("setup", 4, 4, "devices")

    # ---- shared arg builder ----
    def common_args():
        args = [f_model, str(target),
                f_n, str(N_PREDICT)]
        if f_ctx:
            args += [f_ctx, str(CTX)]
        if f_ngl:
            args += [f_ngl, "99"]
        args += [f_dev, dev_9070]
        if f_sm:
            args += [f_sm, "none"]
        return args

    def with_prompt(args):
        def build(_pname, ptext):
            return args + [f_prompt, ptext]
        return build

    results = []

    # ---- ARM A: baseline, target alone ----
    results.append(run_arm(
        "A", "target alone on 9070 XT", exe,
        with_prompt(common_args()), ["9070"]))

    # ---- ARM B: cross-card draft ----
    res_b = {"arm": "B", "label": "target 9070 XT + "
             "draft 5700 XT", "runs": [], "tg_mean": None,
             "accept_mean": None, "status": "not-run"}
    if not draft_exists:
        res_b["status"] = ("not-run: draft model file "
                           "missing: %s" % DRAFT_MODEL)
        log("=== ARM B skipped: %s" % res_b["status"])
    elif f_md is None:
        res_b["status"] = ("not-run: draft-model flag "
                           "could not be verified from "
                           "--help (tried -md/--model-draft)")
        log("=== ARM B skipped: %s" % res_b["status"])
    elif dev_5700 is None:
        res_b["status"] = ("not-run: 5700 XT not found "
                           "in device list %s -- draft "
                           "placement unverifiable" % (devs,))
        log("=== ARM B skipped: %s" % res_b["status"])
    elif f_devd is None:
        res_b["status"] = ("not-run: no draft-device "
                           "flag verified in --help; "
                           "cannot pin the draft to the "
                           "5700 XT, refusing to guess")
        log("=== ARM B skipped: %s" % res_b["status"])
    else:
        args_b = common_args() + [f_md, str(DRAFT_MODEL),
                                  f_devd, dev_5700]
        b_ready = False
        if exe == SPEC_EXE:
            # Purpose-built speculative binary: the
            # verified draft-model flag IS the mode.
            b_ready = True
        elif f_spec and has_draft_simple:
            args_b += [f_spec, "draft-simple"]
            log("  arm B: llama-cli + --spec-type "
                "draft-simple (verified in help)")
            b_ready = True
        elif f_spec and not has_draft_simple:
            res_b["status"] = ("not-run: llama-cli build "
                               "has --spec-type but no "
                               "draft-simple value in "
                               "help, and llama-speculative "
                               "is absent; external-draft "
                               "mode unverifiable")
            log("=== ARM B skipped: %s" % res_b["status"])
        else:
            # No --spec-type in this build at all:
            # whether -md alone enables speculative
            # decoding cannot be verified from help,
            # and acceptance stats are not guaranteed
            # to prove it ran -- fail arm B closed
            # rather than assume the classic branch.
            res_b["status"] = ("not-run: speculative "
                               "mode unverifiable "
                               "— no --spec-type "
                               "in help")
            log("=== ARM B skipped: %s" % res_b["status"])
        if b_ready:
            res_b = run_arm("B", res_b["label"], exe,
                            with_prompt(args_b),
                            ["9070", "5700"])
    results.append(res_b)

    # ---- ARM C: ngram-simple baseline ----
    res_c = {"arm": "C", "label": "target 9070 XT + "
             "ngram-simple", "runs": [], "tg_mean": None,
             "accept_mean": None, "status": "not-run"}
    if f_spec is None or not has_ngram:
        res_c["status"] = ("not-run: --spec-type / "
                           "ngram-simple not verified "
                           "in this binary's --help")
        log("=== ARM C skipped: %s" % res_c["status"])
    else:
        args_c = common_args() + [f_spec, "ngram-simple"]
        res_c = run_arm("C", res_c["label"], exe,
                        with_prompt(args_c), ["9070"])
    results.append(res_c)

    # ---- ARM D: MTP self-draft ----
    res_d = {"arm": "D", "label": "target 9070 XT + "
             "draft-mtp (self-draft)", "runs": [],
             "tg_mean": None, "accept_mean": None,
             "status": "not-run"}
    if f_spec is None or not has_mtp:
        res_d["status"] = ("not-run: draft-mtp not "
                           "verified in this binary's "
                           "--help (flag spelling "
                           "unconfirmed at runtime)")
        log("=== ARM D skipped: %s" % res_d["status"])
    else:
        args_d = common_args() + [f_spec, "draft-mtp"]
        res_d = run_arm("D", res_d["label"], exe,
                        with_prompt(args_d), ["9070"])
    results.append(res_d)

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
            if r["status"] == "ok" and r["tg_mean"]:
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
               "binary": str(exe),
               "devices": {"9070": [dev_9070, name_9070],
                           "5700": [dev_5700, name_5700]},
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
