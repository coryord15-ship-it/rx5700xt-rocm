# mtp-ourbin-bench.py
#
# Joe Link job: MTP SIDECAR BENCH ON OUR OWN BINARIES
# for the RX 5700 XT rolling queue, item 10b.
#
# Why this item exists: items 3b/3c are BLOCKED
# because the lemonade-b1392 llama-speculative
# access-violates (rc=3221225477) while initializing
# an MTP draft. Item 10 built and verified OUR OWN
# from-source ROCm llama.cpp binaries at
#   D:\YourProject\llama-cpp-build\
#     build-rocm-hip-fwd1\bin
# (llama-cli.exe, llama-speculative.exe,
# llama-server.exe, llama-bench.exe; archs
# gfx1201;gfx1010; --list-devices there reported
# ROCm0=RX 5700 XT, ROCm1=RX 9070 XT, ROCm2=iGPU).
# Item 10's verify also recorded in OUR
# llama-speculative --help: --spec-type with the
# value draft-mtp, --model-draft / -md, -dev and
# --device-draft. This bench re-tests the MTP
# sidecar question on THOSE binaries only -- no
# lemonade binary and no Vulkan discovery is used
# anywhere in this script.
#
# Arms (each: the same 3 fixed prompts x 128 tokens
# as speculative-bench.py, copied verbatim):
#   A baseline : OUR llama-cli, target Qwen3.8-27B
#                IQ4_XS alone on the 9070 XT, pinned
#                BY NAME. Also compared against item
#                2's established 38.09 tok/s.
#   B mtp-9070 : OUR llama-speculative, target +
#                MTP sidecar BOTH on the 9070 XT,
#                --spec-type draft-mtp passed ONLY
#                if both the flag and the draft-mtp
#                value verify in OUR binary's own
#                --help at runtime.
#   C mtp-xcard: same as B, but the draft device is
#                pinned to the 5700 XT BY NAME via
#                the --help-verified draft-device
#                flag. This is the headline test:
#                does OUR gfx1010 build launch an
#                MTP draft where lemonade's ROCm
#                build crashed? If the draft-device
#                flag or its value cannot be verified
#                in --help, arm C is not-run with the
#                reason recorded -- never guessed.
#
# ROCm SDK environment (item 10 lesson): our
# binaries need the ROCm SDK environment to launch
# at all -- item 10 attempt 12 hung without it.
# This script replicates item 10's
# build_verify_env() approach (see
# llama-cpp-build-rocm.py): it discovers the
# venv-rocm10 site-packages on the PC, constructs
# a PATH prepend of (build bin dir, each SDK
# root's bin and lib/llvm/bin, and the bin and
# lib/llvm/bin of every sibling _rocm_sdk_* tree),
# sets HIP_PATH / ROCM_PATH to the primary SDK
# root (the _rocm_sdk_devel tree when present),
# records the exact env used in the output, and
# passes that env to EVERY child it spawns. If the
# env cannot be constructed (no SDK tree found),
# the bench fails CLOSED with the reason recorded:
# no binary is launched in a bare environment.
#
# Sidecar (stage 1): the official
# mtp-Qwen3.8-27B-Q4_0.gguf (1,369,590,656 bytes)
# was downloaded and verified in item 3b into the
# LM Studio Qwen3.8-27B-GGUF folder. It is reused
# ONLY if present AND it re-verifies under the
# current verify_sidecar (18-tensor full-draft set,
# vocab 248320, arch qwen35, data-bounds check).
# If absent or unverifiable, a bounded re-download
# runs (expected size from HF repo metadata FIRST,
# .part temp file, exact-size match, a verified
# file is never overwritten); if that fails, the
# carve fallback from mtp-sidecar-bench.py runs.
# A sidecar is never faked; stage 1 failure makes
# arms B/C not-run with the reason (arm A, which
# needs no sidecar, still runs).
#
# Flag discipline: every flag spelling for every
# binary is verified at runtime from THAT binary's
# own --help with token-boundary matching
# (pick_flag); an arm whose core flags cannot be
# verified fails closed to not-run with the reason.
# Devices are enumerated with each binary's own
# --list-devices and matched BY NAME; indexes are
# never assumed. Per-run device evidence follows
# check_device_evidence (banner, contradiction
# discard, or verified by-name pinning on the real
# command line).
#
# Acceptance gate: a speculative speedup (arms B/C,
# the SPECULATIVE_ARMS set) may be claimed ONLY
# when every run is ok AND every ok run carries a
# non-None acceptance stat (fail-closed
# parse_perf / parse_acceptance: label-bound lines
# only). tg alone proves nothing about whether the
# MTP draft engaged.
#
# House rules: PROGRESS lines throughout; the LM
# Studio gate is the fixed read-only gate (clear
# ONLY on a well-formed 200 listing no loaded model
# OR a definitive connection-refused on
# 127.0.0.1:1298; indeterminate aborts; nothing is
# ever unloaded or killed); no process killing
# (only children this script spawns are waited on,
# via subprocess.run timeouts); argv-form
# subprocess only; stdin DEVNULL for every child;
# per-run timeout 420 s; soft overall deadline
# 6000 s (Joe Link agent hard cap is 7200 s),
# re-checked in every loop; no writes outside this
# job's log and the sidecar deliverable folder (the
# LM Studio Qwen3.8-27B-GGUF folder); stdlib only;
# ASCII only.
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ---------------- paths / constants ----------------

BUILD_OURS = Path(
    r"D:\YourProject\llama-cpp-build"
    r"\build-rocm-hip-fwd1\bin")
CLI_EXE = BUILD_OURS / "llama-cli.exe"
SPEC_EXE = BUILD_OURS / "llama-speculative.exe"
SERVER_EXE = BUILD_OURS / "llama-server.exe"
BENCH_EXE = BUILD_OURS / "llama-bench.exe"
OUR_BINARIES = (CLI_EXE, SPEC_EXE, SERVER_EXE,
                BENCH_EXE)

TARGET_PREFERRED = Path(
    r"C:\Users\coryo\.cache\huggingface\hub"
    r"\models--unsloth--Qwen3.8-27B-GGUF\snapshots"
    r"\4ca720788d1e01f1bff70c033e0d0028fd02e502"
    r"\Qwen3.8-27B-UD-IQ4_XS.gguf")
TARGET_FALLBACK = Path(
    r"C:\Users\coryo\.lmstudio\models\unsloth"
    r"\Qwen3.8-27B-GGUF\Qwen3.8-27B-UD-Q4_K_M.gguf")

EXPECTED_VOCAB = 248320
EXPECTED_ARCH = "qwen35"
BASELINE_TG_ITEM2 = 38.09  # item 2: target alone, 9070 XT

HF_REPO = "unsloth/Qwen3.8-27B-GGUF"
HF_SIDECAR_PATH = "MTP/mtp-Qwen3.8-27B-Q4_0.gguf"
HF_API_TREE = ("https://huggingface.co/api/models/"
               + HF_REPO + "/tree/main/MTP")
HF_API_REPO = ("https://huggingface.co/api/models/"
               + HF_REPO)
HF_DOWNLOAD_URL = ("https://huggingface.co/" + HF_REPO
                   + "/resolve/main/" + HF_SIDECAR_PATH)
SIDECAR_NAME = "mtp-Qwen3.8-27B-Q4_0.gguf"
# Exact size of the official sidecar as downloaded
# and verified in item 3b. Used to recognize the
# item-3b file and as the bounded fallback cap if
# HF metadata is unreachable (never unbounded).
EXPECTED_SIDECAR_SIZE = 1369590656
CARVED_NAME = "mtp-Qwen3.8-27B-carved.gguf"
NEXTN_PREFIX = "blk.64.nextn."
# The official MTP sidecar is a FULL draft model
# (proven in item 3b): token_embd, output,
# output_norm, the full blk.64.* layer, PLUS the 4
# nextn tensors. All 18 are required.
REQUIRED_SIDECAR_TENSORS = (
    "token_embd.weight",
    "output.weight",
    "output_norm.weight",
    "blk.64.attn_norm.weight",
    "blk.64.attn_q.weight",
    "blk.64.attn_q_norm.weight",
    "blk.64.attn_k.weight",
    "blk.64.attn_k_norm.weight",
    "blk.64.attn_v.weight",
    "blk.64.attn_output.weight",
    "blk.64.post_attention_norm.weight",
    "blk.64.ffn_gate.weight",
    "blk.64.ffn_up.weight",
    "blk.64.ffn_down.weight",
    "blk.64.nextn.eh_proj.weight",
    "blk.64.nextn.enorm.weight",
    "blk.64.nextn.hnorm.weight",
    "blk.64.nextn.shared_head_norm.weight",
)
REQUIRED_SIDECAR_SET = frozenset(REQUIRED_SIDECAR_TENSORS)
NEXTN_TENSORS = tuple(
    n for n in REQUIRED_SIDECAR_TENSORS if ".nextn." in n)


def select_sidecar_tensors(src_info):
    """(selected, missing): the source tensors of
    the required full-draft set, in required order,
    plus the required names the source lacks."""
    by_name = {}
    for t in src_info["tensors"]:
        by_name.setdefault(t["name"], t)
    selected = [by_name[n]
                for n in REQUIRED_SIDECAR_TENSORS
                if n in by_name]
    missing = [n for n in REQUIRED_SIDECAR_TENSORS
               if n not in by_name]
    return selected, missing


LM_BASE = "http://127.0.0.1:1298"
N_PREDICT = 128
CTX = 4096
RUN_TIMEOUT = 420
HELP_TIMEOUT = 60
NET_TIMEOUT = 60
TOOL_TIMEOUT_S = 60
DOWNLOAD_CHUNK = 1024 * 1024
VERBOSITY_CANDIDATES = ["--verbose", "-v"]
NONINTERACTIVE_CANDIDATES = [
    "--no-conversation", "-no-cnv",
    "--single-turn", "-st", "--no-cnv"]
KNOWN_CARD_NEEDLES = ("9070", "5700")
SOFT_DEADLINE_S = 6000
GPU_STATE_BUDGET_S = 120
GPU_STATE_CMD_TIMEOUT_S = 60
START = time.time()

# Candidate venvs whose site-packages may carry the
# ROCm SDK trees (same list item 10 used; the
# venv-rocm10 tree is the one the build used).
SDK_BASE = Path(
    r"D:\YourProject\gpu-driver-research\windows")
CANDIDATE_VENVS = [
    SDK_BASE / "venv-rocm10",
    SDK_BASE / "gfx1010-test" / "venv-gfx1010",
    SDK_BASE / "igpu-test" / "venv-igpu",
]
# Sibling SDK trees of one site-packages parent, in
# item 10's POST_INIT_SDK_TREES order.
SDK_TREES = ["_rocm_sdk_devel", "_rocm_sdk_libraries",
             "_rocm_sdk_libraries_custom",
             "_rocm_sdk_core"]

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

TOTAL_RUNS = 3 * len(PROMPTS)  # arms A, B, C
RUN_COUNTER = [0]

# Arms that use speculative decoding. A speedup may
# only be claimed for these when the acceptance
# gate passes. Arm A (baseline) is NOT in this set.
SPECULATIVE_ARMS = frozenset(["B", "C"])

# The verify env, built once in main() before any
# binary is launched and passed to every child.
VERIFY_ENV = [None]
VERIFY_ENV_INFO = [None]


def log(msg):
    print(msg, flush=True)


def progress(label, done, total, value):
    print("PROGRESS label=%s done=%d total=%d value=%s"
          % (label, done, total, value), flush=True)


def elapsed():
    return time.time() - START


def deadline_hit():
    return elapsed() > SOFT_DEADLINE_S


def file_size_or_none(path):
    try:
        return os.path.getsize(path)
    except Exception:
        return None


# ---------------- LM Studio gate ----------------

def lm_loaded_models():
    """Fail-closed LM Studio gate check. Returns
    (status, detail): "loaded" (detail = loaded ids),
    "clear" (a well-formed 200 listing no loaded
    model, OR a definitive connection-refused on
    127.0.0.1:1298 -- LM Studio serves its API from
    that exact loopback port, so a refusal means no
    process is listening there and no model can be
    loaded), or "indeterminate" (anything else; the
    caller MUST abort)."""
    import errno
    import socket
    import urllib.error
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


# ---------------- subprocess helper ----------------

def run_capture(exe, args, timeout_s, cwd=None,
                env=None):
    """Run one child this script spawned and capture
    combined output. subprocess.run's timeout kills
    only that child -- nothing else is ever touched.
    stdin is DEVNULL for every child. `env`, when
    given, is the full environment for the child
    (the ROCm SDK verify env for our binaries)."""
    try:
        p = subprocess.run([str(exe)] + args,
                           capture_output=True, text=True,
                           stdin=subprocess.DEVNULL,
                           timeout=timeout_s,
                           cwd=str(cwd) if cwd else None,
                           env=env)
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


def run_our(exe, args, timeout_s):
    """run_capture for one of OUR binaries: always
    under the constructed ROCm SDK verify env, cwd
    = the binary's own bin dir (sibling DLLs)."""
    return run_capture(exe, args, timeout_s,
                       cwd=exe.parent,
                       env=VERIFY_ENV[0])


def log_tail(out, n=30):
    for line in out.strip().splitlines()[-n:]:
        log("    %s" % line.rstrip())


# ---------------- help / flag verification ----------------

def flag_in_help(help_text, spelling):
    """True if `spelling` appears as a standalone
    token (token-boundary match), so e.g. '-m' does
    not match inside '--model'. Also used to verify
    a flag VALUE (e.g. 'draft-mtp') in --help."""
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
    rc, out = run_our(exe, ["--help"], HELP_TIMEOUT)
    log("--- %s --help rc=%s (%d chars)"
        % (exe.name, rc, len(out)))
    if rc is None:
        log("  %s --help failed/timed out; treating "
            "as no help text" % exe.name)
        return ""
    return out


# ---------------- device enumeration ----------------

def list_devices(exe):
    """Parse the binary's --list-devices into
    {device_id_token: name}. Lines look like
    'ROCm0: AMD Radeon RX 9070 XT (16304 MiB)'."""
    rc, out = run_our(exe, ["--list-devices"],
                      HELP_TIMEOUT)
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


# ---------------- ROCm SDK verify env ----------------
# Replication of item 10's build_verify_env()
# (llama-cpp-build-rocm.py): item 10's stage 2 had a
# recorded build result to extract SDK roots from;
# this bench has no build result, so the roots are
# DISCOVERED from the venv-rocm10 paths on the PC:
# every candidate venv's Lib\site-packages is scanned
# for _rocm_sdk_* trees, and each tree found is an
# SDK root candidate (the _rocm_sdk_devel tree is the
# primary root -- it is the ROCM_PATH of a pip SDK
# install). The PATH prepend then follows item 10
# exactly: build bin dir first, then each root's bin
# and lib/llvm/bin, then the bin and lib/llvm/bin of
# every sibling _rocm_sdk_* tree beside each root
# (runtime DLLs ship split across the core /
# libraries / devel trees of one site-packages
# parent). HIP_PATH / ROCM_PATH are set to the
# primary root. Every candidate is recorded with its
# presence; only present dirs are prepended.

def discover_site_packages():
    """Ordered site-packages dirs to scan for SDK
    trees: the candidate venvs first, then a bounded
    glob for any other venv-rocm10 under the SDK
    base and the llama-cpp-build tree."""
    found = []
    seen = set()

    def _add(sp):
        try:
            key = str(sp).lower()
        except Exception:
            return
        if key in seen:
            return
        seen.add(key)
        found.append(Path(sp))

    for v in CANDIDATE_VENVS:
        _add(v / "Lib" / "site-packages")
    for root in (SDK_BASE, Path(r"D:\YourProject")):
        if not root.is_dir():
            continue
        try:
            hits = list(root.glob("venv-rocm10")) \
                + list(root.glob("*/venv-rocm10"))
        except Exception as e:
            log("  venv glob in %s failed: %r" % (root, e))
            continue
        for h in hits:
            _add(h / "Lib" / "site-packages")
    return found


def discover_sdk_roots():
    """(roots, site_packages_scanned): every
    _rocm_sdk_* tree found in the discovered
    site-packages, _rocm_sdk_devel first within each
    site-packages, de-duplicated, in scan order."""
    roots = []
    seen = set()
    scanned = []
    for sp in discover_site_packages():
        scanned.append(str(sp))
        if not sp.is_dir():
            continue
        trees = []
        for name in SDK_TREES:
            if (sp / name).is_dir():
                trees.append(sp / name)
        try:
            for child in sorted(sp.iterdir()):
                if child.is_dir() \
                        and child.name.startswith(
                            "_rocm_sdk") \
                        and child not in trees:
                    trees.append(child)
        except Exception as e:
            log("  site-packages scan of %s failed: %r"
                % (sp, e))
        for t in trees:
            key = str(t).lower()
            if key not in seen:
                seen.add(key)
                roots.append(str(t))
    return roots, scanned


def build_verify_env(bin_dir):
    """Construct the ROCm SDK environment our
    binaries launch under, following item 10's
    build_verify_env. Returns (env_or_None, info).
    env is None -- fail closed -- when no SDK root
    could be discovered: launching in a bare env is
    exactly what hung item 10 attempt 12."""
    info = {"candidates": [], "path_prepend": [],
            "sdk_roots": [], "site_packages": [],
            "hip_path_set": None, "rocm_path_set": None,
            "ok": False, "reason": None}
    roots, scanned = discover_sdk_roots()
    info["sdk_roots"] = roots
    info["site_packages"] = scanned
    log("  SDK discovery: site-packages scanned: %s"
        % (scanned,))
    log("  SDK discovery: roots found: %s" % (roots,))
    if not roots:
        info["reason"] = (
            "no _rocm_sdk_* tree found in any "
            "discovered venv-rocm10 site-packages "
            "(scanned: %s); the ROCm SDK env cannot "
            "be constructed and our binaries cannot "
            "launch without it (item 10 attempt 12)"
            % (scanned,))
        log("  verify env FAILED: %s" % info["reason"])
        return None, info
    # Primary root: the _rocm_sdk_devel tree when one
    # was discovered (item 10's ROCM_PATH), else the
    # first root found.
    primary = roots[0]
    for r in roots:
        if Path(r).name == "_rocm_sdk_devel":
            primary = r
            break
    ordered = [primary] + [r for r in roots
                           if r != primary]
    candidates = []
    seen = set()

    def _add(path, origin):
        if path is None:
            return
        text = str(path)
        key = text.lower()
        if key in seen:
            return
        seen.add(key)
        candidates.append((text, origin))

    _add(bin_dir, "build-bin-dir")
    for root in ordered:
        rpath = Path(root)
        _add(rpath / "bin", "sdk-root-bin")
        _add(rpath / "lib" / "llvm" / "bin",
             "sdk-root-llvm-bin")
        for tree in SDK_TREES:
            sibling = rpath.parent / tree
            _add(sibling / "bin",
                 "sdk-sibling-bin:" + tree)
            _add(sibling / "lib" / "llvm" / "bin",
                 "sdk-sibling-llvm-bin:" + tree)
    prepend = []
    for text, origin in candidates:
        present = Path(text).is_dir()
        info["candidates"].append(
            {"dir": text, "origin": origin,
             "present": bool(present)})
        if present:
            prepend.append(text)
    info["path_prepend"] = prepend
    env = dict(os.environ)
    old_path = env.get("PATH", "")
    env["PATH"] = ";".join(
        prepend + ([old_path] if old_path else []))
    info["hip_path_set"] = primary
    info["rocm_path_set"] = primary
    env["HIP_PATH"] = primary
    env["ROCM_PATH"] = primary
    info["ok"] = True
    log("  verify env PATH prepend (%d of %d "
        "candidates present): %s"
        % (len(prepend), len(candidates), prepend))
    log("  verify env HIP_PATH/ROCM_PATH set to: %s"
        % primary)
    return env, info


# ---------------- environment header ----------------

def registry_display_adapters():
    adapters = []
    try:
        import winreg
    except Exception as e:
        log("  registry adapters: winreg unavailable: "
            "%r" % (e,))
        return adapters
    try:
        base = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\Class"
            r"\{4d36e968-e325-11ce-bfc1-08002be10318}")
    except Exception as e:
        log("  registry adapters: class key "
            "unavailable: %r" % (e,))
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
    rc, out = run_capture(
        "powershell", ["-NoProfile", "-Command", ps],
        TOOL_TIMEOUT_S)
    body = (out or "").strip()
    if rc is None or not body or body.startswith("ERROR"):
        return [], ("unavailable (rc=%s): %s"
                    % (rc, body[:200] if body
                       else "no output"))
    return [ln.rstrip() for ln in body.splitlines()
            if ln.strip()], "ok"


def torch_probe_for(python_exe, label):
    """Bounded torch/ROCm version probe for one
    interpreter; absence of torch is recorded, never
    an error (the bench binaries do not use torch;
    this is documentation-standard header data)."""
    if python_exe is None \
            or not Path(python_exe).is_file():
        return {"label": label, "python": None,
                "torch": None, "hip": None,
                "detail": "interpreter not present"}
    rc, out = run_capture(
        python_exe,
        ["-c",
         "import torch; print(torch.__version__); "
         "print(getattr(torch.version, 'hip', None)); "
         "print(torch.cuda.is_available() "
         "if hasattr(torch, 'cuda') else 'n/a')"],
        TOOL_TIMEOUT_S)
    lines = [ln.strip() for ln in (out or "").splitlines()
             if ln.strip()]
    if rc == 0 and lines:
        return {"label": label, "python": str(python_exe),
                "torch": lines[0],
                "hip": lines[1] if len(lines) > 1 else None,
                "detail": "ok (rc=0)"}
    return {"label": label, "python": str(python_exe),
            "torch": None, "hip": None,
            "detail": ("unavailable (rc=%s): %s"
                       % (rc, (out or "").strip()[:200]))}


def print_env_header(adapters, target, sidecar_path):
    """Documentation-standard environment header:
    ROCm/torch versions where applicable, driver,
    venvs, GPU names, input file names AND sizes."""
    log("=== ENVIRONMENT ===")
    log("  os: %s" % platform.platform())
    try:
        log("  win32_ver: %s" % (platform.win32_ver(),))
    except Exception as e:
        log("  win32_ver: unavailable: %r" % (e,))
    log("  python (this script, stdlib only): %s (%s)"
        % (sys.version.split()[0], sys.executable))
    log("  script (input file): %s (%s bytes)"
        % (os.path.abspath(__file__),
           file_size_or_none(__file__)))
    log("  HIP_PATH env (agent, pre-construction): %s"
        % os.environ.get("HIP_PATH"))
    log("  ROCM_PATH env (agent, pre-construction): %s"
        % os.environ.get("ROCM_PATH"))
    hipcc_path = shutil.which("hipcc")
    log("  hipcc on PATH (agent env): %s" % hipcc_path)
    log("  our build dir: %s" % BUILD_OURS)
    for exe in OUR_BINARIES:
        log("  binary: %s (present=%s, %s bytes)"
            % (exe, exe.is_file(),
               file_size_or_none(exe)))
    log("  candidate venvs:")
    torch_probes = []
    for v in CANDIDATE_VENVS:
        py = v / "Scripts" / "python.exe"
        log("    venv: %s (present=%s)"
            % (v, v.is_dir()))
        probe = torch_probe_for(
            py if py.is_file() else None, str(v))
        torch_probes.append(probe)
        log("    torch probe [%s]: torch=%s hip=%s (%s)"
            % (probe["label"], probe["torch"],
               probe["hip"], probe["detail"]))
    if adapters:
        for a in adapters:
            log("  GPU (registry): %s | driver %s"
                % (a["name"], a["driver"]))
    else:
        log("  GPU (registry): no adapters read")
    cim_lines, cim_detail = driver_via_cim()
    if cim_lines:
        for ln in cim_lines:
            log("  driver (CIM): %s" % ln)
    else:
        log("  driver (CIM): %s" % cim_detail)
    log("  input target: %s (%s bytes)"
        % (target, file_size_or_none(target)))
    if sidecar_path is not None:
        log("  input sidecar: %s (%s bytes)"
            % (sidecar_path,
               file_size_or_none(sidecar_path)))
    else:
        log("  input sidecar: not obtained yet "
            "(stage 1 runs after the header)")
    try:
        usage = shutil.disk_usage("D:\\")
        log("  disk D:: %.1f GB free of %.1f GB"
            % (usage.free / 1e9, usage.total / 1e9))
    except Exception as e:
        log("  disk D:: unavailable: %r" % (e,))
    log("  CPU logical cores (os.cpu_count): %s"
        % os.cpu_count())
    return {"torch_probes": torch_probes,
            "cim_lines": cim_lines,
            "adapters": adapters}


# ---------------- GPU clock / power ----------------

def find_smi_exes():
    found = []
    for v in CANDIDATE_VENVS:
        for rel in (
                r"Lib\site-packages\_rocm_sdk_core"
                r"\bin\amdsmi.exe",
                r"Lib\site-packages\_rocm_sdk_core"
                r"\bin\rocm-smi.exe",
                r"Scripts\amdsmi.exe",
                r"Scripts\rocm-smi.exe"):
            p = v / rel
            if p.is_file():
                found.append(str(p))
    return found


def log_gpu_state(tag):
    """Attempt GPU clock/power at the given point;
    reported unavailable in-band when no tool exists
    (never faked). Aggregate-bounded like item 10."""
    log("--- GPU clock/power state (%s) ---" % tag)
    exes = find_smi_exes()
    if not exes:
        msg = ("unavailable: no amdsmi/rocm-smi "
               "executable found in the candidate "
               "venvs; clock + power state cannot be "
               "sampled on this run")
        log("  GPU clock/power: %s" % msg)
        return msg
    sample_start = time.time()
    for exe in exes:
        for sub in ("showclocks", "metric"):
            remaining = GPU_STATE_BUDGET_S - (
                time.time() - sample_start)
            if remaining < 1:
                log("  GPU clock/power: aggregate "
                    "budget %ds exhausted; remaining "
                    "samples skipped"
                    % GPU_STATE_BUDGET_S)
                return "partial (budget exhausted)"
            rc, out = run_capture(
                exe, [sub],
                int(min(GPU_STATE_CMD_TIMEOUT_S,
                        remaining)))
            body = (out or "").strip()
            log("  [%s %s rc=%s]" % (exe, sub, rc))
            if body:
                for ln in body.splitlines()[:40]:
                    log("    %s" % ln.rstrip())
    return "sampled"

# ---------------- GGUF parsing (stdlib only) ----------------
# GGUF layout: magic "GGUF", u32 version, u64 tensor
# count, u64 metadata kv count, then metadata KVs
# (string key, u32 value type, value), then tensor
# infos (string name, u32 n_dims, u64 dims[], u32
# ggml type, u64 offset relative to the aligned
# data section), padding to general.alignment
# (default 32), then tensor data.

GGUF_MAGIC = b"GGUF"
# metadata value types
T_UINT8, T_INT8, T_UINT16, T_INT16 = 0, 1, 2, 3
T_UINT32, T_INT32, T_FLOAT32, T_BOOL = 4, 5, 6, 7
T_STRING, T_ARRAY, T_UINT64, T_INT64, T_FLOAT64 = \
    8, 9, 10, 11, 12

_SCALAR_FMT = {
    T_UINT8: ("<B", 1), T_INT8: ("<b", 1),
    T_UINT16: ("<H", 2), T_INT16: ("<h", 2),
    T_UINT32: ("<I", 4), T_INT32: ("<i", 4),
    T_FLOAT32: ("<f", 4), T_BOOL: ("<B", 1),
    T_UINT64: ("<Q", 8), T_INT64: ("<q", 8),
    T_FLOAT64: ("<d", 8),
}

# ggml type -> (elements per block, bytes per block).
# Covers the types a Qwen GGUF's sidecar tensors can
# plausibly use (norms/projections are F32/F16 or a
# standard quant). An unknown type fails the carve
# closed rather than guessing a tensor size.
GGML_TYPES = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    15: (256, 292),  # Q8_K
    # Real ggml enum beyond Q8_K (ggml.h): 16 IQ2_XXS,
    # 17 IQ2_XS, 18 IQ3_XXS, 19 IQ1_S, 20 IQ4_NL,
    # 21 IQ3_S, 22 IQ2_S, 23 IQ4_XS, 24 I8, 25 I16,
    # 26 I32, 27 I64, 28 F64, 29 IQ3_M, 30 BF16.
    # Types whose block geometry is not listed here
    # (16-19, 21, 22, 29 and any other unlisted id)
    # are deliberately OMITTED so tensor_nbytes fails
    # closed on them rather than guessing a size.
    20: (32, 18),   # IQ4_NL
    23: (256, 136),  # IQ4_XS
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    30: (1, 2),     # BF16
}


class GGUFError(Exception):
    pass


def _read_exact(f, n):
    data = f.read(n)
    if len(data) != n:
        raise GGUFError("short read: wanted %d, got %d"
                        % (n, len(data)))
    return data


def _read_scalar(f, vtype):
    fmt, size = _SCALAR_FMT[vtype]
    return struct.unpack(fmt, _read_exact(f, size))[0]


def _read_string(f):
    n = struct.unpack("<Q", _read_exact(f, 8))[0]
    if n > 100000000:
        raise GGUFError("implausible string length %d" % n)
    return _read_exact(f, n).decode("utf-8", "replace")


def _read_value(f, vtype, depth=0):
    """Return (value, array_elem_type_or_None). For
    arrays, value is a list; strings decode to str."""
    if vtype == T_STRING:
        return _read_string(f), None
    if vtype == T_ARRAY:
        if depth > 4:
            raise GGUFError("array nesting too deep")
        etype = struct.unpack("<I", _read_exact(f, 4))[0]
        n = struct.unpack("<Q", _read_exact(f, 8))[0]
        if n > 100000000:
            raise GGUFError("implausible array length %d" % n)
        vals = []
        for _ in range(n):
            v, _ = _read_value(f, etype, depth + 1)
            vals.append(v)
        return vals, etype
    if vtype in _SCALAR_FMT:
        return _read_scalar(f, vtype), None
    raise GGUFError("unknown metadata value type %d"
                    % vtype)


def gguf_vocab(meta):
    """Vocab size from parsed metadata, or None.
    Prefers the tokenizer token list length (the
    authoritative count); falls back to any
    '<arch>.vocab_size' style integer key."""
    tokens = meta.get("tokenizer.ggml.tokens")
    if isinstance(tokens, list) and tokens:
        return len(tokens)
    for key in sorted(meta):
        if key.endswith("vocab_size"):
            val = meta[key]
            if isinstance(val, int) and val > 0:
                return val
    return None


def parse_gguf(path):
    """Parse a GGUF file's header, metadata and
    tensor infos (no tensor data is loaded). Returns
    a dict; raises GGUFError on any structural
    problem. Metadata values keep their types via a
    parallel 'meta_types' map: key -> (vtype,
    array_elem_type)."""
    info = {"path": str(path)}
    with open(path, "rb") as f:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise GGUFError("bad magic %r (not GGUF)"
                            % (magic,))
        info["magic_ok"] = True
        version = struct.unpack("<I", _read_exact(f, 4))[0]
        info["version"] = version
        if version not in (2, 3):
            raise GGUFError("unsupported GGUF version %d"
                            % version)
        tensor_count = struct.unpack(
            "<Q", _read_exact(f, 8))[0]
        kv_count = struct.unpack(
            "<Q", _read_exact(f, 8))[0]
        meta = {}
        meta_types = {}
        meta_order = []
        for _ in range(kv_count):
            key = _read_string(f)
            vtype = struct.unpack(
                "<I", _read_exact(f, 4))[0]
            val, etype = _read_value(f, vtype)
            meta[key] = val
            meta_types[key] = (vtype, etype)
            meta_order.append(key)
        tensors = []
        for _ in range(tensor_count):
            name = _read_string(f)
            n_dims = struct.unpack(
                "<I", _read_exact(f, 4))[0]
            if n_dims > 8:
                raise GGUFError("tensor %s: n_dims %d"
                                % (name, n_dims))
            dims = []
            for _ in range(n_dims):
                dims.append(struct.unpack(
                    "<Q", _read_exact(f, 8))[0])
            dtype = struct.unpack(
                "<I", _read_exact(f, 4))[0]
            offset = struct.unpack(
                "<Q", _read_exact(f, 8))[0]
            tensors.append({"name": name,
                            "dims": dims,
                            "type": dtype,
                            "offset": offset})
        header_end = f.tell()
    alignment = meta.get("general.alignment", 32)
    if not isinstance(alignment, int) or alignment <= 0:
        alignment = 32
    data_start = (header_end + alignment - 1) \
        // alignment * alignment
    info["tensor_count"] = tensor_count
    info["meta"] = meta
    info["meta_types"] = meta_types
    info["meta_order"] = meta_order
    info["tensors"] = tensors
    info["alignment"] = alignment
    info["data_start"] = data_start
    info["file_size"] = os.path.getsize(path)
    info["vocab"] = gguf_vocab(meta)
    return info


def tensor_nbytes(tensor):
    """Exact byte size of one tensor from its dims
    and ggml type. Raises GGUFError on an unknown
    type or a non-divisible element count."""
    dtype = tensor["type"]
    if dtype not in GGML_TYPES:
        raise GGUFError("tensor %s: unknown ggml type "
                        "%d; size cannot be computed"
                        % (tensor["name"], dtype))
    block_elems, block_bytes = GGML_TYPES[dtype]
    n = 1
    for d in tensor["dims"]:
        n *= d
    if n % block_elems != 0:
        raise GGUFError("tensor %s: %d elements not "
                        "divisible by block %d"
                        % (tensor["name"], n, block_elems))
    return n // block_elems * block_bytes


def verify_sidecar(path, expect_tensor_names=None):
    """Verify a candidate sidecar by parsing it.
    Returns (ok, detail). Requires: GGUF magic,
    vocab == EXPECTED_VOCAB, arch == EXPECTED_ARCH,
    at least one tensor, EVERY tensor of the
    official full-draft required set
    (REQUIRED_SIDECAR_TENSORS: token_embd, output,
    output_norm, the full blk.64.* layer and all 4
    nextn tensors), and -- when expect_tensor_names
    is given -- an exact name match with that set.
    Fails closed with the missing names if any
    required tensor is absent."""
    try:
        info = parse_gguf(path)
    except Exception as e:
        return False, "GGUF parse failed: %r" % (e,)
    if info["vocab"] != EXPECTED_VOCAB:
        return False, ("vocab %r != expected %d"
                       % (info["vocab"], EXPECTED_VOCAB))
    arch = info["meta"].get("general.architecture")
    if arch != EXPECTED_ARCH:
        return False, ("arch %r != expected %s"
                       % (arch, EXPECTED_ARCH))
    names = [t["name"] for t in info["tensors"]]
    if not names:
        return False, "sidecar contains no tensors"
    missing = [n for n in REQUIRED_SIDECAR_TENSORS
               if n not in names]
    if missing:
        return False, ("sidecar missing required "
                       "full-draft tensors: %s"
                       % (missing,))
    if expect_tensor_names is not None \
            and sorted(names) != sorted(expect_tensor_names):
        return False, ("tensor names %s != expected "
                       "sidecar tensor set %s"
                       % (sorted(names),
                          sorted(expect_tensor_names)))
    # Data-bounds check: every tensor's data must lie
    # entirely inside the file, so a mis-sized carve
    # (e.g. from a wrong ggml type size) can never
    # pass verification.
    for t in info["tensors"]:
        try:
            nbytes = tensor_nbytes(t)
        except GGUFError as e:
            return False, ("tensor size cannot be "
                           "verified: %s" % e)
        end = info["data_start"] + t["offset"] + nbytes
        if end > info["file_size"]:
            return False, ("tensor %s data out of "
                           "bounds: data_start %d + "
                           "offset %d + size %d = %d > "
                           "file size %d"
                           % (t["name"],
                              info["data_start"],
                              t["offset"], nbytes, end,
                              info["file_size"]))
    return True, ("verified: %d tensors (full-draft "
                  "set incl. all %d nextn), vocab "
                  "%d, arch %s"
                  % (len(names), len(NEXTN_TENSORS),
                     info["vocab"], arch))


# ---------------- GGUF writing (carve) ----------------

def _write_string(f, s):
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def _write_value(f, vtype, etype, val):
    if vtype == T_STRING:
        _write_string(f, val)
        return
    if vtype == T_ARRAY:
        f.write(struct.pack("<I", etype))
        f.write(struct.pack("<Q", len(val)))
        for item in val:
            _write_value(f, etype, None, item)
        return
    fmt, _size = _SCALAR_FMT[vtype]
    if vtype == T_BOOL:
        val = 1 if val else 0
    f.write(struct.pack(fmt, val))


def carve_sidecar(src_path, src_info, dst_path):
    """Write a standalone GGUF at dst_path holding
    the source's full-draft sidecar tensor set
    (REQUIRED_SIDECAR_TENSORS: token_embd, output,
    output_norm, all blk.64.* including nextn.* --
    the same set the official sidecar carries, so a
    carved file mirrors it and is loadable as a
    draft model) plus a full copy of the source
    metadata (arch, tokenizer, vocab and
    qwen35.nextn_predict_layers included -- the keys
    llama.cpp's draft-mtp path reads). The result is
    verified with verify_sidecar. Returns
    (ok, detail). Never overwrites an existing
    dst_path."""
    if dst_path.exists():
        return False, ("carve target already exists "
                       "(never overwritten): %s"
                       % dst_path)
    selected, missing = select_sidecar_tensors(src_info)
    if missing:
        return False, ("source GGUF is missing "
                       "required sidecar tensors, "
                       "cannot carve a loadable "
                       "full-draft sidecar: %s"
                       % (missing,))
    log("  carve: %d sidecar tensors: %s"
        % (len(selected),
           [t["name"] for t in selected]))
    try:
        sizes = [tensor_nbytes(t) for t in selected]
    except GGUFError as e:
        return False, "carve aborted: %s" % e
    alignment = src_info["alignment"]
    # Offsets: each tensor starts aligned, in order.
    offsets = []
    cur = 0
    for size in sizes:
        offsets.append(cur)
        cur += size
        cur = (cur + alignment - 1) // alignment \
            * alignment
    tmp_path = dst_path.with_name(dst_path.name + ".tmp")
    try:
        with open(src_path, "rb") as src, \
                open(tmp_path, "wb") as out:
            out.write(GGUF_MAGIC)
            out.write(struct.pack(
                "<I", src_info["version"]))
            out.write(struct.pack("<Q", len(selected)))
            out.write(struct.pack(
                "<Q", len(src_info["meta_order"])))
            for key in src_info["meta_order"]:
                vtype, etype = \
                    src_info["meta_types"][key]
                _write_string(out, key)
                out.write(struct.pack("<I", vtype))
                _write_value(out, vtype, etype,
                             src_info["meta"][key])
            for t, off in zip(selected, offsets):
                _write_string(out, t["name"])
                out.write(struct.pack(
                    "<I", len(t["dims"])))
                for d in t["dims"]:
                    out.write(struct.pack("<Q", d))
                out.write(struct.pack("<I", t["type"]))
                out.write(struct.pack("<Q", off))
            pad = (alignment - out.tell() % alignment) \
                % alignment
            out.write(b"\x00" * pad)
            # Data section begins right after the
            # padding just written; tensor offsets are
            # relative to it.
            data_begin = out.tell()
            for t, off, size in zip(selected, offsets,
                                    sizes):
                target_pos = data_begin + off
                if target_pos > out.tell():
                    out.write(b"\x00"
                              * (target_pos - out.tell()))
                src.seek(src_info["data_start"]
                         + t["offset"])
                remaining = size
                while remaining > 0:
                    if deadline_hit():
                        raise GGUFError(
                            "soft deadline reached "
                            "during carve")
                    chunk = src.read(
                        min(DOWNLOAD_CHUNK, remaining))
                    if not chunk:
                        raise GGUFError(
                            "short tensor data for %s"
                            % t["name"])
                    out.write(chunk)
                    remaining -= len(chunk)
        # Re-check immediately before the replace:
        # the destination must still not exist (the
        # entry check alone leaves a race window in
        # which another file could appear there).
        if dst_path.exists():
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except Exception:
                pass
            return False, ("carve target appeared "
                           "before replace (never "
                           "overwritten): %s" % dst_path)
        os.replace(str(tmp_path), str(dst_path))
    except Exception as e:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:
            pass
        return False, "carve write failed: %r" % (e,)
    ok, detail = verify_sidecar(
        dst_path,
        expect_tensor_names=[t["name"] for t in selected])
    if not ok:
        # The placed file failed verification: remove
        # it so an unverified file never sits at the
        # final path or blocks future runs.
        try:
            if dst_path.exists():
                dst_path.unlink()
        except Exception:
            pass
        return False, ("carved sidecar failed "
                       "verification (placed file "
                       "removed): %s" % detail)
    return True, ("carved + verified: %s (%s)"
                  % (dst_path, detail))



# ---------------- stage 1: sidecar ----------------

def hf_expected_size():
    """Expected byte size of the sidecar from HF
    repo metadata, or None. Tries the MTP tree
    listing first (per-file sizes), then the repo
    sibling list. Same as mtp-sidecar-bench.py."""
    try:
        req = urllib.request.Request(
            HF_API_TREE,
            headers={"Accept": "application/json"})
        with urllib.request.urlopen(
                req, timeout=NET_TIMEOUT) as r:
            entries = json.loads(
                r.read().decode("utf-8"))
        for e in entries:
            if e.get("path") == HF_SIDECAR_PATH:
                size = e.get("size")
                if size is None and isinstance(
                        e.get("lfs"), dict):
                    size = e["lfs"].get("size")
                if isinstance(size, int) and size > 0:
                    return size
        log("  HF tree metadata: sidecar entry/size "
            "not found; trying repo metadata")
    except Exception as e:
        log("  HF tree metadata failed: %r" % (e,))
    try:
        req = urllib.request.Request(
            HF_API_REPO,
            headers={"Accept": "application/json"})
        with urllib.request.urlopen(
                req, timeout=NET_TIMEOUT) as r:
            data = json.loads(r.read().decode("utf-8"))
        for s in data.get("siblings", []):
            if s.get("rfilename") == HF_SIDECAR_PATH:
                size = s.get("size")
                if isinstance(size, int) and size > 0:
                    return size
    except Exception as e:
        log("  HF repo metadata failed: %r" % (e,))
    return None


def download_sidecar(dst_path):
    """Bounded re-download of the official sidecar.
    Returns (path_or_None, detail). The expected
    size comes from HF repo metadata FIRST; if the
    metadata is unreachable, the item-3b verified
    size (EXPECTED_SIDECAR_SIZE) is the cap -- the
    download is never unbounded. Streams to a .part
    temp file, requires an exact-size match, and
    never overwrites an existing file."""
    progress("stage1-download", 0, 3, "metadata")
    expected = hf_expected_size()
    size_source = "HF repo metadata"
    if expected is None:
        expected = EXPECTED_SIDECAR_SIZE
        size_source = ("item-3b verified size "
                       "(HF metadata unreachable)")
    log("  expected sidecar size: %d bytes (from %s)"
        % (expected, size_source))
    if dst_path.is_file():
        have = dst_path.stat().st_size
        if have == expected:
            ok, detail = verify_sidecar(dst_path)
            if ok:
                return dst_path, ("existing sidecar "
                                  "reused: %s" % detail)
            return None, ("existing sidecar at %s has "
                          "the right size but failed "
                          "verification (%s); not "
                          "overwriting it"
                          % (dst_path, detail))
        return None, ("existing file at %s has size "
                      "%d != expected %d; not "
                      "overwriting it"
                      % (dst_path, have, expected))
    progress("stage1-download", 1, 3, "download")
    tmp_path = dst_path.with_name(dst_path.name + ".part")
    written = 0
    try:
        req = urllib.request.Request(
            HF_DOWNLOAD_URL,
            headers={"User-Agent": "mtp-ourbin-bench"})
        with urllib.request.urlopen(
                req, timeout=NET_TIMEOUT) as r, \
                open(tmp_path, "wb") as out:
            clen = r.headers.get("Content-Length")
            if clen is not None and int(clen) > expected:
                raise GGUFError(
                    "HF Content-Length %s exceeds "
                    "expected size %d; aborting download"
                    % (clen, expected))
            while True:
                if deadline_hit():
                    raise GGUFError("soft deadline "
                                    "reached during "
                                    "download")
                chunk = r.read(DOWNLOAD_CHUNK)
                if not chunk:
                    break
                written += len(chunk)
                if written > expected:
                    raise GGUFError(
                        "download exceeded the "
                        "expected-size cap (%d > %d)"
                        % (written, expected))
                out.write(chunk)
    except Exception as e:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:
            pass
        return None, "download failed: %r" % (e,)
    if written != expected:
        try:
            tmp_path.unlink()
        except Exception:
            pass
        return None, ("download size mismatch: got %d, "
                      "expected %d" % (written, expected))
    if dst_path.exists():
        try:
            tmp_path.unlink()
        except Exception:
            pass
        return None, ("sidecar path appeared during "
                      "download; not overwriting: %s"
                      % dst_path)
    os.replace(str(tmp_path), str(dst_path))
    progress("stage1-download", 2, 3, "verify")
    ok, detail = verify_sidecar(dst_path)
    if not ok:
        try:
            if dst_path.exists():
                dst_path.unlink()
        except Exception:
            pass
        return None, ("downloaded sidecar failed "
                      "verification (file removed): %s"
                      % detail)
    progress("stage1-download", 3, 3, "ok")
    return dst_path, ("downloaded + verified: %s"
                      % detail)


def obtain_sidecar(target):
    """Stage 1 driver. Returns (path_or_None, how,
    detail). Order: (0) the item-3b official file,
    reused ONLY if present at the expected size AND
    re-verified under the current verify_sidecar;
    (a) bounded re-download if absent/unverifiable;
    (b) carve fallback. The destination is PINNED
    to the LM Studio Qwen3.8-27B-GGUF folder (the
    TARGET_FALLBACK folder), never derived from the
    selected target's folder."""
    log("=== STAGE 1: obtain MTP draft sidecar ===")
    folder = TARGET_FALLBACK.parent
    dl_path = folder / SIDECAR_NAME
    if dl_path.is_file():
        have = dl_path.stat().st_size
        log("  item-3b sidecar present: %s (%d bytes, "
            "expected %d)"
            % (dl_path, have, EXPECTED_SIDECAR_SIZE))
        if have == EXPECTED_SIDECAR_SIZE:
            ok, detail = verify_sidecar(dl_path)
            if ok:
                progress("stage1-reuse", 1, 1, "ok")
                return dl_path, "item3b-reused", (
                    "official sidecar from item 3b "
                    "re-verified: %s" % detail)
            log("  item-3b sidecar FAILED "
                "re-verification: %s; it is not "
                "overwritten -- falling through to "
                "the carve fallback" % detail)
            reuse_detail = ("item-3b file present at "
                            "the right size but failed "
                            "re-verification (%s); not "
                            "overwritten" % detail)
        else:
            reuse_detail = ("item-3b file present but "
                            "size %d != expected %d; "
                            "not overwritten"
                            % (have,
                               EXPECTED_SIDECAR_SIZE))
            log("  %s" % reuse_detail)
    else:
        reuse_detail = "no item-3b sidecar file present"
        log("  %s: %s" % (reuse_detail, dl_path))
        path, detail = download_sidecar(dl_path)
        if path is not None:
            log("  stage 1(a) OK: %s" % detail)
            return path, "download", detail
        reuse_detail = ("no item-3b file; bounded "
                        "re-download failed: %s"
                        % detail)
        log("  stage 1(a) failed, falling back to "
            "carve: %s" % detail)
    progress("stage1-carve", 0, 2, "parse-source")
    try:
        src_info = parse_gguf(target)
    except Exception as e:
        return None, "none", ("%s; stage 1(b): source "
                              "GGUF parse failed: %r"
                              % (reuse_detail, e))
    log("  source: %d tensors, vocab %s, arch %s"
        % (src_info["tensor_count"], src_info["vocab"],
           src_info["meta"].get(
               "general.architecture")))
    if src_info["vocab"] != EXPECTED_VOCAB:
        return None, "none", ("%s; stage 1(b): source "
                              "vocab %r != %d"
                              % (reuse_detail,
                                 src_info["vocab"],
                                 EXPECTED_VOCAB))
    carved_path = folder / CARVED_NAME
    if carved_path.is_file():
        expected_names = [t["name"] for t in
                          select_sidecar_tensors(
                              src_info)[0]]
        ok, vdetail = verify_sidecar(
            carved_path,
            expect_tensor_names=expected_names)
        if ok:
            progress("stage1-carve", 2, 2, "reused")
            return carved_path, "carve-reused", (
                "existing carved sidecar reused: %s"
                % vdetail)
        log("  existing carved sidecar failed "
            "verification (%s); removing the stale "
            "unverified carve and re-carving"
            % vdetail)
        try:
            carved_path.unlink()
        except Exception as e:
            return None, "none", ("%s; stage 1(b): "
                                  "stale carved sidecar "
                                  "failed verification "
                                  "(%s) and could not "
                                  "be removed: %r"
                                  % (reuse_detail,
                                     vdetail, e))
    progress("stage1-carve", 1, 2, "carve")
    ok, cdetail = carve_sidecar(target, src_info,
                                carved_path)
    if not ok:
        return None, "none", ("%s; stage 1(b) failed: "
                              "%s" % (reuse_detail,
                                      cdetail))
    progress("stage1-carve", 2, 2, "ok")
    log("  stage 1(b) OK: %s" % cdetail)
    return carved_path, "carve", cdetail


# ---------------- output parsing (fail-closed) ----------------

def parse_perf(out):
    """(tg_tps, pp_tps) from llama.cpp timing lines.
    tg stays None unless a line containing 'eval
    time' but not 'prompt eval' matched -- an
    unlabelled 'tokens per second' figure is never
    promoted to the generation rate."""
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
    """Draft acceptance, percent or None. Only
    patterns bound to an explicit acceptance stat
    label (plus the labelled counts form); absence
    is None, never invented."""
    pats = [
        r"acceptance rate[^0-9]*([\d]+\.[\d]+)\s*%",
        r"draft acceptance[^0-9]*([\d]+\.[\d]+)\s*%",
    ]
    for pat in pats:
        m = re.search(pat, out, re.IGNORECASE)
        if m:
            return float(m.group(1))
    m = re.search(r"accepted\s*[=:]\s*(\d+)\D{0,40}?"
                  r"(?:drafted|proposed|total)\s*[=:]\s*(\d+)",
                  out, re.IGNORECASE)
    if m and int(m.group(2)) > 0:
        return 100.0 * int(m.group(1)) / int(m.group(2))
    return None


# ---------------- device evidence ----------------

def check_device_evidence(out, args, banner_needles,
                          pinned):
    """Same standard as speculative-bench.py /
    mtp-sidecar-bench.py. `pinned` is a sequence of
    (device_flag, device_id, needle) triples whose
    device_id was mapped BY NAME from this job's own
    --list-devices. Rules, in order: (1) output names
    every expected card: trusted; (2) output names a
    known card that is NOT expected: NOT trusted
    (contradiction); (3) output names no known card:
    trusted ONLY if pinning covers every expected
    needle AND each (flag, device_id) pair is
    present, flag immediately followed by its id, on
    the run's real command line."""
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


# ---------------- bench runs ----------------

def run_one(exe, args, prompt_name, banner_needles,
            pinned=()):
    RUN_COUNTER[0] += 1
    progress("runs", RUN_COUNTER[0], TOTAL_RUNS,
             prompt_name)
    res = {"prompt": prompt_name, "tg": None, "pp": None,
           "accept_pct": None, "status": "not-run"}
    rc, out = run_our(exe, args, RUN_TIMEOUT)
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
    """Run the 3 fixed prompts for one arm. The arm
    is ok ONLY if every run is ok; a speculative arm
    additionally requires a non-None acceptance stat
    on EVERY ok run (the SPECULATIVE_ARMS gate), so
    no speedup can be claimed off a subset."""
    res = {"arm": arm_id, "label": label, "runs": [],
           "tg_mean": None, "accept_mean": None,
           "status": "not-run"}
    log("=== ARM %s: %s ===" % (arm_id, label))
    if deadline_hit():
        res["status"] = ("not-run: soft deadline %ds "
                         "reached before this arm"
                         % SOFT_DEADLINE_S)
        log("  %s" % res["status"])
        return res
    for (pname, ptext) in PROMPTS:
        if deadline_hit():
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
        if accs and len(accs) == len(oks):
            res["accept_mean"] = sum(accs) / len(accs)
        if speculative and res["accept_mean"] is None:
            missing = len(oks) - len(accs)
            res["status"] = ("incomplete: acceptance "
                             "stats missing for %d/%d "
                             "runs - speculative "
                             "engagement unverified"
                             % (missing, len(PROMPTS)))
        else:
            res["status"] = "ok"
    else:
        res["status"] = ("incomplete: %d/%d runs ok"
                         % (len(oks), len(PROMPTS)))
    return res


def not_run_result(arm_id, label, reason):
    log("=== ARM %s not-run: %s" % (arm_id, reason))
    return {"arm": arm_id, "label": label, "runs": [],
            "tg_mean": None, "accept_mean": None,
            "status": "not-run: " + reason}


def verify_flags(help_text, label):
    """Verify the flag bundle one of OUR binaries
    needs, from ITS OWN --help (fail-closed)."""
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


def core_missing(flags, keys):
    return [k for k in keys if flags.get(k) is None]


def common_args(flags, target_path, dev_target):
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


def with_prompt(args, prompt_flag):
    def build(_pname, ptext):
        return args + [prompt_flag, ptext]
    return build


def fmt(v):
    return "%.2f" % v if v is not None else "  --  "


# ---------------- main ----------------

def main():
    log("=== MTP SIDECAR BENCH ON OUR BINARIES "
        "(item 10b) ===")
    log("PROGRESS label=setup done=0 total=5 value=gate")
    lm_status, lm_detail = lm_loaded_models()
    if lm_status == "loaded":
        log("ABORT (clean negative): LM Studio has "
            "loaded models %s -- bench will not "
            "compete for VRAM." % (lm_detail,))
        log("=== MTP-OURBIN BENCH DONE (aborted) ===")
        return 0
    if lm_status == "indeterminate":
        log("ABORT (blocked, gate indeterminate): LM "
            "Studio model state could not be "
            "established -- %s. Bench not run."
            % (lm_detail,))
        log("=== MTP-OURBIN BENCH DONE "
            "(blocked: LM Studio gate indeterminate) "
            "===")
        return 0
    log("  LM Studio loaded models: none "
        "(gate positively clear)")

    # ---- target model (existence only) ----
    target = None
    for cand in (TARGET_PREFERRED, TARGET_FALLBACK):
        if cand.is_file():
            target = cand
            break
        log("  target candidate missing: %s" % cand)
    if target is None:
        log("ABORT (clean negative): no target GGUF "
            "exists. Nothing benched.")
        log("=== MTP-OURBIN BENCH DONE (no target) ===")
        return 0
    log("  target: %s (%s bytes)"
        % (target, file_size_or_none(target)))
    progress("setup", 1, 5, "models")

    # ---- ROCm SDK verify env (fail closed) ----
    # No binary is launched before this succeeds:
    # item 10 attempt 12 hung launching our binaries
    # without the SDK env.
    log("=== ROCm SDK ENV (item 10 build_verify_env "
        "replication) ===")
    env, env_info = build_verify_env(BUILD_OURS)
    VERIFY_ENV[0] = env
    VERIFY_ENV_INFO[0] = env_info
    results = []
    labels = {
        "A": "baseline: target alone on 9070 XT "
             "(our llama-cli)",
        "B": "target + MTP sidecar both on 9070 XT "
             "(our llama-speculative, draft-mtp)",
        "C": "target on 9070 XT + MTP draft on "
             "5700 XT (our llama-speculative, "
             "draft-mtp)",
    }
    if env is None:
        for arm_id in ("A", "B", "C"):
            results.append(not_run_result(
                arm_id, labels[arm_id],
                "ROCm SDK env could not be "
                "constructed: %s" % env_info["reason"]))
        summary = {"target": str(target),
                   "target_size": file_size_or_none(target),
                   "sidecar": None,
                   "build_dir": str(BUILD_OURS),
                   "verify_env": env_info,
                   "baseline_tg_item2": BASELINE_TG_ITEM2,
                   "arms": results}
        log("RESULT_JSON " + json.dumps(summary))
        log("=== MTP-OURBIN BENCH DONE "
            "(blocked: SDK env) ===")
        return 0
    progress("setup", 2, 5, "sdk-env")

    # ---- stage 1: sidecar ----
    sidecar, sidecar_how, sidecar_detail = \
        obtain_sidecar(target)
    if sidecar is not None:
        log("  sidecar: %s (%s bytes, via %s)"
            % (sidecar, file_size_or_none(sidecar),
               sidecar_how))
    else:
        log("  sidecar: NOT OBTAINED -- %s"
            % sidecar_detail)
    progress("setup", 3, 5, "sidecar")

    # ---- environment header + GPU state (start) ----
    adapters = registry_display_adapters()
    header = print_env_header(adapters, target, sidecar)
    log("  verify env used for every binary launch: "
        "HIP_PATH=%s ROCM_PATH=%s PATH prepend=%s"
        % (env_info["hip_path_set"],
           env_info["rocm_path_set"],
           env_info["path_prepend"]))
    gpu_start = log_gpu_state("start")
    progress("setup", 4, 5, "header")

    # ---- per-binary help + devices ----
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
    cli_flags = (verify_flags(cli_help, "our llama-cli")
                 if cli_help else None)
    spec_flags = (verify_flags(spec_help,
                               "our llama-speculative")
                  if spec_help else None)
    if spec_help:
        log("  spec values in our llama-speculative "
            "--help: draft-mtp=%s"
            % flag_in_help(spec_help, "draft-mtp"))
    cli_devs = list_devices(CLI_EXE) if cli_help else {}
    cli_9070, cli_9070_name = find_device(cli_devs,
                                          "9070")
    log("  our llama-cli 9070 XT device: %s (%s)"
        % (cli_9070, cli_9070_name))
    spec_devs = (list_devices(SPEC_EXE)
                 if spec_help else {})
    spec_9070, spec_9070_name = find_device(spec_devs,
                                            "9070")
    spec_5700, spec_5700_name = find_device(spec_devs,
                                            "5700")
    log("  our llama-speculative 9070 XT device: "
        "%s (%s)" % (spec_9070, spec_9070_name))
    log("  our llama-speculative 5700 XT device: "
        "%s (%s)" % (spec_5700, spec_5700_name))
    progress("setup", 5, 5, "devices")

    # ---- ARM A: baseline on OUR llama-cli ----
    if cli_flags is None:
        results.append(not_run_result(
            "A", labels["A"],
            "our llama-cli missing or its --help "
            "produced nothing; no flag is verifiable"))
    elif core_missing(cli_flags,
                      ("model", "prompt", "n", "dev")):
        results.append(not_run_result(
            "A", labels["A"],
            "our llama-cli core flags could not be "
            "verified from its --help: %s"
            % ", ".join(core_missing(
                cli_flags,
                ("model", "prompt", "n", "dev")))))
    elif cli_9070 is None:
        results.append(not_run_result(
            "A", labels["A"],
            "9070 XT not found in our llama-cli "
            "--list-devices %s -- refusing to "
            "benchmark an unverified card"
            % (cli_devs,)))
    else:
        flag_a = pick_flag(
            cli_help, NONINTERACTIVE_CANDIDATES,
            "our llama-cli non-interactive (arm A)")
        if flag_a is None:
            results.append(not_run_result(
                "A", labels["A"],
                "no verified non-interactive flag in "
                "our llama-cli --help; arm A is never "
                "run interactively"))
        else:
            verbose_a = pick_flag(
                cli_help, VERBOSITY_CANDIDATES,
                "our llama-cli verbosity (arm A, "
                "optional)")
            args_a = common_args(cli_flags, target,
                                 cli_9070) + [flag_a]
            if verbose_a is not None:
                args_a += [verbose_a]
            results.append(run_arm(
                "A", labels["A"], CLI_EXE,
                with_prompt(args_a,
                            cli_flags["prompt"]),
                ["9070"], speculative=False,
                pinned=[(cli_flags["dev"], cli_9070,
                         "9070")]))

    # ---- shared gate for arms B/C ----
    spec_reason = None
    if sidecar is None:
        spec_reason = ("stage 1 failed closed: %s"
                       % sidecar_detail)
    elif spec_flags is None:
        spec_reason = ("our llama-speculative missing "
                       "or its --help produced nothing; "
                       "no flag is verifiable")
    elif core_missing(spec_flags,
                      ("model", "md", "prompt", "n",
                       "dev", "spec")):
        spec_reason = ("core llama-speculative flags "
                       "could not be verified from "
                       "our binary's --help: %s"
                       % ", ".join(core_missing(
                           spec_flags,
                           ("model", "md", "prompt", "n",
                            "dev", "spec"))))
    elif not flag_in_help(spec_help, "draft-mtp"):
        spec_reason = ("--spec-type value draft-mtp "
                       "not verified in our "
                       "llama-speculative --help; "
                       "refusing to guess it")
    elif spec_9070 is None:
        spec_reason = ("9070 XT not found in our "
                       "llama-speculative "
                       "--list-devices %s -- refusing "
                       "to benchmark an unverified card"
                       % (spec_devs,))

    def spec_base_args():
        args = [spec_flags["model"], str(target),
                spec_flags["md"], str(sidecar),
                spec_flags["spec"], "draft-mtp",
                spec_flags["n"], str(N_PREDICT)]
        if spec_flags["ctx"]:
            args += [spec_flags["ctx"], str(CTX)]
        if spec_flags["ngl"]:
            args += [spec_flags["ngl"], "99"]
        args += [spec_flags["dev"], spec_9070]
        if spec_flags["sm"]:
            args += [spec_flags["sm"], "none"]
        return args

    spec_verbose = None
    if spec_reason is None:
        spec_verbose = pick_flag(
            spec_help, VERBOSITY_CANDIDATES,
            "our llama-speculative verbosity "
            "(arms B/C, optional)")

    # ---- ARM B: target + sidecar both on 9070 XT ----
    if spec_reason is not None:
        results.append(not_run_result(
            "B", labels["B"], spec_reason))
    else:
        args_b = spec_base_args()
        pinned_b = [(spec_flags["dev"], spec_9070,
                     "9070")]
        if spec_flags["devd"] is not None:
            args_b += [spec_flags["devd"], spec_9070]
            pinned_b.append((spec_flags["devd"],
                             spec_9070, "9070"))
        else:
            log("  arm B: draft-device flag did not "
                "verify; the draft follows the target "
                "device pin (both on the 9070 XT)")
        if spec_verbose is not None:
            args_b += [spec_verbose]
        results.append(run_arm(
            "B", labels["B"], SPEC_EXE,
            with_prompt(args_b, spec_flags["prompt"]),
            ["9070"], speculative=True,
            pinned=pinned_b))

    # ---- ARM C: draft pinned to the 5700 XT ----
    # The headline test: our gfx1010 build launching
    # the MTP draft where lemonade's crashed. The
    # draft-device flag AND the by-name 5700 XT
    # device must both verify, else not-run.
    if spec_reason is not None:
        results.append(not_run_result(
            "C", labels["C"], spec_reason))
    elif spec_flags["devd"] is None:
        results.append(not_run_result(
            "C", labels["C"],
            "draft-device flag could not be verified "
            "in our llama-speculative --help (tried "
            "--device-draft, -devd, --draft-device, "
            "--spec-draft-device, "
            "--spec-device-draft); the draft device "
            "is never guessed"))
    elif spec_5700 is None:
        results.append(not_run_result(
            "C", labels["C"],
            "5700 XT not found in our "
            "llama-speculative --list-devices %s -- "
            "refusing to pin the draft to an "
            "unverified card" % (spec_devs,)))
    else:
        args_c = spec_base_args()
        args_c += [spec_flags["devd"], spec_5700]
        if spec_verbose is not None:
            args_c += [spec_verbose]
        results.append(run_arm(
            "C", labels["C"], SPEC_EXE,
            with_prompt(args_c, spec_flags["prompt"]),
            ["9070", "5700"], speculative=True,
            pinned=[(spec_flags["dev"], spec_9070,
                     "9070"),
                    (spec_flags["devd"], spec_5700,
                     "5700")]))

    gpu_end = log_gpu_state("end")

    # ---- verdict ----
    log("=== COMPARISON (mean tg tok/s over %d prompts "
        "x %d tokens) ===" % (len(PROMPTS), N_PREDICT))
    for r in results:
        log("  arm %s  %-34s tg=%s  accept=%s  %s"
            % (r["arm"], r["label"][:34], fmt(r["tg_mean"]),
               ("%.1f%%" % r["accept_mean"])
               if r["accept_mean"] is not None else " -- ",
               r["status"]))
    base = results[0] if results else None
    base_tg = None
    base_label = "item-2 baseline"
    if base is not None and base["status"] == "ok" \
            and base["tg_mean"]:
        base_tg = base["tg_mean"]
        base_label = "arm A (this run, our llama-cli)"
        log("VERDICT arm A: %.2f tok/s vs item-2 "
            "baseline %.2f tok/s = %.2fx"
            % (base["tg_mean"], BASELINE_TG_ITEM2,
               base["tg_mean"] / BASELINE_TG_ITEM2))
    else:
        base_tg = BASELINE_TG_ITEM2
        log("VERDICT arm A: no verdict -- arm A did "
            "not complete (%s); speculative arms are "
            "compared against the item-2 baseline "
            "%.2f tok/s instead"
            % (base["status"] if base else "missing",
               BASELINE_TG_ITEM2))
    for r in results[1:]:
        if r["arm"] in SPECULATIVE_ARMS \
                and r["accept_mean"] is None:
            log("VERDICT arm %s: no speedup claimed "
                "-- no acceptance stats on every ok "
                "run, speculative engagement "
                "unverified (%s)"
                % (r["arm"], r["status"]))
        elif r["status"] == "ok" and r["tg_mean"]:
            log("VERDICT arm %s: %.2f tok/s vs %s "
                "%.2f tok/s = %.2fx %s "
                "(acceptance %.1f%%)"
                % (r["arm"], r["tg_mean"], base_label,
                   base_tg, r["tg_mean"] / base_tg,
                   "(FASTER)" if r["tg_mean"] > base_tg
                   else "(not faster)",
                   r["accept_mean"]))
        else:
            log("VERDICT arm %s: no verdict -- arm "
                "did not complete (%s); no speedup "
                "claimed." % (r["arm"], r["status"]))
    summary = {"target": str(target),
               "target_size": file_size_or_none(target),
               "sidecar": (str(sidecar)
                           if sidecar else None),
               "sidecar_size": (file_size_or_none(sidecar)
                                if sidecar else None),
               "sidecar_how": sidecar_how,
               "sidecar_detail": sidecar_detail,
               "build_dir": str(BUILD_OURS),
               "binaries": [str(b) for b in OUR_BINARIES],
               "verify_env": env_info,
               "env_header": header,
               "gpu_state_start": gpu_start,
               "gpu_state_end": gpu_end,
               "devices": {
                   "cli_9070": [cli_9070, cli_9070_name],
                   "spec_9070": [spec_9070,
                                 spec_9070_name],
                   "spec_5700": [spec_5700,
                                 spec_5700_name]},
               "baseline_tg_item2": BASELINE_TG_ITEM2,
               "arms": results}
    log("RESULT_JSON " + json.dumps(summary))
    log("=== MTP-OURBIN BENCH DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
