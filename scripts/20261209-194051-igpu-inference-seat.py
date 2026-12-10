# igpu-inference-seat.py
#
# Joe Link job: RX 5700 XT rolling queue, OFF-LABEL
# item E6 -- iGPU AS AN ALWAYS-ON INFERENCE SEAT
# (dual-stack, ONE job, BOTH arms).
#
# QUESTION: can the integrated GPU (gfx1036, the
# Ryzen 9 9900X3D's built-in Radeon graphics) serve
# as a dedicated always-on inference seat for a
# tiny model -- the wake-word / routing / triage
# class of work that should never have to wake a
# discrete card or compete with the main seat?
#
# TWO ARMS, ONE JOB, EACH INDEPENDENTLY VERIFIED:
#   (a) ROCm/HIP arm -- a ROCm route to the iGPU:
#       a ROCm llama.cpp binary (llama-cli) whose
#       own --list-devices names the iGPU, and/or a
#       torch venv that enumerates gfx1036. The
#       GGUF generation measurement uses the ROCm
#       llama-cli route when it verifies; torch
#       enumeration alone is recorded as evidence
#       but is NOT a generation number (torch in
#       these venvs cannot load a GGUF, and this
#       job never borrows a number across routes).
#   (b) Vulkan arm -- a Vulkan llama.cpp binary
#       (llama-cli) whose own --list-devices names
#       the iGPU as a Vulkan device (the fork tree
#       first, then the official Vulkan tree, the
#       same discovery order second-seat-serving.py
#       uses for its server).
#   An arm that cannot verify its route is
#   recorded not-run WITH the searched evidence
#   (every venv, binary, and --list-devices output
#   consulted). An unverified arm never inherits
#   the other arm's numbers.
#
# NO SERVER IS STARTED BY THIS SCRIPT. All
# inference runs through one-shot llama-cli
# invocations via subprocess.run: each call loads
# the model, generates, prints, and exits on its
# own. That is deliberate for a seat question --
# the per-call load cost is part of what an
# always-on seat would amortise, so load success
# and load wall time are recorded separately from
# generation speed -- and it means no standing
# service can be left running on any exit path.
# Children are run ONLY via subprocess.run (argv
# form, stdin DEVNULL, bounded timeouts). This
# file contains no other child-process mechanism
# and never signals or terminates any process:
# every child it starts ends by exiting itself,
# or by subprocess.run's own timeout handling on
# that exact child.
#
# MODEL SELECTION (mechanical, stated in advance):
#   Inventory every on-disk GGUF first: the LM
#   Studio models folders and the Hugging Face
#   hub cache (paths in GGUF_ROOTS below), each
#   recorded with its size.
#   * EXCLUSION of non-standalone fragments
#     (E6 attempt-2 fix): a GGUF whose name or
#     path marks it as a sidecar / MTP fragment
#     ('mtp-', '-carved', 'sidecar', 'mmproj-')
#     is NEVER selected -- attempt 2 picked the
#     54 MB carved MTP sidecar, which has no
#     token_embd.weight and cannot load alone.
#     Stronger still, EVERY candidate must pass
#     a stdlib GGUF header / tensor-directory
#     parse proving a tensor named
#     token_embd.weight (or *.token_embd.weight)
#     is present. A candidate failing either
#     check is recorded as excluded WITH the
#     evidence, never selected.
#   * Preferred: the smallest ELIGIBLE GGUF
#     whose name marks it as tiny class (0.5B /
#     0.6B / 0.8B / 1B / 1.5B / 2B in the file
#     name -- the Qwen3.5-0.8B class the question
#     names).
#   * Else: the smallest ELIGIBLE GGUF on disk,
#     IF it is at most JUDGMENT_MAX_GB (3 GiB) --
#     a small model standing in for the tiny
#     class, with the judgment call flagged in
#     the header output and in RESULT_JSON.
#   * Else (no eligible model): ONE bounded
#     download is attempted under Cory's standing
#     download authorization (Dec 9, 2026: the
#     downloads a GPU test needs are approved):
#     a single tiny-class (0.5B-2B, Q4_K_M or
#     similar, <= ~1.5 GB) GGUF from a Hugging
#     Face repo, resolved at runtime. The
#     /api/models siblings list carries no
#     usable size for these repos (attempt 3:
#     every candidate was rejected with 'no
#     positive size in HF metadata'), so the
#     size comes from a source that provides
#     one: the HF tree endpoint for the repo
#     (entries carry path + size), falling
#     back per file to a HEAD (or aborted
#     ranged GET) on the resolve URL reading
#     Content-Length. Every request goes
#     through the allowlisted redirect-safe
#     HF opener. No positive size from tree
#     or HEAD = no download, fail closed, and
#     the tried record states where each
#     size came from (tree / head / none),
#     saved ONLY under DOWNLOAD_DIR in the
#     gpu-driver-research tree (never an LM
#     Studio folder, never overwriting an
#     existing file: an existing file is
#     re-verified and reused, or fails closed),
#     via a .part temp cleaned up on every abort
#     path, with exact-size + GGUF magic/header
#     + token_embd verification after download.
#   * Else: no model is substituted silently.
#     Both arms are recorded not-run for the
#     model reason, with the full inventory, the
#     exclusion evidence, and the download
#     attempts as evidence.
#
# MEASUREMENT PER VERIFIED ARM:
#   * Load success: the correctness call itself
#     must load the model and exit 0 (its wall
#     time is the recorded load+generate time;
#     the generation-only rate comes from the
#     binary's own timing lines when present).
#   * Correctness gate BEFORE any timed number:
#     greedy decoding (temperature 0, fixed seed)
#     on CORRECTNESS_PROMPT, run TWICE on the
#     same arm; the gate passes only if both
#     outputs are non-empty AND identical. A
#     failed gate withholds that arm's numbers:
#     they are recorded as evidence under
#     "withheld" and the arm's verdict cannot be
#     viable.
#   * Generation: tg tok/s on PROMPTS (3 fixed
#     prompts, stated below) x N_PREDICT = 32
#     tokens each, greedy. The rate is taken from
#     llama-cli's own eval timing line when it
#     parses; otherwise from completed tokens /
#     wall seconds of the generation call, with
#     the method recorded either way.
#
# THINKING-MODEL BLOWUP PREVENTION (attempt-5
# redesign; attempt 4 was KILLED by the agent
# timeout at ~1,836 s in the Vulkan arm, where
# the Qwen3-0.6B THINKING model kept generating
# and correctness run 1 alone burned the full
# 908 s wall):
#   1. Model preference: selection prefers a
#      NON-THINKING tiny model (see
#      is_thinking_model_name) among eligible
#      on-disk GGUFs, and the bounded download
#      picker likewise prefers non-thinking
#      files. The Qwen3-0.6B GGUF already on
#      disk on the PC (396,705,472 bytes,
#      verified in attempt 4, 310 tensors incl.
#      token_embd) is found by the normal
#      on-disk inventory (DOWNLOAD_DIR is one
#      of GGUF_ROOTS) and REUSED -- no
#      re-download when it is present and
#      re-verifies.
#   2. Runtime disable, fail-closed: if the
#      selected model IS thinking-class, an arm
#      may run it ONLY with a thinking-disable
#      mechanism that verifies in THAT binary's
#      own --help at runtime, matched on a token
#      boundary (see select_thinking_disable_
#      args): --reasoning-budget 0 first, else
#      --chat-template-kwargs with
#      enable_thinking=false. If neither flag
#      verifies, the arm is recorded NOT-RUN
#      with that reason -- it never runs a
#      thinking model undisabled.
#   3. Hard generation caps regardless: the
#      correctness prompt generates at most
#      CORRECTNESS_N = 16 tokens and each timed
#      prompt at most N_PREDICT = 32 tokens, and
#      EVERY generation call is bounded by
#      GEN_TIMEOUT_S = 60 s via subprocess.run.
#      A per-run timeout is recorded as that
#      run's timeout outcome (rc None, [TIMEOUT]
#      in the output tail, gate fails, numbers
#      withheld); it is never silently retried
#      into another long run. The fixed run
#      counts (2 correctness + 3 timed per arm)
#      never grow.
#
# NON-THINKING FALLBACK + OUR-BUILD CHECK
# (attempt-6 pivot; attempt 5, job
# 20261209-193417, finished in 15 s with BOTH
# arms walled/not-run: the seat model was the
# on-disk verified Qwen3-0.6B thinking model
# and in every candidate binary checked,
# neither --reasoning-budget nor
# --chat-template-kwargs verified on a token
# boundary in --help, so the thinking-disable
# gate failed closed on both arms. The
# thinking-model route is therefore treated
# as exhausted, and this pivot adds):
#   4. Non-thinking fallback download: when
#      the selected model IS thinking-class
#      AND no candidate binary (the first
#      ROUTE_MAX_BINARIES inventoried
#      binaries, the same cap the arms use)
#      verifies a thinking-disable flag in
#      its own --help (see
#      any_thinking_disable_verifies), the
#      script attempts ONE bounded download
#      of a genuinely NON-THINKING tiny GGUF
#      (see download_tiny_model with
#      require_nonthinking=True) under ALL
#      the existing gates: B1 allowlisted
#      opener with redirect validation, HF
#      tree/HEAD size sources, exact-size +
#      Content-Length agreement, GGUF parse +
#      token_embd required, fragment
#      exclusions, .part cleanup, never
#      overwrite, DOWNLOAD_DIR only. If the
#      fallback download fails, the original
#      thinking model is kept and the arms
#      fail closed exactly as in attempt 5
#      (no silent substitution, no weakening
#      of the thinking gate).
#   5. Classification rule (explicit, stated
#      in advance; see classify_model /
#      is_nonthinking_model_name): a model is
#      NON-THINKING only if (a) it carries NO
#      THINKING_NAME_MARKERS marker, AND
#      (b) its file name carries a known
#      pre-thinking instruct family token
#      (NONTHINKING_NAME_FAMILIES: qwen2.5 /
#      qwen2 / llama-3.2 / llama-3.1 /
#      llama-3) or, when GGUF metadata is
#      read, its general.architecture is a
#      known pre-thinking arch
#      (NONTHINKING_ARCHS: qwen2 / llama).
#      Anything else is 'thinking' (marker
#      hit, or arch qwen3) or 'unknown' --
#      and unknown is NOT non-thinking: a
#      fallback-downloaded file that
#      classifies thinking OR unknown by
#      this rule (name + arch metadata) is
#      rejected and removed, fail closed.
#   6. Researched non-thinking repos
#      (verified Dec 9, 2026 from Hugging
#      Face model pages / file listings
#      before this code was written; sizes
#      are NEVER hardcoded -- the runtime
#      tree/HEAD gates resolve them):
#      * Qwen/Qwen2.5-0.5B-Instruct-GGUF
#        (official Qwen repo): file
#        qwen2.5-0.5b-instruct-q4_k_m.gguf
#        listed at 398 MB in multiple
#        mirrors of that repo's file list.
#        Base Qwen2.5-0.5B-Instruct, arch
#        qwen2, pre-thinking generation.
#      * bartowski/Qwen2.5-0.5B-Instruct-GGUF:
#        README table lists
#        Qwen2.5-0.5B-Instruct-Q4_K_M.gguf,
#        Q4_K_M, 0.40 GB, base_model
#        Qwen/Qwen2.5-0.5B-Instruct,
#        quantized with llama.cpp b3772.
#      * bartowski/Llama-3.2-1B-Instruct-GGUF:
#        README table lists
#        Llama-3.2-1B-Instruct-Q4_K_M.gguf,
#        Q4_K_M, 0.81 GB, original model
#        meta-llama/Llama-3.2-1B-Instruct;
#        also listed in
#        lmstudio-community/Llama-3.2-1B-
#        Instruct-GGUF (Q4_K_M, 808 MB).
#      Qwen2.5 and Llama-3.2 instruct models
#      predate the Qwen3 / R1 thinking
#      generation and have no reasoning /
#      thinking mode to disable.
#   7. Our-build check: LLAMA_TREES now
#      includes the project's own from-source
#      build tree bin folder,
#      D:\YourProject\llama-cpp-build\
#      build-rocm-hip-fwd1\bin, explicitly
#      (in addition to the llama-cpp-build
#      root, whose recursive search also
#      reaches it). Both arms search the
#      same inventoried binary list, so the
#      our-build binary is a candidate for
#      BOTH arms, under the same by-name
#      device verification, verified-pin
#      (--device in --help), and thinking-
#      disable gates as every other binary;
#      absent trees are recorded as searched
#      evidence as usual. A newer upstream
#      build is the most likely place a
#      --reasoning-budget flag verifies.
#
# BUDGET ARITHMETIC (attempt-5 redesign; every
# bound below is a constant in this file and is
# re-checked by the offline unit checks via
# worst_case_budget()):
#   LM gate 5
#   + CIM driver query 60
#   + GPU clock/power start+end 120
#     (2 samples x 1 exe x 2 subcommands x 30 s)
#   + GGUF inventory + header verification 60
#     (local file reads; reserve)
#   + unattributed power samples 80
#     (2 arms x 2 samples x 1 exe x 2 tries
#      x 10 s)
#   + torch probe 180 (3 venvs x 60 s)
#   + route verification 240
#     (2 arms x at most 4 binaries x
#      (20 s --list-devices + 10 s --help))
#   + generation 600
#     (2 arms x (2 correctness + 3 timed)
#      runs x 60 s per run)
#   = 1,345 s = the no-download stage sum.
#   HONEST OVERALL BOUND (attempt-6 safety
#   fix): 1,460 s, and it is TRUE of this code
#   by this mechanism: EVERY stage entry and
#   EVERY long loop re-checks deadline_hit()
#   before starting its next bounded call --
#   probe_venvs (entry + per venv), each arm's
#   find_arm_route (entry + per binary + before
#   --help), measure_arm (per generation),
#   log_gpu_state / sample_power_w (per try),
#   finish()'s end GPU sample (entry), and the
#   whole download path (between repos, between
#   chunks, inside hf_repo_files' per-file HEAD
#   loop, and inside hf_head_size between its
#   HEAD and ranged-GET steps). A stage, arm,
#   or sample that would START past
#   SOFT_DEADLINE_S = 1,400 s is recorded
#   not-run / skipped-with-reason in
#   RESULT_JSON and the run proceeds to emit.
#   So past 1,400 s the only extra time is ONE
#   bounded call that started just before the
#   deadline fired: the largest per-call
#   timeout in this file is 60 s (probe,
#   generation, CIM; network 30 s, GPU-state
#   subcommands 30 s, --list-devices 20 s,
#   --help 10 s, power tries 10 s, LM gate
#   5 s), i.e. MAX_SINGLE_CALL_OVERSHOOT_S.
#   Honest bound = 1,400 + 60 = 1,460 s
#   < 1,500 s target for this redesign
#   < the ~1,836 s attempt-4 kill point
#   < 7,200 s agent cap.
#   The bounded HF download is NOT additive on
#   top of the stage sum: it is attempted only
#   when no eligible on-disk model exists, it
#   is deadline-gated as above (its metadata
#   phase included: per-file HEAD probes are
#   also hard-capped at
#   HEAD_PROBE_MAX_PER_REPO = 8 per repo, with
#   capped files recorded as skipped
#   evidence), and once it burns to the soft
#   deadline every later stage is skipped-with-
#   reason -- the deadline + one-call overshoot,
#   not the sum of parts, is the binding
#   ceiling, on the download path too.
#   * Power: NOT MEASURED for the iGPU seat.
#     The available sensor route (amdsmi /
#     rocm-smi) returns system / discrete-card
#     lines with no per-device attribution that
#     can be tied to the gfx1036 device verified
#     in this run, so idle_w / load_w are always
#     recorded "not-measured" for an arm. Any
#     watt value the sensor route returns is kept
#     ONLY as clearly-labeled UNATTRIBUTED
#     evidence, never as the arm's power figures
#     -- never estimated, never borrowed from a
#     discrete card's sensor line.
#
# FIXED PROMPTS (stated here, before measuring):
#   correctness: "The capital of France is"
#   timing 1: "Explain in one sentence why the
#              sky is blue:"
#   timing 2: "List three primary colors:"
#   timing 3: "Write a haiku about rain:"
#   The correctness prompt generates at most
#   16 tokens; each timing prompt generates
#   exactly 32 tokens at most, greedy, seed 42,
#   context 2048.
#
# VERDICT CATEGORIES (stated here, BEFORE any
# measuring; applied mechanically per arm):
#   "seat viable": route verified, model loaded,
#     correctness gate passed, and median tg
#     >= VIABLE_TG_TOKS (5.0 tok/s -- a triage /
#     routing seat answers short prompts; 5 tok/s
#     returns a 32-token routing reply in about
#     6 s worst case and far faster typically,
#     and the bar is about the seat being usable
#     always-on, not about beating a real GPU).
#   "viable-but-slow": route verified, model
#     loaded, correctness gate passed, but median
#     tg < 5.0 tok/s (the seat works; it is slow).
#   "walled": anything else -- no verified route,
#     no usable on-disk model, load failure, or a
#     failed correctness gate -- with the reason
#     and evidence recorded.
# OVERALL VERDICT: "seat viable" if ANY arm is
# seat viable (naming the arm); else
# "viable-but-slow" if any arm is; else "walled"
# with both arms' reasons. Each arm's verdict
# stands on its own numbers only.
#
# DEVICE VERIFICATION (fail-closed):
#   Target: the integrated GPU, arch gfx1036.
#   * ROCm/HIP: the torch probe child enumerates
#     every HIP device BY NAME + gcnArchName; the
#     iGPU counts only if some device's arch base
#     is exactly gfx1036 (its name is recorded
#     verbatim). A ROCm llama binary counts only
#     if its --list-devices output carries a line
#     for that same device name on a ROCm/HIP
#     backend line, and the binary's --help
#     verifies a device-selection flag. NAME
#     BASIS: when a torch-probe gfx1036 name
#     exists it is the SOLE match basis for
#     earning any number. Only when no torch
#     gfx1036 name exists may a CIM / registry
#     name serve as the basis, and then only if
#     that adapter is POSITIVELY identified as
#     the integrated / integrated-class GPU (see
#     integrated_positive_reason: explicit
#     'integrated' wording, or AMD's generic
#     'Radeon Graphics' naming with no RX /
#     model-number designation, or Intel UHD /
#     Iris integrated naming) -- never merely
#     because its name lacks a discrete needle.
#     Unidentified adapter names are inventory
#     evidence only. If no positive identification
#     can be made, both arms fail closed.
#   * Vulkan: a binary counts only if its
#     --list-devices output carries a Vulkan line
#     naming that same iGPU device (same name
#     matching as above) and NOT naming a discrete
#     card; the discrete needles (5700, 9070) on
#     the chosen line reject it outright.
#   * Indexes / device ids are NEVER assumed:
#     the id used on the generation command line
#     is parsed from that same binary's own
#     --list-devices output in this same run.
#   * If the iGPU's name cannot be positively
#     established from ANY source (torch probe,
#     CIM, registry), both arms fail closed as
#     walled -- a name guessed is a number
#     credited to the wrong silicon waiting to
#     happen.
#
# House rules (mirroring non-graphics-compute.py
# and canary-service.py): fail-closed LM Studio
# gate (clear ONLY on a well-formed HTTP 200,
# status exactly 200, from 127.0.0.1:1298
# /api/v0/models listing no loaded model, OR a
# definitive connection-refused on that loopback
# port; a status of None or anything else is
# indeterminate and aborts); environment header
# (versions, driver, venv paths, GPU names +
# archs, input file names AND sizes); GPU clock /
# power sampled at start and end with explicit
# unavailable-with-reason strings on EVERY exit
# path including the LM abort and the crash
# handler (never a bare None); PROGRESS lines
# (label/done/total/value); RESULT_JSON on every
# exit path with no bare-None state fields;
# children ONLY via subprocess.run; stdlib-only
# parent (torch is imported only by the probe
# child, inside a project venv); pure ASCII;
# soft deadline 1400 s, well under the 7200 s
# agent cap, with per-call timeouts sized by
# the BUDGET ARITHMETIC above; writes
# confined to the job's own run folder plus the
# one stated download staging folder
# (DOWNLOAD_DIR, under the gpu-driver-research
# tree); network is the localhost LM gate check
# plus, only when no eligible on-disk model
# exists, the one bounded HF metadata + GGUF
# download described under MODEL SELECTION;
# LM Studio and Unsloth state is never touched
# (the gate only reads).
import errno
import json
import os
import platform
import re
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import urllib.parse
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

LM_BASE = "http://127.0.0.1:1298"
TOTAL_STAGES = 9
SOFT_DEADLINE_S = 1400
START = time.time()
GPU_STATE_START = ("unavailable: GPU clock/power "
                   "not sampled yet (initial state; "
                   "no sample taken)")

TARGET_ARCH = "gfx1036"
DISCRETE_NEEDLES = ("5700", "9070")

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
TEST_ROOT = BASE / "gfx1010-test"
IGPU_ROOT = BASE / "igpu-test"
RUN_DIR = TEST_ROOT / ("run-igpu-inference-seat-"
                       + time.strftime("%Y%m%d-%H%M%S"))

# Venvs inventoried for the ROCm/HIP arm (torch
# enumeration of gfx1036), in probe order.
CANDIDATE_VENVS = [
    IGPU_ROOT / "venv-igpu",
    TEST_ROOT / "venv-gfx1010",
    BASE / "venv-rocm10",
]

# llama.cpp trees inventoried for binaries, in
# search order. The Vulkan arm prefers the fork
# tree, then the official Vulkan tree (the
# second-seat-serving.py order); the ROCm arm
# accepts only trees whose path or device output
# marks them ROCm/HIP, never a Vulkan binary.
LLAMA_TREES = [
    Path(r"D:\YourProject\moe-arm2\fork"),
    Path(r"D:\YourProject\moe-arm2"
         r"\vulkan-official\b12843"),
    # ROCm/HIP trees (E6 attempt-2 fix): the
    # lemonade ROCm builds and the project's own
    # from-source llama.cpp build. Attempt 2's
    # inventory held only Vulkan trees, so the
    # ROCm route check could only ever try
    # binaries that expose Vulkan device lines.
    Path(r"D:\YourProject\moe-arm2"
         r"\lemonade-b1391"),
    Path(r"D:\YourProject\moe-arm2"
         r"\lemonade-b1392"),
    # Our from-source build tree (attempt-6
    # our-build check): the bin folder is
    # listed explicitly so this tree is
    # inventoried by name for BOTH arms (both
    # arms search the same binary list), in
    # addition to the llama-cpp-build root
    # below, whose recursive search also
    # reaches it.
    Path(r"D:\YourProject\llama-cpp-build"
         r"\build-rocm-hip-fwd1\bin"),
    Path(r"D:\YourProject\llama-cpp-build"),
    BASE,
    TEST_ROOT,
    IGPU_ROOT,
]

# GGUF inventory roots: LM Studio models folders
# plus the Hugging Face hub cache. Existence is
# checked at runtime; missing roots are recorded.
# Download staging: under the gpu-driver-research
# tree ONLY (IGPU_ROOT lives under BASE). Never an
# LM Studio models folder.
DOWNLOAD_DIR = IGPU_ROOT / "downloads"

GGUF_ROOTS = [
    Path(r"C:\Users\coryo\.lmstudio\models"),
    Path(r"C:\Users\coryo\.cache\lm-studio\models"),
    Path(r"C:\Users\coryo\.cache\huggingface\hub"),
    DOWNLOAD_DIR,
]

# Non-standalone fragment markers (name or path,
# lower-cased): a file carrying any of these is a
# sidecar / projector fragment, not a loadable
# standalone model.
FRAGMENT_MARKERS = ("mtp-", "-carved", "sidecar",
                    "mmproj-")

# Bounded download (only when no eligible on-disk
# model exists). Repos are tried in order; the
# exact file is resolved at runtime from each
# repo's HF API metadata, and its size from the
# HF tree endpoint or a HEAD on the resolve URL
# (the /api/models siblings carry no usable size
# for these repos). A repo/file with no positive
# size from tree or HEAD is never downloaded
# (fail closed), and each file's record states
# where its size came from: tree / head / none.
HF_MODEL_REPOS = [
    "unsloth/Qwen3-0.6B-GGUF",
    "lmstudio-community/Qwen3-0.6B-GGUF",
    "Qwen/Qwen3-0.6B-GGUF",
    "bartowski/Qwen_Qwen3-0.6B-GGUF",
]
# Non-thinking fallback repos (attempt-6
# pivot; evidence in the header NON-THINKING
# FALLBACK section: each repo was confirmed
# on its Hugging Face page / file listing to
# exist and to carry a Q4_K_M GGUF of a
# pre-thinking instruct model). Tried in
# order, ONLY by the non-thinking fallback
# route (require_nonthinking=True), under
# every download gate the original route
# uses. Sizes are resolved at runtime from
# the HF tree / HEAD sources, never from
# this list.
HF_NONTHINKING_REPOS = [
    "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
    "bartowski/Qwen2.5-0.5B-Instruct-GGUF",
    "bartowski/Llama-3.2-1B-Instruct-GGUF",
    "lmstudio-community/Llama-3.2-1B-Instruct-GGUF",
]
HF_API_BASE = "https://huggingface.co/api/models/"
HF_RESOLVE_BASE = "https://huggingface.co/"
MAX_DOWNLOAD_BYTES = int(1.5 * 1024 ** 3)
MIN_DOWNLOAD_BYTES = 20 * 1024 * 1024
NET_TIMEOUT_S = 30
DOWNLOAD_CHUNK = 1024 * 1024

# Tiny-class name test (B3 fix): boundary-aware,
# so "1b" cannot match inside "11b" and "2b"
# cannot match inside "12b". The size token must
# not be preceded by a digit or '.' and the 'b'
# must not be followed by a digit.
TINY_NAME_RE = re.compile(
    r"(?<![0-9.])(0\.5|0\.6|0\.8|1|1\.5|2)b(?![0-9])")
JUDGMENT_MAX_GB = 3.0

CORRECTNESS_PROMPT = "The capital of France is"
PROMPTS = [
    "Explain in one sentence why the sky is blue:",
    "List three primary colors:",
    "Write a haiku about rain:",
]
N_PREDICT = 32
CORRECTNESS_N = 16
SEED = 42
CTX_SIZE = 2048

VIABLE_TG_TOKS = 5.0

PROBE_TIMEOUT_S = 60
LISTDEV_TIMEOUT_S = 20
HELP_TIMEOUT_S = 10
GEN_TIMEOUT_S = 60
ROUTE_MAX_BINARIES = 4
RUNS_PER_ARM = 5
# Deadline-gating caps (attempt-6 safety fix):
# at most this many per-file HEAD probes per
# repo inside hf_repo_files; further sizeless
# files are recorded as skipped-by-cap evidence,
# never probed. And the largest single bounded
# call that can start just before a deadline
# check fires: max(PROBE_TIMEOUT_S,
# GEN_TIMEOUT_S, the 60 s CIM call, the 30 s
# GPU-state subcommands, NET_TIMEOUT_S,
# LISTDEV_TIMEOUT_S, HELP_TIMEOUT_S, the 10 s
# power tries, the 5 s LM gate) = 60 s. That is
# the ONLY overshoot past SOFT_DEADLINE_S: every
# stage entry and every long loop re-checks
# deadline_hit() before starting its next call.
HEAD_PROBE_MAX_PER_REPO = 8
MAX_SINGLE_CALL_OVERSHOOT_S = 60

# Thinking-class model name markers (lower-case
# substrings): a GGUF whose file name carries
# one of these is treated as a thinking /
# reasoning model whose generation can run
# away unless thinking is disabled at runtime.
THINKING_NAME_MARKERS = ("qwen3", "qwq",
                         "deepseek-r1",
                         "-thinking", "thinking-",
                         "_thinking")


def is_thinking_model_name(name):
    """True when a model file name marks the
    model as thinking-class (see
    THINKING_NAME_MARKERS). Pure function."""
    low = (name or "").lower()
    return any(m in low
               for m in THINKING_NAME_MARKERS)


# Non-thinking classification (attempt-6
# pivot; the explicit rule stated in the
# header): a model is NON-THINKING only if
# it carries NO thinking marker AND its
# name carries a known pre-thinking instruct
# family token, or its GGUF
# general.architecture metadata is a known
# pre-thinking arch. Qwen2.5 (arch qwen2)
# and Llama-3.x instruct models predate the
# Qwen3 / R1 thinking generation and have
# no reasoning mode to disable.
NONTHINKING_NAME_FAMILIES = ("qwen2.5",
                             "qwen2-",
                             "qwen2.",
                             "llama-3.2",
                             "llama-3.1",
                             "llama-3-",
                             "llama-3.")
NONTHINKING_ARCHS = ("qwen2", "llama")
THINKING_ARCHS = ("qwen3", "qwen35", "deepseek2")


def classify_model(name, arch=None):
    """Classify a model by the explicit rule
    in the header. Returns 'thinking',
    'non-thinking', or 'unknown'. Pure
    function. A thinking name marker or a
    thinking arch decides 'thinking' first
    (fail closed: a Qwen2.5-named file whose
    arch metadata says qwen3 is thinking).
    'non-thinking' requires no thinking
    signal AND a positive pre-thinking
    signal (family token in the name, or a
    known pre-thinking arch). Anything else
    is 'unknown', which is NOT non-thinking
    for any gate in this file."""
    low = (name or "").lower()
    alow = (arch or "").lower().strip()
    if is_thinking_model_name(name) \
            or alow in THINKING_ARCHS:
        return "thinking"
    if any(f in low
           for f in NONTHINKING_NAME_FAMILIES):
        return "non-thinking"
    if alow in NONTHINKING_ARCHS:
        return "non-thinking"
    return "unknown"


def is_nonthinking_model_name(name, arch=None):
    """True only when classify_model's
    explicit rule says 'non-thinking'.
    Pure function."""
    return classify_model(name, arch) \
        == "non-thinking"


def needs_nonthinking_fallback(model,
                               any_disable_verifies):
    """The attempt-6 fallback trigger, as a
    pure function: a fallback download is
    warranted only when a model was selected,
    that model is thinking-class by the
    script's own markers, AND no candidate
    binary verified a thinking-disable flag.
    A non-thinking (or absent) model never
    triggers it, and a verified disable
    never triggers it."""
    if not model:
        return False
    if any_disable_verifies:
        return False
    return bool(is_thinking_model_name(
        model.get("name", "")))


def worst_case_budget():
    """The header BUDGET ARITHMETIC as data:
    every component is derived from the timeout
    constants above, so the unit checks can
    prove the bound still fits. Pure function.
    Returns (components_dict, total_s), where
    total_s is the HONEST overall bound, NOT a
    plain sum: the eight stage components sum
    to 1,345 s on a no-download run, but when
    the download path (or any long stage) eats
    into the soft deadline, later stages are
    deadline-gated at entry and skipped-with-
    reason, so wall time is instead bounded by
    SOFT_DEADLINE_S + MAX_SINGLE_CALL_
    OVERSHOOT_S (one bounded call, at most
    60 s, can start just before the deadline
    fires; every stage entry and every long
    loop re-checks deadline_hit() before its
    next call). total_s is the max of the two
    bounds: 1,460 s."""
    components = {
        "lm_gate_s": 5,
        "cim_s": 60,
        "gpu_state_both_s": 2 * 1 * 2 * 30,
        "inventory_verify_s": 60,
        "power_samples_both_s": 2 * 2 * 1 * 2 * 10,
        "torch_probe_s": len(CANDIDATE_VENVS)
            * PROBE_TIMEOUT_S,
        "route_both_s": 2 * ROUTE_MAX_BINARIES
            * (LISTDEV_TIMEOUT_S + HELP_TIMEOUT_S),
        "generation_both_s": 2 * RUNS_PER_ARM
            * GEN_TIMEOUT_S,
    }
    stage_sum = sum(components.values())
    components["stage_sum_s"] = stage_sum
    components["soft_deadline_s"] = SOFT_DEADLINE_S
    components["max_single_call_overshoot_s"] = \
        MAX_SINGLE_CALL_OVERSHOOT_S
    honest = max(
        stage_sum,
        SOFT_DEADLINE_S
        + MAX_SINGLE_CALL_OVERSHOOT_S)
    components["honest_bound_s"] = honest
    return components, honest


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=igpu-inference-seat "
          "done=%d total=%d value=%s"
          % (done, total, value), flush=True)


def deadline_hit():
    return time.time() - START > SOFT_DEADLINE_S


def file_size_or_none(path):
    try:
        return Path(path).stat().st_size
    except Exception:
        return None


def run_capture(exe, args, timeout_s, cwd=None,
                env_extra=None):
    """argv-form only; stdin DEVNULL; bounded
    timeout via subprocess.run (the only child
    mechanism in this job). Returns (rc, output).
    subprocess.run's own timeout handling applies
    to that exact child only."""
    env = None
    if env_extra:
        env = dict(os.environ)
        env.update(env_extra)
    try:
        p = subprocess.run(
            [str(exe)] + list(args), capture_output=True,
            text=True, stdin=subprocess.DEVNULL,
            timeout=timeout_s, env=env,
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


# ---------------- redirect safety ----------------
# B1 fix: the default opener follows up to 10
# redirects to ANY host and can downgrade
# https -> http. Every fetch in this file now
# goes through a
# constrained opener, and the final response URL
# is re-validated before the body is read.
# BlockedRedirectError is a URLError subclass:
# every existing call site already handles
# URLError / Exception, so a blocked redirect
# flows through the caller's normal abort path
# (including the download .part cleanup).

class BlockedRedirectError(urllib.error.URLError):
    pass


def _hf_url_allowed(url):
    try:
        parts = urllib.parse.urlsplit(url)
    except Exception:
        return False
    if parts.scheme != "https":
        return False
    if parts.username or parts.password:
        return False
    host = (parts.hostname or "").lower()
    return (host == "huggingface.co"
            or host.endswith(".huggingface.co")
            or host.endswith(".hf.co"))


def _check_hf_url(url, what):
    if not _hf_url_allowed(url):
        raise BlockedRedirectError(
            "%s blocked: URL %r is not https on "
            "huggingface.co / *.huggingface.co / "
            "*.hf.co" % (what, url))


def _loopback_url_allowed(url):
    try:
        parts = urllib.parse.urlsplit(url)
    except Exception:
        return False
    if parts.scheme != "http":
        return False
    if parts.username or parts.password:
        return False
    host = (parts.hostname or "").lower()
    try:
        port = parts.port
    except Exception:
        return False
    return host == "127.0.0.1" and port == 1298


def _check_loopback_url(url, what):
    if not _loopback_url_allowed(url):
        raise BlockedRedirectError(
            "%s blocked: URL %r is not the LM "
            "Studio loopback origin %s"
            % (what, url, LM_BASE))


class HFRedirectHandler(
        urllib.request.HTTPRedirectHandler):
    max_redirections = 10
    max_repeats = 4

    def redirect_request(self, req, fp, code, msg,
                         headers, newurl):
        _check_hf_url(newurl, "HF redirect")
        return super().redirect_request(
            req, fp, code, msg, headers, newurl)


class LoopbackRedirectHandler(
        urllib.request.HTTPRedirectHandler):
    max_redirections = 10
    max_repeats = 4

    def redirect_request(self, req, fp, code, msg,
                         headers, newurl):
        _check_loopback_url(newurl, "LM redirect")
        return super().redirect_request(
            req, fp, code, msg, headers, newurl)


def hf_opener():
    return urllib.request.build_opener(
        HFRedirectHandler())


def lm_opener():
    return urllib.request.build_opener(
        LoopbackRedirectHandler())


# ---------------- LM Studio gate ----------------
# Fail-closed gate, copied from
# non-graphics-compute.py / canary-service.py.
# Clear ONLY on a well-formed HTTP 200 (status
# exactly 200; a status of None is indeterminate)
# with no loaded model, or a definitive
# connection-refused on 127.0.0.1:1298.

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
        with lm_opener().open(req, timeout=5) as r:
            _check_loopback_url(
                r.geturl(), "LM Studio final URL")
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


def igpu_name_candidates(adapters, cim_lines):
    """INVENTORY ONLY (B2 fix): adapter names
    carrying NONE of the discrete needles,
    returned verbatim as evidence. This list is
    NEVER by itself a match basis for earning a
    number -- the basis is the torch gfx1036 name
    alone, or a positively identified integrated
    name (see positively_identified_igpu_names)."""
    names = []
    for a in adapters:
        n = a.get("name") or ""
        if n and not any(d in n for d in DISCRETE_NEEDLES):
            names.append(n)
    for ln in cim_lines:
        if ln.startswith("Name") and ":" in ln:
            n = ln.split(":", 1)[1].strip()
            if n and not any(d in n
                             for d in DISCRETE_NEEDLES) \
                    and n not in names:
                names.append(n)
    return names


def integrated_positive_reason(name):
    """POSITIVE identification that an OS adapter
    name is the integrated / integrated-class GPU
    (B2 fix). Returns a reason string, or None.
    Merely lacking a discrete needle is NEVER
    enough. Positive evidence, stated here:
      * the name explicitly says 'integrated'; or
      * AMD integrated naming: the name contains
        'radeon' + 'graphics' with NO 'rx' model
        token and NO 3-4 digit model number --
        AMD names its integrated GPUs generically
        ('AMD Radeon(TM) Graphics' / 'AMD Radeon
        Graphics'), while its discrete cards carry
        an RX / model-number designation (e.g.
        'Radeon RX 5700 XT'); or
      * Intel integrated naming: 'uhd graphics' or
        'iris' + 'graphics' (Intel's integrated
        product lines; Intel discrete uses 'arc').
    A discrete needle anywhere rejects outright."""
    n = (name or "").strip()
    low = n.lower()
    if not low:
        return None
    if any(d in n for d in DISCRETE_NEEDLES):
        return None
    if "integrated" in low:
        return ("name explicitly identifies the "
                "adapter as integrated: %r" % n)
    if "radeon" in low and "graphics" in low \
            and not re.search(r"\brx\b", low) \
            and not re.search(r"\b[0-9]{3,4}\b", low):
        return ("generic 'Radeon Graphics' "
                "integrated-class naming with no RX "
                "or model-number discrete designation: "
                "%r" % n)
    if "uhd graphics" in low \
            or ("iris" in low and "graphics" in low):
        return ("Intel UHD/Iris integrated-class "
                "naming: %r" % n)
    return None


def positively_identified_igpu_names(adapters,
                                     cim_lines):
    """The CIM/registry fallback match basis (B2
    fix): ONLY adapter names positively identified
    as integrated by integrated_positive_reason.
    Returns (names, evidence_records). Every
    inventoried adapter name is recorded in the
    evidence, identified or not; unidentified
    names are evidence only, never a match basis."""
    inventory = igpu_name_candidates(adapters,
                                     cim_lines)
    # Also inventory discrete-named adapters so the
    # record shows the full adapter set consulted.
    all_names = list(inventory)
    for a in adapters:
        n = a.get("name") or ""
        if n and n not in all_names:
            all_names.append(n)
    for ln in cim_lines:
        if ln.startswith("Name") and ":" in ln:
            n = ln.split(":", 1)[1].strip()
            if n and n not in all_names:
                all_names.append(n)
    names = []
    evidence = []
    for n in all_names:
        reason = integrated_positive_reason(n)
        evidence.append({
            "adapter_name": n,
            "positively_identified_integrated":
                reason is not None,
            "positive_evidence": reason or (
                "no positive integrated-class "
                "evidence in this name; inventory "
                "evidence only, never a match basis")})
        if reason is not None and n not in names:
            names.append(n)
    return names, evidence


def names_match(device_line_name, candidate_names):
    """True if a --list-devices name matches one of
    the candidate iGPU names: exact containment
    either way, or a shared token run of at least
    two distinctive words (e.g. 'Radeon Graphics').
    Deliberately conservative: a single generic
    word never matches."""
    dl = (device_line_name or "").strip().lower()
    if not dl:
        return False
    for cand in candidate_names:
        c = (cand or "").strip().lower()
        if not c:
            continue
        if c in dl or dl in c:
            return True
        ctoks = [t for t in re.split(r"[^a-z0-9]+", c)
                 if len(t) >= 4]
        dtoks = set(t for t in re.split(r"[^a-z0-9]+", dl)
                    if len(t) >= 4)
        shared = [t for t in ctoks if t in dtoks]
        if len(shared) >= 2:
            return True
    return False


def print_env_header(adapters, cim_lines, cim_detail):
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
        "probe child from inside each venv (the "
        "parent never imports torch).")
    log("  candidate venvs (existence only):")
    for v in CANDIDATE_VENVS:
        py = v / "Scripts" / "python.exe"
        log("    venv: %s (present=%s, python=%s)"
            % (v, v.is_dir(),
               py if py.is_file() else "missing"))
    log("  llama trees searched: %s"
        % [str(t) for t in LLAMA_TREES])
    log("  GGUF roots searched: %s"
        % [str(t) for t in GGUF_ROOTS])
    log("  download staging (only if no eligible "
        "on-disk model): %s" % DOWNLOAD_DIR)
    if adapters:
        for a in adapters:
            log("  driver (registry): %s | driver %s"
                % (a["name"], a["driver"]))
    else:
        log("  driver (registry): no adapters read")
    if cim_lines:
        for ln in cim_lines:
            log("  driver (CIM): %s" % ln)
    else:
        log("  driver (CIM): %s" % cim_detail)
    log("  target GPU: the integrated GPU, arch "
        "%s. Every arm verifies it BY NAME + arch "
        "(ROCm) or BY NAME on the binary's own "
        "device list (Vulkan) before measuring and "
        "fails closed otherwise; indexes are never "
        "assumed, and no discrete card's number is "
        "ever credited to the iGPU." % TARGET_ARCH)
    log("  prompts (input spec): correctness=%r; "
        "timing=%s; n_predict=%d, greedy, seed=%d, "
        "ctx=%d"
        % (CORRECTNESS_PROMPT, PROMPTS, N_PREDICT,
           SEED, CTX_SIZE))
    log("  verdict bars (set before measuring): "
        "seat viable iff verified + loaded + "
        "correctness pass + median tg >= %g tok/s; "
        "viable-but-slow iff the same but tg < %g; "
        "else walled" % (VIABLE_TG_TOKS, VIABLE_TG_TOKS))
    log("  run dir (the only writable location): %s"
        % RUN_DIR)
    return {"registry_adapters": adapters,
            "cim_lines": cim_lines}


# ---------------- GPU clock / power ----------------

def find_smi_exes():
    found = []
    for v in CANDIDATE_VENVS:
        for rel in (r"Lib\site-packages\_rocm_sdk_core"
                    r"\bin\amdsmi.exe",
                    r"Lib\site-packages\_rocm_sdk_core"
                    r"\bin\rocm-smi.exe",
                    r"Scripts\amdsmi.exe",
                    r"Scripts\rocm-smi.exe"):
            p = os.path.join(str(v), rel)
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
    # Budget cap (attempt-5): only the first smi
    # exe, 30 s per subcommand, so one sample is
    # bounded at 2 x 30 = 60 s (see header math).
    for exe in exes[:1]:
        for sub in ("showclocks", "metric"):
            if deadline_hit():
                msg = ("unavailable: soft deadline "
                       "hit before the %s GPU-state "
                       "subcommand %s could run; "
                       "that subcommand was skipped-"
                       "with-reason" % (tag, sub))
                log("  GPU clock/power: %s" % msg)
                if captured:
                    return ("captured via "
                            + "; ".join(captured)
                            + "; then: " + msg)
                return msg
            rc, out = run_capture(exe, [sub], 30)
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


def sample_power_w():
    """One UNATTRIBUTED system-level power sampling
    attempt (B1 fix, branch 2). The smi output
    carries no per-device section/scope that can
    be tied to the gfx1036 device verified in this
    run, and its first 'power' line may belong to
    a discrete card, so a returned watt value is
    NEVER an iGPU/arm power figure: callers keep
    it only as clearly-labeled UNATTRIBUTED
    evidence, and the arm's idle_w/load_w stay
    'not-measured'. Returns (watts or None,
    evidence string)."""
    exes = find_smi_exes()
    if not exes:
        return None, ("not-measured: no amdsmi/"
                      "rocm-smi executable found in "
                      "the project venvs")
    tried = []
    # Budget cap (attempt-5): first exe only, two
    # tries at 10 s, so one sample is bounded at
    # 20 s (see header math).
    for exe in exes[:1]:
        for args in (["showpower"], ["metric"]):
            if deadline_hit():
                return None, ("not-measured: soft "
                              "deadline hit before "
                              "this power-sampling "
                              "try; skipped-with-"
                              "reason (tried so far: "
                              "%s)"
                              % "; ".join(tried[:6]))
            rc, out = run_capture(exe, args, 10)
            body = out or ""
            tried.append("%s %s rc=%s"
                         % (exe, " ".join(args), rc))
            if rc != 0:
                continue
            for ln in body.splitlines():
                low = ln.lower()
                if "power" not in low:
                    continue
                m = re.search(
                    r"([0-9]+(?:\.[0-9]+)?)\s*w\b", low)
                if m:
                    return float(m.group(1)), (
                        "UNATTRIBUTED system-level "
                        "reading via %s %s: line %r "
                        "(no per-device attribution to "
                        "gfx1036; NOT an iGPU power "
                        "figure)"
                        % (exe, " ".join(args),
                           ln.strip()[:160]))
    return None, ("not-measured: sensor routes "
                  "attempted (%s) but none returned "
                  "a parseable power reading"
                  % "; ".join(tried[:6]))


def emit_result(summary):
    """Emit RESULT_JSON; on serialise failure fall
    back to a minimal line so this job never dies
    silently. Clock/power fields are explicit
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
            "item": "E6",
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


# ---------------- inventories ----------------

def inventory_ggufs():
    """Every on-disk GGUF under GGUF_ROOTS, with
    sizes, sorted ascending by size. Bounded walk
    (depth and count caps) so a huge cache cannot
    stall the job past its soft deadline."""
    found = []
    searched = []
    for root in GGUF_ROOTS:
        searched.append({"root": str(root),
                         "present": root.is_dir()})
        if not root.is_dir():
            continue
        count = 0
        for dirpath, dirnames, filenames in os.walk(
                str(root)):
            depth = len(Path(dirpath).relative_to(
                root).parts) if Path(dirpath) != root else 0
            if depth > 8:
                dirnames[:] = []
                continue
            for fn in filenames:
                if fn.lower().endswith(".gguf"):
                    p = Path(dirpath) / fn
                    found.append({
                        "path": str(p), "name": fn,
                        "bytes": file_size_or_none(p)})
                    count += 1
                    if count > 400:
                        break
            if count > 400:
                break
    found.sort(key=lambda d: (d["bytes"] is None,
                              d["bytes"] or 0))
    for f in found:
        log("  GGUF: %s (%s bytes)"
            % (f["path"], f["bytes"]))
    return found, searched


# ---------------- GGUF parsing (stdlib only) ----------------
# GGUF layout: magic "GGUF", u32 version, u64 tensor
# count, u64 metadata kv count, then metadata KVs
# (string key, u32 value type, value), then tensor
# infos (string name, u32 n_dims, u64 dims[], u32
# ggml type, u64 offset). Pattern copied from
# mtp-sidecar-bench.py's stdlib GGUF parser; only
# the header / tensor directory is read here (no
# tensor data), and every count/length is capped
# so a corrupt file fails closed instead of
# stalling or exhausting memory.

GGUF_MAGIC = b"GGUF"
_T_UINT8, _T_INT8, _T_UINT16, _T_INT16 = 0, 1, 2, 3
_T_UINT32, _T_INT32, _T_FLOAT32, _T_BOOL = 4, 5, 6, 7
_T_STRING, _T_ARRAY, _T_UINT64 = 8, 9, 10
_T_INT64, _T_FLOAT64 = 11, 12
_SCALAR_FMT = {
    _T_UINT8: ("<B", 1), _T_INT8: ("<b", 1),
    _T_UINT16: ("<H", 2), _T_INT16: ("<h", 2),
    _T_UINT32: ("<I", 4), _T_INT32: ("<i", 4),
    _T_FLOAT32: ("<f", 4), _T_BOOL: ("<B", 1),
    _T_UINT64: ("<Q", 8), _T_INT64: ("<q", 8),
    _T_FLOAT64: ("<d", 8),
}
_GGUF_MAX_COUNT = 100000
_GGUF_MAX_STRING = 100000000
_GGUF_MAX_ARRAY = 100000000


class GGUFError(Exception):
    pass


def _gguf_read_exact(f, n):
    data = f.read(n)
    if len(data) != n:
        raise GGUFError("short read: wanted %d, got %d"
                        % (n, len(data)))
    return data


def _gguf_read_string(f):
    n = struct.unpack(
        "<Q", _gguf_read_exact(f, 8))[0]
    if n > _GGUF_MAX_STRING:
        raise GGUFError("implausible string length %d" % n)
    return _gguf_read_exact(f, n).decode(
        "utf-8", "replace")


def _gguf_skip_value(f, vtype, depth=0):
    """Skip one metadata value (values are not
    needed here, only the tensor directory)."""
    if vtype == _T_STRING:
        _gguf_read_string(f)
        return
    if vtype == _T_ARRAY:
        if depth > 4:
            raise GGUFError("array nesting too deep")
        etype = struct.unpack(
            "<I", _gguf_read_exact(f, 4))[0]
        n = struct.unpack(
            "<Q", _gguf_read_exact(f, 8))[0]
        if n > _GGUF_MAX_ARRAY:
            raise GGUFError("implausible array length %d"
                            % n)
        if etype in _SCALAR_FMT:
            # Fixed-size elements: skip in bulk
            # (a large tokenizer token array must
            # not be walked element by element).
            f.seek(_SCALAR_FMT[etype][1] * n, 1)
            return
        for _ in range(n):
            _gguf_skip_value(f, etype, depth + 1)
        return
    if vtype in _SCALAR_FMT:
        _gguf_read_exact(f, _SCALAR_FMT[vtype][1])
        return
    raise GGUFError("unknown metadata value type %d"
                    % vtype)


def parse_gguf_tensor_names(path):
    """Parse a GGUF header + tensor directory.
    Returns the list of tensor names; raises
    GGUFError on any structural problem (bad
    magic included). Tensor data is never read."""
    names = []
    with open(path, "rb") as f:
        magic = _gguf_read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise GGUFError("bad magic %r (not GGUF)"
                            % (magic,))
        version = struct.unpack(
            "<I", _gguf_read_exact(f, 4))[0]
        if version not in (2, 3):
            raise GGUFError("unsupported GGUF version %d"
                            % version)
        tensor_count = struct.unpack(
            "<Q", _gguf_read_exact(f, 8))[0]
        kv_count = struct.unpack(
            "<Q", _gguf_read_exact(f, 8))[0]
        if tensor_count > _GGUF_MAX_COUNT \
                or kv_count > _GGUF_MAX_COUNT:
            raise GGUFError(
                "implausible counts: tensors=%d kv=%d"
                % (tensor_count, kv_count))
        for _ in range(kv_count):
            _gguf_read_string(f)
            vtype = struct.unpack(
                "<I", _gguf_read_exact(f, 4))[0]
            _gguf_skip_value(f, vtype)
        for _ in range(tensor_count):
            name = _gguf_read_string(f)
            n_dims = struct.unpack(
                "<I", _gguf_read_exact(f, 4))[0]
            if n_dims > 8:
                raise GGUFError("tensor %s: n_dims %d"
                                % (name, n_dims))
            _gguf_read_exact(f, 8 * n_dims)
            _gguf_read_exact(f, 4)   # ggml type
            _gguf_read_exact(f, 8)   # offset
            names.append(name)
    return names


def parse_gguf_string_metadata(path):
    """Parse a GGUF header's metadata KVs and
    return {key: value} for STRING-valued
    entries only (other values are skipped
    with the same capped stdlib machinery as
    parse_gguf_tensor_names). Used by the
    attempt-6 classification rule to read
    general.architecture. Raises GGUFError
    on any structural problem. Tensor data
    is never read."""
    meta = {}
    with open(path, "rb") as f:
        magic = _gguf_read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise GGUFError("bad magic %r (not GGUF)"
                            % (magic,))
        version = struct.unpack(
            "<I", _gguf_read_exact(f, 4))[0]
        if version not in (2, 3):
            raise GGUFError("unsupported GGUF version %d"
                            % version)
        _gguf_read_exact(f, 8)   # tensor count
        kv_count = struct.unpack(
            "<Q", _gguf_read_exact(f, 8))[0]
        if kv_count > _GGUF_MAX_COUNT:
            raise GGUFError(
                "implausible kv count %d" % kv_count)
        for _ in range(kv_count):
            key = _gguf_read_string(f)
            vtype = struct.unpack(
                "<I", _gguf_read_exact(f, 4))[0]
            if vtype == _T_STRING:
                meta[key] = _gguf_read_string(f)
            else:
                _gguf_skip_value(f, vtype)
    return meta


def gguf_arch_of(path):
    """(arch_or_None, detail): the GGUF
    general.architecture string metadata of
    a file, or None with the reason. Never
    raises."""
    try:
        meta = parse_gguf_string_metadata(path)
    except Exception as e:
        return None, "GGUF metadata parse failed: %r" % (e,)
    arch = meta.get("general.architecture")
    if arch:
        return arch, "general.architecture=%r" % arch
    return None, ("no general.architecture string "
                  "metadata in GGUF header")


def gguf_token_embd_check(path):
    """(ok, detail): True only if the file parses
    as GGUF AND its tensor directory carries a
    tensor named token_embd.weight or ending in
    .token_embd.weight -- the embedding tensor a
    standalone loadable model must have and the
    carved MTP sidecar lacks."""
    try:
        names = parse_gguf_tensor_names(path)
    except Exception as e:
        return False, "GGUF parse failed: %r" % (e,)
    if not names:
        return False, "GGUF contains no tensors"
    for n in names:
        if n == "token_embd.weight" \
                or n.endswith(".token_embd.weight"):
            return True, (
                "GGUF verified: %d tensors incl. %r"
                % (len(names), n))
    return False, (
        "GGUF parsed (%d tensors) but no "
        "token_embd.weight tensor: not a standalone "
        "loadable model" % len(names))


def fragment_marker_hit(entry):
    """The FRAGMENT_MARKERS marker found in this
    GGUF's name or path (lower-cased), or None."""
    hay = (entry["name"] + " " + entry["path"]).lower()
    for m in FRAGMENT_MARKERS:
        if m in hay:
            return m
    return None


def select_model(ggufs):
    """The mechanical selection rule from the
    header, with the attempt-2 exclusion gate.
    Returns (model_or_None, rule_string,
    judgment_call_string, exclusions_list). Every
    candidate is fragment-screened by name/path
    AND verified for token_embd.weight by a GGUF
    header parse before it can be selected; every
    exclusion is recorded with its evidence."""
    exclusions = []
    eligible = []
    for g in ggufs:
        marker = fragment_marker_hit(g)
        if marker is not None:
            reason = (
                "name/path carries the non-standalone "
                "fragment marker %r (sidecar / MTP / "
                "projector fragment; never selected)"
                % marker)
            exclusions.append(dict(g, reason=reason))
            log("  GGUF EXCLUDED: %s -- %s"
                % (g["path"], reason))
            continue
        if deadline_hit():
            reason = ("soft deadline hit before this "
                      "candidate could be verified; "
                      "fail closed, not selected")
            exclusions.append(dict(g, reason=reason))
            log("  GGUF EXCLUDED: %s -- %s"
                % (g["path"], reason))
            continue
        ok, detail = gguf_token_embd_check(g["path"])
        if not ok:
            exclusions.append(
                dict(g, reason=detail))
            log("  GGUF EXCLUDED: %s -- %s"
                % (g["path"], detail))
            continue
        log("  GGUF eligible: %s -- %s"
            % (g["path"], detail))
        eligible.append(g)
    if not eligible:
        return None, (
            "no eligible standalone GGUF on disk: "
            "%d inventoried, %d excluded as "
            "non-standalone / unverified (see "
            "gguf_exclusions)"
            % (len(ggufs), len(exclusions))), "", \
            exclusions
    tiny = [g for g in eligible
            if TINY_NAME_RE.search(g["name"].lower())]
    # Attempt-5: a NON-THINKING tiny model is
    # preferred over a thinking one (the thinking
    # blowup prevention, mechanism 1); a thinking
    # tiny model is selected only when no
    # non-thinking tiny model is eligible, and
    # then the runtime disable-or-fail-closed
    # gate in measure_arm applies.
    tiny_nt = [g for g in tiny
               if not is_thinking_model_name(g["name"])]
    if tiny_nt:
        return tiny_nt[0], (
            "smallest eligible NON-THINKING "
            "tiny-class GGUF by size among %d "
            "non-thinking tiny candidate(s) "
            "(%d tiny candidate(s) total, %d "
            "excluded as non-standalone)"
            % (len(tiny_nt), len(tiny),
               len(exclusions))), "", exclusions
    if tiny:
        jc = ("THINKING MODEL: the only eligible "
              "tiny-class GGUF on disk is "
              "thinking-class (%s); no non-thinking "
              "tiny model is on disk. It is "
              "selected, but each arm may run it "
              "only with a --help-verified "
              "thinking-disable flag, else that "
              "arm is recorded not-run (fail "
              "closed)." % tiny[0]["name"])
        return tiny[0], (
            "smallest eligible tiny-class GGUF by "
            "size among %d tiny-class candidate(s) "
            "(all thinking-class; %d excluded as "
            "non-standalone)"
            % (len(tiny), len(exclusions))), jc, \
            exclusions
    smallest = eligible[0]
    # Prefer the smallest NON-THINKING eligible
    # GGUF inside the judgment bound over a
    # thinking smallest overall.
    nt_bounded = [
        g for g in eligible
        if not is_thinking_model_name(g["name"])
        and (g["bytes"] or 0) / float(1024 ** 3)
        <= JUDGMENT_MAX_GB]
    if nt_bounded:
        smallest = nt_bounded[0]
    size_gb = (smallest["bytes"] or 0) / float(1024 ** 3)
    if size_gb <= JUDGMENT_MAX_GB:
        jc = ("JUDGMENT CALL: no tiny-class GGUF "
              "(0.5B-2B in the file name) exists on "
              "disk; the smallest eligible present "
              "GGUF, %s (%.2f GiB), is used as the "
              "seat model stand-in. It is larger "
              "than the Qwen3.5-0.8B class the "
              "question names, so tok/s here "
              "UNDERSTATES what the named tiny class "
              "would do; load and viability "
              "findings still stand."
              % (smallest["name"], size_gb))
        return smallest, (
            "no tiny-class GGUF present; smallest "
            "eligible on-disk GGUF within the %g GiB "
            "judgment bound (%d excluded as "
            "non-standalone)"
            % (JUDGMENT_MAX_GB, len(exclusions))), jc, \
            exclusions
    return None, (
        "smallest eligible on-disk GGUF is %s "
        "(%.2f GiB), above the %g GiB judgment "
        "bound, and no tiny-class GGUF exists; no "
        "larger model is substituted silently "
        "(%d excluded as non-standalone)"
        % (smallest["name"], size_gb,
           JUDGMENT_MAX_GB, len(exclusions))), "", \
        exclusions


# ---------------- bounded tiny-model download ----------------

def _positive_size(value):
    """A positive int size, or None. bool is
    rejected (it is an int subclass but never a
    file size); floats / strings are not sizes."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > 0:
        return value
    return None


def _parse_content_length(headers):
    """Positive Content-Length from a response
    headers object (dict-like or email.message),
    or None when absent / unparseable / not
    positive."""
    if headers is None:
        return None
    try:
        raw = headers.get("Content-Length")
    except Exception:
        return None
    if raw is None:
        return None
    try:
        value = int(str(raw).strip())
    except Exception:
        return None
    return value if value > 0 else None


def _content_length_disagreement(clen_raw,
                                 expected):
    """Size-disagreement gate for a download:
    returns an error string when the download
    response's Content-Length is present and
    disagrees with the tree/HEAD size the file
    was chosen by (the caller then fails that
    file closed and moves to the next repo), or
    None when there is no disagreement (a
    missing Content-Length is not a
    disagreement: the exact byte count written
    is still checked against expected after the
    download, and the GGUF + token_embd checks
    still apply)."""
    if clen_raw is None:
        return None
    try:
        clen = int(str(clen_raw).strip())
    except Exception:
        return ("download Content-Length %r is "
                "unparseable; failing closed "
                "against the tree/HEAD size %d"
                % (clen_raw, expected))
    if clen != expected:
        return ("size disagreement: download "
                "Content-Length %d != tree/HEAD "
                "size %d; failing this file closed"
                % (clen, expected))
    return None


def hf_tree_sizes(repo):
    """(sizes, detail): {path: positive size}
    from the HF tree endpoint for the repo --
    GET /api/models/<repo>/tree/main?recursive
    =true, whose entries carry path + size
    (plus lfs info). Goes through hf_opener
    (the allowlisted redirect-safe opener) and
    re-validates the final URL, like every
    other HF fetch in this file."""
    url = (HF_API_BASE + repo
           + "/tree/main?recursive=true")
    try:
        req = urllib.request.Request(
            url, headers={"User-Agent":
                          "igpu-inference-seat",
                          "Accept": "application/json"})
        with hf_opener().open(
                req, timeout=NET_TIMEOUT_S) as r:
            _check_hf_url(
                r.geturl(), "HF tree final URL")
            if getattr(r, "status", None) != 200:
                return None, ("HF tree for %s: "
                              "HTTP %s"
                              % (repo,
                                 getattr(r, "status",
                                         None)))
            data = json.loads(
                r.read().decode("utf-8"))
    except Exception as e:
        return None, ("HF tree for %s failed: %r"
                      % (repo, e))
    if not isinstance(data, list):
        return None, ("HF tree for %s malformed: "
                      "expected a list" % repo)
    sizes = {}
    for entry in data:
        if not isinstance(entry, dict):
            continue
        path = entry.get("path") or ""
        if not path.lower().endswith(".gguf"):
            continue
        size = _positive_size(entry.get("size"))
        if size is None:
            lfs = entry.get("lfs")
            if isinstance(lfs, dict):
                size = _positive_size(
                    lfs.get("size"))
        if size is not None:
            sizes[path] = size
    return sizes, ("ok: %d GGUF entries with a "
                   "positive tree size" % len(sizes))


def hf_head_size(repo, rel):
    """(size_or_None, detail): the size of one
    file from a HEAD on its resolve URL, reading
    Content-Length after redirects, through
    hf_opener. If HEAD yields no usable length,
    one ranged GET (Range: bytes=0-0) is opened
    and closed WITHOUT reading the body: its
    Content-Range total (or Content-Length) is
    the size. https on the HF hosts only, via
    the same opener and final-URL check."""
    url = (HF_RESOLVE_BASE + repo + "/resolve/main/"
           + urllib.parse.quote(rel))
    notes = []
    if deadline_hit():
        return None, ("soft deadline hit before "
                      "the HEAD probe for %s could "
                      "start; probe skipped-with-"
                      "reason" % rel)
    try:
        req = urllib.request.Request(
            url, method="HEAD",
            headers={"User-Agent":
                     "igpu-inference-seat"})
        with hf_opener().open(
                req, timeout=NET_TIMEOUT_S) as r:
            _check_hf_url(
                r.geturl(), "HF HEAD final URL")
            status = getattr(r, "status", None)
            if status != 200:
                notes.append("HEAD HTTP %s" % status)
            else:
                size = _parse_content_length(
                    r.headers)
                if size is not None:
                    return size, (
                        "HEAD Content-Length %d"
                        % size)
                notes.append(
                    "HEAD carried no positive "
                    "Content-Length")
    except Exception as e:
        notes.append("HEAD failed: %r" % (e,))
    if deadline_hit():
        notes.append("soft deadline hit after the "
                     "HEAD step; ranged GET skipped-"
                     "with-reason")
        return None, "; ".join(notes)
    try:
        req = urllib.request.Request(
            url, headers={"User-Agent":
                           "igpu-inference-seat",
                           "Range": "bytes=0-0"})
        with hf_opener().open(
                req, timeout=NET_TIMEOUT_S) as r:
            _check_hf_url(
                r.geturl(), "HF ranged GET final URL")
            crange = None
            try:
                crange = r.headers.get(
                    "Content-Range")
            except Exception:
                crange = None
            if crange:
                tail = str(crange).rsplit(
                    "/", 1)[-1].strip()
                size = _positive_size(
                    int(tail) if tail.isdigit()
                    else None)
                if size is not None:
                    return size, (
                        "ranged GET Content-Range "
                        "total %d (body not read)"
                        % size)
            size = _parse_content_length(r.headers)
            if size is not None:
                return size, (
                    "ranged GET Content-Length %d "
                    "(body not read)" % size)
            notes.append(
                "ranged GET carried no positive "
                "Content-Length / Content-Range")
            # Body is deliberately never read;
            # leaving the with block closes the
            # response and aborts the transfer.
    except Exception as e:
        notes.append("ranged GET failed: %r" % (e,))
    return None, "; ".join(notes) or "no HEAD size"


def _name_passes_size_filters(name):
    """True when a GGUF path passes every
    size-independent download filter (no
    fragment marker, not split, tiny-class by
    name) -- the files worth a HEAD probe."""
    base = name.rsplit("/", 1)[-1]
    low = (base + " " + name).lower()
    if any(m in low for m in FRAGMENT_MARKERS):
        return False
    if re.search(r"-[0-9]+-of-[0-9]+", low):
        return False
    return bool(TINY_NAME_RE.search(base.lower()))


def hf_repo_files(repo):
    """(files, detail): the repo's GGUF siblings
    from HF API metadata, each {rfilename, size,
    size_source, size_detail} with size a
    positive int or None and size_source one of
    'tree' / 'head' / 'api-siblings' / 'none'
    recording WHERE the size came from. The
    /api/models siblings carry no usable size
    for the download repos, so sizes are filled
    from the HF tree endpoint first, then per
    file by HEAD on the resolve URL (the first
    verified hit wins). No positive size
    anywhere is NOT papered over: size stays
    None with size_source 'none' and callers
    fail closed on it."""
    if deadline_hit():
        return None, ("HF metadata for %s aborted: "
                      "soft deadline hit at "
                      "hf_repo_files entry; repo "
                      "skipped-with-reason" % repo)
    url = HF_API_BASE + repo
    try:
        req = urllib.request.Request(
            url, headers={"User-Agent":
                          "igpu-inference-seat",
                          "Accept": "application/json"})
        with hf_opener().open(
                req, timeout=NET_TIMEOUT_S) as r:
            _check_hf_url(
                r.geturl(), "HF metadata final URL")
            if getattr(r, "status", None) != 200:
                return None, ("HF metadata for %s: "
                              "HTTP %s"
                              % (repo,
                                 getattr(r, "status",
                                         None)))
            data = json.loads(
                r.read().decode("utf-8"))
    except Exception as e:
        return None, ("HF metadata for %s failed: %r"
                      % (repo, e))
    if not isinstance(data, dict) \
            or not isinstance(data.get("siblings"),
                              list):
        return None, ("HF metadata for %s malformed: "
                      "no siblings list" % repo)
    files = []
    for sib in data["siblings"]:
        if not isinstance(sib, dict):
            continue
        name = sib.get("rfilename") or ""
        if not name.lower().endswith(".gguf"):
            continue
        size = _positive_size(sib.get("size"))
        if size is None:
            lfs = sib.get("lfs")
            if isinstance(lfs, dict):
                size = _positive_size(
                    lfs.get("size"))
        files.append({
            "rfilename": name, "size": size,
            "size_source": ("api-siblings"
                            if size is not None
                            else "none"),
            "size_detail": ("api/models siblings "
                            "size" if size is not None
                            else "no positive size in "
                            "api/models siblings")})
    if deadline_hit():
        return None, ("HF metadata for %s aborted: "
                      "soft deadline hit after the "
                      "metadata fetch, before the "
                      "tree fetch; repo aborted "
                      "(recorded), download moves "
                      "on / fails closed" % repo)
    # Size source 1: the HF tree endpoint (its
    # entries carry a real size). First verified
    # hit wins: a positive tree size replaces a
    # missing siblings size and is recorded as
    # the source.
    tree_sizes, tree_detail = hf_tree_sizes(repo)
    if tree_sizes:
        for f in files:
            tsize = tree_sizes.get(f["rfilename"])
            if tsize is not None:
                f["size"] = tsize
                f["size_source"] = "tree"
                f["size_detail"] = (
                    "HF tree endpoint size %d"
                    % tsize)
    # Size source 2: per-file HEAD on the resolve
    # URL, only for files still sizeless that
    # pass every other download filter. Deadline-
    # gated per file and hard-capped at
    # HEAD_PROBE_MAX_PER_REPO probes per repo:
    # capped files are recorded as skipped
    # evidence (size stays None, so callers fail
    # closed on them), and a deadline hit aborts
    # THIS repo (returns None, recorded) exactly
    # like the chunk gate in download_tiny_model.
    head_probes = 0
    head_skipped = []
    for f in files:
        if f["size"] is not None:
            continue
        if not _name_passes_size_filters(
                f["rfilename"]):
            continue
        if deadline_hit():
            return None, (
                "HF metadata for %s aborted: soft "
                "deadline hit inside the per-file "
                "HEAD loop after %d probe(s); repo "
                "aborted (recorded), download "
                "moves on / fails closed; files "
                "already sized are discarded with "
                "the repo" % (repo, head_probes))
        if head_probes >= HEAD_PROBE_MAX_PER_REPO:
            f["size_detail"] = (
                "head probe skipped-with-reason: "
                "per-repo HEAD probe cap "
                "HEAD_PROBE_MAX_PER_REPO=%d "
                "reached; tree: %s"
                % (HEAD_PROBE_MAX_PER_REPO,
                   tree_detail))
            head_skipped.append(f["rfilename"])
            continue
        head_probes += 1
        hsize, hdetail = hf_head_size(
            repo, f["rfilename"])
        if hsize is not None:
            f["size"] = hsize
            f["size_source"] = "head"
            f["size_detail"] = hdetail
        else:
            f["size_detail"] = (
                "tree: %s; head: %s"
                % (tree_detail, hdetail))
    return files, ("ok (tree: %s; head_probes=%d; "
                   "head_cap_skipped=%s; sources: %s)"
                   % (tree_detail, head_probes,
                      head_skipped,
                      [(f["rfilename"],
                        f["size_source"])
                       for f in files]))


def pick_hf_file(repo, files,
                 require_nonthinking=False):
    """Choose ONE downloadable file from a repo's
    metadata, or (None, reason). Mechanical:
    single-file (no split '-NNNNN-of-NNNNN'),
    no fragment marker, tiny-class name, size
    known and within [MIN, MAX]_DOWNLOAD_BYTES;
    Q4_K_M preferred, then smallest. With
    require_nonthinking=True (the attempt-6
    fallback route), a file must ALSO classify
    'non-thinking' by classify_model's explicit
    name rule; thinking and unknown files are
    rejected with the reason recorded."""
    cands = []
    reasons = []
    for f in files or []:
        name = f["rfilename"]
        base = name.rsplit("/", 1)[-1]
        low = (base + " " + name).lower()
        if any(m in low for m in FRAGMENT_MARKERS):
            reasons.append("%s: fragment marker" % name)
            continue
        if require_nonthinking \
                and not is_nonthinking_model_name(base):
            reasons.append(
                "%s: not non-thinking by the "
                "classification rule (class=%s); "
                "the fallback route accepts only "
                "genuinely non-thinking files"
                % (name, classify_model(base)))
            continue
        if re.search(r"-[0-9]+-of-[0-9]+", low):
            reasons.append("%s: split file" % name)
            continue
        if not TINY_NAME_RE.search(base.lower()):
            reasons.append(
                "%s: not tiny-class by name" % name)
            continue
        if f["size"] is None:
            reasons.append(
                "%s: no positive size from tree "
                "or HEAD (size_source=none; %s)"
                % (name, f.get("size_detail", "")))
            continue
        if f["size"] < MIN_DOWNLOAD_BYTES \
                or f["size"] > MAX_DOWNLOAD_BYTES:
            reasons.append(
                "%s: size %d (size_source=%s) "
                "outside the bounded [%d, %d] "
                "download range"
                % (name, f["size"],
                   f.get("size_source", "none"),
                   MIN_DOWNLOAD_BYTES,
                   MAX_DOWNLOAD_BYTES))
            continue
        cands.append(f)
    if not cands:
        return None, ("no downloadable tiny GGUF in "
                      "%s (%s)"
                      % (repo, "; ".join(reasons[:8])
                         or "no GGUF siblings"))
    cands.sort(key=lambda f: (
        0 if not is_thinking_model_name(
            f["rfilename"]) else 1,
        0 if "q4_k_m" in f["rfilename"].lower() else 1,
        f["size"]))
    return cands[0], "ok"


def download_tiny_model(repos=None,
                        require_nonthinking=False):
    """Obtain a tiny loadable GGUF by the bounded
    download in the header. Returns
    (model_or_None, record): record carries every
    repo/file tried and the evidence. Never
    overwrites an existing file; a .part temp is
    cleaned on every abort path; the downloaded
    file must match the metadata size exactly and
    pass the GGUF magic/header + token_embd
    verification, or it is removed and the route
    fails closed. repos defaults to
    HF_MODEL_REPOS; the attempt-6 non-thinking
    fallback passes HF_NONTHINKING_REPOS with
    require_nonthinking=True, which additionally
    requires the picked file AND the verified
    downloaded file (name + GGUF arch metadata)
    to classify 'non-thinking' by
    classify_model's explicit rule -- a file
    that turns out thinking or unknown is
    rejected (a fresh download is removed; an
    existing file is left untouched and simply
    not reused), fail closed."""
    if repos is None:
        repos = HF_MODEL_REPOS
    record = {"attempted": True, "tried": [],
              "outcome": "",
              "require_nonthinking":
                  bool(require_nonthinking),
              "repos": list(repos)}
    try:
        DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        record["outcome"] = (
            "cannot create download dir %s: %r"
            % (DOWNLOAD_DIR, e))
        log("  download: %s" % record["outcome"])
        return None, record
    for repo in repos:
        if deadline_hit():
            record["tried"].append({
                "repo": repo,
                "outcome": "soft deadline hit; not tried"})
            break
        entry = {"repo": repo}
        files, detail = hf_repo_files(repo)
        if files is None:
            entry["outcome"] = detail
            record["tried"].append(entry)
            log("  download try %s: %s" % (repo, detail))
            continue
        chosen, why = pick_hf_file(
            repo, files,
            require_nonthinking=require_nonthinking)
        entry["siblings_seen"] = len(files)
        entry["metadata_detail"] = detail
        entry["file_sizes"] = [
            {"rfilename": f["rfilename"],
             "size": f["size"],
             "size_source": f.get(
                 "size_source", "none"),
             "size_detail": f.get("size_detail", "")}
            for f in files]
        if chosen is None:
            entry["outcome"] = why
            record["tried"].append(entry)
            log("  download try %s: %s" % (repo, why))
            continue
        rel = chosen["rfilename"]
        expected = chosen["size"]
        dst = DOWNLOAD_DIR / rel.rsplit("/", 1)[-1]
        entry["file"] = rel
        entry["expected_bytes"] = expected
        entry["size_source"] = chosen.get(
            "size_source", "none")
        entry["size_detail"] = chosen.get(
            "size_detail", "")
        entry["destination"] = str(dst)
        log("  download try %s: %s (%d bytes, "
            "size_source=%s) -> %s"
            % (repo, rel, expected,
               entry["size_source"], dst))
        if dst.is_file():
            have = file_size_or_none(dst)
            if have == expected:
                ok, vdetail = gguf_token_embd_check(dst)
                if ok and require_nonthinking:
                    arch, adetail = gguf_arch_of(dst)
                    cls = classify_model(dst.name, arch)
                    entry["classification"] = cls
                    entry["arch_evidence"] = adetail
                    if cls != "non-thinking":
                        ok = False
                        vdetail = (
                            "non-thinking fallback "
                            "gate: existing file "
                            "classifies %r by name + "
                            "arch metadata (%s), not "
                            "'non-thinking'; not "
                            "reused (left untouched, "
                            "never overwritten)"
                            % (cls, adetail))
                if ok:
                    entry["outcome"] = (
                        "existing file re-verified and "
                        "reused: %s" % vdetail)
                    record["tried"].append(entry)
                    record["outcome"] = entry["outcome"]
                    return {"path": str(dst),
                            "name": dst.name,
                            "bytes": have}, record
                entry["outcome"] = (
                    "existing file at %s has the "
                    "expected size but failed GGUF "
                    "verification (%s); not "
                    "overwriting it (fail closed for "
                    "this file)" % (dst, vdetail))
            else:
                entry["outcome"] = (
                    "existing file at %s has size %s "
                    "!= metadata size %d; not "
                    "overwriting it (fail closed for "
                    "this file)" % (dst, have, expected))
            record["tried"].append(entry)
            log("  download try %s: %s"
                % (repo, entry["outcome"]))
            continue
        url = (HF_RESOLVE_BASE + repo + "/resolve/main/"
               + urllib.parse.quote(rel))
        tmp_path = dst.with_name(dst.name + ".part")
        written = 0
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent":
                              "igpu-inference-seat"})
            with hf_opener().open(
                    req, timeout=NET_TIMEOUT_S) as r, \
                    open(tmp_path, "wb") as out:
                _check_hf_url(
                    r.geturl(), "HF download final URL")
                clen = r.headers.get("Content-Length")
                entry["download_content_length"] = clen
                disagreement = \
                    _content_length_disagreement(
                        clen, expected)
                if disagreement is not None:
                    # Raise, never return inside the
                    # with block: the except handler
                    # below owns .part cleanup. A
                    # size disagreement fails this
                    # file closed; the per-repo loop
                    # then moves to the next repo.
                    raise GGUFError(
                        "%s (size_source=%s); "
                        "aborting download"
                        % (disagreement,
                           entry["size_source"]))
                while True:
                    if deadline_hit():
                        raise GGUFError(
                            "soft deadline reached "
                            "during download")
                    chunk = r.read(DOWNLOAD_CHUNK)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > expected:
                        raise GGUFError(
                            "download exceeded the "
                            "metadata size (%d > %d)"
                            % (written, expected))
                    out.write(chunk)
        except Exception as e:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except Exception:
                pass
            entry["outcome"] = "download failed: %r" % (e,)
            record["tried"].append(entry)
            log("  download try %s: %s"
                % (repo, entry["outcome"]))
            continue
        if written != expected:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except Exception:
                pass
            entry["outcome"] = (
                "download size mismatch: got %d, "
                "expected %d" % (written, expected))
            record["tried"].append(entry)
            log("  download try %s: %s"
                % (repo, entry["outcome"]))
            continue
        if dst.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass
            entry["outcome"] = (
                "destination appeared during the "
                "download; not overwriting: %s" % dst)
            record["tried"].append(entry)
            log("  download try %s: %s"
                % (repo, entry["outcome"]))
            continue
        os.replace(str(tmp_path), str(dst))
        ok, vdetail = gguf_token_embd_check(dst)
        if ok and require_nonthinking:
            arch, adetail = gguf_arch_of(dst)
            cls = classify_model(dst.name, arch)
            entry["classification"] = cls
            entry["arch_evidence"] = adetail
            if cls != "non-thinking":
                ok = False
                vdetail = (
                    "non-thinking fallback gate: "
                    "downloaded file classifies %r "
                    "by name + arch metadata (%s), "
                    "not 'non-thinking'; failing "
                    "closed (file removed below)"
                    % (cls, adetail))
        if not ok:
            # Remove the unverified file so it never
            # sits in the staging folder unverified
            # or blocks a future run.
            try:
                if dst.exists():
                    dst.unlink()
            except Exception:
                pass
            entry["outcome"] = (
                "downloaded file failed GGUF "
                "verification (file removed): %s"
                % vdetail)
            record["tried"].append(entry)
            log("  download try %s: %s"
                % (repo, entry["outcome"]))
            continue
        entry["outcome"] = (
            "downloaded + verified: %s" % vdetail)
        record["tried"].append(entry)
        record["outcome"] = entry["outcome"]
        log("  download OK: %s" % entry["outcome"])
        return {"path": str(dst), "name": dst.name,
                "bytes": expected}, record
    record["outcome"] = (
        "no HF repo yielded a verified tiny GGUF "
        "(see tried list)")
    log("  download: %s" % record["outcome"])
    return None, record


def inventory_llama_binaries():
    """Bounded search of LLAMA_TREES for llama-cli
    executables. Returns a list of paths (deduped,
    fork tree first). llama-server executables are
    recorded as seen-but-unused: this job starts
    no server, by design."""
    hits = []
    seen_servers = []
    searched = []
    for tree in LLAMA_TREES:
        searched.append({"tree": str(tree),
                         "present": tree.is_dir()})
        if not tree.is_dir():
            continue
        top = tree / "llama-cli.exe"
        if top.is_file():
            hits.append(top)
        srv = tree / "llama-server.exe"
        if srv.is_file():
            seen_servers.append(str(srv))
        count = 0
        for p in tree.rglob("llama-cli.exe"):
            if p not in hits:
                hits.append(p)
            count += 1
            if count > 40:
                break
    log("  llama-cli candidates: %s"
        % [str(h) for h in hits])
    if seen_servers:
        log("  llama-server executables seen but "
            "NOT used (this job starts no server): %s"
            % seen_servers)
    return hits, searched, seen_servers


def parse_device_lines(out):
    """Parse --list-devices output into records:
    {id, backend, name, raw}. Handles the common
    llama.cpp shapes, e.g.:
      'Vulkan0: AMD Radeon Graphics (12345 MiB)'
      '  ROCm0: AMD Radeon Graphics, 12345 MiB'
      'ggml_vulkan: Vulkan0 ...'
    A line counts only if it carries an explicit
    backend token (Vulkan / ROCm / HIP / CUDA) AND
    an id token; anything else is kept as raw
    evidence by the caller, never as a device."""
    recs = []
    for raw in (out or "").splitlines():
        ln = raw.strip()
        m = re.search(
            r"(Vulkan|ROCm|HIP|CUDA)\s*([0-9]+)\s*[:\]]?\s*(.*)",
            ln)
        if not m:
            continue
        backend = m.group(1)
        dev_id = "%s%s" % (backend, m.group(2))
        rest = (m.group(3) or "").strip(" :,-")
        name = rest
        # Trim trailing parenthetical / memory info.
        name = re.split(r"\(|,", name)[0].strip()
        recs.append({"id": dev_id, "backend": backend,
                     "name": name, "raw": ln})
    return recs


def flag_present_in_help(help_text, flag):
    """Token-boundary flag verification: True
    only if the exact flag token appears in the
    binary's --help text, not preceded or
    followed by a flag-name character -- so
    '--reasoning-budgetary' never verifies
    '--reasoning-budget'. Pure function."""
    if not help_text or not flag:
        return False
    pat = (r"(?<![A-Za-z0-9_-])" + re.escape(flag)
           + r"(?![A-Za-z0-9_-])")
    return re.search(pat, help_text) is not None


def select_thinking_disable_args(help_text,
                                 model_is_thinking):
    """Choose the thinking-disable generation
    args for one arm, from THAT binary's own
    --help text. Pure function; returns
    (args, status, detail):
      * model not thinking-class: ([], 'not-
        needed', ...) -- no disable required.
      * '--reasoning-budget' verifies on a token
        boundary: (['--reasoning-budget', '0'],
        'verified', ...) -- a zero reasoning
        budget is the direct generation flag.
      * else '--chat-template-kwargs' verifies:
        (['--chat-template-kwargs',
        '{"enable_thinking":false}'], 'verified',
        ...) -- the Qwen3-class chat-template
        switch for thinking off.
      * else: ([], 'fail-closed', ...) -- the
        caller MUST record the arm not-run; a
        thinking model is never run undisabled.
    """
    if not model_is_thinking:
        return [], "not-needed", (
            "model is not thinking-class by name; "
            "no thinking-disable flag required")
    if flag_present_in_help(help_text,
                            "--reasoning-budget"):
        return ["--reasoning-budget", "0"], \
            "verified", (
                "--reasoning-budget verified on a "
                "token boundary in this binary's "
                "--help; running with reasoning "
                "budget 0 (thinking off)")
    if flag_present_in_help(
            help_text, "--chat-template-kwargs"):
        return ["--chat-template-kwargs",
                '{"enable_thinking":false}'], \
            "verified", (
                "--chat-template-kwargs verified on "
                "a token boundary in this binary's "
                "--help; running with chat-template "
                "kwarg enable_thinking=false "
                "(thinking off)")
    return [], "fail-closed", (
        "thinking-class model, but neither "
        "--reasoning-budget nor "
        "--chat-template-kwargs verifies on a "
        "token boundary in this binary's --help; "
        "failing closed: the arm is recorded "
        "not-run rather than running a thinking "
        "model undisabled")


def help_has_device_flag(exe):
    rc, out = run_capture(exe, ["--help"],
                          HELP_TIMEOUT_S,
                          cwd=exe.parent)
    body = out or ""
    has_dev = flag_present_in_help(body, "--device")
    has_ngl = ("--gpu-layers" in body
               or "-ngl" in body)
    return {"rc": rc, "has_device_flag": has_dev,
            "has_ngl": has_ngl,
            "help_excerpt": body[:600],
            "help_text": body[:8000]}


def any_thinking_disable_verifies(binaries):
    """Attempt-6 fallback trigger probe: check
    the --help of the first ROUTE_MAX_BINARIES
    inventoried binaries (the same cap the
    arms' route verification uses) for a
    thinking-disable flag that verifies on a
    token boundary. Returns (verifies_bool,
    evidence_list). Deadline-gated per binary;
    a binary whose --help cannot be read is
    recorded as not verifying, with the
    evidence. This probe only READS --help
    output; route verification (device line +
    --device pin) still happens per arm,
    unchanged."""
    evidence = []
    for exe in (binaries or [])[:ROUTE_MAX_BINARIES]:
        if deadline_hit():
            evidence.append({
                "binary": str(exe),
                "outcome": ("soft deadline hit "
                            "before this binary's "
                            "--help could be "
                            "checked; recorded as "
                            "not verifying, "
                            "skipped-with-reason")})
            break
        info = help_has_device_flag(exe)
        _a, status, detail = \
            select_thinking_disable_args(
                info.get("help_text", ""), True)
        entry = {"binary": str(exe),
                 "help_rc": info.get("rc"),
                 "disable_status": status,
                 "detail": detail}
        evidence.append(entry)
        log("  thinking-disable probe %s: %s"
            % (exe, status))
        if status == "verified":
            return True, evidence
    return False, evidence


# ---------------- torch probe child ----------------
# Runs INSIDE a candidate venv (torch available).
# Enumerates every HIP device BY NAME + arch and
# reports whether gfx1036 is among them, and under
# what name. It computes NOTHING: enumeration is
# evidence for the ROCm arm's name matching, and
# the generation route still has to verify on its
# own --list-devices. NOTE: embedded verbatim as
# PROBE_CODE; it must never contain a
# triple-single-quote sequence or a
# triple-double-quote sequence.

PROBE_CODE = r'''
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def main():
    out_path = sys.argv[1]
    rec = {"status": "not-run", "devices": []}
    try:
        import torch
    except Exception as e:
        rec["status"] = "import-error"
        rec["error"] = "%r" % (e,)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
        print("PROBE-RESULT " + json.dumps(
            {"status": "import-error"}), flush=True)
        return 0
    rec["torch_version"] = torch.__version__
    try:
        rec["hip_version"] = torch.version.hip
    except Exception:
        rec["hip_version"] = "unavailable"
    try:
        rec["cuda_available"] = bool(
            torch.cuda.is_available())
    except Exception as e:
        rec["cuda_available"] = False
        rec["error"] = "%r" % (e,)
    if rec.get("cuda_available"):
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            arch = getattr(p, "gcnArchName", "") or ""
            rec["devices"].append({
                "index": i, "name": p.name,
                "arch": arch,
                "arch_base": arch.split(":")[0],
                "total_bytes": int(p.total_memory)})
            print("  device %d: %s arch %s"
                  % (i, p.name, arch), flush=True)
        rec["status"] = "enumerated"
    else:
        rec["status"] = "no-device"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    print("PROBE-RESULT " + json.dumps(
        {"status": rec["status"],
         "devices": len(rec["devices"])}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def probe_venvs(run_dir):
    """Run the probe child in each candidate venv
    via subprocess.run only. Returns (records,
    igpu_torch_name_or_None): the name torch gives
    the gfx1036 device in the first venv that
    enumerates it."""
    records = []
    igpu_name = None
    if deadline_hit():
        rec = {"stage": "torch-probe",
               "status": "not-run",
               "outcome": ("soft deadline hit at "
                           "probe_venvs entry; the "
                           "whole torch-probe stage "
                           "was skipped-with-reason "
                           "and no venv was probed")}
        records.append(rec)
        log("  probe: NOT-RUN -- %s" % rec["outcome"])
        return records, None
    for v in CANDIDATE_VENVS:
        if deadline_hit():
            rec = {"venv": str(v),
                   "status": "not-run",
                   "outcome": ("soft deadline hit "
                               "before this venv "
                               "could be probed; "
                               "skipped-with-reason")}
            records.append(rec)
            log("  probe %s: NOT-RUN -- %s"
                % (v, rec["outcome"]))
            continue
        py = v / "Scripts" / "python.exe"
        rec = {"venv": str(v), "python": str(py),
               "python_present": py.is_file()}
        if not py.is_file():
            rec["status"] = "venv-missing"
            records.append(rec)
            log("  probe %s: venv python missing" % v)
            continue
        # A single shared child copy serves every
        # venv; only the interpreter differs.
        child = run_dir / "igpu_torch_probe.py"
        child.write_text(PROBE_CODE, encoding="utf-8")
        out_json = run_dir / ("probe-%s.json"
                              % (abs(hash(str(v))) % 100000))
        rc, out = run_capture(
            py, [child, out_json], PROBE_TIMEOUT_S,
            cwd=run_dir)
        for ln in (out or "").splitlines():
            log("  [probe %s] %s" % (v.name, ln))
        rec["rc"] = rc
        try:
            data = json.loads(Path(out_json).read_text(
                encoding="utf-8"))
            rec.update(data)
        except Exception as e:
            rec["status"] = "record-unreadable"
            rec["error"] = "%r" % (e,)
        records.append(rec)
        for d in rec.get("devices") or []:
            if d.get("arch_base") == TARGET_ARCH \
                    and igpu_name is None:
                igpu_name = d.get("name")
        log("  probe %s: status=%s devices=%s"
            % (v, rec.get("status"),
               len(rec.get("devices") or [])))
    return records, igpu_name


# ---------------- generation ----------------

def extract_generated_text(out, prompt):
    """Best-effort extraction of the generated
    text from llama-cli output: the text after the
    prompt echo, before timing / log lines. The
    correctness gate compares two runs extracted
    the same way, so a systematic extraction quirk
    cannot fake determinism out of differing raw
    logs -- timing lines are stripped first
    precisely so run-to-run timing noise never
    enters the comparison."""
    body = out or ""
    lines = []
    for ln in body.splitlines():
        low = ln.lower()
        if "llama_perf" in low or "eval time" in low \
                or "prompt eval time" in low \
                or "total time" in low \
                or "tokens per second" in low:
            continue
        if ln.startswith("build:") \
                or ln.startswith("main:") \
                or ln.startswith("llama_") \
                or ln.startswith("ggml_") \
                or ln.startswith("system_info"):
            continue
        lines.append(ln)
    text = "\n".join(lines)
    idx = text.rfind(prompt)
    if idx >= 0:
        text = text[idx + len(prompt):]
    # Drop a trailing end-of-turn marker if present.
    for marker in ("[end of text]", "<|im_end|>",
                   "<|endoftext|>"):
        if marker in text:
            text = text.split(marker)[0]
    return text.strip()


def parse_eval_toks(out):
    """llama-cli's own eval rate, when printed:
    'eval time = ... ms / N runs (... tokens per
    second)'. Returns (toks_or_None, evidence)."""
    for ln in (out or "").splitlines():
        low = ln.lower()
        if "eval time" in low and "prompt" not in low:
            m = re.search(
                r"([0-9]+(?:\.[0-9]+)?)\s*tokens per second",
                low)
            if m:
                return float(m.group(1)), ln.strip()[:200]
            m = re.search(
                r"eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*"
                r"([0-9]+)\s*runs", low)
            if m and float(m.group(1)) > 0:
                toks = int(m.group(2)) / (
                    float(m.group(1)) / 1000.0)
                return toks, ln.strip()[:200]
    return None, ""


def parse_generated_token_count(out):
    """The ACTUAL number of tokens llama-cli
    generated, from its own perf/output lines
    (B4 fix). llama-cli stops early on EOS, so
    the requested n_predict is never assumed.
    Sources, in order: the 'eval time = ... ms /
    N runs' perf line (N is the number of eval
    steps, i.e. generated tokens); an explicit
    'N tokens generated' / 'generated N tokens'
    line. Returns (count_or_None, evidence)."""
    for ln in (out or "").splitlines():
        low = ln.lower()
        if "eval time" in low and "prompt" not in low:
            m = re.search(
                r"eval time\s*=\s*[0-9.]+\s*ms\s*/\s*"
                r"([0-9]+)\s*runs", low)
            if m:
                return int(m.group(1)), ln.strip()[:200]
    for ln in (out or "").splitlines():
        low = ln.lower()
        m = re.search(
            r"([0-9]+)\s+tokens?\s+generated", low) \
            or re.search(
                r"generated\s+([0-9]+)\s+tokens?", low)
        if m:
            return int(m.group(1)), ln.strip()[:200]
    return None, ""


def run_generation(exe, dev_id, model_path, prompt,
                   n_predict, extra_args=None):
    """One one-shot llama-cli generation via
    subprocess.run. All layers offloaded to the
    pinned device id; greedy; fixed seed. The
    token cap (-n, at most N_PREDICT here) and
    GEN_TIMEOUT_S bound every call physically:
    a timeout is returned as this run's recorded
    outcome (rc None), never retried by this
    function. extra_args carries the verified
    thinking-disable args, if any. Returns a
    record dict (never raises)."""
    args = ["-m", str(model_path),
            "-p", prompt,
            "-n", str(n_predict),
            "--temp", "0", "--seed", str(SEED),
            "-c", str(CTX_SIZE),
            "--device", dev_id,
            "-ngl", "99",
            "--no-display-prompt"] \
        + list(extra_args or [])
    t0 = time.time()
    rc, out = run_capture(exe, args, GEN_TIMEOUT_S,
                          cwd=exe.parent)
    wall = time.time() - t0
    text = extract_generated_text(out, prompt)
    toks, toks_ev = parse_eval_toks(out)
    method = ""
    rate = None
    gen_count, gen_ev = parse_generated_token_count(out)
    upper_bound = None
    if toks is not None:
        rate = toks
        method = ("binary-reported eval rate: %s"
                  % toks_ev)
    elif rc == 0 and wall > 0 and text:
        # Fallback (B4 fix): use the ACTUAL
        # generated-token count parsed from the
        # binary's perf/output lines, never the
        # requested budget -- llama-cli stops
        # early on EOS. Actual/wall includes load
        # time, so it genuinely lower-bounds the
        # generation-only rate: a true floor.
        if gen_count is not None and gen_count > 0:
            rate = gen_count / wall
            method = ("wall-clock floor (actual "
                      "generated tokens %d / wall "
                      "incl. load; count parsed from "
                      "the binary's perf line: %s); "
                      "the binary printed no parseable "
                      "eval rate" % (gen_count, gen_ev))
        else:
            # Actual count undeterminable: the
            # budget/wall figure assumes all
            # n_predict tokens ran, so it can only
            # OVERSTATE the rate. It is recorded as
            # an upper-bound estimate, evidence
            # only: tg_toks stays None, so it is
            # excluded from the median and verdict.
            upper_bound = n_predict / wall
            method = ("wall-clock UPPER-BOUND "
                      "estimate (n_predict / wall "
                      "incl. load = %.4f tok/s), "
                      "evidence only and EXCLUDED "
                      "from the median and the "
                      "verdict: the actual generated-"
                      "token count could not be "
                      "determined from the binary's "
                      "output, and llama-cli may stop "
                      "early on EOS" % upper_bound)
    return {"rc": rc, "wall_s": round(wall, 3),
            "text": text, "tg_toks": rate,
            "rate_method": method,
            "generated_tokens": gen_count,
            "generated_tokens_evidence": gen_ev,
            "fallback_upper_bound_toks": upper_bound,
            "output_tail": (out or "")[-1200:]}


def measure_arm(arm_name, exe, dev_rec, model,
                thinking_info=None):
    """Correctness gate first, then the timed
    prompts, for ONE already-verified arm. Returns
    the arm record with a mechanical verdict.
    thinking_info (from find_arm_route) carries
    the --help-verified thinking-disable args for
    a thinking-class model: status 'fail-closed'
    records this arm NOT-RUN before any
    generation is attempted."""
    rec = {"arm": arm_name, "binary": str(exe),
           "device": dev_rec, "model": model["path"],
           "correctness": {}, "timings": [],
           "power": {"idle_w": "not-measured",
                     "load_w": "not-measured",
                     "note": ("power not-measured "
                              "for this arm (B1 "
                              "branch 2): no sensor "
                              "route can tie a "
                              "reading to gfx1036; "
                              "see the UNATTRIBUTED "
                              "samples if any were "
                              "taken")},
           "verdict": "walled",
           "verdict_reason": ""}
    tinfo = thinking_info or {
        "args": [], "status": "not-needed",
        "detail": "no thinking info supplied"}
    rec["thinking_disable"] = {
        "status": tinfo.get("status", ""),
        "args": list(tinfo.get("args") or []),
        "detail": tinfo.get("detail", ""),
        "model_is_thinking": bool(
            is_thinking_model_name(model["name"]))}
    if tinfo.get("status") == "fail-closed":
        rec["verdict_reason"] = (
            "not-run: %s" % tinfo.get("detail", ""))
        rec["load_success"] = False
        log("  arm %s: NOT-RUN (thinking gate) -- "
            "%s" % (arm_name, rec["verdict_reason"]))
        return rec
    gen_extra = list(tinfo.get("args") or [])
    log("--- arm %s: correctness gate (greedy, "
        "twice, prompt %r, n<=%d, timeout %ds) ---"
        % (arm_name, CORRECTNESS_PROMPT,
           CORRECTNESS_N, GEN_TIMEOUT_S))
    # B1 fix (branch 2): the sensor route cannot
    # tie a reading to the gfx1036 device verified
    # in this run, so this sample is kept only as
    # UNATTRIBUTED evidence; it is never published
    # as this arm's idle/load power.
    idle_w, idle_ev = sample_power_w()
    rec["power"]["unattributed_idle_sample"] = {
        "watts": idle_w, "evidence": idle_ev,
        "attribution": ("UNATTRIBUTED system-level "
                        "evidence only; not the "
                        "iGPU seat's power figure")}
    runs = []
    for k in (1, 2):
        if deadline_hit():
            rec["verdict_reason"] = (
                "soft deadline hit during the "
                "correctness gate")
            return rec
        r = run_generation(exe, dev_rec["id"],
                           model["path"],
                           CORRECTNESS_PROMPT,
                           CORRECTNESS_N, gen_extra)
        runs.append(r)
        log("  correctness run %d: rc=%s wall=%ss "
            "text=%r" % (k, r["rc"], r["wall_s"],
                         (r["text"] or "")[:120]))
    load_ok = all(r["rc"] == 0 for r in runs)
    nonempty = all(bool(r["text"]) for r in runs)
    deterministic = (len(runs) == 2
                     and runs[0]["text"] == runs[1]["text"]
                     and nonempty)
    rec["load_success"] = bool(load_ok and nonempty)
    rec["correctness"] = {
        "pass": bool(load_ok and deterministic),
        "load_ok_both_runs": load_ok,
        "nonempty_both_runs": nonempty,
        "deterministic": bool(deterministic),
        "run_texts": [r["text"] for r in runs],
        "run_rcs": [r["rc"] for r in runs],
        "run_timed_out": [
            "[TIMEOUT" in (r.get("output_tail") or "")
            for r in runs],
        "run_wall_s": [r["wall_s"] for r in runs]}
    if not rec["correctness"]["pass"]:
        rec["verdict_reason"] = (
            "correctness gate failed (load_ok=%s, "
            "nonempty=%s, deterministic=%s); timed "
            "numbers are withheld for this arm"
            % (load_ok, nonempty, deterministic))
        rec["withheld"] = (
            "no timed runs were attempted after the "
            "failed gate")
        log("  arm %s: correctness gate FAIL -- %s"
            % (arm_name, rec["verdict_reason"]))
        return rec
    log("  arm %s: correctness gate PASS" % arm_name)
    rates = []
    for i, prompt in enumerate(PROMPTS):
        if deadline_hit():
            rec["verdict_reason"] = (
                "soft deadline hit during the timed "
                "prompts after %d of %d completed"
                % (i, len(PROMPTS)))
            return rec
        progress(6 + i, TOTAL_STAGES,
                 "%s-timing-%d" % (arm_name, i + 1))
        r = run_generation(exe, dev_rec["id"],
                           model["path"], prompt,
                           N_PREDICT, gen_extra)
        rec["timings"].append({
            "prompt": prompt, "rc": r["rc"],
            "wall_s": r["wall_s"],
            "tg_toks": r["tg_toks"],
            "rate_method": r["rate_method"],
            "generated_tokens": r.get(
                "generated_tokens"),
            "fallback_upper_bound_toks": r.get(
                "fallback_upper_bound_toks"),
            "text_excerpt": (r["text"] or "")[:200]})
        log("  timing %d: rc=%s tg=%s (%s)"
            % (i + 1, r["rc"], r["tg_toks"],
               r["rate_method"]))
        if r["rc"] == 0 and r["tg_toks"]:
            rates.append(r["tg_toks"])
    # B1 fix (branch 2): this second sample is
    # taken after the timed runs finish, so it is
    # not even a during-generation sample; like
    # the first, it is UNATTRIBUTED evidence only.
    load_w, load_ev = sample_power_w()
    rec["power"]["unattributed_post_run_sample"] = {
        "watts": load_w, "evidence": load_ev,
        "attribution": ("UNATTRIBUTED system-level "
                        "evidence only, sampled "
                        "after the timed runs (not "
                        "during generation); not the "
                        "iGPU seat's power figure")}
    rec["power"]["idle_w"] = "not-measured"
    rec["power"]["load_w"] = "not-measured"
    rec["power"]["note"] = (
        "power not-measured for this arm: the "
        "available amdsmi/rocm-smi sensor route "
        "cannot tie a reading to the gfx1036 "
        "device verified in this run (its lines "
        "carry no per-device attribution usable "
        "here, and a line may belong to a discrete "
        "card), so no watt value is published as "
        "the iGPU seat's idle/load power; the "
        "sensor values are kept only as the "
        "clearly-labeled UNATTRIBUTED samples "
        "above")
    if len(rates) != len(PROMPTS):
        rec["verdict_reason"] = (
            "only %d of %d timed prompts produced a "
            "rate; the arm does not earn a speed "
            "verdict on partial data"
            % (len(rates), len(PROMPTS)))
        return rec
    rates_sorted = sorted(rates)
    median = rates_sorted[len(rates_sorted) // 2]
    rec["median_tg_toks"] = median
    rec["rates"] = rates
    if median >= VIABLE_TG_TOKS:
        rec["verdict"] = "seat viable"
        rec["verdict_reason"] = (
            "verified route, load success, "
            "correctness pass, median tg %.2f tok/s "
            ">= the %g tok/s bar stated in the header"
            % (median, VIABLE_TG_TOKS))
    else:
        rec["verdict"] = "viable-but-slow"
        rec["verdict_reason"] = (
            "verified route, load success, "
            "correctness pass, but median tg %.2f "
            "tok/s < the %g tok/s bar stated in the "
            "header" % (median, VIABLE_TG_TOKS))
    log("  arm %s verdict: %s (%s)"
        % (arm_name, rec["verdict"],
           rec["verdict_reason"]))
    return rec


def not_run_arm(arm_name, reason, searched):
    log("  arm %s: NOT-RUN -- %s" % (arm_name, reason))
    return {"arm": arm_name, "verdict": "walled",
            "verdict_reason": reason,
            "searched": searched,
            "correctness": {},
            "timings": [],
            "power": {"idle_w": "not-measured",
                      "load_w": "not-measured",
                      "note": ("arm not-run; no power "
                               "sampling attempted "
                               "for this arm")}}


def find_arm_route(arm_name, binaries, want_backend,
                   candidate_names,
                   model_is_thinking=False):
    """Verify ONE arm's route. want_backend is
    'Vulkan' or 'ROCm'. Returns (exe, dev_rec,
    evidence_list, thinking_info) or (None, None,
    evidence_list, thinking_info). A binary
    verifies only if: its --list-devices
    carries a line on the wanted backend naming
    the iGPU (names_match against candidate_names)
    with NO discrete needle on that line, AND its
    --help shows a device-selection flag. The
    thinking_info for the VERIFIED binary is
    computed from that same --help text via
    select_thinking_disable_args. At most
    ROUTE_MAX_BINARIES binaries are checked per
    arm (budget cap; the rest are recorded as
    skipped evidence)."""
    evidence = []
    thinking_info = {
        "args": [],
        "status": ("fail-closed" if model_is_thinking
                   else "not-needed"),
        "detail": ("no route verified for this "
                   "arm, so no binary --help was "
                   "available to verify a thinking-"
                   "disable flag against")}
    if deadline_hit():
        evidence.append({
            "outcome": ("not-run: soft deadline "
                        "hit at find_arm_route "
                        "entry for the %s arm; "
                        "route verification skipped-"
                        "with-reason, no binary was "
                        "checked" % arm_name)})
        log("  route check %s: NOT-RUN -- %s"
            % (arm_name, evidence[-1]["outcome"]))
        return None, None, evidence, thinking_info
    for exe in binaries[:ROUTE_MAX_BINARIES]:
        if deadline_hit():
            evidence.append({
                "binary": str(exe),
                "outcome": ("not-run: soft deadline "
                            "hit before this binary "
                            "could be checked; "
                            "skipped-with-reason")})
            log("  route check %s (%s): %s"
                % (exe, want_backend,
                   evidence[-1]["outcome"]))
            break
        entry = {"binary": str(exe)}
        rc, out = run_capture(exe, ["--list-devices"],
                              LISTDEV_TIMEOUT_S,
                              cwd=exe.parent)
        entry["list_devices_rc"] = rc
        entry["list_devices_output"] = (out or "")[:2000]
        recs = parse_device_lines(out)
        entry["parsed_devices"] = recs
        match = None
        for r in recs:
            if want_backend == "Vulkan" \
                    and r["backend"] != "Vulkan":
                continue
            if want_backend == "ROCm" \
                    and r["backend"] not in ("ROCm", "HIP"):
                continue
            if any(d in r["name"]
                   for d in DISCRETE_NEEDLES):
                entry.setdefault("rejected_lines", []).append(
                    "discrete needle on line: %s" % r["raw"])
                continue
            if names_match(r["name"], candidate_names):
                match = r
                break
        if match is None:
            entry["outcome"] = (
                "no %s device line naming the iGPU "
                "in this binary's --list-devices"
                % want_backend)
            evidence.append(entry)
            log("  route check %s (%s): %s"
                % (exe, want_backend, entry["outcome"]))
            continue
        if deadline_hit():
            entry["outcome"] = (
                "device line matched (%s) but the "
                "soft deadline was hit before "
                "--help could be checked; route NOT "
                "verified, skipped-with-reason"
                % match["raw"])
            evidence.append(entry)
            log("  route check %s (%s): %s"
                % (exe, want_backend, entry["outcome"]))
            return None, None, evidence, thinking_info
        helpinfo = help_has_device_flag(exe)
        # The stored evidence keeps only the
        # excerpt; the full help text is used
        # here, in this run, for the thinking-
        # disable verification and not stored.
        entry["help"] = {
            k: v for k, v in helpinfo.items()
            if k != "help_text"}
        if not helpinfo["has_device_flag"]:
            entry["outcome"] = (
                "device line matched (%s) but --help "
                "shows no --device flag to pin it; "
                "refusing to run unpinned"
                % match["raw"])
            evidence.append(entry)
            log("  route check %s (%s): %s"
                % (exe, want_backend, entry["outcome"]))
            continue
        entry["outcome"] = "verified"
        entry["device"] = match
        t_args, t_status, t_detail = \
            select_thinking_disable_args(
                helpinfo.get("help_text", ""),
                model_is_thinking)
        thinking_info = {"args": t_args,
                         "status": t_status,
                         "detail": t_detail}
        entry["thinking_disable"] = thinking_info
        evidence.append(entry)
        log("  route VERIFIED for %s arm: %s -> %s"
            % (arm_name, exe, match["raw"]))
        return exe, match, evidence, thinking_info
    if len(binaries) > ROUTE_MAX_BINARIES:
        evidence.append({
            "outcome": ("budget cap: %d further "
                        "binaries not checked for "
                        "this arm (ROUTE_MAX_"
                        "BINARIES=%d)"
                        % (len(binaries)
                           - ROUTE_MAX_BINARIES,
                           ROUTE_MAX_BINARIES))})
    return None, None, evidence, thinking_info


# ---------------- builder unit checks ----------------
# Offline checks for the tree/HEAD size fix,
# run ONLY via: python igpu-inference-seat.py
# --builder-unit-checks (never on a job run).
# The HF opener is stubbed, so no network, no
# download, and no file writes happen here.

def run_builder_unit_checks():
    results = []

    def record(name, ok, detail):
        results.append((name, bool(ok), detail))
        print("UNIT-CHECK %s: %s (%s)"
              % (name, "PASS" if ok else "FAIL",
                 detail), flush=True)

    class FakeResp:
        def __init__(self, url, body=b"",
                     headers=None, status=200):
            self._url = url
            self._body = body
            self.headers = headers or {}
            self.status = status

        def geturl(self):
            return self._url

        def read(self, n=-1):
            body, self._body = self._body, b""
            return body

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    good_name = "Qwen3-0.6B-Q4_K_M.gguf"
    good_size = 400 * 1024 * 1024
    api_body = json.dumps({"siblings": [
        {"rfilename": good_name}]}).encode("utf-8")

    def make_opener(tree_entries, head_headers):
        class StubOpener:
            def open(self, req, timeout=None):
                url = req.full_url \
                    if hasattr(req, "full_url") \
                    else str(req)
                method = req.get_method() \
                    if hasattr(req, "get_method") \
                    else "GET"
                if "/tree/" in url:
                    return FakeResp(
                        url, json.dumps(
                            tree_entries).encode(
                                "utf-8"))
                if "/resolve/" in url:
                    if method == "HEAD":
                        return FakeResp(
                            url, b"", head_headers)
                    return FakeResp(
                        url, b"x", head_headers)
                return FakeResp(url, api_body)
        return StubOpener()

    global hf_opener
    real_opener = hf_opener
    try:
        # 1. A tree entry with a positive size is
        # accepted as a candidate (source=tree).
        hf_opener = lambda: make_opener(
            [{"path": good_name, "size": good_size,
              "type": "file"}], {})
        files, _d = hf_repo_files("stub/repo")
        chosen, why = pick_hf_file("stub/repo",
                                   files)
        record("tree-positive-size-accepted",
               chosen is not None
               and chosen["size"] == good_size
               and chosen["size_source"] == "tree",
               "chosen=%s why=%s" % (
                   None if chosen is None else (
                       chosen["rfilename"],
                       chosen["size"],
                       chosen["size_source"]), why))
        # 2a. A tree entry with size 0 is
        # rejected (HEAD also yields nothing).
        hf_opener = lambda: make_opener(
            [{"path": good_name, "size": 0,
              "type": "file"}], {})
        files, _d = hf_repo_files("stub/repo")
        chosen, why = pick_hf_file("stub/repo",
                                   files)
        record("tree-zero-size-rejected",
               chosen is None and files
               and files[0]["size"] is None
               and files[0]["size_source"] == "none",
               "files=%s why=%s" % (files, why))
        # 2b. A tree entry with no size field is
        # rejected the same way.
        hf_opener = lambda: make_opener(
            [{"path": good_name, "type": "file"}],
            {})
        files, _d = hf_repo_files("stub/repo")
        chosen, why = pick_hf_file("stub/repo",
                                   files)
        record("tree-missing-size-rejected",
               chosen is None and files
               and files[0]["size"] is None
               and files[0]["size_source"] == "none",
               "files=%s why=%s" % (files, why))
        # 3. A HEAD Content-Length is parsed
        # (tree empty, so HEAD is the source).
        hf_opener = lambda: make_opener(
            [], {"Content-Length": str(good_size)})
        size, detail = hf_head_size("stub/repo",
                                    good_name)
        files, _d = hf_repo_files("stub/repo")
        chosen, why = pick_hf_file("stub/repo",
                                   files)
        record("head-content-length-parsed",
               size == good_size
               and chosen is not None
               and chosen["size_source"] == "head",
               "head=%s (%s); chosen=%s why=%s"
               % (size, detail,
                  None if chosen is None else (
                      chosen["size"],
                      chosen["size_source"]), why))
        # 4. A size disagreement fails closed:
        # the disagreement gate flags a download
        # Content-Length that differs from the
        # tree/HEAD size, and accepts a match.
        bad = _content_length_disagreement(
            str(good_size + 1), good_size)
        good = _content_length_disagreement(
            str(good_size), good_size)
        missing = _content_length_disagreement(
            None, good_size)
        record("size-disagreement-fails-closed",
               bad is not None
               and "disagreement" in bad
               and good is None
               and missing is None,
               "mismatch=%r match=%r missing=%r"
               % (bad, good, missing))
        # 5. Budget arithmetic (attempt-5): the
        # worst-case total fits under the soft
        # deadline, the target, and the agent cap.
        comps, total = worst_case_budget()
        stage_keys = ("lm_gate_s", "cim_s",
                      "gpu_state_both_s",
                      "inventory_verify_s",
                      "power_samples_both_s",
                      "torch_probe_s",
                      "route_both_s",
                      "generation_both_s")
        stage_sum = sum(comps[k] for k in stage_keys)
        record("budget-arithmetic-fits",
               stage_sum == 1345
               and comps["stage_sum_s"] == stage_sum
               and comps["soft_deadline_s"]
               == SOFT_DEADLINE_S
               and comps["max_single_call_overshoot_s"]
               == MAX_SINGLE_CALL_OVERSHOOT_S
               == 60
               and MAX_SINGLE_CALL_OVERSHOOT_S
               >= max(PROBE_TIMEOUT_S,
                      GEN_TIMEOUT_S, NET_TIMEOUT_S,
                      LISTDEV_TIMEOUT_S,
                      HELP_TIMEOUT_S)
               and total == SOFT_DEADLINE_S
               + MAX_SINGLE_CALL_OVERSHOOT_S
               and total == 1460
               and total == comps["honest_bound_s"]
               and total < 1500
               and total < 1836
               and total < 7200
               and comps["generation_both_s"]
               == 2 * RUNS_PER_ARM * GEN_TIMEOUT_S
               and GEN_TIMEOUT_S == 60
               and CORRECTNESS_N == 16
               and N_PREDICT == 32,
               "components=%s total=%d soft=%d "
               "stage_sum=%d overshoot=%d"
               % (comps, total, SOFT_DEADLINE_S,
                  stage_sum,
                  MAX_SINGLE_CALL_OVERSHOOT_S))
        # 6. Thinking-disable selection: verified
        # flags, token boundaries, fail-closed.
        a1, s1, _d1 = select_thinking_disable_args(
            "usage: --reasoning-budget N "
            "--device D", True)
        a2, s2, _d2 = select_thinking_disable_args(
            "usage: --chat-template-kwargs JSON "
            "--device D", True)
        a3, s3, _d3 = select_thinking_disable_args(
            "usage: --device D only", True)
        a4, s4, _d4 = select_thinking_disable_args(
            "usage: --reasoning-budgetary N", True)
        a5, s5, _d5 = select_thinking_disable_args(
            "usage: --device D only", False)
        record("thinking-disable-selection",
               a1 == ["--reasoning-budget", "0"]
               and s1 == "verified"
               and a2 == ["--chat-template-kwargs",
                          '{"enable_thinking":false}']
               and s2 == "verified"
               and a3 == [] and s3 == "fail-closed"
               and a4 == [] and s4 == "fail-closed"
               and a5 == [] and s5 == "not-needed",
               "rb=%s/%s kwargs=%s/%s none=%s "
               "lookalike=%s nonthinking=%s"
               % (a1, s1, a2, s2, s3, s4, s5))
        # 7. Thinking-name detection.
        record("thinking-name-detection",
               is_thinking_model_name(
                   "Qwen3-0.6B-Q4_K_M.gguf")
               and is_thinking_model_name(
                   "DeepSeek-R1-Distill-1.5B.gguf")
               and not is_thinking_model_name(
                   "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf")
               and not is_thinking_model_name(
                   "llama-3.2-1b-instruct.gguf"),
               "qwen3/deepseek-r1 thinking; "
               "qwen2.5/llama not")
        # 8. Download picker prefers a
        # non-thinking file over a thinking one.
        fake_files = [
            {"rfilename":
                 "Qwen3-0.6B-Q4_K_M.gguf",
             "size": good_size,
             "size_source": "tree",
             "size_detail": "stub"},
            {"rfilename":
                 "Qwen2.5-0.5B-Q4_K_M.gguf",
             "size": good_size,
             "size_source": "tree",
             "size_detail": "stub"}]
        chosen2, _w2 = pick_hf_file("stub/repo",
                                    fake_files)
        record("download-prefers-non-thinking",
               chosen2 is not None
               and chosen2["rfilename"].startswith(
                   "Qwen2.5"),
               "chosen=%s" % (
                   None if chosen2 is None
                   else chosen2["rfilename"],))
        # 9. HEAD-probe count cap: more sizeless
        # tiny files than the cap -> exactly
        # HEAD_PROBE_MAX_PER_REPO HEAD probes run;
        # the rest are recorded skipped-by-cap
        # with size still None (fail closed).
        many_names = [
            "tiny%02d-0.6B-Q4_K_M.gguf" % i
            for i in range(
                HEAD_PROBE_MAX_PER_REPO + 3)]
        many_body = json.dumps({"siblings": [
            {"rfilename": n}
            for n in many_names]}).encode("utf-8")
        head_calls = []

        class CapStubOpener:
            def open(self, req, timeout=None):
                url = req.full_url \
                    if hasattr(req, "full_url") \
                    else str(req)
                method = req.get_method() \
                    if hasattr(req, "get_method") \
                    else "GET"
                if "/tree/" in url:
                    return FakeResp(
                        url, json.dumps(
                            []).encode("utf-8"))
                if "/resolve/" in url:
                    if method == "HEAD":
                        head_calls.append(url)
                    return FakeResp(
                        url, b"", {
                            "Content-Length":
                                str(good_size)})
                return FakeResp(url, many_body)

        hf_opener = lambda: CapStubOpener()
        cap_files, cap_detail = hf_repo_files(
            "stub/repo")
        probed = [f for f in (cap_files or [])
                  if f["size_source"] == "head"]
        capped = [f for f in (cap_files or [])
                  if f["size"] is None
                  and "cap" in f["size_detail"]
                  and "skipped" in f["size_detail"]]
        record("head-probe-count-cap",
               cap_files is not None
               and len(head_calls)
               == HEAD_PROBE_MAX_PER_REPO
               and len(probed)
               == HEAD_PROBE_MAX_PER_REPO
               and len(capped) == 3
               and "head_cap_skipped" in cap_detail,
               "head_calls=%d probed=%d capped=%s "
               "detail=%s"
               % (len(head_calls), len(probed),
                  [f["rfilename"] for f in capped],
                  cap_detail))
        # 10. Classification rule (attempt-6):
        # explicit name/arch rule, fail closed
        # on conflicts and unknowns.
        record("classification-rule",
               classify_model(
                   "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf")
               == "non-thinking"
               and classify_model(
                   "qwen2.5-0.5b-instruct-q4_k_m.gguf",
                   "qwen2") == "non-thinking"
               and classify_model(
                   "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
                   "llama") == "non-thinking"
               and classify_model(
                   "Qwen3-0.6B-Q4_K_M.gguf")
               == "thinking"
               and classify_model(
                   "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
                   "qwen3") == "thinking"
               and classify_model(
                   "SomeTiny-0.5B-Q4_K_M.gguf")
               == "unknown"
               and not is_nonthinking_model_name(
                   "SomeTiny-0.5B-Q4_K_M.gguf")
               and is_nonthinking_model_name(
                   "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"),
               "qwen2.5/qwen2 + llama-3.2/llama "
               "non-thinking; qwen3 name or arch "
               "thinking; unmarked unknown (not "
               "non-thinking)")
        # 11. Fallback picker: with
        # require_nonthinking=True, thinking
        # and unknown files are rejected even
        # when smaller / Q4_K_M, and the
        # researched non-thinking file wins.
        nt_files = [
            {"rfilename":
                 "Qwen3-0.6B-Q4_K_M.gguf",
             "size": good_size - 1024,
             "size_source": "tree",
             "size_detail": "stub"},
            {"rfilename":
                 "Mystery-0.5B-Q4_K_M.gguf",
             "size": good_size - 2048,
             "size_source": "tree",
             "size_detail": "stub"},
            {"rfilename":
                 "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
             "size": good_size,
             "size_source": "tree",
             "size_detail": "stub"}]
        chosen_nt, _wnt = pick_hf_file(
            "stub/repo", nt_files,
            require_nonthinking=True)
        chosen_any, _wa = pick_hf_file(
            "stub/repo", nt_files[:1])
        record("fallback-picker-requires-nonthinking",
               chosen_nt is not None
               and chosen_nt["rfilename"].startswith(
                   "Qwen2.5")
               and chosen_any is not None,
               "fallback chosen=%s; unrestricted "
               "chosen=%s"
               % (None if chosen_nt is None
                  else chosen_nt["rfilename"],
                  None if chosen_any is None
                  else chosen_any["rfilename"]))
        # 12. Fallback trigger conditions
        # (pure): thinking model + no verified
        # disable -> True; every other
        # combination -> False.
        think_model = {"name": "Qwen3-0.6B-Q4_K_M.gguf"}
        nt_model = {
            "name": "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"}
        record("nonthinking-fallback-trigger",
               needs_nonthinking_fallback(
                   think_model, False) is True
               and needs_nonthinking_fallback(
                   think_model, True) is False
               and needs_nonthinking_fallback(
                   nt_model, False) is False
               and needs_nonthinking_fallback(
                   None, False) is False
               and needs_nonthinking_fallback(
                   {}, False) is False,
               "thinking+unverified=True; "
               "thinking+verified / non-thinking / "
               "no-model all False")
        # 13. Our-build tree inclusion: the
        # from-source build's bin folder is in
        # LLAMA_TREES by its exact path, and the
        # non-thinking repo list carries the
        # researched repos in order.
        tree_strs = [str(t) for t in LLAMA_TREES]
        our_bin = (r"D:\YourProject\llama-cpp-build"
                   r"\build-rocm-hip-fwd1\bin")
        record("our-build-tree-and-nt-repos",
               our_bin in tree_strs
               and any("llama-cpp-build" in s
                       and "build-rocm" not in s
                       for s in tree_strs)
               and HF_NONTHINKING_REPOS == [
                   "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
                   "bartowski/Qwen2.5-0.5B-Instruct-GGUF",
                   "bartowski/Llama-3.2-1B-Instruct-GGUF",
                   "lmstudio-community/Llama-3.2-1B-Instruct-GGUF"]
               and all(
                   not is_thinking_model_name(r)
                   for r in HF_NONTHINKING_REPOS),
               "trees=%s nt_repos=%s"
               % (tree_strs, HF_NONTHINKING_REPOS))
        # 14. GGUF arch metadata parse: a
        # minimal synthetic GGUF (arch qwen2,
        # one token_embd tensor) is written to
        # a temp file under the OS temp dir,
        # read back through gguf_arch_of +
        # gguf_token_embd_check, classified,
        # and deleted immediately.
        import tempfile
        arch_ok = False
        arch_detail = ""
        try:
            def _s(x):
                b = x.encode("utf-8")
                return struct.pack("<Q", len(b)) + b
            blob = b"GGUF" + struct.pack("<I", 3)
            blob += struct.pack("<Q", 1)
            blob += struct.pack("<Q", 1)
            blob += _s("general.architecture")
            blob += struct.pack("<I", _T_STRING)
            blob += _s("qwen2")
            blob += _s("token_embd.weight")
            blob += struct.pack("<I", 2)
            blob += struct.pack("<Q", 4)
            blob += struct.pack("<Q", 4)
            blob += struct.pack("<I", 0)
            blob += struct.pack("<Q", 0)
            with tempfile.NamedTemporaryFile(
                    suffix=".gguf",
                    delete=False) as tf:
                tf.write(blob)
                tpath = tf.name
            try:
                arch, adetail = gguf_arch_of(tpath)
                tok_ok, _td = gguf_token_embd_check(
                    tpath)
                arch_ok = (arch == "qwen2"
                           and tok_ok
                           and classify_model(
                               "x.gguf", arch)
                           == "non-thinking")
                arch_detail = adetail
            finally:
                os.unlink(tpath)
        except Exception as e:
            arch_detail = "synthetic GGUF failed: %r" % (e,)
        record("gguf-arch-metadata-parse",
               arch_ok, arch_detail)
    finally:
        hf_opener = real_opener
    failed = [r for r in results if not r[1]]
    print("UNIT-CHECKS total=%d passed=%d failed=%d"
          % (len(results),
             len(results) - len(failed), len(failed)),
          flush=True)
    return 1 if failed else 0


# ---------------- parent main ----------------

def main():
    global GPU_STATE_START
    log("=== iGPU INFERENCE SEAT: integrated GPU "
        "(%s) -- item E6, off-label, dual-stack ==="
        % TARGET_ARCH)
    log("  Question: can the iGPU serve as a "
        "dedicated always-on seat for a tiny model "
        "(wake-word / routing / triage class)? Both "
        "stacks (ROCm/HIP and Vulkan) are tried in "
        "one job, each independently route-verified; "
        "verdict bars are stated in the file header "
        "before any measurement.")
    progress(0, TOTAL_STAGES, "start")
    summary = {"item": "E6", "status": "not-run",
               "verdict": "not-run",
               "target_arch": TARGET_ARCH,
               "gpu_state_start": GPU_STATE_START,
               "gpu_state_end": ("unavailable: GPU "
                                 "clock/power end "
                                 "sample not taken yet"),
               "lm_gate": "",
               "model": {},
               "model_rule": "",
               "judgment_call": "",
               "rocm_arm": {},
               "vulkan_arm": {},
               "gguf_exclusions": [],
               "model_download": {"attempted": False,
                                  "tried": [],
                                  "outcome": ("not "
                                              "attempted")},
               "thinking_disable_probe": [],
               "nonthinking_fallback": {
                   "triggered": False,
                   "outcome": "not evaluated yet"},
               "model_download_nonthinking_fallback": {
                   "attempted": False,
                   "tried": [],
                   "outcome": "not attempted"},
               "ship": None,
               "catalog_entry": None,
               "catalog_candidate": None}

    def finish(status, verdict):
        summary["status"] = status
        summary["verdict"] = verdict
        summary["gpu_state_start"] = GPU_STATE_START
        if deadline_hit():
            summary["gpu_state_end"] = (
                "unavailable: soft deadline hit at "
                "finish() entry; the end GPU clock/"
                "power sample was skipped-with-"
                "reason and not taken")
            log("  GPU clock/power (end): %s"
                % summary["gpu_state_end"])
        else:
            summary["gpu_state_end"] = \
                log_gpu_state("end")
        summary["run_dir"] = str(RUN_DIR)
        emit_result(summary)
        progress(TOTAL_STAGES, TOTAL_STAGES, "done")
        log("=== iGPU INFERENCE SEAT DONE ===")
        return 0

    # ---- stage 1: LM Studio gate (fail-closed) ----
    lm_status, lm_detail = lm_loaded_models()
    summary["lm_gate"] = "%s: %s" % (lm_status, lm_detail)
    if lm_status != "clear":
        verdict = ("walled: LM Studio gate: %s: %s"
                   % (lm_status, lm_detail))
        log("ABORT: %s" % verdict)
        summary["gpu_state_start"] = (
            "unavailable: run aborted at the LM "
            "Studio gate before GPU state sampling")
        summary["gpu_state_end"] = (
            "unavailable: run aborted at the LM "
            "Studio gate before GPU state sampling")
        summary["status"] = ("aborted"
                             if lm_status == "loaded"
                             else "blocked")
        summary["verdict"] = verdict
        emit_result(summary)
        return 0
    log("  LM Studio gate: clear (no model loaded)")
    progress(1, TOTAL_STAGES, "lm-gate-clear")

    # ---- stage 2: env header + GPU state start ----
    adapters = registry_display_adapters()
    cim_lines, cim_detail = driver_via_cim()
    env = print_env_header(adapters, cim_lines,
                           cim_detail)
    summary["environment"] = env
    GPU_STATE_START = log_gpu_state("start")
    summary["gpu_state_start"] = GPU_STATE_START
    progress(2, TOTAL_STAGES, "env-header-done")

    try:
        RUN_DIR.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        return finish(
            "blocked",
            "walled: cannot create run dir %s: %r"
            % (RUN_DIR, e))

    if deadline_hit():
        return finish(
            "blocked",
            "walled: soft deadline (%ds) hit before "
            "any inventory ran" % SOFT_DEADLINE_S)

    # ---- stage 3: inventories + model selection ----
    log("--- GGUF inventory ---")
    ggufs, gguf_searched = inventory_ggufs()
    summary["gguf_inventory"] = ggufs
    summary["gguf_roots_searched"] = gguf_searched
    model, rule, judgment, exclusions = \
        select_model(ggufs)
    summary["gguf_exclusions"] = exclusions
    if model is None:
        # No eligible on-disk model: the one
        # bounded download route (see header).
        log("--- tiny-model download (no eligible "
            "on-disk model) ---")
        dl_model, dl_record = download_tiny_model()
        summary["model_download"] = dl_record
        if dl_model is not None:
            model = dl_model
            rule = ("no eligible on-disk GGUF; "
                    "bounded download obtained a "
                    "verified tiny GGUF: %s"
                    % dl_record.get("outcome", ""))
            judgment = ""
        else:
            rule = ("%s; bounded download also "
                    "failed: %s"
                    % (rule,
                       dl_record.get("outcome", "")))
    summary["model_rule"] = rule
    summary["judgment_call"] = judgment
    if judgment:
        log("  %s" % judgment)
    if model is not None:
        summary["model"] = model
        log("  model selected: %s (%s bytes) -- %s"
            % (model["path"], model["bytes"], rule))
    else:
        log("  model selection: NONE -- %s" % rule)
    log("--- llama binary inventory ---")
    binaries, trees_searched, servers_seen = \
        inventory_llama_binaries()
    summary["llama_trees_searched"] = trees_searched
    summary["llama_servers_seen_unused"] = servers_seen
    # ---- attempt-6 non-thinking fallback ----
    # Trigger (needs_nonthinking_fallback):
    # the selected model is thinking-class AND
    # no candidate binary verifies a thinking-
    # disable flag in its own --help. Then ONE
    # bounded non-thinking download is tried
    # under every existing download gate; on
    # success it replaces the seat model, on
    # failure the thinking model is kept and
    # the arms fail closed as in attempt 5.
    summary["nonthinking_fallback"] = {
        "triggered": False,
        "outcome": "not triggered"}
    if model is not None \
            and is_thinking_model_name(model["name"]) \
            and not deadline_hit():
        verifies, probe_ev = \
            any_thinking_disable_verifies(binaries)
        summary["thinking_disable_probe"] = probe_ev
        if needs_nonthinking_fallback(model, verifies):
            summary["nonthinking_fallback"] = {
                "triggered": True,
                "outcome": ("thinking-class seat "
                            "model and no candidate "
                            "binary verified a "
                            "thinking-disable flag; "
                            "fallback download "
                            "attempted")}
            log("--- non-thinking fallback download "
                "(thinking model, no verified "
                "thinking-disable flag) ---")
            fb_model, fb_record = download_tiny_model(
                repos=HF_NONTHINKING_REPOS,
                require_nonthinking=True)
            summary["model_download_nonthinking_fallback"] = \
                fb_record
            if fb_model is not None:
                model = fb_model
                rule = ("attempt-6 non-thinking "
                        "fallback: the on-disk "
                        "seat model was thinking-"
                        "class and no candidate "
                        "binary verified a thinking-"
                        "disable flag, so a verified "
                        "NON-THINKING tiny GGUF was "
                        "downloaded instead: %s"
                        % fb_record.get("outcome", ""))
                judgment = ("NON-THINKING FALLBACK: "
                            "the seat model is the "
                            "downloaded non-thinking "
                            "model %s, not the "
                            "on-disk thinking model; "
                            "its numbers describe the "
                            "non-thinking tiny class "
                            "the seat question names."
                            % fb_model["name"])
                summary["model"] = model
                summary["model_rule"] = rule
                summary["judgment_call"] = judgment
                log("  %s" % judgment)
                log("  fallback model selected: %s "
                    "(%s bytes)"
                    % (model["path"], model["bytes"]))
            else:
                summary["nonthinking_fallback"]["outcome"] = (
                    "fallback download failed (%s); "
                    "the original thinking model is "
                    "kept and each arm fails closed "
                    "unless its own binary verifies "
                    "a thinking-disable flag"
                    % fb_record.get("outcome", ""))
                log("  non-thinking fallback: %s"
                    % summary["nonthinking_fallback"]["outcome"])
    progress(3, TOTAL_STAGES, "inventory-done")

    # ---- stage 4: torch probe (ROCm evidence) ----
    log("--- torch probe: enumerate gfx1036 ---")
    if deadline_hit():
        probe_records = [{
            "stage": "torch-probe",
            "status": "not-run",
            "outcome": ("soft deadline hit at "
                        "stage 4 (torch probe) "
                        "entry; stage skipped-with-"
                        "reason, no venv probed")}]
        torch_igpu_name = None
        log("  torch probe: NOT-RUN -- %s"
            % probe_records[0]["outcome"])
    else:
        probe_records, torch_igpu_name = \
            probe_venvs(RUN_DIR)
    summary["torch_probes"] = probe_records
    log("  torch-seen iGPU name: %s" % torch_igpu_name)
    progress(4, TOTAL_STAGES, "torch-probe-done")

    # Match basis for --list-devices (B2 fix):
    # when a torch-probe gfx1036 name exists it is
    # the SOLE basis for earning any number. Only
    # with no torch name may the CIM/registry
    # fallback serve, and then only names
    # POSITIVELY identified as the integrated
    # adapter. All inventoried adapter names are
    # recorded as evidence either way.
    inventory_names = igpu_name_candidates(
        adapters, cim_lines)
    positive_names, positive_evidence = \
        positively_identified_igpu_names(
            adapters, cim_lines)
    if torch_igpu_name:
        candidate_names = [torch_igpu_name]
        name_basis = ("torch-probe gfx1036 name "
                      "(sole match basis): %r"
                      % torch_igpu_name)
    elif positive_names:
        candidate_names = list(positive_names)
        name_basis = ("no torch gfx1036 name; "
                      "CIM/registry fallback basis = "
                      "adapter(s) positively "
                      "identified as integrated: %s"
                      % positive_names)
    else:
        candidate_names = []
        name_basis = ("no torch gfx1036 name and no "
                      "CIM/registry adapter could be "
                      "positively identified as the "
                      "integrated GPU; failing closed "
                      "(both arms walled below)")
    summary["igpu_candidate_names"] = candidate_names
    summary["igpu_name_basis"] = name_basis
    summary["igpu_adapter_inventory_names"] = \
        inventory_names
    summary["igpu_positive_identification"] = \
        positive_evidence
    log("  iGPU name basis: %s" % name_basis)
    log("  iGPU candidate names for device-list "
        "matching: %s" % candidate_names)
    log("  adapter names recorded as inventory "
        "evidence only: %s" % inventory_names)

    if model is None:
        reason = ("model: %s" % rule)
        searched_model = {
            "gguf_roots": gguf_searched,
            "gguf_count": len(ggufs),
            "gguf_exclusions": exclusions,
            "model_download":
                summary.get("model_download", {})}
        summary["rocm_arm"] = not_run_arm(
            "rocm", reason, searched_model)
        summary["vulkan_arm"] = not_run_arm(
            "vulkan", reason, searched_model)
        return finish(
            "done",
            "walled: no usable tiny model "
            "(%s); both arms not-run for the model "
            "reason, with the GGUF inventory, the "
            "exclusion evidence, and the download "
            "attempts as evidence" % rule)
    if not candidate_names:
        reason = ("the iGPU's name could not be "
                  "positively established: no torch-"
                  "probe gfx1036 name, and no "
                  "registry/CIM adapter positively "
                  "identified as the integrated GPU "
                  "(see igpu_positive_identification "
                  "in the record); failing closed "
                  "rather than guessing a device name")
        summary["rocm_arm"] = not_run_arm(
            "rocm", reason, {"torch_probes": probe_records})
        summary["vulkan_arm"] = not_run_arm(
            "vulkan", reason, {"torch_probes": probe_records})
        return finish(
            "done",
            "walled: %s; both arms not-run" % reason)
    if not binaries:
        reason = ("no llama-cli executable found in "
                  "any searched tree, so neither stack "
                  "has a generation route to verify")
        searched = {"trees": trees_searched}
        summary["rocm_arm"] = not_run_arm(
            "rocm", reason, searched)
        summary["vulkan_arm"] = not_run_arm(
            "vulkan", reason, searched)
        return finish(
            "done",
            "walled: %s; both arms not-run" % reason)

    # ---- stage 5: ROCm/HIP arm ----
    progress(5, TOTAL_STAGES, "rocm-route-check")
    log("--- ROCm/HIP arm: route verification ---")
    model_thinking = is_thinking_model_name(
        model["name"])
    summary["model_is_thinking"] = model_thinking
    if deadline_hit():
        rocm_exe, rocm_dev = None, None
        rocm_ev = [{
            "outcome": ("not-run: soft deadline "
                        "hit at the ROCm arm's "
                        "route-verification entry; "
                        "skipped-with-reason")}]
        rocm_tinfo = {
            "args": [],
            "status": ("fail-closed" if model_thinking
                       else "not-needed"),
            "detail": ("route verification not "
                       "run: soft deadline at arm "
                       "entry")}
    else:
        rocm_exe, rocm_dev, rocm_ev, rocm_tinfo = \
            find_arm_route(
                "rocm", binaries, "ROCm",
                candidate_names, model_thinking)
    if rocm_exe is None and deadline_hit():
        summary["rocm_arm"] = not_run_arm(
            "rocm",
            "soft deadline hit at / during route "
            "verification; arm not-run, skipped-"
            "with-reason (see route_evidence)",
            {"route_evidence": rocm_ev,
             "torch_igpu_name": torch_igpu_name})
    elif rocm_exe is None:
        torch_note = (
            "torch enumerated gfx1036 as %r in at "
            "least one venv, but no ROCm llama-cli "
            "route verified; torch enumeration alone "
            "earns no generation number"
            % torch_igpu_name) if torch_igpu_name else (
            "no venv's torch enumerated gfx1036 "
            "either (see torch_probes)")
        summary["rocm_arm"] = not_run_arm(
            "rocm",
            "no verified ROCm/HIP generation route "
            "to the iGPU. %s" % torch_note,
            {"route_evidence": rocm_ev,
             "torch_igpu_name": torch_igpu_name})
    elif deadline_hit():
        summary["rocm_arm"] = not_run_arm(
            "rocm",
            "soft deadline hit after route "
            "verification, before measuring",
            {"route_evidence": rocm_ev})
    else:
        arm = measure_arm("rocm", rocm_exe, rocm_dev,
                          model, rocm_tinfo)
        arm["route_evidence"] = rocm_ev
        arm["torch_igpu_name"] = torch_igpu_name
        summary["rocm_arm"] = arm
    progress(6, TOTAL_STAGES, "rocm-arm-done")

    # ---- stage 6: Vulkan arm ----
    log("--- Vulkan arm: route verification ---")
    if deadline_hit():
        vk_exe, vk_dev = None, None
        vk_ev = [{
            "outcome": ("not-run: soft deadline "
                        "hit at the Vulkan arm's "
                        "route-verification entry; "
                        "skipped-with-reason")}]
        vk_tinfo = {
            "args": [],
            "status": ("fail-closed" if model_thinking
                       else "not-needed"),
            "detail": ("route verification not "
                       "run: soft deadline at arm "
                       "entry")}
    else:
        vk_exe, vk_dev, vk_ev, vk_tinfo = \
            find_arm_route(
                "vulkan", binaries, "Vulkan",
                candidate_names, model_thinking)
    if vk_exe is None and deadline_hit():
        summary["vulkan_arm"] = not_run_arm(
            "vulkan",
            "soft deadline hit at / during route "
            "verification; arm not-run, skipped-"
            "with-reason (see route_evidence)",
            {"route_evidence": vk_ev})
    elif vk_exe is None:
        summary["vulkan_arm"] = not_run_arm(
            "vulkan",
            "no verified Vulkan generation route to "
            "the iGPU: no binary's --list-devices "
            "names the iGPU as a Vulkan device (see "
            "the searched evidence)",
            {"route_evidence": vk_ev})
    elif deadline_hit():
        summary["vulkan_arm"] = not_run_arm(
            "vulkan",
            "soft deadline hit after route "
            "verification, before measuring",
            {"route_evidence": vk_ev})
    else:
        arm = measure_arm("vulkan", vk_exe, vk_dev,
                          model, vk_tinfo)
        arm["route_evidence"] = vk_ev
        summary["vulkan_arm"] = arm
    progress(7, TOTAL_STAGES, "vulkan-arm-done")

    # ---- overall verdict (mechanical) ----
    verdicts = {}
    for key in ("rocm_arm", "vulkan_arm"):
        verdicts[key] = (summary.get(key) or {}).get(
            "verdict", "walled")
    if "seat viable" in verdicts.values():
        which = [k for k, v in verdicts.items()
                 if v == "seat viable"]
        overall = (
            "seat viable via %s: the iGPU (%s) can "
            "hold an always-on tiny-model seat; "
            "per-arm verdicts: rocm=%s, vulkan=%s"
            % (", ".join(which), TARGET_ARCH,
               verdicts["rocm_arm"],
               verdicts["vulkan_arm"]))
        status = "done"
    elif "viable-but-slow" in verdicts.values():
        which = [k for k, v in verdicts.items()
                 if v == "viable-but-slow"]
        overall = (
            "viable-but-slow via %s: the iGPU seat "
            "works but under the %g tok/s bar; "
            "per-arm verdicts: rocm=%s, vulkan=%s"
            % (", ".join(which), VIABLE_TG_TOKS,
               verdicts["rocm_arm"],
               verdicts["vulkan_arm"]))
        status = "done"
    else:
        overall = (
            "walled: neither stack earned the seat "
            "on this run; rocm: %s; vulkan: %s"
            % ((summary.get("rocm_arm") or {}).get(
                   "verdict_reason", "not-run"),
               (summary.get("vulkan_arm") or {}).get(
                   "verdict_reason", "not-run")))
        status = "done"
    progress(8, TOTAL_STAGES, "verdict-done")
    return finish(status, overall)


if __name__ == "__main__":
    if "--builder-unit-checks" in sys.argv:
        sys.exit(run_builder_unit_checks())
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        try:
            emit_result({
                "item": "E6", "status": "blocked",
                "verdict": ("walled: parent crashed "
                            "with an unhandled "
                            "exception (see job "
                            "output traceback)"),
                "gpu_state_start": GPU_STATE_START,
                "gpu_state_end": (
                    "unavailable: parent crashed "
                    "before the end GPU clock/power "
                    "state could be sampled")})
        except Exception:
            print("RESULT_JSON status=blocked "
                  "verdict=walled: parent crash "
                  "handler failed", flush=True)
        sys.exit(0)
