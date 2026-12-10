# vulkan-layer-split-bench.py
#
# Joe Link job: VULKAN LAYER-SPLIT MERGED-MODEL TEST
# (overnight queue item 4; research shortlist #2).
#
# Question: CAPACITY, not speed. Can a GGUF that does
# NOT fit the RX 9070 XT's 16 GB run at all by
# layer-splitting it across the 9070 XT (16 GB) +
# RX 5700 XT (8 GB) under llama.cpp's Vulkan backend
# (-sm layer)? The research report says this is the
# only single-model path that spans mixed-arch AMD
# cards on Windows today, and to expect a topology
# tax, never a speedup.
#
# Build choice (from job 20261209-005611
# vulkan-backend-check): the lemonade b1391/b1392
# builds are HIP-only (no ggml-vulkan.dll; their
# --list-devices shows ROCm devices only). The fork
# build at D:\YourProject\moe-arm2\fork carries
# ggml-vulkan.dll next to llama-cli.exe /
# llama-bench.exe, so this bench uses the fork.
#
# Model: Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf,
# 18.63 GB on disk -- larger than the 9070 XT's
# 16304 MiB, smaller than 16304+8176 MiB combined.
#
# Arms (llama-bench, -p 128 -n 64, 1 rep):
#   A control: -sm none, 9070 XT only. Expected to
#      fail to fit or spill -- that failure IS the
#      control result proving the model needs split.
#   B split:   -sm layer -dev <9070>,<5700>
#      -ts 2,1 -ngl 99. PASS = bench completes and
#      reports tok/s.
# Device ids are NOT hardcoded: the script first
# runs the fork llama-cli --list-devices, parses the
# Vulkan device list, and matches by card name.
# If Vulkan devices are not enumerated, or either
# card is missing, the job logs a clean negative and
# exits 0 having run no bench.
#
# Gates: if LM Studio reports a loaded model, abort
# before any run (clean negative, exit 0). Each arm
# is subprocess-time-boxed at 1500 s; the whole job
# stays far under the 7200 s agent cap.
# Nothing is installed, written, or killed; bench
# output goes to this job's log only.
#
# ASCII only.
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

FORK = Path(r"D:\YourProject\moe-arm2\fork")
CLI = FORK / "llama-cli.exe"
BENCH = FORK / "llama-bench.exe"
MODEL = Path(r"C:\Users\coryo\.lmstudio\models"
             r"\lmstudio-community"
             r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
             r"\Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf")
LM_BASE = "http://127.0.0.1:1298"
ARM_TIMEOUT = 1500


def log(msg):
    print(msg, flush=True)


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


def run_capture(exe, args, timeout_s):
    try:
        p = subprocess.run([str(exe)] + args,
                           capture_output=True, text=True,
                           timeout=timeout_s, cwd=str(FORK))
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


def list_vulkan_devices():
    rc, out = run_capture(CLI, ["--list-devices"], 60)
    log("--- fork llama-cli --list-devices rc=%s" % rc)
    devs = {}
    for line in out.splitlines():
        log("    %s" % line.rstrip())
        m = re.match(r"\s*(Vulkan\d+):\s*(.+)", line)
        if m:
            devs[m.group(1)] = m.group(2)
    return devs


def find_dev(devs, needle):
    for dev, name in devs.items():
        if needle in name:
            return dev
    return None


def run_arm(label, args):
    log("--- ARM %s: llama-bench %s" % (label, " ".join(args)))
    rc, out = run_capture(BENCH, args, ARM_TIMEOUT)
    tail = out.strip().splitlines()[-25:]
    for line in tail:
        log("    %s" % line.rstrip())
    log("    arm %s rc=%s" % (label, rc))
    return rc, out


def main():
    log("=== VULKAN LAYER-SPLIT BENCH ===")
    log("PROGRESS label=gate done=0 total=4 value=lm-check")
    loaded = lm_loaded_models()
    if loaded:
        log("ABORT (clean negative): LM Studio has loaded "
            "models %s -- bench will not compete for VRAM."
            % (loaded,))
        log("=== LAYER-SPLIT BENCH DONE (aborted) ===")
        return 0
    log("  LM Studio loaded models: %s"
        % ("API unreachable (logged, not blocking)"
           if loaded is None else "none"))
    if not MODEL.is_file():
        log("ABORT (clean negative): model missing: %s" % MODEL)
        return 0
    if not BENCH.is_file() or not CLI.is_file():
        log("ABORT (clean negative): fork binaries missing "
            "in %s" % FORK)
        return 0
    log("PROGRESS label=gate done=1 total=4 value=devices")
    devs = list_vulkan_devices()
    d9070 = find_dev(devs, "9070")
    d5700 = find_dev(devs, "5700")
    if not devs or d9070 is None or d5700 is None:
        log("CLEAN NEGATIVE: Vulkan enumeration did not "
            "yield both discrete cards (9070=%s, 5700=%s, "
            "devices=%s). No bench run."
            % (d9070, d5700, devs))
        log("=== LAYER-SPLIT BENCH DONE (no devices) ===")
        return 0
    log("  9070 XT = %s ; 5700 XT = %s" % (d9070, d5700))
    base = ["-m", str(MODEL), "-p", "128", "-n", "64",
            "-r", "1", "-ngl", "99"]
    log("PROGRESS label=bench done=2 total=4 value=control")
    rc_a, out_a = run_arm(
        "A-control-9070-only",
        base + ["-sm", "none", "-dev", d9070])
    log("PROGRESS label=bench done=3 total=4 value=split")
    rc_b, out_b = run_arm(
        "B-split-layer",
        base + ["-sm", "layer",
                "-dev", "%s,%s" % (d9070, d5700),
                "-ts", "2,1"])
    log("PROGRESS label=bench done=4 total=4 value=done")
    log("=== LAYER-SPLIT VERDICTS ===")
    log("  control (9070 only, 18.63 GB model): rc=%s"
        % rc_a)
    log("  split layer 2:1 across 9070+5700: rc=%s" % rc_b)
    if rc_b == 0:
        log("  RESULT: PASS -- model that does not fit "
            "the 9070 XT alone ran layer-split across "
            "both cards under Vulkan.")
    else:
        log("  RESULT: FAIL/CLEAN-NEGATIVE -- split arm "
            "did not complete; see arm output above.")
    log("=== VULKAN LAYER-SPLIT BENCH DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
