# vulkan-quant-ab.py
#
# Joe Link job: BACKEND A/B on the RX 5700 XT --
# Vulkan + GGUF quant vs ROCm + GGUF quant, SAME
# model file, SAME card. Answers: for serving a
# small model FROM the 5700 XT, which llama.cpp
# backend path generates tokens faster?
#
# Arms (llama-bench, -p 128 -n 64, default reps,
# -ngl 99 both arms; pp128 and tg64 captured):
#   V Vulkan: fork build llama-bench
#      (D:\YourProject\moe-arm2\fork, has
#      ggml-vulkan.dll), device restricted to the
#      5700 XT via -sm none -dev <VulkanN>, where
#      VulkanN is matched BY NAME from the fork's
#      own --list-devices output.
#   R ROCm: lemonade b1392 llama-bench (HIP-only
#      build), HIP_VISIBLE_DEVICES set to the index
#      whose device name matches "5700" per the
#      lemonade build's own --list-devices. The
#      bench output banner is ALSO checked for
#      "5700"; if it names another card, the arm's
#      numbers are discarded and reported as such.
#
# Device indexes are NEVER assumed. If the 5700 XT
# cannot be isolated on an arm, that arm fails
# honestly (reported, no numbers invented) and the
# job still exits 0.
#
# Model: first existing of the two candidates
# below (both fit the 5700 XT's 8 GB with KV
# room). The Qwen3-VL file is loaded WITHOUT its
# mmproj (llama-bench never loads an mmproj).
#
# Gates: if LM Studio reports a loaded model,
# abort before any run (clean negative, exit 0) --
# a loaded Q-tip would compete for VRAM/bandwidth
# and poison the comparison. Each arm is
# subprocess-time-boxed at 600 s; a timed-out or
# crashed arm is reported as such, never retried
# silently. Stdlib only. No downloads, no
# installs, no writes outside this job's log.
#
# ASCII only.
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

FORK = Path(r"D:\YourProject\moe-arm2\fork")
FORK_CLI = FORK / "llama-cli.exe"
FORK_BENCH = FORK / "llama-bench.exe"
LEM = Path(r"D:\YourProject\moe-arm2\lemonade-b1392\build")
LEM_CLI = LEM / "llama-cli.exe"
LEM_BENCH = LEM / "llama-bench.exe"
MODEL_CANDIDATES = [
    Path(r"C:\Users\coryo\.cache\huggingface\hub"
         r"\models--unsloth--Qwen3.5-4B-MTP-GGUF"
         r"\snapshots"
         r"\86835bf9949e4d14d6860f7910b1340ad4f271a9"
         r"\Qwen3.5-4B-UD-Q4_K_XL.gguf"),
    Path(r"C:\Users\coryo\.lmstudio\models"
         r"\lmstudio-community"
         r"\Qwen3-VL-8B-Instruct-GGUF"
         r"\Qwen3-VL-8B-Instruct-Q4_K_M.gguf"),
]
LM_BASE = "http://127.0.0.1:1298"
ARM_TIMEOUT = 600
PROBE_TIMEOUT = 60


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


def run_capture(exe, args, timeout_s, cwd=None, env=None):
    try:
        p = subprocess.run([str(exe)] + args,
                           capture_output=True, text=True,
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


def parse_bench(out):
    """Extract (pp128, tg64) t/s from llama-bench's
    markdown table. The t/s cell is the last cell of
    the row and reads 'mean +- std'; take the first
    float in that cell."""
    pp = tg = None
    for line in out.splitlines():
        if "|" not in line:
            continue
        cells = [c.strip() for c in line.split("|")]
        cells = [c for c in cells if c]
        if not cells:
            continue
        joined = " ".join(cells)
        m = re.search(r"([\d]+\.[\d]+)", cells[-1])
        if not m:
            continue
        if "pp128" in joined:
            pp = float(m.group(1))
        elif "tg64" in joined:
            tg = float(m.group(1))
    return pp, tg


def log_tail(out, n=25):
    for line in out.strip().splitlines()[-n:]:
        log("    %s" % line.rstrip())


# ---------------- ARM V: Vulkan (fork) ----------------

def probe_fork_help():
    for exe, tag in ((FORK_BENCH, "llama-bench"),
                     (FORK_CLI, "llama-cli")):
        if not exe.is_file():
            continue
        rc, out = run_capture(exe, ["--help"], PROBE_TIMEOUT,
                              cwd=FORK)
        log("--- fork %s --help rc=%s (device lines)"
            % (tag, rc))
        shown = 0
        for line in out.splitlines():
            low = line.lower()
            if ("dev" in low or "split" in low) and shown < 12:
                log("    %s" % line.rstrip())
                shown += 1


def list_fork_devices():
    rc, out = run_capture(FORK_CLI, ["--list-devices"],
                          PROBE_TIMEOUT, cwd=FORK)
    log("--- fork llama-cli --list-devices rc=%s" % rc)
    devs = {}
    for line in out.splitlines():
        if line.strip():
            log("    %s" % line.rstrip())
        m = re.match(r"\s*(Vulkan\d+):\s*(.+)", line)
        if m:
            devs[m.group(1)] = m.group(2).strip()
    return devs


def arm_vulkan(model):
    log("PROGRESS label=arms done=0 total=2 value=vulkan")
    res = {"arm": "V-vulkan", "device": None, "pp": None,
           "tg": None, "status": "not-run"}
    if not FORK_BENCH.is_file() or not FORK_CLI.is_file():
        res["status"] = "fork binaries missing in %s" % FORK
        log("  ARM V aborted: %s" % res["status"])
        return res
    probe_fork_help()
    devs = list_fork_devices()
    target = None
    for dev, name in devs.items():
        if "5700" in name:
            target = dev
            res["device"] = "%s: %s" % (dev, name)
            break
    if target is None:
        res["status"] = ("5700 XT not found in fork "
                         "Vulkan device list %s" % (devs,))
        log("  ARM V FAILED HONESTLY: %s" % res["status"])
        return res
    args = ["-m", str(model), "-p", "128", "-n", "64",
            "-ngl", "99", "-sm", "none", "-dev", target]
    log("--- ARM V cmd: %s %s"
        % (FORK_BENCH, " ".join(args)))
    rc, out = run_capture(FORK_BENCH, args, ARM_TIMEOUT,
                          cwd=FORK)
    log_tail(out)
    log("    arm V rc=%s" % rc)
    res["pp"], res["tg"] = parse_bench(out)
    if rc is None:
        res["status"] = "timed out after %ds" % ARM_TIMEOUT
    elif rc != 0:
        res["status"] = "bench exited rc=%s" % rc
    elif res["tg"] is None:
        res["status"] = "no tg64 row parsed from output"
    else:
        res["status"] = "ok"
        if "5700" not in out:
            log("  NOTE: bench output does not itself "
                "name the 5700; isolation rests on "
                "-dev %s from the name-matched device "
                "list." % target)
    return res


# ---------------- ARM R: ROCm (lemonade) ----------------

def list_lem_devices(env=None):
    """Parse the lemonade build's --list-devices into
    {index:int -> name}. Lines look like
    'ROCm0: AMD Radeon RX 5700 XT (8176 MiB)'."""
    rc, out = run_capture(LEM_CLI, ["--list-devices"],
                          PROBE_TIMEOUT, cwd=LEM, env=env)
    devs = {}
    for line in out.splitlines():
        m = re.match(r"\s*[A-Za-z]+(\d+):\s*(.+)", line)
        if m and ("Radeon" in m.group(2)
                  or "Graphics" in m.group(2)):
            devs[int(m.group(1))] = m.group(2).strip()
    return rc, devs, out


def find_hip_index():
    """Return (index, how) for the 5700 XT, or
    (None, reason). Never assumes an index."""
    if not LEM_CLI.is_file():
        return None, "lemonade llama-cli missing"
    rc, devs, out = list_lem_devices()
    log("--- lemonade llama-cli --list-devices rc=%s"
        % rc)
    for line in out.splitlines():
        if line.strip():
            log("    %s" % line.rstrip())
    for idx, name in sorted(devs.items()):
        if "5700" in name:
            # Confirm isolation: with only this index
            # visible, the sole listed device must be
            # the 5700.
            env = dict(os.environ,
                       HIP_VISIBLE_DEVICES=str(idx))
            rc2, devs2, _ = list_lem_devices(env=env)
            names2 = list(devs2.values())
            if len(names2) == 1 and "5700" in names2[0]:
                return idx, ("--list-devices name match "
                             "+ HIP_VISIBLE_DEVICES "
                             "isolation re-check")
            log("  isolation re-check for index %d "
                "unexpected: %s" % (idx, devs2))
            return idx, ("--list-devices name match "
                         "(isolation re-check "
                         "inconclusive: %s)" % (devs2,))
    # Fallback: probe indexes 0..2 under
    # HIP_VISIBLE_DEVICES; the index whose sole
    # visible device is the 5700 wins.
    for idx in (0, 1, 2):
        env = dict(os.environ,
                   HIP_VISIBLE_DEVICES=str(idx))
        rc2, devs2, _ = list_lem_devices(env=env)
        names2 = list(devs2.values())
        if len(names2) == 1 and "5700" in names2[0]:
            return idx, ("HIP_VISIBLE_DEVICES probe: "
                         "index %d isolates the 5700"
                         % idx)
    return None, ("no 5700 XT found in lemonade "
                  "device enumeration %s" % (devs,))


def run_lem_bench(model, idx):
    env = dict(os.environ,
               HIP_VISIBLE_DEVICES=str(idx))
    args = ["-m", str(model), "-p", "128", "-n", "64",
            "-ngl", "99"]
    log("--- ARM R cmd: HIP_VISIBLE_DEVICES=%d %s %s"
        % (idx, LEM_BENCH, " ".join(args)))
    rc, out = run_capture(LEM_BENCH, args, ARM_TIMEOUT,
                          cwd=LEM, env=env)
    log_tail(out)
    log("    arm R rc=%s" % rc)
    return rc, out


def arm_rocm(model):
    log("PROGRESS label=arms done=1 total=2 value=rocm")
    res = {"arm": "R-rocm", "device": None, "pp": None,
           "tg": None, "status": "not-run"}
    if not LEM_BENCH.is_file():
        res["status"] = "lemonade llama-bench missing"
        log("  ARM R aborted: %s" % res["status"])
        return res
    idx, how = find_hip_index()
    if idx is None:
        # Last resort per design: bench-banner check.
        # Try candidates in order; accept only an arm
        # whose own output names the 5700, discard
        # the numbers otherwise.
        log("  enumeration failed (%s); falling back "
            "to bench-banner probing" % how)
        for cand in (0, 1, 2):
            rc, out = run_lem_bench(model, cand)
            if "5700" in out:
                idx = cand
                how = ("bench-banner probe: index %d "
                       "output names the 5700" % cand)
                res["pp"], res["tg"] = parse_bench(out)
                res["device"] = ("HIP %d (banner-checked)"
                                  % cand)
                res["status"] = ("ok" if rc == 0
                                 and res["tg"] is not None
                                 else "bench rc=%s" % rc)
                return res
            log("  candidate %d output does not name "
                "the 5700 -- numbers discarded" % cand)
        res["status"] = ("5700 XT could not be "
                          "isolated on the ROCm arm "
                          "(%s)" % how)
        log("  ARM R FAILED HONESTLY: %s" % res["status"])
        return res
    log("  5700 XT HIP index: %d (%s)" % (idx, how))
    res["device"] = "HIP %d" % idx
    rc, out = run_lem_bench(model, idx)
    res["pp"], res["tg"] = parse_bench(out)
    if rc is None:
        res["status"] = "timed out after %ds" % ARM_TIMEOUT
    elif rc != 0:
        res["status"] = "bench exited rc=%s" % rc
    elif "5700" not in out:
        # The binary's own output does not confirm
        # the card -- discard rather than risk
        # reporting another card's numbers.
        res["status"] = ("DISCARDED: bench output "
                          "does not name the 5700 XT; "
                          "numbers not trusted")
        res["pp"] = res["tg"] = None
        log("  ARM R numbers discarded: output banner "
            "check failed")
    elif res["tg"] is None:
        res["status"] = "no tg64 row parsed from output"
    else:
        res["status"] = "ok"
    return res


# ---------------- main ----------------

def fmt(v):
    return "%.2f" % v if v is not None else "  --  "


def main():
    log("=== VULKAN vs ROCm QUANT A/B (5700 XT) ===")
    loaded = lm_loaded_models()
    if loaded:
        log("ABORT (clean negative): LM Studio has "
            "loaded models %s -- bench will not "
            "compete for VRAM." % (loaded,))
        log("=== A/B DONE (aborted) ===")
        return 0
    log("  LM Studio loaded models: %s"
        % ("API unreachable (logged, not blocking)"
           if loaded is None else "none"))
    model = None
    for cand in MODEL_CANDIDATES:
        if cand.is_file():
            model = cand
            break
        log("  model candidate missing: %s" % cand)
    if model is None:
        log("ABORT (clean negative): no candidate "
            "model file exists. Nothing benched.")
        log("=== A/B DONE (no model) ===")
        return 0
    log("  model (both arms): %s" % model)
    log("  settings: llama-bench -p 128 -n 64, "
        "default reps, -ngl 99")
    res_v = arm_vulkan(model)
    res_r = arm_rocm(model)
    log("PROGRESS label=arms done=2 total=2 value=done")
    log("=== COMPARISON (same model, same 5700 XT) ===")
    log("  arm        device                       "
        "pp128 t/s   tg64 t/s   status")
    for r in (res_v, res_r):
        log("  %-10s %-26s %10s %10s   %s"
            % (r["arm"], (r["device"] or "?")[:26],
               fmt(r["pp"]), fmt(r["tg"]), r["status"]))
    if (res_v["status"] == "ok" and res_r["status"] == "ok"
            and res_v["tg"] is not None
            and res_r["tg"] is not None):
        if res_v["tg"] > res_r["tg"]:
            log("VERDICT: Vulkan generates faster on "
                "the 5700 XT (tg64 %.2f vs %.2f t/s, "
                "%.2fx)."
                % (res_v["tg"], res_r["tg"],
                   res_v["tg"] / res_r["tg"]))
        elif res_r["tg"] > res_v["tg"]:
            log("VERDICT: ROCm generates faster on "
                "the 5700 XT (tg64 %.2f vs %.2f t/s, "
                "%.2fx)."
                % (res_r["tg"], res_v["tg"],
                   res_r["tg"] / res_v["tg"]))
        else:
            log("VERDICT: dead heat (tg64 %.2f t/s "
                "both arms)." % res_v["tg"])
    else:
        log("VERDICT: incomplete -- at least one arm "
            "produced no trusted tg64 (see statuses "
            "above). No winner claimed.")
    log("=== VULKAN vs ROCm QUANT A/B DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
