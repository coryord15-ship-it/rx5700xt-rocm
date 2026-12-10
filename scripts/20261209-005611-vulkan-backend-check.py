# vulkan-backend-check.py
#
# Joe Link job: READ-ONLY backend inventory for the
# Vulkan layer-split test (overnight queue item 4).
# Lists DLLs in the llama.cpp build dirs found by the
# Dec 9 llamacpp inventory (lemonade b1391 / b1392 and
# the fork dir), reports whether a Vulkan backend DLL
# (ggml-vulkan*.dll) is present in each, and captures
# llama-cli / llama-bench --help text so the exact
# split-mode / device / tensor-split flag spellings of
# THIS build are on record before the bench is built.
#
# Read-only: no model is loaded, no GPU compute runs,
# nothing is written on the PC except this job's own
# log. --help / --list-devices invocations are short
# and time-boxed.
#
# ASCII only.
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BUILD_DIRS = [
    Path(r"D:\YourProject\moe-arm2\lemonade-b1391\build"),
    Path(r"D:\YourProject\moe-arm2\lemonade-b1392\build"),
    Path(r"D:\YourProject\moe-arm2\fork"),
]
LM_VULKAN_GLOB = (r"C:\Users\coryo\.lmstudio\extensions"
                  r"\backends\llama.cpp-win-x86_64-vulkan-avx2-*")


def log(msg):
    print(msg, flush=True)


def run_capture(exe, args, timeout_s=30):
    try:
        p = subprocess.run([str(exe)] + args,
                           capture_output=True, text=True,
                           timeout=timeout_s)
        out = (p.stdout or "") + (p.stderr or "")
        return p.returncode, out
    except Exception as e:
        return None, "ERROR: %r" % (e,)


def main():
    log("=== VULKAN BACKEND CHECK (read-only) ===")
    total_steps = len(BUILD_DIRS) + 2
    step = 0
    for d in BUILD_DIRS:
        log("PROGRESS label=scan done=%d total=%d value=%s"
            % (step, total_steps, d.name))
        step += 1
        if not d.is_dir():
            log("--- %s : MISSING" % d)
            continue
        dlls = sorted(p.name for p in d.glob("*.dll"))
        log("--- %s : %d dlls" % (d, len(dlls)))
        for name in dlls:
            log("    %s" % name)
        vk = [n for n in dlls if "vulkan" in n.lower()]
        log("    VULKAN BACKEND: %s"
            % (", ".join(vk) if vk else "NONE"))
        rocm = [n for n in dlls
                if "hip" in n.lower() or "rocm" in n.lower()]
        log("    HIP/ROCM BACKEND: %s"
            % (", ".join(rocm) if rocm else "NONE"))
    # LM Studio vulkan backend dirs (glob, read-only)
    log("PROGRESS label=scan done=%d total=%d value=lmstudio"
        % (step, total_steps))
    step += 1
    import glob as globmod
    for d in sorted(globmod.glob(LM_VULKAN_GLOB)):
        names = sorted(p.name for p in Path(d).glob("*.dll"))
        vk = [n for n in names if "vulkan" in n.lower()]
        log("--- %s : %d dlls, vulkan: %s"
            % (d, len(names),
               ", ".join(vk) if vk else "NONE"))
    # Flag spellings from the newest lemonade build
    log("PROGRESS label=scan done=%d total=%d value=help"
        % (step, total_steps))
    cli = BUILD_DIRS[1] / "llama-cli.exe"
    if cli.is_file():
        rc, out = run_capture(cli, ["--help"])
        log("--- llama-cli --help rc=%s (b1392)" % rc)
        keep = ("split", "device", "tensor", "vulkan",
                "list-devices", "ngl", "gpu")
        for line in out.splitlines():
            low = line.lower()
            if any(k in low for k in keep):
                log("    %s" % line.rstrip())
        rc, out = run_capture(cli, ["--list-devices"])
        log("--- llama-cli --list-devices rc=%s" % rc)
        for line in out.splitlines():
            if line.strip():
                log("    %s" % line.rstrip())
    else:
        log("--- llama-cli.exe missing in b1392 build")
    log("PROGRESS label=scan done=%d total=%d value=done"
        % (total_steps, total_steps))
    log("=== VULKAN BACKEND CHECK DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
