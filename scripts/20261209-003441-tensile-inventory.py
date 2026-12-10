# tensile-inventory: read-only map of what AMD's stack
# actually ships for Cory's cards -- where the rocBLAS /
# Tensile kernel libraries live in each installed venv,
# which architectures have kernel files, whether hipBLASLt
# exists per arch, and what Tensile tuning tooling is
# present. This is the "find their tensile whatevers" map
# the kernel work in the 5700 XT set will be planned from.
# READ-ONLY: lists and stats files (names and sizes only --
# no file contents are ever read), writes nothing.
import os
import sys

ROOTS = [
    ("gfx1010-test-venv",
     r"D:\YourProject\gpu-driver-research\windows"
     r"\gfx1010-test\venv-gfx1010"),
    ("production-venv",
     r"D:\YourProject\gpu-driver-research\windows"
     r"\venv-rocm10"),
    ("igpu-venv",
     r"D:\YourProject\gpu-driver-research\windows"
     r"\igpu-test\venv-igpu"),
]
ARCHES = ("gfx1010", "gfx1201", "gfx1200", "gfx1036",
          "gfx1100", "gfx1101", "gfx1102")


def log(msg):
    print(msg, flush=True)


def progress(done, total, value=""):
    print("PROGRESS label=scan done=%d total=%d value=%s"
          % (done, total, value), flush=True)


def walk_files(base, want, cap=4000):
    hits = []
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = [d for d in dirnames
                       if d not in ("__pycache__",)]
        for fn in filenames:
            if want(fn):
                hits.append(os.path.join(dirpath, fn))
                if len(hits) >= cap:
                    return hits
    return hits


def main():
    log("=== TENSILE / ROCBLAS INVENTORY (read-only) ===")
    total_roots = len(ROOTS)
    for i, (label, root) in enumerate(ROOTS, 1):
        progress(i - 1, total_roots, label)
        log("--- %s: %s" % (label, root))
        if not os.path.isdir(root):
            log("  (not present)")
            continue
        # rocBLAS Tensile library files live under the torch
        # package in the Windows wheels.
        libs = walk_files(
            root,
            lambda fn: fn.startswith("TensileLibrary")
            or fn.startswith("Kernels.so")
            or "tensile" in fn.lower() and
            fn.endswith((".dat", ".yaml", ".co", ".hsaco")))
        by_arch = {}
        for p in libs:
            for a in ARCHES:
                if a in p:
                    by_arch.setdefault(a, []).append(p)
                    break
            else:
                by_arch.setdefault("(no arch in name)",
                                   []).append(p)
        if not libs:
            log("  no Tensile library files found")
        for a in sorted(by_arch):
            ps = by_arch[a]
            size = 0
            for p in ps:
                try:
                    size += os.path.getsize(p)
                except OSError:
                    pass
            log("  %s: %d files, %.1f MB total"
                % (a, len(ps), size / 1e6))
            for p in ps[:6]:
                log("    e.g. %s"
                    % os.path.relpath(p, root))
        # hipBLASLt presence (excluded for gfx1010 by design
        # -- verify what is actually on disk).
        lt = walk_files(
            root,
            lambda fn: "hipblaslt" in fn.lower()
            and fn.endswith((".dll", ".dat", ".yaml")))
        log("  hipBLASLt files: %d" % len(lt))
        for p in lt[:4]:
            log("    e.g. %s" % os.path.relpath(p, root))
        # Tensile tuning / library-creation tooling.
        tools = walk_files(
            root,
            lambda fn: fn.lower().startswith("tensile")
            and fn.endswith((".py", ".exe", ".bat")))
        log("  Tensile tooling scripts: %d" % len(tools))
        for p in tools[:8]:
            log("    e.g. %s" % os.path.relpath(p, root))
    progress(total_roots, total_roots, "done")
    log("=== INVENTORY DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
