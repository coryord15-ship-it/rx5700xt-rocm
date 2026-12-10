# canary-gemm.py
#
# Joe Link job: CANARY GEMM VERIFICATION HARNESS
# (overnight queue item 5; research shortlist #4).
#
# Consumer GDDR has no ECC and the gfx12 torch.bmm
# silent-corruption class (TheRock issue #9552, per
# the mission premise) is shape-dependent. This
# harness runs a fixed-seed GEMM / bmm at the real
# LLM shapes on each DISCRETE card and compares
# against a CPU FP64 reference within tolerance --
# the differential method from the published
# silent-failure literature. Bit-exact comparison
# across archs is NOT expected (different ISAs,
# kernels, reduction orders); tolerance is the
# correct test.
#
# Design:
#   - Parent (this file, run by the Joe Link agent's
#     own python): locates candidate venvs, probes
#     each for its installed amd-torch-device-*
#     packages, picks per-arch a venv that carries
#     that arch's device package, and runs the GEMM
#     child there. NO installs, NO venv creation --
#     read-only use of venvs that already exist.
#   - Child mode (--child <arch>): runs inside the
#     chosen venv's python. Verifies the target arch
#     is enumerated, refuses to compute on any other
#     arch, builds fixed-seed inputs (torch CPU
#     generator, seed 20261209), computes the FP64
#     CPU reference in float64, runs FP32 + FP16
#     GEMM and one bmm shape whose element count
#     crosses 65536 on the GPU, and reports per-shape
#     max relative error + cosine similarity as JSON
#     lines.
#   - Gate: if LM Studio reports a loaded model, the
#     job aborts before any GPU allocation (clean
#     negative, exit 0) -- a loaded 14 GB model plus
#     canary allocations could OOM the 16 GB card.
#     LM Studio unreachable (API error) is logged and
#     is NOT a blocker: the API being down says
#     nothing about VRAM, and the canary's largest
#     allocation is ~0.4 GB.
#   - Verdict per card: PASS if every shape is within
#     tolerance (FP32 rel < 1e-4, FP16 rel < 2e-2,
#     cosine > 0.999 both), FAIL otherwise. A card
#     with no covering venv is reported NO-VENV (a
#     finding, not a failure of the harness).
#
# Targets: gfx1201 (RX 9070 XT) and gfx1010
# (RX 5700 XT) only. The iGPU (gfx1036) is out of
# scope for this item ("per discrete card").
# Results are printed to this job's log only; the
# job posts NOTHING anywhere and writes NOTHING on
# the PC outside temp files it deletes.
#
# ASCII only.
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
CANDIDATE_VENVS = [
    BASE / "venv-rocm10",
    BASE / "gfx1010-test" / "venv-gfx1010",
    BASE / "igpu-test" / "venv-igpu",
]
TARGETS = {
    "gfx1201": "RX 9070 XT",
    "gfx1010": "RX 5700 XT",
}
SEED = 20261209
LM_BASE = "http://127.0.0.1:1298"


def log(msg):
    print(msg, flush=True)


# ---------------- child mode ----------------

def child(arch):
    import torch
    print("CHILD arch=%s torch=%s hip=%s"
          % (arch, torch.__version__, torch.version.hip),
          flush=True)
    if not torch.cuda.is_available():
        print("CHILD-RESULT " + json.dumps(
            {"arch": arch, "status": "no-device"}), flush=True)
        return 0
    idx = None
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print("  device %d: %s arch %s" % (i, p.name, p.gcnArchName),
              flush=True)
        if p.gcnArchName.split(":")[0] == arch:
            idx = i
    if idx is None:
        print("CHILD-RESULT " + json.dumps(
            {"arch": arch, "status": "arch-not-enumerated"}),
            flush=True)
        return 0
    dev = "cuda:%d" % idx
    torch.cuda.set_device(idx)
    g = torch.Generator(device="cpu")
    g.manual_seed(SEED)
    shapes = [
        # (kind, M, N, K, dtype, tol_rel, batch)
        ("gemm", 320, 4096, 4096, "fp32", 1e-4, 1),
        ("gemm", 320, 4096, 4096, "fp16", 2e-2, 1),
        ("gemm", 1024, 4096, 4096, "fp16", 2e-2, 1),
        ("gemm", 2048, 4096, 4096, "fp16", 2e-2, 1),
        # bmm crossing the 65536-element class:
        # 8 x 512 x 512 out = 2,097,152 elements
        ("bmm", 512, 512, 256, "fp32", 1e-4, 8),
        ("bmm", 512, 512, 256, "fp16", 2e-2, 8),
    ]
    results = []
    for kind, m, n, k, dt, tol, batch in shapes:
        dtyp = torch.float32 if dt == "fp32" else torch.float16
        if kind == "gemm":
            a64 = torch.randn(m, k, generator=g,
                              dtype=torch.float64)
            b64 = torch.randn(k, n, generator=g,
                              dtype=torch.float64)
            ref = a64 @ b64
            a = a64.to(dtyp).to(dev)
            b = b64.to(dtyp).to(dev)
            out = (a @ b).cpu().to(torch.float64)
        else:
            a64 = torch.randn(batch, m, k, generator=g,
                              dtype=torch.float64)
            b64 = torch.randn(batch, k, n, generator=g,
                              dtype=torch.float64)
            ref = torch.bmm(a64, b64)
            a = a64.to(dtyp).to(dev)
            b = b64.to(dtyp).to(dev)
            out = torch.bmm(a, b).cpu().to(torch.float64)
        torch.cuda.synchronize()
        diff = (out - ref).abs()
        denom = ref.abs().clamp_min(1.0)
        max_rel = (diff / denom).max().item()
        cos = torch.nn.functional.cosine_similarity(
            out.flatten(), ref.flatten(), dim=0).item()
        ok = (max_rel < tol) and (cos > 0.999)
        rec = {"kind": kind, "M": m, "N": n, "K": k,
               "dtype": dt, "batch": batch,
               "max_rel_err": max_rel, "cosine": cos,
               "tol_rel": tol, "pass": ok}
        results.append(rec)
        print("  %s M=%d N=%d K=%d %s batch=%d "
              "max_rel=%.3e cos=%.6f -> %s"
              % (kind, m, n, k, dt, batch, max_rel, cos,
                 "PASS" if ok else "FAIL"), flush=True)
        del a, b, out, ref, a64, b64
        torch.cuda.empty_cache()
    allpass = all(r["pass"] for r in results)
    print("CHILD-RESULT " + json.dumps(
        {"arch": arch,
         "status": "pass" if allpass else "fail",
         "shapes": results}), flush=True)
    return 0


# ---------------- parent mode ----------------

def lm_loaded_models():
    """Return list of loaded model ids, [] if none,
    None if the API cannot be reached."""
    try:
        req = urllib.request.Request(
            LM_BASE + "/api/v0/models",
            headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            data = json.loads(r.read().decode("utf-8"))
        loaded = [m.get("id") for m in data.get("data", [])
                  if m.get("state") == "loaded"]
        return loaded
    except Exception as e:
        log("  LM Studio API check failed: %r" % (e,))
        return None


def probe_venv(py):
    """Return the set of gfx archs this venv carries
    amd-torch-device packages for (empty on error)."""
    code = ("import importlib.metadata as md, json;"
            "print(json.dumps(sorted("
            "d.metadata['Name'] for d in md.distributions() "
            "if (d.metadata['Name'] or '').startswith("
            "'amd-torch-device-'))))")
    try:
        p = subprocess.run([str(py), "-c", code],
                           capture_output=True, text=True,
                           timeout=120)
        names = json.loads(p.stdout.strip().splitlines()[-1])
        return set(n.replace("amd-torch-device-", "")
                   for n in names)
    except Exception as e:
        log("  probe failed for %s: %r" % (py, e))
        return set()


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--child":
        return child(sys.argv[2])
    log("=== CANARY GEMM HARNESS ===")
    log("PROGRESS label=gate done=0 total=3 value=lm-check")
    loaded = lm_loaded_models()
    if loaded:
        log("ABORT (clean negative): LM Studio has loaded "
            "models %s -- canary will not allocate GPU "
            "memory alongside them." % (loaded,))
        log("=== CANARY DONE (aborted at gate) ===")
        return 0
    log("  LM Studio loaded models: %s"
        % ("API unreachable (logged, not blocking)"
           if loaded is None else "none"))
    log("PROGRESS label=gate done=1 total=3 value=venv-probe")
    venv_archs = {}
    for v in CANDIDATE_VENVS:
        py = v / "Scripts" / "python.exe"
        if not py.is_file():
            log("  venv absent: %s" % v)
            continue
        archs = probe_venv(py)
        venv_archs[str(v)] = archs
        log("  venv %s covers archs: %s"
            % (v.name, sorted(archs) if archs else "none"))
    verdicts = {}
    step = 1
    for arch, card in TARGETS.items():
        step += 1
        log("PROGRESS label=canary done=%d total=%d value=%s"
            % (step, len(TARGETS) + 2, arch))
        chosen = None
        for vpath, archs in venv_archs.items():
            if arch in archs:
                chosen = Path(vpath)
                break
        if chosen is None:
            # The production venv may carry the resident
            # card without a separate device package; try
            # it as a last resort for gfx1201 only.
            if arch == "gfx1201" and venv_archs:
                chosen = Path(next(iter(venv_archs)))
                log("  no device-package venv for %s; "
                    "last-resort try: %s" % (arch, chosen))
            else:
                verdicts[arch] = "NO-VENV"
                log("  %s (%s): NO-VENV -- no existing venv "
                    "carries its device package; not tested."
                    % (arch, card))
                continue
        py = chosen / "Scripts" / "python.exe"
        log("  %s (%s): child in %s" % (arch, card, chosen))
        try:
            p = subprocess.run(
                [str(py), str(Path(__file__).resolve()),
                 "--child", arch],
                capture_output=True, text=True, timeout=1200)
            sys.stdout.write(p.stdout)
            if p.stderr:
                sys.stdout.write("[child stderr]\n" + p.stderr)
            res = None
            for line in p.stdout.splitlines():
                if line.startswith("CHILD-RESULT "):
                    res = json.loads(line[len("CHILD-RESULT "):])
            verdicts[arch] = (res or {}).get("status",
                                             "child-error")
        except Exception as e:
            verdicts[arch] = "child-error"
            log("  child error for %s: %r" % (arch, e))
    log("PROGRESS label=canary done=%d total=%d value=done"
        % (len(TARGETS) + 2, len(TARGETS) + 2))
    log("=== CANARY VERDICTS ===")
    for arch, card in TARGETS.items():
        log("  %s %s: %s" % (arch, card, verdicts.get(arch)))
    log("=== CANARY GEMM HARNESS DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
