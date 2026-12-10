#!/usr/bin/env python3
# L1 Probe 2 - newer torch wheel + HSA_OVERRIDE_GFX_VERSION
# Probe 1 (20261209-233856) FAILED: torch 2.3.1+rocm5.7 sees gfx1010
# (5700 XT enumerated) but randn raises HIP invalid device function.
# Probe 2, test-first order:
#  A) cheap first: existing venv-torch57 with HSA_OVERRIDE_GFX_VERSION=10.3.0
#  B) new venv-torch62: torch from whl/rocm6.2, test plain, then override
import subprocess, sys, os, time, json

def run(cmd, env_extra=None, timeout=1800, progress_label=None):
    print(f"$ {cmd}", flush=True)
    env = dict(os.environ)
    if env_extra: env.update(env_extra)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, env=env, executable="/bin/bash")
    start = time.time()
    out_lines = []
    try:
        while True:
            line = p.stdout.readline()
            if line:
                out_lines.append(line); print(line, end="", flush=True)
            elif p.poll() is not None:
                break
            else:
                if progress_label and time.time() - start > 20:
                    print(f"PROGRESS label={progress_label} done={int(time.time()-start)} total=0 value=still-running", flush=True)
                    start = time.time()
        p.wait(timeout=5)
    except Exception as e:
        p.kill(); print(f"RUN-ERROR {e}", flush=True)
    return p.returncode, "".join(out_lines)

def progress(label, done, total, value):
    print(f"PROGRESS label={label} done={done} total={total} value={value}", flush=True)

# Step 0: queue.json
progress("queue", 0, 1, "writing-queue-json")
q = {"updated": time.strftime("%Y-%m-%d %H:%M EST"), "items": [
 {"name": "L0 resource monitors (nvtop/btop)", "status": "queued", "note": "behind L1"},
 {"name": "L1 torch probes for gfx1010 (5.7 wheel -> override -> source)", "status": "running", "note": "probe 2: override on 5.7 + rocm6.2 wheel, plain then override"},
 {"name": "L2 llama.cpp Linux build, dual-stack serving + MTP repro", "status": "queued", "note": ""},
 {"name": "L3 library re-verification on Linux with clock/power logging", "status": "queued", "note": "catalog #1-#6"},
 {"name": "L4 Tensile generation for gfx1010", "status": "queued", "note": "the item-9 wall, native Linux attempt"},
 {"name": "L5 Linux watch page upgrade", "status": "queued", "note": "idle-gap only"}]}
try:
    os.makedirs(os.path.expanduser("~/joe-link"), exist_ok=True)
    with open(os.path.expanduser("~/joe-link/queue.json"), "w") as f: json.dump(q, f, indent=1)
    print("queue.json written", flush=True)
except Exception as e:
    print(f"queue.json write failed: {e}", flush=True)

print("=== ENV HEADER ===", flush=True)
run("uname -a; cat /etc/os-release | head -2; ls -d /opt/rocm* 2>/dev/null; cat /opt/rocm/.info/version 2>/dev/null; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:|gfx' | head -20; python3 --version; which rocm-smi && rocm-smi --showclocks --showpower 2>&1 | head -30")

TEST = r'''
import torch, sys
print("torch", torch.__version__, "hip", torch.version.hip, flush=True)
print("available", torch.cuda.is_available(), "count", torch.cuda.device_count(), flush=True)
idx = None
for i in range(torch.cuda.device_count()):
    n = torch.cuda.get_device_name(i)
    print(i, n, torch.cuda.get_device_properties(i).gcnArchName, flush=True)
    if "5700" in n: idx = i
if idx is None:
    print("VERDICT FAIL no-5700-device", flush=True); sys.exit(2)
torch.manual_seed(0)
a = torch.randn(512, 512, device=f"cuda:{idx}", dtype=torch.float16)
b = torch.randn(512, 512, device=f"cuda:{idx}", dtype=torch.float16)
c = (a @ b)
torch.cuda.synchronize()
ac = a.float().cpu(); bc = b.float().cpu(); ref = ac @ bc
diff = (c.float().cpu() - ref).abs().max().item()
print("max_abs_diff_vs_cpu_fp32", diff, flush=True)
ok = diff < 5.0
print("VERDICT", "PASS" if ok else "FAIL", "gfx1010-fp16-matmul", flush=True)
sys.exit(0 if ok else 3)
'''
with open("/tmp/t_gate.py", "w") as f: f.write(TEST)

results = {}
progress("probe2A-override57", 0, 3, "starting")
rc, _ = run("/home/cory/venv-torch57/bin/python /tmp/t_gate.py", env_extra={"HSA_OVERRIDE_GFX_VERSION": "10.3.0"}, timeout=300)
results["A_rocm57_override1030"] = rc
progress("probe2A-override57", 1, 3, f"rc={rc}")

if rc != 0:
    progress("probe2B-install62", 1, 3, "installing-torch-rocm6.2")
    run("/home/cory/gpu-venv/bin/uv python install 3.11 2>&1 | tail -1; PY311=$(/home/cory/gpu-venv/bin/uv python find 3.11); $PY311 -m venv /home/cory/venv-torch62 2>&1 | tail -1; /home/cory/venv-torch62/bin/pip install -q --upgrade pip 2>&1 | tail -1", timeout=600)
    rc_i, _ = run("/home/cory/venv-torch62/bin/pip install torch numpy --index-url https://download.pytorch.org/whl/rocm6.2 2>&1 | tail -4", timeout=3000, progress_label="pip-rocm62")
    progress("probe2B-test62", 2, 3, f"install-rc={rc_i}")
    rc2, _ = run("/home/cory/venv-torch62/bin/python /tmp/t_gate.py", timeout=300)
    results["B_rocm62_plain"] = rc2
    if rc2 != 0:
        rc3, _ = run("/home/cory/venv-torch62/bin/python /tmp/t_gate.py", env_extra={"HSA_OVERRIDE_GFX_VERSION": "10.3.0"}, timeout=300)
        results["B_rocm62_override1030"] = rc3

progress("probe2-done", 3, 3, "complete")
run("rocm-smi --showclocks --showpower 2>&1 | head -30")
print("RESULT_JSON " + json.dumps({"item": "L1-probe2", "results_rc": results,
      "pass": any(v == 0 for v in results.values())}), flush=True)
print("DONE", flush=True)
