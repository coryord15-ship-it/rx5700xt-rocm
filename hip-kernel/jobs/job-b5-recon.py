#!/usr/bin/env python3
"""HIP goal Phase B5, job recon: environment + everything items 1-2 need.
- preamble: orphan pkill, 5700 power/control=on both functions, VRAM baseline
- pristine small-bed config.json (full), file listing + sizes
- tokenizer / safetensors / transformers availability in the T1 venv python
  and in system python3
- B4 lib source: locate, print the extern "C" API + the b8x2_linear path
  selection + SDWA dispatch regions verbatim
- disk space (~ and /mnt/nvme-stage), free RAM
5700 only; no GPU compute load in this job."""
import os, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
MODEL = "/mnt/nvme-stage/auth-models/Qwen2.5-3B-Instruct"
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=120, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

hb("B5-recon start: preamble")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
rc, o = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d dev=$dev control=$(cat $d/power/control)\"; fi; done")
out("PWR " + o.strip().replace("\n", " | ")[:300])
rc, o = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[[0-9]\\].*Used'")
out("VRAM " + " | ".join(l.strip() for l in o.splitlines() if "Used" in l)[:250])
rc, o = run("uname -r; /opt/rocm/bin/rocm_agent_enumerator 2>/dev/null | sort -u; cat /sys/bus/pci/devices/0000:07:00.0/pp_dpm_sclk")
out("ENV " + o.strip().replace("\n", " | ")[:400])

hb("model config + files")
out("CONFIG:")
out(open(f"{MODEL}/config.json").read())
rc, o = run(f"ls -la {MODEL}")
out(o)

hb("python stacks")
venv = f"{HOME}/venv-torch-build/bin/python"
probe = ("import importlib,sys;"
         "[print(m, 'OK' if importlib.util.find_spec(m) else 'ABSENT') for m in "
         "['torch','tokenizers','transformers','safetensors','numpy','accelerate']];"
         "import torch; print('torch', torch.__version__)")
for label, py in [("VENV", venv), ("SYS", "/usr/bin/python3")]:
    rc, o = run(f"{py} -c \"{probe}\"", timeout=180)
    out(f"{label} rc={rc}: " + o.strip().replace("\n", " | ")[:500])

hb("B4 lib source + API")
rc, o = run(f"ls -la {HOME}/hip-kernel/b4op {HOME}/hip-kernel/b3")
out(o)
rc, o = run(f"grep -n 'extern \"C\"' -A3 {HOME}/hip-kernel/b4op/*.cpp | head -80")
out("EXTERN-C:\n" + o)
rc, o = run(f"grep -n 'b8x2_linear\\|sdwa\\|SDWA\\|path\\|tiled\\|b1_gemm' {HOME}/hip-kernel/b4op/*.cpp | head -60")
out("PATHSEL GREP:\n" + o)

hb("disk + ram")
rc, o = run("df -h /home/user /mnt/nvme-stage | cat; free -g | head -2")
out(o)
hb("done")
