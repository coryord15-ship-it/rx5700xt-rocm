#!/usr/bin/env python3
"""HIP goal Phase B3, job recon: environment + inputs inventory for the
torch-op build. Read-only probes only (plus the standing power/control=on
preamble). No GPU compute loads beyond a torch device-name query.
5700 selected by mask HIP_VISIBLE_DEVICES=1 in subprobes; native order is
0=9070 XT, 1=5700 XT, 2=iGPU (audit, Dec 13 10:10 PM) - never conflated.
"""
import os, subprocess, time

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "/home/user"
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=300, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

hb("B3-recon start: preamble")
run("pkill -f llama-server; pkill -f ggml-rpc-server; pkill -f llama-bench; pkill -f llama-cli; true")
rc, o = run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d dev=$dev control=$(cat $d/power/control)\"; fi; done")
out("PWR " + o.strip().replace("\n", " | ")[:300])
rc, o = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[[0-9]\\].*Used'")
out("VRAM " + " | ".join(l.strip() for l in o.splitlines() if "Used" in l)[:300])
rc, o = run("uname -r; cat /opt/rocm/.info/version 2>/dev/null; hipcc --version 2>/dev/null | head -2; nproc")
out("ENV " + o.strip().replace("\n", " | ")[:300])

hb("inventory: bed models")
rc, o = run("ls -la /mnt/nvme-stage/auth-models/ 2>&1; df -h /mnt/nvme-stage | tail -1")
out("MODELS " + o.strip().replace("\n", " | ")[:700])

hb("inventory: B1 source + key defs")
rc, o = run(f"ls -la {HOME}/hip-kernel/v1/ 2>&1 | head; wc -c {HOME}/hip-kernel/v1/b8x2_v1.hip.cpp 2>&1")
out("B1SRC " + o.strip().replace("\n", " | ")[:400])
rc, o = run(f"grep -n 'struct Block\\|struct BlockA\\|quantize_b8x2\\|quantize_q81\\|deq_w\\|deq_a\\|dp4a_\\|gemv_b8x2\\|gemm_b8x2_q81\\|deq_kernel\\|h2f\\|f2h' {HOME}/hip-kernel/v1/b8x2_v1.hip.cpp | head -30")
out("B1DEFS " + o.strip().replace("\n", " | ")[:900])

hb("inventory: torch venv + gguf tooling")
rc, o = run(f"ls {HOME}/venv-torch-build/bin/python* 2>&1; ls -d {HOME}/src/pytorch 2>&1; ls {HOME}/rocblas-gfx1010-install/lib/librocblas* 2>&1 | head -3; ls -d {HOME}/src/llama.cpp/gguf-py 2>&1")
out("TORCHFS " + o.strip().replace("\n", " | ")[:400])
rc, o = run("python3 -c 'import numpy, sys; print(\"sys-numpy\", numpy.__version__, sys.version.split()[0])' 2>&1; python3 -c 'import gguf; print(\"sys-gguf OK\")' 2>&1 | head -1")
out("PYLIBS " + o.strip().replace("\n", " | ")[:300])

hb("torch device probe under mask (subprocess, timeout-guarded)")
probe = (
"import torch\n"
"print('TORCH_VERSION', torch.__version__)\n"
"print('AVAIL', torch.cuda.is_available(), 'COUNT', torch.cuda.device_count())\n"
"print('DEVNAME', torch.cuda.get_device_name(0))\n"
)
open("/tmp/b3_torch_probe.py", "w").write(probe)
rc, o = run(f"timeout 240 {HOME}/venv-torch-build/bin/python /tmp/b3_torch_probe.py 2>&1 | tail -5",
            timeout=280, env={"HIP_VISIBLE_DEVICES": "1", "PYTHONPATH": f"{HOME}/src/pytorch"})
out("TORCHPROBE rc=%d %s" % (rc, o.strip().replace("\n", " | ")[:400]))
rc, o = run(f"timeout 120 {HOME}/venv-torch-build/bin/python -c 'import gguf; print(\"venv-gguf OK\", gguf.__file__)' 2>&1 | tail -2",
            timeout=150, env={"PYTHONPATH": f"{HOME}/src/pytorch"})
out("VENGGGUF " + o.strip().replace("\n", " | ")[:300])
hb("B3-recon DONE")
out("[done] B3-recon")
