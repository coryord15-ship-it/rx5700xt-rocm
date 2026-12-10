import subprocess, json, time, os

HOME = "/home/cory"
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1-step14", "label": "R1 step14 DONE (test 281): fixed smoke VERIFY maxerr=0 bad=0 @512, 1024^3 4,589.4 GFLOPS - from-source rocBLAS SGEMM verified on gfx1010", "state": "done"},
    {"id": "R1", "label": "R1 step15 running: FINAL TEST - stock torch matmul on the 5700 XT with from-source rocBLAS in LD_LIBRARY_PATH (64 verify, 512 verify, 1024 timing)", "state": "running"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: R1 step14 done/test 281, R1 step15 running", flush=True)

NEWLIB = HOME + "/rocblas-gfx1010-install/lib:/opt/rocm/lib"
ENV = {"HIP_VISIBLE_DEVICES": "1", "LD_LIBRARY_PATH": NEWLIB,
       "PYTHONPATH": HOME + "/src/pytorch"}

def run(cmd, timeout=300, tail=6000, env=None):
    print("$ " + cmd, flush=True)
    e = dict(os.environ)
    if env:
        e.update(env)
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        out = (p.stdout + p.stderr).strip()
        print(out[-tail:] if out else "(no output)", flush=True)
        print("rc=%d" % p.returncode, flush=True)
        return p.returncode, out
    except subprocess.TimeoutExpired:
        print("TIMEOUT after %ds" % timeout, flush=True)
        return -99, ""

print("PROGRESS label=env done=0 total=6 value=header", flush=True)
run("uname -r; python3 --version; cat /opt/rocm/.info/version 2>/dev/null; date; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -6; ls -la ~/rocblas-gfx1010-install/lib/librocblas.so* 2>/dev/null; ls ~/venv-torch-build/bin/python*", 120)

print("PROGRESS label=write done=1 total=6 value=torch-probe-source", flush=True)
probe = '''
import sys, time
import torch
print("TORCH_VERSION", torch.__version__, flush=True)
print("HIP_VERSION", torch.version.hip, flush=True)
print("IS_AVAILABLE", torch.cuda.is_available(), flush=True)
print("DEVICE", torch.cuda.get_device_name(0), flush=True)
torch.manual_seed(7)
# small verify first (test-first)
a = torch.randn(64, 64, device="cuda")
b = torch.randn(64, 64, device="cuda")
c = a @ b
torch.cuda.synchronize()
ref = (a.cpu().double() @ b.cpu().double())
err = (c.cpu().double() - ref).abs().max().item()
print("SMALL64 maxerr=%.3e bad=%d" % (err, int(((c.cpu().double() - ref).abs() > 1e-2).sum())), flush=True)
# 512 verify
a = torch.randn(512, 512, device="cuda")
b = torch.randn(512, 512, device="cuda")
c = a @ b
torch.cuda.synchronize()
ref = (a.cpu().double() @ b.cpu().double())
d = (c.cpu().double() - ref).abs()
print("VERIFY512 maxerr=%.3e bad=%d" % (d.max().item(), int((d > 1e-2).sum())), flush=True)
# 1024 timing
a = torch.randn(1024, 1024, device="cuda")
b = torch.randn(1024, 1024, device="cuda")
for _ in range(3):
    c = a @ b
torch.cuda.synchronize()
t0 = time.time()
for _ in range(20):
    c = a @ b
torch.cuda.synchronize()
dt = time.time() - t0
gf = 2.0 * 1024**3 * 20 / dt / 1e9
print("TIMING1024 x20 sec=%.3f GFLOPS=%.1f" % (dt, gf), flush=True)
print("TORCH_MATMUL_DONE", flush=True)
'''
with open(HOME + "/r1_torch_probe.py", "w") as f:
    f.write(probe)
run("wc -l ~/r1_torch_probe.py", 60)

print("PROGRESS label=ldd done=2 total=6 value=torch-librocblas-which", flush=True)
run("ldd ~/src/pytorch/build-probe/lib/libtorch_hip.so 2>/dev/null | grep -i rocblas; echo ---; LD_LIBRARY_PATH=" + NEWLIB + " ldd ~/src/pytorch/build-probe/lib/libtorch_hip.so 2>/dev/null | grep -i rocblas", 120)

print("PROGRESS label=run done=3 total=6 value=torch-matmul-HVD1-timed", flush=True)
run("timeout 600 ~/venv-torch-build/bin/python ~/r1_torch_probe.py; echo TORCH_PROBE_RC=$?", 660, env=ENV)

print("PROGRESS label=smi done=4 total=6 value=rocm-smi-end", flush=True)
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -6", 120)

print("PROGRESS label=dmesg done=5 total=6 value=dmesg-check", flush=True)
run("sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", 120)

print("VERDICT R1-STEP15: TORCH_MATMUL_DONE + VERIFY512 bad=0 above = R1 FINAL TEST PASS (stock torch matmul works on gfx1010 via from-source rocBLAS); any failure printed above is the verdict instead.", flush=True)
