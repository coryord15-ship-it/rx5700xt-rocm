import json, os, re, signal, subprocess, sys, time

HOME = os.path.expanduser("~")
SRC = os.path.join(HOME, "src", "llama.cpp")
HIPCC = "/opt/rocm/bin/hipcc"

def run(cmd, timeout=120, env=None):
    print("$", cmd, flush=True)
    e = dict(os.environ); e.update(env or {})
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        out = (r.stdout + r.stderr).strip()
        print(out[-3000:] if out else "(no output)", flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {timeout}s (HANG verdict for this step; job continues)", flush=True)
        return -999, ""

def stream_run(cmd, timeout, label, env=None):
    """Run a long command, echoing output live; emit PROGRESS from cmake [ nn%] lines."""
    print("$", cmd, flush=True)
    e = dict(os.environ); e.update(env or {})
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1, env=e, start_new_session=True)
    start = time.time(); last_pct = -1; tail = []
    try:
        while True:
            if time.time() - start > timeout:
                print(f"TIMEOUT after {timeout}s - killing process group", flush=True)
                try: os.killpg(p.pid, signal.SIGKILL)
                except Exception: pass
                return -999, "\n".join(tail)
            line = p.stdout.readline()
            if line:
                line = line.rstrip()
                tail.append(line); tail = tail[-40:]
                print(line, flush=True)
                m = re.search(r"\[\s*(\d+)%\]", line)
                if m:
                    pct = int(m.group(1))
                    if pct >= last_pct + 10:
                        last_pct = pct
                        print(f"PROGRESS label={label} done={pct} total=100 value=building", flush=True)
            elif p.poll() is not None:
                break
            else:
                time.sleep(0.2)
    finally:
        try: p.wait(timeout=10)
        except Exception: pass
    return p.returncode, "\n".join(tail)

# ---------- step 0: queue.json ----------
print("PROGRESS label=queue done=0 total=1 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 02:01 EST",
 "items": [
  {"name": "L0b Mission Center install", "status": "done", "note": "mission-center 1.2.0 snap installed + verified Dec 10"},
  {"name": "L5 Linux watch page upgrade (agent v1.2)", "status": "done", "note": "v1.2 verified: /ping 1.2-linux, Jobs/Monitor tabs, monitor data live"},
  {"name": "L2 llama.cpp Linux build (HIP + Vulkan)", "status": "running", "note": "attempt 2 after recovery reboot - canary first, then dual build + 5700 XT tests"},
  {"name": "L1 probe 3: torch source build gfx1010", "status": "queued", "note": "behind L2 per Dec 10 order"},
  {"name": "L3 library re-verification on Linux", "status": "queued", "note": ""},
  {"name": "L4 Tensile generation gfx1010 only", "status": "queued", "note": "5700 XT only per Cory"},
  {"name": "L1 torch probes 1-2", "status": "done", "note": "both failed: wheel+override route dead on gfx1010"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written", flush=True)

# ---------- env header ----------
print("=== ENV HEADER ===", flush=True)
run("uname -a; head -2 /etc/os-release; cat /opt/rocm/.info/version 2>/dev/null; python3 --version; cmake --version | head -1; /opt/rocm/bin/rocm-smi --showproductname 2>/dev/null | grep -E 'Card Series' ; /opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -30")

# ---------- phase 1: GPU canary (hang-prevention: first GPU job after probe-2 timeout kill) ----------
print("PROGRESS label=canary done=0 total=4 value=compiling-trivial-kernel-gfx1010", flush=True)
canary_dir = os.path.join(HOME, "joe-link", "canary")
os.makedirs(canary_dir, exist_ok=True)
cpp = r"""
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
__global__ void addk(float* a, float* b, float* c, int n){int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) c[i]=a[i]+b[i];}
int main(){
  int ndev=0; hipError_t e=hipGetDeviceCount(&ndev);
  if(e!=hipSuccess){ printf("CANARY FAIL hipGetDeviceCount: %s\n", hipGetErrorString(e)); return 2; }
  int target=-1;
  for(int i=0;i<ndev;i++){ hipDeviceProp_t p; hipGetDeviceProperties(&p,i);
    printf("device %d: %s arch=%s\n", i, p.name, p.gcnArchName);
    if(strncmp(p.gcnArchName,"gfx1010",7)==0) target=i; }
  if(target<0){ printf("CANARY FAIL no gfx1010 device found\n"); return 3; }
  hipSetDevice(target);
  int n=1024; float *da,*db,*dc; hipMalloc(&da,n*4); hipMalloc(&db,n*4); hipMalloc(&dc,n*4);
  float* h=new float[n]; for(int i=0;i<n;i++) h[i]=1.0f;
  hipMemcpy(da,h,n*4,hipMemcpyHostToDevice); hipMemcpy(db,h,n*4,hipMemcpyHostToDevice);
  addk<<<4,256>>>(da,db,dc,n);
  e=hipDeviceSynchronize();
  if(e!=hipSuccess){ printf("CANARY FAIL kernel/sync: %s\n", hipGetErrorString(e)); return 4; }
  hipMemcpy(h,dc,n*4,hipMemcpyDeviceToHost);
  if(h[0]!=2.0f || h[n-1]!=2.0f){ printf("CANARY FAIL wrong result %f\n", h[0]); return 5; }
  printf("CANARY OK gfx1010 device %d launched and verified\n", target);
  return 0; }
"""
with open(os.path.join(canary_dir, "canary.cpp"), "w") as f: f.write(cpp)
canary_ok = False
if os.path.exists(HIPCC):
    rc, _ = run(f"{HIPCC} -O2 --offload-arch=gfx1010 {canary_dir}/canary.cpp -o {canary_dir}/canary", timeout=300)
    if rc == 0:
        rc, out = run(f"{canary_dir}/canary", timeout=120)
        canary_ok = (rc == 0 and "CANARY OK" in out)
    else:
        print("CANARY compile failed rc=", rc, flush=True)
else:
    print("CANARY SKIP hipcc not found at", HIPCC, flush=True)
print(f"PROGRESS label=canary done=1 total=4 value={'ok' if canary_ok else 'FAILED'}", flush=True)
if not canary_ok:
    print("VERDICT CANARY FAIL - 5700 XT may be wedged after probe 2; stopping L2 here. Feeder: escalate per hang-prevention ladder (canary failure -> deliberate reboot job).", flush=True)
    sys.exit(0)

# ---------- phase 2: HIP build ----------
print("PROGRESS label=build-hip done=0 total=100 value=configure", flush=True)
if not os.path.isdir(SRC):
    rc, _ = stream_run("git clone https://github.com/ggml-org/llama.cpp " + SRC, 1200, "clone")
run("cd " + SRC + " && git log --oneline -1 && git rev-parse --short HEAD")
hip_bin = os.path.join(SRC, "build-hip", "bin", "llama-bench")
hip_ok = os.path.exists(hip_bin)
if not hip_ok:
    rc, _ = run(f"cmake -S {SRC} -B {SRC}/build-hip -DGGML_HIP=ON -DAMDGPU_TARGETS='gfx1010;gfx1201;gfx1036' -DCMAKE_BUILD_TYPE=Release", timeout=600)
    if rc == 0:
        rc, _ = stream_run(f"cmake --build {SRC}/build-hip -j 16", 2700, "build-hip")
    hip_ok = os.path.exists(hip_bin)
print(f"BUILD HIP {'PASS' if hip_ok else 'FAIL'} ({hip_bin})", flush=True)

# ---------- phase 3: Vulkan build ----------
print("PROGRESS label=build-vk done=0 total=100 value=checking-vulkan-toolchain", flush=True)
rc, out = run("which glslc glslangValidator; ls /usr/include/vulkan/vulkan.h 2>/dev/null; ls /usr/share/vulkan/icd.d/ 2>/dev/null")
if "vulkan.h" not in out:
    print("Vulkan headers missing - installing libvulkan-dev + glslang-tools via passwordless sudo", flush=True)
    run("sudo -n apt-get update -qq && sudo -n DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libvulkan-dev glslang-tools vulkan-tools 2>&1 | tail -5", timeout=900)
vk_bin = os.path.join(SRC, "build-vk", "bin", "llama-bench")
vk_ok = os.path.exists(vk_bin)
if not vk_ok:
    rc, _ = run(f"cmake -S {SRC} -B {SRC}/build-vk -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release", timeout=600)
    if rc == 0:
        rc, _ = stream_run(f"cmake --build {SRC}/build-vk -j 16", 1800, "build-vk")
    vk_ok = os.path.exists(vk_bin)
print(f"BUILD VK {'PASS' if vk_ok else 'FAIL'} ({vk_bin})", flush=True)

# ---------- phase 4: find the Qwen3.5-4B model ----------
print("PROGRESS label=model done=2 total=4 value=searching-for-qwen35-4b-gguf", flush=True)
model = None; mtp_model = None
for pat, var in [("*qwen3.5*4b*.gguf", "main"), ("*Qwen3.5*4B*.gguf", "main"), ("*mtp*.gguf", "mtp"), ("*MTP*.gguf", "mtp")]:
    rc, out = run(f"find {HOME} -maxdepth 6 -iname '{pat}' 2>/dev/null | head -5; find /mnt/windows -maxdepth 5 -iname '{pat}' 2>/dev/null | head -5", timeout=240)
    for line in out.splitlines():
        line = line.strip()
        if line.endswith(".gguf"):
            if var == "main" and not model: model = line
            if var == "mtp" and not mtp_model: mtp_model = line
    if var == "main" and model: break
print("MODEL:", model, flush=True)
print("MTP MODEL:", mtp_model, flush=True)

# ---------- phase 5: tests (each a timed subprocess) ----------
def bench(binpath, env, tag):
    rc, out = run(f"{binpath} -m '{model}' -ngl 99 -p 512 -n 128", timeout=600, env=env)
    hit = "5700" in out
    print(f"BENCH {tag} rc={rc} names-5700={hit}", flush=True)
    return rc, out, hit

hip_env_win = None
if model and hip_ok:
    print("PROGRESS label=test-hip done=3 total=4 value=llama-bench-rocm-on-5700", flush=True)
    run(f"{SRC}/build-hip/bin/llama-cli --list-devices", timeout=120)
    done_a = False
    for env in [None, {"HIP_VISIBLE_DEVICES": "0"}, {"HIP_VISIBLE_DEVICES": "1"}, {"HIP_VISIBLE_DEVICES": "2"}]:
        rc, out, hit = bench(f"{SRC}/build-hip/bin/llama-bench", env, f"hip env={env}")
        if hit:
            hip_env_win = env; done_a = True
            print("TEST A (ROCm on 5700 XT) DONE - see bench table above", flush=True)
            break
    if not done_a:
        print("TEST A INCONCLUSIVE - no bench attempt named the 5700 XT; outputs above are the record", flush=True)
elif model and not hip_ok:
    print("TEST A SKIPPED - HIP build failed", flush=True)
else:
    print("TEST A SKIPPED - no Qwen3.5-4B GGUF found on this box", flush=True)

if model and vk_ok:
    print("PROGRESS label=test-vk done=3 total=4 value=llama-bench-vulkan-on-5700", flush=True)
    run(f"{SRC}/build-vk/bin/llama-cli --list-devices", timeout=120)
    done_b = False
    for env in [None, {"GGML_VULKAN_DEVICE": "0"}, {"GGML_VULKAN_DEVICE": "1"}, {"GGML_VULKAN_DEVICE": "2"}]:
        rc, out, hit = bench(f"{SRC}/build-vk/bin/llama-bench", env, f"vk env={env}")
        if hit:
            done_b = True
            print("TEST B (Vulkan on 5700 XT) DONE - Windows baseline tg64 was 86.8 tok/s; see bench table above", flush=True)
            break
    if not done_b:
        print("TEST B INCONCLUSIVE - no bench attempt named the 5700 XT; outputs above are the record", flush=True)
elif model and not vk_ok:
    print("TEST B SKIPPED - Vulkan build failed", flush=True)
else:
    print("TEST B SKIPPED - no Qwen3.5-4B GGUF found on this box", flush=True)

# ---------- phase 6: MTP crash repro (#34232) ----------
if model and mtp_model and hip_ok:
    print("PROGRESS label=test-mtp done=3 total=4 value=mtp-sidecar-repro", flush=True)
    env = dict(os.environ); env.update(hip_env_win or {})
    cmd = [f"{SRC}/build-hip/bin/llama-server", "-m", model, "-md", mtp_model,
           "--spec-type", "draft-mtp", "--host", "127.0.0.1", "--port", "18099", "-ngl", "99"]
    print("$", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, start_new_session=True)
    healthy = False; crashed = None
    t0 = time.time()
    while time.time() - t0 < 240:
        if p.poll() is not None:
            crashed = p.returncode; break
        rc, out = run("curl -s -m 5 http://127.0.0.1:18099/health", timeout=30)
        if "ok" in out.lower(): healthy = True; break
        time.sleep(5)
    if healthy:
        run("curl -s -m 120 -X POST http://127.0.0.1:18099/completion -H 'Content-Type: application/json' -d '{\"prompt\":\"The capital of France is\",\"n_predict\":32}' | head -c 1200", timeout=180)
        print("TEST C MTP server came up healthy and answered - #34232 crash NOT reproduced in this run (see output above)", flush=True)
    elif crashed is not None:
        print(f"TEST C MTP server EXITED rc={crashed} before health - crash-class result; server output follows in log tail", flush=True)
    else:
        print("TEST C MTP server neither healthy nor exited within 240s - recorded as HANG/timeout", flush=True)
    try: os.killpg(p.pid, signal.SIGTERM)
    except Exception: pass
    time.sleep(3)
    try: os.killpg(p.pid, signal.SIGKILL)
    except Exception: pass
elif not mtp_model:
    print("TEST C SKIPPED - no MTP GGUF found on this box", flush=True)
else:
    print("TEST C SKIPPED - prerequisites missing (model/HIP build)", flush=True)

# ---------- wrap ----------
run("/opt/rocm/bin/rocm-smi --showclocks --showpower 2>/dev/null | head -30")
print(f"VERDICT L2 builds: HIP={'PASS' if hip_ok else 'FAIL'} VK={'PASS' if vk_ok else 'FAIL'}; model={model}; mtp={mtp_model}; canary=PASS. Test numbers are in the bench tables above.", flush=True)
print("PROGRESS label=done done=4 total=4 value=l2-job-complete", flush=True)
