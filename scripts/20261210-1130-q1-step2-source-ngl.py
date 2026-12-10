#!/usr/bin/env python3
# Q1 step2: source Q-tip's Qwen4-35B-A3B UD-Q4_K_M split GGUF from the LM Studio
# store on the Windows disk (ro mount), build llama-server (gfx1010 HIP build),
# canary under HVD=1, then -ngl tuning smoke per Q1 PLACEMENT FINAL
# (5700 XT first, rest RAM, rest disk via mmap). Timed subprocesses throughout.
import subprocess, os, sys, time, json

HOME = os.path.expanduser("~")
STORE_REL = "Users/coryo/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF"
SHARDS = [
    ("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", 23664328800),
    ("Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf", 11520258240),
]
DEST = os.path.join(HOME, "q1/models/qwen4-35b-a3b")
BUILD = os.path.join(HOME, "src/llama.cpp/build-hip-gfx1010")
BIN = os.path.join(BUILD, "bin")
DEVS = ["/dev/sda2", "/dev/nvme0n1p2", "/dev/nvme1n1p3"]
MNT = "/mnt/q1-win"

def run(cmd, timeout=120, env=None, label=None):
    e = dict(os.environ)
    if env: e.update(env)
    print(f"$ {cmd}", flush=True)
    try:
        p = subprocess.run(cmd, shell=True, timeout=timeout, env=e,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        out = p.stdout or ""
        print(out[-3000:], flush=True)
        print(f"rc={p.returncode}", flush=True)
        return p.returncode, out
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {timeout}s label={label}", flush=True)
        return -99, ""

def progress(label, done, total, value):
    print(f"PROGRESS label={label} done={done} total={total} value={value}", flush=True)

# step 0: queue.json
q = {"queue": [
    {"item": "Q1 step1b winmount identify", "status": "done", "note": "test 232: Qwen4-35B-A3B UD-Q4_K_M split GGUF identified in LM Studio store"},
    {"item": "Q1 step2 source + llama-server build + canary + -ngl tuning smoke (5700 XT/RAM/disk)", "status": "running"},
    {"item": "Q1 step3 llama-bench + llama-server left running (split placement)", "status": "queued"},
    {"item": "Q2 stash-card prototype (5700 VRAM cache tier for 9070)", "status": "queued"},
    {"item": "Q3 both cards together (HIP+RPC / Vulkan arms)", "status": "queued"},
    {"item": "Q4 key register in 5700 VRAM", "status": "queued"},
    {"item": "F-series (F21+)", "status": "suspended", "note": "suspended until Q1 closes"},
], "updated": time.strftime("%Y-%m-%d %H:%M:%S EST")}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link/queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("queue.json written: Q1 step2 running", flush=True)

# env header
progress("env", 0, 6, "header")
run("uname -r; python3 --version; ls /opt | grep -i rocm; cat /opt/rocm-7.2.4/.info/version 2>/dev/null || /opt/rocm/bin/rocminfo 2>/dev/null | head -5", 60)
run("rocm-smi --showclocks --showpower 2>/dev/null | head -30", 60)

results = {"mounted_dev": "", "copy_ok": 0, "server_build_rc": None,
           "canary_ok": 0, "ngl_pick": 0, "ngl_results": {}}

# step 1: find + mount the Windows disk ro
progress("mount", 1, 6, "find-windows-disk")
mounted = ""
run(f"sudo -n mkdir -p {MNT}", 30)
for dev in DEVS:
    rc, _ = run(f"sudo -n mount -t ntfs3 -o ro {dev} {MNT}", 60)
    if rc != 0:
        continue
    if os.path.isdir(os.path.join(MNT, STORE_REL)):
        mounted = dev
        break
    run(f"sudo -n umount {MNT}", 30)
results["mounted_dev"] = mounted
print(f"MOUNTED_DEV={mounted}", flush=True)
if not mounted:
    print("VERDICT Q1-STEP2 FAIL: LM Studio store partition not found on any candidate device", flush=True)
    print("Q1S2 RESULTS " + json.dumps(results), flush=True)
    sys.exit(0)

# step 2: copy shards with size verification
progress("copy", 2, 6, "copy-shards")
os.makedirs(DEST, exist_ok=True)
copy_ok = 1
for i, (name, size) in enumerate(SHARDS):
    dst = os.path.join(DEST, name)
    if os.path.exists(dst) and os.path.getsize(dst) == size:
        print(f"SHARD PRESENT size={size} path={dst}", flush=True)
        continue
    progress("copy", 2, 6, f"shard-{i+1}-of-2")
    t0 = time.time()
    rc, _ = run(f"cp '{os.path.join(MNT, STORE_REL, name)}' '{dst}'", 2400)
    got = os.path.getsize(dst) if os.path.exists(dst) else -1
    print(f"SHARD_COPIED name={name} expect={size} got={got} secs={time.time()-t0:.0f} rc={rc}", flush=True)
    if got != size:
        copy_ok = 0
results["copy_ok"] = copy_ok
run(f"sudo -n umount {MNT}; mountpoint -q {MNT} && echo STILL-MOUNTED || echo UNMOUNTED-OK", 30)
if not copy_ok:
    print("VERDICT Q1-STEP2 FAIL: shard copy size mismatch", flush=True)
    print("Q1S2 RESULTS " + json.dumps(results), flush=True)
    sys.exit(0)

# step 3: build llama-server
progress("build-server", 3, 6, "llama-server")
if os.path.exists(os.path.join(BIN, "llama-server")):
    results["server_build_rc"] = 0
    print("llama-server already present", flush=True)
else:
    t0 = time.time()
    p = subprocess.Popen(f"cmake --build {BUILD} --target llama-server -j 8",
                         shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    while p.poll() is None:
        if time.time() - t0 > 1800:
            p.kill(); break
        progress("build-server", 3, 6, f"elapsed-{int(time.time()-t0)}s")
        time.sleep(30)
    results["server_build_rc"] = p.returncode
    print(f"SERVER_BUILD_RC={p.returncode} present={os.path.exists(os.path.join(BIN,'llama-server'))}", flush=True)

# step 4: canary under HVD=1
progress("canary", 4, 6, "hip-vecadd-gfx1010")
canary_src = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
__global__ void vadd(const float*a,const float*b,float*c,int n){int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) c[i]=a[i]+b[i];}
int main(){int ndev=0; hipError_t e=hipGetDeviceCount(&ndev); printf("COUNT rc=%d ndev=%d\n",(int)e,ndev);
 hipDeviceProp_t pr; e=hipGetDeviceProperties(&pr,0); printf("DEV0 %s arch=%d%d%d\n",pr.name,pr.major,pr.minor,0);
 int n=1024; float *da,*db,*dc; hipMalloc(&da,n*4); hipMalloc(&db,n*4); hipMalloc(&dc,n*4);
 float h[1024]; for(int i=0;i<n;i++) h[i]=i*0.5f; hipMemcpy(da,h,n*4,hipMemcpyHostToDevice); hipMemcpy(db,h,n*4,hipMemcpyHostToDevice);
 vadd<<<4,256>>>(da,db,dc,n); e=hipDeviceSynchronize(); printf("LAUNCH_SYNC rc=%d\n",(int)e);
 float o[1024]; hipMemcpy(o,dc,n*4,hipMemcpyDeviceToHost); int bad=0; for(int i=0;i<n;i++) if(o[i]!=2*h[i]) bad++;
 printf("CANARY %s bad=%d\n", bad==0?"OK":"FAIL", bad); return bad==0?0:1;}
'''
os.makedirs(os.path.join(HOME, "q1/canary"), exist_ok=True)
with open(os.path.join(HOME, "q1/canary/canary.cpp"), "w") as f: f.write(canary_src)
rc, _ = run(f"hipcc --offload-arch=gfx1010 -o {HOME}/q1/canary/canary {HOME}/q1/canary/canary.cpp 2>&1 | tail -3", 300)
rc2, out2 = run(f"{HOME}/q1/canary/canary", 120, env={"HIP_VISIBLE_DEVICES": "1"})
results["canary_ok"] = 1 if ("CANARY OK" in out2 and rc2 == 0) else 0
print(f"CANARY_OK={results['canary_ok']}", flush=True)

# step 5: -ngl tuning smoke (only if canary passed)
progress("ngl-smoke", 5, 6, "tuning")
model = os.path.join(DEST, SHARDS[0][0])
if results["canary_ok"]:
    for ngl in (4, 8, 12, 16):
        run("rocm-smi --showmeminfo vram 2>/dev/null | head -12", 60)
        t0 = time.time()
        rc, out = run(f"\"{BIN}/llama-cli\" -m '{model}' --mmap -ngl {ngl} -t 12 -n 16 --temp 0 -p 'The capital of France is' --no-display-prompt",
                      900, env={"HIP_VISIBLE_DEVICES": "1"}, label=f"ngl{ngl}")
        el = time.time() - t0
        ok = 1 if rc == 0 else 0
        results["ngl_results"][str(ngl)] = {"rc": rc, "secs": round(el)}
        print(f"NGL_ARM ngl={ngl} rc={rc} secs={el:.0f} ok={ok}", flush=True)
        if ok:
            results["ngl_pick"] = ngl
        else:
            break
else:
    print("NGL SMOKE SKIPPED: canary failed", flush=True)

run("rocm-smi --showclocks --showpower 2>/dev/null | head -30", 60)
run("df -h ~ | tail -1; sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", 60)
progress("done", 6, 6, "step2-complete")
print("Q1S2 RESULTS " + json.dumps(results), flush=True)
print(f"VERDICT Q1-STEP2: copy_ok={results['copy_ok']} server_build_rc={results['server_build_rc']} canary_ok={results['canary_ok']} ngl_pick={results['ngl_pick']} (per-arm detail in NGL_ARM lines above; step3 = bench + server left running at the picked split)", flush=True)
