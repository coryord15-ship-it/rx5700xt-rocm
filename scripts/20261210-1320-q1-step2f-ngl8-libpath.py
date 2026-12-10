#!/usr/bin/env python3
# Q1 step2f: -ngl 8 arm with ROCBLAS_TENSILE_LIBPATH pointed at OUR generated gfx1010 Tensile library (L4 step9 msgpack .dat at ~/tensile-gfx1010-trial/out-msgpack/library/gfx1010). Step2e-resume (test 238) loaded the model and reached the prompt, then aborted rc=134: rocBLAS has no gfx1010 TensileLibrary.dat in /opt/rocm. This arm tests whether our generated library gets llama past that abort (rb_smoke segfaulted with it in tests 109-112, but llama's call path is untested).
# ("stop this run and switch to the next one" / move on to the next step;
# do NOT re-run the -ngl 4 arm). Step2d (test 237) ended on its own per-arm
# cap: ngl=4 rc=-99 at 1519 s, no generation, canary_ok=1.
# Changes vs step2d: (1) only the ngl=8 arm; (2) heartbeat snapshot uses
# `ps -C llama-cli` ONLY -- step2d's `pgrep -a -f llama-cli` snapshot timed
# out after 15 s on EVERY heartbeat (self-matching pattern), so no child
# state was ever captured; (3) a pre-arm stray check with ps -C (no -f
# self-match) and VRAM read, since step2d's post-arm rocm-smi showed
# 3,486,420,992 B still used on GPU[1].
import subprocess, os, sys, time, json, threading, queue

HOME = os.path.expanduser("~")
DEST = os.path.join(HOME, "q1/models/qwen4-35b-a3b")
MODEL = os.path.join(DEST, "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
BIN = os.path.join(HOME, "src/llama.cpp/build-hip-gfx1010/bin")

def progress(label, done, total, value):
    print(f"PROGRESS label={label} done={done} total={total} value={value}", flush=True)

def run(cmd, timeout=120, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    print(f"$ {cmd}", flush=True)
    try:
        p = subprocess.run(cmd, shell=True, timeout=timeout, env=e,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        out = p.stdout or ""
        print(out[-2000:], flush=True)
        print(f"rc={p.returncode}", flush=True)
        return p.returncode, out
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {timeout}s", flush=True)
        return -99, ""

def run_stream(cmd, timeout, env=None, label="stream"):
    e = dict(os.environ)
    if env: e.update(env)
    print(f"$ {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, env=e, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    q = queue.Queue()
    def reader():
        try:
            for line in p.stdout:
                q.put(line)
        except Exception:
            pass
        q.put(None)
    threading.Thread(target=reader, daemon=True).start()
    t0 = time.time()
    last_hb = t0
    collected = []
    timed_out = False
    while True:
        try:
            line = q.get(timeout=5)
            if line is None:
                break
            collected.append(line)
            sys.stdout.write(line if line.endswith("\n") else line + "\n")
            sys.stdout.flush()
        except queue.Empty:
            pass
        now = time.time()
        if now - last_hb >= 30:
            progress(label, 0, 0, f"elapsed-{int(now-t0)}s")
            try:
                snap = subprocess.run(
                    "ps -o pid,stat,rss,etime -C llama-cli 2>/dev/null | head -3; free -m | head -2",
                    shell=True, timeout=10, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                print("HEARTBEAT_SNAP " + (snap.stdout or "").replace("\n", " | ")[:600], flush=True)
            except Exception as ex:
                print(f"HEARTBEAT_SNAP failed: {ex}", flush=True)
            last_hb = now
        if now - t0 > timeout:
            timed_out = True
            p.kill()
            break
        if p.poll() is not None and q.empty():
            break
    try:
        rc = p.wait(timeout=10)
    except Exception:
        p.kill(); rc = -98
    el = time.time() - t0
    if timed_out:
        rc = -99
    print(f"STREAM_END label={label} rc={rc} secs={el:.0f}", flush=True)
    return rc, "".join(collected), el

# step 0: queue.json
qj = {"queue": [
    {"item": "Q1 step2 source + llama-server build + canary", "status": "done", "note": "test 233: shards copied exact, server built, canary OK; -ngl smoke failed on --mmap flag"},
    {"item": "Q1 step2b -ngl tuning smoke (corrected mmap flag)", "status": "failed", "note": "test 234: killed-stall at ngl=4 arm - buffered output, no verdict"},
    {"item": "Q1 step2c -ngl tuning smoke (streaming, arms 4/8)", "status": "failed", "note": "test 235: ended abruptly mid-arm at elapsed-301s, inconclusive"},
    {"item": "Q1 step2c-diag (stray process / canary / RAM check)", "status": "done", "note": "test 236: stray_llama=0, canary_ok=1, RAM 28G available"},
    {"item": "Q1 step2d -ngl tuning smoke retry (arms 4/8)", "status": "failed", "note": "test 237: ngl=4 hit its 1519s per-arm cap rc=-99, no generation; canary OK; Cory directed move on, no ngl=4 re-run"},
    {"item": "Q1 step2e -ngl 8 arm alone (Cory's direction)", "status": "failed", "note": "test 238: model loaded, prompt reached, abort rc=134 at 552s - rocBLAS no gfx1010 TensileLibrary.dat"},
    {"item": "Q1 step2f -ngl 8 with our generated gfx1010 Tensile library", "status": "running"},
    {"item": "Q1 step3 llama-bench + llama-server left running (split placement)", "status": "queued"},
    {"item": "Q2 stash-card pretest (5700 VRAM cache tier for 9070)", "status": "queued"},
    {"item": "Q3 both cards together (HIP+RPC / Vulkan arms)", "status": "queued"},
    {"item": "Q4 key register in 5700 VRAM", "status": "queued"},
    {"item": "F-series (F21+)", "status": "suspended", "note": "suspended until Q1 closes"},
], "updated": time.strftime("%Y-%m-%d %H:%M:%S EST")}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link/queue.json"), "w") as f:
    json.dump(qj, f, indent=1)
print("queue.json written: Q1 step2f running", flush=True)

progress("env", 0, 5, "header")
run("uname -r; python3 --version; cat /opt/rocm-7.2.4/.info/version 2>/dev/null; ls -la " + DEST, 60)
run("rocm-smi --showclocks --showpower 2>/dev/null | head -30", 60)
run("free -g | head -2; df -h ~ | tail -1", 60)

results = {"canary_ok": 0, "stray_llama": -1, "ngl_pick": 0, "ngl_results": {}}

# step 1: stray check (ps -C only; no pgrep -f self-match)
progress("stray-check", 1, 5, "ps-C-llama-cli")
rc_s, out_s = run("ps -o pid,stat,rss,etime -C llama-cli 2>/dev/null; echo STRAY_PS_RC=$?", 60)
body = [ln for ln in out_s.splitlines() if ln.strip() and not ln.strip().startswith("PID") and "STRAY_PS_RC" not in ln and not ln.startswith("ps -o")]
results["stray_llama"] = 1 if body else 0
print(f"STRAY_LLAMA={results['stray_llama']}", flush=True)
run("rocm-smi --showmeminfo vram 2>/dev/null | head -12", 60)

# step 2: canary
progress("canary", 2, 5, "hip-vecadd-gfx1010")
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
run(f"hipcc --offload-arch=gfx1010 -o {HOME}/q1/canary/canary {HOME}/q1/canary/canary.cpp 2>&1 | tail -3", 300)
rc2, out2 = run(f"{HOME}/q1/canary/canary", 120, env={"HIP_VISIBLE_DEVICES": "1"})
results["canary_ok"] = 1 if ("CANARY OK" in out2 and rc2 == 0) else 0
print(f"CANARY_OK={results['canary_ok']}", flush=True)

# step 3: -ngl 8 arm ONLY, streamed + verbose, 1500 s cap
progress("ngl-smoke", 3, 5, "streaming-arm-8-only")
if results["canary_ok"]:
    run("rocm-smi --showmeminfo vram 2>/dev/null | head -12", 60)
    libpath = os.path.join(HOME, "tensile-gfx1010-trial/out-msgpack/library/gfx1010")
    run(f"ls -la {libpath} 2>&1 | head -8; ls -la {libpath}/TensileLibrary.dat 2>&1", 60)
    rc, out, el = run_stream(
        f"\"{BIN}/llama-cli\" -m '{MODEL}' -ngl 8 -t 12 -n 16 --temp 0 -v -p 'The capital of France is' --no-display-prompt",
        1200, env={"HIP_VISIBLE_DEVICES": "1", "ROCBLAS_TENSILE_LIBPATH": libpath}, label="ngl8-libpath")
    ok = 1 if rc == 0 else 0
    results["ngl_results"]["8"] = {"rc": rc, "secs": round(el)}
    print(f"NGL_ARM ngl=8 rc={rc} secs={el:.0f} ok={ok}", flush=True)
    if ok:
        results["ngl_pick"] = 8
    run("rocm-smi --showmeminfo vram 2>/dev/null | head -12", 60)
else:
    print("NGL SMOKE SKIPPED: canary failed", flush=True)

run("rocm-smi --showclocks --showpower 2>/dev/null | head -30", 60)
run("df -h ~ | tail -1; sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", 60)
progress("done", 5, 5, "step2f-complete")
print("Q1S2F RESULTS " + json.dumps(results), flush=True)
print(f"VERDICT Q1-STEP2F: canary_ok={results['canary_ok']} stray_llama={results['stray_llama']} ngl_pick={results['ngl_pick']} (ngl=8 with ROCBLAS_TENSILE_LIBPATH=our generated gfx1010 library; if pick=8, step3 = bench + server at ngl=8; if it fails, HIP-GPU route for Q1 is blocked-with-reason on the rocBLAS wall and the pivot is the Vulkan build)", flush=True)
