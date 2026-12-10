import subprocess, json, time, os

HOME = "/home/cory"
SRC = os.path.join(HOME, "src/llama.cpp")
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1", "label": "R1 CLOSED SUCCESS (test 282): stock torch matmul on 5700 XT via from-source rocBLAS", "state": "done"},
    {"id": "Q1-HIP-retry", "label": "Q1 HIP retry DONE (test 283): HIP 27.3/16.8 t/s, Vulkan 17.4 still wins", "state": "done"},
    {"id": "Q3-RPC-HIP-retry", "label": "Q3 RPC-HIP retry DONE (test 284): RPC-over-HIP 35B works, 13.3/19.2 t/s", "state": "done"},
    {"id": "Q5", "label": "Q5 DONE (tests 285-286): RPC-Vulkan all-VRAM 27B split PROVEN (38.7/18.3, VRAM 7402+7750 MB, RAM delta 20 MB)", "state": "done"},
    {"id": "Q6", "label": "Q6 DONE (test 289): speculative decoding speed-NEGATIVE with verified pairing - plain Gen 21.1 vs spec 9.6 t/s", "state": "done"},
    {"id": "Q7", "label": "Q7 DONE (tests 290-292): three overflow tiers - disk-mmap Gen 22.4, system RAM Gen 22.3 (RAM delta 13,851 MB), 5700-VRAM RPC Gen 20.1 (RAM delta 187 MB)", "state": "done"},
    {"id": "Q8", "label": "Q8 PASS (test 294): vision on the 5700 XT ALONE (Vulkan1) - Qwen3-VL-8B-Instruct answered 'A red circle.' Prompt 244.5 / Generation 60.8 t/s", "state": "done"},
    {"id": "Q9", "label": "Q9 DONE (test 297): two seats at once - Gen contention ~zero (A 22.8 solo vs 22.5 dual; B 87.1 vs 87.2); prompt on A -14.5%", "state": "done"},
    {"id": "Q10", "label": "Q10 step1 done/test 298 (partial, grep1 counts lost to tail); step2 running: tail-safe recount of expert-profiling terms across the whole llama.cpp tree, counts only, NO generation", "state": "running"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q10 step1 done/test 298, step2 running", flush=True)

def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

print("PROGRESS label=env done=0 total=3 value=header", flush=True)
rc, env = run("uname -r; python3 --version; date; cat /opt/rocm/.info/version 2>/dev/null; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -4", 60)
print("ENV: " + env.replace("\n", " | ")[:400], flush=True)
rc, head = run("cd %s && git log --oneline -1 2>/dev/null" % SRC, 30)
print("SRC_HEAD: " + head.replace("\n", " | ")[:160], flush=True)

print("PROGRESS label=counts done=1 total=3 value=term-census", flush=True)
# Counts ONLY (wc -l) so the whole result fits the agent tail by construction.
terms = ["expert_usage", "expert-usage", "expert usage", "usage.*expert",
         "profile.*expert", "expert.*profile", "expert.*hist", "hist.*expert",
         "expert.*count", "count.*expert", "--expert", "LLAMA_.*EXPERT"]
for term in terms:
    rc, out = run("grep -rniE '%s' %s/common %s/src %s/include %s/tools %s/docs %s/examples %s/ggml 2>/dev/null | wc -l" % (term, SRC, SRC, SRC, SRC, SRC, SRC, SRC), 90)
    print("COUNT term=%s n=%s" % (term, out.strip()[:20]), flush=True)
# Any hit at all for the two load-bearing terms gets its first 3 lines shown.
for term in ["expert_usage", "--expert"]:
    rc, out = run("grep -rniE '%s' %s/common %s/src %s/include %s/tools %s/docs %s/examples %s/ggml 2>/dev/null | head -3" % (term, SRC, SRC, SRC, SRC, SRC, SRC, SRC), 90)
    lines = [l for l in out.splitlines() if l.strip()]
    print("SAMPLE term=%s lines=%d %s" % (term, len(lines), (" | ".join(l[:150] for l in lines))[:400]), flush=True)
# Alternative channel check: does the MoE cache log anything countable?
rc, out = run("grep -rniE 'moe.cache|moe_cache' %s/src %s/common 2>/dev/null | grep -iE 'log|print|LOG' | head -5" % (SRC, SRC), 60)
lines = [l for l in out.splitlines() if l.strip()]
print("MOE_CACHE_LOG lines=%d %s" % (len(lines), (" | ".join(l[:150] for l in lines))[:400]), flush=True)

print("PROGRESS label=state done=2 total=3 value=box-state", flush=True)
rc, tail = run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ci 'general protection'", 60)
print("TAIL: " + tail.replace("\n", " | ")[:200], flush=True)
print("PROGRESS label=done done=3 total=3 value=step2-complete", flush=True)
print("VERDICT Q10-STEP2: recount only - COUNT lines above are the whole-tree census for every expert-profiling term; all-zero on the profiling terms = no switch exists in this tree and Q10 closes blocked-with-reason (alternative: instrument the selected_experts tensor path in llama-graph.cpp, or count via the MoE-cache route); any nonzero profiling hit names the switch for a step3 battery run.", flush=True)
