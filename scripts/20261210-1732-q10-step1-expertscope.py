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
    {"id": "Q10", "label": "Q10 step1 running: expert watching on the 35B - RESEARCH ONLY: find llama.cpp expert-usage profiling switch in source tree/docs + CLI help; no generation", "state": "running"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q9 done/test 297, Q10 step1 running", flush=True)

def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

print("PROGRESS label=env done=0 total=6 value=header", flush=True)
rc, env = run("uname -r; python3 --version; date; cat /opt/rocm/.info/version 2>/dev/null; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -4", 60)
print("ENV: " + env.replace("\n", " | ")[:500], flush=True)
print("SRC_EXISTS=%d" % int(os.path.isdir(SRC)), flush=True)
rc, head = run("cd %s && git log --oneline -1 2>/dev/null; git rev-parse --short HEAD 2>/dev/null" % SRC, 30)
print("SRC_HEAD: " + head.replace("\n", " | ")[:200], flush=True)

print("PROGRESS label=grep1 done=1 total=6 value=expert-terms-source", flush=True)
# Compact, tail-safe: counts first, then unique matched lines capped.
for term in ["expert_usage", "expert-usage", "usage.*expert", "profile.*expert", "expert.*profile", "n_expert_used", "experts_used"]:
    rc, out = run("grep -rniE '%s' %s/common %s/src %s/include %s/tools %s/docs %s/examples 2>/dev/null | head -20" % (term, SRC, SRC, SRC, SRC, SRC, SRC), 60)
    lines = [l for l in out.splitlines() if l.strip()]
    print("TERM %s COUNT_HEAD=%d" % (term, len(lines)), flush=True)
    for l in lines[:8]:
        print("  HIT " + l[:220], flush=True)

print("PROGRESS label=grep2 done=2 total=6 value=arg-and-env", flush=True)
rc, out = run("grep -niE 'expert' %s/common/arg.cpp | head -30" % SRC, 60)
print("ARG_CPP_EXPERT_LINES=%d" % len([l for l in out.splitlines() if l.strip()]), flush=True)
for l in out.splitlines()[:20]:
    print("  ARG " + l[:220], flush=True)
rc, out = run("grep -rniE 'LLAMA_.*EXPERT|EXPERT.*(env|getenv)|getenv.*expert' %s/common %s/src %s/ggml 2>/dev/null | head -15" % (SRC, SRC, SRC), 60)
print("ENV_EXPERT: " + (out.replace("\n", " | ")[:600] if out else "NONE"), flush=True)

print("PROGRESS label=grep3 done=3 total=6 value=moe-internals", flush=True)
rc, out = run("grep -rniE 'expert' %s/src/llama-graph.cpp %s/src/llama-model.cpp 2>/dev/null | grep -iE 'count|hist|log|print|used|sel' | head -20" % (SRC, SRC), 60)
for l in out.splitlines()[:15]:
    print("  MOE " + l[:220], flush=True)
print("MOE_HITS=%d" % len([l for l in out.splitlines() if l.strip()]), flush=True)
rc, out = run("ls %s/build-vulkan/bin/ 2>/dev/null" % SRC, 30)
print("BINS: " + out.replace("\n", ",")[:400], flush=True)

print("PROGRESS label=help done=4 total=6 value=cli-help-expert", flush=True)
rc, out = run("%s/build-vulkan/bin/llama-cli --help 2>&1 | grep -niE 'expert|moe' | head -25" % SRC, 60)
print("HELP_EXPERT_LINES=%d" % len([l for l in out.splitlines() if l.strip()]), flush=True)
for l in out.splitlines()[:20]:
    print("  HELP " + l[:220], flush=True)
rc, out = run("grep -rniE 'expert' %s/docs/*.md 2>/dev/null | head -15" % SRC, 60)
for l in out.splitlines()[:10]:
    print("  DOC " + l[:220], flush=True)

print("PROGRESS label=state done=5 total=6 value=box-state", flush=True)
rc, tail = run("df -h / | tail -1; sudo -n dmesg 2>/dev/null | grep -ci 'general protection'", 60)
print("TAIL: " + tail.replace("\n", " | ")[:300], flush=True)
print("PROGRESS label=done done=6 total=6 value=step1-complete", flush=True)
print("VERDICT Q10-STEP1: research only - the HIT/ARG/HELP lines above name the expert-usage profiling switch (flag, env var, or log channel) or prove none exists in this tree; step2 runs the varied prompt battery with that switch on the 35B, or Q10 closes blocked-with-reason with the alternative named.", flush=True)
