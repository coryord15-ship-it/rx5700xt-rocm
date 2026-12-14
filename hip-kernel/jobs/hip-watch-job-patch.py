#!/usr/bin/env python3
"""Stage the HIP tab change for the Linux Joe Link watch page:
1) write ~/joe-link/hip-phases.json (seeded from the HIP build state),
2) back up the agent source,
3) apply exact-match replacements to joe-link-linux.py (remove GRID +
   LIVE TEST tabs from the page, add a HIP KERNEL tab as the default,
   add a /hip JSON route fed by live job state + the phases file),
4) py_compile the result. NO restart here. Aborts without writing if
   any pattern fails to match exactly once."""
import json, os, py_compile, shutil, time

def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")

SRC = "/home/user/joe-link/joe-link-linux.py"
BAK = SRC + ".bak-20261213-hip-tab"
PHASES = "/home/user/joe-link/hip-phases.json"

hb("write phases file")
phases = {
  "headline": "B8-X2 packed-format kernel for the RX 5700 XT (gfx1010). Stock ROCm ships no FP16 library for this card — this kernel is where the house format gets its speed.",
  "updated": "2026-12-13T22:38:00",
  "items": [
    {"name": "Phase A — inspections", "state": "done",
     "note": "Layout frozen: 34-byte blocks, byte-identical to ggml Q8_0. Timing-harness-first (rocprof counters are dead on gfx1010)."},
    {"name": "B1 — kernel v1", "state": "done",
     "note": "Correct vs the FP64 anchor. GEMV 293.5 GB/s — 19.4x the FP16-carrier route. GEMM below carrier (untiled)."},
    {"name": "B2 — assembly probes + tiling", "state": "done",
     "note": "The dot4 instruction returns zeros on this silicon — closed. Tiled GEMM ties the carrier at 4096-cubed (4,979 vs 5,052 GFLOPS). GEMV up to 319 GB/s."},
    {"name": "B3 — torch op on real weights", "state": "done",
     "note": "All correctness PASS on real Qwen2.5-3B tensors. Decode 6.4x-19.9x vs carrier; batch 64 wins everywhere; batch 256 shape-dependent."},
    {"name": "B4 — GEMV combo + SDWA sign-correction", "state": "running",
     "note": "GEMV combo: no gain over 319 GB/s — the window structure is the limiter. SDWA sign-correction GEMM in progress."},
    {"name": "B5 — end-to-end tokens/sec", "state": "todo",
     "note": "Runtime integration. No tok/s figure exists until this runs — none is quoted before then."}
  ]
}
with open(PHASES, "w") as f:
    json.dump(phases, f, indent=1)
out("PHASES written " + str(os.path.getsize(PHASES)) + " B")

hb("backup + patch source")
src = open(SRC).read()
if not os.path.exists(BAK):
    shutil.copy2(SRC, BAK)
out("BACKUP " + BAK)

REPL = []

# P1: tab buttons -- HIP first/default, GRID + LIVE TEST removed
REPL.append((
 '<div><button class="tab on" id="tabJobs">JOBS</button><button class="tab" id="tabMon">MONITOR</button><button class="tab" id="tabGrid">GRID</button><button class="tab" id="tabLive">LIVE TEST</button></div>',
 '<div><button class="tab on" id="tabHip">HIP KERNEL</button><button class="tab" id="tabJobs">JOBS</button><button class="tab" id="tabMon">MONITOR</button></div>'))

# P2a: Jobs page starts hidden (HIP is the landing tab)
REPL.append(('<div id="pageJobs">', '<div id="pageJobs" style="display:none">'))

# P2b: page divs -- drop Grid/Live pages, add HIP page
REPL.append((
 '<div id="pageGrid" style="display:none"><div id="grid">loading…</div></div>\n<div id="pageLive" style="display:none"><div id="live">loading…</div></div>',
 '<div id="pageHip"><div id="hip">loading…</div></div>'))

# P3: tab switching
old_show = """let TAB='jobs';
function show(t){TAB=t;
document.getElementById('pageJobs').style.display=t=='jobs'?'block':'none';
document.getElementById('pageMon').style.display=t=='mon'?'block':'none';
document.getElementById('pageGrid').style.display=t=='grid'?'block':'none';
document.getElementById('pageLive').style.display=t=='live'?'block':'none';
document.getElementById('tabJobs').className='tab'+(t=='jobs'?' on':'');
document.getElementById('tabMon').className='tab'+(t=='mon'?' on':'');
document.getElementById('tabGrid').className='tab'+(t=='grid'?' on':'');
document.getElementById('tabLive').className='tab'+(t=='live'?' on':'');
if(t=='grid') tickGrid(); if(t=='live') tickLive(); if(D) render();}
document.getElementById('tabJobs').onclick=()=>show('jobs');
document.getElementById('tabMon').onclick=()=>show('mon');
document.getElementById('tabGrid').onclick=()=>show('grid');
document.getElementById('tabLive').onclick=()=>show('live');"""
new_show = """let TAB='hip';
function show(t){TAB=t;
document.getElementById('pageJobs').style.display=t=='jobs'?'block':'none';
document.getElementById('pageMon').style.display=t=='mon'?'block':'none';
document.getElementById('pageHip').style.display=t=='hip'?'block':'none';
document.getElementById('tabJobs').className='tab'+(t=='jobs'?' on':'');
document.getElementById('tabMon').className='tab'+(t=='mon'?' on':'');
document.getElementById('tabHip').className='tab'+(t=='hip'?' on':'');
if(t=='hip') tickHip(); if(D) render();}
document.getElementById('tabJobs').onclick=()=>show('jobs');
document.getElementById('tabMon').onclick=()=>show('mon');
document.getElementById('tabHip').onclick=()=>show('hip');"""
REPL.append((old_show, new_show))

# P4: HIP render/tick JS, inserted before the main tick()
hip_js = """let HP=null;
function esc(t){return String(t==null?'':t).replace(/&/g,'&amp;').replace(/</g,'&lt;');}
function renderHip(){let el=document.getElementById('hip'); if(!el) return;
if(!HP){el.innerHTML='<div>loading…</div>'; return;}
let s='';
let P=HP.phases||{};
s+='<div class="panel" style="border:2px solid #ffb300"><div style="font-size:1.3em;font-weight:bold">HIP KERNEL — B8-X2 on the 5700 XT</div>'
 +(P.headline?'<div style="font-size:1.1em">'+esc(P.headline)+'</div>':'')
 +(P.updated?'<div class="small">phase notes updated '+fmtT(P.updated)+'</div>':'')+'</div>';
if(HP.current_job){s+='<div class="panel" style="border:2px solid #42a5f5"><div style="font-size:1.25em;font-weight:bold">RUNNING NOW: '+esc(HP.current_job)+'</div></div>';}
else{s+='<div class="panel"><div style="font-size:1.25em;font-weight:bold">IDLE — between HIP jobs</div></div>';}
(HP.bars||[]).forEach(b=>{s+='<div>'+esc(b.label)+' — '+esc(b.value)+bar(100*b.done/Math.max(1,b.total))+'</div>';});
(P.items||[]).forEach(it=>{
if(it.state=='done'){s+='<div class="panel"><div style="font-size:1.3em;font-weight:bold">'+esc(it.name)+'</div><div style="color:#4caf50;font-size:1.1em;font-weight:bold">DONE</div>'+(it.note?'<div>'+esc(it.note)+'</div>':'')+'</div>';}
else if(it.state=='running'){s+='<div class="panel" style="border:2px solid #42a5f5"><div style="font-size:1.3em;font-weight:bold">'+esc(it.name)+'</div><div style="color:#42a5f5;font-weight:bold;font-size:1.1em">IN PROGRESS</div>'+(it.note?'<div>'+esc(it.note)+'</div>':'')+'</div>';}
else{s+='<div class="panel"><div style="font-size:1.3em;font-weight:bold">'+esc(it.name)+'</div><div class="small">NOT STARTED YET</div>'+(it.note?'<div>'+esc(it.note)+'</div>':'')+'</div>';}});
s+='<h3>RECENT HIP RUNS</h3>';
let runs=HP.runs||[];
s+= runs.length ? runs.map(r=>'<div>'+esc(r.job_id)+' — '+esc(r.state)+(r.finished?' — finished '+fmtT(r.finished):'')+'</div>').join('') : '<div class="small">none yet</div>';
s+='<h3>LIVE LOG</h3><pre>'+esc(HP.log_tail||'(no job running)')+'</pre>';
el.innerHTML=s;}
async function tickHip(){try{HP=await (await fetch('/hip')).json(); if(TAB=='hip') renderHip();}catch(e){}}
setInterval(()=>{if(TAB=='hip') tickHip();}, 3000);
tickHip();
async function tick(){try{D=await (await fetch('/watch-data')).json(); render();}catch(e){}}"""
REPL.append(("async function tick(){try{D=await (await fetch('/watch-data')).json(); render();}catch(e){}}", hip_js))

# P5: python _hip_data() before the handler class
hip_py = '''

def _hip_data():
    """HIP kernel series readout for /hip: live job state (same machinery
    as /watch-data) + phase checklist from ~/joe-link/hip-phases.json
    (maintained alongside the HIP build; absent file -> empty phases)."""
    bars = []
    log_tail = ""
    if _current["job_id"]:
        try:
            with open(os.path.join(JOBS_DIR, _current["job_id"], "output.txt")) as f:
                txt = f.read()
            bars = _progress_bars(txt)
            log_tail = txt[-4000:]
        except Exception:
            bars = []
    phases = {}
    try:
        with open(os.path.expanduser("~/joe-link/hip-phases.json")) as f:
            phases = json.load(f)
    except Exception:
        phases = {}
    runs = [h for h in _history if "hip" in str(h.get("job_id", ""))]
    return {"current_job": _current["job_id"], "bars": bars,
            "log_tail": log_tail, "phases": phases, "runs": runs,
            "server_time": datetime.now().isoformat()}


class H(BaseHTTPRequestHandler):'''
REPL.append(("class H(BaseHTTPRequestHandler):", hip_py.lstrip("\n")))

# P6: /hip route after /livetest
REPL.append((
 '        if path == "/livetest":\n            return self._json(_livetest_data())',
 '        if path == "/livetest":\n            return self._json(_livetest_data())\n        if path == "/hip":\n            return self._json(_hip_data())'))

for i, (old, new) in enumerate(REPL, 1):
    n = src.count(old)
    if n != 1:
        out(f"ABORT pattern {i} matched {n} times (need exactly 1) — source NOT written")
        raise SystemExit(1)
    src = src.replace(old, new)
    out(f"pattern {i} ok")

with open(SRC, "w") as f:
    f.write(src)
out("WROTE " + SRC + " " + str(len(src)) + " chars")
py_compile.compile(SRC, doraise=True)
out("PY_COMPILE ok")
hb("patch DONE (no restart performed)")
out("[done] patch")
