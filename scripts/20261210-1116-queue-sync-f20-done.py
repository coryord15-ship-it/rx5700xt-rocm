import json, os
HOME = os.path.expanduser("~")
print("PROGRESS label=queue done=0 total=1 value=writing-queue-json", flush=True)
q = {"updated": "2026-12-10 11:16 EST",
 "items": [
  {"name": "L5b watch page v1.4 deploy", "status": "done", "note": "agent v1.4 verified Dec 10 07:31"},
  {"name": "L4 Tensile generation / custom GEMM library gfx1010", "status": "done", "note": "CLOSED test 177: capstone FULL-VERIFIED 5,963.0 GFLOPS @6144, catalog 244 entries"},
  {"name": "L1 torch probes for gfx1010 (probe 3 source build)", "status": "done", "note": "PARTIAL PASS test 217: import + non-BLAS compute verified; stock torch matmul BLOCKED-WITH-REASON (rocBLAS launch path)"},
  {"name": "L3 library re-verification on Linux", "status": "done", "note": "CLOSED tests 218-221: INT8/INT4/fused-attention re-verified hand-HIP exact under HVD=1; catalog #2 BF16 blocked-with-reason (test 217)"},
  {"name": "F1 full-verify 9216 peak shape", "status": "done", "note": "FULL-VERIFIED test 222: median 5,981.2 GFLOPS @9216, maxerr 0.000011 bad=0"},
  {"name": "T1 torch matmul via our own GEMM", "status": "done", "note": "SUCCESS tests 223-227: torch matmul + nn.Linear verified exact on 5700 XT via w128k24padA (3,390 GFLOPS @1024, 5,721 @4096)"},
  {"name": "L2R llama.cpp Linux retry (HVD=1)", "status": "done", "note": "SUCCESS tests 228-230: HIP build runs on 5700 XT; Qwen2.5-0.5B Q4_K_M pp128 2,368.01 t/s, tg32 342.49 t/s; L2 blocked status superseded"},
  {"name": "F19 package refresh (T1/L2R)", "status": "done", "note": "package current through test 230; scripts 259/259; ALL MODULE HASHES MATCH; nothing posted"},
  {"name": "F20 package consistency refresh", "status": "done", "note": "scripts 260/260 (F19 sync snapshot in); hashes match; TEST-RECORD + LIBRARY-CATALOG identical; README 222->230 test-count drift fixed; nothing posted"},
  {"name": "F21 numbers audit", "status": "queued", "note": "next: re-check every headline number in README + RELEASE-NOTES against TEST-RECORD (incl. T1/L2R numbers); no posting; window closes 21:30 EST"}
 ]}
os.makedirs(os.path.join(HOME, "joe-link"), exist_ok=True)
with open(os.path.join(HOME, "joe-link", "queue.json"), "w") as f:
    json.dump(q, f, indent=1)
print("PROGRESS label=queue done=1 total=1 value=queue-json-written", flush=True)
print("queue.json written F20 done, F21 next", flush=True)
