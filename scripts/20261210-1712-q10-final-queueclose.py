import json, time, os
QDIR = "/home/cory/joe-link"
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "Q1-Q4", "label": "Q series COMPLETE (Q1 Vulkan PASS 250, Q2 249, Q3 265, Q4 break-even 267)", "state": "done"},
    {"id": "R1", "label": "R1 CLOSED SUCCESS (test 282): stock torch matmul on 5700 XT via from-source rocBLAS", "state": "done"},
    {"id": "Q1-HIP-retry", "label": "Q1 HIP retry DONE (test 283): HIP 27.3/16.8 t/s, Vulkan 17.4 still wins", "state": "done"},
    {"id": "Q3-RPC-HIP-retry", "label": "Q3 RPC-HIP retry DONE (test 284): RPC-over-HIP 35B works, 13.3/19.2 t/s", "state": "done"},
    {"id": "Q5", "label": "Q5 DONE (tests 285-286): RPC-Vulkan all-VRAM 27B split PROVEN", "state": "done"},
    {"id": "Q6", "label": "Q6 DONE (test 289): speculative decoding speed-NEGATIVE - plain Gen 21.1 vs spec 9.6 t/s", "state": "done"},
    {"id": "Q7", "label": "Q7 DONE (tests 290-292): disk-mmap 22.4 / RAM 22.3 / 5700-VRAM RPC 20.1 t/s", "state": "done"},
    {"id": "Q8", "label": "Q8 PASS (test 294): vision on the 5700 XT ALONE - 'A red circle.' Prompt 244.5 / Gen 60.8 t/s", "state": "done"},
    {"id": "Q9", "label": "Q9 DONE (test 297): two seats at once, generation contention ~zero", "state": "done"},
    {"id": "Q10", "label": "Q10 BLOCKED-WITH-REASON (test 300): no expert-profiling switch in this llama.cpp tree; all ambiguous samples structural. Alternative: instrument selected_experts in llama-graph.cpp / MoE-cache route. QUEUE CLOSED.", "state": "blocked"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q10 blocked-with-reason/test 300, queue closed", flush=True)
print("PROGRESS label=done done=1 total=1 value=queue-closed", flush=True)
