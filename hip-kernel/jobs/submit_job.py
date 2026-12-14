#!/usr/bin/env python3
"""Submit a python job file to the Linux Joe Link agent and poll to completion.
Usage: submit_job.py <name> <jobfile> [poll_seconds]
Prints status lines; final block prints the job's output tail.
"""
import json, os, sys, time, urllib.request

BASE = "http://<box-ip>:8799"
hp = os.environ.get("HTTPS_PROXY", "")
proxy = hp.rsplit(":", 1)[0] + ":3130" if ":" in hp else hp
opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))

def req(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(BASE + path, data=data, method=method,
                               headers={"Content-Type": "application/json"})
    with opener.open(r, timeout=60) as resp:
        return json.loads(resp.read().decode())

def main():
    name, jobfile = sys.argv[1], sys.argv[2]
    poll = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    src = open(jobfile).read()
    ping = req("GET", "/ping")
    print("PING current_job:", ping.get("current_job"), flush=True)
    if ping.get("current_job"):
        print("BUSY - not submitting"); return 2
    sub = req("POST", "/submit", {"name": name, "script": src})
    jid = sub["job_id"]
    print("SUBMITTED", jid, flush=True)
    last_tail = ""
    while True:
        time.sleep(poll)
        st = req("GET", f"/status?id={jid}")
        state = st.get("state")
        tail = st.get("output_tail", "") or ""
        print(f"[{time.strftime('%H:%M:%S')}] state={state} tail_chars={len(tail)}", flush=True)
        last_tail = tail
        if state != "running":
            break
    print("=== FINAL STATE:", state, "===")
    print(last_tail[-6000:])
    return 0

if __name__ == "__main__":
    sys.exit(main())
