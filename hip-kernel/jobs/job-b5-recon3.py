#!/usr/bin/env python3
"""HIP B5 recon3: full config keys (one line) + tokenizer routes on the box
(llama.cpp binaries, tokenizer.json size, pip cache). Read-only."""
import json, os, subprocess, time
os.nice(10)
HOME = "/home/user"
MODEL = "/mnt/nvme-stage/auth-models/Qwen2.5-3B-Instruct"
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
hb("B5-recon3 start")
cfg = json.load(open(f"{MODEL}/config.json"))
keys = ["hidden_size","num_hidden_layers","num_attention_heads","num_key_value_heads",
        "intermediate_size","tie_word_embeddings","rope_theta","max_position_embeddings",
        "rms_norm_eps","vocab_size","bos_token_id","eos_token_id","torch_dtype","head_dim"]
out("CFG " + " ".join(f"{k}={cfg.get(k)}" for k in keys))
rc, o = run(f"ls -la {MODEL}/ | awk '{{print $5, $9}}'")
out("MODEL FILES: " + " | ".join(o.split()))
rc, o = run("ls ~/src/llama.cpp/build/bin 2>/dev/null; ls ~/src/llama.cpp 2>/dev/null | head; which llama-tokenize llama-cli 2>/dev/null; find / -name 'llama-tokenize' -not -path '/proc/*' 2>/dev/null | head -3")
out("LLAMA: " + o.strip().replace("\n", " | ")[:600])
rc, o = run(f"{HOME}/venv-torch-build/bin/python -c \"import torch; print('cuda avail', torch.cuda.is_available())\" 2>&1 | tail -1")
out("TORCH: " + o.strip()[:200])
hb("done")
