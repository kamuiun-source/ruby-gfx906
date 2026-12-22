#!/usr/bin/env python3
"""nested_read.py PORT TEXTFILE: a short prompt arrives while a long one is read in turns with a reply (server: G9_OVERLAP=0).
The short one is read between two parts of the long one, on the same model; all three must finish. Last line: PASS|FAIL detail."""
import json, sys, threading, time, urllib.request
port, path = sys.argv[1:3]
text = open(path, errors="replace").read()
text = (text * (44000 // max(1, len(text)) + 1))[:44000]
out = {}
def go(name, prompt, n):
    t0 = time.time()
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0}
    req = urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % port, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        u = json.load(urllib.request.urlopen(req, timeout=90))["usage"]
        out[name] = "%s: %d tokens read, %d written, %.1f s" % (name, u["prompt_tokens"], u["completion_tokens"], time.time() - t0)
    except Exception as e: out[name] = None; print(name, "failed:", repr(e))
jobs = [("reply", "Write a long guide to sorting.", 600), ("long", text + "\nSum this up.", 20), ("short", text[20000:24000][::-1] + "\nSum this up.", 20)]
th = [threading.Thread(target=go, args=j) for j in jobs]
for t, wait in zip(th, (0.5, 1.5, 0)): t.start(); time.sleep(wait)
for t in th: t.join()
ok = len(out) == 3 and all(out.values())
print("PASS" if ok else "FAIL", "; ".join(out[k] or k + ": no answer in 90 s" for k in out))
