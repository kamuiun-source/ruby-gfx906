# agent.py PORT OUTDIR TAG: a three-step agent exchange (answer in content, a streamed tool call, the answer after the
# tool result). Prints "PASS|FAIL D.agent.<step> detail" lines; the full replies go to OUTDIR/TAG-r<n>.json.
import json, sys, urllib.request
port, o, L = sys.argv[1], sys.argv[2], sys.argv[3]
url = "http://127.0.0.1:%s/v1/chat/completions" % port
tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a file from disk",
          "parameters": {"type": "object", "properties": {"file_path": {"type": "string", "description": "Absolute path"}}, "required": ["file_path"]}}},
         {"type": "function", "function": {"name": "run_shell_command", "description": "Run a shell command",
          "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
sysm = {"role": "system", "content": "You are a coding agent working in /work/app. Use the tools to inspect files before answering."}
def post(body, stream=False):
    body = dict(body, max_tokens=4096, stream=stream, temperature=0)
    r = urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900)
    if not stream: return json.load(r)
    rs, ct, calls, fin = "", "", {}, None
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]": continue
        d = json.loads(line[6:])
        if "error" in d: return {"error": d["error"]}
        ch = d["choices"][0]; de = ch.get("delta", {})
        rs += de.get("reasoning_content") or ""; ct += de.get("content") or ""
        for tc in de.get("tool_calls") or []:
            c = calls.setdefault(tc["index"], {"id": "", "name": "", "arguments": ""})
            c["id"] = tc.get("id") or c["id"]; fn = tc.get("function", {})
            c["name"] += fn.get("name") or ""; c["arguments"] += fn.get("arguments") or ""
        fin = ch.get("finish_reason") or fin
    return {"reasoning": rs, "content": ct, "calls": [calls[k] for k in sorted(calls)], "finish": fin}
def chk(name, cond, info): print("%s D.agent.%s %s" % ("PASS" if cond else "FAIL", name, info), flush=True)
try:
    r1 = post({"messages": [{"role": "user", "content": "What is 17 * 23? Answer with the number."}]})
    json.dump(r1, open("%s/%s-r1.json" % (o, L), "w"), indent=1)
    m = r1["choices"][0]["message"]
    chk("answer", "391" in (m.get("content") or ""), "content=%r" % (m.get("content") or "")[:60])
    user = {"role": "user", "content": "What port does the server in /work/app/server.py listen on?"}
    r2 = post({"messages": [sysm, user], "tools": tools}, stream=True)
    json.dump(r2, open("%s/%s-r2.json" % (o, L), "w"), indent=1)
    ok2 = bool(r2.get("calls")) and r2.get("finish") == "tool_calls"
    chk("tool-call", ok2, "finish=%s calls=%s" % (r2.get("finish"), [(c["name"], c["arguments"][:60]) for c in r2.get("calls", [])]))
    if ok2:
        c = r2["calls"][0]
        asst = {"role": "assistant", "content": r2["content"], "reasoning_content": r2["reasoning"],
                "tool_calls": [{"id": c["id"] or "call_1", "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}]}
        res = "import http.server\nPORT = 8731\nhttp.server.test(port=PORT)\n" if c["name"] == "read_file" else "server.py: PORT = 8731"
        r3 = post({"messages": [sysm, user, asst, {"role": "tool", "tool_call_id": c["id"] or "call_1", "content": res}], "tools": tools}, stream=True)
        json.dump(r3, open("%s/%s-r3.json" % (o, L), "w"), indent=1)
        # the answer, or a further well-formed call (a model may check more before answering): either is a working agent
        ok3 = "8731" in r3.get("content", "") or (r3.get("finish") == "tool_calls" and all(c["name"] in ("read_file", "run_shell_command") for c in r3.get("calls", [])))
        chk("after-tool", ok3, "finish=%s content=%r" % (r3.get("finish"), r3.get("content", "")[:80]))
    else: chk("after-tool", False, "no call to answer")
except Exception as e:
    chk("run", False, "error %s" % str(e)[:200])
