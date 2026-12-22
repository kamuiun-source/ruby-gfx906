"""ckpt_spill.py PORT: enough distinct long chats on one slot that prompt checkpoints leave VRAM for host RAM, then
earlier chats again (their checkpoints restored). Run against a server in a container with a memory limit: a failed
host allocation must drop checkpoints, not end the server. Prints PASS|FAIL I.ckpt.check detail."""
import json, sys, urllib.request
B = "http://127.0.0.1:%s" % sys.argv[1]
def say(ok, c, d=""): print(("PASS" if ok else "FAIL"), "I.ckpt." + c, d, flush=True)
def chat(msgs):
    b = {"messages": msgs, "max_tokens": 24, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.Request(B + "/v1/chat/completions", data=json.dumps(b).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=900) as f: return json.load(f)["choices"][0]["message"]["content"]
def notes(i): return "\n".join("Note %d.%d: shelf %d holds %d boxes of %s." % (i, k, (k * 7 + i) % 97, (k * 13 + i) % 51,
                              ("nails", "screws", "bolts", "washers", "hinges")[(k + i) % 5]) for k in range(180))
chats = [[{"role": "user", "content": notes(i) + "\n\nWhich shelf holds the most boxes? One line."}] for i in range(8)]
first, ok = {}, True
try:
    for i, m in enumerate(chats): first[i] = chat(m)
    say(True, "fill", "8 long chats answered")
    a = chat(chats[0] + [{"role": "assistant", "content": first[0]}, {"role": "user", "content": "And the fewest? One line."}])
    say(bool(a), "follow-up", "chat 0 continued")
    again = chat(chats[3])
    say(again == first[3], "repeat-same", "chat 3 again: %s" % ("same reply" if again == first[3] else "reply differs"))
except Exception as e:
    say(False, "requests", "a request failed: %r" % e)
