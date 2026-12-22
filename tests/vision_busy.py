# vision_busy.py PORT OUT.json IMGDIR [alone]: one image request (the "one" case of vision.py) on an idle server; without "alone"
# also that request and a two-image one while another slot writes a long reply (2+ slots). Every reply, the long one too, must be
# the one it gives alone. Prints PASS / FAIL lines; OUT.json holds the replies of the idle server ("one").
import base64, json, sys, threading, time, urllib.request
port, out, D = sys.argv[1:4]
U = "http://127.0.0.1:%s/v1/chat/completions" % port
im = lambda f: {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(open(D + "/" + f, "rb").read()).decode()}}
txt = lambda t: {"type": "text", "text": t}
IMG = {"one": [im("shapes.png"), txt("What shapes are in this image? One sentence.")],
       "two": [im("shapes.png"), im("chart.png"), txt("Describe each of these two images in one sentence each.")]}
LONG = "Write a detailed history of lighthouses, in many sections."
busy = threading.Event()
def ask(c, n, flag=None, eos=False):
    b = {"messages": [{"role": "user", "content": c}], "temperature": 0, "max_tokens": n, "ignore_eos": eos, "stream": True, "chat_template_kwargs": {"enable_thinking": False}}
    s = ""
    with urllib.request.urlopen(urllib.request.Request(U, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900) as r:
        for l in r:
            if l.startswith(b"data: {"):
                j = json.loads(l[6:])
                if "error" in j: raise RuntimeError(j["error"])
                s += (j.get("choices") or [{}])[0].get("delta", {}).get("content") or ""
                if flag and len(s) > 40: flag.set()
    return s
def say(ok, c, d): print("%s E.image.%s %s" % ("PASS" if ok else "FAIL", c, d), flush=True)
try:
    alone = {"one": ask(IMG["one"], 120)}
    say(bool(alone["one"].strip()) and "<|" not in alone["one"], "reply", repr(alone["one"][:90]))
    json.dump({"one": alone["one"]}, open(out, "w"), indent=1, ensure_ascii=False)
    if "alone" not in sys.argv[4:]:
        alone["two"] = ask(IMG["two"], 120); N = 1500; ref = ask(LONG, N, eos=True); got = {}
        def bg():
            try: got["long"] = ask(LONG, N, busy, True)
            except Exception as e: got["err"] = repr(e)
        th = threading.Thread(target=bg); th.start(); busy.wait(120); late = []
        for k in ("one", "two"):
            r = ask(IMG[k], 120); late.append(not th.is_alive())
            say(r == alone[k], "busy-" + k, ("the same reply as alone" if r == alone[k] else "differs: %r, alone %r" % (r[:70], alone[k][:70])) + (" (the other slot was done by then)" if late[-1] else ""))
        th.join()
        say(not late[0], "busy-overlap", "the first image request ran beside the long reply" if not late[0] else "the long reply ended too early: nothing was tested")
        say(got.get("long") == ref, "busy-long", "the long reply is the one it gives alone" if got.get("long") == ref else "the long reply differs %s" % got.get("err", ""))
except Exception as e: say(False, "error", repr(e)[:200])
