# video.py PORT OUT.json DIR (tests/img): video requests at temperature 0 against a g9-server with --mmproj (Qwen3-VL style).
# DIR holds seg.mp4 (4 x 2 s backgrounds red, green, blue, yellow; a white square moving left to right), still.mp4
# (tests/img/shapes.png held for 2 s, lossless) and shapes.png. Prints PASS/FAIL lines; writes the replies.
import base64, json, sys, time, urllib.request, urllib.error
port, out, D = sys.argv[1], sys.argv[2], sys.argv[3]
B = "http://127.0.0.1:%s" % port
def data(f, mime):
    return "data:%s;base64,%s" % (mime, base64.b64encode(open(D + "/" + f, "rb").read()).decode())
vid = lambda f, **kw: {"type": "video_url", "video_url": dict(url=data(f, "video/mp4"), **kw)}
img = lambda f: {"type": "image_url", "image_url": {"url": data(f, "image/png")}}
txt = lambda t: {"type": "text", "text": t}
def ask(content, max_tokens=120):
    b = {"messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": max_tokens,
         "chat_template_kwargs": {"enable_thinking": False}}
    t = time.time()
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(B + "/v1/chat/completions", json.dumps(b).encode(),
                                                                    {"Content-Type": "application/json"}), timeout=1200))
    except urllib.error.HTTPError as e:
        return None, e.code, e.read().decode()[:300], time.time() - t
    return r["choices"][0]["message"].get("content") or "", 200, r.get("usage"), time.time() - t
res = {}
def check(name, ok, detail):
    print("%s V.%s %s" % ("PASS" if ok else "FAIL", name, detail)); sys.stdout.flush()
m = json.load(urllib.request.urlopen(B + "/v1/models"))
meta = m["data"][0].get("meta", {})
check("meta", meta.get("video") is True, json.dumps(meta))
Q_SEG = "The background colour of this video changes over time. List the background colours in the order they appear, then say in which direction the white square moves. Two sentences."
a, code, u, dt = ask([vid("seg.mp4"), txt(Q_SEG)])
res["seg"] = a
lo = (a or "").lower()
pos = [lo.find(c) for c in ("red", "green", "blue", "yellow")]
check("seg.order", code == 200 and all(p >= 0 for p in pos) and pos == sorted(pos), "%.1f s %s %r" % (dt, u, a))
check("seg.motion", code == 200 and "right" in lo, "")
a1, code1, u1, dt1 = ask([vid("seg.mp4"), txt(Q_SEG)])   # the same again: frames from the encoder cache, prefix reuse
check("seg.repeat-same", a1 == a, "%.1f s (first %.1f s) %s" % (dt1, dt, u1))
a, code, u, dt = ask([vid("seg.mp4", fps=1, max_frames=4), txt(Q_SEG)])
res["seg-fps1-max4"] = a
check("seg.opts", code == 200 and bool(a), "%.1f s %s %r" % (dt, u, a))
Q_SH = "What shapes are in this %s, and what colours are they? One sentence."
ai, code, u, dt = ask([img("shapes.png"), txt(Q_SH % "image")])
av, code2, u2, dt2 = ask([vid("still.mp4", max_frames=2), txt(Q_SH % "image")])
res["still-image"] = ai; res["still-video"] = av
print("INFO image: %r (%s)\nINFO video: %r (%s)" % (ai, u, av, u2))
check("still.same-answer", ai == av, "identical" if ai == av else "differs (compare by eye)")
# the order question the other way round: is the model reading time, not just the colour set?
a, code, u, dt = ask([vid("seg.mp4"), txt("What is the background colour at the very end of this video, and at the very beginning? One sentence.")])
res["seg-ends"] = a
lo = (a or "").lower()
check("seg.ends", code == 200 and "yellow" in lo and "red" in lo, "%r" % a)
# errors: a path without --video-dir, a broken video
_, code, msg, _ = ask([{"type": "video_url", "video_url": {"url": "/etc/passwd"}}, txt("hi")])
check("err.path", code == 400, "%s %s" % (code, msg))
_, code, msg, _ = ask([{"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + base64.b64encode(b"not a video" * 50).decode()}}, txt("hi")])
check("err.garbage", code == 400, "%s %s" % (code, msg))
json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
