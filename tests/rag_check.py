#!/usr/bin/env python3
# Embeddings / reranking (g9-server --embed / --rerank) against llama.cpp on the same GGUF.
#
#   rag_check.py bless embed  URL [URL2] OUT.json   llama-server (--embedding --pooling last) at URL: the reference
#                                                   vectors; URL2 (optional) a second llama-server on the same GGUF on
#                                                   another backend (CPU vs GPU): llama.cpp's own noise, kept in OUT
#   rag_check.py bless rerank URL [URL2] OUT.json   the same for llama-server --rerank (scores)
#   rag_check.py check embed  URL REF.json          g9-server at URL: every cosine to the reference >= min(0.999, llama
#                                                   noise); also dimensions / base64 / token-array input / errors
#   rag_check.py check rerank URL REF.json          scores in the same order as the reference, each within 0.02
#   rag_check.py off URL                            a server started without --embed / --rerank: both routes 501
# Prints one "PASS|FAIL name detail" line a check; exit status 1 if any failed. Standard library only.
import base64, json, math, struct, sys, urllib.error, urllib.request

HERE = __file__.rsplit("/", 1)[0] if "/" in __file__ else "."

TEXTS = [
    "Hello",
    "The quick brown fox jumps over the lazy dog.",
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: What is the capital of China?",
    "The capital of China is Beijing.",
    "Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects and is responsible "
    "for the movement of planets around the sun.",
    "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
    "Der Rhein ist einer der längsten Flüsse Europas und fließt durch die Schweiz, Deutschland und die Niederlande.",
    "東京は日本の首都であり、世界で最も人口の多い都市圏の一つです。",
    "SELECT name, COUNT(*) FROM orders o JOIN users u ON u.id = o.user_id GROUP BY name HAVING COUNT(*) > 3;",
    "MI50 cards have 32 GB of HBM2 memory and no matrix cores; int8 dot products do most of the work.",
]

QUERY = "What is the capital of China?"
DOCS = [
    "The capital of China is Beijing.",
    "Gravity is a force that attracts two bodies towards each other.",
    "Beijing has been the political centre of China for most of the past eight centuries.",
    "Shanghai is the largest city in China by population.",
    "Paris is the capital of France.",
    "China's capital city hosts the central government and the National People's Congress.",
    "The Great Wall of China stretches for thousands of kilometres.",
    "Bananas are rich in potassium.",
]


def long_text():   # a ~2K-token text: a long input through the same path
    try:
        with open(HERE + "/longprompt.txt", encoding="utf-8") as f:
            return f.read()[:8000]
    except OSError:
        return " ".join(TEXTS) * 20


def post(url, path, body, want_status=200):
    req = urllib.request.Request(url.rstrip("/") + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except Exception:
            return e.code, None


def embed(url, texts, **kw):
    st, r = post(url, "/v1/embeddings", dict(input=texts, **kw))
    if st != 200:
        raise RuntimeError("embeddings: HTTP %d %s" % (st, r))
    return [d["embedding"] for d in sorted(r["data"], key=lambda d: d["index"])], r


def rerank(url, query, docs):
    st, r = post(url, "/v1/rerank", dict(query=query, documents=docs, top_n=len(docs)))
    if st != 200:
        raise RuntimeError("rerank: HTTP %d %s" % (st, r))
    sc = [None] * len(docs)
    for e in r["results"]:
        sc[e["index"]] = e["relevance_score"]
    return sc, r


def cos(a, b):
    d = sum(x * y for x, y in zip(a, b))
    return d / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)) + 1e-30)


def order(sc):
    return sorted(range(len(sc)), key=lambda i: -sc[i])


res = []


def out(ok, name, detail):
    res.append(ok)
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, detail), flush=True)


def bless(kind, urls, path):
    texts = TEXTS + [long_text()]
    ref = {"kind": kind}
    if kind == "embed":
        ref["texts"] = texts
        ref["vectors"] = embed(urls[0], texts)[0]
        if len(urls) > 1:
            v2 = embed(urls[1], texts)[0]
            ref["noise_min_cos"] = min(cos(a, b) for a, b in zip(ref["vectors"], v2))
    else:
        ref["query"], ref["docs"] = QUERY, DOCS
        ref["scores"] = rerank(urls[0], QUERY, DOCS)[0]
        if len(urls) > 1:
            s2 = rerank(urls[1], QUERY, DOCS)[0]
            ref["noise_max_diff"] = max(abs(a - b) for a, b in zip(ref["scores"], s2))
            ref["noise_same_order"] = order(s2) == order(ref["scores"])
    with open(path, "w") as f:
        json.dump(ref, f)
    print("blessed %s: %s" % (path, {k: v for k, v in ref.items() if k.startswith("noise")}))


def check_embed(url, ref):
    vs, r = embed(url, ref["texts"])
    cs = [cos(a, b) for a, b in zip(vs, ref["vectors"])]
    bound = min(0.999, ref.get("noise_min_cos", 1.0))
    worst = min(range(len(cs)), key=lambda i: cs[i])
    out(len(vs) == len(ref["vectors"]) and min(cs) >= bound, "embed.cosine",
        "min %.6f (text %d), mean %.6f, bound %.6f (llama.cpp noise %s)" % (cs[worst], worst, sum(cs) / len(cs), bound, ref.get("noise_min_cos")))
    norms = [math.sqrt(sum(x * x for x in v)) for v in vs]
    out(all(abs(n - 1) < 1e-3 for n in norms), "embed.normalised", "norms %.5f .. %.5f" % (min(norms), max(norms)))
    out(r.get("object") == "list" and r.get("usage", {}).get("prompt_tokens", 0) > 0 and all(d.get("object") == "embedding" for d in r["data"]),
        "embed.format", "usage %s" % r.get("usage"))
    # a single string vs the same string in a batch: different GEMM shapes, so equal only within the noise bound
    one, _ = embed(url, ref["texts"][3])
    c1, c2 = cos(one[0], vs[3]), cos(one[0], ref["vectors"][3])
    out(c1 >= bound and c2 >= bound, "embed.batch-invariant",
        "cos(single, batched) %.7f, cos(single, llama.cpp) %.7f, bound %.6f" % (c1, c2, bound))
    d = 64
    v64, _ = embed(url, ref["texts"][3], dimensions=d)
    want = one[0][:d]
    out(len(v64[0]) == d and cos(v64[0], want) > 0.99999 and abs(math.sqrt(sum(x * x for x in v64[0])) - 1) < 1e-3, "embed.dimensions",
        "len %d" % len(v64[0]))
    st, rb = post(url, "/v1/embeddings", {"input": ref["texts"][3], "encoding_format": "base64"})
    ok = st == 200
    if ok:
        raw = base64.b64decode(rb["data"][0]["embedding"])
        vb = struct.unpack("<%df" % (len(raw) // 4), raw)
        ok = len(vb) == len(one[0]) and cos(vb, one[0]) > 0.99999
    out(ok, "embed.base64", "HTTP %d" % st)
    st, rbad = post(url, "/v1/embeddings", {"input": ""})
    out(st == 400 and "error" in (rbad or {}), "embed.empty-input-400", "HTTP %d" % st)
    st, rbad = post(url, "/v1/embeddings", {"nope": 1})
    out(st == 400 and "error" in (rbad or {}), "embed.no-input-400", "HTTP %d" % st)


def check_rerank(url, ref):
    sc, r = rerank(url, ref["query"], ref["docs"])
    rs = ref["scores"]
    diff = max(abs(a - b) for a, b in zip(sc, rs))
    # order: equal, except where llama.cpp's own two scores are closer than the difference we allow
    same = order(sc) == order(rs)
    if not same:
        o1, o2 = order(sc), order(rs)
        same = all(o1[i] == o2[i] or abs(rs[o1[i]] - rs[o2[i]]) < 0.02 for i in range(len(o1)))
    out(same, "rerank.order", "ruby %s, llama.cpp %s" % (order(sc), order(rs)))
    out(diff <= 0.02, "rerank.scores", "max |diff| %.5f (llama.cpp noise %s); ruby %s" % (diff, ref.get("noise_max_diff"), ["%.4f" % s for s in sc]))
    res_ok = r.get("object") == "list" and all("relevance_score" in e and "index" in e for e in r["results"]) and \
        [e["index"] for e in r["results"]] == order(sc)
    out(res_ok, "rerank.format", "results sorted best first, usage %s" % r.get("usage"))
    st, r2 = post(url, "/v1/rerank", {"query": ref["query"], "documents": ref["docs"], "top_n": 3, "return_documents": True})
    out(st == 200 and len(r2["results"]) == 3 and r2["results"][0]["document"]["text"] == ref["docs"][r2["results"][0]["index"]],
        "rerank.top_n", "HTTP %d" % st)
    st, r3 = post(url, "/rerank", {"query": ref["query"], "texts": ref["docs"][:2]})
    out(st == 200 and isinstance(r3, list) and all("score" in e for e in r3), "rerank.tei", "HTTP %d" % st)
    st, rbad = post(url, "/v1/rerank", {"query": "q", "documents": []})
    out(st == 400 and "error" in (rbad or {}), "rerank.empty-400", "HTTP %d" % st)


def check_off(url):
    for path, body in (("/v1/embeddings", {"input": "x"}), ("/v1/rerank", {"query": "q", "documents": ["d"]})):
        st, r = post(url, path, body)
        msg = ((r or {}).get("error") or {}).get("message", "")
        out(st == 501 and "not enabled" in msg, "off" + path.replace("/", "."), "HTTP %d: %s" % (st, msg[:80]))


def main(a):
    if len(a) >= 4 and a[0] == "bless":
        bless(a[1], a[2:-1], a[-1])
        return 0
    if len(a) == 4 and a[0] == "check":
        ref = json.load(open(a[3]))
        try:
            (check_embed if a[1] == "embed" else check_rerank)(a[2], ref)
        except Exception as e:
            out(False, a[1] + ".run", repr(e)[:200])
    elif len(a) == 2 and a[0] == "off":
        check_off(a[1])
    else:
        print(__doc__ or open(__file__).read().split("import")[0])
        return 2
    return 0 if all(res) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
