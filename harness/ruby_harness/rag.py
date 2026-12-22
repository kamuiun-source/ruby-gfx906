"""retrieve: search this folder's text files by meaning. On when the server lists an embedding model (Ruby's
meta.kind "embedding": g9-server --embed, or ruby serve with qwen3-embedding) or the config names one
("embed_model", any server with /v1/embeddings). With a reranker (meta.kind "rerank", or "rerank_model") the 20
nearest chunks are reranked to 5. A 501 from the server turns it off for the session. /index rebuilds the index;
vectors are cached under the state folder by file modification time."""
import json, os

from .attach import DOCS, read_document
from .core import STATE, ServerError, http, slug
from .tools import walk
from .ui import DIM, c


def register(h):
    rag = {"embed": None, "rerank": None, "index": None}

    def post(path, body): return json.load(http(h.url, path, body, h.provider.headers()))

    def build(folder):
        cache = os.path.join(STATE, "index", slug(folder) + ".json")
        old, chunks, todo = {}, [], []
        if os.path.exists(cache):
            with open(cache, encoding="utf-8") as f:
                for ch in json.load(f): old.setdefault((ch["path"], ch["mtime"]), []).append(ch)
        for p in walk(folder):
            try:
                if os.path.getsize(p) > (50_000_000 if os.path.splitext(p)[1].lower() in DOCS else 300_000): continue
                mt, rel = os.path.getmtime(p), os.path.relpath(p, folder)
                if (rel, mt) in old: chunks += old[(rel, mt)]; continue
                if os.path.splitext(p)[1].lower() in DOCS: lines = read_document(p).splitlines()   # .pdf .docx ...
                else:
                    with open(p, encoding="utf-8") as f: lines = f.read().splitlines()
            except (UnicodeDecodeError, OSError, ValueError, KeyError): continue
            buf, start = [], 1
            for i, l in enumerate(lines + [None], 1):   # chunks of about 1200 characters, on line boundaries
                if l is not None: buf.append(l)
                if buf and (l is None or sum(map(len, buf)) > 1200):
                    todo.append({"path": rel, "mtime": mt, "line": start, "text": "\n".join(buf)})
                    buf, start = [], i + 1
            if len(chunks) + len(todo) > 4000: break
        for i in range(0, len(todo), 32):
            print(c(DIM, "\r  (embedding %d of %d new chunks)" % (min(i + 32, len(todo)), len(todo))), end="", flush=True)
            r = post("/v1/embeddings", {"model": rag["embed"], "input": [t["text"] for t in todo[i:i + 32]]})
            for t, e in zip(todo[i:i + 32], sorted(r["data"], key=lambda e: e["index"])): t["vec"] = [round(x, 5) for x in e["embedding"]]
        if todo: print()
        chunks += todo
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        with open(cache, "w", encoding="utf-8") as f: json.dump(chunks, f)
        rag["index"] = chunks
        return "indexed %d chunks of %d files (%d new)" % (len(chunks), len({ch["path"] for ch in chunks}), len(todo))

    def retrieve(query: str):
        """Find the passages in this folder's files closest in meaning to the query (embeddings, then a reranker when
        the server has one). Use it for questions about documents and notes; use search for exact text.
        query: what to look for, in words"""
        try:
            if rag["index"] is None: print(c(DIM, "    " + build(h.root or ".")))
            q = post("/v1/embeddings", {"model": rag["embed"], "input": query})["data"][0]["embedding"]
        except ServerError as e:
            if e.code == 501: h.tools.pop("retrieve", None); return "error: this server has no embeddings (retrieve is off now)"
            raise
        top = sorted(rag["index"], key=lambda ch: -sum(a * b for a, b in zip(q, ch["vec"])))[:20]
        if rag["rerank"] and len(top) > 1:
            try:
                r = post("/v1/rerank", {"model": rag["rerank"], "query": query, "documents": [t["text"] for t in top], "top_n": 5})
                top = [top[x["index"]] for x in r["results"]]
            except ServerError as e:
                if e.code != 501: raise
                rag["rerank"] = None
        return "\n\n".join("%s:%d\n%s" % (t["path"], t["line"], t["text"]) for t in top[:5]) or "the index is empty"

    def connect(h):
        kind = lambda k: next((m["id"] for m in h.models if (m.get("meta") or {}).get("kind") == k), None)
        rag["embed"] = h.cfg.get("embed_model") or kind("embedding")
        rag["rerank"] = h.cfg.get("rerank_model") or kind("rerank")
        if rag["embed"] and h.provider.label != "Anthropic":
            h.tool(retrieve, safe=True)
            h.banner_rows.append(("retrieve", rag["embed"] + (c(DIM, " + " + rag["rerank"]) if rag["rerank"] else "")))

    @h.command("index", "[DIR] (re)build the index retrieve searches")
    def index(h, args):
        if "retrieve" not in h.tools: return print(c(DIM, "(no embedding model on this server: start it with --embed, or set embed_model in the config)"))
        try: print(c(DIM, build(h.resolve(args or "."))))
        except ServerError as e: print(c(DIM, "(%s)" % e))

    h.on("connect", connect)
