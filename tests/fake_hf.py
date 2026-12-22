#!/usr/bin/env python3
"""A tiny stand-in for Hugging Face's file server, for tests/models_test.py (no real downloads).

  fake_hf.py ROOT PORT LOG [--cut BYTES] [--redirect HOST]

GET /<repo>/resolve/<rev>/<path> serves ROOT/<repo>/<path> with Range support. --cut: the first request for each file
sends only BYTES bytes, then drops the connection (a broken download to resume). --redirect: /resolve/ answers 302 to
http://HOST:PORT/cdn/... (another host name, as Hugging Face sends LFS files to its CDN), which serves the file.
Every request is logged to LOG as one JSON line: path, range, whether an Authorization header came.
"""
import http.server
import json
import os
import sys
import threading

ROOT, PORT, LOG = sys.argv[1], int(sys.argv[2]), sys.argv[3]
CUT = int(sys.argv[sys.argv.index("--cut") + 1]) if "--cut" in sys.argv else 0
REDIR = sys.argv[sys.argv.index("--redirect") + 1] if "--redirect" in sys.argv else None
seen = set()
lock = threading.Lock()


class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_GET(self):
        with lock, open(LOG, "a") as f:
            f.write(json.dumps({"path": self.path, "range": self.headers.get("Range"),
                                "auth": bool(self.headers.get("Authorization"))}) + "\n")
        parts = self.path.lstrip("/").split("/")
        if parts[0] == "cdn":
            rel = "/".join(parts[1:])
        elif len(parts) >= 5 and parts[2] == "resolve":
            if REDIR:
                self.send_response(302)
                self.send_header("Location", "http://%s:%d/cdn/%s/%s" % (REDIR, PORT, "/".join(parts[:2]), "/".join(parts[4:])))
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            rel = "/".join(parts[:2] + parts[4:])
        else:
            return self.fail(404)
        p = os.path.join(ROOT, rel)
        if not os.path.isfile(p):
            return self.fail(404)
        size = os.path.getsize(p)
        start = 0
        rg = self.headers.get("Range")
        if rg and rg.startswith("bytes="):
            start = int(rg[6:].split("-")[0])
            if start >= size:
                return self.fail(416)
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(size - start))
        if start:
            self.send_header("Content-Range", "bytes %d-%d/%d" % (start, size - 1, size))
        self.end_headers()
        with open(p, "rb") as f:
            f.seek(start)
            data = f.read()
        with lock:
            first = rel not in seen
            seen.add(rel)
        if CUT and first and not start:
            self.wfile.write(data[:CUT])
            self.wfile.flush()
            self.close_connection = True
            self.connection.shutdown(2)
            return
        self.wfile.write(data)

    def fail(self, code):
        self.send_response(code)
        self.send_header("Content-Length", "0")
        self.end_headers()


http.server.ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
