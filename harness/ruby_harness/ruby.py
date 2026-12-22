"""Ruby's extras, on only when the server is Ruby: GET /v1/diag (for /issue) and the 'throttled' marker on the speed
line when the server saw its GPU clock or power cap drop. The MTP and cache numbers come with any server that sends
llama.cpp-style timings; /model shows the router's model states; retrieve is in rag.py."""
from .ui import DIM, PINK, c


def register(h):
    def connect(h):
        h.diag_ok = h.ruby and isinstance(h.get("/v1/diag"), dict)
        if h.ruby and not h.diag_ok: h.banner_rows.append(("diag", c(DIM, "none (a Ruby server before 2.0)")))

    def throttled(h, msg, stats):
        if not getattr(h, "diag_ok", False): return None
        d = h.get("/v1/diag") or {}
        return [c(PINK, "throttled")] if d.get("throttle", {}).get("active") else None

    h.diag_ok = False
    h.on("connect", connect)
    h.on("on_reply", throttled)
