"""/note and /issue: a bug report as a markdown file, for any server. Everything is redacted before it is shown, the
whole report is shown before it is saved, and it is only ever written to a file: nothing is sent anywhere. With a
Ruby server that has GET /v1/diag the report also carries the version, GPUs, model, settings and the server log."""
import getpass, json, os, platform, re, socket, time

from . import __version__
from .ui import CYAN, DIM, PINK, ask_yes, c, kilo, prompt, speed_line

IP4 = r"(?:25[0-5]|2[0-4]\d|1?\d?\d)"
H4 = r"[0-9a-fA-F]{1,4}"


def redact(text):
    """(text, counts): API keys and tokens, home folders, the user and host names and IP addresses taken out
    (127.0.0.1, ::1 and 0.0.0.0 stay: they say nothing)."""
    counts, user, home = {}, getpass.getuser(), os.path.expanduser("~")
    hosts = {x for x in (socket.gethostname(), socket.getfqdn()) if x and x not in ("localhost", "localhost.localdomain")}
    rules = [("keys", r"(?i)\bbearer\s+[\w.~+/=-]+", "Bearer <redacted>"),
             ("keys", r"(?i)\b(x-api-key|api[_-]?key|hf_token|access[_-]?token|token|secret|password)(\"?\s*[:=]\s*\"?)[^\s\",}]+", r"\1\2<redacted>"),
             ("keys", r"\b(?:sk|hf|ghp|gho|github_pat)[-_][A-Za-z0-9_-]{8,}", "<redacted>")]
    if len(home) > 1: rules.append(("paths", re.escape(home) + r"(?=[/\\]|\b)", "~"))
    rules.append(("paths", r"/home/[^/\s\"']+|/Users/[^/\s\"']+|[A-Za-z]:\\Users\\[^\\\s\"']+", "~"))
    if len(user) >= 3: rules.append(("user names", r"(?<![\w.-])%s(?![\w-])" % re.escape(user), "<user>"))
    rules += [("host names", r"(?<![\w-])%s(?![\w-])" % re.escape(x), "<host>") for x in sorted(hosts, key=len, reverse=True)]
    rules += [("IPs", r"(?<![\w.])(?!127\.0\.0\.1(?![\d.]))(?!0\.0\.0\.0(?![\d.]))(?:%s\.){3}%s(?![\w.])" % (IP4, IP4), "<ip>"),
              ("IPs", r"(?<![\w:])(?:%s:){4,7}%s(?![\w:])|(?<![\w:])(?!::1(?![\w:]))(?:%s(?::%s)*::(?:%s(?::%s)*)?|::%s(?::%s)*)(?![\w:])"
               % ((H4,) * 8), "<ip>")]
    for kind, rx, rep in rules:
        text, n = re.subn(rx, rep, text)
        if n: counts[kind] = counts.get(kind, 0) + n
    return text, counts


def local_hardware():   # when the harness runs where the cards are (docker exec, or on the host)
    out = []
    for d in sorted(os.listdir("/sys/class/drm")) if os.path.isdir("/sys/class/drm") else []:
        dev = "/sys/class/drm/%s/device" % d
        if not re.fullmatch(r"card\d+", d) or not os.path.exists(dev + "/mem_info_vram_total"): continue
        def rd(f):
            try:
                with open(f) as fh: return fh.read().strip()
            except OSError: return "?"
        hw = [os.path.join(dev, "hwmon", x) for x in os.listdir(dev + "/hwmon")] if os.path.isdir(dev + "/hwmon") else [""]
        cap, vram = rd(hw[0] + "/power1_cap"), rd(dev + "/mem_info_vram_total")
        out.append("- %s: %s, VRAM %s GB, power cap %s W" % (d, rd(dev + "/product_name"), round(int(vram) / 2**30, 1) if vram.isdigit() else "?",
                                                          int(cap) // 10**6 if cap.isdigit() else "?"))
    rocm = "?"
    if os.path.exists("/opt/rocm/.info/version"):
        with open("/opt/rocm/.info/version") as f: rocm = f.read().strip()
    return out + ["- %s %s, ROCm %s (where the harness runs)" % (platform.system(), platform.release(), rocm)]


def build(h, description, convo):
    diag = h.get("/v1/diag") if getattr(h, "diag_ok", False) else None
    models, health = (h.get("/v1/models"), h.get("/health")) if h.provider else (None, None)
    label = h.provider.label if h.provider else "?"
    md = ["# Ruby-Harness issue report", "", "## What happened", "", description or "(no description)", ""]
    if h.notes: md += ["## Notes", ""] + ["- %s %s" % n for n in h.notes] + [""]
    md += ["## Setup", "", "- Ruby-Harness %s on Python %s, %s" % (__version__, platform.python_version(), platform.platform()),
           "- server %s (%s), model %s" % (h.url, label, h.model)]
    if diag:
        r, m, s = diag.get("ruby", {}), diag.get("model", {}), diag.get("server", {})
        md += ["- Ruby %s, commit %s" % (r.get("version") or "?", r.get("commit") or "?"), "", "## Model and server", "",
               "- %s (%s, %s, %.2f GB)" % (m.get("file"), m.get("arch"), m.get("quant") or "?", (m.get("size_bytes") or 0) / 2**30),
               "- " + ", ".join("%s %s" % (k, v) for k, v in s.items() if v not in ("", None)), "", "## Hardware (server)", ""]
        md += ["- gpu%s %s: VRAM %.1f of %.1f GB, %s MHz (top %s), cap %s W (at start %s W), %s C, busy %s %%" % (
            g["index"], g["name"], g["vram_used"] / 2**30, g["vram_total"] / 2**30, g["sclk_mhz"], g["sclk_top_mhz"],
            g["power_cap_w"], g["power_cap_start_w"], g["edge_c"], g["busy_percent"]) for g in diag.get("gpus", [])]
        sy, th = diag.get("system", {}), diag.get("throttle", {})
        md += ["- kernel %s, ROCm %s" % (sy.get("kernel"), sy.get("rocm") or "?")]
        if th.get("events"): md += ["- throttled %d times, last %d s ago: %s" % (th["events"], th["seconds_ago"], th["last"])]
    else: md += ["- server diagnostics: not available (%s)" % ("a Ruby server before 2.0" if h.ruby else "only Ruby servers have /v1/diag")]
    md += ["", "## Hardware (this machine)", ""] + local_hardware()
    md += ["", "## Endpoints", "", "```", "/v1/models " + (json.dumps(models) if models else "(no answer)"),
           "/health " + (json.dumps(health) if health else "(no answer)"), "```"]
    if diag and diag.get("log"):
        log = diag["log"]
        bad = [l for l in log[:-30] if re.search(r"(?i)error|warn|fail|throttl|abort|fault", l)]
        md += ["", "## Server log (errors and warnings, then the last %d lines)" % min(30, len(log)), "", "```"] + bad + log[-30:] + ["```"]
    if h.last_stats:
        line = re.sub(r"\x1b\[[0-9;]*m", "", speed_line(h.last_stats, h.ctx)).strip()
        md += ["", "## Last request", "", "%s, finish %s" % (line, h.last_stats.get("finish"))]
    if convo: md += ["", "## Conversation (included on request)", ""] + convo
    return redact("\n".join(md) + "\n")


def run(h):
    print(c(DIM, "Describe the problem (what you did, what you expected, what happened); end with an empty line:"))
    lines = []
    while True:
        try: line = input(prompt(PINK, "  "))
        except EOFError: break
        if not line.strip(): break
        lines.append(line)
    convo, msgs = [], [m for m in h.messages if m["role"] != "system"]
    users = [i for i, m in enumerate(msgs) if m["role"] == "user"]
    if h.interactive and users and ask_yes("include the last exchange (%d messages)?" % (len(msgs) - users[-1])):
        convo += ["**%s:** %s" % (m["role"], str(m.get("content") or m.get("tool_calls"))[:3000]) for m in msgs[users[-1]:]]
    errs = [m for m in msgs if m["role"] == "tool" and re.match(r"(error|denied)", m.get("content") or "")]
    if h.interactive and errs and ask_yes("include the last failing tool call?"):
        call = next((t for m in msgs if m.get("tool_calls") for t in m["tool_calls"] if t["id"] == errs[-1]["tool_call_id"]), {})
        fn = call.get("function", {})
        convo += ["**failing tool call:** `%s %s` -> %s" % (fn.get("name"), fn.get("arguments"), errs[-1]["content"][:2000])]
    text, counts = build(h, "\n".join(lines), convo)
    print("\n" + text)
    print(c(DIM, "redacted: " + (", ".join("%d %s" % (n, k) for k, n in counts.items()) or "nothing found")))
    if not ask_yes("save it to a file? (nothing is sent anywhere)"): return print(c(DIM, "(not saved)"))
    name = time.strftime("ruby-issue-%Y%m%d-%H%M%S.md")
    with open(name, "w", encoding="utf-8") as f: f.write(text)
    print(c(CYAN, "saved %s: paste it into a new issue at https://github.com/G0ldd1/ruby-gfx906/issues" % os.path.abspath(name)))


def register(h):
    @h.command("note", "TEXT remember a finding for /issue")
    def note(h, args):
        ctx = ((h.last_stats or {}).get("usage") or {}).get("total_tokens", 0)
        h.notes.append((time.strftime("%H:%M:%S"), "%s (context %s)" % (args, kilo(ctx))))
        print(c(DIM, "(noted; /issue includes it)"))

    @h.command("issue", "write a bug report file (sends nothing)")
    def issue(h, args): run(h)
