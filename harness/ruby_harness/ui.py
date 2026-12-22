"""Terminal output: colours (off with NO_COLOR or when not a terminal), prompts, the gem banner."""
import os, pkgutil, re, shutil, sys

ESC = "\x1b["
PINK, PALE, CYAN, DIM = ESC + "38;2;255;42;109m", ESC + "38;2;214;251;255m", ESC + "38;2;31;209;232m", ESC + "38;2;140;110;150m"
BOLD, RESET = ESC + "1m", ESC + "0m"
COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
if COLOR and os.name == "nt": os.system("")   # turns on colour codes in the Windows console


def c(color, text): return color + text + RESET if COLOR else text


def prompt(color, text):   # input() prompt: \001..\002 tell readline the colour codes take no room
    return "\001%s\002%s\001%s\002" % (color, text, RESET) if COLOR else text


def ask_yes(question):   # no answer (end of input) is a no
    try: return input(prompt(PINK, question + " [y/N] ")).strip().lower() in ("y", "yes")
    except EOFError: return False


def kilo(n): return "%.1fK" % (n / 1000) if n >= 1000 else str(n)


def speed_line(st, ctx, extra=()):
    """'312 tok · 94.1 tok/s · TTFT 0.42 s · prompt 2.1K (1.8K cached) · MTP 1.7/cycle · ctx 14K/32K' from what the
    server sent: usage (any OpenAI server), timings (Ruby, llama.cpp), and the client's own clock."""
    t, u, parts = st.get("timings") or {}, st.get("usage") or {}, []
    n = t.get("predicted_n") or u.get("completion_tokens")
    if n: parts.append("%d tok" % n)
    rate = t.get("predicted_per_second") or (n / st["gen_s"] if n and st.get("gen_s") else 0)
    if rate: parts.append("%.1f tok/s" % rate)
    if st.get("ttft") is not None: parts.append("TTFT %.2f s" % st["ttft"])
    if "prompt_n" in t: parts.append("prompt %s (%s cached)" % (kilo(t["prompt_n"] + t.get("cache_n", 0)), kilo(t.get("cache_n", 0))))
    elif u.get("prompt_tokens"): parts.append("prompt %s" % kilo(u["prompt_tokens"]))
    if t.get("draft_accepted_per_cycle"): parts.append("MTP %.1f/cycle" % t["draft_accepted_per_cycle"])
    if ctx and u.get("total_tokens"): parts.append("ctx %s/%s" % (kilo(u["total_tokens"]), kilo(ctx)))
    return c(DIM, "  " + " · ".join(parts)) + "".join(" " + e for e in extra)


def banner(h):
    """The gem with a summary beside it; a one-line header without colour, in a narrow terminal or without the art."""
    state = next(((m.get("ruby") or {}).get("state") for m in h.models if m.get("id") == h.model), None)
    model = h.model + (" (%s)" % state if state and state != "ready" else "")
    try: art = pkgutil.get_data("ruby_harness", "ruby-gem.ans").decode("utf-8")
    except (OSError, AttributeError): art = None
    if not COLOR or shutil.get_terminal_size().columns < 100 or not art:
        return print("Ruby-Harness · %s · %s · tools on · /help" % (model, h.url))
    rows = {7: c(BOLD + PINK, "R U B Y"),
            8: c(DIM, "gfx906 inference engine" if h.ruby else "harness · %s" % h.provider.label),
            10: c(PALE, "model     ") + model + (c(DIM, "  %s context" % kilo(h.ctx)) if h.ctx else ""),
            11: c(PALE, "server    ") + h.url,
            12: c(PALE, "tools     ") + c(CYAN, "on") + c(DIM, "  %d (the ones that change things ask first)" % len(h.tools)),
            13: c(PALE, "thinking  ") + ("on" if h.think else "off") + ("" if h.provider.can_think else c(DIM, "  (no switch on this server)")),
            14: c(PALE, "context   ") + (", ".join(os.path.basename(f) for f in h.context_files) or c(DIM, "no AGENTS.md"))}
    for i, (k, v) in enumerate(h.banner_rows[:3]): rows[15 + i] = c(PALE, "%-10s" % k) + v
    rows[18] = c(CYAN, "◆ ready") + c(DIM, "   /help  /think  /model  /issue  /quit")
    for i, line in enumerate(art.rstrip("\n").split("\n")):
        print(line + RESET + " " * (56 - len(re.sub(r"\x1b\[[0-9;]*m", "", line)) + 3) + rows.get(i, ""))
    print()
