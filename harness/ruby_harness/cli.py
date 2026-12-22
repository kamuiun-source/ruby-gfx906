"""ruby-harness: the command line. Settings come from, strongest first: the flags, RUBY_URL / API_KEY, the project's
.ruby-harness/config.json (once the folder is trusted), then ~/.config/ruby-harness/config.json."""
import argparse, json, os, sys

from . import __version__, attach, core, issue, providers, rag, ruby, tools
from .core import CONFIG, Harness, ServerError, expand
from .ui import DIM, PINK, ask_yes, banner, c, prompt

PROJECT = ".ruby-harness"
DEFAULTS = {"url": "http://localhost:8080", "max_steps": 20}
BUILTIN = (core, providers, tools, ruby, rag, attach, issue)   # modules like any other; user and project modules load after


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f: return json.load(f)
    except FileNotFoundError: return {}
    except ValueError as e: raise SystemExit("ruby-harness: %s is not valid JSON (%s)" % (path, e))


def trusted(args, folder):   # a project's modules run code and its prompts steer the model: ask once a folder
    path = os.path.join(CONFIG, "trusted.json")
    known = read_json(path) or []
    if args.trust or folder in known: return True
    if args.prompt or args.issue or not sys.stdin.isatty(): return False
    if not ask_yes("load the config, modules and prompts in %s? (modules run code)" % folder): return False
    os.makedirs(CONFIG, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f: json.dump(known + [folder], f, indent=1)
    return True


def settings(args, project_ok):
    cfg = dict(DEFAULTS)
    cfg.update(read_json(os.path.join(CONFIG, "config.json")))
    if project_ok: cfg.update(read_json(os.path.join(PROJECT, "config.json")))
    env = {"url": os.environ.get("RUBY_URL"), "api_key": os.environ.get("API_KEY")}
    cfg.update({k: v for k, v in env.items() if v})
    cfg.update({k: v for k, v in vars(args).items() if v not in (None, False) and k not in ("prompt", "issue", "trust", "cont", "version")})
    key = cfg.get("api_key")
    if isinstance(key, str) and key.startswith("$"): cfg["api_key"] = os.environ.get(key[1:])   # "api_key": "$OPENAI_API_KEY"
    url = cfg["url"].rstrip("/")
    cfg["url"] = url[:-3] if url.endswith("/v1") else url   # the paths below add /v1
    if "://" not in cfg["url"]: cfg["url"] = "http://" + cfg["url"]
    return cfg


def parser():
    ap = argparse.ArgumentParser(prog="ruby-harness", description="A small terminal chat with tools for any OpenAI-compatible "
                                 "server (Ruby, llama.cpp, Ollama, vLLM, LM Studio, OpenAI, OpenRouter) or the Anthropic API.")
    ap.add_argument("--url", help="the server (default: $RUBY_URL, the config file, else http://localhost:8080)")
    ap.add_argument("--model", help="default: the first chat model on /v1/models (a loaded one first)")
    ap.add_argument("--api-key", help="default: $API_KEY or the config file")
    ap.add_argument("--provider", help="openai (any OpenAI-compatible server) or anthropic; default: from the URL")
    ap.add_argument("--think", action="store_true", default=None, help="start with thinking on")
    ap.add_argument("--think-format", help="how thinking is switched: chat-template, openai, openrouter or none (default: guessed)")
    ap.add_argument("--frames", type=int, help="frames sampled from an attached video (default 8)")
    ap.add_argument("--max-steps", type=int, help="tool rounds a question may take (default 20)")
    ap.add_argument("-p", "--prompt", help="ask one question and exit; write_file, edit_file and run_command are refused")
    ap.add_argument("--system", help="a file whose text replaces the system prompt (AGENTS.md is still added)")
    ap.add_argument("-c", "--continue", dest="cont", action="store_true", help="resume the last conversation in this folder")
    ap.add_argument("--no-session", action="store_true", default=None, help="do not save the conversation")
    ap.add_argument("--root", help="file tools stay inside this folder; run_command is off unless --allow-run")
    ap.add_argument("--allow-run", action="store_true", default=None, help="keep run_command with --root")
    ap.add_argument("--trust", action="store_true", help="load .ruby-harness/ (config, modules, prompts) without asking")
    ap.add_argument("--issue", action="store_true", help="write a bug report file (ruby-issue-*.md) and exit; sends nothing")
    ap.add_argument("--version", action="version", version="ruby-harness " + __version__)
    return ap


def command(h, text):
    """A /command: None when it was handled, else the text to send as a message."""
    name, _, args = text[1:].partition(" ")
    args = args.strip()
    if name in h.commands: return h.commands[name][0](h, args)
    if name in h.prompts:
        print(c(DIM, "(/%s)" % name))
        return expand(h.prompts[name][1], args)
    print(c(DIM, "unknown command; /help lists them"))


def utf8():   # Windows pipes default to the ANSI code page, which has no room for the speed line's dots and the gear
    for f in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(f, "reconfigure") and (f.encoding or "").lower().replace("-", "") != "utf8":
            f.reconfigure(encoding="utf-8", errors="replace")


def main(argv=None):
    utf8()
    args = parser().parse_args(argv)
    proj = os.path.abspath(PROJECT)
    project_ok = os.path.isdir(proj) and trusted(args, proj)
    h = Harness(settings(args, project_ok))
    h.interactive = not (args.prompt or args.issue)   # -p and --issue never ask before a tool runs
    for m in BUILTIN: m.register(h)
    h.load_modules(os.path.join(CONFIG, "modules"))
    if project_ok: h.load_modules(os.path.join(proj, "modules"))
    h.load_prompts(os.path.join(CONFIG, "prompts"))
    if project_ok: h.load_prompts(os.path.join(proj, "prompts"))
    try:
        try: h.connect()
        except ServerError as e:
            if not args.issue: raise
            print(c(PINK, "(%s: the report says so)" % str(e).splitlines()[0]))
            h.model = h.model or "?"
        h.messages = [{"role": "system", "content": h.system_prompt()}]
        if args.issue: return issue.run(h) or 0
        if args.prompt:
            h.messages.append(h.user_message(args.prompt))
            try: return 0 if h.answer() is not None else 1
            except ServerError:
                attach.refused(h, h.messages)
                raise
        h.new_session()
        banner(h)
        if args.cont:
            if h.sessions(): h.load(h.sessions()[0])
            else: print(c(DIM, "(no saved conversation in this folder yet)"))
        try: import readline  # noqa: F401 (line editing and history, where available)
        except ImportError: pass
        while True:
            try: text = input(prompt(PINK, "› ")).strip()
            except EOFError: print(); return 0
            if not text: continue
            if text in ("/quit", "/exit"): return 0
            mark = len(h.messages)
            try:
                if text.startswith("/"):
                    text = command(h, text)
                    if text is None: continue
                h.messages.append(h.user_message(text))
                h.answer()
            except KeyboardInterrupt:
                del h.messages[mark:]
                print(c(DIM, "\n(stopped; that question is forgotten)"))
            except ServerError as e:
                print(c(PINK, "error: %s" % e))
                attach.refused(h, h.messages[mark:])
                del h.messages[mark:]
            print()
    except ServerError as e:
        print("ruby-harness: %s" % e, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print()
        return 130
