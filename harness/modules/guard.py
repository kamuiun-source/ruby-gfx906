"""guard.py: refuse risky shell commands before you are even asked, and keep long tool output short.

Copy it to ~/.config/ruby-harness/modules/ (or a project's .ruby-harness/modules/)."""
import re

RISKY = [r"\brm\s+-[a-z]*r[a-z]*f|\brm\s+-[a-z]*f[a-z]*r", r"\bgit\s+push\b", r"\bgit\s+reset\s+--hard", r"curl[^|]*\|\s*(ba)?sh",
         r"\bmkfs\b|\bdd\s+if=", r"\bsudo\b"]
MAX = 12000   # characters of tool output the model gets back


def register(h):
    def before_tool(h, name, args):
        if name == "run_command":
            hit = next((rx for rx in RISKY if re.search(rx, args.get("command", ""))), None)
            if hit: return {"block": "blocked by guard.py: this command is not allowed here (%s); do it another way or ask the user" % hit}
        if name in ("write_file", "edit_file") and re.search(r"(^|/)\.env$|\.pem$|id_rsa", args.get("path", "")):
            return {"block": "blocked by guard.py: secrets files are off limits"}

    def after_tool(h, name, args, result):
        if len(result) > MAX:
            return result[:MAX // 2] + "\n... (%d characters cut by guard.py) ...\n" % (len(result) - MAX) + result[-MAX // 2:]

    h.on("before_tool", before_tool)
    h.on("after_tool", after_tool)
