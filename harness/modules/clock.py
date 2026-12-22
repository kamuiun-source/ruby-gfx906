"""clock.py: a tool, a command and two hooks: the model can ask the time, every request carries today's date, and
/tokens adds up what this conversation has used.

Copy it to ~/.config/ruby-harness/modules/."""
import datetime


def register(h):
    used = {"prompt": 0, "completion": 0, "replies": 0}

    @h.tool(safe=True)   # safe: runs without asking
    def now(timezone_offset_hours: float = 0.0):
        """The current date and time.
        timezone_offset_hours: hours from UTC, e.g. 2 or -5; default 0 (UTC)"""
        tz = datetime.timezone(datetime.timedelta(hours=timezone_offset_hours))
        return datetime.datetime.now(tz).strftime("%A %Y-%m-%d %H:%M (UTC%z)")

    @h.command("tokens", "tokens used in this conversation")
    def tokens(h, args):
        print("  %d replies: %d prompt tokens, %d generated" % (used["replies"], used["prompt"], used["completion"]))

    def before_request(h, req):   # change the copy that is sent, not the conversation itself
        system = dict(req["messages"][0])
        system["content"] += "\n\nToday is %s." % datetime.date.today().isoformat()
        req["messages"][0] = system

    def on_reply(h, msg, stats):
        u = stats.get("usage") or {}
        used["prompt"] += u.get("prompt_tokens", 0)
        used["completion"] += u.get("completion_tokens", 0)
        used["replies"] += 1

    h.on("before_request", before_request)
    h.on("on_reply", on_reply)
