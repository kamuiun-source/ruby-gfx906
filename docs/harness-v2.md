# Ruby-Harness: pi's design next to `examples/chat.py`, and a v2 plan

Read from pi 1.2.0 as installed on the server (`@earendil-works/pi-coding-agent`: its `docs/` and `dist/`), read-only.
Nothing was built for this.

**Status (2026-12-09): built as Ruby-Harness 2.0** in [harness/](../harness/README.md), the plan below and more:
all 11 ranked features, `/v1/diag` (tools/server_diag.inc) and `n_ctx` on `/v1/models`, throttle visibility, and
then a package built from modules (pi's extension idea: tools, commands, providers and hooks through `register(h)`),
any OpenAI-compatible backend plus Anthropic's Messages API, config files with a trust gate, `@file` attachments
(pictures, documents, video frames), the `ruby-harness` command (`chat` in the image), a `.pyz` and a pip/pipx install.
The rest of this file is the plan as it was written, kept for the reasoning; `examples/chat.py` no longer exists.

## How pi stays small but reshapeable

pi's README sums up the idea as "a minimal, extensible agent harness that you can make your own". The core ships an
agent loop, a few tools and a session store. Everything else is a **resource** that pi finds in a folder by
convention, so users reshape pi by dropping in files rather than forking it.

| Resource | What it is | Where pi finds it |
|---|---|---|
| Extensions | TypeScript modules with a default `factory(pi)`. They call `registerTool`, `registerCommand`, `registerShortcut`/`Flag`, `registerProvider`, `registerMcpServer` and renderers, and hook lifecycle events with `pi.on(...)`: `tool_call` (can block or rewrite), `tool_result`, `context` (rewrite the history sent), `before_agent_start`, `turn_end`, `session_start`/`shutdown`, … Loaded with `jiti`, so no build step. | `~/.pi/agent/extensions/`, `.pi/extensions/`, `-e file` |
| Prompt templates | Markdown files that become `/name` commands, with `$1`, `$@`, `${1:-default}` and a `description:` front matter | `prompts/*.md` |
| Skills | `SKILL.md` folders ([Agent Skills spec](https://agentskills.io/specification)). Only name and description go in the system prompt; the model reads the full file when the task calls for it. | `skills/`, `.agents/skills/` |
| Themes | JSON colour sets. The default `system` theme derives its colours from the terminal's own palette, with a contrast floor. | `themes/` |
| Context files | `AGENTS.md` / `CLAUDE.md` from the agent dir, the working dir and its parents, added to the system prompt; `SYSTEM.md` replaces it, `APPEND_SYSTEM.md` extends it | user dir, project, ancestors |
| Packages | npm or git bundles of the four resource kinds above | `pi install npm:…` |

**In core:** the agent loop (steering and follow-up queues, parallel tool calls, abort); eight built-in tools (`read`,
`bash`, `edit`, `write` on by default, plus `grep`, `find`, `ls`, `powershell`); sessions; compaction; the TUI
(fullscreen editor, footer with context use and cost, `Ctrl+O` to expand tool output, `Ctrl+T` for thinking); print,
JSON and RPC modes; an SDK; MCP; project trust.

**Left to users, on purpose:** sub-agents, plan mode, permission prompts. pi **does not ask before every tool call**: its
security page says to sandbox (a container or VM) instead, because watching the transcript is no security boundary.
Confirmation is a 10-line `tool_call` extension.

**Sessions:** an append-only JSONL file per session, each entry with an `id` and `parentId`, so the entries form a
tree. `/tree` moves within the file, `/fork` starts a new file from an earlier message, `/clone` copies the current
branch, and `pi --continue` resumes the latest session for the folder. Compaction adds a summary entry and keeps the
original entries.

**Talking to models:** one internal message format, with adapters per API (`openai-completions`, Anthropic, Google,
…). Local servers are entries in `models.json` (`baseUrl`, `api`, `apiKey` with `$ENV` or `!command`, a `models`
list). Thinking is a level (`off` … `max`), mapped per endpoint by `compat.thinkingFormat`; `qwen-chat-template`
and `chatTemplateKwargs` with `{"$var": "thinking.enabled"}` are the Ruby case, sending `enable_thinking`. Per-level
`samplingParamsByThinkingLevel` sets the sampling. Tool calls are the native OpenAI `tool_calls`. `edit` is exact
`oldText` → `newText` replacement and fails unless the match is unique.

**Config:** JSON (`settings.json`, `models.json`, `mcp.json`, `keybindings.json`, `auth.json`) in `~/.pi/agent/`, with
the same layout repeated in `.pi/` for a project. Project settings load only after a trust prompt.

## Next to chat.py today

| | pi | `examples/chat.py` |
|---|---|---|
| Size, dependencies | a Node 22 app, an npm tree | 209 lines, stdlib Python 3.8 |
| Purpose | a daily coding agent | a demo of a Ruby model's tool calling, and a template to copy |
| Tools | 8 built-in plus extensions and MCP | 5 in a `TOOLS` dict; add one with a function and a `tool(...)` line |
| Approval | none: sandbox instead | `write_file` and `run_command` ask y/N; `-p` refuses them |
| Extending | extensions, skills, templates, themes, packages | edit the file |
| Sessions | a JSONL tree, resume, fork, compaction | in memory; `/reset` |
| Context files | AGENTS.md / CLAUDE.md, SYSTEM.md | a fixed system prompt naming the folder |
| Models | providers, `/model`, router | one URL, the first chat model on `/v1/models` (a loaded one first) |
| Thinking | levels, mapped per API | `/think` on/off (`enable_thinking`) |
| UI | fullscreen TUI | plain streaming print, gem banner |
| Speed shown | cost and context in the footer | nothing yet |

The gap that matters for Ruby: pi is where people *work*; chat.py is where people *first see* the model. v2 should
make chat.py better at showing Ruby off, and easy to make your own the way pi is (by dropping files in a folder),
without becoming a second pi.

## Ruby-Harness v2: candidates ranked by value to Ruby users

Revised after reading the `models` branch (`ruby serve` router, `ruby pull`, embed/rerank routing) and the
`rag` branch (`g9-server --embed` / `--rerank`, `/v1/embeddings`, `/v1/rerank`, `meta.kind` on
`/v1/models`, 501 `not_supported_error` without the flag). Line counts are estimates. Everything stays stdlib-only
and in `chat.py`, except the optional folders users add.

**Already fixed in v1** (commit after c62ccb7): with the router or `--embed`, `/v1/models` also lists embedding,
reranker and unloaded models, and chat.py used to take `data[0]` blindly. It now takes the first entry without
`meta.kind`, preferring `"ruby": {"state": "ready"}`, and says clearly when a server has no chat model. Checked
against stub servers for all five shapes: plain, `--embed`, a router with one model loaded, a router with nothing
loaded, and embed-only.

| # | Feature | Why it matters for Ruby | Effort | Without server support |
|---|---|---|---|---|
| 1 | **Live speed line** after every reply: `312 tok · 94.1 tok/s · TTFT 0.42 s · prompt 2.1K (1.8K cached) · MTP 1.7/cycle` | The last stream chunk already has `usage` and `timings`; TTFT is measured client-side. It shows what Ruby is for, and #2 reuses it. | ~15 lines, S | any OpenAI server: only the fields it sends |
| 2 | **`/issue` and `/note`** (design below) | Daily drivers file reports that maintainers can act on: hardware, flags, model, log and speed in one block, with the redaction done for them. | client ~90 lines, M; server `/v1/diag` ~80 C++ lines plus a log ring buffer ~25, M | works without `/v1/diag`: the dump says "server diagnostics: not available", and adds sysfs, `/v1/models`, `/health` and the speed line |
| 3 | **Model switching through the router**: `/model` lists the chat models on `/v1/models` with their state (`ready` / `unloaded`); `/model qwen38` switches and says "loading qwen38 (first request starts it)"; the banner shows the state | `ruby serve` makes several models one endpoint, and switching mid-chat is the natural demo of it. Histories carry over, with thinking stripped for a new model. | ~25, S | one chat model: `/model` shows it and explains there is no router |
| 4 | **`edit_file` with a diff**: exact `old` → `new`, refused unless `old` occurs once; the y/N prompt shows a coloured unified diff | Code changes the user can check before saying y. | ~30, S | — |
| 5 | **Project context**: `AGENTS.md` (then `CLAUDE.md`) from the folder and its parents into the system prompt; `--system FILE` | One file and the model knows the project. | ~12, S | — |
| 6 | **RAG**: `/index [dir]` embeds the folder's text files in ~1K-character chunks through `/v1/embeddings`, kept in memory and cached in `.ruby-chat/index.json` by mtime; a read-only `retrieve` tool embeds the query, takes the top 20 by cosine, and reranks to the top 5 through `/v1/rerank` when a reranker is listed | Shows the `rag` work end to end on the user's own docs. `search` (grep) stays for code. | ~60, M | hidden unless `/v1/models` lists a `meta.kind` `embedding` model; a 501 hides it for the session; no reranker = cosine order only |
| 7 | **A tools folder**: `*.py` in `~/.config/ruby-chat/tools/` (and the project's `.ruby-chat/tools/` after a trust y/N); schemas from docstrings and type hints; `safe = True` = read-only | pi-style "drop a file in" while chat.py stays one file. | ~30, S | — |
| 8 | **Slash commands as files**: `prompts/*.md` → `/name args`, with pi's `$1`, `$@`, `${1:-x}` and `description:` | Reusable prompts; the same files work in pi. | ~20, S | — |
| 9 | **Sessions**: JSONL per folder; `--continue`, `/resume`, `/retry`, `/undo` (linear, not a tree) | Come back to a long context. | ~40, M | — |
| 10 | **Images**: `@photo.png` → `image_url` | Qwen4, Qwen3.8-27B and Inkling 2 Mini accept still images with the matching projector. | ~15, S | a 4xx from a server without a projector is shown as is |
| 11 | **`--root DIR`** for the file tools; `run_command` off unless `--allow-run` | Stops honest mistakes; the container is the real boundary. | ~10, S | — |
| — | Themes, compaction, MCP, packages, a TUI, sub-agents | pi's territory. | — | skip |

Suggested cut: **v2 = 1-5** (~175 client lines, so chat.py ends near 390, plus `/v1/diag` in g9-server), **v2.1 =
6-8**, later 9-11. Every feature gets a `chatdemo.py` check (#2: a dump from a stub server with planted secrets, and
none of them in the file).

### `/issue` and `/note`

**Use.** `/note garbage after ~3K tokens` records a note with the time and the context length at that moment.
`/issue` (or `chat --issue`, which runs it without a chat) gathers, asks for a description, shows the **whole**
redacted dump, then asks `save? [y/N]`. On yes it writes `ruby-issue-<YYYYmmdd-HHMMSS>.md` in the working folder and
prints it for copy-paste. It never opens a URL, never calls GitHub, and never sends the dump anywhere. Its only
network calls are GETs to the configured Ruby server.

**What goes in** (one markdown block, sections in this order):

| Section | Source |
|---|---|
| Description | asked for (multi-line, ends with an empty line) |
| Notes | the `/note` lines, with time and context length |
| Ruby | `/v1/diag`: version, image tag and build commit (compile-time defines; the Dockerfile passes the tag as a build arg) |
| Hardware | `/v1/diag`: GPU name, VRAM total and used per card, as HIP sees them. Client side, when it runs where the cards are (e.g. `docker exec`): `/sys/class/drm/card*/device` (`product_name` / device id, `mem_info_vram_total`, `hwmon/power1_cap`), `/opt/rocm/.info/version`, `uname -r` |
| Model and server | `/v1/diag`: file name (basename only), quant, size, ctx, slots, MTP depth, KV type, split, host KV, mmproj, embed/rerank models. With the router: `/v1/models` states plus each model's `/v1/diag` |
| Endpoints | `/v1/models` and `/health`, verbatim (redacted) |
| Log | `/v1/diag`: the last 200 server log lines, of which errors and warnings, plus the last 30 lines whatever they are. Through the router, its own log tail per model (`/tmp/ruby-serve/NAME.log` is in the same container). |
| Last request | the speed line (#1): tok/s, TTFT, prompt and cached tokens, MTP acceptance, finish reason |
| Conversation | **opt-in**: `include the last exchange (1.2K characters)? [y/N]` and, separately, `include the failing tool call?`; both default to no |

**Redaction** (before the preview, and applied to everything including the description; the preview is what gets
saved):
- `Authorization` / `Bearer …`, `x-api-key`, `api_key=` / `"api_key": …`, `sk-…`-style tokens, `HF_TOKEN` → `<redacted>`;
- `$HOME` and `/home/<name>`, `/Users/<name>`, `C:\Users\<name>` → `~`; the login name (`getpass.getuser()`) → `<user>`;
- `socket.gethostname()` and its FQDN → `<host>`; IPv4 and IPv6 addresses → `<ip>`, except 127.0.0.1, ::1 and 0.0.0.0, which say nothing;
- model and file paths → basenames;
- the preview ends with a line listing what was redacted, as counts, so the user can check.

**Proposed `GET /v1/diag` for g9-server** (and the router, which merges its own state with each loaded model's):
- Read-only; no request body; covered by the existing `--api-key` gate like every route but `/health`, with no new exemption.
- Never the key, the key-file path, environment variables, full paths (basenames only) or request contents.
- Returns `{version, commit, image, uptime_s, model{file, quant, size_bytes, arch}, server{ctx, slots, mtp, kv, split, kv_host, mmproj, embed, rerank}, gpus[{name, vram_total, vram_used}], last{n_prompt, n_cached, n_gen, ttft_ms, tok_s, finish}, log[...]}`.
- The log is a ring buffer of the last 200 lines the server wrote to stderr (a tee in its log function), redacted server-side as well.
- About 80 lines of C++ plus ~25 for the ring buffer, and a `contract.py` check that it needs the key and contains no key.
- It also gives #1 `n_ctx`, so the speed line can show "context 14K of 32K".

### Merge note for the release integration

`models` and `rag` both edit `docker/entrypoint.sh` at the same spot as `harness`:
- `models` adds a `case` for `pull|list|add|remove|serve` right after `set -e`, where `harness` adds the `ruby-harness`/`chat` block. This is a textual conflict; keep both blocks (order doesn't matter: neither name is one of those words).
- `rag` adds the `EMBED`/`RERANK` block after `if [ $# -gt 0 ]`. No overlap with the harness block.
- `models` also installs `/usr/local/bin/ruby` (ruby.py) next to the `ruby-harness` and `chat` symlinks. No clash; the
  Dockerfile RUN line that makes the symlinks changed (it now builds the .pyz too), so take the harness version and keep
  `models`' own lines.
