# The agent benchmark

`bench/agent_slots.py` measures what several agents on one server feel like: a long chat keeps writing while one or more
subagents read tool results and write short answers.

The usual slot benchmark (all prompts are read first, then all slots write) does not show this. An agent reads far more than
it writes, about 30 tokens for each one written here, so its turns are mostly reading and waiting, and the question is
whether the other chats go on meanwhile.

## Run it

Any server with the OpenAI chat API plus `/tokenize` and `/detokenize`, and at least one slot more than subagents:

Start the server with `SLOTS=4` and `CTX=49152` ([quickstart](quickstart.md)), then:

```bash
python3 bench/agent_slots.py http://127.0.0.1:8080 --doc third_party/llama.cpp/src --main 30000 --sub 8000 --subs 3 --json out.json
```

Each slot needs room for its whole chat: here 30,000 tokens plus the long reply (up to 12,000) in the main one.

| Option | Default | |
|---|---|---|
| `--doc DIR` | | text files to build the prompts from (sources, docs); the same files give the same prompts |
| `--main N` | 90000 | tokens in the long chat's prompt |
| `--sub N` | 14000 | tokens in a subagent's first prompt |
| `--subs N` | 1 | subagents at once, each with its own text |
| `--turns N` | 12 | tool turns a subagent: reads 1,000 to 4,000 tokens, writes 30 to 120 |
| `--samp` | off | temperature 0.7 with fixed seeds instead of greedy |
| `--no-solo` | off | skip the runs alone (and the comparison of the replies) |

## Read the result

- **main**: the long chat's tok/s over the whole window, from the subagents' first tool turn to their last token.
- **subagent**: the subagents' tokens over the same window, reading included. It is low by design: use the **time a turn**.
- **time a turn**: the window divided by the turns. With several subagents their turns overlap.
- **longest pause of main**: the longest wait between two pieces of the long reply.
- **solo**: the same requests alone. Every reply has to equal its solo one, else the script ends with `AGENT FAIL`.
- `MAIN ENDED EARLY`: the long reply reached `--main-max` before the subagents were done, so its tok/s is a little low.

Compare runs at the same GPU temperature and power cap, alternate what you compare, and repeat: the first run also reads the
long prompts, later ones find them in the server's cache. The release gate runs a small version (`tests/README.md`, layer I).
