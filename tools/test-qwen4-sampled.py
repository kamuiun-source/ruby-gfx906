"""Qwen4 DFlash2 server regression: reasoning boundaries, truncation and tool turns."""
import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen
import runpy


def request(url, body):
    req = Request(url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as response:
        if not body["stream"]:
            j = json.load(response)
            choice = j["choices"][0]
            return choice["message"], choice["finish_reason"], j["timings"]
        message = {"reasoning_content": "", "content": ""}
        finish = timings = None
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                return message, finish, timings
            j = json.loads(line[6:])
            choice = j["choices"][0]
            delta = choice["delta"]
            if delta.get("reasoning_content"):
                assert not message["content"], "reasoning restarted after content"
            for key in message:
                message[key] += delta.get(key) or ""
            if choice["finish_reason"]:
                finish, timings = choice["finish_reason"], j["timings"]
    raise RuntimeError("missing SSE terminator")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--base-url", default="http://127.0.0.1:18081/v1")
    cli.add_argument("--model", default="Qwen4-35B-A3B")
    args = cli.parse_args()
    params = dict(temperature=0.4, seed=12345, top_k=20, top_p=0.95, min_p=0.0,
                  enable_thinking=True, chat_template_kwargs={"enable_thinking": True},
                  max_tokens=2048)
    prompt = "画像生成用に、雨上がりの商店街で一人が立ち止まる場面を、雰囲気の異なる日本語の3案で提案してください。各案を2文以内にし、構図・光・人物のしぐさを具体的に書いてください。"
    body = dict(params, model=args.model, messages=[dict(role="user", content=prompt)])
    for thinking, cap in [(True, 2048), (True, 32), (False, 2048)]:
        previous = None
        for stream in [False, True]:
            m, finish, t = request(args.base_url, dict(body, stream=stream, max_tokens=cap,
                enable_thinking=thinking, chat_template_kwargs={"enable_thinking": thinking}))
            r, c = m.get("reasoning_content") or "", m.get("content") or ""
            print(thinking, cap, stream, finish, len(r), len(c), t, flush=True)
            assert "draft_accepted_per_cycle" in t
            assert bool(r.strip()) == thinking and "<think>" not in r+c and "</think>" not in r+c
            if cap == 32:
                assert finish == "length" and not c
            else:
                assert finish == "stop" and c.strip()
            assert previous is None or previous == (r, c)
            previous = r, c
    for k in [0, 80]:
        _, finish, t = request(args.base_url, dict(body, stream=False, top_k=k, max_tokens=16))
        assert finish == "length" and "draft_accepted_per_cycle" in t
    tool = runpy.run_path(str(Path(__file__).with_name("test-qwen4-tool-sse.py")))
    for choice in ("auto", "required"):
        tool["check"](args.base_url, args.model, choice, params)


if __name__ == "__main__":
    main()
