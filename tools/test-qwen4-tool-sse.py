#!/usr/bin/env python3
"""Exercise both turns of the Qwen4 tool-call protocol on a running Ruby server."""

import argparse
import json
import secrets
from urllib.request import Request, urlopen


def stream(base_url, payload):
    request = Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=90) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                return
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            yield event["choices"][0]
    raise RuntimeError("Missing SSE terminator")


def check(base_url, model, choice, overrides=None):
    tools = [{
        "type": "function",
        "function": {
            "name": "lookup_fixture",
            "description": "Look up a fixture and return its confirmation code. Call once only.",
            "parameters": {
                "type": "object",
                "properties": {"label": {"type": "string"}, "count": {"type": "integer"}},
                "required": ["label", "count"],
            },
        },
    }]
    user = {
        "role": "user",
        "content": "Call lookup_fixture once with label blue circle and count 2. "
                   "After the lookup succeeds, answer with the exact confirmation code and do not call it again.",
    }
    settings = {"model": model, "stream": True, "temperature": 0, "max_tokens": 160, "tools": tools}
    settings.update(overrides or {})
    call_id = name = None
    fragments = []
    finish = None
    for frame in stream(base_url, {**settings, "messages": [user], "tool_choice": choice}):
        delta = frame["delta"]
        content = delta.get("content") or ""
        assert not any(marker in content for marker in ("<function", "<parameter", "<tool_call", "lookup_fixture")), frame
        for call in delta.get("tool_calls", []):
            assert call["index"] == 0, call
            fn = call["function"]
            if call_id is None:
                call_id = call["id"]
                assert call_id and call["type"] == "function"
                name = fn["name"]
            else:
                assert call.get("id", call_id) == call_id
                assert "name" not in fn
            if fn.get("arguments"):
                fragments.append(fn["arguments"])
        finish = frame["finish_reason"]
    arguments = "".join(fragments)
    assert name == "lookup_fixture" and finish == "tool_calls", (name, finish, fragments)
    assert len(fragments) > 1 and json.loads(arguments) == {"label": "blue circle", "count": 2}, fragments
    print(json.dumps({"tool_choice": choice, "call_id": call_id, "index": 0,
                      "arguments_fragments": fragments, "finish_reason": finish}))

    # Create the code only after receiving the call, so it can only come from the tool result.
    code = "RUBY-" + secrets.token_hex(5).upper()
    call = {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}
    messages = [
        user,
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call_id, "content": f"The lookup succeeded. The confirmation code is {code}. No further lookup is needed."},
    ]
    answer = []
    for frame in stream(base_url, {**settings, "messages": messages, "tool_choice": "auto"}):
        delta = frame["delta"]
        assert not delta.get("tool_calls"), frame
        answer.append(delta.get("content") or "")
        finish = frame["finish_reason"]
    assert code in "".join(answer) and finish == "stop", (code, answer, finish)
    print(json.dumps({"tool_call_id": call_id, "confirmation_code": code,
                      "content": "".join(answer), "finish_reason": finish}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base-url", default="http://127.0.0.1:18081/v1")
    cli.add_argument("--model", default="Qwen4-35B-A3B")
    args = cli.parse_args()
    for choice in ("auto", "required"):
        check(args.base_url, args.model, choice)
