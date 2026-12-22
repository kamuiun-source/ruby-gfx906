#!/usr/bin/env python3
"""Run against a fresh four-slot Qwen4 server with G9_MTP_BUDGET=1, MTP2 and device q8_0 KV.

Prime four independent prefixes. Check staggered requests against the same
requests in isolation, including the replies after a slot has been reused.
Usage: python3 tests/writer_transitions.py http://127.0.0.1:8080
"""
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def run(url, lane, cap):
    text = (f"Notebook {lane}. Generate 250 numbered rows. For every row, give the square "
            f"and cube of the number and show the calculation. Start at {201 + lane * 300}.")
    body = dict(model="m", messages=[dict(role="user", content=text)], temperature=0,
                chat_template_kwargs={"enable_thinking": False}, max_tokens=cap,
                logprobs=True, top_logprobs=3)
    if lane == 1:
        body.update(temperature=0.7, top_p=0.95, top_k=20, seed=42)
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=120) as response:
        data = json.load(response)
    end = time.monotonic()
    choice = data["choices"][0]
    usage = data["usage"]
    if (choice["finish_reason"] != "length" or usage["completion_tokens"] != cap
            or len(choice["logprobs"]["content"]) != cap):
        raise ValueError(f"lane {lane} did not reach {cap} tokens")
    if cap > 1 and data["timings"]["cache_n"] != usage["prompt_tokens"] - 1:
        raise ValueError(f"lane {lane} had different prefill history")
    return choice, start, end


def test(url):
    caps = [411, 306, 184, 52]
    for lane in range(4):
        run(url, lane, 1)
    solo = [run(url, i, n)[0] for i, n in enumerate(caps)]
    for order in ((0, 1, 2, 3), (3, 2, 1, 0)):
        with ThreadPoolExecutor(4) as pool:
            jobs = {}
            for i in order:
                jobs[i] = pool.submit(run, url, i, caps[i])
                time.sleep(0.09)
            batch = {i: job.result() for i, job in jobs.items()}
        if max(x[1] for x in batch.values()) >= min(x[2] for x in batch.values()):
            raise ValueError("missed overlap")
        for i, (choice, _, _) in batch.items():
            if choice != solo[i]:
                raise ValueError(f"lane {i} differs from solo in order {order}")
        print(f"PASS {order}: four replies and token log probabilities match solo")


if __name__ == "__main__":
    test(sys.argv[1].rstrip("/"))
