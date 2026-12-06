"""Benchmark an OpenAI-compatible server: decode speed and prompt (prefill) speed, single stream.

Same protocol for every engine: greedy (temperature 0), thinking off, warm-up first, N runs per test,
fresh (cache-busting) prompts for the prefill tests. Times are measured on the client from the SSE stream:
  prefill tok/s = prompt_tokens / time-to-first-token
  decode tok/s  = (completion_tokens - 1) / (t_last_token - t_first_token)

usage: python bench/bench.py --url http://127.0.0.1:8092 --label modelator [--runs 3] [--tests prose,decode,code,edit,p4k]
Tests: prose (a 700-word essay, 512 tokens), decode (counting 1..400: very predictable, flatters drafting), code (new
code), edit (a 110-line file back in full with one change; input: bench/fixtures/edit_input.py.txt), pNk (an N-thousand
token prompt, time to first token). Results are appended to bench/results.jsonl.
"""
import argparse, json, os, random, statistics, sys, time
import requests

HERE = os.path.dirname(os.path.abspath(__file__))


def repo_text():
    """filler for the prompt-reading tests: this repository's own source files (BENCH_FILLER=path uses a text file)"""
    if os.environ.get("BENCH_FILLER"):
        return open(os.environ["BENCH_FILLER"], encoding="utf-8").read()
    import glob
    root, parts = os.path.dirname(HERE), []
    for pat in ("src/*.cu", "src/*.cuh", "src/*.h", "src/*.cpp", "server/*.py", "ref_impl/*.py", "docs/*.md"):
        for p in sorted(glob.glob(os.path.join(root, pat))):
            parts.append(open(p, encoding="utf-8", errors="replace").read())
    return "\n\n".join(parts)


FILLER = repo_text()


def stream_chat(url, model, messages, max_tokens, extra, timeout=600):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "top_p": 1,
            "stream": True, "stream_options": {"include_usage": True}}
    body.update(extra)
    t0 = time.perf_counter()
    t_first = t_last = None
    n_chunks = 0
    usage = None
    text = []
    with requests.post(url + "/v1/chat/completions", json=body, stream=True, timeout=timeout,
                       headers={"Authorization": "Bearer " + os.environ.get("BENCH_KEY", "none")}) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line or not line.startswith(b"data: "):
                continue
            data = line[6:]
            if data == b"[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if piece:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    n_chunks += 1
                    text.append(piece)
    return dict(t0=t0, t_first=t_first, t_last=t_last, chunks=n_chunks, usage=usage, text="".join(text))


def run_test(url, model, name, extra, runs):
    out = []
    for i in range(runs + 1):  # first run is the warm-up
        nonce = f"[run {random.randrange(10**9)}] "
        if name == "decode":
            msgs = [{"role": "user", "content": nonce + "Count from 1 to 400, separated by commas, no other text."}]
            mt = 512
        elif name == "prose":
            topics = ["the history of lighthouses", "how bread is made", "the life of honeybees", "the invention of the telescope",
                      "why the sea is salty", "the history of chess"]
            msgs = [{"role": "user", "content": nonce + f"Write a detailed 700-word essay about {topics[i % len(topics)]}."}]
            mt = 512
        elif name == "code":  # writing new code
            msgs = [{"role": "user", "content": nonce + "Write a Python module that implements an LRU cache class with get, put "
                     "and delete methods, type hints, docstrings, and a set of pytest unit tests covering eviction order and "
                     "capacity edge cases."}]
            mt = 512
        elif name == "edit":  # a coding-agent style edit: a 110-line file back in full with a change
            src = open(os.path.join(HERE, "fixtures", "edit_input.py.txt"), encoding="utf-8").read()
            msgs = [{"role": "user", "content": nonce + "Here is a Python script:\n\n```python\n" + src + "```\n\nAdd a --csv "
                     "PATH option that also writes every measured row to a CSV file. Reply with the complete updated file only."}]
            mt = 512
        else:
            n_chars = {"p4k": 4000 * 4, "p16k": 16000 * 4, "p1k": 1000 * 4, "p2k": 6800}[name]
            body = FILLER[: n_chars]
            msgs = [{"role": "user", "content": nonce + body + "\n\nSummarize the text above in one sentence."}]
            mt = 32
        r = stream_chat(url, model, msgs, mt, extra)
        u = r["usage"] or {}
        pt, ct = u.get("prompt_tokens", 0), u.get("completion_tokens", r["chunks"])
        ttft = r["t_first"] - r["t0"]
        dec = (ct - 1) / (r["t_last"] - r["t_first"]) if ct > 1 and r["t_last"] > r["t_first"] else float("nan")
        row = dict(test=name, run=i, prompt_tokens=pt, completion_tokens=ct, ttft_s=round(ttft, 3),
                   prefill_tps=round(pt / ttft, 1) if pt else None, decode_tps=round(dec, 2))
        if i == 0:
            row["warmup"] = True
        print(json.dumps(row), flush=True)
        if i > 0:
            out.append(row)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="default")
    ap.add_argument("--label", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--tests", default="prose,decode,p4k,p16k")
    ap.add_argument("--extra", default='{"reasoning_effort": "off", "chat_template_kwargs": {"enable_thinking": false}}')
    a = ap.parse_args()
    extra = json.loads(a.extra)
    res = {}
    for t in a.tests.split(","):
        rows = run_test(a.url, a.model, t, extra, a.runs)
        res[t] = rows
    summ = {"label": a.label, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    for t, rows in res.items():
        if t in ("prose", "code", "edit"):
            summ[f"{t}_tps_median"] = statistics.median(r["decode_tps"] for r in rows)
        elif t == "decode":
            summ["decode_tps_median"] = statistics.median(r["decode_tps"] for r in rows)
            summ["decode_ttft_s"] = statistics.median(r["ttft_s"] for r in rows)
        else:
            summ[f"{t}_prefill_tps_median"] = statistics.median(r["prefill_tps"] for r in rows)
            summ[f"{t}_prompt_tokens"] = rows[0]["prompt_tokens"]
    print("SUMMARY " + json.dumps(summ), flush=True)
    with open(os.path.join(HERE, "results.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"summary": summ, "rows": res}) + "\n")
