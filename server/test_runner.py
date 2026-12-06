"""The UI's Tests page: correctness checks and benchmarks run through the command-line engine (modelator.exe).

The list is fixed here (the browser only picks test ids). Each test loads its own copy of the model, so the engine
server must be unloaded first. Test prompts are tokenized at run time with the configured tokenizer from text in this
repository (server/test_prompts/ and, for long prompts, the repository's own source files), written to .work/.
"""
import glob
import json
import os
import re
import subprocess
import sys
import threading
import time
import collections

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import settings as cfg  # noqa: E402

ROOT = cfg.ROOT
WORK = os.path.join(ROOT, ".work")


# ------------------------------------------------------------------ result parsing
def _f(rx, text, cast=float):
    m = re.search(rx, text, re.M)
    return cast(m.group(1)) if m else None


def run_metrics(out):
    """numbers from a modelator.exe generation run (the 'prompt ... gen ...' line)"""
    m = {}
    r = re.search(r"^prompt (\d+) tok ([\d.]+) s \(([\d.]+) tok/s\)(?:\s+gen (\d+) tok ([\d.]+) s \(([\d.]+) tok/s\))?"
                  r"(?:\s+draft acceptance ([\d.]+)\s+passes (\d+), tokens/pass ([\d.]+))?", out, re.M)
    if r:
        m["prompt_tokens"] = int(r.group(1))
        m["prompt_tok_s"] = float(r.group(3))
        if r.group(4):
            m["gen_tokens"] = int(r.group(4))
            m["gen_tok_s"] = float(r.group(6))
        if r.group(7):
            m["drafts_kept"] = float(r.group(7))
            m["tokens_per_pass"] = float(r.group(9))
    split = re.search(r"layers 0-(\d+) experts on dev0, (\d+)-39 on dev1", out)
    if split:
        m["split"] = int(split.group(2))
    return m


def check_spec(out, code):
    lines = [l for l in out.splitlines() if l.startswith("verify,") or l.startswith("speculative")]
    ok = code == 0 and "spec test passed" in out
    diffs = [int(x) for x in re.findall(r"(\d+) of \d+ logit vectors differ", out)]
    return ok, ("Drafting gives exactly the plain-decoding output." if ok else "Mismatch: see the output."), \
        {"vectors_differing": sum(diffs) if diffs else None}, lines


def check_vcmp(out, code):
    ok = code == 0 and "every tap identical" in out
    taps = _f(r"taps: step (\d+)", out, int)
    return ok, (f"All {taps} intermediate values identical." if ok else "Some intermediates differ: see the output."), \
        {"taps": taps}, [l for l in out.splitlines() if l.startswith(("taps:", "logits:", "layer"))]


def check_moe(out, code):
    ok = code == 0 and "moe test passed" in out
    return ok, ("The MoE kernels agree." if ok else "Mismatch: see the output."), {}, \
        [l for l in out.splitlines() if l.startswith("moe test")]


def check_selftest(out, code):
    errs = [float(x) for x in re.findall(r"(\d\.\d+e[-+]\d+)", "\n".join(
        l for l in out.splitlines() if l.startswith("selftest:")))]
    worst = max(errs) if errs else None
    # normal on the reference PC: ~1e-7 for most kernels, up to ~5e-3 for the MoE update and 8e-4 for the QKV GEMM
    # (their int8-quantized intermediates are rounded differently in the batched and decode kernels)
    limit = 2e-2
    ok = code == 0 and worst is not None and worst < limit
    if worst is None:
        summary = "The self-test did not finish."
    else:
        summary = f"Worst relative error {worst:.2e} ({'below' if ok else 'ABOVE'} the {limit:.0e} limit; up to ~5e-3 is normal)."
    return ok, summary, {"worst_rel_err": worst}, \
        [l for l in out.splitlines() if l.startswith("selftest:")]


def check_run(out, code):
    m = run_metrics(out)
    ok = code == 0 and "prompt_tok_s" in m
    if not ok:
        err = re.search(r"^error: (.*)$", out, re.M)
        return False, (err.group(1) if err else "The run did not finish."), m, []
    parts = []
    if "gen_tok_s" in m:
        parts.append(f"{m['gen_tok_s']:.1f} tok/s generating")
        if "tokens_per_pass" in m:
            parts.append(f"{m['tokens_per_pass']:.2f} tokens per pass, {100 * m['drafts_kept']:.0f}% of drafts kept")
    parts.append(f"prompt {m['prompt_tokens']:,} tokens at {m['prompt_tok_s']:,.0f} tok/s")
    return True, "; ".join(parts) + ".", m, [l for l in out.splitlines() if l.startswith("prompt ")]


# ------------------------------------------------------------------ the tests
# prompt: "short" / "code" (server/test_prompts/*.txt in a chat turn) or ("long", n) (repository text, n tokens)
# drafting: True = the Settings page's drafting values; False = none (the test sets its own flags in args)
# ctx: the context the test needs at least (n tokens + room), or None
TESTS = [
    dict(id="spec_short", group="Correctness", name="Drafting equals plain decoding (short prompt)",
         about="Runs 64 tokens with plain decoding, then the same with verify passes of 2 drafts (correct, random and "
               "half-right drafts) and compares every logit vector bit for bit.",
         prompt="short", args=["--spec", "2", "--spec-test", "64"], drafting=False, check=check_spec, est_s=40),
    dict(id="spec_long", group="Correctness", name="Drafting equals plain decoding (3,000-token prompt)",
         about="The same past 2,051 tokens, where sparse attention selects index blocks.",
         prompt=("long", 3000), args=["--spec", "1", "--spec-test", "64"], drafting=False, check=check_spec, est_s=45),
    dict(id="vcmp", group="Correctness", name="Verify pass equals single step, layer by layer",
         about="Compares every intermediate value of a 1-token verify pass with a plain step.",
         prompt="short", args=["--vcmp"], drafting=False, check=check_vcmp, est_s=30),
    dict(id="moe", group="Correctness", name="MoE kernels on the real weights",
         about="Checks the de-duplicating MoE kernels (and hot experts, if configured) against the per-token kernels.",
         prompt=None, args=["--moe-test"], drafting=False, check=check_moe, est_s=35),
    dict(id="mtp_check", group="Correctness", name="MTP drafts vs the NumPy reference",
         about="Checks verify passes against plain steps on a fixed conversation and compares the target and draft "
               "predictions with the NumPy reference (ref_impl/mtp_ref.py). The reference ids were made with the "
               "UD-IQ4_XS GGUF; other quantizations may agree less.",
         prompt=None, args=["--spec", "2", "--mtp-check", os.path.join(HERE, "test_data", "mtp_ref_ids.txt")],
         drafting=False, check=lambda out, code: (
             code == 0 and "mtp check passed" in out,
             "Drafts agree with the reference and verify passes equal steps." if code == 0 and "mtp check passed" in out
             else "Mismatch: see the output.", {}, [l for l in out.splitlines() if l.startswith("mtp check")]),
         est_s=45),
    dict(id="selftest", group="Correctness", name="Prompt-reading kernels vs decode kernels",
         about="Runs the batched (prompt-reading) kernels and the single-token kernels on the same inputs and reports "
               "the worst relative error.", prompt="short", args=["--chunked", "--selftest"], drafting=False,
         check=check_selftest, est_s=35),
    dict(id="decode", group="Speed", name="Generation speed (current drafting settings)",
         about="Generates 512 tokens for a coding prompt with the drafting settings from the Settings page.",
         prompt="code", args=["--gen", "512"], drafting=True, check=check_run, est_s=35),
    dict(id="decode_plain", group="Speed", name="Generation speed without drafting",
         about="The same 512 tokens with plain decoding (the MTP head stays loaded if it is on in Settings).",
         prompt="code", args=["--gen", "512"], drafting="plain", check=check_run, est_s=35),
    dict(id="prefill4k", group="Speed", name="Prompt reading, 4K tokens",
         about="Reads a 4,096-token prompt in chunks and reports tokens per second.",
         prompt=("long", 4096), args=["--chunked", "--gen", "16"], drafting="plain", check=check_run, est_s=30),
    dict(id="prefill16k", group="Speed", name="Prompt reading, 16K tokens",
         about="The same with 16,384 tokens (sparse attention active).",
         prompt=("long", 16384), args=["--chunked", "--gen", "16"], drafting="plain", check=check_run, est_s=40),
    dict(id="longctx", group="Long context", name="Fill the configured context",
         about="Reads a prompt of (context - 1,024) tokens and generates 256 with the current settings: shows whether "
               "this context fits and how fast it runs near the end. Takes minutes for long contexts.",
         prompt=("long", "ctx-1024"), args=["--chunked", "--gen", "256"], drafting=True, check=check_run, est_s=120),
]
BY_ID = {t["id"]: t for t in TESTS}


def public_list():
    return [{k: t[k] for k in ("id", "group", "name", "about", "est_s")} for t in TESTS]


# ------------------------------------------------------------------ prompts
def _chat(values):
    import serve  # tokenizer + chat template (imported lazily: needs tokenizers and jinja2)
    return serve.Chat(cfg.abspath(values["tokenizer"]))


def _repo_text():
    """source text of this repository, used as filler for long prompts"""
    files = []
    for pat in ("src/*.cu", "src/*.cuh", "src/*.h", "src/*.cpp", "server/*.py", "ref_impl/*.py", "docs/*.md"):
        files += sorted(glob.glob(os.path.join(ROOT, pat)))
    parts = []
    for p in files:
        try:
            with open(p, encoding="utf-8", errors="replace") as f:
                parts.append(f"// ---- {os.path.relpath(p, ROOT)}\n{f.read()}")
        except OSError:
            pass
    return "\n\n".join(parts)


def prompt_file(spec, values, chat=None):
    """writes the prompt's token ids (comma-separated, as modelator.exe reads them) to .work/; returns the path"""
    os.makedirs(WORK, exist_ok=True)
    chat = chat or _chat(values)
    if isinstance(spec, tuple):
        n = spec[1]
        if n == "ctx-1024":
            n = max(1024, values["ctx"] - 1024)
        path = os.path.join(WORK, f"prompt_long{n}.txt")
        if os.path.exists(path):
            return path, n
        intro = ("Read the following source code of an inference engine, then explain how its speculative decoding "
                 "works.\n\n")
        body = chat.tok.encode(intro + _repo_text(), add_special_tokens=False).ids
        ids = []
        while len(ids) < n:
            ids += body
        ids = ids[:n]
    else:
        path = os.path.join(WORK, f"prompt_{spec}.txt")
        with open(os.path.join(HERE, "test_prompts", spec + ".txt"), encoding="utf-8") as f:
            text = f.read().strip()
        ids = chat.prompt_ids({"messages": [{"role": "user", "content": text}],
                               "chat_template_kwargs": {"enable_thinking": False}})
        n = len(ids)
    with open(path, "w") as f:
        f.write(",".join(map(str, ids)))
    return path, n


def command(test, values, chat=None):
    """(argv, env additions) for a test"""
    exe = cfg.abspath(values["engine_exe"])
    v = dict(values)
    argv = [exe] + cfg.cli_args(v, drafting=test["drafting"] is True)
    if test["drafting"] == "plain" and v["mtp"]:
        argv.append("--mtp")
    if test["prompt"]:
        path, n = prompt_file(test["prompt"], v, chat)
        if v["ctx"] < n + 1024:  # room for the reply and the test's own steps
            i = argv.index("--ctx")
            argv[i + 1] = str(n + 1024)
        argv += ["--tokens-file", path]
    argv += test["args"]
    return argv, cfg.engine_env(v)


# ------------------------------------------------------------------ runner
class Runner:
    """runs selected tests one after another in a background thread; one run at a time"""

    def __init__(self):
        self.lock = threading.Lock()
        self.state = {"running": False, "queue": [], "current": None, "results": {}, "started": None}
        self.out = collections.deque(maxlen=400)
        self.proc = None
        self.stop_flag = False
        self.history_path = os.path.join(WORK, "test_history.jsonl")

    def snapshot(self):
        with self.lock:
            s = json.loads(json.dumps(self.state))
        s["output"] = list(self.out)[-120:]
        return s

    def start(self, ids, values):
        with self.lock:
            if self.state["running"]:
                raise RuntimeError("tests are already running")
            unknown = [i for i in ids if i not in BY_ID]
            if unknown or not ids:
                raise ValueError(f"unknown test ids: {unknown}" if unknown else "no tests selected")
            exe = cfg.abspath(values["engine_exe"])
            if not os.path.exists(exe):
                raise ValueError(f"engine CLI not found: {exe} (build it with build.bat, or set engine_exe)")
            self.state.update(running=True, queue=list(ids), current=None, started=time.time(),
                              results={i: {"status": "queued"} for i in ids})
            self.out.clear()
            self.stop_flag = False
        threading.Thread(target=self._run, args=(list(ids), dict(values)), daemon=True).start()

    def stop(self):
        self.stop_flag = True
        p = self.proc
        if p is not None and p.poll() is None:
            subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)

    def _set(self, tid, **kw):
        with self.lock:
            self.state["results"].setdefault(tid, {}).update(kw)

    def _run(self, ids, values):
        chat = None
        try:
            chat = _chat(values)
        except Exception as e:  # tokenizer missing: the tests that need no prompt still run
            self.out.append(f"[tests] tokenizer not available: {e}")
        for tid in ids:
            if self.stop_flag:
                self._set(tid, status="skipped")
                continue
            t = BY_ID[tid]
            with self.lock:
                self.state["current"] = tid
            try:
                if t["prompt"] and chat is None:
                    raise RuntimeError("needs the tokenizer (set it on the Setup page)")
                argv, env_add = command(t, values, chat)
            except Exception as e:
                self._set(tid, status="error", summary=str(e))
                continue
            self.out.append(f"== {t['name']}")
            self.out.append("$ " + " ".join(os.path.relpath(a, ROOT) if os.path.isabs(a) and a.startswith(ROOT)
                                            else a for a in argv))
            t0 = time.time()
            self._set(tid, status="running", started=t0)
            lines = []
            env = dict(os.environ, **env_add)
            try:
                self.proc = subprocess.Popen(argv, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                             stdin=subprocess.DEVNULL, env=env)
                for raw in iter(self.proc.stdout.readline, b""):
                    line = raw.decode("utf-8", "replace").rstrip()
                    if line.startswith("ids:"):
                        line = line[:120] + " ..."
                    lines.append(line)
                    self.out.append(line)
                code = self.proc.wait()
            except OSError as e:
                self._set(tid, status="error", summary=str(e))
                continue
            finally:
                self.proc = None
            text = "\n".join(lines)
            if self.stop_flag:
                self._set(tid, status="stopped", seconds=time.time() - t0)
                continue
            ok, summary, metrics, key_lines = t["check"](text, code)
            res = dict(status="passed" if ok else "failed", summary=summary, metrics=metrics, lines=key_lines[:24],
                       exit_code=code, seconds=round(time.time() - t0, 1), finished=time.time())
            self._set(tid, **res)
            try:
                os.makedirs(WORK, exist_ok=True)
                with open(self.history_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(dict(res, id=tid, settings={k: values[k] for k in values
                                                                   if cfg.BY_KEY[k].group != "files"})) + "\n")
            except OSError:
                pass
        with self.lock:
            self.state.update(running=False, current=None)

    def history(self, n=200):
        try:
            with open(self.history_path, encoding="utf-8") as f:
                rows = [json.loads(l) for l in f if l.strip()]
        except (OSError, ValueError):
            rows = []
        return rows[-n:]
