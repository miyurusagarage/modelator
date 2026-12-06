"""Every modelator setting in one place: the engine server (serve.py), the web UI (ui_server.py and its Settings page),
the test runner (modelator.exe flags) and docs/SETTINGS.md are all generated from SETTINGS below.

Values come from, in order: the defaults here, the config file (modelator.json next to the repository root, written
by the UI's Setup and Settings pages; see config.example.json), then whatever the caller overrides.

python server/settings.py --markdown   prints the settings table (docs/SETTINGS.md)
python server/settings.py --check      validates modelator.json and prints the resolved values
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.environ.get("MODELATOR_CONFIG") or os.path.join(ROOT, "modelator.json")

# how a setting takes effect
LIVE = "live"        # changes while the engine runs (between requests)
LOAD = "load"        # read when the engine loads: change it, then reload
SERVER = "server"    # the servers / files / defaults of the UI; no reload of the model needed unless noted

GROUPS = [
    ("files", "Model files and engine build"),
    ("context", "Context and prompt reading"),
    ("drafting", "Drafting (MTP speculative decoding)"),
    ("gpus", "GPUs and memory"),
    ("moe", "MoE kernels and hot experts"),
    ("kernels", "Kernel switches (diagnostics)"),
    ("server", "Servers and chat defaults"),
]


class Setting:
    def __init__(self, key, label, group, kind, default, help, apply=LOAD, cli=None, env=None, choices=None,
                 lo=None, hi=None, step=None, unit=None, experimental=False, available=True, note=None, advanced=False):
        self.key, self.label, self.group, self.kind, self.default, self.help = key, label, group, kind, default, help
        self.apply, self.cli, self.env, self.choices = apply, cli, env, choices
        self.lo, self.hi, self.step, self.unit = lo, hi, step, unit
        self.experimental, self.available, self.note, self.advanced = experimental, available, note, advanced

    def schema(self):
        d = {k: v for k, v in vars(self).items() if v is not None}
        if self.choices:
            d["choices"] = [{"value": v, "label": l} for v, l in self.choices]
        return d

    def coerce(self, v):
        """value of the right type, or ValueError"""
        if self.kind == "bool":
            if isinstance(v, str):
                if v.lower() in ("1", "true", "yes", "on"):
                    return True
                if v.lower() in ("0", "false", "no", "off", ""):
                    return False
                raise ValueError(f"{self.key}: not a yes/no value: {v!r}")
            return bool(v)
        if self.kind == "int":
            v = int(v)
        elif self.kind == "float":
            v = float(v)
        elif self.kind in ("path", "text"):
            v = "" if v is None else str(v).strip()
        elif self.kind == "choice":
            vals = [c[0] for c in self.choices]
            if v not in vals:
                # numbers sent as strings by forms
                for c in vals:
                    if str(c) == str(v):
                        return c
                raise ValueError(f"{self.key}: {v!r} is not one of {', '.join(map(str, vals))}")
            return v
        if self.kind in ("int", "float"):
            if self.lo is not None and v < self.lo:
                raise ValueError(f"{self.key}: {v} is below {self.lo}")
            if self.hi is not None and v > self.hi:
                raise ValueError(f"{self.key}: {v} is above {self.hi}")
        return v


S = Setting
SETTINGS = [
    # ---- files
    S("model", "Model GGUF (weights)", "files", "path", "",
      "The first shard of the qwen4exp GGUF with the transformer weights (tested: Unsloth UD-IQ4_XS, "
      "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf). Other quantizations of the same model may load if they use "
      "formats the engine reads (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, F16/F32 for the small tensors).", cli="--trunk"),
    S("ngram", "N-gram embedding table (GGUF)", "files", "path", "",
      "The per-layer token embeddings (tensor per_layer_token_embd; Unsloth's \"engram\" file, tested: "
      "Qwen4-35B-A3B-engram-Q8_0.gguf_file, ~22 GB). It is read "
      "into RAM; the CPU gathers its rows for every token.", cli="--engram"),
    S("tokenizer", "Tokenizer folder", "files", "path", "",
      "Folder with tokenizer.json and chat_template.jinja from the model's original repository. Used by the server "
      "(chat template, detokenizing) and the tests (tokenizing test prompts).", apply=SERVER),
    S("engine_dll", "Engine DLL", "files", "path", "build/modelator.dll",
      "The engine library the server loads (relative paths are from the repository root). build.bat builds it.",
      apply=SERVER),
    S("engine_exe", "Engine CLI", "files", "path", "build/modelator.exe",
      "The command-line engine used by the Tests page (same code as the DLL).", apply=SERVER),

    # ---- context
    S("ctx", "Context length", "context", "int", 32768,
      "Most tokens a conversation may hold (prompt + reply). Memory grows with it: about 27 KB per token on the "
      "main GPU with the defaults, 16 KB with the int8 cache, fp16 pooled keys and 512-token prompt chunks. The "
      "model supports 1M; what fits "
      "depends on your GPUs (the engine refuses settings that do not fit and says which options to try).",
      cli="--ctx", lo=2048, hi=1048576, step=1024, unit="tokens"),
    S("prefill_chunk", "Prompt-reading chunk", "context", "int", 1024,
      "Tokens per prompt-reading pass; also sizes those passes' buffers. 512 saves about 0.3 GB on the first GPU "
      "(needed for ~100K tokens with drafting) and costs some prompt speed.",
      cli="--prefill-chunk", lo=128, hi=1024, step=128, unit="tokens"),
    S("kv8", "Int8 attention cache", "context", "bool", False,
      "Stores the attention cache (10 attention layers + the MTP head) as int8 with an fp16 scale per 32 values, "
      "like llama.cpp's q8_0 cache: 10.6 instead of 20 KB per token. For long contexts.", cli="--kv8", experimental=True),
    S("pool16", "FP16 pooled index keys", "context", "bool", False,
      "Stores the sparse-attention index's pooled keys in fp16 instead of fp32 (0.6 instead of 1.25 KB per token).",
      cli="--pool16", experimental=True),

    # ---- drafting
    S("mtp", "Load the MTP draft head", "drafting", "bool", True,
      "The model's multi-token-prediction head drafts tokens that one verify pass checks. With it loaded, drafting "
      "can be switched on and off while running. Off frees ~0.8 GB on the first GPU (one or two more expert layers "
      "fit there) but drafting cannot be switched on without a reload.", cli="--mtp"),
    S("drafts", "Most drafts a step", "drafting", "int", 2,
      "How many tokens the MTP head may draft for one verify pass (0 = plain decoding). Every value gives the same "
      "text; only the speed differs.", apply=LIVE, cli="--spec", lo=0, hi=3, step=1),
    S("p_draft", "Draft again while confidence is at least", "drafting", "float", 0.7,
      "Confidence-based draft length: draft j+1 is computed only while the drafts' chain confidence (the product of "
      "their probabilities) is at least this. 0 = always draft the maximum.", apply=LIVE, cli="--spec-p",
      lo=0.0, hi=0.99, step=0.05),
    S("p_verify", "Check drafts while confidence is at least", "drafting", "float", 0.4,
      "A computed draft is sent to the verify pass only while the chain confidence is at least this (the first draft "
      "always is). 0 = check every computed draft.", apply=LIVE, cli="--spec-pv", lo=0.0, hi=0.99, step=0.05),
    S("draft_vocab", "Draft vocabulary", "drafting", "int", 151643,
      "The MTP head scores only the first N token ids (151,643 covers the common vocabulary; drafting outside it "
      "rarely pays off). 0 = all 248,320 ids.", cli="--draft-vocab", lo=0, hi=248320, step=1, unit="ids"),
    S("spec_cond", "Skip unused drafts inside the CUDA graph", "drafting", "bool", True,
      "Conditional graph nodes skip drafts the confidence rule does not need. Off computes them anyway (same output; "
      "for checking).", cli="--no-cond", advanced=True, note="Needs an engine built after 2026-12-06."),

    # ---- gpus
    S("split", "First layer on the second GPU", "gpus", "int", -1,
      "The routed experts of this layer and every later one live on the second GPU (40 layers). -1 = automatic "
      "from free memory; 40 = all on the first GPU.", cli="--split", lo=-1, hi=40, step=1),
    S("gpu0", "Main GPU", "gpus", "int", 0,
      "CUDA device for the dense weights, caches and the first layers' experts (the larger card).", cli="--gpu0",
      lo=0, hi=15, experimental=True,
      note="Needs an engine built after 2026-12-06; only the default order (0 main, 1 second) has been tested."),
    S("gpu1", "Second GPU", "gpus", "int", 1, "CUDA device for the last layers' routed experts.", cli="--gpu1",
      lo=0, hi=15, experimental=True, note="Needs an engine built after 2026-12-06."),
    S("graphs", "CUDA graphs", "gpus", "bool", True,
      "Decode and verify passes run as captured CUDA graphs. Off is much slower; for debugging.", cli="--no-graphs",
      advanced=True),
    S("hot_margin_mb", "Memory kept free on the main GPU for hot experts", "gpus", "int", 640,
      "With hot experts on, their copies use what the main GPU has free after all buffers minus this margin.",
      env="MODELATOR_HOT_MARGIN_MB", lo=0, hi=8192, step=64, unit="MiB", advanced=True),
    S("cpu_mask", "CPU affinity mask", "gpus", "text", "",
      "Hex mask of the CPU cores the host threads run on (empty = automatic: the performance cores).",
      env="MODELATOR_CPU_MASK", advanced=True),

    # ---- moe
    S("dedup", "Expert de-duplication", "moe", "choice", 0,
      "MoE kernels that read each expert once per verify pass for all tokens routed to it. Measured no faster on "
      "the reference PC.", cli="--dedup", choices=[(0, "Off (per-token kernels)"),
                                                     (1, "Gate/up and down, decode and verify (other rounding)"),
                                                     (2, "Verify gate/up only (same output)")], advanced=True),
    S("hot_list", "Hot expert list", "moe", "path", "",
      "File of 'layer expert count' lines (most used first; make one with modelator.exe --route-stats and "
      "bench/hot/make_hot.py). Copies of those experts of the second GPU's layers go to the main GPU. Needs a budget. "
      "Turns de-duplication 1 on.", cli="--hot", advanced=True),
    S("hot_mb", "Hot expert budget", "moe", "int", 0, "Main-GPU memory for hot expert copies (0 = none).",
      cli="--hot-mb", lo=0, hi=8192, step=64, unit="MiB", advanced=True),

    # ---- kernels
    S("dense_attention", "Dense attention (no sparse selection)", "kernels", "bool", False,
      "Attends to every position instead of the top 512 index blocks. Slower past 2K tokens; for checking.",
      env="MODELATOR_DENSE", advanced=True),
    S("dp4a_prefill", "Prompt reading without tensor cores", "kernels", "bool", False,
      "Uses the dp4a kernels instead of int8 mma for the prompt-reading projections. Slower; for checking.",
      env="MODELATOR_DP4A", advanced=True),
    S("attn2_prefill", "Alternative prompt-reading attention kernel", "kernels", "bool", False,
      "The second prefill attention kernel (one block per query row group).", env="MODELATOR_ATTN2", advanced=True),

    # ---- server
    S("engine_port", "Engine API port", "server", "int", 8092,
      "OpenAI-compatible API: http://127.0.0.1:PORT/v1 (local only). Applies at the next load.", apply=SERVER,
      lo=1024, hi=65535, step=1),
    S("ui_port", "UI port", "server", "int", 8093, "The web UI. Applies when the UI restarts.", apply=SERVER,
      lo=1024, hi=65535, step=1),
    S("max_tokens", "Default reply length", "server", "int", 1024,
      "max_tokens when a request gives none (and the chat page's default).", apply=SERVER, lo=1, hi=1048576,
      step=64, unit="tokens"),
    S("thinking", "Thinking on by default", "server", "bool", False,
      "Whether the chat page starts with the model's thinking turned on.", apply=SERVER),
]
BY_KEY = {s.key: s for s in SETTINGS}

# drafting presets (every preset gives the same text; only the speed differs)
DRAFT_MODES = {
    "confidence": {"drafts": 2, "p_draft": 0.7, "p_verify": 0.4, "label": "Confidence",
                   "help": "Up to 2 drafts; the second only when the draft head is confident. Best on code and edits."},
    "draft1": {"drafts": 1, "p_draft": 0.0, "p_verify": 0.0, "label": "1 draft a step",
               "help": "Slightly faster on plain prose."},
    "draft2": {"drafts": 2, "p_draft": 0.0, "p_verify": 0.0, "label": "2 drafts a step",
               "help": "Good on predictable output, slower on prose."},
    "off": {"drafts": 0, "p_draft": 0.0, "p_verify": 0.0, "label": "No drafting", "help": "Plain decoding."},
}

# whole-setup presets for the Settings page (applied over the current values)
PRESETS = {
    "default": {"label": "Default", "values": {"ctx": 32768, "prefill_chunk": 1024, "kv8": False, "pool16": False,
                                                "mtp": True, "drafts": 2, "p_draft": 0.7, "p_verify": 0.4}},
    "long100k": {"label": "Long context (~100K, experimental)",
                 "values": {"ctx": 102400, "prefill_chunk": 512, "kv8": True, "pool16": True, "mtp": True}},
    "no_drafting": {"label": "No MTP head (most layers on the main GPU)",
                    "values": {"mtp": False, "drafts": 0}},
}


def mode_of(values):
    """the DRAFT_MODES name matching the drafting values, or None (custom)"""
    for name, m in DRAFT_MODES.items():
        if values.get("drafts") == m["drafts"] and (
                m["drafts"] == 0 or (abs(values.get("p_draft", 0) - m["p_draft"]) < 1e-6 and
                                     abs(values.get("p_verify", 0) - m["p_verify"]) < 1e-6)):
            return name
    return None


def defaults():
    return {s.key: s.default for s in SETTINGS}


def validate(values, partial=False):
    """(coerced values, errors) for a dict of settings; unknown keys are errors"""
    out, errs = {}, []
    for k, v in (values or {}).items():
        s = BY_KEY.get(k)
        if s is None:
            errs.append(f"unknown setting {k!r}")
            continue
        try:
            out[k] = s.coerce(v)
        except (TypeError, ValueError) as e:
            errs.append(str(e) if str(e).startswith(k) else f"{k}: {e}")
    if not partial:
        full = dict(defaults(), **out)
        if full["drafts"] and not full["mtp"]:
            errs.append("drafts: drafting needs the MTP head (turn 'Load the MTP draft head' on, or set drafts to 0)")
        if full["gpu0"] == full["gpu1"]:
            errs.append("gpu1: the two GPUs must be different devices")
        if full["hot_list"] and not full["hot_mb"]:
            errs.append("hot_mb: a hot expert list needs a budget")
    return out, errs


def load_config(path=None):
    """saved values from modelator.json (missing file: {}); raises ValueError on a broken file"""
    path = path or CONFIG_PATH
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    vals, errs = validate(raw.get("settings", raw) if isinstance(raw, dict) else {}, partial=True)
    if errs:
        raise ValueError(f"{path}: " + "; ".join(errs))
    return vals


def save_config(values, path=None):
    """writes the values that differ from the defaults (plus the file paths) to modelator.json"""
    path = path or CONFIG_PATH
    vals, errs = validate(values, partial=True)
    if errs:
        raise ValueError("; ".join(errs))
    d = defaults()
    keep = {k: v for k, v in vals.items() if v != d[k] or BY_KEY[k].group == "files"}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"settings": keep}, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)
    return keep


def resolve(overrides=None, path=None):
    """defaults <- config file <- overrides"""
    v = defaults()
    v.update(load_config(path))
    if overrides:
        o, errs = validate(overrides, partial=True)
        if errs:
            raise ValueError("; ".join(errs))
        v.update(o)
    return v


def abspath(p):
    """a configured path, relative ones taken from the repository root"""
    if not p:
        return ""
    p = os.path.expandvars(os.path.expanduser(p))
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(ROOT, p))


def engine_env(values):
    """environment variables the engine reads (set before it loads)"""
    env = {}
    for s in SETTINGS:
        if not s.env:
            continue
        v = values.get(s.key, s.default)
        if s.kind == "bool":
            if v:
                env[s.env] = "1"
        elif v not in ("", None) and v != s.default:
            env[s.env] = str(v)
    return env


def cli_args(values, drafting=True):
    """modelator.exe flags for the load-time settings (the Tests page). drafting=False: no MTP flags (the test adds
    its own)."""
    v = dict(defaults(), **values)
    a = ["--trunk", abspath(v["model"]), "--engram", abspath(v["ngram"]), "--ctx", str(v["ctx"]),
         "--split", str(v["split"])]
    if v["prefill_chunk"] != 1024:
        a += ["--prefill-chunk", str(v["prefill_chunk"])]
    if not v["graphs"]:
        a.append("--no-graphs")
    if v["gpu0"] != 0 or v["gpu1"] != 1:
        a += ["--gpu0", str(v["gpu0"]), "--gpu1", str(v["gpu1"])]
    if not v["spec_cond"]:
        a.append("--no-cond")
    if v["kv8"]:
        a.append("--kv8")
    if v["pool16"]:
        a.append("--pool16")
    if v["hot_list"] and v["hot_mb"]:
        a += ["--hot", abspath(v["hot_list"]), "--hot-mb", str(v["hot_mb"])]
    elif v["dedup"] == 1:
        a.append("--dedup")
    elif v["dedup"] == 2:
        a.append("--dedup2")
    if drafting and v["mtp"]:
        a += ["--draft-vocab", str(v["draft_vocab"])]
        if v["drafts"]:
            a += ["--spec", str(v["drafts"]), "--spec-p", str(v["p_draft"]), "--spec-pv", str(v["p_verify"])]
        else:
            a.append("--mtp")
    return a


def markdown():
    rows = ["# modelator settings", "",
            "Generated from `server/settings.py` (`python server/settings.py --markdown`). Set them on the UI's "
            "Settings page, in `modelator.json` (`{\"settings\": {\"ctx\": 65536, ...}}`), or as `serve.py` "
            "options (`--set ctx=65536`). The flag column gives the matching option of the command-line engine "
            "(`modelator.exe`) or the environment variable the engine reads.", "",
            "**Applies:** *live* = changes while the engine runs; *load* = at the next model load; *server* = UI and "
            "server settings.", ""]
    for g, title in GROUPS:
        rows += [f"## {title}", "", "| Key | Setting | Default | Applies | modelator.exe flag / env var | Description |",
                 "|---|---|---|---|---|---|"]
        for s in SETTINGS:
            if s.group != g:
                continue
            d = s.default
            d = "auto" if (s.key == "split" and d == -1) else ("" if d == "" else json.dumps(d))
            extra = s.help
            if s.choices:
                extra += " Values: " + "; ".join(f"`{v}` {l}" for v, l in s.choices) + "."
            if s.experimental:
                extra += " *Experimental.*"
            if not s.available and s.note:
                extra += " *" + s.note + "*"
            how = " ".join(f"`{x}`" for x in (s.cli, s.env) if x)
            rows.append(f"| `{s.key}` | {s.label}{' (' + s.unit + ')' if s.unit else ''} | {d} | {s.apply} | {how} | "
                        f"{extra} |")
        rows.append("")
    rows += ["## Drafting presets", "", "| Preset | Drafts | p_draft | p_verify | |", "|---|---|---|---|---|"]
    for k, m in DRAFT_MODES.items():
        rows.append(f"| `{k}` | {m['drafts']} | {m['p_draft']} | {m['p_verify']} | {m['help']} |")
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    if "--markdown" in sys.argv:
        sys.stdout.write(markdown())
    elif "--check" in sys.argv:
        try:
            v = resolve()
        except ValueError as e:
            print("config error:", e)
            sys.exit(1)
        _, errs = validate(v)
        for k in ("model", "ngram", "tokenizer", "engine_dll", "engine_exe"):
            p = abspath(v[k])
            print(f"{k:12s} {'ok     ' if p and os.path.exists(p) else 'MISSING'} {p}")
        for e in errs:
            print("error:", e)
        print(json.dumps({k: v[k] for k in v if BY_KEY[k].group != "files"}, indent=1))
        sys.exit(1 if errs else 0)
    else:
        print(__doc__)
