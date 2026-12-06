# modelator settings

Generated from `server/settings.py` (`python server/settings.py --markdown`). Set them on the UI's Settings page, in `modelator.json` (`{"settings": {"ctx": 65536, ...}}`), or as `serve.py` options (`--set ctx=65536`). The flag column gives the matching option of the command-line engine (`modelator.exe`) or the environment variable the engine reads.

**Applies:** *live* = changes while the engine runs; *load* = at the next model load; *server* = UI and server settings.

## Model files and engine build

| Key | Setting | Default | Applies | modelator.exe flag / env var | Description |
|---|---|---|---|---|---|
| `model` | Model GGUF (weights) |  | load | `--trunk` | The first shard of the qwen4exp GGUF with the transformer weights (tested: Unsloth UD-IQ4_XS, Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf). Other quantizations of the same model may load if they use formats the engine reads (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, F16/F32 for the small tensors). |
| `ngram` | N-gram embedding table (GGUF) |  | load | `--engram` | The per-layer token embeddings (tensor per_layer_token_embd; Unsloth's "engram" file, tested: Qwen4-35B-A3B-engram-Q8_0.gguf_file, ~22 GB). It is read into RAM; the CPU gathers its rows for every token. |
| `tokenizer` | Tokenizer folder |  | server |  | Folder with tokenizer.json and chat_template.jinja from the model's original repository. Used by the server (chat template, detokenizing) and the tests (tokenizing test prompts). |
| `engine_dll` | Engine DLL | "build/modelator.dll" | server |  | The engine library the server loads (relative paths are from the repository root). build.bat builds it. |
| `engine_exe` | Engine CLI | "build/modelator.exe" | server |  | The command-line engine used by the Tests page (same code as the DLL). |

## Context and prompt reading

| Key | Setting | Default | Applies | modelator.exe flag / env var | Description |
|---|---|---|---|---|---|
| `ctx` | Context length (tokens) | 32768 | load | `--ctx` | Most tokens a conversation may hold (prompt + reply). Memory grows with it: about 27 KB per token on the main GPU with the defaults, 16 KB with the int8 cache, fp16 pooled keys and 512-token prompt chunks. The model supports 1M; what fits depends on your GPUs (the engine refuses settings that do not fit and says which options to try). |
| `prefill_chunk` | Prompt-reading chunk (tokens) | 1024 | load | `--prefill-chunk` | Tokens per prompt-reading pass; also sizes those passes' buffers. 512 saves about 0.3 GB on the first GPU (needed for ~100K tokens with drafting) and costs some prompt speed. |
| `kv8` | Int8 attention cache | false | load | `--kv8` | Stores the attention cache (10 attention layers + the MTP head) as int8 with an fp16 scale per 32 values, like llama.cpp's q8_0 cache: 10.6 instead of 20 KB per token. For long contexts. *Experimental.* |
| `pool16` | FP16 pooled index keys | false | load | `--pool16` | Stores the sparse-attention index's pooled keys in fp16 instead of fp32 (0.6 instead of 1.25 KB per token). *Experimental.* |

## Drafting (MTP speculative decoding)

| Key | Setting | Default | Applies | modelator.exe flag / env var | Description |
|---|---|---|---|---|---|
| `mtp` | Load the MTP draft head | true | load | `--mtp` | The model's multi-token-prediction head drafts tokens that one verify pass checks. With it loaded, drafting can be switched on and off while running. Off frees ~0.8 GB on the first GPU (one or two more expert layers fit there) but drafting cannot be switched on without a reload. |
| `drafts` | Most drafts a step | 2 | live | `--spec` | How many tokens the MTP head may draft for one verify pass (0 = plain decoding). Every value gives the same text; only the speed differs. |
| `p_draft` | Draft again while confidence is at least | 0.7 | live | `--spec-p` | Confidence-based draft length: draft j+1 is computed only while the drafts' chain confidence (the product of their probabilities) is at least this. 0 = always draft the maximum. |
| `p_verify` | Check drafts while confidence is at least | 0.4 | live | `--spec-pv` | A computed draft is sent to the verify pass only while the chain confidence is at least this (the first draft always is). 0 = check every computed draft. |
| `draft_vocab` | Draft vocabulary (ids) | 151643 | load | `--draft-vocab` | The MTP head scores only the first N token ids (151,643 covers the common vocabulary; drafting outside it rarely pays off). 0 = all 248,320 ids. |
| `spec_cond` | Skip unused drafts inside the CUDA graph | true | load | `--no-cond` | Conditional graph nodes skip drafts the confidence rule does not need. Off computes them anyway (same output; for checking). |

## GPUs and memory

| Key | Setting | Default | Applies | modelator.exe flag / env var | Description |
|---|---|---|---|---|---|
| `split` | First layer on the second GPU | auto | load | `--split` | The routed experts of this layer and every later one live on the second GPU (40 layers). -1 = automatic from free memory; 40 = all on the first GPU. |
| `gpu0` | Main GPU | 0 | load | `--gpu0` | CUDA device for the dense weights, caches and the first layers' experts (the larger card). *Experimental.* |
| `gpu1` | Second GPU | 1 | load | `--gpu1` | CUDA device for the last layers' routed experts. *Experimental.* |
| `graphs` | CUDA graphs | true | load | `--no-graphs` | Decode and verify passes run as captured CUDA graphs. Off is much slower; for debugging. |
| `hot_margin_mb` | Memory kept free on the main GPU for hot experts (MiB) | 640 | load | `MODELATOR_HOT_MARGIN_MB` | With hot experts on, their copies use what the main GPU has free after all buffers minus this margin. |
| `cpu_mask` | CPU affinity mask |  | load | `MODELATOR_CPU_MASK` | Hex mask of the CPU cores the host threads run on (empty = automatic: the performance cores). |

## MoE kernels and hot experts

| Key | Setting | Default | Applies | modelator.exe flag / env var | Description |
|---|---|---|---|---|---|
| `dedup` | Expert de-duplication | 0 | load | `--dedup` | MoE kernels that read each expert once per verify pass for all tokens routed to it. Measured no faster on the reference PC. Values: `0` Off (per-token kernels); `1` Gate/up and down, decode and verify (other rounding); `2` Verify gate/up only (same output). |
| `hot_list` | Hot expert list |  | load | `--hot` | File of 'layer expert count' lines (most used first; make one with modelator.exe --route-stats and bench/hot/make_hot.py). Copies of those experts of the second GPU's layers go to the main GPU. Needs a budget. Turns de-duplication 1 on. |
| `hot_mb` | Hot expert budget (MiB) | 0 | load | `--hot-mb` | Main-GPU memory for hot expert copies (0 = none). |

## Kernel switches (diagnostics)

| Key | Setting | Default | Applies | modelator.exe flag / env var | Description |
|---|---|---|---|---|---|
| `dense_attention` | Dense attention (no sparse selection) | false | load | `MODELATOR_DENSE` | Attends to every position instead of the top 512 index blocks. Slower past 2K tokens; for checking. |
| `dp4a_prefill` | Prompt reading without tensor cores | false | load | `MODELATOR_DP4A` | Uses the dp4a kernels instead of int8 mma for the prompt-reading projections. Slower; for checking. |
| `attn2_prefill` | Alternative prompt-reading attention kernel | false | load | `MODELATOR_ATTN2` | The second prefill attention kernel (one block per query row group). |

## Servers and chat defaults

| Key | Setting | Default | Applies | modelator.exe flag / env var | Description |
|---|---|---|---|---|---|
| `engine_port` | Engine API port | 8092 | server |  | OpenAI-compatible API: http://127.0.0.1:PORT/v1 (local only). Applies at the next load. |
| `ui_port` | UI port | 8093 | server |  | The web UI. Applies when the UI restarts. |
| `max_tokens` | Default reply length (tokens) | 1024 | server |  | max_tokens when a request gives none (and the chat page's default). |
| `thinking` | Thinking on by default | false | server |  | Whether the chat page starts with the model's thinking turned on. |

## Drafting presets

| Preset | Drafts | p_draft | p_verify | |
|---|---|---|---|---|
| `confidence` | 2 | 0.7 | 0.4 | Up to 2 drafts; the second only when the draft head is confident. Best on code and edits. |
| `draft1` | 1 | 0.0 | 0.0 | Slightly faster on plain prose. |
| `draft2` | 2 | 0.0 | 0.0 | Good on predictable output, slower on prose. |
| `off` | 0 | 0.0 | 0.0 | Plain decoding. |
