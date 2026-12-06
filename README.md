# modelator

A fast single-user inference engine for **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** on two NVIDIA
GPUs, with an OpenAI-compatible API and a web UI to set it up, tune it, test it and watch its speed.

![The web UI: a chat reply with its speed and drafting stats](docs/ui-chat.jpg)

It was written for one PC (RTX 5070 Ti 16 GB + RTX 3070 8 GB, 64 GB RAM, Windows) and generates faster there than the
general-purpose engines, on the same model file:

| Engine | prose (tok/s) | counting (tok/s) | reading a 4K-token prompt (tok/s) |
|---|---:|---:|---:|
| **modelator** (MTP drafting) | **209** | **248** | 2,661 |
| [Strata](https://github.com/Niko1221/Strata) (its best setting) | 159 | 205 | 2,719 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) b13002 | 108 | 111 | **4,400** |

With its default drafting mode it also does about 244 tok/s on code and 254 on edits. llama.cpp still reads long
prompts faster. Full measurements and method: [docs/RESULTS.md](docs/RESULTS.md).

**Status:** a research engine for one model. Greedy decoding only, one request at a time, text only, Windows only, two
NVIDIA GPUs required. Tested only on the PC above with Unsloth's UD-IQ4_XS GGUF.

## Features

- **Both GPUs at once:** the main GPU holds the dense weights, the caches and the first layers' experts; the second
  GPU holds the last layers' experts. CUDA graphs, int8 dot products, int8 tensor cores for reading prompts.
- **Speculative decoding with the model's own MTP head:** the head drafts up to 3 tokens and one pass checks them. The
  output is exactly that of plain greedy decoding (bit for bit, tested).
- **Long contexts:** 64K tokens with the defaults; about 100K with the experimental int8 attention cache.
- **OpenAI-compatible server:** `/v1/chat/completions`, streaming or not, reusing the cached conversation across turns.
- **Web UI** with five pages:
  - **Chat:** live tokens per second and drafting stats, and a comparison of drafting modes;
  - **Settings:** every engine option, with presets;
  - **Tests:** correctness checks and benchmarks;
  - **Stats:** speed per request, GPU load and memory over time;
  - **Setup:** finds the model files and checks the hardware.

## Requirements

- Two NVIDIA GPUs with about 22 GB together (more for long contexts). The build targets compute capability 8.6 and
  12.0 (RTX 30xx and 50xx); add others with `CUDA_ARCH` (see `build.bat`).
- 32 GB of RAM or more (the n-gram embedding table alone takes 22 GB).
- Windows 10/11, a recent NVIDIA driver, the [CUDA toolkit](https://developer.nvidia.com/cuda-downloads) 12.8 or newer
  (13.4 tested), [Visual Studio 2022](https://visualstudio.microsoft.com/downloads/) with the C++ build tools, and
  [Python](https://www.python.org/downloads/) 3.10 or newer.
- The model files, about 42 GB:

  | File | Where | Size |
  |---|---|---:|
  | `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (the weights) | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS), folder `UD-IQ4_XS` | 20.5 GB |
  | `Qwen4-35B-A3B-engram-Q8_0.gguf_file` (the n-gram embedding table) | [the same repository](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/engram), folder `engram` | 21.8 GB |
  | `tokenizer.json` and `chat_template.jinja` | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/main/tokenizer-compat), folder `tokenizer-compat` | 13 MB |

  Only the first of the two `UD-IQ4_XS` files is needed: the second holds a smaller copy of the n-gram table, which
  modelator does not use. The `.gguf_file` ending is Unsloth's (it keeps model-scanning tools from listing the table as
  a model); keep it as it is. Put the two tokenizer files together in one folder.

## Quick start

In PowerShell, from the repository folder:

```powershell
.\build.bat            # builds build\modelator.dll (the server's engine) and build\modelator.exe (for the tests)
.\setup.bat            # creates .venv and installs the Python packages (tokenizers, jinja2)
.\modelator-ui.bat     # opens the web UI at http://127.0.0.1:8093/
```

1. On the **Setup** page, type the folder that holds the model files and press *Find files* (or paste the paths), then
   *Save paths*.
2. Press **Load** in the sidebar. Loading takes 20-30 seconds.
3. Chat on the **Chat** page, or call the API at `http://127.0.0.1:8092/v1` from any OpenAI client:

```powershell
$body = @{ messages = @(@{ role = "user"; content = "Hello" }); max_tokens = 200
           chat_template_kwargs = @{ enable_thinking = $false } } | ConvertTo-Json -Depth 4
(Invoke-RestMethod http://127.0.0.1:8092/v1/chat/completions -Method Post -ContentType application/json -Body $body).choices[0].message.content
```

`start-modelator.bat [mode]` starts only the API, without the UI. Closing the console window that `modelator-ui.bat`
opened stops the engine and frees the GPUs and the RAM.

## Terms used here

- **GGUF:** llama.cpp's model file format. `qwen4exp` is llama.cpp's name for this model's architecture.
- **MoE, routed experts:** each of the model's 40 layers has 256 small "expert" networks, of which 8 are used per token
  (plus one shared expert). The experts are most of the model's size.
- **Split:** which layers' routed experts live on the second GPU (layers 25-39 by default on the reference PC).
- **n-gram embedding table:** the model adds per-layer embeddings looked up from the last few tokens (tensor
  `per_layer_token_embd`; Unsloth calls the file "engram", llama.cpp's option is `--ple`). It is 22 GB and stays in RAM.
- **DeltaNet:** 30 of the 40 layers use linear attention with a fixed-size recurrent state instead of a growing cache.
- **QSA:** the model's sparse attention in the other 10 layers: a small indexer scores 4-token blocks and each token
  attends to the 512 best blocks. Below 2,051 tokens it is the same as full attention.
- **Hyper-connections:** the model keeps 4 parallel copies of its hidden state, mixed by learned weights.
- **MTP head and drafting:** an extra layer trained with the model to predict the next token (multi-token prediction).
  modelator uses it to draft tokens; a **verify pass** runs the drafts through the model at once and keeps those the
  model would have picked itself (speculative decoding).
- **Prompt reading (prefill):** processing the prompt before the first reply token.

## Settings

Every setting is listed in [docs/SETTINGS.md](docs/SETTINGS.md), which is generated from `server/settings.py`. Set
them in any of these ways:
- on the UI's **Settings** page (*live* settings apply at once, the others at the next load);
- in `modelator.json` (see [config.example.json](config.example.json));
- with `server\serve.py --set key=value`.

The main ones:

| Setting | Default | What it does |
|---|---|---|
| `ctx` | 32768 | context length; the engine refuses sizes that do not fit and names the options that would help |
| `drafts`, `p_draft`, `p_verify` | 2, 0.7, 0.4 | drafting: the most drafts a step, and the confidence needed to draft and to verify another one |
| `mtp` | on | load the MTP head (off frees ~0.8 GB on the main GPU, but drafting cannot be switched on without a reload) |
| `split` | auto | the first layer whose experts live on the second GPU |
| `kv8`, `pool16`, `prefill_chunk` | off, off, 1024 | memory savers for long contexts (experimental) |

Drafting presets: `confidence` (the default), `draft1`, `draft2`, `off`. Every preset gives the same text word for
word; only the speed differs.

## API

Local only (127.0.0.1); requests from other web pages are refused.
- `POST /v1/chat/completions`, `GET /v1/models`: OpenAI-compatible. `chat_template_kwargs: {"enable_thinking":
  false}` or `reasoning_effort: "off"` turns the model's thinking off. Sampling options are ignored (decoding is greedy).
- `GET /api/status`, `GET /api/settings`, `GET /api/stats`: engine state, its settings, and per-request stats.
- `POST /api/settings` with `{"mode": "draft1"}` or `{"drafts": 2, "p_draft": 0.7, "p_verify": 0.4}`: changes drafting
  while running.

## Tests

The **Tests** page runs these through `build\modelator.exe` and keeps the results:
- drafting equals plain decoding, bit for bit (short prompt, and a 3,000-token prompt where sparse attention is on);
- a verify pass equals a single step, layer by layer;
- the MoE kernels on the real weights;
- the MTP drafts against the NumPy reference;
- the batched (prompt-reading) kernels against the single-token kernels;
- generation and prompt-reading speed;
- filling the configured context.

Each test loads its own copy of the model with the Settings page's values, so the page unloads the engine first. The
command-line engine runs the same checks: `build\modelator.exe --help` lists its options. For deeper checks,
[ref_impl/](ref_impl/README.md) has a NumPy reference of the whole model and comparison scripts.

## Troubleshooting

- **`build.bat`: CUDA_PATH is not set / Visual Studio C++ build tools not found.** Install the CUDA toolkit (its
  installer sets `CUDA_PATH`) and Visual Studio 2022 (or its Build Tools) with the "Desktop development with C++"
  workload. Or set `CUDA_PATH`, or `VCVARS` to the full path of `vcvars64.bat`.
- **Load fails with "model does not fit on the two GPUs".** Lower `ctx`, or turn on `kv8` and `pool16` and set
  `prefill_chunk` to 512 (the "Long context" preset). Close other programs that use the GPUs.
- **Only one NVIDIA GPU.** Not supported: the engine needs two.
- **Slow replies.** The sidebar's GPU list warns when another program uses a GPU; the engine slows down while it runs.
- **Port already in use.** Change `engine_port` (8092) or `ui_port` (8093) on the Settings page or in `modelator.json`.
- **Anything else at load.** Open *Engine log* in the sidebar: the engine says what failed.

## How it works

- **Placement:** every dense weight (DeltaNet, sparse attention, hyper-connections, shared experts, the LM head, the
  MTP head) and the routed experts of the first layers live on the main GPU; the routed experts of the last layers on
  the second GPU. The split is computed from free memory.
- **Generating:** CUDA graphs on both GPUs. Each kernel quantizes its output once (int8 per 32 values), and the
  matrix-vector products use dp4a. For a second-GPU layer, the main GPU writes the activation and routing to pinned host
  memory and raises a flag; the second GPU, already waiting in its own graph, computes the 8 experts and flags the
  result back, with no round trip through the CPU.
- **Prompt reading:** 1,024-token chunks, with projections and experts on int8 tensor cores (`mma.sync`) and the MoE
  grouped per expert.
- **Sparse attention:** the indexer keys are cached per position and pooled per 4-token block; each query takes the top
  512 blocks plus the most recent tokens.
- **Drafting:** one verify pass runs the pending token and the drafts through the model (weights read once) and accepts
  the matching prefix. It commits the DeltaNet state for the accepted tokens only, updates the MTP head's cache and
  drafts again, all in one CUDA graph per pass length. Verify passes are bit-identical to single steps.

## Layout

- `src/`: the engine (CUDA/C++).
  - `engine.h`: the public API; `engine.cu`: loading, GPU placement, CUDA graphs and every pass (a map at its top);
  - `kernels_decode.cuh` (one token), `kernels_prefill.cuh` (prompt reading), `kernels_verify.cuh` (verify passes and
    the MTP head), `kernels_moe.cuh` (MoE kernels that read each expert once per pass);
  - `quant.cuh`: the GGUF weight formats; `gguf.cpp`: the file reader; `sysutil.cpp`: Windows process tuning;
  - `capi.cu`: the DLL interface the server uses; `main.cu`: the command-line engine.
- `server/`:
  - `serve.py`: the API server; `ui_server.py` and `ui/index.html`: the web UI;
  - `settings.py`: every setting (the source of docs/SETTINGS.md); `test_runner.py`: the Tests page;
  - `httpguard.py`: the local-only request checks; `test_prompts/`, `test_data/`: test inputs.
- `ref_impl/`: the NumPy reference and comparison scripts ([index](ref_impl/README.md)).
- `bench/bench.py`: the benchmark used for every engine in RESULTS.md (`bench/fixtures/`: its input for the edit test;
  `bench/hot/make_hot.py`: builds a hot-expert list).
- `tools/`: `gguf_info.py` prints a GGUF's metadata and tensors; `mma_test.cu` checks the tensor-core layout on each
  GPU; `nvcc_env.bat` runs a command with the compiler set up; `wait_gpu_idle.py` waits until both GPUs are idle.

## License

modelator is released under the [MIT License](LICENSE). A few parts follow ggml / llama.cpp (also MIT); see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The model weights are not part of this repository and have their
own license (Qwen4-35B-A3B: Apache 2.0).
