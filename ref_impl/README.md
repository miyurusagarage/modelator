# ref_impl: reference implementation and comparison scripts

These scripts check modelator against an independent implementation. None of them are needed to run the engine.
They read the model files named in `modelator.json` (or `MODELATOR_MODEL` / `MODELATOR_NGRAM`), run on the CPU,
and need `pip install -r requirements-dev.txt` (numpy, gguf, requests).

## The references

| Script | What it is |
|---|---|
| `qwen4_ref.py` | NumPy fp32 forward pass of the whole model (llama.cpp's `qwen4exp` graph), dense attention. The correctness oracle: logits for every position, plus intermediate tensors for layer-by-layer comparison. Slow (minutes for a few hundred tokens). |
| `mtp_ref.py` | NumPy reference of the MTP draft head (`blk.40`) on a fixed conversation; saves its results with `--out mtp_ref.npz`. |

## Comparing modelator with them

| Script | Input from modelator | Compares |
|---|---|---|
| `compare.py ref.npz logits.bin [layers.bin POS]` | `modelator.exe --logits-out logits.bin` (and `--dump-layers POS layers.bin`) | logits per position (KL, top-1) and the residual after every layer |
| `debug_layer.py LAYER POS taps.bin TOKENS` | `--dump-layers POS ... --debug-layer LAYER taps.bin` | one layer's intermediate values |
| `check_moe.py LAYER taps.bin` | `--debug-layer LAYER taps.bin` | the MoE block recomputed in NumPy from the engine's own inputs |
| `mtp_export.py mtp_ref.npz OUT.txt` | — | writes `mtp_ref.py`'s results as the token file for `modelator.exe --mtp-check` (shipped as `server/test_data/mtp_ref_ids.txt`) |
| `mtp_conf.py mtp_ref.npz` | — | how well the draft head's confidence predicts a correct draft (chose the confidence thresholds) |
| `mtp_vocab.py mtp_ref.npz` | — | draft agreement when drafts score only the first N token ids (chose `draft_vocab`) |

## Comparing with llama.cpp (needs a running `llama-server` with the same GGUF)

| Script | Compares |
|---|---|
| `llama_oracle.py URL out.json` | collects llama.cpp's rendered chat prompts, token ids and a long greedy continuation (checks tokenization and the chat template) |
| `vs_llama.py ref.npz logits.bin URL` | next-token distributions of the NumPy reference, modelator and llama.cpp |
| `cmp_forced.py llama_forced.json logits.bin LABEL` | top-20 KL and top-1 agreement on teacher-forced positions after a long prompt (`modelator.exe --chunk-upto N --logits-out`) |
| `cmp_long.py N final.bin gen.txt` | a long-prompt run (`--dump-final`, `--gen`) against `llama_long.json` |

Results of these comparisons are in [../docs/RESULTS.md](../docs/RESULTS.md#correctness).
