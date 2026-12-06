# modelator results

Measured on one PC: RTX 5070 Ti 16 GB + RTX 3070 8 GB, 64 GB RAM, Core i5-13500, Windows 11, CUDA 13.4, driver 617.
Model: Qwen4-35B-A3B, Unsloth UD-IQ4_XS GGUF, with the Q8_0 n-gram embedding table. Dates: 2026-12-05 and 12-06.

Method: single stream, greedy, thinking off, measured from the client over the OpenAI-compatible API by
`bench/bench.py` (3 runs after a warm-up, medians), at a 32K context. The tests:
- `prose`: 512 tokens of a 700-word essay (the realistic generation number);
- `counting` (bench test `decode`): counting 1..400, very predictable, flatters drafting;
- `code`, `edit`: new code, and a 110-line file returned in full with one change;
- `prompt NK`: prompt reading speed, prompt tokens / time to first token (bench tests `pNk`).

Speeds measured in different sessions differ by a few percent on this machine, so each table below was measured in one
session; compare within a table.

## Summary

Engines compared in one session (2026-12-05, afternoon), tokens per second:

| Engine | prose | counting | prompt 1.2K | prompt 2K | prompt 4K | prompt 16K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **modelator, MTP drafting** (1 draft a step) | **209** | 248 | 2,622 | 2,980 | 2,661 | 2,413 |
| modelator, MTP drafting, 2 drafts a step | 198 | **269** | | | | |
| modelator, no drafting | 171 | 170 | **2,836** | 3,082 | 2,733 | 2,410 |
| Strata, best setting (preset `qwen4-fast`, MTP on) | 159 | 205 | 1,918 | 2,273 | 2,719 | 4,556 |
| llama.cpp b13002 (`-ngl 99 -fa on`) | 108 | 111 | 2,821 | **3,441** | **4,400** | **4,917** |

modelator's drafting modes compared in a later session (2026-12-05, evening; the machine ran ~4% slower than in the
table above), tokens per second:

| Drafting mode | prose | counting | code | edit |
| --- | ---: | ---: | ---: | ---: |
| 1 draft a step (`draft1`) | 200.6 | 241.4 | 233.3 | 232.2 |
| **up to 2 drafts by confidence (`confidence`, the default)** | 204.7 | **264.3** | **244.3** | **254.1** |

- **Generation:** modelator is the fastest engine here: 209 tok/s on prose with drafting, 31% ahead of Strata's best
  (159, also drafting with the MTP head) and nearly twice llama.cpp (108). The default `confidence` mode adds 5-9% on
  code, edits and counting over 1 draft a step, and is the same on prose. Every drafting mode gives exactly the text of
  plain greedy decoding.
- **Prompt reading:** level with llama.cpp at ~1K tokens, then behind it (2.7K vs 4.4K tok/s at 4K, 2.4K vs 4.9K at
  16K). Ahead of Strata up to 2K, level at 4K, behind at 16K.
- **Long contexts:** 64K fits with the defaults; about 100K fits with the int8 attention cache, fp16 pooled index keys
  and 512-token prompt chunks (see [Long contexts](#long-contexts)).
- **For scale, not run here:** the Basalt engine's community results ([github.com/jesdga95/basalt](https://github.com/jesdga95/basalt),
  checked 2026-12-05) list 231-265 tok/s prose on a single RTX 5070 Ti with its DFlash2 block drafter and NVFP4
  experts, on its own prose text and harness.

## Setup

How each engine ran:
- **modelator:** `modelator-ui.bat` or `start-modelator.bat` (API on port 8092), the settings in the tables.
- **Strata:** its own server on port 8090. The best setting was the preset `qwen4-fast`: Strata's split engine on the
  Unsloth GGUF, automatic layer split, `--set pipeline-windows=2`, MTP on.
- **llama.cpp:** `llama-server` b13002 on port 8091 with the same GGUF and the Q8_0 n-gram table (`--ple`), kept on the
  CPU with `-ot per_layer_token_embd=CPU`.

Memory as loaded at 32K context:
- **modelator:** 5070 Ti 15.3 of 16 GB, 3070 5.7 of 8 GB, RAM ~23 GB (the 21.8 GB n-gram table plus embeddings). With
  the MTP head loaded (the default) the routed experts of layers 25-39 are on the 3070 (weights 12.7 GiB on the 5070 Ti,
  6.1 GiB on the 3070); without it, layers 27-39. The 3070 keeps ~2.5 GB unused: moving more layers there makes
  generation slower.
- **Strata, best setting:** 5070 Ti ~13.8 GB, 3070 ~7.4 GB, RAM ~20 GB (8.7 GB of pinned expert arena plus the 10.7 GB
  IQ4_NL n-gram table, which its split engine requires); 19% of the experts stay in RAM and its CPU pool computes them.

Other Strata configurations tried:

| Strata configuration | prose | counting | prompt 4K | prompt 16K |
| --- | ---: | ---: | ---: | ---: |
| version 0.2.27 default `--gpu 0,1`, its own Balanced pack (ran on the 3070 only) | | 9.4 | 65 | |
| Balanced pack on the 5070 Ti | | 26.3 | 252 | 250 |
| split engine on the Unsloth GGUF, automatic split, MTP on | 137 | 199 | 2,667 | 4,396 |
| the same, MTP off | 114 | 117 | 2,937 | |

Strata's own packs run on a single-GPU engine (`strata-q4-lite.exe`); asked for both cards it used the first card in its
order, the 3070. Two-card splitting exists only in its general engine on the Unsloth GGUF. `--split-engine on`,
`--draft-vocab en` and `STRATA_SM120_PERF=1` gave the same numbers as the preset, within noise.

Where modelator's prompt-reading time goes, per 1,024-token chunk at 18K tokens (411 ms): waiting for the 3070's MoE
layers 22%, DeltaNet 19%, attention 17%, local MoE 11%, QSA block selection 9%, hyper-connections 9%.

## Correctness

- **Against the NumPy reference** (`ref_impl/qwen4_ref.py`, fp32, the whole model), 249-token sequence: mean KL 0.146
  (decode path), 0.158 (prompt-reading path on tensor cores; 0.137 with the earlier dp4a path, identical for any chunk
  size). On the same positions with top-20 support: llama.cpp 0.106, modelator 0.122. Top-1 agreement 210/249
  (modelator) vs 206/249 (llama.cpp).
- **Batched vs decode kernels** (`--selftest`): ~1e-7 relative for the weight GEMMs, up to 8e-4 for the QKV GEMM and
  5e-3 for the MoE update, whose int8-quantized intermediates are rounded differently in the two paths.
- **2,000-token prompt:** the same top-4 as llama.cpp, KL 0.0007 (token by token) / 0.0036 (chunked).
- **Long context against llama.cpp** (64 teacher-forced positions after the prompt, top-20 KL / top-1 agreement): 3.2K
  0.0185 / 59 of 64; 8K 0.0134 / 57; 18K 0.0198 / 61. With QSA switched off at 18K: 0.0335 / 59, so the sparse
  selection is what matches the model. Prompt of 2K, then generating across the 2,051-token threshold: 0.0173 / 62.
- **Tokenization and chat template:** identical to llama.cpp's on the test prompts.
- These KL figures were measured before the drafting work (which added explicit rounding in the dot products and
  index-ordered QSA selection); those changes alter results at the last-bit level and were not re-measured. The
  self-test gives the same numbers as before, and the trunk's next token agrees with the NumPy reference 95-96% before
  and after. The 2026-12-06 figures in [Long contexts](#long-contexts) are from the current code.

## MTP drafting

How it works: the model's own MTP head (`blk.40`: one attention + MoE layer, Q5_K) drafts the next token from the
trunk's final hidden state. A verify pass then runs the pending token and the drafts through the trunk at once (each
weight read once for all of them), keeps the drafts that match the trunk's own greedy picks, and adds the trunk's next
token. DeltaNet state is committed only for the accepted tokens (no state copies), the MTP head writes its cache for the
accepted positions, and the next drafts are made, all in one CUDA graph per pass length on each card.

- **Speed** (summary table): 1 draft a step 209 / 248 tok/s (prose / counting), 2 drafts 198 / 269. 3 drafts were
  slower than 1 or 2 in a CLI test (195 vs 212-225). Drafts kept with 1 draft (CLI, 512 tokens of a chat answer):
  English essay 67%, Chinese essay 67%, Python code 93%.
- **Coding** (CLI, 512 tokens), tok/s with the share of drafts kept:

  | Task | no drafting | 1 draft a step | 2 drafts | 3 drafts |
  | --- | ---: | ---: | ---: | ---: |
  | write new code (an LRU cache class + pytest tests) | 170 | 245 (93%) | **256** (76%) | 237 (59%) |
  | edit: a 110-line script back in full with a change | 162 | 233 (100%) | **258** (84%) | 240 (64%) |

  Code is where drafting pays most (+50% at 2 drafts vs +23% on prose); 2 drafts a step beat 1 on code but not on prose.
- **Draft vocabulary:** the drafts score only the first 151,643 token ids (the verify pass always uses all 248,320).
  The same drafts are kept as with the full head on English, Chinese and code, and it is 2-3% faster (English 209 -> 213,
  Chinese 209 -> 214, code 239 -> 244 tok/s). 100,000 ids was 1-2% faster still on English and code but dropped Chinese
  from 67% to 47% drafts kept.
- **Exactness:** a verify pass of N tokens gives bit-identical logits to N single steps (`--spec-test`, `--vcmp`), so
  drafting never changes the output at a given GPU split. Server check: multi-turn with prefix reuse, streaming and a
  max_tokens cut mid-burst gave byte-identical replies to plain decoding. Two changes made that hold: the quantized dot
  products round explicitly (`__fmaf_rn` / `__fmul_rn`), because the compiler fused multiply-adds differently in the
  1-token and N-token kernels; and the QSA top-512 selection lists blocks in index order (atomics had made the order,
  and so the attention sum's rounding, differ from run to run past 2,051 tokens).
- **Against the NumPy reference** (`ref_impl/mtp_ref.py`, 378 tokens, the MTP cache written three ways: prompt reading,
  single steps, verify passes): first draft equal to the reference's 96-97% where the reference applies, chained second
  draft 87-89% (`--mtp-check server/test_data/mtp_ref_ids.txt`; the Tests page runs it).
- **Costs:** loading the head moves two layers' experts to the 3070, so plain decoding does 168 tok/s instead of 171 and
  prompt reading is 1-6% slower (2,661 / 3,006 / 2,674 / 2,416 tok/s at 1.2K / 2K / 4K / 18K); writing the MTP cache
  for every prompt token costs about 1% more. The server sends the first token before the first verify pass (time to
  first token 64 ms, as without drafting). Because the head changes the split, a reply made with the head loaded can
  differ after a near-tie from one made without it; at a given split every drafting mode gives the same text.

## Confidence-based draft length, expert dedup, hot experts

- **Confidence-based draft length** (`p_draft`, `p_verify`): draft j+1 is computed only while the drafts' chain
  confidence (the product of their probabilities) is at least `p_draft`, and checked only while it is at least
  `p_verify`. Up to 2 drafts at 0.7 / 0.4 gives one setting close to the best fixed draft count on every workload
  (second summary table): +5-9% over 1 draft on code, edits and counting, the same on prose through the server (-2% on
  English and -3% on Chinese in CLI runs). It does not beat the best fixed count: a draft row costs an estimated
  ~0.7 ms (its 151,643-row LM head alone reads 255 MB), so a second draft pays only when it is very likely kept, which
  is rare in prose. Skipping the unneeded draft rows inside the CUDA graph (conditional nodes) looked worth ~4%
  (196 vs 189 tok/s, in short single runs that include graph capture).
- CLI, 512 tokens of four chat answers, tok/s:

  | Drafting | English | Chinese | code | edit |
  | --- | ---: | ---: | ---: | ---: |
  | 1 draft a step | **210.8** | **210.5** | 240.0 | 235.9 |
  | 2 drafts a step | 187.5 | | 251.9 | 254.5 |
  | up to 2 drafts, confidence 0.7 / 0.4 | 206.6 | 203.5 | **256.4** | **255.4** |
  | up to 3 drafts, best thresholds of a sweep | 208.0 | 203.7 | 249.1 | 252.7 |

- **Expert dedup** (`dedup`): reading each expert once per verify pass for all its tokens is ~2% slower everywhere
  (`dedup` 1: plain 160 vs 163, 1 draft 207 vs 211); deduplicating only the verify passes' gate/up (`dedup` 2) is
  within +-1.3%. Likely reason (not measured): the 5070 Ti's L2 cache already serves most repeated expert reads within a
  pass, and the dedup kernels add work of their own.
- **Hot experts** (copies of the most used experts of the 3070's layers on the 5070 Ti): no gain. Routing on those
  layers is nearly flat (168 effective experts of 256 per layer; the top 32 take 39% of the uses, from
  `bench/hot/make_hot.py` over 5 prompts, 4.5K tokens), and there is little room: with every buffer allocated the
  5070 Ti has 153 MiB free at the default split. With one more layer moved to the 3070, 227 hot copies fit (13-19 per
  layer, ~12% of the 3070's expert uses): 207.7 vs 205.4 tok/s at the same split without them, but the default split
  without dedup does 210.8. Expert caches pay on a single card whose alternative is system RAM; here the alternative is
  the 3070.
- **Checks**, all passed: spec tests (verify == steps bit for bit, drafting == greedy) with 1-3 drafts, confidence on
  (with and without conditional nodes), dedup 1 and 2, hot experts, at 2K and 3.2K prompts; `--vcmp` every intermediate
  identical; `--mtp-check` 0 differing logits; `--moe-test`: a 4-token pass equals four 1-token passes bit for bit, dedup
  gate/up output byte-identical to the per-token kernel, hot + cold split vs no split rel. err 5e-8. Confidence-based
  length and dedup 2 leave the output unchanged; dedup 1 and hot experts change the summation grouping, so the bits.

## Long contexts

Options `kv8` (int8 attention cache), `pool16` (fp16 pooled index keys) and `prefill_chunk`, 2026-12-06.

- **Memory per token on the main GPU:** 27.8 KB with the defaults (fp16 attention cache 20 KB, indexer keys 2.5 KB,
  pooled keys 1.25 KB, prompt-chunk scores 1 KB, MTP head cache 2.4 KB); 16.0 KB with the int8 cache (q8_0-style:
  int8 values, an fp16 scale per 32), fp16 pooled keys and 512-token prompt chunks.
- **What fits:** 64K with the defaults (layers 0-23 on the main GPU): a 64,512-token prompt read at 1,929 tok/s, then
  213 tok/s with drafting. About 96K tokens (`ctx` 102,400) with `kv8`, `pool16` and 512-token chunks, MTP head loaded:
  prompt 1,710 tok/s; generating 144 tok/s without drafting, 209 with drafting (repeated text, so more drafts kept than
  on real text). Without the MTP head and with 1,024-token chunks: prompt 2,036 tok/s, generating 146 tok/s.
- **Exactness with them on:** verify passes equal single steps bit for bit (spec tests at 120, 2,000 and 3,200 tokens,
  1 and 2 drafts, 512-token chunks; `--vcmp` every intermediate identical; MTP check 0 differing logits). With every
  option off, the output is identical to the build without them.
- **Accuracy against llama.cpp** (64 teacher-forced positions, top-20 KL / top-1 agreement), fp16 vs int8 cache + fp16
  pool: 3.2K 0.0170 / 61 vs 0.0198 / 61; 8K 0.0111 / 61 vs 0.0155 / 58; 18K 0.0144 / 61 vs 0.0158 / 60 (int8 cache
  alone 0.0177 / 59, fp16 pool alone 0.0207 / 61). Next token vs the NumPy reference on the MTP text: 95.8 / 95.2 /
  95.9% (fp16) vs 95.2 / 93.7 / 95.6% (int8).
- **Speed cost at short contexts**, up to 2 drafts, same split: 208.6 tok/s fp16 vs 199.9 int8 (the int8 cache changes
  the text slightly, so the drafts kept differ: 63% vs 56%); 206.3 with the split chosen for int8 (one more layer on
  the main GPU). Prompt reading at 18K: 2,408 vs 2,416 tok/s, the same.

## How modelator uses the two GPUs

All dense weights (attention, DeltaNet, hyper-connections, shared experts, LM head, MTP head) and the routed experts of
layers 0-24 live on the 5070 Ti; the routed experts of layers 25-39 on the 3070 (0-26 / 27-39 without the MTP head; the
split is computed from free memory). Per token, each 3070 layer gets the quantized activation and routing through pinned
host memory with device-side flags (no host round trip); both cards run CUDA graphs. The 21.8 GB n-gram embedding table
and the token embeddings are loaded into RAM (random reads from a memory-mapped file cost 1-2 ms per token).

## Limits

Greedy decoding only (sampling options are ignored), one request at a time, text only, tested with the Unsloth
UD-IQ4_XS weights only, ~20-30 s to load. Multi-turn chats reuse the cached prefix when the new prompt extends the
previous one (checked: same reply as from scratch).

## History

- The Strata Balanced pack and its n-gram table (44 GB, used only by Strata's slower single-GPU path) were deleted
  after these runs; those rows cannot be rerun without downloading them again.
- The default drafting mode was 1 draft a step until 2026-12-05 evening, then `confidence`.
