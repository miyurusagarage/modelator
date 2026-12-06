# Third-party notices

## ggml / llama.cpp

Parts of modelator follow code from ggml (llama.cpp): the GGUF quantization block layouts and value tables, and a
few small helpers ported from it:

- `src/quant.cuh`: `ld_b2` / `ld_b4`, `scale_min_k4` and `nib_table16` (ggml's `get_int_b2` / `get_int_b4`,
  `get_scale_min_k4` and `get_int_from_table_16`, in `ggml/src/ggml-cuda/vecdotq.cuh` and `ggml/src/ggml-quants.c`);
  the IQ4_NL value table (`kvalues_iq4nl`, `ggml/src/ggml-common.h`).
- `src/engine.cu`: the host dequantization of Q4_K, Q5_K and IQ4_NL at load time (`dequantize_row_q4_K`,
  `dequantize_row_q5_K`, `dequantize_row_iq4_nl`).
- `ref_impl/qwen4_ref.py` and `ref_impl/mtp_ref.py` reimplement in NumPy the computation graph of llama.cpp's
  `qwen4exp` model (`src/models/qwen4exp.cpp`); no code is copied. They read GGUF files with llama.cpp's `gguf`
  Python package.

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Python packages (installed separately, not included)

- `tokenizers` (Hugging Face): Apache License 2.0
- `jinja2`: BSD 3-Clause License
- optional, for `ref_impl/` and `bench/`: `numpy` (BSD 3-Clause), `gguf` (MIT, from llama.cpp), `requests` (Apache 2.0)

## Model weights

The model files are not part of this repository. Qwen4-35B-A3B and its GGUF conversions are distributed under their
own licenses; check them before use.
