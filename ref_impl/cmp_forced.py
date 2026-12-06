"""Accuracy against llama.cpp on teacher-forced positions: top-20 KL and top-1 agreement.

llama_forced.json: a list with one entry per position, {"ids": [top-20 token ids], "lp": [their log-probs]}, from
llama-server's /completion with n_probs 20 on each prefix (the request vs_llama.py makes; no script here writes the file);
logits.bin: modelator's logits for the same positions (modelator.exe --chunk-upto N --logits-out logits.bin).
python cmp_forced.py llama_forced.json logits.bin LABEL
"""
import json, sys
import numpy as np
L = json.load(open(sys.argv[1]))
lg = np.fromfile(sys.argv[2], np.float32).reshape(-1, 248320)
assert len(lg) == len(L), (len(lg), len(L))
kls, agree = [], 0
for i, d in enumerate(L):
    ids = d["ids"]; pl = np.exp(np.array(d["lp"])); pl /= pl.sum()
    x = lg[i]; p = np.exp(x - x.max()); p /= p.sum(); pe = p[ids]; pe /= pe.sum()
    kls.append(float(np.sum(pl * (np.log(pl + 1e-12) - np.log(pe + 1e-12)))))
    agree += int(np.argmax(x)) == ids[0]
print(f"{sys.argv[3]:16s} positions {len(L)}  mean KL(llama||eng) top-20 {np.mean(kls):.4f}  median {np.median(kls):.4f}  top1 agree {agree}/{len(L)}")
