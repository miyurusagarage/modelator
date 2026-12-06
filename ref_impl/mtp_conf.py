"""How well the MTP head's confidence predicts whether its first draft is right (from mtp_ref.py's saved residuals).

For each answer position: p = the draft's softmax probability over the draft vocabulary (first 151,643 ids), hit =
draft == the trunk's greedy token. Prints hit rate and share of positions per confidence bucket, and for thresholds t
the share of drafts kept (p >= t) and their hit rate.

usage: python -I mtp_conf.py mtp_ref.npz   (saved by mtp_ref.py --out mtp_ref.npz)
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen4_ref import Model  # noqa: E402

z = np.load(sys.argv[1])
toks, n_prompt, top8, res_c = z["toks"], int(z["n_prompt"]), z["lg_main_top"], z["res_c"]
T = len(toks)
m = Model()
p = "blk.40."
mixed, _ = m.hc_mix(res_c, m.W(p + "nextn.hc_head_norm.weight"), m.W(p + "nextn.hc_head_down.weight"),
                    m.W(p + "nextn.hc_head_up.weight"), False)
rng = np.arange(n_prompt, T - 1)
lg = (mixed[rng] @ m.W("output.weight", keep=False).T)[:, :151643].astype(np.float64)
lg -= lg.max(-1, keepdims=True)
pr = np.exp(lg)
pr /= pr.sum(-1, keepdims=True)
d1 = pr.argmax(-1)
conf = pr.max(-1)
hit = d1 == top8[rng, 0]
print(f"answer positions {len(rng)}, draft-1 hit rate {hit.mean():.3f}")
edges = [0, 0.3, 0.5, 0.7, 0.9, 1.01]
for lo, hi in zip(edges[:-1], edges[1:]):
    s = (conf >= lo) & (conf < hi)
    if s.any():
        print(f"confidence {lo:.1f}-{min(hi, 1):.1f}: {s.mean():.3f} of drafts, hit rate {hit[s].mean():.3f}")
for t in (0.3, 0.5, 0.6, 0.7, 0.8, 0.9):
    s = conf >= t
    print(f"threshold {t:.1f}: keep {s.mean():.3f} of drafts, their hit rate {hit[s].mean():.3f}; "
          f"dropped drafts' hit rate {hit[~s].mean() if (~s).any() else float('nan'):.3f}")
