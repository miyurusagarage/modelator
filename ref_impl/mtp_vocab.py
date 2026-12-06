"""From mtp_ref.py's saved MTP residuals: draft-1 agreement when the MTP drafts over the first N token ids only.

usage: python -I mtp_vocab.py mtp_ref.npz
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen4_ref import Model  # noqa: E402

z = np.load(sys.argv[1])
toks, n_prompt, top8, am_c, res_c = z["toks"], int(z["n_prompt"]), z["lg_main_top"], z["am_c"], z["res_c"]
T = len(toks)
am_main = top8[:, 0]
m = Model()
p = "blk.40."
mixed, _ = m.hc_mix(res_c, m.W(p + "nextn.hc_head_norm.weight"), m.W(p + "nextn.hc_head_down.weight"),
                    m.W(p + "nextn.hc_head_up.weight"), False)
lg = mixed @ m.W("output.weight", keep=False).T
assert (lg.argmax(-1) == am_c).mean() > 0.99
rng = np.arange(n_prompt, T - 1)
print(f"answer positions: {len(rng)}; target argmax ids: <32K {np.mean(am_main[rng] < 32768):.3f}, "
      f"<64K {np.mean(am_main[rng] < 65536):.3f}, <100K {np.mean(am_main[rng] < 100000):.3f}, "
      f"<151K {np.mean(am_main[rng] < 151643):.3f}")
for N in (16384, 32768, 65536, 100000, 151643, lg.shape[1]):
    d1 = lg[rng, :N].argmax(-1)
    print(f"draft vocab {N:6d}: draft-1 agreement {np.mean(d1 == am_main[rng]):.3f}")
