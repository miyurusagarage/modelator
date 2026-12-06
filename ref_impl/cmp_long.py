"""Compare modelator runs on long prompts with llama.cpp (llama_long.json from llama_oracle.py; LLAMA_LONG=path).
python cmp_long.py N final.bin gen.txt [label]"""
import json, os, sys
import numpy as np

n, final_f, gen_f = int(sys.argv[1]), sys.argv[2], sys.argv[3]
label = sys.argv[4] if len(sys.argv) > 4 else ""
o = json.load(open(os.environ.get("LLAMA_LONG", "llama_long.json")))[str(n)]
lg = np.fromfile(final_f, np.float32)[8192:]
p = np.exp(lg - lg.max()); p /= p.sum()
ids = o["top_ids"]
pl = np.exp(np.array(o["top_lp"])); pl /= pl.sum()
pe = p[ids]; pe /= pe.sum()
kl = float(np.sum(pl * (np.log(pl + 1e-12) - np.log(pe + 1e-12))))
gen = [int(x) for x in open(gen_f).read().split("ids:")[1].split()]
ref = o["gen"]
same = next((i for i, (a, b) in enumerate(zip(gen, ref)) if a != b), min(len(gen), len(ref)))
print(f"{label:22s} n={n}: top1 eng {int(np.argmax(lg))} llama {ids[0]}  KL(llama||eng) top-20 {kl:.4f}  "
      f"greedy identical for {same}/{len(ref)} tokens")
