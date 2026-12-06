"""Compare next-token distributions: NumPy reference vs modelator vs llama.cpp (server /completion n_probs).
python vs_llama.py ref.npz eng_logits.bin URL"""
import sys, json
import numpy as np
import requests

ref = np.load(sys.argv[1])
toks = [int(x) for x in ref["tokens"]]
lr = ref["logits"]
V = lr.shape[1]
le = np.fromfile(sys.argv[2], np.float32).reshape(-1, V)[: len(toks)]
url = sys.argv[3]


def sm(x):
    p = np.exp(x - x.max()); return p / p.sum()


def kl(p, q):  # on a shared support of top tokens
    return float(np.sum(p * (np.log(p + 1e-12) - np.log(q + 1e-12))))


tot = {"eng": [], "llama": []}
for t in range(len(toks)):
    r = requests.post(url + "/completion", json={"prompt": toks[: t + 1], "n_predict": 1, "n_probs": 20, "temperature": 0,
                                               "cache_prompt": False, "samplers": ["top_k"], "top_k": 1}).json()
    top = r["completion_probabilities"][0]["top_logprobs"]
    ids = [x["id"] for x in top]
    pl = np.exp(np.array([x["logprob"] for x in top]))
    pr = sm(lr[t])[ids]
    pe = sm(le[t])[ids]
    # renormalise on the shared top-20 support
    pl_, pr_, pe_ = pl / pl.sum(), pr / pr.sum(), pe / pe.sum()
    k_e, k_l = kl(pr_, pe_), kl(pr_, pl_)
    tot["eng"].append(k_e); tot["llama"].append(k_l)
    print(f"t={t:2d} top: ref {int(np.argmax(lr[t])):6d} eng {int(np.argmax(le[t])):6d} llama {ids[0]:6d}   "
          f"KL(ref||eng) {k_e:.4f}  KL(ref||llama) {k_l:.4f}  KL(llama||eng) {kl(pl_, pe_):.4f}")
print("mean KL ref||eng", np.mean(tot["eng"]), " ref||llama", np.mean(tot["llama"]))
