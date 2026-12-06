"""NumPy reference of the Qwen4 MTP draft head (blk.40) and a go/no-go measurement of draft acceptance.

The MTP entry at position p pairs the target's final hc residual of position p-1 (zeros at p = 0) with the token at p:
  res_s = eh_proj([enorm(emb(t_p)) ; hnorm(h_{p-1})_s])  for each of the 4 hc streams
  one full-attention QSA layer (dense here) + MoE, hc-combined like the trunk layers
  logits = output( hc_head_mix(res) )                    -> predicts t_{p+1}
A chained draft step at position p+1 takes the drafted token and this MTP's own output residual as its h.
(llama.cpp b13002 src/models/qwen4exp.cpp graph_mtp, common/speculative.cpp draft-mtp.)

Prints: draft-1 agreement with the target's argmax at the same position, chained draft-2 agreement given draft 1
hit, and the mean union size of the routed experts over 2/3/4 consecutive tokens.

usage: python -I mtp_ref.py [--out mtp_ref.npz]
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen4_ref import Model, rms_norm, dequantize  # noqa: E402

from qwen4_ref import _cfg, _v  # noqa: E402
TOK_DIR = _cfg.abspath(_v["tokenizer"])  # modelator.json

QUESTION = "Why is the sky blue during the day but red and orange at sunset? Explain it simply."
ANSWER = (
    "The color of the sky comes from the way sunlight interacts with the air.\n\n"
    "**Sunlight is a mix of colors.** White sunlight contains every color of the rainbow, and each color is a "
    "light wave with a different wavelength. Blue and violet light have short wavelengths, while red and orange "
    "light have longer ones.\n\n"
    "**Air scatters short wavelengths much more.** When sunlight enters the atmosphere, it bumps into nitrogen and "
    "oxygen molecules that are far smaller than the wavelength of light. These tiny molecules scatter light in all "
    "directions, a process called Rayleigh scattering. The strength of this scattering depends strongly on "
    "wavelength: blue light is scattered about five to ten times more than red light.\n\n"
    "**Why the daytime sky looks blue.** Because blue light is scattered so much, it reaches your eyes from every "
    "part of the sky, not just from the direction of the Sun. Violet light is scattered even more, but the Sun "
    "emits less of it, some of it is absorbed high in the atmosphere, and our eyes are less sensitive to it. The "
    "result is the familiar blue color.\n\n"
    "**Why sunsets are red and orange.** At sunrise and sunset, the Sun is low on the horizon, so its light has to "
    "travel through much more air before it reaches you. Along that long path, most of the blue light is scattered "
    "out of the beam. What remains is mostly the longer red, orange, and yellow wavelengths, which is why the Sun "
    "and the clouds around it glow in warm colors.\n\n"
    "In short, the sky is blue because air scatters blue light the most, and sunsets are red because the blue light "
    "has been scattered away before the sunlight reaches your eyes."
)


def prompt_tokens():
    from tokenizers import Tokenizer
    import jinja2
    tok = Tokenizer.from_file(os.path.join(TOK_DIR, "tokenizer.json"))
    env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
    env.filters["tojson"] = lambda v, **k: json.dumps(v, ensure_ascii=False)
    src = open(os.path.join(TOK_DIR, "chat_template.jinja"), encoding="utf-8").read()
    src = src.replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "")
    text = env.from_string(src).render(messages=[{"role": "user", "content": QUESTION}], add_generation_prompt=True,
                                       enable_thinking=False)
    p = tok.encode(text, add_special_tokens=False).ids
    a = tok.encode(ANSWER, add_special_tokens=False).ids
    return p, a, tok


def qkv_rows(m, il, x, pos):
    p = f"blk.{il}."
    T = x.shape[0]
    qg = (x @ m.W(p + "attn_q.weight").T).reshape(T, 16, 512)
    q, gate = qg[:, :, :256], qg[:, :, 256:]
    q = rms_norm(q, m.eps) * m.W(p + "attn_q_norm.weight")
    k = rms_norm((x @ m.W(p + "attn_k.weight").T).reshape(T, 2, 256), m.eps) * m.W(p + "attn_k_norm.weight")
    v = (x @ m.W(p + "attn_v.weight").T).reshape(T, 2, 256)
    return m.rope(q, pos), gate, m.rope(k, pos), v


def attend(q, gate, K, V):
    """one query row (16, 256) over keys K, V (S, 2, 256) -> (4096,)"""
    kvh = np.arange(16) // 8
    sc = np.einsum("hd,shd->hs", q, K[:, kvh]) / 16.0
    sc = sc - sc.max(-1, keepdims=True)
    pr = np.exp(sc)
    pr /= pr.sum(-1, keepdims=True)
    o = np.einsum("hs,shd->hd", pr, V[:, kvh])
    return (o * (1.0 / (1.0 + np.exp(-gate)))).reshape(4096)


class MTP:
    def __init__(self, m):
        self.m = m
        p = "blk.40."
        W = m.W
        self.enorm = W(p + "nextn.enorm.weight")
        self.hnorm = W(p + "nextn.hnorm.weight").reshape(4, 2048)
        self.eh = W(p + "nextn.eh_proj.weight")  # (2048, 4096)
        te = m.t["token_embd.weight"]
        self.emb = lambda toks: dequantize(te.data[np.asarray(toks)], te.tensor_type).astype(np.float32).reshape(len(toks), 2048)

    def pre(self, toks, h):
        m = self.m
        T = len(toks)
        en = rms_norm(self.emb(toks), m.eps) * self.enorm
        hn = rms_norm(h.reshape(T, 4, 2048), m.eps) * self.hnorm
        x = np.concatenate([np.repeat(en[:, None, :], 4, 1), hn], -1)
        return x @ self.eh.T  # (T, 4, 2048)

    def post(self, res, att_out, inj):
        """after attention: combine, MoE, head -> (logits, res)"""
        m = self.m
        p = "blk.40."
        W = m.W
        res = m.hc_combine(res, att_out, inj)
        mixed, inj = m.hc_mix(res, W(p + "hc_ffn_norm.weight"), W(p + "hc_ffn_down_inject.weight"), W(p + "hc_ffn_up.weight"), True)
        res = m.hc_combine(res, m.moe(40, mixed, None), inj)
        mixed, _ = m.hc_mix(res, W(p + "nextn.hc_head_norm.weight"), W(p + "nextn.hc_head_down.weight"),
                            W(p + "nextn.hc_head_up.weight"), False)
        return mixed @ m.W("output.weight").T, res

    def mix_attn(self, res):
        m = self.m
        p = "blk.40."
        W = m.W
        return m.hc_mix(res, W(p + "hc_attn_norm.weight"), W(p + "hc_attn_down_inject.weight"), W(p + "hc_attn_up.weight"), True)

    def catchup(self, toks, h_prev):
        """rows p = 0..T-1 at positions p: (h_prev[p], toks[p]); dense causal attention. Returns logits, res, K, V"""
        m = self.m
        T = len(toks)
        pos = np.arange(T)
        res = self.pre(toks, h_prev)
        mixed, inj = self.mix_attn(res)
        q, g, K, V = qkv_rows(m, 40, mixed, pos)
        out = np.stack([attend(q[t], g[t], K[:t + 1], V[:t + 1]) for t in range(T)])
        out = out @ m.W("blk.40.attn_output.weight").T
        lg, res = self.post(res, out, inj)
        return lg, res, K, V

    def chained(self, toks, h, K, V):
        """row r at position r+1: (h[r], toks[r]) attending over catch-up keys 0..r and its own key"""
        m = self.m
        T = len(toks)
        pos = np.arange(T) + 1
        res = self.pre(toks, h)
        mixed, inj = self.mix_attn(res)
        q, g, k, v = qkv_rows(m, 40, mixed, pos)
        out = np.stack([attend(q[r], g[r], np.concatenate([K[:r + 1], k[r:r + 1]]), np.concatenate([V[:r + 1], v[r:r + 1]]))
                        for r in range(T)])
        out = out @ m.W("blk.40.attn_output.weight").T
        return self.post(res, out, inj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ptoks, atoks, tok = prompt_tokens()
    toks = ptoks + atoks
    T = len(toks)
    print(f"prompt {len(ptoks)} + answer {len(atoks)} = {T} tokens", file=sys.stderr)
    m = Model()
    d = {}
    t0 = time.time()
    lg_main = m.forward(toks, d)
    print(f"trunk forward {time.time() - t0:.0f} s", file=sys.stderr)
    h = d["l39.res"]  # (T, 4, 2048): final hc residual per position
    h_prev = np.concatenate([np.zeros((1, 4, 2048), np.float32), h[:-1]], 0)
    mtp = MTP(m)
    t0 = time.time()
    lg_c, res_c, K, V = mtp.catchup(toks, h_prev)
    am_main = lg_main.argmax(-1)
    am_c = lg_c.argmax(-1)
    # chained: row p at position p+1, token = draft 1, h = MTP residual of row p
    lg_2, _ = mtp.chained(am_c[:-1], res_c[:-1], K, V)
    am_2 = lg_2.argmax(-1)
    print(f"MTP {time.time() - t0:.0f} s", file=sys.stderr)

    nxt = np.asarray(toks[1:] + [-1])
    for name, lo in (("whole sequence", 1), ("answer only", len(ptoks))):
        rng = np.arange(lo, T - 1)
        a1 = am_c[rng] == am_main[rng]
        # chain valid when draft 1 equals the target's argmax and the text continues with it (greedy-like)
        ok = a1 & (am_main[rng] == nxt[rng])
        rr = rng[ok & (rng < T - 2)]
        a2 = am_2[rr] == am_main[rr + 1]
        tgt_ok = am_main[rng] == nxt[rng]
        print(f"{name}: draft-1 agreement {a1.mean():.3f} ({a1.sum()}/{len(rng)}); target argmax == text {tgt_ok.mean():.3f}; "
              f"draft-2 | draft-1 hit {a2.mean():.3f} ({a2.sum()}/{len(rr)})")
    # expert union over consecutive tokens (answer part)
    for n in (1, 2, 3, 4):
        sizes = []
        for il in range(40):
            top = d[f"l{il}.moe_top"]
            for t in range(len(ptoks), T - n + 1, n):
                sizes.append(len(np.unique(top[t:t + n])))
        print(f"routed experts per layer over {n} tokens: mean union {np.mean(sizes):.2f} (of {8 * n})")
    if a.out:
        np.savez_compressed(a.out, toks=np.array(toks), n_prompt=len(ptoks), lg_main_top=np.argsort(-lg_main, -1)[:, :8],
                            am_c=am_c, am_2=am_2, h=h, res_c=res_c)
    for t in range(len(ptoks), min(T - 1, len(ptoks) + 40)):
        print(t, repr(tok.decode([toks[t]])), "main->", repr(tok.decode([int(am_main[t])])), "mtp->",
              repr(tok.decode([int(am_c[t])])), "chain->", repr(tok.decode([int(am_2[t])])) if t < T - 1 else "")


if __name__ == "__main__":
    main()
