"""NumPy reference forward pass for Qwen4-35B-A3B (llama.cpp's qwen4exp graph), CPU only.

Processes a whole token sequence at once (prefill style) and returns logits for every position, plus
optional intermediate tensors for layer-by-layer comparison with the CUDA engine. Dense attention only
(QSA keeps every block when the context is under 2048 tokens, so dense is exact there).

Usage:
  python qwen4_ref.py --tokens 248045,872,198 --dump out.npz
"""
import argparse, sys, os, time
import numpy as np

# GGUF reader: the gguf package (pip install gguf, from llama.cpp), or llama.cpp's gguf-py folder in LLAMA_CPP_GGUF_PY
if os.environ.get("LLAMA_CPP_GGUF_PY"):
    sys.path.insert(0, os.environ["LLAMA_CPP_GGUF_PY"])
from gguf import GGUFReader  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

# model files: the paths in modelator.json (server/settings.py), unless MODELATOR_MODEL / MODELATOR_NGRAM are set
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "server"))
import settings as _cfg  # noqa: E402
_v = _cfg.resolve()
TRUNK = os.environ.get("MODELATOR_MODEL") or _cfg.abspath(_v["model"])
ENGRAM = os.environ.get("MODELATOR_NGRAM") or _cfg.abspath(_v["ngram"])


def rms_norm(x, eps):
    x = x.astype(np.float32)
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))


class Model:
    def __init__(self, trunk=TRUNK, engram=ENGRAM):
        self.r = GGUFReader(trunk)
        self.t = {t.name: t for t in self.r.tensors}
        self.kv = {f.name: f for f in self.r.fields.values()}
        self.er = GGUFReader(engram)
        self.ple_t = self.er.tensors[0]
        self.cache = {}
        self.taps = {}
        self.dbg = -1
        g = self.field
        self.n_layer = 40
        self.n_embd = 2048
        self.hc = int(g("qwen4exp.hyper_connection.count"))
        self.eps = float(g("qwen4exp.attention.layer_norm_rms_epsilon"))
        self.recurrent = [bool(x) for x in g("qwen4exp.attention.recurrent_layers")]
        self.ple_layer = int(g("qwen4exp.ple.layers")[0])
        self.ple_mult = [int(x) for x in g("qwen4exp.ple.layer_multipliers")]
        self.ple_off = [int(x) for x in g("qwen4exp.ple.head_offsets")]
        self.ple_voc = [int(x) for x in g("qwen4exp.ple.head_vocab_sizes")]
        self.ple_eos = int(g("qwen4exp.ple.eos_token_id"))
        self.rope_base = float(g("qwen4exp.rope.freq_base"))
        self.n_rot = int(g("qwen4exp.rope.dimension_count"))

    def field(self, name):
        f = self.kv[name]
        if len(f.types) > 1 or (f.types and f.types[0].name == "ARRAY"):
            return [f.parts[i][0] for i in f.data]
        v = f.parts[f.data[0]]
        return v[0] if len(v) == 1 else v

    def W(self, name, keep=True):
        """dequantized float32 weight in numpy order (ne1, ne0) [or (ne2, ne1, ne0)]"""
        if name in self.cache:
            return self.cache[name]
        t = self.t[name]
        a = dequantize(t.data, t.tensor_type).astype(np.float32)
        shape = tuple(int(x) for x in reversed(t.shape.tolist()))
        a = a.reshape(shape)
        if keep:
            self.cache[name] = a
        return a

    def expert(self, name, e):
        """one expert slice of a [ne0, ne1, n_expert] tensor, dequantized: (ne1, ne0)"""
        t = self.t[name]
        raw = t.data[e]  # numpy view (ne1, bytes) for quantized, (ne1, ne0) for float
        a = dequantize(raw, t.tensor_type).astype(np.float32)
        return a.reshape(int(t.shape[1]), int(t.shape[0]))

    # ---------------------------------------------------------------- blocks
    def hc_mix(self, res, w_norm, w_down, w_up, has_inject, tag=None):
        T = res.shape[0]
        xn = rms_norm(res, self.eps) * w_norm.reshape(self.hc, self.n_embd)  # (T, hc, n)
        flat = xn.reshape(T, -1)
        lo = flat @ w_down.T / self.hc
        if tag is not None:
            self.taps[tag + "_lo"] = lo.copy()
        inject = None
        if has_inject:
            n_lo = lo.shape[1] - self.hc
            inject = lo[:, n_lo:]
            lo = lo[:, :n_lo]
        lo = silu(lo)
        gate = (lo @ w_up.T).reshape(T, self.hc, self.n_embd)
        mixed = np.mean(xn * sigmoid(gate), axis=1)
        if tag is not None:
            self.taps[tag + "_mixed"] = mixed.copy()
        return mixed, inject

    def hc_combine(self, res, out, inject):
        w = 2.0 * sigmoid(inject)  # (T, hc)
        return res + out[:, None, :] * w[:, :, None]

    def rope(self, x, pos):
        # x: (T, H, D); neox rotation of the first n_rot dims, theta_i = pos * base^(-2i/n_rot)
        n = self.n_rot
        half = n // 2
        inv = self.rope_base ** (-np.arange(half, dtype=np.float64) * 2.0 / n)
        ang = pos[:, None].astype(np.float64) * inv[None, :]  # (T, half)
        c = np.cos(ang).astype(np.float32)[:, None, :]
        s = np.sin(ang).astype(np.float32)[:, None, :]
        y = x.copy()
        x0 = x[..., :half]
        x1 = x[..., half:n]
        y[..., :half] = x0 * c - x1 * s
        y[..., half:n] = x0 * s + x1 * c
        return y

    def gdn(self, il, x, dump):
        p = f"blk.{il}."
        T = x.shape[0]
        qkvz = x @ self.W(p + "attn_qkv_gate.weight").T
        qkv, z = qkvz[:, :8192], qkvz[:, 8192:]
        ba = x @ self.W(p + "ssm_beta_alpha.weight").T
        if il == self.dbg:
            self.taps["qkvz"] = np.concatenate([qkvz, ba], 1)
        beta = sigmoid(ba[:, :32])
        alpha = ba[:, 32:]
        dt = self.W(p + "ssm_dt.bias")
        a = self.W(p + "ssm_a")
        g = softplus(alpha + dt) * a  # (T, 32)
        cw = self.W(p + "ssm_conv1d.weight")  # (8192, 4)
        seq = np.concatenate([np.zeros((3, 8192), np.float32), qkv], 0)
        conv = np.zeros_like(qkv)
        for k in range(4):
            conv += seq[k:k + T] * cw[:, k][None, :]
        conv = silu(conv)
        q = conv[:, :2048].reshape(T, 16, 128)
        k = conv[:, 2048:4096].reshape(T, 16, 128)
        v = conv[:, 4096:].reshape(T, 32, 128)
        q = q / np.sqrt(np.sum(q * q, -1, keepdims=True) + self.eps)
        k = k / np.sqrt(np.sum(k * k, -1, keepdims=True) + self.eps)
        kidx = np.arange(32) % 16
        S = np.zeros((32, 128, 128), np.float32)  # S[h][i][j], i: key dim, j: value dim
        o = np.zeros((T, 32, 128), np.float32)
        scale = 1.0 / np.sqrt(128.0)
        for t in range(T):
            kt = k[t][kidx]  # (32, 128)
            qt = q[t][kidx]
            S *= np.exp(g[t])[:, None, None]
            kv = np.einsum("hij,hi->hj", S, kt)
            delta = (v[t] - kv) * beta[t][:, None]
            S += kt[:, :, None] * delta[:, None, :]
            o[t] = np.einsum("hij,hi->hj", S, qt) * scale
        if il == self.dbg:
            self.taps["gdn_o"] = o.reshape(T, -1).copy()
        o = rms_norm(o, self.eps) * self.W(p + "ssm_norm.weight")[None, None, :]
        o = o * sigmoid(z.reshape(T, 32, 128))
        out = o.reshape(T, 4096) @ self.W(p + "ssm_out.weight").T
        if dump is not None:
            dump[f"l{il}.gdn_out"] = out
        return out

    def attn(self, il, x, pos, dump):
        p = f"blk.{il}."
        T = x.shape[0]
        qg = (x @ self.W(p + "attn_q.weight").T).reshape(T, 16, 512)
        q, gate = qg[:, :, :256], qg[:, :, 256:]
        q = rms_norm(q, self.eps) * self.W(p + "attn_q_norm.weight")
        k = (x @ self.W(p + "attn_k.weight").T).reshape(T, 2, 256)
        k = rms_norm(k, self.eps) * self.W(p + "attn_k_norm.weight")
        v = (x @ self.W(p + "attn_v.weight").T).reshape(T, 2, 256)
        q = self.rope(q, pos)
        k = self.rope(k, pos)
        kvh = np.arange(16) // 8
        kk = k[:, kvh]  # (T, 16, 256)
        vv = v[:, kvh]
        sc = np.einsum("thd,shd->hts", q, kk) / np.sqrt(256.0)
        mask = np.triu(np.ones((T, T), bool), 1)
        sc = np.where(mask[None], -np.inf, sc)
        sc = sc - sc.max(-1, keepdims=True)
        pr = np.exp(sc)
        pr /= pr.sum(-1, keepdims=True)
        o = np.einsum("hts,shd->thd", pr, vv)
        o = o * sigmoid(gate)
        out = o.reshape(T, 4096) @ self.W(p + "attn_output.weight").T
        if dump is not None:
            dump[f"l{il}.attn_out"] = out
        return out

    def moe(self, il, x, dump):
        p = f"blk.{il}."
        T = x.shape[0]
        logits = x @ self.W(p + "ffn_gate_inp.weight").T  # (T, 256)
        pr = np.exp(logits - logits.max(-1, keepdims=True))
        pr /= pr.sum(-1, keepdims=True)
        top = np.argsort(-pr, axis=-1, kind="stable")[:, :8]
        w = np.take_along_axis(pr, top, -1)
        w = w / np.maximum(w.sum(-1, keepdims=True), 6.103515625e-5)
        y = np.zeros((T, 2048), np.float32)
        for e in np.unique(top):
            rows = np.nonzero(top == e)
            ts = rows[0]
            we = w[rows]
            xe = x[ts]
            g_ = xe @ self.expert(p + "ffn_gate_exps.weight", e).T
            u_ = xe @ self.expert(p + "ffn_up_exps.weight", e).T
            h = silu(g_) * u_
            y[ts] += (h @ self.expert(p + "ffn_down_exps.weight", e).T) * we[:, None]
        hs = silu(x @ self.W(p + "ffn_gate_shexp.weight").T) * (x @ self.W(p + "ffn_up_shexp.weight").T)
        ys = hs @ self.W(p + "ffn_down_shexp.weight").T
        sg = sigmoid(x @ self.W(p + "ffn_gate_inp_shexp.weight").reshape(-1))
        y += ys * sg[:, None]
        if dump is not None:
            dump[f"l{il}.moe_top"] = top
            dump[f"l{il}.moe_w"] = w
            dump[f"l{il}.moe_out"] = y
        return y

    def ple_rows(self, tokens):
        T = len(tokens)
        idx = np.zeros((T, 16), np.int64)
        M = (1 << 64) - 1
        for i in range(T):
            ctx = [int(tokens[i])]
            cut = False
            for s in (1, 2):
                tt = int(tokens[i - s]) if i - s >= 0 else -1
                cut = cut or tt < 0 or tt == self.ple_eos
                ctx.append(self.ple_eos if cut else tt)
            for n in (2, 3):
                mixed = (ctx[0] * self.ple_mult[0]) & M
                for j in range(1, n):
                    mixed ^= (ctx[j] * self.ple_mult[j]) & M
                base = (n - 2) * 8
                for gg in range(8):
                    h = base + gg
                    idx[i, h] = mixed % self.ple_voc[h] + self.ple_off[h]
        return idx

    def ple(self, il, res, tokens, dump):
        p = f"blk.{il}."
        T = res.shape[0]
        idx = self.ple_rows(tokens)
        raw = self.ple_t.data[idx.reshape(-1)]  # (T*16, 136) uint8
        emb = dequantize(raw, self.ple_t.tensor_type).astype(np.float32).reshape(T, 16 * 128)
        key = emb @ self.W(p + "ple_key.weight").T  # (T, 8192)
        value = emb @ self.W(p + "ple_value.weight").T  # (T, 2048)
        key = rms_norm(key.reshape(T, 4, 2048), self.eps) * self.W(p + "ple_norm_key.weight").reshape(4, 2048)
        query = rms_norm(res, self.eps) * self.W(p + "ple_norm_query.weight").reshape(4, 2048)
        s = np.sum(key * query, -1) / np.sqrt(2048.0)
        gate = sigmoid(np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6)))
        gated = value[:, None, :] * gate[:, :, None]
        normed = (rms_norm(gated, self.eps) * self.W(p + "ple_norm_conv.weight").reshape(4, 2048)).reshape(T, 8192)
        cw = self.W(p + "ple_conv1d.weight").reshape(8192, 4)
        pad = np.concatenate([np.zeros((9, 8192), np.float32), normed], 0)
        conv = np.zeros((T, 8192), np.float32)
        for kk in range(4):
            off = (3 - kk) * 3
            conv += pad[9 - off: 9 - off + T] * cw[:, kk][None, :]
        conv = silu(conv).reshape(T, 4, 2048)
        if dump is not None:
            dump["ple_idx"] = idx
            dump["ple_emb"] = emb
        return res + gated + conv

    def forward(self, tokens, dump=None, layers=None):
        tokens = np.asarray(tokens, np.int64)
        T = len(tokens)
        assert T < 2048, "dense reference only"
        pos = np.arange(T)
        te = self.t["token_embd.weight"]
        x = dequantize(te.data[tokens], te.tensor_type).astype(np.float32).reshape(T, 2048)
        res = np.repeat(x[:, None, :], self.hc, axis=1)
        nl = self.n_layer if layers is None else layers
        for il in range(nl):
            t0 = time.time()
            p = f"blk.{il}."
            D = il == self.dbg
            if D:
                self.taps["res_in"] = res.copy()
            if il == self.ple_layer:
                res = self.ple(il, res, tokens, dump)
                if D:
                    self.taps["res_after_ple"] = res.copy()
            mixed, inj = self.hc_mix(res, self.W(p + "hc_attn_norm.weight"),
                                     self.W(p + "hc_attn_down_inject.weight"), self.W(p + "hc_attn_up.weight"), True,
                                     "attn" if D else None)
            if self.recurrent[il]:
                out = self.gdn(il, mixed, dump)
            else:
                out = self.attn(il, mixed, pos, dump)
            res = self.hc_combine(res, out, inj)
            if D:
                self.taps["res_mid"] = res.copy()
            mixed, inj = self.hc_mix(res, self.W(p + "hc_ffn_norm.weight"),
                                     self.W(p + "hc_ffn_down_inject.weight"), self.W(p + "hc_ffn_up.weight"), True,
                                     "ffn" if D else None)
            out = self.moe(il, mixed, dump)
            res = self.hc_combine(res, out, inj)
            if D:
                self.taps["res_out"] = res.copy()
                self.taps["moe_top"] = dump[f"l{il}.moe_top"] if dump is not None else None
            if dump is not None:
                dump[f"l{il}.res"] = res.copy()
            print(f"layer {il:2d} {time.time()-t0:5.2f}s |res| {np.abs(res).mean():.4f}", file=sys.stderr, flush=True)
        mixed, _ = self.hc_mix(res, self.W("output_hc_norm.weight"), self.W("output_hc_down.weight"),
                               self.W("output_hc_up.weight"), False)
        logits = mixed @ self.W("output.weight", keep=False).T
        if dump is not None:
            dump["final_norm"] = mixed
            dump["logits"] = logits
        return logits


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True, help="comma-separated token ids")
    ap.add_argument("--dump", default=None)
    ap.add_argument("--layers", type=int, default=None)
    a = ap.parse_args()
    toks = [int(x) for x in a.tokens.split(",")]
    m = Model()
    d = {}
    t0 = time.time()
    lg = m.forward(toks, d, a.layers)
    print(f"forward {time.time()-t0:.1f}s", file=sys.stderr)
    for t in range(len(toks)):
        top = np.argsort(-lg[t])[:5]
        print(t, toks[t], "->", [(int(i), round(float(lg[t, i]), 3)) for i in top])
    if a.dump:
        np.savez_compressed(a.dump, tokens=np.array(toks), **d)
