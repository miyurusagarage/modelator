"""Recompute layer-L MoE in NumPy from the engine's own taps (ffn_mixed, route, ffn_lo, res_mid) and compare with
the engine's res_out and h. python check_moe.py LAYER taps.bin"""
import sys, struct
import numpy as np
sys.path.insert(0, __file__.rsplit("\\", 1)[0])
from qwen4_ref import Model, silu, sigmoid

il, tf = int(sys.argv[1]), sys.argv[2]
eng = {}
b = open(tf, "rb").read()
o = 0
while o < len(b):
    n = struct.unpack_from("<i", b, o)[0]; o += 4
    name = b[o:o + n].decode(); o += n
    m_ = struct.unpack_from("<i", b, o)[0]; o += 4
    eng[name] = np.frombuffer(b, np.float32, m_, o).copy(); o += 4 * m_
m = Model()
p = f"blk.{il}."
x = eng["ffn_mixed"].astype(np.float64)
rt = eng["route"]
ids = np.frombuffer(rt[:8].tobytes(), np.int32)
w = rt[8:16]
sgl = rt[16]
lo = eng["ffn_lo"]
# router check
logits = x @ m.W(p + "ffn_gate_inp.weight").T.astype(np.float64)
pr = np.exp(logits - logits.max()); pr /= pr.sum()
top = np.argsort(-pr)[:10]
print("numpy top10", top, np.round(pr[top], 4))
print("engine ids ", ids, np.round(w, 4), "shared gate", sgl)
h_eng = eng["moe_h"].reshape(9, 512)
y = np.zeros(2048)
for k, e in enumerate(ids):
    g = x @ m.expert(p + "ffn_gate_exps.weight", e).T
    u = x @ m.expert(p + "ffn_up_exps.weight", e).T
    h = silu(g) * u
    print(f"expert {e:3d} h rel err {np.linalg.norm(h - h_eng[k]) / np.linalg.norm(h):.5f}")
    y += w[k] * (h @ m.expert(p + "ffn_down_exps.weight", e).T)
gs = x @ m.W(p + "ffn_gate_shexp.weight").T
us = x @ m.W(p + "ffn_up_shexp.weight").T
hs = silu(gs) * us
print(f"shared h rel err {np.linalg.norm(hs - h_eng[8]) / np.linalg.norm(hs):.5f}")
sg = sigmoid(x @ m.W(p + "ffn_gate_inp_shexp.weight").reshape(-1))
print("shared gate numpy", sg)
y += sg * (hs @ m.W(p + "ffn_down_shexp.weight").T)
inj = lo[256:260]
res_mid = eng["res_mid"].reshape(4, 2048)
res_exp = res_mid + y[None, :] * (2 * sigmoid(inj))[:, None]
e_out = eng["res_out"].reshape(4, 2048)
print("res_out rel err vs numpy(engine route):", np.linalg.norm(e_out - res_exp) / np.linalg.norm(res_exp))
print("moe out norm", np.linalg.norm(y), "res_mid norm", np.linalg.norm(res_mid))
d = (e_out - res_mid) / (2 * sigmoid(inj))[:, None]
print("engine moe out rel err", np.linalg.norm(d[0] - y) / np.linalg.norm(y))
