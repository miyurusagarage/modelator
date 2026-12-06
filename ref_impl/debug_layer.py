"""Compare one layer's intermediates (engine taps file vs reference) at position POS.
python debug_layer.py LAYER POS taps.bin tokens(comma)"""
import sys, struct
import numpy as np
sys.path.insert(0, __file__.rsplit("\\", 1)[0])
from qwen4_ref import Model

il, pos, tf = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
toks = [int(x) for x in sys.argv[4].split(",")][: pos + 1]
eng = {}
b = open(tf, "rb").read()
o = 0
while o < len(b):
    n = struct.unpack_from("<i", b, o)[0]; o += 4
    name = b[o:o + n].decode(); o += n
    m = struct.unpack_from("<i", b, o)[0]; o += 4
    eng[name] = np.frombuffer(b, np.float32, m, o).copy(); o += 4 * m
m = Model()
m.dbg = il
d = {}
m.forward(toks, d, layers=il + 1)
ref = m.taps
pairs = [("res_in", "res_in"), ("res_after_ple", "res_after_ple"), ("attn_lo", "attn_lo"), ("attn_mixed", "attn_mixed"),
         ("qkvz", "qkvz"), ("gdn_o", "gdn_o"), ("res_mid", "res_mid"), ("ffn_lo", "ffn_lo"), ("ffn_mixed", "ffn_mixed"),
         ("res_out", "res_out")]
for en, rn in pairs:
    if en not in eng or rn not in ref:
        continue
    e = eng[en].reshape(-1)
    r = np.asarray(ref[rn])[pos].reshape(-1)
    n = min(len(e), len(r))
    e, r = e[:n], r[:n]
    rel = np.linalg.norm(e - r) / (np.linalg.norm(r) + 1e-12)
    print(f"{en:14s} n={n:6d} rel {rel:.5f}  ref[:4] {np.round(r[:4],4)}  eng[:4] {np.round(e[:4],4)}")
if "route" in eng:
    rt = eng["route"]
    print("eng route ids", np.frombuffer(rt[:8].tobytes(), np.int32), "w", np.round(rt[8:16],4))
    print("ref top", ref.get("moe_top")[pos] if ref.get("moe_top") is not None else None)
