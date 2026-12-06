"""Compare modelator dumps with the NumPy reference.

python compare.py ref.npz logits.bin [layers.bin POS]
"""
import sys
import numpy as np

ref = np.load(sys.argv[1])
lg_ref = ref["logits"]
T, V = lg_ref.shape
lg = np.fromfile(sys.argv[2], np.float32).reshape(-1, V)[:T]
print(f"positions {T}")
agree = 0
for t in range(T):
    a, b = lg_ref[t], lg[t]
    ta, tb = int(a.argmax()), int(b.argmax())
    agree += ta == tb
    top5a = set(np.argsort(-a)[:5]); top5b = set(np.argsort(-b)[:5])
    pa = np.exp(a - a.max()); pa /= pa.sum()
    pb = np.exp(b - b.max()); pb /= pb.sum()
    kl = float(np.sum(pa * (np.log(pa + 1e-30) - np.log(pb + 1e-30))))
    print(f"t={t:3d} ref {ta:6d} ({a[ta]:7.3f})  eng {tb:6d} ({b[tb]:7.3f})  maxdiff {np.abs(a-b).max():7.3f}  "
          f"corr {np.corrcoef(a, b)[0,1]:.5f}  top5 {len(top5a & top5b)}/5  KL {kl:.5f}")
print(f"top-1 agreement {agree}/{T}")
if len(sys.argv) > 4:
    pos = int(sys.argv[4])
    lay = np.fromfile(sys.argv[3], np.float32).reshape(-1, 4, 2048)
    for il in range(lay.shape[0]):
        r = ref[f"l{il}.res"][pos]
        e = lay[il]
        rel = np.linalg.norm(e - r) / np.linalg.norm(r)
        print(f"layer {il:2d} rel err {rel:.5f}  |ref| {np.abs(r).mean():.4f} |eng| {np.abs(e).mean():.4f}")
