"""Hot expert list from routing statistics (modelator --route-stats files: 40 lines x 256 counts, one file per prompt).

Writes the routed experts of the 3070's layers (>= --split) ordered by use count, as "layer expert count" lines (the
engine's --hot list), and reports how much of those layers' expert traffic a VRAM budget would move to the 5070 Ti:
over all prompts, and held out (list built from the other prompts, coverage measured on the left-out one).

usage: python -I make_hot.py out_list.txt rs_a.txt rs_b.txt ... [--split 25] [--mib-per-expert 1.625]
"""
import sys

import numpy as np


def load(path):
    rows = [list(map(int, ln.split())) for ln in open(path, encoding="utf-8") if ln.strip()]
    a = np.array(rows, dtype=np.int64)
    if a.shape != (40, 256):
        raise SystemExit(f"{path}: expected 40 x 256 counts, got {a.shape}")
    return a


def ranked(c, split):
    """(layer, expert, count) of layers >= split, most used first (ties: lower layer, lower id)."""
    items = [(int(c[l, e]), l, e) for l in range(split, 40) for e in range(256)]
    items.sort(key=lambda x: (-x[0], x[1], x[2]))
    return [(l, e, n) for n, l, e in items]


def coverage(lst, c, split, n):
    """share of the dev1 layers' routed uses (counts c) that fall on the first n entries of lst"""
    tot = c[split:].sum()
    hit = sum(int(c[l, e]) for l, e, _ in lst[:n])
    return hit / tot if tot else 0.0


def main():
    args = sys.argv[1:]
    split, mib = 25, 1.625
    if "--split" in args:
        i = args.index("--split"); split = int(args[i + 1]); del args[i:i + 2]
    if "--mib-per-expert" in args:
        i = args.index("--mib-per-expert"); mib = float(args[i + 1]); del args[i:i + 2]
    out, files = args[0], args[1:]
    counts = [load(f) for f in files]
    c = sum(counts)
    lst = ranked(c, split)
    with open(out, "w", encoding="utf-8") as f:
        f.write(f"# hot expert list: layers {split}-39 by routed uses over {len(files)} files\n")
        for l, e, n in lst:
            f.write(f"{l} {e} {n}\n")
    tot = c[split:].sum()
    print(f"{len(files)} files, {int(c.sum() // 8 // 40)} tokens per layer, dev1 layers {split}-39: {int(tot)} routed uses")
    # skew per layer: share of uses on the top 8 / 16 / 32 experts, effective number of experts (exp entropy)
    sh = {k: [] for k in (8, 16, 32)}
    eff = []
    for l in range(split, 40):
        p = np.sort(c[l])[::-1] / max(1, c[l].sum())
        for k in sh:
            sh[k].append(p[:k].sum())
        q = p[p > 0]
        eff.append(float(np.exp(-(q * np.log(q)).sum())))
    print("per dev1 layer (mean): top-8 experts {:.1%}, top-16 {:.1%}, top-32 {:.1%} of uses; effective experts {:.0f} of 256"
          .format(np.mean(sh[8]), np.mean(sh[16]), np.mean(sh[32]), np.mean(eff)))
    print("budget MiB  experts  coverage (all prompts)  coverage held out (mean, min)")
    for b in (128, 256, 384, 512, 768, 1024, 1536):
        n = int(b / mib)
        cov = coverage(lst, c, split, n)
        ho = []
        if len(files) > 1:
            for i in range(len(files)):
                rest = sum(counts[:i] + counts[i + 1:])
                ho.append(coverage(ranked(rest, split), counts[i], split, n))
        hs = f"{np.mean(ho):.1%}, {min(ho):.1%}" if ho else "-"
        print(f"{b:10d}  {n:7d}  {cov:22.1%}  {hs}")


if __name__ == "__main__":
    main()
