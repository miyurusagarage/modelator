"""mtp_ref.py's saved results as text for modelator --mtp-check: one comma-separated line each for
n_prompt, the tokens, the target's argmax per position, the MTP argmax per row (am_c) and the chained second draft (am_2).

usage: python -I mtp_export.py mtp_ref.npz server/test_data/mtp_ref_ids.txt
"""
import sys
import numpy as np

z = np.load(sys.argv[1])
rows = [[int(z["n_prompt"])], z["toks"], z["lg_main_top"][:, 0], z["am_c"], z["am_2"]]
with open(sys.argv[2], "w", newline="\n") as f:
    for r in rows:
        f.write(",".join(str(int(x)) for x in r) + "\n")
print("tokens", len(z["toks"]), "prompt", int(z["n_prompt"]), "am_2", len(z["am_2"]))
