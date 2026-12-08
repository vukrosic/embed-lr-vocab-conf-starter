"""How often each embedding row is seen in a run, per vocabulary size.
Writes runs/token_counts.json: for each vocabulary and training-token budget,
the share of rows seen fewer than 10 times and the median row count."""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUDGETS = [int(x) for x in sys.argv[1:]] or [204800, 409600]
out = {}
for v in (512, 1024, 2048, 4096, 8192, 16384):
    tr = np.memmap(os.path.join(ROOT, "data", f"fineweb_v{v}", "train.bin"), dtype=np.uint16, mode="r")
    f = np.bincount(np.asarray(tr[:20_000_000]), minlength=v)[:v].astype(float)
    f /= f.sum()
    out[v] = {}
    for T in BUDGETS:
        c = f * T
        out[v][T] = {"share_under_10": round(float((c < 10).mean()), 4),
                     "median_count": round(float(np.median(c)), 1)}
    print(v, out[v])
json.dump(out, open(os.path.join(ROOT, "runs", "token_counts.json"), "w"), indent=1)
