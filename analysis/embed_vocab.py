"""Best embedding learning rate vs vocabulary size: fits, rule scores, Figures 1-2.
Reads runs/new.jsonl, runs/token_counts.json. Writes runs/vocab_fit.json, runs/rules.json,
figs/fig1_main.png, figs/fig2_cost.png. Run after auto_analysis.py (it overwrites fig1_main.png)."""
import json, os, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = [json.loads(l) for l in open(os.path.join(ROOT, "runs", "new.jsonl"))]
counts = json.load(open(os.path.join(ROOT, "runs", "token_counts.json")))
SETTINGS = {"A": (48, 200), "B": (32, 300), "C": (96, 100)}
NAME = {"A": "width 48, 200 steps", "B": "width 32, 300 steps", "C": "width 96, 100 steps"}
VOCABS = [512, 1024, 2048, 4096, 8192]
MUON_LR = 0.01

emb = collections.defaultdict(dict)    # (setting, vocab) -> {emb_lr: loss}, head_lr = Muon lr
head = collections.defaultdict(dict)   # vocab -> {head_lr: loss}, setting A, emb_lr = 0.01
params = {}
for r in rows:
    c = r["config"]; key = None
    for s, (d, st) in SETTINGS.items():
        if c["d"] == d and c["steps"] == st:
            key = s
    if key is None:
        continue
    if c["head_lr"] == MUON_LR:
        emb[(key, r["vocab"])][c["emb_lr"]] = r["val_loss"]
        params[(key, r["vocab"])] = r["params"]
    if key == "A" and c["emb_lr"] == 0.01:
        head[r["vocab"]][c["head_lr"]] = r["val_loss"]


def best_of(curve):
    """Best rate from a parabola in log2(rate) through the lowest point and its neighbours."""
    xs = sorted(curve); i = int(np.argmin([curve[x] for x in xs]))
    edge = i in (0, len(xs) - 1)
    if edge:
        return xs[i], curve[xs[i]], True
    x = np.log2(xs[i - 1:i + 2]); y = [curve[v] for v in xs[i - 1:i + 2]]
    a, b, c0 = np.polyfit(x, y, 2)
    if a <= 0:
        return xs[i], curve[xs[i]], False
    xb = -b / (2 * a)
    return float(2 ** xb), float(c0 - b * b / (4 * a)), False


def loss_at(curve, rate):
    xs = sorted(curve); lx = np.log2(xs)
    return float(np.interp(np.log2(rate), lx, [curve[v] for v in xs]))


fit = {"sweeps": [], "slopes": {}}
for s in SETTINGS:
    vs, bs = [], []
    for v in VOCABS:
        cv = emb.get((s, v))
        if not cv or len(cv) < 4:
            continue
        b, lb, edge = best_of(cv)
        lmin = min(cv.values())
        cost = cv.get(MUON_LR, loss_at(cv, MUON_LR)) - lmin
        fit["sweeps"].append({"setting": s, "vocab": v, "params": params[(s, v)], "best_emb_lr": round(b, 4),
                              "edge": edge, "min_loss": round(lmin, 4), "cost_emb_eq_muon_lr": round(cost, 4),
                              "n": len(cv), "median_row_count": counts[str(v)][str(16 * 64 * SETTINGS[s][1])]["median_count"]
                              if str(16 * 64 * SETTINGS[s][1]) in counts[str(v)] else None})
        vs.append(v); bs.append(b)
    k, c0 = np.polyfit(np.log2(vs), np.log2(bs), 1)
    fit["slopes"][s] = {"exponent": round(float(k), 3), "best_at_512": round(float(2 ** (c0 + 9 * k)), 4)}
allv = [x["vocab"] for x in fit["sweeps"]]; allb = [x["best_emb_lr"] for x in fit["sweeps"]]
k, c0 = np.polyfit(np.log2(allv), np.log2(allb), 1)
fit["pooled"] = {"exponent": round(float(k), 3), "best_at_512": round(float(2 ** (c0 + 9 * k)), 4)}
fit["head_control"] = {}
for v, cv in head.items():
    cv = dict(cv)
    if len(cv) >= 4:
        b, lb, edge = best_of(cv)
        fit["head_control"][v] = {"best_head_lr": round(b, 4), "edge": edge, "n": len(cv)}
json.dump(fit, open(os.path.join(ROOT, "runs", "vocab_fit.json"), "w"), indent=1)

# Published rules: predicted embedding rate per sweep, cost = loss at that rate minus sweep minimum.
anchor = {s: [x for x in fit["sweeps"] if x["setting"] == s and x["vocab"] == 512][0]["best_emb_lr"] for s in SETTINGS}
a48 = anchor["A"]
def med(s, v):
    return counts[str(v)][str(16 * 64 * SETTINGS[s][1])]["median_count"]
RULES = {
    "One rate for every group (Liu et al. 2025, 2502.16982)": lambda s, v: MUON_LR,
    "muP: embedding rate fixed in width (Yang et al. 2022, 2203.03466)": lambda s, v: a48,
    "Embedding/hidden ratio grows as sqrt(width) (Hayou and Liu 2025, 2506.15025)": lambda s, v: a48 * (SETTINGS[s][0] / 48) ** 0.5,
    "Per-row rate grows as 1/sqrt(row count) (Adagrad-style; Kunstner et al. 2024, 2402.19449)": lambda s, v: anchor[s] * (med(s, 512) / med(s, v)) ** 0.5,
    "Per-row rate grows as 1/row count (equal total movement; Yu et al. 2025, 2502.01637)": lambda s, v: anchor[s] * (med(s, 512) / med(s, v)),
    "This paper: rate grows as vocabulary^%.2f, anchored at vocabulary 512" % fit["pooled"]["exponent"]:
        lambda s, v: anchor[s] * (v / 512) ** fit["pooled"]["exponent"],
}
rules = {}
for name, f in RULES.items():
    costs, edges = [], 0
    for x in fit["sweeps"]:
        cv = emb[(x["setting"], x["vocab"])]
        r = f(x["setting"], x["vocab"])
        if r < min(cv) or r > max(cv):
            edges += 1
        costs.append(loss_at(cv, min(max(r, min(cv)), max(cv))) - x["min_loss"])
    rules[name] = {"mean_cost": round(float(np.mean(costs)), 4), "max_cost": round(float(np.max(costs)), 4),
                   "cost_at_8192": round(float(np.mean([c for c, x in zip(costs, fit["sweeps"]) if x["vocab"] == 8192])), 4),
                   "outside_range": edges}
json.dump(rules, open(os.path.join(ROOT, "runs", "rules.json"), "w"), indent=1)
for n, r in rules.items():
    print(f"{r['mean_cost']:.4f} {r['max_cost']:.4f} {r['cost_at_8192']:.4f} out={r['outside_range']}  {n}")
print(json.dumps(fit["slopes"]), fit["pooled"], fit["head_control"])

# Figure 1: (a) setting A curves, (b) best rate vs vocabulary for 3 settings.
cols = plt.cm.viridis(np.linspace(0, 0.9, len(VOCABS)))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for v, col in zip(VOCABS, cols):
    cv = emb[("A", v)]; xs = sorted(cv); m = min(cv.values())
    ax[0].plot(xs, [cv[x] - m for x in xs], "-o", ms=3.5, color=col, label=f"vocabulary {v}")
    b = [x for x in fit["sweeps"] if x["setting"] == "A" and x["vocab"] == v][0]
    ax[0].plot([min(cv, key=cv.get)], [0], "*", ms=12, color=col, mec="k", mew=0.5)
ax[0].axvline(MUON_LR, color="grey", ls="--", lw=1); ax[0].text(MUON_LR * 1.08, 0.21, "= Muon rate", color="grey", fontsize=8)
ax[0].set_xscale("log"); ax[0].set_ylim(-0.005, 0.25)
ax[0].set_xlabel("embedding learning rate"); ax[0].set_ylabel("loss above the sweep's best")
ax[0].set_title("(a) width 48, 200 steps", fontsize=10); ax[0].legend(fontsize=7, frameon=False)
mk = {"A": "o", "B": "s", "C": "^"}
for s in SETTINGS:
    pts = [x for x in fit["sweeps"] if x["setting"] == s]
    ax[1].plot([x["vocab"] for x in pts], [x["best_emb_lr"] for x in pts], mk[s] + "-", ms=6, label=NAME[s],
               mfc="white", lw=1)
    for x in pts:
        if not x["edge"]:
            ax[1].plot([x["vocab"]], [x["best_emb_lr"]], mk[s], ms=6, color=ax[1].lines[-1].get_color())
vv = np.array(VOCABS)
ax[1].plot(vv, fit["pooled"]["best_at_512"] * (vv / 512) ** fit["pooled"]["exponent"], "k--", lw=1,
           label="fit: vocabulary^%.2f" % fit["pooled"]["exponent"])
ax[1].axhline(MUON_LR, color="grey", ls=":", lw=1)
ax[1].set_xscale("log", base=2); ax[1].set_yscale("log")
ax[1].set_xlabel("vocabulary size (tokens)"); ax[1].set_ylabel("best embedding learning rate")
ax[1].set_title("(b) best rate rises with vocabulary", fontsize=10); ax[1].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "figs", "fig1_main.png"), dpi=150)

# Figure 2: cost of keeping the embedding rate at the Muon rate, and the head-rate control.
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
for s in SETTINGS:
    pts = [x for x in fit["sweeps"] if x["setting"] == s]
    ax[0].plot([x["vocab"] for x in pts], [x["cost_emb_eq_muon_lr"] for x in pts], mk[s] + "-", ms=6, label=NAME[s])
ax[0].axhline(0.02, color="grey", ls=":", lw=1); ax[0].text(520, 0.025, "run-to-run noise", color="grey", fontsize=8)
ax[0].set_xscale("log", base=2); ax[0].set_xlabel("vocabulary size (tokens)")
ax[0].set_ylabel("loss lost by embedding rate = Muon rate"); ax[0].legend(fontsize=7, frameon=False)
ax[0].set_title("(a) the default costs more as vocabulary grows", fontsize=10)
for v, col in ((512, cols[0]), (8192, cols[-1])):
    cv = head[v]; xs = sorted(cv); m = min(cv.values())
    ax[1].plot(xs, [cv[x] - m for x in xs], "-o", ms=3.5, color=col, label=f"vocabulary {v}")
ax[1].set_xscale("log"); ax[1].set_xlabel("output-head learning rate (embedding rate 0.01)")
ax[1].set_ylabel("loss above the sweep's best"); ax[1].legend(fontsize=7, frameon=False)
ax[1].set_title("(b) control: the head rate does not move up", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "figs", "fig2_cost.png"), dpi=150)
