"""Aggregates that transfer_statistics.py does not write. Reads stored results only.

multiplicity_jaccard.csv       mean pairwise Jaccard of the valid explanations across models, per user, with CI
multiplicity_gee_by_cell.csv   source odds ratio inside each dataset-model pair (interaction model, reference releveled)
multiplicity_search_best.csv   best configuration of the wide search against the tuned seed-set configuration
multiplicity_sets.csv          every evaluated model set: configurations within eps, models used, ranges
Usage: python -m analysis.agreement_and_sets
"""
import json
import os
import tempfile
from itertools import combinations

import numpy as np
import pandas as pd

from analysis import transfer_statistics as A

OUT = A.OUT
SEED = {"ml1m_iALS": "k128_l100", "amazon_iALS": "k128_l100", "douban_iALS": "k128_l100", "ml1m_ALS": "k128_l30"}


def jaccard():
    rows = []
    for ds, model, src, label, recs in A.conditions():
        for e in A.EXPL:
            x = []
            for r in recs:
                s = [set(d["removed"]) for d in r["expl"][e]["per_seed"].values() if d["valid"]]
                j = [len(a & b) / len(a | b) for a, b in combinations(s, 2) if a | b]
                x.append(np.mean(j) if j else np.nan)
            rows.append({"dataset": ds, "model": model, "source": src, "file": label, "expl": e, **A.ci_row("jaccard", x)})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "multiplicity_jaccard.csv"), index=False)


def by_cell():
    A.OUT = tempfile.mkdtemp()      # transfer_tables rewrites its CSVs: keep the originals untouched
    P, _ = A.transfer_tables()
    A.OUT = OUT
    P = P[(P.expl != "random") & (P["size"] > 0)].copy()
    P["lsize"] = np.log(P["size"])
    out = []
    for name, src in (("grid", "rashomon_grid"), ("search_eps0.05", "rashomon_rs_eps0.05")):
        D = P[P.source.isin(["seeds", src])].copy()
        D["cell"] = D.dataset + "_" + D.model
        k = D.groupby("cell").source.nunique()
        D = D[D.cell.isin(k[k == 2].index)]
        D["rash"] = (D.source != "seeds").astype(int)
        G = A.agg_binom(D, ["dataset", "cell", "rash", "expl", "lsize"])
        for c in sorted(G.cell.unique()):
            T = A.fit_gee(f"y ~ rash * C(cell, Treatment('{c}')) + C(expl, Treatment('exact_greedy')) + lsize", G, name)
            t = T[T.term == "rash"].iloc[0].to_dict()
            raw = D[D.cell == c].groupby("rash").transfer.mean()
            out.append({**t, "cell": c, "pair_mean_seeds": raw[0], "pair_mean_rashomon": raw[1]})
    pd.DataFrame(out).to_csv(os.path.join(OUT, "multiplicity_gee_by_cell.csv"), index=False)


def search():
    rows, sets = [], []
    for c in ("ml1m_iALS", "amazon_iALS", "ml1m_ALS", "douban_iALS", "yelp_iALS"):
        ds, model = c.split("_")
        with open(os.path.join(A.REV, f"rs_{c}.json")) as f:
            R = list(json.load(f).values())
        b = max(R, key=lambda r: r["val_NDCG@10"])
        with open(os.path.join(A.C.RESULTS, "tune_als", f"{ds}.json")) as f:
            grid = [r for r in json.load(f).values() if r["model"] == model]
        g = max(grid, key=lambda r: r["val_NDCG@10"])
        row = {"cond": c, "n_search": len(R), "n_grid": len(grid)}
        row.update({f"best_{k}": b.get(k) for k in ("k", "lam", "alpha", "seed", "val_NDCG@10", "test_NDCG@10")})
        row.update({f"grid_{k}": g.get(k) for k in ("k", "lam", "alpha", "val_NDCG@10")})
        if c in SEED:
            with open(os.path.join(A.P1, f"{c}_{SEED[c]}_models.json")) as f:
                m = json.load(f)
            h, t = m["hp"], [x["test_NDCG@10"] for x in m["models"]]
            v = [r["val_NDCG@10"] for r in grid if all(r.get(k) == h.get(k) for k in ("k", "lam", "alpha"))]
            row.update({"seed_k": h["k"], "seed_lam": h["lam"], "seed_alpha": h.get("alpha"),
                        "seed_val": v[0] if v else np.nan, "seed_test_mean": np.mean(t), "seed_test_sd": np.std(t, ddof=1),
                        "seed_n": len(t)})
        rows.append(row)
        for eps in ("0.01", "0.02", "0.05", "0.1"):
            for sp in ("", "_spread"):
                p = os.path.join(A.REV, f"rashomon_{c}_eps{eps}{sp}_models.json")
                if not os.path.exists(p):
                    continue
                with open(p) as f:
                    m = json.load(f)
                M = pd.DataFrame(m["models"])
                sets.append({"cond": c, "eps": eps, "pick": m["pick"], "n_in_set": m["n_in_set"], "M": len(M),
                             "val_min": M["val_NDCG@10"].min(), "val_max": M["val_NDCG@10"].max(),
                             "test_min": M["test_NDCG@10"].min(), "test_max": M["test_NDCG@10"].max(),
                             "list_jaccard_vs_ref": M["top10_jaccard_vs_ref"][1:].mean(),
                             "k": f"{M.k.min()}-{M.k.max()}", "lam": f"{M.lam.min():g}-{M.lam.max():g}"})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "multiplicity_search_best.csv"), index=False)
    pd.DataFrame(sets).to_csv(os.path.join(OUT, "multiplicity_sets.csv"), index=False)


if __name__ == "__main__":
    jaccard()
    search()
    by_cell()
