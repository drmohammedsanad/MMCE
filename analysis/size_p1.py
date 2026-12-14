"""P1 RQ2: explanation size against transfer.

From analysis/out/p1_users.csv (agg_p1.py):
  * per condition, Spearman correlation between the size of a user's valid exact
    greedy explanations and their transfer rate (users as units);
  * per condition, paired Wilcoxon of transfer and size, first-order minus exact
    greedy, over users with valid explanations from both (Holm over conditions).
Writes analysis/out/p1_size.csv and tables/size.tex in the P1 manuscript.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rsbench.stats import holm  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
MS = os.path.join(os.environ.get("PAPER_DIR", os.path.join(ROOT, "paper")))
NAMES = {"ml1m": "MovieLens-1M", "douban": "Douban", "amazon": "Amazon Books", "yelp": "Yelp"}
SRC = {"seeds": "Seeds", "rashomon": "Rashomon", "sgd": "SGD (BPR-MF)"}


def main():
    U = pd.read_csv(os.path.join(OUT, "p1_users.csv"))
    rows = []
    for (ds, m, src), d in U.groupby(["dataset", "model", "source"]):
        eg = d[d.expl == "exact_greedy"].set_index("user")
        fo = d[d.expl == "first_order"].set_index("user")
        x = eg.dropna(subset=["size", "transfer"])
        if len(x) < 10:
            continue
        rho, p_rho = stats.spearmanr(x["size"], x.transfer)
        both = eg[["size", "transfer"]].join(fo[["size", "transfer"]], lsuffix="_eg", rsuffix="_fo").dropna()
        dt = both.transfer_fo - both.transfer_eg
        ds_ = both.size_fo - both.size_eg
        p_t = stats.wilcoxon(dt).pvalue if (dt != 0).any() else 1.0
        rows.append({"dataset": ds, "model": m, "source": src, "n_eg": len(x), "rho": rho, "p_rho": p_rho,
                     "n_pair": len(both), "dsize": ds_.mean(), "dtransfer": dt.mean(), "p_t": p_t})
    R = pd.DataFrame(rows)
    R["p_rho_holm"] = holm(R.p_rho.values)
    R["p_t_holm"] = holm(R.p_t.values)
    R.to_csv(os.path.join(OUT, "p1_size.csv"), index=False)
    pf = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"  # noqa: E731
    order = {"ml1m": 0, "amazon": 1, "douban": 2, "yelp": 3}
    R["o"] = R.dataset.map(order)
    lines = [r"\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
             r"\caption{Size against transfer. $\rho$: Spearman correlation between the size of a user's valid exact "
             r"greedy explanations and their transfer rate. First-order $-$ EG: paired difference in size and "
             r"transfer for users with valid explanations from both. $p$: Holm-corrected over conditions.}"
             r"\label{tab:size}",
             r"\resizebox{\columnwidth}{!}{\begin{tabular}{lllrrrrrr}\toprule",
             r"Dataset & Model & Set & $\rho$ & $p$ & $n$ & $\Delta$size & $\Delta$transfer & $p$\\\midrule"]
    for r in R.sort_values(["o", "source", "model"]).itertuples():
        lines.append(f"{NAMES[r.dataset]} & {r.model} & {SRC[r.source]} & {r.rho:+.2f} & {pf(r.p_rho_holm)} & "
                     f"{r.n_pair} & {r.dsize:+.1f} & {r.dtransfer:+.3f} & {pf(r.p_t_holm)}\\\\")
    lines.append(r"\bottomrule\end{tabular}}\end{table}")
    with open(os.path.join(MS, "tables", "size.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    pd.set_option("display.width", 220)
    print(R.drop(columns="o").round(4).to_string())


if __name__ == "__main__":
    main()
