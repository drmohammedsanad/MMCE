"""P1 manuscript tables written from result files (no hand-typed numbers)."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MS = os.path.join(os.environ.get("PAPER_DIR", os.path.join(ROOT, "paper")))
DATA_STATS = os.path.join(ROOT, "data", "processed", "stats.json")
NAMES = {"ml1m": "MovieLens-1M", "douban": "Douban", "amazon": "Amazon Books", "yelp": "Yelp"}


def c(x):
    return f"{x:,}".replace(",", "{,}")


def data_table():
    s = json.load(open(DATA_STATS))
    rows = [f"{NAMES[d]} & {c(s[d]['users'])} & {c(s[d]['items'])} & {c(s[d]['ratings'])} & "
            f"{100 * s[d]['density']:.2f} & {s[d]['ratings_per_user']:.1f} & {s[d]['k_core']}\\\\"
            for d in ["ml1m", "douban", "amazon", "yelp"]]
    tex = ("\\begin{table}[t]\\centering\\small\n\\caption{Datasets after preprocessing.}\\label{tab:data}\n"
           "\\resizebox{\\columnwidth}{!}{\\begin{tabular}{lrrrrrr}\\toprule\n"
           "Dataset & Users & Items & Ratings & Density (\\%) & Ratings/user & $k$-core\\\\\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\\end{tabular}}\\end{table}\n")
    open(os.path.join(MS, "tables", "data.tex"), "w").write(tex)


EXPL = [("exact_greedy", "Exact greedy"), ("influence", "Influence"), ("first_order", "First-order"),
        ("similarity", "Similarity"), ("random", "Random")]
SRC = {"seeds": "Seeds", "rashomon": "Rashomon", "sgd": "SGD (BPR-MF)"}


def pf(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def main_tables():
    import pandas as pd
    out = os.path.join(ROOT, "analysis", "out")
    up = os.path.join(out, "p1_users.csv")
    if not os.path.exists(up):
        return
    U = pd.read_csv(up)
    g = U.groupby(["dataset", "model", "source", "expl"])
    M = g[["src_valid", "size", "transfer", "jaccard", "target_stab"]].mean()
    S = g[["src_valid", "size", "transfer", "jaccard"]].sem()
    n = g.user.nunique()
    MM = U.groupby(["dataset", "model", "source"]).n_models.max()
    rows = []
    order = {"ml1m": 0, "amazon": 1, "douban": 2, "yelp": 3}
    srco = {"seeds": 0, "rashomon": 1, "sgd": 2}
    conds = sorted(U[["dataset", "model", "source"]].drop_duplicates().itertuples(index=False),
                   key=lambda x: (order.get(x[0], 9), srco[x[2]], x[1]))
    skipped = []
    for (ds, mdl, src) in conds:
        if (ds, mdl, src, "exact_greedy") not in M.index:
            continue
        r = M.loc[(ds, mdl, src, "exact_greedy")]
        if pd.isna(r.transfer):           # a set with a single model: nothing to transfer to
            skipped.append(f"{NAMES.get(ds, ds)} {mdl} {SRC[src]}")
            continue
        tr = []
        for e, _ in EXPL:
            v = M.loc[(ds, mdl, src, e)].transfer if (ds, mdl, src, e) in M.index else float("nan")
            tr.append("--" if pd.isna(v) else f"{v:.3f}")
        rows.append(f"{NAMES.get(ds, ds)} & {mdl} & {SRC[src]} & {int(MM.loc[(ds, mdl, src)])} & {int(n.loc[(ds, mdl, src, 'exact_greedy')])} & "
                    f"{r.target_stab:.3f} & {r.src_valid:.3f} & {r['size']:.1f} & {r.jaccard:.3f} & "
                    + " & ".join(tr) + "\\\\")
    note = (" Not shown: " + "; ".join(skipped) + " (only one configuration within the tolerance)."
            if skipped else "")
    tex = ("\\begin{table*}[t]\\centering\\small\\setlength{\\tabcolsep}{3.5pt}\n"
           "\\caption{Counterfactual explanations across the models of a multiplicity set. $M$: models in the set. Target: share of models "
           "that also rank the reference item in the top-10. For the exact greedy explainer (EG): Valid, share of "
           "models on which its explanation is valid; Size, mean size of valid explanations; Agree, mean pairwise "
           "Jaccard of the valid explanations. Transfer: share of the other models on which a valid explanation also "
           "removes the item from the top-10, for each explainer (mean over users)." + note
           + "}\\label{tab:transfer}\n"
           "\\resizebox{\\textwidth}{!}{\\begin{tabular}{lllrrrrrr|rrrrr}\\toprule\n"
           " & & & & & & \\multicolumn{3}{c|}{EG} & \\multicolumn{5}{c}{Transfer}\\\\\n"
           "Dataset & Model & Set & $M$ & Users & Target & Valid & Size & Agree & EG & Infl. & First-ord. & Sim. & Rand.\\\\\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\\end{tabular}}\\end{table*}\n")
    open(os.path.join(MS, "tables", "transfer.tex"), "w").write(tex)
    rp = os.path.join(out, "p1_robust.csv")
    if os.path.exists(rp):
        T = pd.read_csv(rp)
        MM = U.groupby(["dataset", "model", "source"]).n_models.max()
        T = T[[MM.loc[(r.dataset, r.model, r.source)] >= 4 for r in T.itertuples()]]
        lines = [f"{NAMES.get(r.dataset, r.dataset)} & {r.model} & {SRC[r.source]} & "
                 f"{'max' if r.agg == 'robust_max' else 'mean'} & {r.n} & {r.ens_valid:.3f} & "
                 f"{r.robust_heldout:.3f} & {r.single_heldout:.3f} & {r.diff:+.3f} & {r.robust_size:.1f} & "
                 f"{pf(r.p_holm)}\\\\" for r in T.itertuples()]
        tt = ("\\begin{table*}[t]\\centering\\small\n"
              "\\caption{Multi-model explanations evaluated on held-out models. Ensemble valid: share of users "
              "for whom the explanation is valid on every ensemble model. Held-out: mean validity on the models "
              "not in the ensemble. Single: the single-model exact greedy explanation of model 0 on the same "
              "held-out models. $n$: users whose single-model explanation is valid; a multi-model explanation "
              "that is not valid on the ensemble counts as invalid on every held-out model. $p$: Wilcoxon "
              "signed-rank over users, "
              "Holm-corrected over all conditions. Sets with fewer than four models are not shown (the ensemble would hold "
              "only the reference model).}\\label{tab:robust}\n"
              "\\resizebox{\\textwidth}{!}{\\begin{tabular}{lllcrrrrrrr}\\toprule\n"
              "Dataset & Model & Set & Agg. & $n$ & Ens.\\ valid & Held-out & Single & Diff. & Size & $p_{\\mathrm{Holm}}$\\\\\\midrule\n"
              + "\n".join(lines) + "\n\\bottomrule\\end{tabular}}\\end{table*}\n")
        open(os.path.join(MS, "tables", "robust.tex"), "w").write(tt)


if __name__ == "__main__":
    os.makedirs(os.path.join(MS, "tables"), exist_ok=True)
    os.makedirs(os.path.join(MS, "figures"), exist_ok=True)
    data_table()
    main_tables()
    print("P1 tables written")
