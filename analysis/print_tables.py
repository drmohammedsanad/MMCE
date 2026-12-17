"""Print the CSVs of transfer_statistics.py and agreement_and_sets.py as compact text tables (3 decimals). Usage: python analysis/print_tables.py"""
import os

import pandas as pd

O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
f3 = lambda v: "-" if pd.isna(v) else f"{v:.3f}"
ps = lambda v: "-" if pd.isna(v) else "<0.001" if v < 0.001 else f"{v:.3f}"
rd = lambda n: pd.read_csv(os.path.join(O, f"multiplicity_{n}.csv"))
ci = lambda r, k: f"{f3(r[k])} [{f3(r[k + '_lo'])},{f3(r[k + '_hi'])}]"
S = {"exact_greedy": "EG", "influence": "INF", "first_order": "FO", "similarity": "SIM", "random": "RND"}


def p(*a):
    print(" | ".join(str(x) for x in a))


print("RETRAINING CHECK")
p("cond", "arm", "n", "target out (retrained)", "out, no-deletion control", "med rank fold-in", "med rank retrained",
  "Jac@10 fold-in~retrained", "Jac orig~control", "score corr")
for _, r in rd("retrain").iterrows():
    p(r.cond, r.arm, r.out_retrained_n, ci(r, "out_retrained"), f3(r.out_control), r.median_rank_foldin,
      r.median_rank_retrained, ci(r, "jac_foldin_retrained"), f3(r.jac_orig_control), f3(r.score_corr))
print("\nSIZE AND MARGIN")
p("cond", "variant", "transfer", "EG same pairs", "diff", "pHolm", "size", "EG size", "reached", "src still valid",
  "transfer if src valid", "n")
for _, r in rd("sizectl").iterrows():
    n = r.transfer_n if pd.notna(r.transfer_n) else r.diff_vs_eg_n
    p(r.cond, r.variant, ci(r, "transfer") if pd.notna(r.transfer) else "-", f3(r.eg_same_pairs), ci(r, "diff_vs_eg"),
      ps(r.p_holm), f3(r["size"]), f3(r.eg_size), f3(r.reached), f3(r.src_still_valid), f3(r.transfer_if_src_valid), int(n))
print("\nBUDGET")
p("cond", "N", "budget", "src valid", "transfer", "n", "size")
for _, r in rd("budget50").iterrows():
    p(r.cond, r.N, r.budget, ci(r, "src_valid"), ci(r, "transfer"), r.transfer_n, f3(r["size"]))
print("\nTRANSFER (EG with CI, others mean)")
T, J = rd("transfer_ci"), rd("jaccard")
D = T.merge(J[["file", "expl", "jaccard", "jaccard_lo", "jaccard_hi"]], on=["file", "expl"])
sets = rd("sets")
n_in = {f"rashomon_{r.cond}_eps{r.eps:g}" + ("_spread" if r.pick == "spread" else ""): r.n_in_set for r in sets.itertuples()}
p("file", "inset", "M", "stab", "EG valid", "EG size", "EG Jac", "EG transfer", "n", "INF", "FO", "SIM", "RND", "same models as")
for f, g in D.groupby("file", sort=False):
    g = g.set_index("expl")
    e = g.loc["exact_greedy"]
    p(f.replace("rashomon_", "RS_", 1) if f.startswith("rashomon_") else f, n_in.get(f, "-"), e.n_models,
      f3(e.target_stab_excl_ref), f3(e.src_valid), f3(e["size"]), ci(e, "jaccard"), ci(e, "transfer"), e.transfer_n,
      *[f3(g.loc[x].transfer) for x in ("influence", "first_order", "similarity", "random")],
      "" if pd.isna(e.same_models_as) else e.same_models_as.replace("rashomon_", "RS_"))
print("\nOther explainers: valid / size / Jaccard")
for f, g in D.groupby("file", sort=False):
    if pd.isna(g.same_models_as.iloc[0]):
        p(f, *[f"{S[r.expl]} {f3(r.src_valid)}/{f3(r['size'])}/{f3(r.jaccard)}" for _, r in g.iterrows() if r.expl != "exact_greedy"])
print("\nROBUST")
p("file", "agg", "scope", "n", "multi", "single", "diff", "p", "pHolm", "ok multi/single", "size multi/single")
for _, r in rd("robust_all").iterrows():
    p(r.file, r["agg"][7:], r.scope, r.n, f3(r.multi), f3(r.single), ci(r, "diff"), ps(r.p), ps(r.p_holm),
      f"{f3(r.multi_search_ok)}/{f3(r.single_search_ok)}", f"{f3(r.multi_size)}/{f3(r.single_size)}")
print("\nGEE")
p("fit", "term", "coef", "se", "OR", "p")
for _, r in rd("gee").iterrows():
    p(r.fit, r.term, f3(r.coef), f3(r.se), f"{f3(r.odds_ratio)} [{f3(r.or_lo)},{f3(r.or_hi)}]", ps(r.p))
print("\nGEE by cell")
for _, r in rd("gee_by_cell").iterrows():
    p(r.fit, r.cell, f3(r.coef), f"{f3(r.odds_ratio)} [{f3(r.or_lo)},{f3(r.or_hi)}]", ps(r.p), f3(r.pair_mean_seeds), f3(r.pair_mean_rashomon))
print("\nMARGINS")
p("cond", "variant", "pairs", "users", "transfer", "cover D10", "D50", "Dmax", "transfer of covered D10", "AUC slack",
  "AUC -D10", "AUC slack-D10", "AUC slack-D50", "med slack", "med D10")
for _, r in rd("margin_auc").iterrows():
    p(r.cond, r.variant, r.n_pairs, r.n_users, f3(r.transfer), f3(r.share_guaranteed_D10), f3(r.share_guaranteed_D50),
      f3(r.share_guaranteed_Dmax), f3(r.transfer_guaranteed_D10), ci(r, "auc_slack"), f3(r.auc_minus_D10),
      f3(r.auc_slack_minus_D10), f3(r.auc_slack_minus_D50), f3(r.median_slack), f3(r.median_D10))
