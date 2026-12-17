"""Confidence intervals, source test, robust explainer on all users,
margin analysis. Reads results/p1 and results/p1_extended, writes analysis/out/multiplicity_*.csv.

(a) multiplicity_transfer_ci.csv    user bootstrap 95% CIs (2000 resamples) of every transfer number
    multiplicity_sizectl.csv        the same for the size and margin controls, with paired differences to EG
    multiplicity_budget50.csv       validity and transfer at budgets 20 / 50 and N = 5 / 10 / 20
    multiplicity_retrain.csv        summary of the retraining check
(b) multiplicity_gee.csv            GEE (binomial, independence working correlation, robust
                             user-clustered standard errors) of pairwise
                             transfer on source, dataset, explainer, log size
(c) multiplicity_robust_all.csv     multi-model against single-model explainer on all users whose
                             target is in the top-10 of model 0 (failed search = invalid)
(d) multiplicity_margin_auc.csv     AUC of slack and of disagreement, and the share of pairs covered
                             by the sufficient condition slack > D, with their transfer
    multiplicity_margin_gee.csv     GEE of transfer on slack and D
Every mean gives each user equal weight, as in agg_p1.py.
Usage: python -m analysis.transfer_statistics   (conditions still running are read as far as they go)
"""
import glob
import json
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import rankdata, wilcoxon

from rsbench import config as C
from rsbench.stats import holm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
P1, REV = os.path.join(C.RESULTS, "p1"), os.path.join(C.RESULTS, "p1_extended")
EXPL = ["exact_greedy", "influence", "first_order", "similarity", "random"]
VARIANTS = ["eg", "eg_pad", "eg_rand", "fo", "eg_d0", "eg_d0.25", "eg_d0.5", "eg_d1"]
N, B = 10, 2000


def read(path):
    out = []
    with open(path) as f:
        for ln in f:
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                pass
    return out


def boot(x, seed=2026):
    """Mean and percentile CI over users (one value per user)."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan, 0
    m = np.random.default_rng(seed).choice(x, (B, len(x))).mean(1)
    return x.mean(), *np.quantile(m, [0.025, 0.975]), len(x)


def ci_row(name, x):
    m, lo, hi, n = boot(x)
    return {name: m, f"{name}_lo": lo, f"{name}_hi": hi, f"{name}_n": n}


def conditions():
    """(dataset, model, source, label, n_models, records) for old and new result files."""
    for f in sorted(glob.glob(os.path.join(P1, "*.jsonl"))):
        b = os.path.basename(f)[:-6]
        ds, rest = b.split("_", 1)
        src = "rashomon_grid" if "rashomon" in b else "sgd" if "surrogate" in b else "seeds"
        yield ds, "BPR-MF" if src == "sgd" else rest.split("_")[0], src, b, read(f)
    for f in sorted(glob.glob(os.path.join(REV, "rashomon_*.jsonl"))):
        b = os.path.basename(f)[:-6]
        _, ds, model, eps = b.split("_", 3)
        yield ds, model, "rashomon_rs_" + eps, b, read(f)


def transfer_tables():
    ci, pairs, robust, seen = [], [], [], {}
    for ds, model, src, label, recs in conditions():
        key = {"dataset": ds, "model": model, "source": src, "file": label}
        n_models = len(recs[0]["target_rank"]) if recs else 0
        if n_models < 2:
            continue
        # the cap of 10 models makes some eps sets identical: report them, test them once
        key["same_models_as"] = ""
        mf = os.path.join(REV, label + "_models.json")
        if os.path.exists(mf):
            with open(mf) as f:
                ms = (ds, model, tuple((m["k"], m["lam"], m["seed"]) for m in json.load(f)["models"]))
            key["same_models_as"] = seen.get(ms, "")
            seen.setdefault(ms, label)
        stab = [np.mean([r < N for r in x["target_rank"][1:]]) for x in recs]
        for e in EXPL:
            tr, val, size = [], [], []
            for r in recs:
                ps = r["expl"][e]["per_seed"]
                good = {s: d for s, d in ps.items() if d["valid"]}
                rows = [(len(good[s]["removed"]), t[1]) for s in good for t in r["expl"][e]["transfer"].get(s, [])]
                tr.append(np.mean([x[1] for x in rows]) if rows else np.nan)
                val.append(len(good) / len(ps) if ps else np.nan)
                size.append(np.mean([len(d["removed"]) for d in good.values()]) if good else np.nan)
                pairs += [(ds, model, src, e, r["user"], k, v) for k, v in rows]
            ci.append({**key, "n_models": n_models, "expl": e, **ci_row("transfer", tr), **ci_row("src_valid", val),
                       **ci_row("size", size), **ci_row("target_stab_excl_ref", stab)})
        if not key["same_models_as"]:
            robust += robust_rows(key, n_models, recs)
    pd.DataFrame(ci).to_csv(os.path.join(OUT, "multiplicity_transfer_ci.csv"), index=False)
    R = pd.DataFrame(robust)
    if len(R):
        R["p_holm"] = np.nan
        for _, g in R.groupby("scope"):   # one family per scope: conditions x aggregators
            R.loc[g.index, "p_holm"] = holm(g.p.values)
        R.to_csv(os.path.join(OUT, "multiplicity_robust_all.csv"), index=False)
    return pd.DataFrame(pairs, columns=["dataset", "model", "source", "expl", "user", "size", "transfer"]), R


def robust_rows(key, n_models, recs):
    out = []
    if n_models < 4:
        return out
    for agg in ("robust_max", "robust_mean"):
        rows = []
        for r in recs:
            rb = r["expl"].get(agg)
            # no held-out model keeps the target: nothing to evaluate for either explainer
            if r["target_rank"][0] >= N or not rb or not rb["heldout"]:
                continue
            e0 = r["expl"]["exact_greedy"]["per_seed"].get("0")
            single = r["expl"].get("exact_greedy_seed0_heldout") if e0 and e0["valid"] else None
            rows.append((np.mean([h[1] for h in rb["heldout"]]) if rb["valid"] else 0.0,
                         np.mean([h[1] for h in single]) if single else 0.0,
                         int(rb["valid"]), int(single is not None),
                         len(rb["removed"]), len(e0["removed"]) if e0 else np.nan))
        if not rows:
            continue
        A = np.array(rows, float)
        for scope, m in (("all", np.ones(len(A), bool)), ("single_valid", A[:, 3] == 1),
                         ("both_valid", (A[:, 2] == 1) & (A[:, 3] == 1))):
            X = A[m]
            if len(X) == 0:
                continue
            d = X[:, 0] - X[:, 1]
            out.append({**key, "agg": agg, "scope": scope, "n": len(X), **ci_row("multi", X[:, 0]),
                        **ci_row("single", X[:, 1]), **ci_row("diff", d), "multi_search_ok": X[:, 2].mean(),
                        "single_search_ok": X[:, 3].mean(),
                        "multi_size": X[X[:, 2] == 1, 4].mean() if X[:, 2].any() else np.nan,
                        "single_size": X[X[:, 3] == 1, 5].mean() if X[:, 3].any() else np.nan,
                        "p": wilcoxon(d).pvalue if (d != 0).any() else 1.0})
    return out


def agg_binom(P, by):
    """Sum binary pair outcomes to counts per user and cell (same likelihood, far fewer rows)."""
    G = P.groupby(by + ["user"], observed=True).transfer.agg(["mean", "size"]).reset_index()
    return G.rename(columns={"mean": "y", "size": "w"})


def fit_gee(formula, D, name):
    """User-clustered GEE. Each user counts once per cell, weighted by its number of pairs."""
    D = D.copy()
    D["cluster"] = D.dataset.astype(str) + "_" + D.user.astype(str) if "dataset" in D else D.user
    D = D.sort_values("cluster")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = smf.gee(formula, groups="cluster", data=D, family=sm.families.Binomial(),
                    cov_struct=sm.cov_struct.Independence(), weights=D.w if "w" in D else None).fit()
    ci = r.conf_int()
    return pd.DataFrame({"fit": name, "term": r.params.index, "coef": r.params.values,
                         "odds_ratio": np.exp(r.params.values), "or_lo": np.exp(ci[0].values),
                         "or_hi": np.exp(ci[1].values), "se": r.bse.values, "z": r.tvalues.values,
                         "p": r.pvalues.values, "n_rows": len(D), "n_clusters": D.cluster.nunique()})


def source_test(P):
    P = P[(P.expl != "random") & (P["size"] > 0)].copy()
    P["lsize"] = np.log(P["size"])
    out = []
    old = P[P.source.isin(["seeds", "rashomon_grid"])]
    new = P[P.source.isin(["seeds", "rashomon_rs_eps0.05"])]
    for name, D in (("grid_rashomon_vs_seeds", old), ("random_search_rashomon_vs_seeds", new)):
        # only dataset-model pairs present with both sources, so that the source effect is
        # estimated within dataset and model
        k = D.groupby(["dataset", "model"]).source.nunique()
        D = D.set_index(["dataset", "model"]).loc[k[k == 2].index].reset_index() if (k == 2).any() else D[:0]
        if not len(D):
            continue
        D["rash"] = (D.source != "seeds").astype(int)
        D["cell"] = D.dataset + "_" + D.model
        G = agg_binom(D, ["dataset", "cell", "rash", "expl", "lsize"])
        base = "y ~ rash + C(cell) + C(expl, Treatment('exact_greedy'))"
        out += [fit_gee(base, G, name + ":no_size"), fit_gee(base + " + lsize", G, name),
                fit_gee("y ~ rash * C(cell) + C(expl, Treatment('exact_greedy')) + lsize", G, name + ":by_cell")]
    if out:
        pd.concat(out).to_csv(os.path.join(OUT, "multiplicity_gee.csv"), index=False)
        return pd.concat(out)


def auc(score, y):
    score, y = np.asarray(score), np.asarray(y).astype(bool)
    n1, n0 = float(y.sum()), float((~y).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(score)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def sizectl():
    rows, marg = [], []
    for f in sorted(glob.glob(os.path.join(REV, "sizectl_*.jsonl"))):
        cond = os.path.basename(f)[8:-6]
        if cond.endswith("_b50"):
            continue
        U = {v: {} for v in VARIANTS}
        S = {v: {} for v in VARIANTS}
        Rch = {v: {} for v in VARIANTS}
        Own = {v: {} for v in VARIANTS}   # still valid on the source model itself?
        Tv = {v: {} for v in VARIANTS}    # transfer over the sources where it is
        for r in read(f):
            acc = {}
            # padded variants exist only where the first-order explanation is valid, so every
            # variant is compared with EG on the same (source, target) pairs
            for p in r["pairs"]:
                acc.setdefault(p[2], {})[(p[0], p[1])] = p[3]
                marg.append((cond, VARIANTS[p[2]], r["user"], -r["src"][str(p[0])][VARIANTS[p[2]]][3], p[3],
                             p[5], *p[6:10]))
            for vi, d in acc.items():
                v = VARIANTS[vi]
                eg = acc[0]
                U[v][r["user"]] = (np.mean(list(d.values())), np.mean([eg[k] for k in d]))
                srcs = {k[0] for k in d}
                S[v][r["user"]] = (np.mean([r["src"][str(s)][v][0] for s in srcs]),
                                   np.mean([r["src"][str(s)]["eg"][0] for s in srcs]))
                Rch[v][r["user"]] = np.mean([r["src"][str(s)][v][1] for s in srcs])
                Own[v][r["user"]] = np.mean([r["src"][str(s)][v][2] >= N for s in srcs])
                kept = [x for k, x in d.items() if r["src"][str(k[0])][v][2] >= N]
                Tv[v][r["user"]] = np.mean(kept) if kept else np.nan
        for v in VARIANTS:
            if not U[v]:
                continue
            x, z = np.array(list(U[v].values())), np.array(list(S[v].values()))
            d = x[:, 0] - x[:, 1]
            rows.append({"cond": cond, "variant": v, **ci_row("transfer", x[:, 0]), "eg_same_pairs": x[:, 1].mean(),
                         **ci_row("diff_vs_eg", d), "p_vs_eg": wilcoxon(d).pvalue if (d != 0).any() else 1.0,
                         "size": z[:, 0].mean(), "eg_size": z[:, 1].mean(),
                         "reached": np.mean(list(Rch[v].values())), "src_still_valid": np.mean(list(Own[v].values())),
                         "transfer_if_src_valid": np.nanmean(list(Tv[v].values()))})
        # at equal size: first-order against the padded exact greedy
        both = sorted(set(U["fo"]) & set(U["eg_pad"]))
        if both:
            d = np.array([U["fo"][u][0] - U["eg_pad"][u][0] for u in both])
            rows.append({"cond": cond, "variant": "fo_minus_eg_pad", **ci_row("diff_vs_eg", d),
                         "p_vs_eg": wilcoxon(d).pvalue if (d != 0).any() else 1.0})
    T = pd.DataFrame(rows)
    if len(T):
        T["p_holm"] = holm(T.p_vs_eg.values)
        T.to_csv(os.path.join(OUT, "multiplicity_sizectl.csv"), index=False)
    M = pd.DataFrame(marg, columns=["cond", "variant", "user", "slack", "transfer", "target_margin",
                                    "Dmax", "D90", "D10", "D50"])
    return T, M


def rashomon_margins():
    marg = []
    for f in sorted(glob.glob(os.path.join(REV, "rashomon_*.jsonl"))):
        cond = os.path.basename(f)[:-6]
        for r in read(f):
            marg += [(cond, "eg", r["user"], -r["eg_src"][str(p[0])][2], p[2], p[4], *p[5:9]) for p in r["eg_pairs"]]
    return marg


def margins(M):
    extra = pd.DataFrame(rashomon_margins(), columns=M.columns)
    M = extra if not len(M) else pd.concat([M, extra], ignore_index=True) if len(extra) else M
    if not len(M):
        return None
    rows, fits = [], []
    sets = [(c, v, d) for (c, v), d in M.groupby(["cond", "variant"]) if v == "eg"]
    sets += [(c, "all_variants", d) for c, d in M.groupby("cond") if d.variant.nunique() > 1]
    for c, v, d in sets:
        row = {"cond": c, "variant": v, "n_pairs": len(d), "n_users": d.user.nunique(), "transfer": d.transfer.mean(),
               "auc_slack": auc(d.slack, d.transfer), "auc_minus_D50": auc(-d.D50, d.transfer),
               "auc_minus_D10": auc(-d.D10, d.transfer), "auc_slack_minus_D50": auc(d.slack - d.D50, d.transfer),
               "auc_slack_minus_D10": auc(d.slack - d.D10, d.transfer), "median_slack": d.slack.median(),
               "median_Dmax": d.Dmax.median(), "median_D50": d.D50.median(), "median_D10": d.D10.median()}
        for k in ("D10", "D50", "Dmax"):
            g = d[d.slack > d[k] + 1e-4]   # the margin of rounding in the stored values
            row[f"share_guaranteed_{k}"] = len(g) / len(d)
            row[f"transfer_guaranteed_{k}"] = g.transfer.mean() if len(g) else np.nan
        # user bootstrap of the slack AUC
        us = d.user.unique()
        idx = {u: g.index.values for u, g in d.reset_index(drop=True).groupby("user")}
        s, y = d.slack.values, d.transfer.values
        rng = np.random.default_rng(2026)
        bs = []
        for _ in range(200):
            i = np.concatenate([idx[u] for u in rng.choice(us, len(us))])
            bs.append(auc(s[i], y[i]))
        row["auc_slack_lo"], row["auc_slack_hi"] = np.nanquantile(bs, [0.025, 0.975])
        rows.append(row)
        if 0 < d.transfer.mean() < 1:
            z = d[["user", "transfer"]].copy()
            for k in ("slack", "D10", "D50"):
                z[k] = (d[k] - d[k].mean()) / d[k].std()
            for k in ("D10", "D50"):   # D10 (the N displacing items) is the main one
                try:
                    fits.append(fit_gee(f"transfer ~ slack + {k}", z, f"{c}:{v}:{k}"))
                except Exception as e:  # separation in a small set
                    print("GEE failed for", c, v, k, repr(e))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "multiplicity_margin_auc.csv"), index=False)
    if fits:
        pd.concat(fits).to_csv(os.path.join(OUT, "multiplicity_margin_gee.csv"), index=False)
    return T


def budget50():
    rows = []
    for f in sorted(glob.glob(os.path.join(REV, "sizectl_*_b50.jsonl"))):
        cond, recs = os.path.basename(f)[8:-10], read(f)
        for n in ("5", "10", "20"):
            for b in (20, 50):
                val, tr, size = [], [], []
                for r in recs:
                    q = r["N"][n]
                    good = {s: x for s, x in q["src"].items() if x[1] and x[0] <= b}
                    val.append(len(good) / len(q["src"]) if q["src"] else np.nan)
                    size.append(np.mean([x[0] for x in good.values()]) if good else np.nan)
                    t = [p[2] for p in q["pairs"] if str(p[0]) in good]
                    tr.append(np.mean(t) if t else np.nan)
                rows.append({"cond": cond, "N": n, "budget": b, **ci_row("src_valid", val), **ci_row("transfer", tr),
                             **ci_row("size", size)})
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "multiplicity_budget50.csv"), index=False)
    return T


def retrain():
    rows = []
    for f in sorted(glob.glob(os.path.join(REV, "retrain_*.jsonl"))):
        cond, recs = os.path.basename(f)[8:-6], read(f)
        for a in ("warm3", "warm15", "scratch15"):
            d = [(r, r["arms"][a]) for r in recs if a in r["arms"]]
            if not d:
                continue
            rows.append({"cond": cond, "arm": a, **ci_row("out_retrained", [x["out"] for _, x in d]),
                         "out_control": np.mean([x["control_out"] for _, x in d]),
                         "median_rank_foldin": np.median([r["rank_foldin"] for r, _ in d]),
                         "median_rank_retrained": np.median([x["rank"] for _, x in d]),
                         "mean_margin_foldin": np.mean([r["margin_foldin"] for r, _ in d]),
                         "mean_margin_retrained": np.mean([x["margin"] for _, x in d]),
                         **ci_row("jac_foldin_retrained", [x["jac_foldin"] for _, x in d]),
                         "jac_orig_foldin": np.mean([r["jac_foldin_orig"] for r, _ in d]),
                         "jac_orig_control": np.mean([x["control_jac_orig"] for _, x in d]),
                         "jac_control_retrained": np.mean([x["jac_control"] for _, x in d]),
                         "score_corr": np.mean([x["score_corr_foldin"] for _, x in d])})
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "multiplicity_retrain.csv"), index=False)
    return T


def show(name, T, cols=None):
    print(f"\n### {name}")
    if T is None or not len(T):
        print("no data yet")
        return
    T = T[cols] if cols else T
    print(T.round(3).to_string(index=False))


def main():
    os.makedirs(OUT, exist_ok=True)
    pd.set_option("display.width", 280)
    show("retraining check", retrain())
    T, M = sizectl()
    show("size control", T, ["cond", "variant", "transfer", "transfer_lo", "transfer_hi", "diff_vs_eg",
                                "diff_vs_eg_lo", "diff_vs_eg_hi", "p_holm", "size", "eg_size", "reached", "src_still_valid",
                                "transfer_if_src_valid"]
         if len(T) else None)
    show("budget 50", budget50())
    P, R = transfer_tables()
    ci = pd.read_csv(os.path.join(OUT, "multiplicity_transfer_ci.csv"))
    show("transfer CIs", ci, ["file", "n_models", "expl", "transfer", "transfer_lo", "transfer_hi", "transfer_n",
                              "src_valid", "size", "target_stab_excl_ref"])
    show("multi-model explainer", R, ["file", "agg", "scope", "n", "multi", "single", "diff", "diff_lo", "diff_hi",
                                      "multi_search_ok", "single_search_ok", "p_holm"])
    show("source test (GEE)", source_test(P), ["fit", "term", "odds_ratio", "or_lo", "or_hi", "p"])
    show("margins", margins(M))


if __name__ == "__main__":
    main()
