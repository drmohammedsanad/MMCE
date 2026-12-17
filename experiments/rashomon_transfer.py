"""The protocol of p1_multiplicity.py on larger Rashomon sets.

The set holds the configurations of the random search whose validation NDCG@10 is
within eps of the best one. At most 10 models are used:
  --pick best    the 10 best (default)
  --pick spread  the best one plus 9 drawn at random from the set (seed 2026)
Model 0 is the best configuration. Records have the p1 format, plus "eg_pairs":
[s, s2, transfer, rank, margin, Dmax, D90, Dtop10, Dtop50] for exact greedy and
"eg_src"[s] = [size, rank, margin] (standardised, see size_margin_controls.py).
Usage: python -m experiments.rashomon_transfer --dataset ml1m --model iALS --eps 0.05
"""
import argparse
import json
import os

import numpy as np

from experiments.p1_multiplicity import METHODS
from experiments.multiplicity_common import (N, OUT, cand_mask, disagreement, fit_all, jac, load_model, load_split, margin,
                                      rnd, run_users, sample_users, solve_scores)
from rsbench.cf import check_removal, explain, explain_robust, rank_of
from rsbench.metrics import ranking_metrics, topk_from_score_matrix

CAP, BUDGET = 10, 20


def setup(ds, model, specs):
    sp = load_split(ds, 0)
    return dict(sp=sp, ms=[load_model(ds, model, s, sp) for s in specs], ens=min(5, max(1, len(specs) // 2)))


def work(c, u):
    ms, sp, n_ens = c["ms"], c["sp"], c["ens"]
    items, ratings = ms[0].profile(u)
    if len(items) < 3:
        return None
    seen = list(map(int, items))
    s0 = ms[0].rank_scores(ms[0].P[u])
    s0[seen] = -np.inf
    t = int(np.argmax(s0))
    ranks = [rank_of(m, m.P[u], seen, t) for m in ms]
    ok = [s for s in range(len(ms)) if ranks[s] < N]
    rec = {"user": u, "active": int(sp.user_group[u]), "n_items": len(items), "target": t,
           "target_head": int(sp.item_group[t]), "target_rank": ranks, "expl": {}}

    def check(S, targets):
        out = []
        for s2 in targets:
            v, r0, r1 = check_removal(ms[s2], items, ratings, S, t, N)
            out.append([s2, int(v), r0, r1])
        return out

    for meth in METHODS:
        per = {s: explain(ms[s], items, ratings, t, N, method=meth, budget=BUDGET,
                          rng=np.random.default_rng(1000 * u + s)) for s in ok}
        rec["expl"][meth] = {"per_seed": {str(s): e for s, e in per.items()},
                             "transfer": {str(s): check(e["removed"], [x for x in ok if x != s])
                                          for s, e in per.items() if e["valid"]}}
    held = [s for s in range(n_ens, len(ms)) if ranks[s] < N]
    ens = [ms[s] for s in range(n_ens) if ranks[s] < N]
    for agg in ("max", "mean"):
        e = explain_robust(ens, items, ratings, t, N, budget=BUDGET, agg=agg)
        rec["expl"][f"robust_{agg}"] = {"removed": e["removed"], "valid": e["valid"], "n_ens": len(ens),
                                        "heldout": check(e["removed"], held)}
    e0 = rec["expl"]["exact_greedy"]["per_seed"].get("0")
    if e0 is not None and e0["valid"]:
        rec["expl"]["exact_greedy_seed0_heldout"] = check(e0["removed"], held)
    cand = cand_mask(sp.n_items, items, t)
    rec["eg_src"], rec["eg_pairs"] = {}, []
    for s, e in rec["expl"]["exact_greedy"]["per_seed"].items():
        if not e["valid"]:
            continue
        a = solve_scores(ms[int(s)], items, ratings, e["removed"])
        _, mg, rk, sd = margin(a, cand, t)
        rec["eg_src"][s] = [len(e["removed"]), rk, rnd(mg)]
        for s2 in ok:
            if s2 != int(s):
                z = solve_scores(ms[s2], items, ratings, e["removed"])
                _, mg2, rk2, sd2 = margin(z, cand, t)
                rec["eg_pairs"].append([int(s), s2, int(rk2 >= N), rk2, rnd(mg2)] +
                                       rnd(disagreement(a, sd, z, sd2, cand, t)))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ml1m")
    ap.add_argument("--model", default="iALS")
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--pick", default="best", choices=["best", "spread"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    d = os.path.join(OUT, "smoke") if a.smoke else OUT
    with open(os.path.join(d, f"rs_{a.dataset}_{a.model}.json")) as f:
        rows = sorted(json.load(f).values(), key=lambda r: -r["val_NDCG@10"])
    inset = [r for r in rows if r["val_NDCG@10"] >= (1 - a.eps) * rows[0]["val_NDCG@10"]]
    n_in = len(inset)
    if a.pick == "spread" and n_in <= CAP:
        print(f"DONE {a.dataset} {a.model} eps {a.eps:g}: spread equals best ({n_in} configurations)", flush=True)
        return
    if a.pick == "spread" and n_in > CAP:
        idx = np.sort(np.random.default_rng(2026).choice(np.arange(1, n_in), CAP - 1, replace=False))
        inset = [inset[0]] + [inset[i] for i in idx]
    inset = inset[:CAP]
    stem = os.path.join(d, f"rashomon_{a.dataset}_{a.model}_eps{a.eps:g}" + ("_spread" if a.pick == "spread" else ""))
    print(f"{os.path.basename(stem)}: {n_in} configurations in the set, {len(inset)} used", flush=True)
    specs = [{k: r[k] for k in ("k", "lam", "alpha", "iters", "seed") if k in r} for r in inset]
    if os.path.exists(stem + "_models.json") and os.path.exists(stem + ".jsonl"):
        with open(stem + "_models.json") as f:
            old = [(m["k"], m["lam"], m["seed"]) for m in json.load(f)["models"]]
        if old != [(s["k"], s["lam"], s["seed"]) for s in specs]:
            raise SystemExit(f"{stem}.jsonl was made with another model set; move it away first")
    fit_all(a.dataset, a.model, specs, a.workers)
    sp = load_split(a.dataset, 0)
    tusers, users = sample_users(sp)
    ref, info = None, []
    for r, s in zip(inset, specs):
        top = topk_from_score_matrix(load_model(a.dataset, a.model, s, sp).score_users, sp, tusers)
        ref = top if ref is None else ref
        info.append({**s, "val_NDCG@10": r["val_NDCG@10"],
                     "test_NDCG@10": ranking_metrics(top, tusers, sp, sp.test)["NDCG@10"],
                     "top10_jaccard_vs_ref": float(np.mean([jac(x, y) for x, y in zip(ref, top)]))})
    with open(stem + "_models.json", "w") as f:
        json.dump({"dataset": a.dataset, "model": a.model, "eps": a.eps, "pick": a.pick, "n_in_set": n_in,
                   "models": info}, f, indent=1)
    if len(inset) < 2:
        print(f"DONE {os.path.basename(stem)}: fewer than two models, nothing to compare", flush=True)
        return
    if a.smoke:
        users = users[::max(1, len(users) // (a.limit or 5))]
    run_users(stem + ".jsonl", users, setup, (a.dataset, a.model, specs), work, a.workers, a.limit)


if __name__ == "__main__":
    main()
