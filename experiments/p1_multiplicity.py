"""P1 (IPM): are counterfactual explanations of a recommender stable across
equally accurate models that differ only in their random initialisation?

Protocol
- One data split (split seed 0). S models of the same family and
  hyper-parameters, init seeds 0..S-1 (the "seed Rashomon set").
- Sample users from the test-user pool, stratified active / inactive.
- Target t(u) = the top-1 recommendation of the reference model (seed 0).
- For every seed model in which t is still in u's top-N, compute an exact
  interaction-level counterfactual explanation E_s with each explainer.
- Pairwise: Jaccard(E_s, E_s'), and transfer validity: does deleting E_s
  also push t out of the top-N of model s' (exact re-solve)?
- Robust explainer: multi-model exact greedy on the first R seeds
  ("ensemble"), validity measured on the held-out seeds.

Output: results/p1/<ds>_<model>.jsonl (one record per user) + _models.json.
Usage: python -m experiments.p1_multiplicity --dataset ml1m --model ALS --k 64 --lam 10
"""
import argparse
import json
import os
import time

import numpy as np

from rsbench import config as C
from rsbench.als import BiasedALS, ImplicitALS
from rsbench.cf import check_removal, explain, explain_robust, rank_of
from rsbench.data import load_split
from rsbench.metrics import eval_users, ranking_metrics, topk_from_score_matrix

METHODS = ["exact_greedy", "influence", "first_order", "similarity", "random"]


def build(model, hp, seed):
    if model == "ALS":
        return BiasedALS(k=hp["k"], lam=hp["lam"], iters=hp["iters"], seed=seed)
    return ImplicitALS(k=hp["k"], lam=hp["lam"], alpha=hp["alpha"], iters=hp["iters"], seed=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ml1m")
    ap.add_argument("--model", default="ALS")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--lam", type=float, default=10.0)
    ap.add_argument("--alpha", type=float, default=5.0)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--ens", type=int, default=5, help="seeds used by the robust explainer")
    ap.add_argument("--users", type=int, default=400)
    ap.add_argument("--N", type=int, default=10)
    ap.add_argument("--budget", type=int, default=20)
    ap.add_argument("--tag", default="p1")
    ap.add_argument("--mode", default="seeds", choices=["seeds", "rashomon", "sgd"])
    ap.add_argument("--eps", type=float, default=0.05, help="Rashomon tolerance on val NDCG")
    a = ap.parse_args()
    hp = dict(k=a.k, lam=a.lam, alpha=a.alpha, iters=a.iters)
    out_dir = os.path.join(C.RESULTS, a.tag)
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f"{a.dataset}_{a.model}_k{a.k}_l{a.lam:g}")

    sp = load_split(a.dataset, 0)
    tusers = eval_users(sp, sp.test, C.MAX_TEST_USERS)
    models, minfo = [], []
    if a.mode == "seeds":
        specs = [dict(hp, seed=s) for s in range(a.seeds)]
    elif a.mode == "rashomon":
        # every tuned configuration within eps of the best validation NDCG
        tune = json.load(open(os.path.join(C.RESULTS, "tune_als", f"{a.dataset}.json")))
        rows = sorted([v for v in tune.values() if v["model"] == a.model], key=lambda x: -x["val_NDCG@10"])
        best = rows[0]["val_NDCG@10"]
        specs = [dict(k=r["k"], lam=r["lam"], alpha=r.get("alpha", 1.0), iters=a.iters, seed=0)
                 for r in rows if r["val_NDCG@10"] >= (1 - a.eps) * best]
        stem = os.path.join(out_dir, f"{a.dataset}_{a.model}_rashomon{a.eps:g}")
    else:  # sgd: BPR-MF trained by SGD with different seeds, explained via a ridge surrogate
        specs = [dict(seed=s) for s in range(a.seeds)]
        stem = os.path.join(out_dir, f"{a.dataset}_BPRMF-surrogate")
    if os.path.exists(stem + ".jsonl") and sum(1 for _ in open(stem + ".jsonl")) >= a.users:
        print("already complete:", stem, flush=True)   # do not retrain models for a finished condition
        return
    a.seeds = len(specs)
    a.ens = min(a.ens, max(1, a.seeds // 2))
    for s, spec in enumerate(specs):
        t0 = time.time()
        extra = {}
        if a.mode == "sgd":
            from rsbench.als import FoldInSurrogate
            from rsbench.torch_models import train_ranking
            from rsbench.run import hparams
            bhp = hparams(a.dataset, "BPRMF")
            bm, binfo = train_ranking("BPRMF", sp, spec["seed"], **{k: v for k, v in bhp.items()
                                                                     if k in ("k", "lr", "reg")})
            Pq = bm._cache[1].numpy()
            btop = topk_from_score_matrix(lambda U: bm._cache[0][U].numpy() @ Pq.T, sp, tusers)
            rb = ranking_metrics(btop, tusers, sp, sp.test)
            best_fid, m = -1, None
            for lam in (1.0, 10.0, 100.0):
                cand = FoldInSurrogate(Pq, sp, lam=lam, alpha=1.0)
                ctop = topk_from_score_matrix(cand.score_users, sp, tusers[:1000])
                fid = float(np.mean([len(set(x) & set(y)) / len(set(x) | set(y))
                                     for x, y in zip(ctop, btop[:1000])]))
                if fid > best_fid:
                    best_fid, m, lam_b = fid, cand, lam
            extra = {"bpr_test_NDCG@10": rb["NDCG@10"], "surrogate_lam": lam_b,
                     "surrogate_fidelity_top10_jaccard": best_fid}
        else:
            m = build(a.model, spec, spec["seed"]).fit(sp)
        top = topk_from_score_matrix(m.score_users, sp, tusers)
        r = ranking_metrics(top, tusers, sp, sp.test)
        minfo.append({**spec, "test_NDCG@10": r["NDCG@10"], "UGF": r["UGF"],
                      "APLT": r["APLT"], "secs": round(time.time() - t0, 1), **extra})
        models.append((m, top))
        print(f"model {s} {spec}: NDCG@10 {r['NDCG@10']:.4f} {extra} ({minfo[-1]['secs']}s)", flush=True)
    # top-N overlap across seeds (recommendation multiplicity)
    jac = []
    for s in range(1, a.seeds):
        A, B = models[0][1], models[s][1]
        jac.append(float(np.mean([len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(A, B)])))
    json.dump({"hp": hp, "dataset": a.dataset, "model": a.model, "models": minfo,
               "top10_jaccard_vs_seed0": jac}, open(stem + "_models.json", "w"), indent=1)

    # stratified user sample
    rng = np.random.default_rng(2026)
    act = tusers[sp.user_group[tusers] == 1]
    ina = tusers[sp.user_group[tusers] == 0]
    na = min(len(act), a.users // 2)
    users = np.concatenate([rng.choice(act, na, replace=False),
                            rng.choice(ina, min(len(ina), a.users - na), replace=False)])
    done = set()
    if os.path.exists(stem + ".jsonl"):
        done = {json.loads(l)["user"] for l in open(stem + ".jsonl")}
    fout = open(stem + ".jsonl", "a")
    ms = [m for m, _ in models]
    ens, held = ms[:a.ens], list(range(a.ens, a.seeds))
    for n, u in enumerate(users):
        u = int(u)
        if u in done:
            continue
        t0 = time.time()
        items, ratings = ms[0].profile(u)
        if len(items) < 3:
            continue
        seen = list(map(int, items))
        p0 = ms[0].P[u]
        s0 = ms[0].rank_scores(p0)
        s0[seen] = -np.inf
        t = int(np.argmax(s0))
        ranks = [rank_of(m, m.P[u], seen, t) for m in ms]
        rec = {"user": u, "active": int(sp.user_group[u]), "n_items": len(items),
               "target": t, "target_head": int(sp.item_group[t]), "target_rank": ranks,
               "expl": {}}
        for meth in METHODS:
            per = {}
            for s, m in enumerate(ms):
                if ranks[s] >= a.N:
                    continue
                e = explain(m, items, ratings, t, a.N, method=meth, budget=a.budget,
                            rng=np.random.default_rng(1000 * u + s))
                per[s] = e
            trans = {}
            for s, e in per.items():
                if not e["valid"]:
                    continue
                row = []
                for s2, m2 in enumerate(ms):
                    if s2 == s or ranks[s2] >= a.N:
                        continue
                    v, r0, r1 = check_removal(m2, items, ratings, e["removed"], t, a.N)
                    row.append([s2, int(v), r0, r1])
                trans[s] = row
            rec["expl"][meth] = {"per_seed": {str(s): e for s, e in per.items()},
                                 "transfer": {str(s): r for s, r in trans.items()}}
        # robust explainer on the ensemble seeds, evaluated on held-out seeds
        ens_ok = [m for s, m in enumerate(ens) if ranks[s] < a.N]
        if ens_ok:
            for agg in ("max", "mean"):
                e = explain_robust(ens_ok, items, ratings, t, a.N, budget=a.budget, agg=agg)
                hv = []
                for s2 in held:
                    if ranks[s2] >= a.N:
                        continue
                    v, r0, r1 = check_removal(ms[s2], items, ratings, e["removed"], t, a.N)
                    hv.append([s2, int(v), r0, r1])
                rec["expl"][f"robust_{agg}"] = {"removed": e["removed"], "valid": e["valid"],
                                                "n_ens": len(ens_ok), "heldout": hv}
            # baseline for the same held-out comparison: single-model exact greedy on seed 0
            e0 = rec["expl"]["exact_greedy"]["per_seed"].get("0")
            if e0 is not None and e0["valid"]:
                hv = []
                for s2 in held:
                    if ranks[s2] >= a.N:
                        continue
                    v, r0, r1 = check_removal(ms[s2], items, ratings, e0["removed"], t, a.N)
                    hv.append([s2, int(v), r0, r1])
                rec["expl"]["exact_greedy_seed0_heldout"] = hv
        rec["secs"] = round(time.time() - t0, 2)
        fout.write(json.dumps(rec) + "\n")
        fout.flush()
        print(f"[{n + 1}/{len(users)}] u={u} n={len(items)} t_in_topN={sum(r < a.N for r in ranks)}/{a.seeds} "
              f"{rec['secs']}s", flush=True)


if __name__ == "__main__":
    main()
