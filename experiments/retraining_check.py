"""Does the fold-in counterfactual agree with full retraining?

For 60 sampled users whose exact greedy explanation S on model 0 is valid,
S is deleted from the training data and the whole model is retrained
  warm3, warm15  from the factors of model 0 for 3 / 15 sweeps
  scratch15      from the same random initialisation for 15 sweeps (20 users)
and compared with the fold-in solution (item factors fixed). Controls: the same
retraining with nothing deleted (the scratch control is model 0 itself). The global
mean of biased ALS is kept fixed. Ranks and lists exclude the full original profile.
Output: results/p1_extended/retrain_<ds>_<model>.jsonl
Usage: python -m experiments.retraining_check --cond ml1m_iALS --workers 4
"""
import argparse
import copy
import json
import os

import numpy as np

from experiments.multiplicity_common import (N, OUT, build, cache_dir, cand_mask, condition_specs, fit_cached, jac,
                                      load_split, margin, rnd, run_users, solve_scores, top_list)


def warm(m0, spec, model, sp, sweeps):
    init = (m0.P, m0.Q, m0.bu, m0.bi) if model == "ALS" else (m0.P, m0.Q)
    return build(model, dict(spec, iters=sweeps)).fit(sp, init=init)


def control_path(ds, model, spec, sweeps):
    return os.path.join(cache_dir(ds, model, spec) + f"_control{sweeps}", "ctl.npz")


def setup(cond, expl, scratch):
    ds, model, specs, _ = condition_specs(cond + "_seeds")
    sp = load_split(ds, 0)
    m0 = fit_cached(ds, model, specs[0], sp)
    ctl = {}
    for sw in (3, 15):
        z = np.load(control_path(ds, model, specs[0], sw))
        c = build(model, dict(specs[0], iters=sw))
        c.P, c.Q = z["P"], z["Q"]
        if model == "ALS":
            c.bu, c.bi, c.mu = z["bu"], z["bi"], sp.global_mean
        ctl[f"warm{sw}"] = c
    return dict(sp=sp, m0=m0, ctl=ctl, spec=specs[0], model=model, expl=expl, scratch=set(scratch))


def work(c, u):
    sp, m0 = c["sp"], c["m0"]
    S, t = c["expl"][u]["S"], c["expl"][u]["t"]
    items, ratings = m0.profile(u)
    cand = cand_mask(sp.n_items, items, t)
    s0 = m0.rank_scores(m0.P[u])
    sf = solve_scores(m0, items, ratings, S)
    l0, lf = top_list(s0, items), top_list(sf, items)
    _, mo, ro, _ = margin(s0, cand, t)
    _, mf, rf, _ = margin(sf, cand, t)
    rec = {"user": u, "active": int(sp.user_group[u]), "n_items": len(items), "target": t, "S": S,
           "rank_orig": ro, "margin_orig": rnd(mo), "rank_foldin": rf, "margin_foldin": rnd(mf),
           "jac_foldin_orig": rnd(jac(lf, l0)), "arms": {}}
    tr = sp.train
    drop = (tr[:, 0] == u) & np.isin(tr[:, 1], S)
    assert drop.sum() == len(S)
    sp2 = copy.copy(sp)
    sp2.train = tr[~drop]
    for a in ["warm3", "warm15"] + (["scratch15"] if u in c["scratch"] else []):
        if a == "scratch15":
            m, ctl = build(c["model"], c["spec"]).fit(sp2), m0
        else:
            m, ctl = warm(m0, c["spec"], c["model"], sp2, int(a[4:])), c["ctl"][a]
        s, sc = m.rank_scores(m.P[u]), ctl.rank_scores(ctl.P[u])
        lr, lc = top_list(s, items), top_list(sc, items)
        _, mr, rr, _ = margin(s, cand, t)
        _, mc, rc, _ = margin(sc, cand, t)
        rec["arms"][a] = rnd({"rank": rr, "out": int(rr >= N), "margin": mr,
                              "jac_foldin": jac(lr, lf), "jac_orig": jac(lr, l0), "jac_control": jac(lr, lc),
                              "control_rank": rc, "control_out": int(rc >= N), "control_margin": mc,
                              "control_jac_orig": jac(lc, l0),
                              "score_corr_foldin": float(np.corrcoef(s[cand], sf[cand])[0, 1])})
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", default="ml1m_iALS", choices=["ml1m_iALS", "ml1m_ALS", "amazon_iALS"])
    ap.add_argument("--users", type=int, default=60)
    ap.add_argument("--scratch", type=int, default=20)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    ds, model, specs, p1 = condition_specs(a.cond + "_seeds")
    sp = load_split(ds, 0)
    m0 = fit_cached(ds, model, specs[0], sp)
    for sw in (3, 15):
        p = control_path(ds, model, specs[0], sw)
        if not os.path.exists(p):
            os.makedirs(os.path.dirname(p), exist_ok=True)
            c = warm(m0, specs[0], model, sp, sw)
            extra = {"bu": c.bu, "bi": c.bi} if model == "ALS" else {}
            np.savez(p, P=c.P, Q=c.Q, **extra)
    expl = {}
    with open(p1) as f:
        for ln in f:
            r = json.loads(ln)
            e = r["expl"]["exact_greedy"]["per_seed"].get("0")
            if e and e["valid"] and e["removed"]:
                expl[r["user"]] = {"S": e["removed"], "t": r["target"]}
    # random order over both activity strata, so that the first users are a random subset
    users = [int(u) for u in np.random.default_rng(2026).permutation(sorted(expl))[:a.users]]
    print(f"{a.cond}: {len(expl)} users with a valid explanation, {len(users)} used", flush=True)
    out = os.path.join(OUT, "smoke" if a.smoke else "", f"retrain_{a.cond}.jsonl")
    run_users(out, users, setup, (a.cond, {u: expl[u] for u in users}, users[:a.scratch]), work,
              a.workers, a.limit)


if __name__ == "__main__":
    main()
