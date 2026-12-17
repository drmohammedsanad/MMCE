"""Is transfer explained by explanation size, by margin, or by both?

Per user and source model on which exact greedy (EG) is valid:
  eg          exact greedy, stopped at validity
  eg_pad      the same search continued to the size of the first-order explanation
  eg_rand     EG plus random profile items up to that size
  fo          the first-order explanation itself
  eg_d<x>     the same search continued until the standardised margin is <= -x
Standardised margin: (score of t - N-th best candidate score) / std of the user's
candidate scores, candidates = unseen items other than t. Padding is defined when the
first-order explanation is valid on the source; if it is not larger than EG, the
padded sets equal EG. The search never exceeds the budget.

Each (source, target, variant) row of "pairs":
  [s, s2, variant index, transfer, rank on target, margin on target,
   Dmax, D90, Dtop10, Dtop50]      (D = standardised score disagreement)
Per source, "src"[s][variant] = [size, reached, rank, margin]; "pre"[m] = [rank, margin].

--mode budget50 reruns EG with budget 50 for list lengths 5, 10 and 20.
Usage: python -m experiments.size_margin_controls --cond ml1m_iALS_seeds --workers 4
"""
import argparse
import json
import os

import numpy as np

from experiments.multiplicity_common import (N, OUT, cand_mask, condition_specs, disagreement, fit_all, load_model,
                                      load_split, margin, rnd, run_users, sample_users, solve_scores)
from rsbench.cf import greedy_path

DELTAS = [0.0, 0.25, 0.5, 1.0]
VARIANTS = ["eg", "eg_pad", "eg_rand", "fo"] + [f"eg_d{d:g}" for d in DELTAS]


def setup(cond, old, budget):
    ds, model, specs, _ = condition_specs(cond)
    sp = load_split(ds, 0)
    return dict(sp=sp, ms=[load_model(ds, model, s, sp) for s in specs], old=old, budget=budget)


def work(c, u):
    o, ms = c["old"][u], c["ms"]
    items, ratings = ms[0].profile(u)
    t = o["t"]
    cand = cand_mask(c["sp"].n_items, items, t)
    pre = [margin(solve_scores(m, items, ratings), cand, t) for m in ms]
    ok = [s for s in range(len(ms)) if pre[s][2] < N]
    src, pairs, agree = {}, [], []
    for s in ok:
        m = ms[s]
        old_eg, old_fo = o["eg"].get(str(s)), o["fo"].get(str(s))
        fo_ok = bool(old_fo and old_fo["valid"])
        need = len(old_fo["removed"]) if fo_ok else 0
        path, tr = greedy_path(m, items, ratings, t, N, cand, lambda step, rk, mg: step >= c["budget"] or
                           (rk >= N and mg <= -max(DELTAS) and step >= need))
        k0 = next((k for k, (rk, _) in enumerate(tr) if rk >= N), None)
        if old_eg is not None:   # reproduces the stored explanation?
            agree.append(int(old_eg["valid"] == (k0 is not None) and
                             (k0 is None or set(path[:k0]) == set(old_eg["removed"]))))
        if not k0:
            continue
        sets = {"eg": (path[:k0], 1)}
        if fo_ok:
            kp = min(max(k0, need), len(path))
            sets["eg_pad"] = (path[:kp], int(kp >= need))
            rest = np.setdiff1d(items, path[:k0])
            extra = np.random.default_rng([2026, u, s]).choice(
                rest, min(max(need - k0, 0), len(rest) - 1), replace=False)
            sets["eg_rand"] = (path[:k0] + [int(x) for x in extra], 1)
            sets["fo"] = (old_fo["removed"], 1)
        for d in DELTAS:
            kd = next((k for k in range(k0, len(tr)) if tr[k][1] <= -d), None)
            sets[f"eg_d{d:g}"] = (path[:kd], 1) if kd is not None else (path, 0)
        src[s], memo = {}, {}
        for v, (S, reached) in sets.items():
            key = tuple(sorted(S))
            if key not in memo:
                s1 = solve_scores(m, items, ratings, S)
                _, mg, rk, sd = margin(s1, cand, t)
                rows = []
                for s2 in ok:
                    if s2 == s:
                        continue
                    z = solve_scores(ms[s2], items, ratings, S)
                    _, mg2, rk2, sd2 = margin(z, cand, t)
                    rows.append([s2, int(rk2 >= N), rk2, rnd(mg2)] +
                                rnd(disagreement(s1, sd, z, sd2, cand, t)))
                memo[key] = (rk, mg, rows)
            rk, mg, rows = memo[key]
            src[s][v] = [len(S), reached, rk, rnd(mg)]
            vi = VARIANTS.index(v)
            pairs += [[s, r[0], vi] + r[1:] for r in rows]
    return {"user": u, "active": int(c["sp"].user_group[u]), "n_items": len(items), "target": t,
            "pre": [[p[2], rnd(p[1])] for p in pre], "same_eg_as_p1": agree, "src": src, "pairs": pairs}


def work50(c, u):
    """Budget 50, list lengths 5 / 10 / 20. A smaller budget is a prefix of the same
    search, so validity at budget B means valid and size <= B."""
    ms = c["ms"]
    items, ratings = ms[0].profile(u)
    t = c["old"][u]["t"]
    cand = cand_mask(c["sp"].n_items, items, t)
    rec = {"user": u, "active": int(c["sp"].user_group[u]), "n_items": len(items), "target": t, "N": {}}
    base = [solve_scores(m, items, ratings) for m in ms]
    for n in (5, 10, 20):
        pre = [margin(b, cand, t, n) for b in base]
        ok = [s for s in range(len(ms)) if pre[s][2] < n]
        src, pairs = {}, []
        for s in ok:
            path, tr = greedy_path(ms[s], items, ratings, t, n, cand,
                               lambda step, rk, mg: rk >= n or step >= c["budget"])
            valid = tr[-1][0] >= n
            src[s] = [len(path), int(valid), tr[-1][0], rnd(tr[-1][1])]
            if not valid:
                continue
            for s2 in ok:
                if s2 != s:
                    _, mg2, rk2, _ = margin(solve_scores(ms[s2], items, ratings, path), cand, t, n)
                    pairs.append([s, s2, int(rk2 >= n), rk2, rnd(mg2)])
        rec["N"][n] = {"pre": [[p[2], rnd(p[1])] for p in pre], "src": src, "pairs": pairs}
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", default="ml1m_iALS_seeds")
    ap.add_argument("--mode", default="size", choices=["size", "budget50"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    ds, model, specs, p1 = condition_specs(a.cond)
    fit_all(ds, model, specs, a.workers)
    old = {}
    with open(p1) as f:
        for ln in f:
            r = json.loads(ln)
            old[r["user"]] = {"t": r["target"], "eg": r["expl"]["exact_greedy"]["per_seed"],
                              "fo": r["expl"]["first_order"]["per_seed"]}
    users = [int(u) for u in sample_users(load_split(ds, 0))[1] if int(u) in old]
    print(f"{a.cond}: {len(users)} of {len(old)} users of the existing file are in the sample", flush=True)
    if a.smoke:   # a mix of active and less active users
        users = users[::max(1, len(users) // (a.limit or 5))]
    b50 = a.mode == "budget50"
    out = os.path.join(OUT, "smoke" if a.smoke else "", f"sizectl_{a.cond}{'_b50' if b50 else ''}.jsonl")
    run_users(out, users, setup, (a.cond, old, 50 if b50 else 20), work50 if b50 else work, a.workers, a.limit)


if __name__ == "__main__":
    main()
