"""Random hyper-parameter search (selection as in tune_als.py).

k log-uniform in [32, 256] rounded to multiples of 16, lambda log-uniform in [1, 300],
alpha log-uniform in [0.5, 30] (iALS), 15 sweeps, init seed = configuration index.
--stage 2 adds a second sample (seeds 100, 101, ...) log-uniform within a factor of 2
around the best configuration of the first stage (k stays within [32, 256]).
Writes results/p1_extended/rs_<ds>_<model>.json and keeps the factors in the model cache.
Usage: python -m experiments.rashomon_search --dataset ml1m --model iALS --n 40 --workers 4
"""
import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

from experiments.multiplicity_common import OUT, fit_cached, load_split
from rsbench import config as C
from rsbench.metrics import eval_users, ranking_metrics, topk_from_score_matrix


def configs(model, n):
    rng = np.random.default_rng(2026)
    out = []
    for i in range(n):
        a, b, c = rng.random(3)
        s = {"k": int(np.clip(round(32 * 8 ** a / 16) * 16, 32, 256)),
             "lam": float(f"{300 ** b:.4g}"), "iters": 15, "seed": i}
        if model == "iALS":
            s["alpha"] = float(f"{0.5 * 60 ** c:.4g}")
        out.append(s)
    return out


def configs_near(model, n, best):
    rng = np.random.default_rng(2027)
    lo, hi = max(32, best["k"] / 2), min(256, best["k"] * 2)
    out = []
    for i in range(n):
        a, b, c = rng.random(3)
        s = {"k": int(np.clip(round(lo * (hi / lo) ** a / 16) * 16, 32, 256)),
             "lam": float(f"{best['lam'] * 2 ** (2 * b - 1):.4g}"), "iters": 15, "seed": 100 + i}
        if model == "iALS":
            s["alpha"] = float(f"{best['alpha'] * 2 ** (2 * c - 1):.4g}")
        out.append(s)
    return out


_S = {}


def job(a):
    ds, model, spec = a
    if not _S:
        sp = load_split(ds, 0)
        _S.update(sp=sp, vu=eval_users(sp, sp.val, C.MAX_TEST_USERS), tu=eval_users(sp, sp.test, C.MAX_TEST_USERS))
    sp, vu, tu, t0 = _S["sp"], _S["vu"], _S["tu"], time.time()
    m = fit_cached(ds, model, spec, sp)
    v = ranking_metrics(topk_from_score_matrix(m.score_users, sp, vu, exclude=sp.train_csr()), vu, sp, sp.val)
    t = ranking_metrics(topk_from_score_matrix(m.score_users, sp, tu), tu, sp, sp.test)
    return {"model": model, **spec, "val_NDCG@10": v["NDCG@10"], "val_R@10": v["R@10"],
            "test_NDCG@10": t["NDCG@10"], "secs": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ml1m")
    ap.add_argument("--model", default="iALS")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--stage", type=int, default=1, choices=[1, 2])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    d = os.path.join(OUT, "smoke") if a.smoke else OUT
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"rs_{a.dataset}_{a.model}.json")
    res = {}
    if os.path.exists(path):
        with open(path) as f:
            res = json.load(f)
    if a.stage == 1:
        plan = configs(a.model, a.n)
    else:
        first = [r for r in res.values() if r["seed"] < 100]
        assert len(first) >= 24, "run stage 1 first"
        best = max(first, key=lambda r: r["val_NDCG@10"])
        print("centre:", {k: best[k] for k in ("k", "lam", "alpha", "seed") if k in best}, flush=True)
        plan = configs_near(a.model, a.n, best)
    todo = [s for s in plan if str(s["seed"]) not in res]
    print(f"search {a.dataset} {a.model}: {len(todo)} configurations to do", flush=True)
    if todo:
        todo.sort(key=lambda s: -s["k"])   # long jobs first
        with mp.get_context("spawn").Pool(min(a.workers, len(todo))) as pool:
            for r in pool.imap_unordered(job, [(a.dataset, a.model, s) for s in todo]):
                res[str(r["seed"])] = r
                with open(path, "w") as f:
                    json.dump(res, f, indent=1)
                print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    v = np.array([r["val_NDCG@10"] for r in res.values()])
    print(f"DONE search stage {a.stage}", a.dataset, a.model, "best val", round(v.max(), 4), "set sizes",
          {e: int((v >= (1 - e) * v.max()).sum()) for e in (0.01, 0.02, 0.05, 0.10)}, flush=True)


if __name__ == "__main__":
    main()
