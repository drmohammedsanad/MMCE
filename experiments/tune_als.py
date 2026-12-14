"""Validation grid search for BiasedALS and ImplicitALS (split seed 0).

Selects on validation NDCG@10 (training items excluded, validation ratings >= 4
are relevant). Writes results/tune_als/<dataset>.json; existing entries are kept.
Usage: python -m experiments.tune_als --datasets ml1m --models ALS,iALS
"""
import argparse
import itertools
import json
import os
import time

import numpy as np

from rsbench import config as C
from rsbench.als import BiasedALS, ImplicitALS
from rsbench.data import load_split
from rsbench.metrics import eval_users, ranking_metrics, rating_metrics, topk_from_score_matrix

GRID = {
    "ALS": dict(k=[32, 64, 128], lam=[3.0, 10.0, 30.0, 100.0]),
    "iALS": dict(k=[64, 128], lam=[1.0, 10.0, 100.0], alpha=[1.0, 5.0, 20.0]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="ml1m")
    ap.add_argument("--models", default="ALS,iALS")
    ap.add_argument("--iters", type=int, default=15)
    a = ap.parse_args()
    out_dir = os.path.join(C.RESULTS, "tune_als")
    os.makedirs(out_dir, exist_ok=True)
    for ds in a.datasets.split(","):
        path = os.path.join(out_dir, f"{ds}.json")
        res = json.load(open(path)) if os.path.exists(path) else {}
        sp = load_split(ds, 0)
        users = eval_users(sp, sp.val, C.MAX_TEST_USERS)
        excl = sp.train_csr()
        for m in a.models.split(","):
            keys = list(GRID[m])
            for vals in itertools.product(*[GRID[m][k] for k in keys]):
                hp = dict(zip(keys, vals))
                tag = f"{m}|" + "|".join(f"{k}={v}" for k, v in hp.items())
                if tag in res:
                    continue
                t0 = time.time()
                cls = BiasedALS if m == "ALS" else ImplicitALS
                model = cls(iters=a.iters, seed=0, **hp).fit(sp)
                top = topk_from_score_matrix(model.score_users, sp, users, exclude=excl)
                r = ranking_metrics(top, users, sp, sp.val)
                row = {"model": m, **hp, "val_NDCG@10": r["NDCG@10"], "val_R@10": r["R@10"],
                       "secs": round(time.time() - t0, 1)}
                if m == "ALS":
                    v = sp.val
                    row["val_RMSE"] = rating_metrics(
                        model.predict(v[:, 0].astype(int), v[:, 1].astype(int)), v, sp)["RMSE"]
                res[tag] = row
                print(ds, tag, {k: round(x, 4) if isinstance(x, float) else x
                                for k, x in row.items()}, flush=True)
                json.dump(res, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
