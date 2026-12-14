"""Aggregate P1 (multiplicity of counterfactual explanations).

One results file per condition (dataset x model family x multiplicity source):
  seeds     <ds>_<model>_k.._l...jsonl        models differ only by init seed
  rashomon  <ds>_<model>_rashomon0.05.jsonl   near-best hyper-parameter configs
  sgd       <ds>_BPRMF-surrogate.jsonl        SGD-trained BPR-MF seeds (ridge surrogate)
For every condition and explainer (per user, then averaged over users):
  src_valid    share of models where the explanation is valid on its own model
  size         mean size of valid explanations
  transfer     among valid explanations, share of the OTHER models where the same
               deletion also removes the target from the top-N
  jaccard      mean pairwise Jaccard of the removed sets across models (valid only)
  target_stab  share of models that also rank the reference target in the top-N
Robust explainers: validity on the ensemble, held-out validity on the other models,
size; compared with the single-model explanation of model 0 on the same held-out
models (exact_greedy_seed0_heldout).
Statistics: user is the unit; paired Wilcoxon (robust vs single on held-out
validity and size) with Holm correction across conditions.
"""
import glob
import json
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rsbench.stats import holm  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
EXPL = ["exact_greedy", "influence", "first_order", "similarity", "random"]
N = 10


def condition(fname):
    b = os.path.basename(fname)[:-6]
    ds = b.split("_")[0]
    if "rashomon" in b:
        src = "rashomon"
    elif "surrogate" in b:
        src = "sgd"
    else:
        src = "seeds"
    model = "BPR-MF" if src == "sgd" else b.split("_")[1]
    return ds, model, src


def jacc(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else np.nan


def main(tag="p1"):
    os.makedirs(OUT, exist_ok=True)
    per_user, robust = [], []
    for f in sorted(glob.glob(os.path.join(ROOT, "results", tag, "*.jsonl"))):
        ds, model, src = condition(f)
        for line in open(f):
            r = json.loads(line)
            n_models = len(r["target_rank"])
            stab = float(np.mean([x < N for x in r["target_rank"]]))
            for e in EXPL:
                ps = r["expl"][e]["per_seed"]
                val = {s: d for s, d in ps.items() if d["valid"]}
                tr = [t[1] for s in val for t in r["expl"][e]["transfer"].get(s, [])]
                sets = [d["removed"] for d in val.values()]
                per_user.append({"dataset": ds, "model": model, "source": src, "user": r["user"],
                                 "active": r["active"], "n_models": n_models, "expl": e,
                                 "src_valid": len(val) / max(len(ps), 1) if ps else np.nan,
                                 "size": np.mean([len(s) for s in sets]) if sets else np.nan,
                                 "transfer": np.mean(tr) if tr else np.nan,
                                 "jaccard": np.mean([jacc(a, b) for a, b in combinations(sets, 2)])
                                 if len(sets) > 1 else np.nan,
                                 "target_stab": stab})
            single = r["expl"].get("exact_greedy_seed0_heldout") or []
            for agg in ("robust_max", "robust_mean"):
                rb = r["expl"].get(agg)
                if not rb:
                    continue
                hv = rb.get("heldout") or []
                robust.append({"dataset": ds, "model": model, "source": src, "user": r["user"], "agg": agg,
                               "ens_valid": int(rb["valid"]), "size": len(rb["removed"]) if rb["valid"] else np.nan,
                               "heldout_valid": np.mean([h[1] for h in hv]) if (rb["valid"] and hv) else
                               (0.0 if hv else np.nan),
                               "single_heldout_valid": np.mean([h[1] for h in single]) if single else np.nan})
    U = pd.DataFrame(per_user)
    R = pd.DataFrame(robust)
    U.to_csv(os.path.join(OUT, f"{tag}_users.csv"), index=False)
    R.to_csv(os.path.join(OUT, f"{tag}_robust_users.csv"), index=False)
    met = ["src_valid", "size", "transfer", "jaccard", "target_stab"]
    summ = U.groupby(["dataset", "model", "source", "expl"])[met].agg(["mean", "sem", "count"])
    summ.to_csv(os.path.join(OUT, f"{tag}_summary.csv"))
    tests, ps = [], []
    if len(R):
        for (ds, mdl, src, agg), d in R.groupby(["dataset", "model", "source", "agg"]):
            x = d.dropna(subset=["heldout_valid", "single_heldout_valid"])
            diff = x.heldout_valid - x.single_heldout_valid
            p = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
            tests.append({"dataset": ds, "model": mdl, "source": src, "agg": agg, "n": len(x),
                          "ens_valid": d.ens_valid.mean(), "robust_heldout": x.heldout_valid.mean(),
                          "single_heldout": x.single_heldout_valid.mean(), "diff": diff.mean(),
                          "robust_size": d["size"].mean(), "wilcoxon_p": p})
            ps.append(p)
        for t, ph in zip(tests, holm(ps)):
            t["p_holm"] = ph
    T = pd.DataFrame(tests)
    T.to_csv(os.path.join(OUT, f"{tag}_robust.csv"), index=False)
    pd.set_option("display.width", 250)
    print(summ.xs("mean", axis=1, level=1).round(3).to_string())
    if len(T):
        print(T.round(4).to_string())


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
