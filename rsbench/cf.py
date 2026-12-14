"""Exact counterfactual explanations (interface only).

The implementation belongs to a method that is still under review and will be
added to this repository once it is published. Calling these functions raises
NotImplementedError.
"""

_MSG = ("The exact counterfactual explainer is not included in this release yet; "
        "see the README.")


class FoldInState:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(_MSG)


def rank_of(model, p, seen, t):
    raise NotImplementedError(_MSG)


def explain(model, items, ratings, t, N, method="exact_greedy", budget=20, rng=None, min_keep=1):
    raise NotImplementedError(_MSG)


def explain_robust(models, items, ratings, t, N, budget=20, min_keep=1, agg="max"):
    raise NotImplementedError(_MSG)


def check_removal(model, items, ratings, removed, t, N):
    raise NotImplementedError(_MSG)
