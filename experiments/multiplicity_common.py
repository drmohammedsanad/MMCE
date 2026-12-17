"""Shared pieces of the Rashomon, retraining and size/margin experiments.

* ALS / iALS with the same updates as rsbench.als, solved by Cholesky with one
  BLAS thread (much faster for many small systems); Q'Q is cached for fold-in.
* A model cache (results/model_cache, or MMCE_CACHE), keyed by dataset,
  model and hyper-parameters, shared by the worker processes.
* The user sample of p1_multiplicity.py (split seed 0, rng 2026, 400 users).
* Standardised margins and score disagreement between two models.
* run_users: a resumable process pool that appends one JSON line per user.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402
from scipy.linalg.lapack import dposv  # noqa: E402

from rsbench import config as C  # noqa: E402
from rsbench.als import BiasedALS, ImplicitALS, _csr_views  # noqa: E402
from rsbench.cf import solve_scores  # noqa: E402,F401  (re-exported)
from rsbench.data import load_split  # noqa: E402
from rsbench.metrics import eval_users  # noqa: E402

OUT = os.path.join(C.RESULTS, "p1_extended")
CACHE = os.environ.get("MMCE_CACHE", os.path.join(C.RESULTS, "model_cache"))
N = 10


def _posv(A, b):
    _, x, info = dposv(A, b, lower=1)
    if info != 0:
        x = np.linalg.solve(A, b)
    return x


class FastALS(BiasedALS):
    def _solve(self, ptr, idx, r, F, fb, n):
        k1 = self.k + 1
        lamI = self.lam * np.eye(k1)
        out = np.zeros((n, k1))
        X_all = np.hstack([np.ones((F.shape[0], 1)), F])
        for a in range(n):
            s, e = ptr[a], ptr[a + 1]
            if s == e:
                continue
            j = idx[s:e]
            X = X_all[j]
            out[a] = _posv(X.T @ X + lamI, X.T @ (r[s:e] - self.mu - fb[j]))
        return out[:, 0], out[:, 1:]


class FastiALS(ImplicitALS):
    _bi0 = None
    _A0_for = None

    def _step(self, ptr, idx, r, F, n):
        FtF = F.T @ F + self.lam * np.eye(self.k)
        out = np.zeros((n, self.k))
        for a in range(n):
            s, e = ptr[a], ptr[a + 1]
            if s == e:
                continue
            X = F[idx[s:e]]
            c = 1.0 + self.alpha * r[s:e]
            out[a] = _posv(FtF + (X.T * (c - 1)) @ X, X.T @ c)
        return out

    @property
    def bi(self):
        if self._bi0 is None:
            self._bi0 = np.zeros(self.Q.shape[0])
        return self._bi0

    def foldin_system(self, items, ratings):
        if self._A0_for is not self.Q:
            self._A0 = self.Q.T @ self.Q + self.lam * np.eye(self.k)
            self._A0_for = self.Q
        X = self.Q[items]
        c = 1.0 + self.alpha * np.asarray(ratings, float)
        return self._A0 + (X.T * (c - 1)) @ X, X.T @ c, X, c - 1, c


def build(model, spec):
    if model == "ALS":
        return FastALS(k=spec["k"], lam=spec["lam"], iters=spec["iters"], seed=spec["seed"])
    return FastiALS(k=spec["k"], lam=spec["lam"], alpha=spec["alpha"], iters=spec["iters"], seed=spec["seed"])


def cache_dir(ds, model, spec):
    a = f"_a{spec['alpha']:.6g}" if model == "iALS" else ""
    return os.path.join(CACHE, ds, f"{model}_k{spec['k']}_l{spec['lam']:.6g}{a}_i{spec['iters']}_s{spec['seed']}")


def is_cached(ds, model, spec):
    return os.path.exists(os.path.join(cache_dir(ds, model, spec), "ok"))


def save_model(m, d):
    if os.path.exists(os.path.join(d, "ok")):   # another process saved the same model meanwhile
        return
    os.makedirs(d, exist_ok=True)
    arrs = {"P": m.P, "Q": m.Q}
    if m.kind == "rating":
        arrs.update(bu=m.bu, bi=m.bi)
    for name, arr in arrs.items():
        np.save(os.path.join(d, name + ".npy"), arr)
    with open(os.path.join(d, "ok"), "w") as f:
        f.write("ok")


def load_model(ds, model, spec, sp):
    d = cache_dir(ds, model, spec)
    m = build(model, spec)
    # memory-mapped, so the workers share one copy of the factors
    m.P = np.asarray(np.load(os.path.join(d, "P.npy"), mmap_mode="r"))
    m.Q = np.asarray(np.load(os.path.join(d, "Q.npy"), mmap_mode="r"))
    if model == "ALS":
        m.bu, m.bi = np.load(os.path.join(d, "bu.npy")), np.load(os.path.join(d, "bi.npy"))
        m.mu = sp.global_mean
    if not hasattr(sp, "_uview"):
        sp._uview = _csr_views(sp)[0]
    m.up, m.ui, m.ur = sp._uview
    return m


def fit_cached(ds, model, spec, sp):
    if not is_cached(ds, model, spec):
        save_model(build(model, spec).fit(sp), cache_dir(ds, model, spec))
    return load_model(ds, model, spec, sp)


_FSP = {}


def _fit_job(job):
    ds, model, spec = job
    if ds not in _FSP:
        _FSP[ds] = load_split(ds, 0)
    t = time.time()
    fit_cached(ds, model, spec, _FSP[ds])
    return spec, time.time() - t


def fit_all(ds, model, specs, workers):
    todo = [s for s in specs if not is_cached(ds, model, s)]
    if todo:
        with mp.get_context("spawn").Pool(min(workers, len(todo))) as pool:
            for spec, secs in pool.imap_unordered(_fit_job, [(ds, model, s) for s in todo]):
                print(f"fitted {ds} {model} {spec} {secs:.0f}s", flush=True)


def sample_users(sp, n=400):
    """(test-user pool, the stratified sample of p1_multiplicity.py)."""
    tusers = eval_users(sp, sp.test, C.MAX_TEST_USERS)
    rng = np.random.default_rng(2026)
    act = tusers[sp.user_group[tusers] == 1]
    ina = tusers[sp.user_group[tusers] == 0]
    na = min(len(act), n // 2)
    return tusers, np.concatenate([rng.choice(act, na, replace=False),
                                   rng.choice(ina, min(len(ina), n - na), replace=False)]).astype(int)


SEED_SETS = {"ml1m_iALS": dict(k=128, lam=100.0, alpha=1.0), "amazon_iALS": dict(k=128, lam=100.0, alpha=5.0),
             "douban_iALS": dict(k=128, lam=100.0, alpha=1.0), "ml1m_ALS": dict(k=128, lam=30.0)}


def condition_specs(cond):
    """cond = <ds>_<model>_<seeds|rashomon>: (ds, model, specs, path of the existing P1 results)."""
    ds, model, src = cond.split("_")
    p1 = os.path.join(C.RESULTS, "p1")
    if src == "seeds":
        hp = SEED_SETS[f"{ds}_{model}"]
        return ds, model, [dict(hp, iters=15, seed=s) for s in range(10)], \
            os.path.join(p1, f"{ds}_{model}_k{hp['k']}_l{hp['lam']:g}.jsonl")
    with open(os.path.join(p1, f"{ds}_{model}_rashomon0.05_models.json")) as f:
        info = json.load(f)
    specs = [{k: m[k] for k in ("k", "lam", "alpha", "iters", "seed")} for m in info["models"]]
    return ds, model, specs, os.path.join(p1, f"{ds}_{model}_rashomon0.05.jsonl")


# ---------- scores, margins, disagreement ----------

def cand_mask(n_items, items, t):
    c = np.ones(n_items, bool)
    c[items] = False
    c[t] = False
    return c


def margin(s, cand, t, n=N):
    """(raw margin, standardised margin, rank, std) of t against the n-th best candidate."""
    sc = s[cand]
    sd = float(sc.std())
    raw = float(s[t] - np.partition(sc, len(sc) - n)[len(sc) - n])
    return raw, raw / sd, int((sc > s[t]).sum()), sd


def disagreement(s, sd, s2, sd2, cand, t, tops=(N, 50)):
    """|(s'_j - s'_t) - (s_j - s_t)| in standardised scores over candidates j: max,
    90th percentile, and max over the source model's top-10 and top-50 candidates."""
    d = np.abs((s2[cand] - s2[t]) / sd2 - (s[cand] - s[t]) / sd)
    sc = s[cand]
    out = [float(d.max()), float(np.quantile(d, 0.9))]
    for k in tops:
        out.append(float(d[np.argpartition(-sc, k - 1)[:k]].max()))
    return out


def top_list(s, items, k=N):
    s = s.copy()
    s[items] = -np.inf
    return np.argsort(-s, kind="stable")[:k]


def jac(a, b):
    a, b = set(map(int, a)), set(map(int, b))
    return len(a & b) / len(a | b) if a | b else 1.0


def rnd(x, d=5):
    if isinstance(x, dict):
        return {k: rnd(v, d) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(y, d) for y in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), d)
    return x


# ---------- resumable process pool ----------

def load_done(path):
    """Users already in the file; a half-written last line is dropped."""
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        lines = [x for x in f.read().split("\n") if x.strip()]
    good, done = [], set()
    for ln in lines:
        try:
            done.add(json.loads(ln)["user"])
            good.append(ln)
        except json.JSONDecodeError:
            print("dropped a truncated line in", path, flush=True)
    if len(good) != len(lines):
        with open(path, "w") as f:
            f.write("".join(x + "\n" for x in good))
    return done


_W = {}


def _init(setup, args, work):
    _W["ctx"] = setup(*args)
    _W["work"] = work


def _call(u):
    t = time.time()
    try:
        r = _W["work"](_W["ctx"], u)
        if r is not None:
            r["secs"] = round(time.time() - t, 2)
        return u, r, None
    except Exception:
        return u, None, traceback.format_exc()


def run_users(path, users, setup, args, work, workers, limit=None):
    """Append work(ctx, u) for every user not yet in `path`."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    users = [int(u) for u in users][:limit]
    done = load_done(path)
    todo = [u for u in users if u not in done]
    print(f"{os.path.basename(path)}: {len(todo)} of {len(users)} users to do", flush=True)
    t0, errs = time.time(), 0
    if todo:
        with open(path, "a") as f, mp.get_context("spawn").Pool(
                min(workers, len(todo)), initializer=_init, initargs=(setup, args, work)) as pool:
            for n, (u, r, err) in enumerate(pool.imap_unordered(_call, todo), 1):
                if err:
                    errs += 1
                    print(f"ERROR user {u}\n{err}", flush=True)
                elif r is not None:
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                if n % 10 == 0 or n == len(todo):
                    el = time.time() - t0
                    print(f"[{n}/{len(todo)}] {el:.0f}s elapsed, about {el / n * (len(todo) - n):.0f}s left",
                          flush=True)
    print(f"DONE {os.path.basename(path)} errors={errs}", flush=True)
