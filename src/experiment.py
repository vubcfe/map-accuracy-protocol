"""V1: repeated sampling on a fully labelled population.

One call = one labelled training set (regime, budget, seed) -> one map of the ten sites.
Returned metrics, all for the coffee map on the frame P minus training pixels:

  truth                     : oa, ua, pa, cof (coffee proportion) on the whole frame
  cv_random, cv_block, cv_site : estimate and error (estimate - truth) of oa, ua, pa
  <design>_n<n>[_noisy]     : over R repeated samples, for oa, ua, pa, cof:
                               <q>_bias (mean estimate - truth), <q>_sd (empirical SD),
                               <q>_se (mean estimated SE), <q>_cov (95% CI coverage)
  designs: srs, map2 (strata = map classes), prop3 (core coffee, core other, boundary),
           prop3free (as prop3 with a minimum of 20 instead of 100 units per stratum)
  reference: perfect, "_noisy" (flip rate 0.079, two-interpreter disagreement), "_q040" (0.040)
  regimes: clustered (3 random sites), dispersed (all sites), selected (3 most coffee-rich sites,
           post hoc)
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, KFold

from src.estimators import (Z95, accuracy_estimates, allocate, draw, population_accuracy,
                            strata_from_map)
from src.features import block_side_m, load

_SITES = None
N_TREES = 500
S_CORE, S_BOUND = 0.218, 0.433
Q_NOISE = 1 - 0.921
NOISE = {"": 0.0, "_noisy": Q_NOISE, "_q040": 0.040}
SELECTED_SITES = ("p02", "p03", "p07")  # highest hard-label coffee share (post hoc)


def _sites():
    global _SITES
    if _SITES is None:
        _SITES = load()
    return _SITES


def _rf(seed):
    return RandomForestClassifier(n_estimators=N_TREES, n_jobs=-1, random_state=seed)


def _choose_training(sites, regime, budget, seed):
    """List of (site index, block id) chosen as training blocks."""
    for extra in range(100):
        rng = np.random.default_rng([seed, extra])
        site_ids = np.arange(len(sites))
        if regime == "clustered":
            site_ids = rng.choice(site_ids, 3, replace=False)
        elif regime == "selected":
            site_ids = np.array([i for i, s in enumerate(sites) if s["pid"] in SELECTED_SITES])
        elif regime != "dispersed":
            raise ValueError(regime)
        cand = []
        for si in site_ids:
            s = sites[si]
            hard = s["label"] != 255
            for b in np.unique(s["block"][hard]):
                cand.append((si, b))
        pick = [cand[i] for i in rng.choice(len(cand), budget, replace=False)]
        y = np.concatenate([sites[si]["label"][(sites[si]["block"] == b) & (sites[si]["label"] != 255)]
                            for si, b in pick])
        if len(np.unique(y)) == 2:
            return pick, extra
    raise RuntimeError("no two-class training set")


def _cv_scores(X, y, groups, splitter, seed):
    pred = np.empty_like(y)
    for tr, te in splitter.split(X, y, groups):
        pred[te] = _rf(seed).fit(X[tr], y[tr]).predict(X[te])
    return population_accuracy(pred, y)


def run(params, seed):
    sites = _sites()
    regime, budget = params["regime"], int(params["budget"])
    R = int(params.get("repeats", 500))
    ns = params.get("sample_sizes", [100, 300, 700])
    pick, extra = _choose_training(sites, regime, budget, seed)

    # training pixels
    train_mask = [np.zeros(s["label"].shape, bool) for s in sites]
    for si, b in pick:
        s = sites[si]
        train_mask[si] |= (s["block"] == b) & (s["label"] != 255)
    side, _, _ = block_side_m()
    k = side // 90
    Xtr, ytr, gblock, gsite = [], [], [], []
    for si, s in enumerate(sites):
        m = train_mask[si]
        if not m.any():
            continue
        rr, cc = np.nonzero(m)
        Xtr.append(s["X"][m]); ytr.append(s["label"][m].astype(int))
        gblock.append(si * 10000 + (rr // (9 * k)) * 100 + (cc // (9 * k)))
        gsite.append(np.full(len(rr), si))
    Xtr, ytr = np.concatenate(Xtr), np.concatenate(ytr)
    gblock, gsite = np.concatenate(gblock), np.concatenate(gsite)

    # map of all sites
    model = _rf(seed).fit(Xtr, ytr)
    fr_map, fr_ref, fr_str = [], [], []
    for si, s in enumerate(sites):
        H, W, F = s["X"].shape
        mp = model.predict(s["X"].reshape(-1, F)).reshape(H, W)
        st = strata_from_map(mp)
        frame = (s["label"] != 255) & ~train_mask[si]
        fr_map.append(mp[frame]); fr_ref.append(s["label"][frame].astype(int)); fr_str.append(st[frame])
    mp, rf, st = np.concatenate(fr_map), np.concatenate(fr_ref), np.concatenate(fr_str)
    truth = population_accuracy(mp, rf)
    metrics = {"truth": dict(truth)}

    # cross-validation estimates on the training pixels
    cvs = {"cv_random": (KFold(5, shuffle=True, random_state=seed), None),
           "cv_block": (GroupKFold(5, shuffle=True, random_state=seed), gblock)}
    if len(np.unique(gsite)) >= 2:
        cvs["cv_site"] = (GroupKFold(len(np.unique(gsite))), gsite)
    for name, (spl, grp) in cvs.items():
        if grp is not None and len(np.unique(grp)) < spl.get_n_splits():
            continue
        e = _cv_scores(Xtr, ytr, grp, spl, seed)
        metrics[name] = {**{q: e[q] for q in ("oa", "ua", "pa")},
                         **{f"{q}_err": e[q] - truth[q] for q in ("oa", "ua", "pa")}}

    # design-based estimates by repeated sampling; one generator per (design, n, noise)
    designs = {
        "srs": [np.arange(len(mp))],
        "map2": [np.flatnonzero(mp == 1), np.flatnonzero(mp == 0)],
        "prop3": [np.flatnonzero(st == h) for h in range(3)],
        "prop3free": [np.flatnonzero(st == h) for h in range(3)],
    }
    for di, (dname, idx_by) in enumerate(designs.items()):
        N_h = [len(i) for i in idx_by]
        for n in ns:
            if dname == "srs":
                n_h = np.array([n])
            elif dname == "map2":
                n_h = allocate(n, N_h, [1.0, 1.0], min(100, n // 2))
            elif dname == "prop3":
                n_h = allocate(n, N_h, [S_CORE, S_CORE, S_BOUND], min(100, n // 3))
            else:
                n_h = allocate(n, N_h, [S_CORE, S_CORE, S_BOUND], min(20, n // 3))
            for ni, (suffix, q_noise) in enumerate(NOISE.items()):
                rng = np.random.default_rng([seed, 999, di, n, ni])
                acc = {q: [] for q in truth}
                for _ in range(R):
                    u, h = draw(rng, idx_by, n_h)
                    ref = rf[u]
                    if q_noise > 0:
                        flip = rng.random(len(u)) < q_noise
                        ref = np.where(flip, 1 - ref, ref)
                    for q, (v, s) in accuracy_estimates(h, N_h, mp[u], ref).items():
                        acc[q].append((v, s))
                key = f"{dname}_n{n}{suffix}"
                res = {}
                for q, vals in acc.items():
                    v = np.array([a for a, _ in vals]); s = np.array([b for _, b in vals])
                    res[f"{q}_bias"] = float(np.nanmean(v) - truth[q])
                    res[f"{q}_sd"] = float(np.nanstd(v))
                    res[f"{q}_rmse"] = float(np.sqrt(np.nanmean((v - truth[q]) ** 2)))
                    res[f"{q}_se"] = float(np.nanmean(s))
                    res[f"{q}_cov"] = float(np.nanmean(np.abs(v - truth[q]) <= Z95 * s))
                metrics[key] = res
    flat = {f"{m}__{q}": v for m, d in metrics.items() for q, v in d.items()}
    return {"n_test": int(len(mp)), "metrics": {"v1": flat},
            "info": {"n_train": int(len(ytr)), "train_coffee_frac": float(ytr.mean()),
                     "train_sites": sorted({int(si) for si, _ in pick}), "resample_extra": extra,
                     "block_side_m": side, "strata_sizes": [int((st == h).sum()) for h in range(3)],
                     "map_coffee_frac": float(mp.mean())}}
