#!/usr/bin/env python3
"""Post hoc analyses that need the maps themselves.

  0.4b  true accuracy by stratum;
  0.6a  true OA on a buffered frame (frame minus pixels within BUFFER_M of a training pixel);
  0.6b  worked example: one map (clu_b050, seed 0), one core/boundary sample of n = 300.


Rebuilds every map with the same training selection and random forest seed as src/experiment.py,
checks that the rebuilt overall accuracy equals the logged one, and writes
results/stratum_accuracy.json with per-map stratum sizes and true accuracy per stratum.
"""
import glob, json, os, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scipy.ndimage import distance_transform_edt  # noqa: E402

from src.estimators import Z95, accuracy_estimates, allocate, draw, strata_from_map  # noqa: E402
from src.experiment import S_BOUND, S_CORE, _choose_training, _rf, _sites  # noqa: E402

BUFFER_M = 270
EXAMPLE = ("clu_b050", 0, 20261128)   # experiment, training seed, sampling seed


def worked_example(mp, rf, st, rec):
    idx_by = [np.flatnonzero(st == h) for h in range(3)]
    N_h = np.array([len(i) for i in idx_by])
    n_h = allocate(300, N_h, [S_CORE, S_CORE, S_BOUND], 100)
    u, h = draw(np.random.default_rng(EXAMPLE[2]), idx_by, n_h)
    W = N_h / N_h.sum()
    # error matrix of estimated area proportions: rows map class, columns reference class (1 = coffee)
    P = np.zeros((2, 2))
    for k in range(3):
        sel = h == k
        for i in (1, 0):
            for j in (1, 0):
                P[1 - i, 1 - j] += W[k] * np.mean((mp[u][sel] == i) & (rf[u][sel] == j))
    est = accuracy_estimates(h, list(N_h), mp[u], rf[u])
    m = rec["metrics"]["v1"]
    return {"N_h": N_h.tolist(), "n_h": [int(x) for x in n_h], "sampling_seed": EXAMPLE[2],
            "n_by_stratum_and_cell": [[int(np.sum((h == k) & (mp[u] == i) & (rf[u] == j)))
                                       for i in (1, 0) for j in (1, 0)] for k in range(3)],
            "P": P.tolist(), "est": {q: [float(v), float(s)] for q, (v, s) in est.items()},
            "truth": {q: m[f"truth__{q}"] for q in ("oa", "ua", "pa", "cof")},
            "cv": {cv: {q: m[f"cv_{cv}__{q}"] for q in ("oa", "ua", "pa")} for cv in ("random", "block", "site")},
            "map_cof": float(mp.mean()), "frame_px": int(len(mp))}


def main():
    sites = _sites()
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "*", "seed_*.json"))):
        rec = json.load(open(f))
        p, seed = rec["params"], rec["seed"]
        pick, _ = _choose_training(sites, p["regime"], int(p["budget"]), seed)
        tm = [np.zeros(s["label"].shape, bool) for s in sites]
        for si, b in pick:
            tm[si] |= (sites[si]["block"] == b) & (sites[si]["label"] != 255)
        X = np.concatenate([s["X"][m] for s, m in zip(sites, tm) if m.any()])
        y = np.concatenate([s["label"][m].astype(int) for s, m in zip(sites, tm) if m.any()])
        model = _rf(seed).fit(X, y)
        mp_all, rf_all, st_all, buf_all = [], [], [], []
        for si, s in enumerate(sites):
            H, W, F = s["X"].shape
            mp = model.predict(s["X"].reshape(-1, F)).reshape(H, W)
            st = strata_from_map(mp)
            fr = (s["label"] != 255) & ~tm[si]
            near = (distance_transform_edt(~tm[si]) * 10.0 <= BUFFER_M) if tm[si].any() else np.zeros_like(fr)
            mp_all.append(mp[fr]); rf_all.append(s["label"][fr].astype(int)); st_all.append(st[fr])
            buf_all.append(~near[fr])
        mp, rf, st, keep = map(np.concatenate, (mp_all, rf_all, st_all, buf_all))
        oa = float((mp == rf).mean())
        assert abs(oa - rec["metrics"]["v1"]["truth__oa"]) < 1e-12, (f, oa)
        out.append({"experiment": rec["experiment"], "seed": seed,
                    "share": [float((st == h).mean()) for h in range(3)],
                    "acc": [float((mp[st == h] == rf[st == h]).mean()) for h in range(3)],
                    "error_share_boundary": float(((mp != rf) & (st == 2)).sum() / max((mp != rf).sum(), 1)),
                    "buffer_m": BUFFER_M, "buffer_keep": float(keep.mean()),
                    "truth_oa_buffered": float((mp[keep] == rf[keep]).mean()) if keep.any() else None})
        if (rec["experiment"], seed) == EXAMPLE[:2]:
            json.dump(worked_example(mp, rf, st, rec), open(os.path.join(ROOT, "results", "worked_example.json"), "w"),
                      indent=1)
        print(rec["experiment"], seed, [round(a, 3) for a in out[-1]["acc"]])
    json.dump(out, open(os.path.join(ROOT, "results", "stratum_accuracy.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
