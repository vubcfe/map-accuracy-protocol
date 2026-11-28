"""Stratified estimators of map accuracy and class area.

Estimators follow Stehman (2014), "Estimating area and map accuracy for stratified random
sampling when the strata are different from the map classes": overall accuracy and class
proportion are stratified means; user's and producer's accuracy are combined ratio estimators.
All variances include the finite population correction.

Binary maps: class 1 = coffee, 0 = other.
"""
import numpy as np

Z95 = 1.959963984540054


def strata_from_map(m):
    """Strata from a 2-D binary map with 8-neighbourhood (neighbours outside the grid ignored).

    0 = core class-1 (pixel and all neighbours mapped 1), 1 = core class-0, 2 = boundary.
    """
    H, W = m.shape
    pad = np.pad(m.astype(np.int8), 1, constant_values=-1)
    same = np.ones((H, W), bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == dx == 0:
                continue
            nb = pad[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
            same &= (nb == -1) | (nb == m)
    s = np.full((H, W), 2, np.int8)
    s[same & (m == 1)] = 0
    s[same & (m == 0)] = 1
    return s


def allocate(n, N_h, S_h, n_min):
    """Integer allocation: n_min per stratum, the rest proportional to N_h * S_h, capped at N_h."""
    N_h = np.asarray(N_h, int)
    H = len(N_h)
    alloc = np.minimum(np.full(H, n_min, int), N_h)
    rest = n - alloc.sum()
    w = N_h * np.asarray(S_h, float)
    while rest > 0:
        room = N_h - alloc
        ww = np.where(room > 0, w, 0.0)
        if ww.sum() == 0:
            break
        add = np.floor(rest * ww / ww.sum()).astype(int)
        add = np.minimum(add, room)
        if add.sum() == 0:  # hand out remaining units one by one to the largest weights
            for i in np.argsort(-ww):
                if rest == 0:
                    break
                if room[i] > 0:
                    alloc[i] += 1
                    rest -= 1
            continue
        alloc += add
        rest -= add.sum()
    return alloc


def draw(rng, idx_by_stratum, n_h):
    """Stratified simple random sample without replacement. Returns concatenated unit indices and stratum ids."""
    units, hs = [], []
    for h, (idx, k) in enumerate(zip(idx_by_stratum, n_h)):
        if k == 0:
            continue
        pick = idx[rng.choice(len(idx), size=k, replace=False)]
        units.append(pick)
        hs.append(np.full(k, h))
    return np.concatenate(units), np.concatenate(hs)


def _strat_stats(h, N_h, *cols):
    """Per-stratum means, variances (ddof=1) and covariance of the first two columns."""
    H = len(N_h)
    out = []
    for k in range(H):
        sel = h == k
        nk = sel.sum()
        vals = [c[sel].astype(float) for c in cols]
        means = [v.mean() if nk else 0.0 for v in vals]
        vars_ = [v.var(ddof=1) if nk > 1 else 0.0 for v in vals]
        cov = (np.cov(vals[0], vals[1], ddof=1)[0, 1] if (len(vals) > 1 and nk > 1) else 0.0)
        out.append((nk, means, vars_, cov))
    return out


def mean_estimate(h, N_h, y):
    """Stratified estimate of a population proportion and its standard error."""
    N_h = np.asarray(N_h, float)
    N = N_h.sum()
    est, var = 0.0, 0.0
    for k, (nk, (m,), (v,), _) in enumerate(_strat_stats(h, N_h, y)):
        if nk == 0:
            continue
        W = N_h[k] / N
        est += W * m
        var += W ** 2 * (1 - nk / N_h[k]) * v / nk
    return est, np.sqrt(var)


def ratio_estimate(h, N_h, y, x):
    """Combined ratio estimator R = sum N_h ybar_h / sum N_h xbar_h and its standard error."""
    N_h = np.asarray(N_h, float)
    st = _strat_stats(h, N_h, y, x)
    Y = sum(N_h[k] * s[1][0] for k, s in enumerate(st) if s[0])
    X = sum(N_h[k] * s[1][1] for k, s in enumerate(st) if s[0])
    if X == 0:
        return np.nan, np.nan
    R = Y / X
    var = 0.0
    for k, (nk, _, (vy, vx), cxy) in enumerate(st):
        if nk == 0:
            continue
        var += N_h[k] ** 2 * (1 - nk / N_h[k]) * (vy + R ** 2 * vx - 2 * R * cxy) / nk
    return R, np.sqrt(max(var, 0.0)) / X


def accuracy_estimates(h, N_h, mp, rf):
    """Overall accuracy, user's and producer's accuracy of class 1, and class-1 area proportion.

    h: stratum of each sample unit; N_h: stratum sizes; mp, rf: map and reference class (0/1).
    Returns {name: (estimate, standard error)}.
    """
    mp = np.asarray(mp, int)
    rf = np.asarray(rf, int)
    both = (mp == 1) & (rf == 1)
    return {
        "oa": mean_estimate(h, N_h, mp == rf),
        "cof": mean_estimate(h, N_h, rf == 1),
        "ua": ratio_estimate(h, N_h, both, mp == 1),
        "pa": ratio_estimate(h, N_h, both, rf == 1),
    }


def population_accuracy(mp, rf):
    """True values on the whole population (same quantities as accuracy_estimates)."""
    mp = np.asarray(mp, int)
    rf = np.asarray(rf, int)
    both = ((mp == 1) & (rf == 1)).sum()
    return {"oa": float((mp == rf).mean()), "cof": float((rf == 1).mean()),
            "ua": float(both / max((mp == 1).sum(), 1)), "pa": float(both / max((rf == 1).sum(), 1))}


def error_matrix(h, N_h, mp, rf):
    """Estimated area proportions p_ij = sum_h W_h n_hij / n_h (rows map class, columns reference;
    index 0 = class 1 (coffee), 1 = class 0), for strata that differ from the map classes."""
    N_h = np.asarray(N_h, float)
    W = N_h / N_h.sum()
    P = np.zeros((2, 2))
    for k in range(len(N_h)):
        sel = h == k
        if not sel.any():
            continue
        for i, a in enumerate((1, 0)):
            for j, b in enumerate((1, 0)):
                P[i, j] += W[k] * np.mean((mp[sel] == a) & (rf[sel] == b))
    return P


def domain_accuracy(h, N_h, mp, rf, clear):
    """Accuracy in the domain of clear-cut units (clear = 1), as ratio estimators (Step 3).

    Mixed units stay in the sample with clear = 0, so the stratum sizes are not altered."""
    mp, rf, c = (np.asarray(a, int) for a in (mp, rf, clear))
    both = c * ((mp == 1) & (rf == 1))
    return {"oa": ratio_estimate(h, N_h, c * (mp == rf), c),
            "ua": ratio_estimate(h, N_h, both, c * (mp == 1)),
            "pa": ratio_estimate(h, N_h, both, c * (rf == 1)),
            "mixed_share": mean_estimate(h, N_h, 1 - c)}


def q_from_disagreement(d):
    """Error rate of each of two interpreters who err independently with the same probability q,
    from their disagreement rate d = 2q(1-q)."""
    return (1 - np.sqrt(max(1 - 2 * d, 0.0))) / 2
