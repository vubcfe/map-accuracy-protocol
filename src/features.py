"""Seasonal Sentinel-2 features for the ten ViCoffee-S2 sites, year 2025.

Features: per-pixel median of the clear observations of the 10 bands and NDVI, for the dry season
(1 January - 30 April) and the rainy season (1 June - 31 October): 22 features. An observation is
clear when its SCL class is 4-7 and the date has at least 50% clear pixels over the labelled sites
(`clear_frac_labeled` in data/dates.csv). Pixels without a clear observation get NaN.

The result is cached in data/cache/features_2025.npz.
"""
import csv
import os

import h5py
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# ViCoffee-S2 version 3 (Mendeley Data, doi:10.17632/x72bs74bg6.3), unpacked; see README.md
VICOFFEE = os.environ.get("VICOFFEE_DIR", os.path.join(ROOT, "data", "vicoffee_s2_v3"))
CACHE = os.path.join(ROOT, "data", "cache", "features_2025.npz")
SEASONS = {"dry": ("2025-01-01", "2025-04-30"), "wet": ("2025-06-01", "2025-10-31")}
YEAR_INDEX = 2  # label[2] = 2025
MIN_CLEAR_FRAC = 0.5


def _dates():
    with open(os.path.join(VICOFFEE, "data", "dates.csv")) as f:
        rows = list(csv.DictReader(f))
    return [r["date"] for r in rows], np.array([float(r["clear_frac_labeled"]) for r in rows])


def build():
    dates, clear_frac = _dates()
    S = h5py.File(os.path.join(VICOFFEE, "data", "s2_10m_2023_2025.h5"), "r")
    L = h5py.File(os.path.join(VICOFFEE, "data", "labels_10m.h5"), "r")
    h5dates = [d.decode() for d in S["dates"][:]]
    assert h5dates == dates, "dates.csv and HDF5 dates differ"
    out = {}
    for pid in sorted(L.keys()):
        feats = []
        for lo, hi in SEASONS.values():
            ti = [i for i, d in enumerate(dates) if lo <= d <= hi and clear_frac[i] >= MIN_CLEAR_FRAC]
            X = S[f"labeled/{pid}/X"][ti].astype(np.float32) / 10000.0   # (t, 10, H, W)
            scl = S[f"labeled/{pid}/SCL"][ti]
            ok = (scl >= 4) & (scl <= 7)
            X[~np.broadcast_to(ok[:, None], X.shape)] = np.nan
            ndvi = (X[:, 6] - X[:, 2]) / (X[:, 6] + X[:, 2])
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    feats.append(np.nanmedian(X, axis=0))                 # (10, H, W)
                    feats.append(np.nanmedian(ndvi, axis=0)[None])        # (1, H, W)
        out[f"{pid}_X"] = np.concatenate(feats, 0).astype(np.float32)    # (22, H, W)
        out[f"{pid}_label"] = L[pid]["label"][YEAR_INDEX]
        out[f"{pid}_block"] = L[pid]["block"][:]
    out["n_dates"] = np.array([len([d for d in dates if lo <= d <= hi]) for lo, hi in SEASONS.values()])
    out["n_clear_dates"] = np.array([len([i for i, d in enumerate(dates) if lo <= d <= hi
                                          and clear_frac[i] >= MIN_CLEAR_FRAC]) for lo, hi in SEASONS.values()])
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez_compressed(CACHE, **out)


def load():
    """Returns list of sites: dict(pid, X (H, W, 22), label (H, W), block (H, W))."""
    if not os.path.exists(CACHE):
        build()
    z = np.load(CACHE)
    pids = sorted({k.split("_")[0] for k in z.files if k.startswith("p")})
    return [{"pid": p, "X": np.moveaxis(z[f"{p}_X"], 0, -1), "label": z[f"{p}_label"],
             "block": z[f"{p}_block"]} for p in pids]


def block_side_m(variogram_csv=None, frac=0.95, plateau=(400, 1000), unit=90):
    """Block side for spatial CV: smallest multiple of `unit` >= distance where the label
    semivariogram first reaches `frac` of its plateau (mean gamma over `plateau` metres)."""
    p = variogram_csv or os.path.join(VICOFFEE, "qa", "variogram.csv")
    with open(p) as f:
        rows = [(float(r["dist_m"]), float(r["gamma_label"])) for r in csv.DictReader(f)]
    sill = np.mean([g for d, g in rows if plateau[0] <= d <= plateau[1]])
    reach = next(d for d, g in rows if g >= frac * sill)
    return int(np.ceil(reach / unit) * unit), float(reach), float(sill)


if __name__ == "__main__":
    build()
    z = np.load(CACHE)
    print("dates per season", z["n_dates"], "clear dates", z["n_clear_dates"])
    print("block side", block_side_m())
