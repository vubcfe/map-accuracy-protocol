#!/usr/bin/env python3
"""Data for the strata figure (Fig. 2), drawn in TikZ by figures/tikz/fig_strata.tex.

Rebuilds the map of site p08 (dispersed training, 50 blocks, seed 0) exactly as src/experiment.py
does and writes, into figures/data/:
  strata_ref.png, strata_map.png, strata_str.png  colour rasters, each 10 m pixel enlarged to
                                                   8 x 8 image pixels (nearest neighbour), so that
                                                   PDF viewers cannot blur the pixel edges;
  strata_blocks.csv                                training blocks in this site (pixel bounds);
  strata_meta.tex                                  raster size as TeX macros.
"""
import csv, os, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DATA = os.path.join(ROOT, "figures", "data")
COLOURS = {"coffee": "#6b4f2a", "other": "#f2f2f2", "mixed": "#bdbdbd", "boundary": "#f47230"}
UP = 8


def _rgb(hexes, idx):
    pal = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in hexes], np.uint8)
    img = pal[idx]
    return np.repeat(np.repeat(img, UP, 0), UP, 1)


def strata_data(regime="dispersed", budget=50, seed=0, site="p08"):
    from PIL import Image
    from src.estimators import strata_from_map
    from src.experiment import _choose_training, _rf, _sites
    sites = _sites()
    pick, _ = _choose_training(sites, regime, budget, seed)
    tm = [np.zeros(s["label"].shape, bool) for s in sites]
    for si, b in pick:
        tm[si] |= (sites[si]["block"] == b) & (sites[si]["label"] != 255)
    X = np.concatenate([s["X"][m] for s, m in zip(sites, tm)])
    y = np.concatenate([s["label"][m].astype(int) for s, m in zip(sites, tm)])
    model = _rf(seed).fit(X, y)
    si = [s["pid"] for s in sites].index(site)
    s = sites[si]
    H, W, F = s["X"].shape
    mp = model.predict(s["X"].reshape(-1, F)).reshape(H, W)
    st = strata_from_map(mp)
    ref = np.where(s["label"] == 255, 2, s["label"]).astype(int)       # 0 other, 1 coffee, 2 mixed
    c = COLOURS
    os.makedirs(DATA, exist_ok=True)
    Image.fromarray(_rgb([c["other"], c["coffee"], c["mixed"]], ref)).save(os.path.join(DATA, "strata_ref.png"))
    Image.fromarray(_rgb([c["other"], c["coffee"]], mp.astype(int))).save(os.path.join(DATA, "strata_map.png"))
    Image.fromarray(_rgb([c["coffee"], c["other"], c["boundary"]], st.astype(int))).save(
        os.path.join(DATA, "strata_str.png"))
    with open(os.path.join(DATA, "strata_blocks.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["x0", "y0", "x1", "y1"])        # pixel units, y up from the bottom
        for sj, b in pick:
            if sj != si:
                continue
            rr, cc = np.nonzero(s["block"] == b)
            w.writerow([cc.min(), H - 1 - rr.max(), cc.max() + 1, H - rr.min()])
    with open(os.path.join(DATA, "strata_meta.tex"), "w") as f:
        f.write(f"\\def\\strataW{{{W}}}\\def\\strataH{{{H}}}\n")
    print(f"site {site}: {W} x {H} px, {sum(1 for sj, _ in pick if sj == si)} training blocks")


if __name__ == "__main__":
    strata_data()
