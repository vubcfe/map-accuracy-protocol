#!/usr/bin/env python3
"""Command-line implementation of the protocol for a binary crop map (1 = crop, 0 = other).

  design    Step 1: frame, strata, allocation and a stratified random sample.
            Writes a blind interpretation sheet (Step 2) and a separate key file.
  estimate  Step 3: error matrix in area proportions, OA/UA/PA, crop area with 95 % intervals,
            the domain of clear-cut units, and interpreter disagreement converted to q.

Example
  python -m src.protocol design --map coffee_2025.tif --region communes.gpkg \\
      --exclude training_sites.gpkg --buffer 270 --strata core-boundary --n 800 --n-min 30 \\
      --seed 1 --out assessment/
  # interpreters fill assessment/interpretation_sheet.csv (and a copy for the second interpreter)
  python -m src.protocol estimate --design assessment/design.json \\
      --labels assessment/interpretation_sheet.csv --second assessment/second_interpreter.csv

The map must be in a projected CRS with square pixels; pixels outside the region or equal to the
nodata value are outside the frame.
"""
import argparse, csv, hashlib, json, os, sys

import numpy as np

from src.estimators import (Z95, accuracy_estimates, allocate, domain_accuracy, draw, error_matrix,
                            mean_estimate, q_from_disagreement, strata_from_map)

# coffee-fraction classes recorded by the interpreter (Step 2) -> (reference class, clear-cut?)
FRACTION_CLASSES = {"0": (0, 1), "<30": (0, 1), "30-50": (0, 0), "50-70": (1, 0), ">70": (1, 1), "100": (1, 1)}
SHEET_FIELDS = ["id", "x", "y", "lon", "lat", "coffee_fraction", "confidence", "other_cover",
                "vhr_source", "vhr_date", "vhr_over_12_months", "s2_change_after_vhr", "comment"]
STRATUM_NAMES = {"map": ["map crop", "map other"], "core-boundary": ["core crop", "core other", "boundary"]}


def _vector_mask(path, src, buffer_m=0.0):
    import geopandas as gpd
    from rasterio.features import geometry_mask
    g = gpd.read_file(path).to_crs(src.crs)
    geoms = g.geometry.buffer(buffer_m) if buffer_m else g.geometry
    return ~geometry_mask(list(geoms), out_shape=(src.height, src.width), transform=src.transform)


def design(a):
    import rasterio
    with rasterio.open(a.map) as src:
        m = src.read(1)
        nodata = src.nodata
        frame = np.isin(m, (0, 1)) if nodata is None else (m != nodata) & np.isin(m, (0, 1))
        if a.region:
            frame &= _vector_mask(a.region, src)
        if a.exclude:
            frame &= ~_vector_mask(a.exclude, src, a.buffer)
        transform, crs = src.transform, src.crs
        px_area = abs(transform.a * transform.e)
    mm = np.where(frame, m, -1).astype(np.int8)
    if a.strata == "core-boundary":
        st = strata_from_map(mm)              # nodata/outside neighbours (-1) are ignored
        S_h = [np.sqrt(a.u_core * (1 - a.u_core))] * 2 + [np.sqrt(a.u_boundary * (1 - a.u_boundary))]
    else:
        st = np.where(mm == 1, 0, 1).astype(np.int8)
        S_h = [np.sqrt(a.u_core * (1 - a.u_core))] * 2
    H = len(S_h)
    idx_by = [np.flatnonzero(frame.ravel() & (st.ravel() == k)) for k in range(H)]
    N_h = np.array([len(i) for i in idx_by])
    n_h = allocate(a.n, N_h, S_h, min(a.n_min, a.n // H))
    W = N_h / N_h.sum()
    se_anticipated = float(np.sqrt(np.sum(W ** 2 * np.square(S_h) / np.maximum(n_h, 1))))
    rng = np.random.default_rng(a.seed)
    u, h = draw(rng, idx_by, n_h)
    rows, cols = np.unravel_index(u, m.shape)
    xs, ys = rasterio.transform.xy(transform, rows, cols)
    try:
        from pyproj import Transformer
        lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(xs, ys)
    except Exception:
        lon = lat = [""] * len(u)
    order = rng.permutation(len(u))            # blind: random order, no map class or stratum
    os.makedirs(a.out, exist_ok=True)
    ids = [f"U{i + 1:05d}" for i in range(len(u))]
    with open(os.path.join(a.out, "interpretation_sheet.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(SHEET_FIELDS)
        for i in order:
            w.writerow([ids[i], f"{xs[i]:.2f}", f"{ys[i]:.2f}", f"{lon[i]:.6f}" if lon[0] != "" else "",
                        f"{lat[i]:.6f}" if lat[0] != "" else ""] + [""] * (len(SHEET_FIELDS) - 5))
    with open(os.path.join(a.out, "sample_key.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "row", "col", "stratum", "map_class"])
        for i in range(len(u)):
            w.writerow([ids[i], int(rows[i]), int(cols[i]), int(h[i]), int(m[rows[i], cols[i]])])
    info = {"map": os.path.abspath(a.map), "map_sha256": hashlib.sha256(open(a.map, "rb").read()).hexdigest(),
            "crs": str(crs), "pixel_area_m2": px_area, "frame_pixels": int(frame.sum()),
            "frame_area_ha": float(frame.sum() * px_area / 1e4),
            "map_crop_area_ha": float((frame & (m == 1)).sum() * px_area / 1e4), "strata": a.strata,
            "stratum_names": STRATUM_NAMES[a.strata], "N_h": N_h.tolist(), "n_h": [int(x) for x in n_h],
            "S_h": [float(s) for s in S_h], "n_min": a.n_min, "seed": a.seed,
            "anticipated_se_oa": se_anticipated, "region": a.region, "exclude": a.exclude, "buffer_m": a.buffer,
            "key": "sample_key.csv", "sheet": "interpretation_sheet.csv"}
    json.dump(info, open(os.path.join(a.out, "design.json"), "w"), indent=1)
    print(f"frame {info['frame_pixels']} px ({info['frame_area_ha']:.1f} ha); N_h {N_h.tolist()}; "
          f"n_h {info['n_h']}; anticipated SE(OA) {se_anticipated:.4f}")


def _read(path):
    with open(path, newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def estimate(a):
    d = json.load(open(a.design))
    base = os.path.dirname(os.path.abspath(a.design))
    key = _read(os.path.join(base, d["key"]))
    lab = _read(a.labels)
    ids = [i for i in key if lab.get(i, {}).get("coffee_fraction", "").strip()]
    missing = len(key) - len(ids)
    if missing:
        sys.exit(f"{missing} sample units have no coffee_fraction; a stratified estimate needs all of them")
    bad = {lab[i]["coffee_fraction"] for i in ids} - set(FRACTION_CLASSES)
    if bad:
        sys.exit(f"unknown coffee_fraction values {bad}; use {list(FRACTION_CLASSES)}")
    h = np.array([int(key[i]["stratum"]) for i in ids])
    mp = np.array([int(key[i]["map_class"]) for i in ids])
    rf = np.array([FRACTION_CLASSES[lab[i]["coffee_fraction"]][0] for i in ids])
    clear = np.array([FRACTION_CLASSES[lab[i]["coffee_fraction"]][1] for i in ids])
    N_h = d["N_h"]
    est = accuracy_estimates(h, N_h, mp, rf)
    dom = domain_accuracy(h, N_h, mp, rf, clear)
    P = error_matrix(h, N_h, mp, rf)
    A = d["frame_area_ha"]
    out = {"n": len(ids), "N_h": N_h, "n_h": [int((h == k).sum()) for k in range(len(N_h))],
           "error_matrix_area_proportion": {"rows_map_cols_reference_[crop,other]": P.tolist()},
           "estimates": {q: {"est": v, "se": s, "ci95": [v - Z95 * s, v + Z95 * s]} for q, (v, s) in est.items()},
           "crop_area_ha": {"est": est["cof"][0] * A, "se": est["cof"][1] * A,
                            "ci95": [(est["cof"][0] - Z95 * est["cof"][1]) * A, (est["cof"][0] + Z95 * est["cof"][1]) * A],
                            "pixel_count_ha": d["map_crop_area_ha"]},
           "clear_cut_domain": {q: {"est": v, "se": s} for q, (v, s) in dom.items()}}
    if a.second:
        sec = _read(a.second)
        both = [i for i in ids if sec.get(i, {}).get("coffee_fraction", "").strip() in FRACTION_CLASSES]
        if both:
            hh = np.array([int(key[i]["stratum"]) for i in both])
            r1 = np.array([FRACTION_CLASSES[lab[i]["coffee_fraction"]][0] for i in both])
            r2 = np.array([FRACTION_CLASSES[sec[i]["coffee_fraction"]][0] for i in both])
            dv, ds = mean_estimate(hh, N_h, r1 != r2)
            out["second_interpreter"] = {"n": len(both), "disagreement": {"est": dv, "se": ds,
                                         "ci95": [dv - Z95 * ds, dv + Z95 * ds]},
                                         "q_if_independent": q_from_disagreement(dv),
                                         "expected_oa_bias_if_independent":
                                             q_from_disagreement(dv) * (1 - 2 * est["oa"][0])}
    path = a.out or os.path.join(base, "report.json")
    json.dump(out, open(path, "w"), indent=1)
    e = out["estimates"]
    print(f"OA {100 * e['oa']['est']:.1f} ± {100 * Z95 * e['oa']['se']:.1f} %, "
          f"UA {100 * e['ua']['est']:.1f} ± {100 * Z95 * e['ua']['se']:.1f} %, "
          f"PA {100 * e['pa']['est']:.1f} ± {100 * Z95 * e['pa']['se']:.1f} %, "
          f"crop area {out['crop_area_ha']['est']:.1f} ± {Z95 * out['crop_area_ha']['se']:.1f} ha -> {path}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("design", help="Step 1: strata, allocation, sample, blind sheet")
    d.add_argument("--map", required=True, help="binary GeoTIFF, 1 = crop, 0 = other")
    d.add_argument("--region", help="vector file of the region to assess (default: whole map)")
    d.add_argument("--exclude", help="vector file of training sites to remove from the frame")
    d.add_argument("--buffer", type=float, default=0.0, help="buffer around --exclude, map units (m)")
    d.add_argument("--strata", choices=["map", "core-boundary"], default="map")
    d.add_argument("--n", type=int, required=True)
    d.add_argument("--n-min", type=int, default=30, help="minimum units per stratum")
    d.add_argument("--u-core", type=float, default=0.95, help="anticipated accuracy of map-class / core strata")
    d.add_argument("--u-boundary", type=float, default=0.75, help="anticipated accuracy of the boundary stratum")
    d.add_argument("--seed", type=int, required=True)
    d.add_argument("--out", required=True)
    e = sub.add_parser("estimate", help="Step 3: estimates from the interpreted sample")
    e.add_argument("--design", required=True)
    e.add_argument("--labels", required=True, help="filled interpretation sheet (first interpreter)")
    e.add_argument("--second", help="sheet of the second interpreter (subsample)")
    e.add_argument("--out", help="report path (default: report.json next to design.json)")
    a = p.parse_args(argv)
    design(a) if a.cmd == "design" else estimate(a)


if __name__ == "__main__":
    main()
