"""End-to-end check of the command-line protocol (src/protocol.py) on a synthetic GeoTIFF.

A synthetic map and a known reference are written; `design` draws the sample and the blind sheet;
the sheet is filled from the known reference (as a perfect interpreter would); `estimate` must
return estimates within three standard errors of the true values (a single sample; calibration
over repeated samples is checked in test_estimators.py), and the blind sheet must not reveal the
map class or the stratum.
"""
import csv, json, os, sys, tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.estimators import population_accuracy  # noqa: E402
from src.protocol import SHEET_FIELDS, main  # noqa: E402


def _synthetic(tmp):
    import rasterio
    from rasterio.transform import from_origin
    rng = np.random.default_rng(0)
    H = W = 200
    yy, xx = np.mgrid[:H, :W]
    ref = (((xx // 12) + (yy // 15)) % 3 != 0).astype(np.uint8)       # blocky "plots"
    flip = rng.random((H, W)) < np.where(np.roll(ref, 1, 0) != ref, 0.35, 0.05)
    mp = np.where(flip, 1 - ref, ref).astype(np.uint8)
    mp[:5, :] = 255                                                    # nodata strip
    path = os.path.join(tmp, "map.tif")
    with rasterio.open(path, "w", driver="GTiff", height=H, width=W, count=1, dtype="uint8",
                       crs="EPSG:32649", transform=from_origin(500000, 1600000, 10, 10), nodata=255) as dst:
        dst.write(mp, 1)
    return path, mp, ref


def test_design_and_estimate():
    with tempfile.TemporaryDirectory() as tmp:
        path, mp, ref = _synthetic(tmp)
        out = os.path.join(tmp, "a")
        main(["design", "--map", path, "--strata", "core-boundary", "--n", "600", "--n-min", "30",
              "--seed", "7", "--out", out])
        d = json.load(open(os.path.join(out, "design.json")))
        assert sum(d["n_h"]) == 600 and d["frame_pixels"] == int((mp != 255).sum())
        with open(os.path.join(out, "interpretation_sheet.csv")) as f:
            rows = list(csv.DictReader(f))
        assert list(rows[0].keys()) == SHEET_FIELDS                     # blind: no map class, no stratum
        key = {r["id"]: r for r in csv.DictReader(open(os.path.join(out, "sample_key.csv")))}
        for r in rows:
            k = key[r["id"]]
            r["coffee_fraction"] = "100" if ref[int(k["row"]), int(k["col"])] == 1 else "0"
        with open(os.path.join(out, "filled.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, SHEET_FIELDS); w.writeheader(); w.writerows(rows)
        main(["estimate", "--design", os.path.join(out, "design.json"), "--labels", os.path.join(out, "filled.csv"),
              "--second", os.path.join(out, "filled.csv")])
        rep = json.load(open(os.path.join(out, "report.json")))
        frame = mp != 255
        truth = population_accuracy(mp[frame], ref[frame])
        for q in ("oa", "ua", "pa", "cof"):
            e = rep["estimates"][q]
            assert abs(e["est"] - truth[q]) <= 3 * e["se"], (q, e, truth[q])
        assert rep["second_interpreter"]["disagreement"]["est"] == 0
        assert rep["clear_cut_domain"]["mixed_share"]["est"] == 0


if __name__ == "__main__":
    test_design_and_estimate()
    print("OK test_design_and_estimate")
