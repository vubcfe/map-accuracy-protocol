# A design-based protocol for accuracy and area assessment of smallholder perennial crop maps

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24621066.svg)](https://doi.org/10.5281/zenodo.24621066)

This repository holds the code and the per-map results of the MethodsX article *A design-based protocol for accuracy and area assessment of smallholder perennial crop maps, tested against cross-validation on a fully labelled population* (C. V. Bui).

It provides:

- **Estimators** (`src/estimators.py`) for stratified samples (Stehman 2014):
  - overall accuracy and crop proportion;
  - user's and producer's accuracy as combined ratio estimators, so that the strata need not match the map classes;
  - the error matrix in area proportions;
  - accuracy in the domain of clear-cut units, when some units are mixed;
  - the error of one interpreter implied by the disagreement between two.
- **A command-line tool** (`src/protocol.py`) that applies Steps 1 and 3 of the protocol to a binary GeoTIFF map.
- **The validation experiment** (`src/experiment.py`):
  - 120 random-forest coffee maps of the ten ViCoffee-S2 sites;
  - for each map, random, block and leave-one-site-out cross-validation are compared with the true accuracy of the map and with design-based estimates from repeated samples.
- **The scripts** that produce every table, number and figure of the article from `results/`.

## Install

Python 3.12. The pinned versions are those used for the published results:

```bash
pip install -r requirements.txt
```

## Use the protocol on your own map

The map must be a binary GeoTIFF (1 = crop, 0 = other) in a projected coordinate system.

```bash
python -m src.protocol design --map map.tif --region region.gpkg \
    --exclude training_sites.gpkg --buffer 270 \
    --strata core-boundary --n 810 --n-min 30 --seed 1 --out assessment/
```

`design` writes:

- `design.json`: the frame, the stratum sizes `N_h`, the allocation `n_h` and the anticipated standard error;
- `sample_key.csv`: the map class and stratum of each unit;
- `interpretation_sheet.csv`: a blind sheet in random order, without the map class or stratum. The interpreter records the coffee fraction of the 10 m cell in six classes (`0`, `<30`, `30-50`, `50-70`, `>70`, `100`), a confidence flag, the other land cover, the source and date of the VHR image, two date flags and a comment.

After the interpretation:

```bash
python -m src.protocol estimate --design assessment/design.json \
    --labels sheet_1.csv --second sheet_2.csv
```

`estimate` writes `report.json`. It contains:

- the error matrix in area proportions;
- OA, UA and PA with 95 % intervals;
- the crop area with its interval, beside the pixel count of the map;
- the share of mixed units and the clear-cut domain estimates;
- the disagreement `d` between the two interpreters and the implied error `q` of one interpreter.

## Reproduce the article

The tests and every table, number and figure can be rebuilt from `results/` without the dataset:

```bash
make tests      # estimators: SRS special case, Monte Carlo unbiasedness and SE calibration,
                # error matrix; end-to-end run of the tool on a synthetic map
make numbers    # generated/*.tex (tables and \vone{} macros), figures/data/*.csv, checks/v1_hypotheses.md
make figures    # figures/*.pdf from figures/tikz/ (needs pdflatex and pdftoppm)
```

Rerunning the experiment needs ViCoffee-S2 version 3 (Mendeley Data, [doi:10.17632/x72bs74bg6.3](https://doi.org/10.17632/x72bs74bg6.3), CC BY 4.0). Unpack it to `data/vicoffee_s2_v3/` or set `VICOFFEE_DIR`. The code reads:

- `data/dates.csv`
- `data/s2_10m_2023_2025.h5`
- `data/labels_10m.h5`
- `qa/variogram.csv`

```bash
make results    # 12 experiments x 10 seeds = 120 maps, about 50 min
make stratum    # post hoc: true accuracy by stratum, buffered frame, worked example
make numbers figures
```

`scripts/make_diagrams.py` rebuilds the data of the strata figure (site p08).

## Layout

| Path | Content |
|---|---|
| `src/estimators.py` | Estimators, allocation, sampling, core/boundary strata |
| `src/protocol.py` | Command-line tool (`design`, `estimate`) |
| `src/experiment.py`, `src/features.py` | Validation experiment; seasonal Sentinel-2 features |
| `configs/experiment.yaml` | Experiments (regime × number of training blocks) and seeds |
| `results/<experiment>/seed_<s>.json` | One file per map: true accuracy, CV estimates, design-based bias, SD, SE, RMSE and coverage |
| `results/stratum_accuracy.json`, `worked_example.json` | Post hoc analyses |
| `scripts/` | Run the experiment; tables, numbers and figures |
| `figures/tikz/`, `figures/data/` | TikZ/pgfplots sources of the figures and their data |

## Commit identifiers

The result files and the article quote the commit of the author's development repository that produced the results (50994c0). This repository holds the same code as a single commit; since that commit, the experiment code changed in comments only, so rerunning the experiment here gives the same results.

## Citation

Please cite the article and the ViCoffee-S2 dataset (see `CITATION.cff`). The repository is archived on Zenodo: [doi:10.5281/zenodo.24621066](https://doi.org/10.5281/zenodo.24621066) (all versions; this DOI always resolves to the latest version).

## Licence

Code under the MIT licence. The ViCoffee-S2 data are under CC BY 4.0.
