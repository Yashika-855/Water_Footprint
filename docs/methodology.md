# Methodology and Reproducibility Record

Reproduction of Emeç et al. (2025), *High-resolution global modeling of wheat's
water footprint using a machine learning ensemble approach*, Ecological Processes.
Scope follows the implementation guide: no new algorithm, target, crop or
novelty. Grey water footprint is out of scope (the paper does not model it).

**Status of this document (December 2026).** Sections 1–9 describe the corrected
pipeline (18,925 locations) through Phase 4. Section 10 (model results) must be
regenerated on the corrected dataset before it is cited. Items marked **TODO** are
to be filled from your own run.

---

## 1. Data used

| Dataset | Role | Notes |
|---|---|---|
| Mialyk et al. ACEA unit water footprint (4TU, DOI 10.4121/7b45bcc6-686b-404d-a910-13c87156716a) | Targets: green, blue, total WF (m³/t) | File used: `wf_unit_wheat_average_2010_2019.nc`. **Record the dataset version (v1/v2/v3) in `metadata/DATA_SOURCES.csv`.** |
| GSWP3-W5E5, ISIMIP3a `obsclim`, daily, 0.5° | 7 climate variables: pr, sfcWind, tasmin, tasmax, hurs, rsds, ps | Scenario `obsclim` (observed). `counterclim`, `spinclim` and `transclim` are synthetic and were not used. |
| GGCMI Phase 3 crop calendar (Zenodo 5062513) | Planting and maturity day | See deviation 3: one file (spring wheat, rainfed) is used for all cells. |
| FAO/UNESCO Digital Soil Map of the World (DSMW) | Soil | Attribute `DOMSOI` (dominant soil unit) only. |

---

## 2. Pipeline summary

1. WF target coarsened 5×5 (≈0.0833° → ≈0.417°) using a NaN-ignoring block mean
   (numpy `nanmean` on reshaped blocks), restricted to wheat cells.
   Green and blue WF are the unweighted mean of the rainfed and irrigated
   values; total WF is green + blue (deviation 2).
2. Crop calendar attached by nearest 0.5° cell; seven-day rule applied.
3. Daily climate aggregated to monthly (precipitation summed, other variables
   averaged), then averaged across years to 12 values per variable.
4. Soil attached by polygon lookup (`geopandas.sjoin`); `DOMSOI` one-hot encoded.
5. All sources joined onto the WF grid **by coordinates (lat, lon), never by row
   position** (`05_build_master_dataset.py`).
6. Seven-day rule applied when building the feature table
   (`features_full.csv`): climate values in non-cultivation months are set to 0.
   The master table keeps the raw climate values and the `grow_mMM` flags.
7. Phase 3: ten engineered growing-season features added (section 8).
8. Phase 4: feature selection on the training rows only (section 9).
9. Cleaning, 80:20 split, StandardScaler fitted on the training set only.
10. K = 5 K-means and Ward hierarchical clustering on the selected features.
11. One AdaBoostRegressor (decision-tree base learner, depth 3, 50 estimators) per
    cluster, per method, per target.
12. Evaluation on the held-out 20%: MAE, MSE, RMSE, MAPE, R² (section 10).

---

## 3. Counts compared with the paper

| Step | Paper | Ours |
|---|---|---|
| Initial geographic locations | 17,897 | 18,977 (cells with both green and blue WF) |
| After crop-calendar match | – | 18,925 (52 cells have no wheat calendar; listed in `results/metrics/integration_unmatched_calendar.csv`) |
| After cleaning | 17,552 | 18,925 |
| Training (80%) | 14,042 | 15,140 |
| Testing (20%) | 3,510 | 3,785 |
| Candidate features | 102 | 211 (201 raw + 10 engineered; see below) |
| Selected features | 20 | 20 |
| Clusters (K) | 5 | 5 |

Candidate features: the feature table has 205 columns = 112 soil (one-hot), 84
climate (7 variables × 12 months), 4 calendar, 2 geographic and 3 targets. That
leaves 202 predictors; one soil dummy (`soil_DOMSOI_Fp`) is constant in the
training rows and is removed, leaving 201. Adding the 10 engineered features gives
211.

**History of the sample size.** An earlier version of this pipeline produced only
2,353 locations. The cause was `xarray`'s `coarsen(...).mean(skipna=True)`, which
did not ignore NaN, so any 5×5 block touching a sea or missing cell became NaN.
The coarsening was replaced with numpy `nanmean` on reshaped blocks
(`src/grids.py`, regression test `tests/test_coarsen_nan.py`). A second error was
also removed: soil and climate had been joined by row position, which matched the
wrong cells; all joins are now by coordinates. Results from the 2,353-row version
were discarded.

---

## 4. Deviations from the paper

| # | Where | Paper | What we did | Why / consequence |
|---|---|---|---|---|
| 1 | Soil features | Not fully specified in the main text; paper mentions hydraulic conductivity, porosity and soil class | Used only `DOMSOI`, one-hot encoded into 112 columns | DSMW has no hydraulic properties. About 2.8% of locations (536) have no soil class (`results/metrics/rows_missing_soil.csv`). |
| 2 | WF target construction | Not described in detail | Green and blue WF are the unweighted mean of the rainfed and irrigated values; total = green + blue | Irrigated and rainfed areas are not used as weights. Blue WF is zero-inflated (about 8.5% of values are below 10 m³/t), so MAPE is unreliable for blue. |
| 3 | Crop calendar | Calendar for the relevant crop and system | One GGCMI file (spring wheat, rainfed) used for all cells | Simplification. Winter wheat and irrigated calendars are not used; this affects which months count as growing months. **TODO: confirm with supervisor.** |
| 4 | Non-cultivation months | Months with ≤ 7 cultivation days are excluded | Climate values in those months set to **0** in the feature table, not NaN; master table keeps raw values and `grow_mMM` flags | NaN made every row incomplete (no location grows wheat all year). A 0 can be confused with a genuine zero (e.g. no rainfall), so the flag columns are kept. |
| 5 | Climate years | 2010–2019 | Climate covers **2011–2019** (all seven files checked; the `pr` file is named `..._2011_2019.nc`) | Only one decade chunk was downloaded; the WF target is a 2010–2019 mean. |
| 6 | AdaBoost settings | Not published in full | sklearn defaults with tree depth 3, 50 estimators | Hyperparameter source is recorded in every model file. |
| 7 | Hierarchical test labels | Not described | Test rows assigned to the nearest training-cluster centroid | `AgglomerativeClustering` has no `predict()`. |
| 8 | Train/test split | 80:20, strategy not stated | Random 80:20, seed 42 | Neighbouring grid cells are spatially correlated, so test scores may be optimistic. A spatially separated split is planned (Phase 5). |
| 9 | Soil coordinate system | n/a | DSMW shapefile has no CRS defined; assumed EPSG:4326 | 536 of 18,925 points have no soil match, mostly coastal cells. |
| 10 | Monthly aggregation | Statistic not stated per variable | Sum for precipitation, mean for the rest | Declared in `config/config.yaml` under `climate.variables`. |
| 11 | Extra features | Not in paper | Ten engineered growing-season features (Phase 3) | Added for exploration. In spatial cross-validation they gave no gain (section 8). |
| 12 | Feature selection | Pearson + XGBoost, top 20 | Pearson + mutual information + XGBoost, collinearity pruning, top 20 | The selection is partly unstable (section 9), so the final lists are one of several near-equivalent choices. |

---

## 5. Data verification (Phase 1)

Checks on the master dataset (`master_wheat_dataset.csv`), all passed:

- 18,925 rows, no missing values in any column, no duplicate rows, no duplicate
  (lat, lon) locations, and no rows removed at the coordinate checks.
- Longitude range −127.29 to 177.71 (−180..180 convention).
- Three constant columns (`wheat_type`, `water_system`, `irrigation`) because one
  calendar file is used for all cells; they carry no information.
- Climate columns are raw (unmasked); minimum temperature does not exceed maximum
  temperature in any month; `n_growing_months` matches the `grow_mMM` flags.
- Row counts at every stage are in `results/metrics/row_ledger_*.csv`.

---

## 6. Exploratory data analysis (Phase 2)

Notebook: `notebooks/10_eda.ipynb`. The EDA used all 18,925 locations, so any
feature decision taken from it must be repeated on the training split only
(section 9).

| Question | Finding |
|---|---|
| Distribution | All targets are strongly right-skewed (skew 5.1 green, 5.9 blue, 4.5 total). Blue WF has a minimum of 0, and 8.5% of blue values are below 10 m³/t. |
| Q1 Rainfall vs green WF | Weak (Spearman ρ = 0.11), not monotonic across quintiles, and the sign changes with latitude band. |
| Q2 Weather associations with green WF | All weak: maximum temperature 0.185, mean temperature 0.161, radiation 0.132. Four predictor pairs have |ρ| ≥ 0.8. |
| Q3 Blue vs green | Blue has much stronger climate associations (humidity ρ = −0.69, annual rainfall −0.64, growing-season rainfall −0.56) than green (maximum |ρ| 0.185). Its difficulty is near-zero values and missing irrigation information, not weak climate signal. |
| Q4 Soil classes | Soil groups differ for all targets (Kruskal–Wallis p < 0.001). Effect sizes η²: green 0.074, blue 0.305, total 0.219, larger than the latitude-band effect (0.042, 0.182, 0.108). Soil is confounded with climate. |
| Q5 Geography | Median green WF is highest at −20° to −10° latitude; blue WF peaks at 10°–20° and is near zero in the humid tropics (0°–10°). |
| Q6 Outliers | Tukey fences on log10 WF: 1,496 outliers for green (209 extreme), 413 for blue (16 extreme, all low), 743 for total (2 extreme). |

Full written Findings are in the notebook (section 10 of the notebook).
536 locations (2.8%) have no soil class (`results/metrics/rows_missing_soil.csv`). The soil tests use 18,378 locations, so 547 are left out in total, including these.

---

## 7. Metrics

- **MAE, MSE, RMSE:** absolute error measures, in m³/t (MSE in m⁶/t²).
- **R²:** share of variance explained; negative means worse than predicting the mean.
- **MAPE:** mean absolute percentage error. **It is unreliable when the target is
  close to zero**, as for blue WF, because small absolute errors become very
  large percentages. Report WMAPE (sum of absolute errors divided by the sum of
  actuals) or MAE alongside it.
- **Test Score:** 100 − MAPE (%), as defined in the paper. Not comparable to R².

---

## 8. Phase 3 — Feature engineering

Ten features computed from each location's own climate, crop calendar and
latitude, using only the growing months (`grow_mMM` flags). They use no target
values and no information from other rows, so there is no leakage between train
and test. Definitions, units and sources are in
`metadata/engineered_feature_dictionary.csv`.

| Feature | Meaning |
|---|---|
| `gs_pr_total` | Total rainfall in the growing months |
| `gs_pr_cv` | Coefficient of variation of monthly growing-season rainfall |
| `gs_tmean` | Mean growing-season temperature |
| `gs_tmax_peak` | Hottest growing-season month (maximum temperature) |
| `gs_gdd` | Growing degree days (base 0 °C) |
| `gs_hurs_mean`, `gs_wind_mean`, `gs_rsds_mean` | Mean growing-season humidity, wind and radiation |
| `gs_et0_total` | Reference evapotranspiration (Hargreaves–Samani, using extraterrestrial radiation from latitude) |
| `gs_aridity_index` | Rainfall divided by ET0 |

Features that need daily data (such as counts of hot days) or soil water
capacity were not built; the reasons are listed in `SKIPPED_FEATURES` in
`src/engineered_features.py`. Unit tests are in `tests/test_engineered_features.py`
and an independent check is in `scripts/06e_spot_check_engineered.py`.

**Does it help?** Spatially blocked 5-fold cross-validation on the 15,140
training rows (R²):

| Target | Raw features | Raw + engineered |
|---|---|---|
| Green WF | 0.229 | 0.212 |
| Blue WF | 0.531 | 0.507 |
| Total WF | 0.354 | 0.324 |

The engineered features do not improve accuracy: the raw monthly columns already
carry the same information. They are still useful as compact, interpretable
descriptors, and several are chosen in Phase 4.

**To confirm with the supervisor:** the Hargreaves–Samani ET0 method and the 0 °C
degree-day base.

---

## 9. Phase 4 — Feature selection

**Purpose.** After Phase 3 there are 211 candidate predictors. Many are
near-duplicates (for example, neighbouring months of one variable), which splits
importance between them. Phase 4 reduces them to 20 per target, as in the paper.

**Data.** All steps use only the 15,140 training rows (80:20 random split,
seed 42). The test rows are never used.

**Methods** (`src/phase4_selection.py`, `scripts/06f_phase4_select.py`):

1. Pearson correlation: linear association of each feature with the target.
2. Mutual information: any association, including non-linear.
3. XGBoost importance: how much a trained gradient-boosted model relies on each
   feature.
4. Collinearity pruning: features are taken in XGBoost-importance order and
   skipped if |r| ≥ 0.9 with a feature already kept, until 20 are kept.
5. Variance inflation factor (VIF) on the final 20.

Every feature has a one-line reason (kept, dropped as a copy of another feature,
or not selected) in `results/metrics/phase4_ranking_<target>.csv`.

**Why the methods disagree.** Pearson sees only linear relationships, mutual
information sees any relationship but is noisy, and XGBoost also captures
interactions. For example, `sfcWind_m02` is among the top XGBoost features for
green WF but has a Pearson correlation near zero. XGBoost importance is used for
the ranking; all three scores are reported.

**Comparison of feature sets** (spatially blocked 5-fold CV on the training rows,
R²; `results/metrics/phase4_selection_cv.csv`):

| Target | All 211 | Top 20 by XGBoost (paper style) | Final 20 (pruned) |
|---|---|---|---|
| Green WF | 0.223 | 0.167 | 0.203 |
| Blue WF | 0.509 | 0.418 | 0.417 |
| Total WF | 0.328 | 0.294 | 0.332 |

Restricting to 20 features costs accuracy for blue WF (0.51 → 0.42). Pruning
near-duplicates improves on the plain top-20 list for green and total WF and is
level for blue.

**Stability** (`scripts/06g_phase4_stability.py`). Correlated features are
interchangeable, so the selection was repeated 5 times, each on a different random
80% of the training rows and with a different seed.

| Target | Features chosen in every repeat | Features ever chosen | Mean overlap between repeats (Jaccard) |
|---|---|---|---|
| Green WF | 4 | 44 | 0.34 |
| Blue WF | 7 | 36 | 0.47 |
| Total WF | 6 | 41 | 0.42 |

Stable cores (chosen in every repeat):

- Green WF: gs_et0_total, tasmax_m10, sfcWind_m10, sfcWind_m02
- Blue WF: gs_tmax_peak, sfcWind_m03, gs_aridity_index, sfcWind_m02, gs_hurs_mean, n_growing_months, sfcWind_m05
- Total WF: gs_et0_total, n_growing_months, sfcWind_m02, gs_gdd, gs_hurs_mean, maturity_doy

The final lists are therefore one reasonable choice among several near-equivalent
ones; the stable cores are the features that can be interpreted with most
confidence.

**Limitations.**

- The cross-validation reuses the training rows that chose the features, so the
  selected sets look slightly better than they would on new data. The test rows
  are untouched.
- Selection used the random split. Because neighbouring cells are correlated, the
  selection must be repeated on the spatially separated split once it is agreed.
- The 20-feature limit follows the paper and is pending supervisor confirmation.

---

## 10. Model results

> **TODO — regenerate.** The previous results table came from the 2,353-row
> dataset (test set 470 locations) and has been removed. Re-run stages 07–09c on
> the corrected dataset and the final feature lists, then fill this table from
> `results/metrics/final_results.csv`.
>
> `python scripts/run_all.py` (or stages 07, 08, 09b, 09, 09c for each target).

| Target | Method | MAE (m³/t) | RMSE | MAPE (%) | WMAPE (%) | R² | Test Score |
|---|---|---|---|---|---|---|---|
| Green WF | K-means + AdaBoost | | | | | | |
| Green WF | Hierarchical + AdaBoost | | | | | | |
| Green WF | Global AdaBoost (baseline) | | | | | | |
| Blue WF | K-means + AdaBoost | | | | | | |
| Blue WF | Hierarchical + AdaBoost | | | | | | |
| Blue WF | Global AdaBoost (baseline) | | | | | | |
| Total WF | K-means + AdaBoost | | | | | | |
| Total WF | Hierarchical + AdaBoost | | | | | | |
| Total WF | Global AdaBoost (baseline) | | | | | | |

Paper reference (overall results, for comparison only): R² 0.52 green, 0.40
blue, 0.69 total.

**Blue WF MAPE.** Blue WF is near zero for many rainfed cells, so small absolute
errors become very large percentages. MAE, WMAPE and R² are the more reliable
measures for blue.

---

## 11. Research questions

| RQ | Finding |
|---|---|
| RQ1: can ML predict wheat WF? | **TODO** after section 10 is regenerated. |
| RQ2: does clustering help? | **TODO** (compare clustered models with the global baseline). |
| RQ3: K-means vs hierarchical | **TODO** |
| RQ4: accuracy per target | **TODO** |

---

## 12. Limitations

- Only one soil attribute (DOMSOI) is available, about 2.8% of locations have no
  soil class, and AdaBoost uses default-style settings.
- One calendar file is used for all cells (deviation 3), and non-cultivation
  months are zero-filled in the feature table (deviation 4); both are modelling
  choices not taken from the paper.
- Climate covers 2011–2019, not 2010–2019 (deviation 5).
- Green and blue WF combine rainfed and irrigated values without area weights
  (deviation 2), and blue WF is zero-inflated.
- The random split may be optimistic for spatial data; a spatially separated
  evaluation is planned.
- Feature selection is partly unstable: correlated features are interchangeable, so
  the final 20 vary between repeats (section 9).
- Results come from a single seed (42) with no confidence intervals, except the
  repeated selection in section 9.

---

## 13. Open decisions for the supervisor

1. Approval of the EDA and Phase 3 features (ET0 method, 0 °C degree-day base).
2. Keep exactly 20 features, or more, given the loss of accuracy for blue WF?
3. Handling of blue WF zeros: which metrics to headline in place of MAPE?
4. Spatially separated train/test split (for example 10° blocks) for the final
   evaluation, and repeating feature selection on it.
5. Use of one calendar file for all cells (deviation 3).

---

## 14. Project rules observed

- No new algorithm, target variable or crop.
- No grey water footprint model.
- The candidate feature list (211 columns) is not claimed to match the paper's
  102; it is written to `metadata/feature_dictionary.csv` and
  `metadata/engineered_feature_dictionary.csv`.
- AdaBoost values are not presented as "paper settings".
- Unmatched or dropped records are counted in `results/metrics/row_ledger_*.csv`.
- Feature selection and scaling use training rows only.

---

## 15. Reproducing the results

Stages 01–05 need the raw climate and other source files, which are not in Git
(only the derived master table is). On a machine without the raw files, start from
the committed master table:

```powershell
python scripts\05d_build_features_from_master.py
python scripts\06_select_features.py --target all
python scripts\06c_engineer_features.py
python scripts\06d_investigate_engineered.py
python scripts\06e_spot_check_engineered.py
python scripts\06f_phase4_select.py
python scripts\06g_phase4_stability.py
python -m pytest tests
```

Then re-run the modelling stages (07, 08, 09b, 09, 09c) for each target.