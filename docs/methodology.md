# Methodology and Reproducibility Record

Reproduction of Emeç et al. (2025), *High-resolution global modeling of wheat's
water footprint using a machine learning ensemble approach*, Ecological Processes.
Scope follows the implementation guide: no new algorithm, target, crop or
novelty. Grey water footprint is out of scope (the paper does not model it).

**Status of this document (December 2026).** Sections 1–11 now cover the complete
end-to-end pipeline on the corrected 18,925-location dataset through Phase 5
(clustering, cluster-wise AdaBoost reproduction, comparative baselines, CV tuning,
10° spatial-block generalisation, and independent validation).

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

## 10. Model results (Phase 5)

Evaluated on the untouched 80:20 random test set (`n_train = 15,140`, `n_test = 3,785`,
20 Phase 4 selected features per target) and cross-checked by `scripts/09d_phase5_validate.py`.
Base-paper reproduction models use K-means / Ward hierarchical (`K = 5`) with default
`AdaBoostRegressor` (`n_estimators=50`, `learning_rate=1.0`, `base_max_depth=3`, `loss='linear'`).
Additional comparative baselines (Linear Regression, CV-tuned Random Forest, CV-tuned AdaBoost,
and clearly labelled optional CV-tuned XGBoost) are reported from `results/metrics/phase5_all_models_comparison.csv`.

### Random 80:20 split (base-paper protocol)

| Target | Method | MAE (m³/t) | RMSE (m³/t) | MAPE (%) | WMAPE (%) | R² | Adj. R² | Test Score (1−MAPE) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Green WF | K-means + AdaBoost (default, base) | 1,344.9 | 2,104.0 | 686.3 | 90.2 | 0.159 | 0.155 | −5.863 (−586.3%) |
| Green WF | Hierarchical + AdaBoost (default, base) | 1,467.9 | 2,369.1 | 916.9 | 98.4 | −0.066 | −0.072 | −8.169 (−816.9%) |
| Green WF | Global AdaBoost (default) | 2,817.1 | 3,765.9 | 1,840.6 | 188.9 | −1.694 | −1.708 | −17.406 (−1,740.6%) |
| Green WF | K-means + AdaBoost (CV-tuned) | 758.4 | 1,680.4 | 223.5 | 50.8 | 0.464 | 0.461 | −1.235 (−123.5%) |
| Green WF | Linear Regression (baseline) | 1,034.4 | 2,143.8 | 631.1 | 69.4 | 0.127 | 0.122 | −5.311 (−531.1%) |
| Green WF | Random Forest (CV-tuned) | 600.0 | 1,547.9 | 176.0 | 40.2 | 0.545 | 0.542 | −0.760 (−76.0%) |
| Green WF | XGBoost (optional, CV-tuned) | 652.3 | 1,592.5 | 216.8 | 43.7 | 0.518 | 0.516 | −1.168 (−116.8%) |
| Blue WF | K-means + AdaBoost (default, base) | 394.5 | 558.6 | 6,257.7 | 76.6 | 0.631 | 0.629 | −61.577 (−6,157.7%) |
| Blue WF | Hierarchical + AdaBoost (default, base) | 386.6 | 559.0 | 5,980.2 | 75.1 | 0.630 | 0.628 | −58.802 (−5,880.2%) |
| Blue WF | Global AdaBoost (default) | 488.7 | 650.2 | 7,663.6 | 94.9 | 0.500 | 0.498 | −75.636 (−7,563.6%) |
| Blue WF | K-means + AdaBoost (CV-tuned) | 171.3 | 392.6 | 1,334.9 | 33.3 | 0.818 | 0.817 | −12.349 (−1,234.9%) |
| Blue WF | Linear Regression (baseline) | 348.3 | 682.3 | 3,515.8 | 67.6 | 0.450 | 0.447 | −34.158 (−3,415.8%) |
| Blue WF | Random Forest (CV-tuned) | 130.1 | 351.4 | 930.1 | 25.3 | 0.854 | 0.853 | −8.301 (−830.1%) |
| Blue WF | XGBoost (optional, CV-tuned) | 146.1 | 361.3 | 1,113.8 | 28.4 | 0.846 | 0.845 | −10.138 (−1,013.8%) |
| Total WF | K-means + AdaBoost (default, base) | 1,430.3 | 2,299.1 | 104.8 | 71.3 | 0.242 | 0.238 | −0.048 (−4.8%) |
| Total WF | Hierarchical + AdaBoost (default, base) | 1,458.1 | 2,425.7 | 104.3 | 72.7 | 0.156 | 0.152 | −0.043 (−4.3%) |
| Total WF | Global AdaBoost (default) | 2,281.0 | 3,128.9 | 188.0 | 113.7 | −0.403 | −0.411 | −0.880 (−88.0%) |
| Total WF | K-means + AdaBoost (CV-tuned) | 812.0 | 1,768.6 | 46.0 | 40.5 | 0.552 | 0.549 | 0.540 (54.0%) |
| Total WF | Linear Regression (baseline) | 1,159.1 | 2,261.3 | 71.0 | 57.8 | 0.267 | 0.263 | 0.290 (29.0%) |
| Total WF | Random Forest (CV-tuned) | 604.5 | 1,531.0 | 28.1 | 30.1 | 0.664 | 0.662 | 0.719 (71.9%) |
| Total WF | XGBoost (optional, CV-tuned) | 674.1 | 1,608.2 | 33.8 | 33.6 | 0.629 | 0.627 | 0.662 (66.2%) |

Paper reference (overall results, for comparison only): R² 0.52 green, 0.40 blue, 0.69 total.

### Spatially separated 10° × 10° block 80:20 experiment (`n_train = 15,106` across 118 blocks; `n_test = 3,819` across 30 blocks; 0 overlapping blocks)

Feature selection (`src/phase4_selection.py`), scaling, clustering, and CV tuning were repeated strictly on the 15,106 spatial-train rows (`results/metrics/phase5_spatial_comparison.csv`). Test R² drops substantially when predicting on unseen 10° geographic regions:
- **Green WF:** Random Forest R² 0.545 → 0.275; XGBoost (optional) 0.518 → 0.277; Hierarchical+AdaBoost (tuned) 0.397 → 0.203; K-means+AdaBoost (tuned) 0.464 → 0.168.
- **Blue WF:** Random Forest R² 0.854 → 0.628; XGBoost (optional) 0.846 → 0.543; Hierarchical+AdaBoost (tuned) 0.814 → 0.415; K-means+AdaBoost (tuned) 0.818 → 0.307.
- **Total WF:** XGBoost (optional) R² 0.629 → 0.394; Random Forest 0.664 → 0.371; K-means+AdaBoost (tuned) 0.552 → 0.344; Hierarchical+AdaBoost (tuned) 0.428 → 0.303.

**Near-zero MAPE behaviour.** Although no rows have exact zero targets, 314 random-test rows for `blue_wf` (and 10 for `green_wf`) have values `< 10 m³/t`, causing MAPE to exceed 100% and making Test Score (`1 − MAPE`) negative. Excluding `< 10 m³/t` reduces `blue_wf` Random Forest MAPE from 930.1% to 60.9% (and K-means+AdaBoost tuned from 1,334.9% to 94.1%). MAE, RMSE, WMAPE, MedianAPE, and R² remain well-behaved across all targets.

---

## 11. Research questions

| RQ | Finding |
|---|---|
| RQ1: can ML predict wheat WF? | **Yes.** Under 80:20 random evaluation, tuned Random Forest reaches R² = 0.545 (green), 0.854 (blue), 0.664 (total), and tuned K-means+AdaBoost reaches R² = 0.464, 0.818, 0.552 (outperforming Linear Regression R² = 0.127, 0.450, 0.267). Under strict 10° spatial-block holdout, performance drops (R² = 0.275–0.277 green, 0.628 blue, 0.371–0.394 total), showing spatial autocorrelation inflates random-split scores. |
| RQ2: does clustering help? | **Yes for AdaBoost.** Clustering improves AdaBoost dramatically over a single global AdaBoost model on all three targets: default global AdaBoost R² = −1.694 / 0.500 / −0.403 vs default K-means+AdaBoost 0.159 / 0.631 / 0.242; tuned global AdaBoost R² = 0.133 / 0.756 / 0.321 vs tuned K-means+AdaBoost 0.464 / 0.818 / 0.552. However, unclustered tuned Random Forest still outperforms cluster-wise AdaBoost overall. |
| RQ3: K-means vs hierarchical | **K-means is stronger on random splits; Ward hierarchical is more robust on spatial-block green/blue.** On random 80:20, K-means outperforms Ward for both default (R² 0.159 vs −0.066 green, 0.631 vs 0.630 blue, 0.242 vs 0.156 total) and tuned AdaBoost (0.464 vs 0.397 green, 0.818 vs 0.814 blue, 0.552 vs 0.428 total) because Ward creates imbalanced small clusters (e.g., 372 and 380 rows). On 10° spatial blocks, tuned Hierarchical slightly beats K-means on green (0.203 vs 0.168) and blue (0.415 vs 0.307). |
| RQ4: accuracy per target | **Blue WF has the highest R² (0.854 RF, 0.818 K-means AdaBoost tuned), followed by Total WF (0.664 RF, 0.552) and Green WF (0.545 RF, 0.464).** Conversely, MAPE is worst for Blue WF (930%–6,258%) because of near-zero cells (`< 10 m³/t`), whereas Total WF has the cleanest percentage errors (28.1% MAPE / 30.1% WMAPE for RF). |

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
python scripts\06c_engineer_features.py
python scripts\06d_investigate_engineered.py
python scripts\06e_spot_check_engineered.py
python scripts\06f_phase4_select.py
python scripts\06g_phase4_stability.py
python scripts\07_cluster.py --target all
python scripts\08_train_models.py --target all
python scripts\08b_phase5_experiments.py --target all
python scripts\09b_baseline.py
python scripts\09_evaluate.py --target all
python scripts\09c_final_metrics.py
python scripts\10_report_figures.py
python scripts\09d_phase5_validate.py
python -m pytest tests
```

Or run the entire downstream pipeline end-to-end with `python scripts/run_all.py`.