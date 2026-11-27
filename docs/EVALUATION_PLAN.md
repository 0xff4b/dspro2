# DSPRO2 Evaluation Plan (pre-registration draft)

Status: **draft `eval-plan-v1`** — to be committed and tagged (`git tag eval-plan-v1`) before the first
DSPRO2 training run on frozen data. Every later change is recorded in the changelog at the end.
The constants referenced here live in `src/rentml/config.py`, so the notebook cannot drift from
this plan silently.

## 1. Data, target and population

- Unit of analysis: one unique rental object (`object_id`) after the duplicate audit. Repeated listings of
  the same object are grouped, never split across train/calibration/test.
- Target: monthly net rent `price` in CHF; models are trained on `log(price)` and all metrics are reported in
  CHF after back-transformation.
- Population: market-rent apartment listings. Cooperative, cost-based/subsidised rents and shared-flat rooms
  are excluded from the target (rent-regime label) and reported separately. Domain filter: 10–500 m²,
  300–15'000 CHF, 1–15 rooms; price-per-m² outliers per municipality (robust z > 3.5, hierarchical fallback).
- Data freeze: end of week 8. Listings observed afterwards form the temporal drift set (not used for decisions).

## 2. Validation protocol

| Set | Share | Use |
|---|---|---|
| Train | 60 % | fitting, grouped 5-fold CV for model selection and tuning (Optuna) |
| Calibration | 20 % | conformal calibration only |
| Test (hold-out) | 20 % | final comparison, touched once per research question |

- Split: `StratifiedGroupKFold(5)` folds, grouped by `object_id`, stratified by canton × price quartile;
  seed `RANDOM_STATE = 42`.
- Robustness checks: spatially grouped CV by municipality (transfer to unseen regions) and the temporal
  drift set.
- A naive baseline (median CHF/m² per municipality with district → canton → national fallback) is always reported.

## 3. Metrics

- **Primary:** MAE in CHF on the frozen hold-out test set.
- Secondary: RMSE, MedAE, MAPE, R², MAE per segment (language region, predicted/realised price band,
  listings-per-municipality bucket `<5`, `5–20`, `>20`, urban/rural), pinball loss per quantile level,
  interval coverage and mean width (overall, per calibration group, per realised price band), Moran's I of test
  residuals.

## 4. Hypotheses and tests (α = 0.05)

Primary evidence: paired bootstrap 95 % CI of the MAE difference on the test set (2'000 resamples of listings,
`N_BOOTSTRAP`). Secondary, rank-based: Wilcoxon signed-rank test on the paired absolute errors.

| RQ | Hypothesis (direction) | Test |
|---|---|---|
| RQ2 | GPBoost (boosting + nested random effects canton > district > municipality + Vecchia GP on LV95) has a lower test MAE than LightGBM with coordinates + out-of-fold target-encoded municipality, overall and in the `<5` bucket; and lower residual Moran's I | paired bootstrap CI (overall and per bucket), Wilcoxon; Moran's I with kNN weights (k = 8), 999 permutations |
| RQ1 | Each text stage lowers test MAE vs. the previous stage | paired bootstrap per stage, Holm correction across the ablation stages |
| RQ3 | Mondrian-CQR 80 % intervals reach ≥ 80 % coverage (minus a binomial tolerance) in every language region × predicted-rent band cell and are narrower on average than a constant band with the same empirical coverage | per-cell coverage with Clopper–Pearson CI; mean width comparison |
| RQ4 | QoLI shows convergent validity with independent municipal indicators and stable ranks under weight perturbation | Spearman ρ; Dirichlet weight perturbation (500 draws), median Spearman to baseline ranks |

Minimum detectable effect: computed with the bootstrap power simulation (`rentml.evaluation.power_mde`) on the
per-listing errors of the DSPRO1-equivalent baseline for test sets of 2'000–6'000 listings, power 0.8.
The result is filled in below before tagging.

| Test-set size | MDE (relative MAE reduction) |
|---|---|
| to be filled by notebook section "Evaluation plan" | |

## 5. Order of decisions

1. RQ2 is decided first on the tabular + geo stage (point model).
2. The text ablation (RQ1) runs only on the RQ2 winner.
3. Intervals (RQ3) are built only for the resulting point model; if GPBoost wins, the σ-normalised conformal
   score is used, otherwise CQR on the monotone LightGBM quantile models.
4. The what-if view is always served by the monotone-constrained LightGBM (area).

## 6. Ablation grid

`tabular` → `+geo` (coordinates, TE / random effects) → `+text features` (TF-IDF-SVD, keyword flags,
sentence embeddings) → `+structured attributes` (LLM extraction) → optional `+fused transformer` / `+image`.
Every stage is logged in MLflow (stage tag) and the ablation table is rendered automatically from the runs.

## 7. Tuning budget

- LightGBM: Optuna TPE, 60 trials, grouped 5-fold CV on the training set, objective CV MAE (CHF).
- GPBoost: two-stage fit. Covariance parameters (canton/district/municipality variances, Matérn GP
  variance and range, error variance) are estimated once on the training set in a linear mixed model with
  data-driven starting values; the boosting then runs with these parameters fixed. The number of boosting
  rounds is chosen by early stopping on a grouped validation fold inside train (learning rate 0.01, no line
  search). Reason: joint re-estimation in every round took ~12 s per round and, with gpboost's default
  starting values, collapsed the error variance to ~0 because several listings share building coordinates.
- GPBoost 1.7.4 workarounds (verified): with grouped random effects plus a Vecchia GP the error variance is
  an auxiliary parameter; predictive variances and `valid_sets` early stopping abort the process when one
  call holds more points than training group levels, so variances are computed in chunks and early stopping
  is our own; the `"cholesky"` solver is >40x faster than the default; learning rates near 0.1 diverge
  without line search.
- Fused neural network: fixed architecture, early stopping on a grouped validation split inside train.

## Changelog

- v1 (draft): initial plan derived from the DSPRO2 proposal.
- v1 (draft), before tagging: GPBoost switched from joint to two-stage covariance estimation after the
  degenerate joint fit was found on the DSPRO1 data (see section 7).
- v1 (draft), before tagging: the monotone constraint covers `area` **and** `area_per_room`
  (derived from the area). With `area` alone, the what-if was not monotone (94 of 1'625 test flats
  got a lower estimate after enlarging them in the CSV development run). `rooms` has no constraint
  of its own; through `area_per_room`, more rooms at equal area can only lower that feature's
  contribution (section 5, point 4).
- v1 (draft), before tagging: the RQ2 decision rule (section 5, point 1) reads the test set, so the
  RQ1 and RQ3 test results are conditional on this pre-registered rule (the S0 test MAE of RQ1 is
  slightly optimistic when the two RQ2 models are close). Selection within RQ1 and RQ3 uses only
  CV and calibration data.
- v1 (draft), before tagging: H2c is reported descriptively. The permutation test checks each
  model's residual Moran's I against 0; the difference between the two models is not tested.
- v1 (draft), before tagging: the structured attributes (`+structured attributes` stage, S3) and
  the rent-regime filter use the LLM labels only when the LLM cache covers every description (batch
  run); otherwise they use the rule-based extractor, and the live LLM sample is an agreement check.
- v1 (draft), before tagging: RQ3 and the app use the S0 feature set (no text) in this version,
  even if the CV selects a text stage in RQ1. Serving text features needs the fitted TF-IDF,
  embedding and extraction steps in the app bundle; they follow with the database version.
- v1 (draft), before tagging: schema fixes. Half rooms and missing room counts are recovered from
  the description (text value within 0.5 of the stored count). A missing living area is not
  recovered, because the domain filter removes those objects before any text is read. Listings
  with a gross rent cannot be flagged: the DSPRO1 schema has no gross/net indicator.
- v1 (draft), before tagging: monotone constraints use LightGBM's `"intermediate"` method
  (`rentml.config.MONOTONE_CONSTRAINTS_METHOD`). The `"advanced"` method of LightGBM 4.7 let the
  estimate drop for 15–29 of 200 test flats on a fine area grid; `"intermediate"` and `"basic"` were
  exact with the same calibration MAE (261.6 / 261.1 vs. 261.8 CHF).
- v1 (draft), before tagging: implementation switched to standard libraries where they exist.
  Target encoding is scikit-learn's `TargetEncoder` (per key, cross-fitted, `smooth="auto"`)
  instead of the hand-written hierarchical encoder (pseudo-count 20); the hierarchy still reaches
  the trees through separate canton, district and municipality encodings. Paired bootstrap CIs use
  `scipy.stats.bootstrap` on per-object error differences (one test row per object after the
  duplicate audit, so no cluster resampling is needed), Holm uses `statsmodels`, Moran's I uses
  `esda`/`libpysal`. The duplicate audit links building matches only with equal rooms (8'335 instead
  of 8'298 objects on the DSPRO1 snapshot). Numbers in `docs/results` were regenerated afterwards.
- v1 (draft), before tagging: frozen data source switched to the Comparis scrape (26–29 Oct 2026,
  `comparis_cleaning.ipynb` → `data/interim/comparis_cleaned.db`), run in
  `dspro2_ml_pipeline_comparis.ipynb`. The DSPRO1 enrichment is repeated for every object with an
  address or precise coordinate (`rentml.enrichment`: geo.admin search, BFS MADD, ARE, BFE,
  STATPOP); a GWR year given only as a construction period becomes the period midpoint (the
  dwellings' year is often the placeholder 1999). A missing living area is now filled from the GWR
  when the dwelling type (whole GWR rooms = floor of the listed rooms, same floor if known) is unique
  within 5 % (`area_source = gwr`, in `F_PORTAL` as `area_from_gwr`). Duplicates also link by the
  enriched EGID. New exploratory stage **P** (`F_PORTAL`: floor, renovation year, balconies, house,
  portal flags) after the text stages; it is not in the Holm family and not selectable for RQ3.
  Purchase prices (CHF 50,000–30 M) are modelled outside this plan in `dspro2_buy_model.ipynb`.
- v1 (draft), before tagging, 27.11.2026: Comparis data refreshed to the snapshot of
  26.10.–25.11.2026 (`comparis_cleaned.db` built on 27.11.2026: 75'420 listings, 23'752 rental
  objects). The object set changed, so `dspro2_ml_pipeline_comparis.ipynb` wrote a new split (test
  set 4'530 instead of 3'737 objects; the split of the 08.11. run is kept locally as
  `data/interim/split_v1_comparis_2026-11-08.parquet`). Listings observed after the October freeze
  are part of train, calibration and test, so this run has no separate temporal drift set.
