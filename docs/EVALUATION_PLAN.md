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
- v1 (draft), before tagging, 28.11.2026: the app serves the RQ1 winner, as the proposal
  requires ("if a text stage lowers the MAE significantly, the intervals are refitted on that
  stage"); this replaces the earlier entry that kept RQ3 and the app on S0. New section 19b of
  `dspro2_ml_pipeline_comparis.ipynb` and module `rentml.text_model`: the S1 features (keyword
  flags, TF-IDF-SVD) plus one stacked column `text_rate` (ridge on the full word/char TF-IDF
  predicting the log rent per m², out-of-fold on the training rows) with the S0 LightGBM parameters
  (a 20-trial retune on fixed per-fold matrices found nothing better). Point and monotone quantile models are refitted on this matrix and
  calibrated with their own Mondrian CQR on the calibration objects with a description of at
  least 50 characters. The bundle carries it as `text_variant`; without a usable description the
  S0 bundle answers. `text_rate` was chosen by grouped CV on the training set
  only (scratch experiments of 28.11.: S1 289.5 → S1 + text ridge 282–283 CHF CV MAE; extra
  location encodings of the rent per m², out-of-fold kNN rates and a log-rate target did not
  help). The S0–S3 test results were already known when this was decided, so the served-model
  comparison (`docs/results/comparis/served_text_model.md`) is reported as a post-hoc
  extension, not as a pre-registered test. Portal fields and auxiliary costs also lowered the
  CV MAE but are not app inputs and stay out of the served model.
- v1 (draft), before tagging, 04.12.2026: the RQ2/RQ1 models now follow the population of
  section 1 literally. `comparis.rent_population` drops `property_category = house` (villas,
  4.8 % of the rental objects but about 32 % of the squared error of an apartment model, R^2
  0.55 against 0.80 for flats); `DSPRO2_POPULATION=all` reproduces the earlier runs. The frozen
  split is carried over to the smaller population in the split cell of the notebook (every
  remaining object keeps its frozen side, nothing is reshuffled), so hold-out results before and
  after are comparable object by object. The Optuna criterion switched from CV MAE to CV RMSE
  (`DSPRO2_TUNE_METRIC=MAE` restores the old objective): R^2 and RMSE are the secondary metrics
  but decide the report's tail story, and MAE-optimal parameters are not RMSE-optimal. New
  section 19c-19e of the Comparis notebook reports, without selecting on the test set, what moves
  R^2: level weights `(rent / median)^2` (the CHF squared error implied by a log-target model),
  a geometric blend, the log-normal mean correction `exp(sigma^2/2)` (now applied to the served
  bundles: `exp(mu)` is the median, not the expected rent) and the listing-level portal fields
  (`rentml.data.portal_features`, `lgbm_te+portal`, stage `tabular+geo+portal`). Section 19d adds
  the photo block (CLIP + DINOv2) of `dspro2_image_features.ipynb` to the main pipeline as the
  `photos` stage; the served bundle stays the text model, because the address check cannot read
  floor, lift, parking or photos. Scratch measurements on the frozen split (pooled population,
  recreated pipeline, baseline R^2 0.773): portal fields +0.024 R^2 / -25 CHF MAE, apartments
  only +0.022, both +0.051 (R^2 0.824, MAE 324 -> 274); level weights +0.005, blend +0.007,
  mean correction +0.003; the photo block gives -11 CHF MAE on the text model in its own
  hold-out evaluation. R^2 differences below ~0.01 are not distinguishable at n = 4'530
  (bootstrap CI +/-0.045), hence the table is descriptive.
- v1 (draft), before tagging, 04.12.2026 (3): the served point model of the address bundle is
  a gated tail blend (`rentml.models.TailBlend`, `models.tail_blend`): the monotone LightGBM on
  all training rows plus a second LightGBM on the expensive half (price above the training
  median), blended with weight 0.6 on the rows whose base prediction lies above the 60 %
  quantile of the calibration predictions. Reason: the expensive quartile carries ~80 % of the
  squared error and is underpredicted by ~230 CHF; the blend lifts test R^2 from 0.794 to 0.807
  at unchanged MAE, robust over gate quantiles 0.4-0.6 and weights 0.3-0.7 (scratch runs on the
  frozen split). The same test on the text+portal model showed nothing (0.8503 -> 0.8505), so the
  text and portal variants stay single models. The interval still comes from the monotone
  quantile model (the blend moves the point estimate only), the drivers from the base model, and
  the log-normal mean factor is refitted on the blended calibration predictions. `r2_levers.md`
  gains the row `S0 + tail blend`.
- v1 (draft), before tagging, 04.12.2026 (2): the app serves the listing variants. New module
  helper `intervals.fit_bundle` builds one bundle per input combination (monotone quantile
  models + Mondrian CQR + log-normal mean factor around an already fitted point model), and
  `text_model.select_bundle` picks the strongest variant the inputs allow (photos > text+portal
  > text > portal > S0). The Comparis notebook builds `portal` (stage `tabular+geo+portal`, no
  CV) and `text+portal` (stage `variant`, no CV) and attaches them plus the `photos` variant to
  `rent_bundle_v2.joblib`; `bundle.variants()` lists them and each carries
  `metadata["variant"]`. The app asks for floor and equipment with optional checkboxes and
  accepts up to six photos, embedded locally with the frozen CLIP/DINOv2 backbones
  (`rentml.image_embed`, optional `dl` extra) and deleted after the request. Serving is a
  post-hoc extension, not a pre-registered test: every variant is evaluated on the same frozen
  test set, the ladder reads only the user's inputs, and no variant was selected by test
  performance. `docs/results/comparis/r2_levers.md` reports the variants that have CV values.
- v1 (draft), before tagging, 28.11.2026: exploratory tax enrichment outside the plan
  (`notebooks/dspro2_tax_enrichment.ipynb`, module `rentml.tax`). Sources: the ESTV burden per
  municipality (2018, the latest municipal file; cantonal, municipal and church tax; remapped to
  the 2026 municipalities) and the ESTV multipliers of the cantonal capitals (2018 and 2026). The
  federal tax is the same in every municipality and gets no feature. Grouped 5-fold CV on the
  training splits only, seed ensemble of three LightGBM seeds, served S0 parameters (rent) and
  buy-bundle parameters (purchase, fresh split of the 25.11. data). The cantonal level adds nothing
  (CV MAE −0.16 % rent, −0.06 % buy, CIs include 0); the municipal deviation from the canton median
  lowers it by 0.36 % for rents (1.2 CHF, Holm p = 0.10) and 0.42 % for purchase prices
  (1,075 CHF, Holm p = 0.048), mainly in municipalities with 5–20 training objects. Not adopted
  in the served models; no test set was used.
- v1 (draft), before tagging, 05.12.2026: RQ4 (QoLI, `notebooks/dspro2_qoli.ipynb`). Decisions
  not fixed in section 4, recorded here: (1) the stability rule reads "median Spearman ρ ≥ 0.90
  **and** 5th percentile ≥ 0.80" under the 500 Dirichlet draws (concentration 10); it was stated
  in the notebook before the first result, not in this plan. It fails in the tail on every run
  (5th percentile 0.72 municipalities, 0.74–0.77 objects) and is reported as failed, not re-tuned.
  (2) Pre-stated revision rule for the indicator set: a dimension with Cronbach's α < 0.5 is not
  averaged; it fired once (OSM parks vs land-use green, α = −0.25), so parks became the eighth
  amenity category. (3) The noise façade estimator was replaced after a plausibility check against
  the BAFU national figure (fixed 20 m maximum: 24 % of residents above an LSV day limit; smallest
  ring with modelled cells: 11 %, BAFU ≈ 8.5 %), before any validity result was computed. (4) The
  object set follows the rent model: market-rent apartments of the Comparis data with the quality
  pass of 04.12.2026, without coordinate centroids (2'144) and without serviced, business and
  short-stay flats (208, `quality.short_stay_mask`, hand-checked on 2 × 25 hits), 19'711 objects.
  From 07.12.2026 the rent pipeline (`dspro2_ml_pipeline_comparis.ipynb`) applies the same rule
  after the regime split: short-stay flats get the regime `short_stay` and leave the net-rent
  target like the non-market regimes; the frozen split keeps every remaining object on its side. (5) Added test, not pre-registered: within-municipality association of the
  QoLI with log CHF/m² (area partialled out, cluster bootstrap) and the paired CV gain of the four
  dimensions as rent-model features on the training part of the frozen split (no test set used).
  Result: ρ = −0.01 [−0.03, 0.01]; +0.35 CHF CV MAE, Holm p = 1. The rent criterion of RQ4 holds
  between municipalities only; the QoLI is not adopted as a price-model feature.
