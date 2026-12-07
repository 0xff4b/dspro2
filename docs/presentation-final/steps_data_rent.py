"""Notebook step slides for the data and the rent-model sections.

Each step explains the red badge with the same number in the screenshot (see shot_list.py).
"""

from deck_kit import NbStep

CLEAN = "comparis_cleaning.ipynb"
RENT = "dspro2_ml_pipeline_comparis.ipynb"

DATA = [
    NbStep(
        "d0_sources",
        RENT,
        "§2 Data sources and licences",
        "Step 0 · Sources and licences",
        "What may we use, and how?",
        (
            (
                "Listings: no licence",
                "Comparis listings are used only to train and evaluate. We publish aggregates, "
                "never single listings or texts.",
            ),
        ),
        "Official geodata are open data (OGD, ODbL) and are cited on every map.",
        "Before any cleaning we wrote down where each source comes from and what we may do "
        "with it. The listings come without a licence, so they stay local and we only show "
        "aggregated numbers. All enrichment layers are open government data.",
    ),
    NbStep(
        "d1_raw",
        CLEAN,
        "§2 Raw data",
        "Step 1 · Load the raw scrape",
        "What did we collect?",
        (
            (
                "75,420 listings",
                "Rent and sale listings from Comparis, 26 Oct – 25 Nov 2026, collected from 20+ "
                "partner portals.",
            ),
            (
                "Monthly rent only",
                "Rents come per day, week, year or m². We keep «Mietpreis pro Monat»: 31,677 "
                "rentals.",
            ),
        ),
        "Raw data is messy: first decide what counts as a rent.",
        "This is the first cell of the cleaning notebook. One: 75,420 listings in total, rent "
        "and sale. Two: the price type table shows why we cannot just take the price column; "
        "only the monthly rent is comparable.",
    ),
    NbStep(
        "d2_normalise",
        CLEAN,
        "§3 Normalise",
        "Step 2 · One schema for all portals",
        "Which fields can we trust?",
        (
            (
                "60.9 % list Nebenkosten",
                "Only 61 % of rentals show ancillary costs separately, so we predict the net rent.",
            ),
            ("92.5 % with text", "Almost every listing has a description: RQ1 becomes testable."),
        ),
        "Implausible values become missing, never guessed.",
        "We bring 20 portal formats into one table: numbers, rooms, coordinates, text. The "
        "small table compares non-missing values before and after cleaning; implausible years "
        "or room counts are set to missing.",
    ),
    NbStep(
        "d3_enrich",
        CLEAN,
        "§6 Enrichment",
        "Step 3 · Enrich every address",
        "Which building is it, and where?",
        (
            (
                "80.3 % with EGID",
                "Rental listings matched to a building in the federal register (GWR).",
            ),
            ("72.6 % via address", "Most matches come from the geo.admin address search."),
            ("19.7 % without", "No building found: the model has to live with missing values."),
        ),
        "Year built, dwellings, public transport, population, elevation: all from official "
        "sources, cached once.",
        "Same enrichment as in DSPRO1, but now cached, so a rerun takes minutes instead of "
        "hours. One: 80 % of rentals get a building ID. Two: mostly via the address. Three: "
        "one in five stays without building data.",
    ),
    NbStep(
        "d4_dedup",
        RENT,
        "§4 Duplicate audit",
        "Step 4 · One row per flat",
        "How often is the same flat listed?",
        (
            ("27,707 objects", "31,669 rental listings collapse to 27,707 flats."),
            ("2,344 on several portals", "The same flat is advertised on several portals."),
        ),
        "Without this step, copies of one flat land in training and test.",
        "Comparis aggregates many portals, so one flat appears several times. We link copies "
        "by ID, building and near-identical size, rooms and price. From here on there is one "
        "row per flat.",
    ),
    NbStep(
        "d5_rules",
        CLEAN,
        "§9 Domain rules and outliers",
        "Step 5 · Domain rules and outliers",
        "What is not a market rent?",
        (
            ("3,299 without area", "No living area means no CHF per m²: removed."),
            (
                "Shared flats out",
                "Shared-flat rooms, cooperative and subsidised rents are not market rents.",
            ),
            ("637 outliers", "Implausible CHF/m² compared with the local median: removed."),
        ),
        "Remove only what is provably wrong or not a market rent.",
        "One: the biggest loss is missing living area. Two: the rent regime table shows that "
        "shared-flat rooms cost twice as much per m²; they would distort the model. Three: a "
        "local median rule removes 637 price-per-m² outliers.",
    ),
    NbStep(
        "d6_log",
        RENT,
        "§6 Cleaning log",
        "Step 6 · The cleaning funnel",
        "How many flats are left?",
        (
            ("31,669", "Rentals with a monthly price and coordinates."),
            ("27,707", "One row per flat after deduplication."),
            ("24,152", "After the domain rules (area, rent, rooms)."),
            ("23,515", "After outliers; minus 718 non-market rents and 981 houses = 21,816."),
        ),
        "Every removal is logged: the funnel is reproducible.",
        "The cleaning log is our audit trail and goes straight into the report. In the end "
        "21,816 apartments remain for the model.",
    ),
    NbStep(
        "d7_dspro1",
        CLEAN,
        "§11 Comparison with DSPRO1",
        "Step 7 · Comparison with the DSPRO1 data",
        "What did the new source change?",
        (
            ("DSPRO1: 9,384", "One Rentumo snapshot from April 2026."),
            ("Comparis: 22,024", "2.3 times more flats, 1,630 instead of 1,186 municipalities."),
            ("99 % with text", "DSPRO1 had no descriptions at all."),
        ),
        "Similar rent level, more data, better coverage, and finally text.",
        "Median rent and CHF per m² are almost the same in both sources, so the new data are "
        "comparable. The canton bars show that Comparis covers French- and Italian-speaking "
        "Switzerland better. This profile is from the cleaning notebook; the rent model later "
        "also drops 214 serviced or short-stay flats (21,816 apartments).",
    ),
]

RENT_STEPS = [
    NbStep(
        "r1_audit",
        RENT,
        "§3 Data audit",
        "Step 1 · Look at the target",
        "What does a rent look like?",
        (
            ("Right-skewed", "Most flats cost CHF 1,000–3,000, a few far more. Median CHF 1,700."),
            ("CHF per m²", "Dividing by the area separates size from price level. Median CHF 22."),
            ("Log scale", "We train on log(rent) and convert back with a mean correction."),
        ),
        "The shape of the target decides loss and metric.",
        "Before modelling we look at the target. Rents are right-skewed, so we model the "
        "logarithm. The error is always reported in francs per month.",
        marked=0,
    ),
    NbStep(
        "r2_anonymise",
        RENT,
        "§7 Text preparation",
        "Step 2 · Clean the listing text",
        "Could the text give away the rent?",
        (
            (
                "Placeholders",
                "Names, phone numbers, e-mails, URLs and prices become [NAME], [PHONE], [PRICE]. "
                "Demo: price leak 100 % → 0 %.",
            ),
        ),
        "Real data: 1.83 % of descriptions still contain a number close to the rent. Open check.",
        "The three demo texts are made up. The rule-based masking removes contacts and "
        "prices in German, French and Italian. On the real data a small leak remains, which "
        "we report as a limitation.",
    ),
    NbStep(
        "r3_population",
        RENT,
        "§9 Features",
        "Step 3 · Choose the population",
        "Which objects do we model?",
        (
            ("21,816 apartments", "This is the population we train and evaluate on."),
            ("981 houses out", "Houses and villas are another product: R² 0.55 instead of 0.80."),
        ),
        "A clear population makes the error meaningful.",
        "Houses made up only 4 % of the objects but a third of the squared error. They now "
        "leave the rent analysis; the purchase model covers houses.",
    ),
    NbStep(
        "r4_split",
        RENT,
        "§10 Split and folds",
        "Step 4 · Freeze the evaluation",
        "How do we test fairly?",
        (
            ("Training: 13,388", "The model learns here; tuning uses grouped 5-fold CV."),
            ("Calibration: 4,331", "Used only to calibrate the 80 % intervals."),
            ("Test: 4,267", "Frozen hold-out, opened once for the final numbers."),
            (
                "Grouped + spatial folds",
                "Copies of a flat never sit on both sides; spatial folds hold out municipalities.",
            ),
        ),
        "Same medians and language shares in all three sets.",
        "The split was frozen before the final run, as promised at the mid-term. The table "
        "shows that the three sets look alike, so differences come from the models, not from "
        "the split.",
    ),
    NbStep(
        "r5_naive",
        RENT,
        "§12 Baselines",
        "Step 5 · The landlord's rule of thumb",
        "What is the bar to beat?",
        (("Test MAE CHF 392", "Median CHF per m² of the municipality times living area."),),
        "Every model has to clearly beat CHF 392 per month.",
        "The naive baseline needs no machine learning. MAE means: on average the estimate is "
        "392 francs off the asking rent.",
    ),
    NbStep(
        "r6_dspro1_leak",
        RENT,
        "§12.1 DSPRO1 reproduction",
        "Step 6 · Was DSPRO1 too optimistic?",
        "Re-running last semester's recipe",
        (
            ("CV says 289", "DSPRO1 protocol: random folds over listings, leave-one-out kNN."),
            ("Test says 304", "The same recipe on the frozen test set."),
            ("29.5 CHF optimism", "Duplicates and leaky kNN features flattered DSPRO1."),
        ),
        "Honest validation first, then compare models.",
        "Protocol A is DSPRO1, protocol D is ours: grouped folds and out-of-fold kNN "
        "features. Only D is honest: its CV error matches the test error.",
    ),
    NbStep(
        "r7_tuning",
        RENT,
        "§13 LightGBM-TE",
        "Step 7 · Tune LightGBM with Optuna",
        "Which settings work best?",
        (
            ("60 trials", "Bayesian search over the LightGBM settings; weak trials stop early."),
            (
                "Best CV RMSE 586",
                "RMSE as criterion, because expensive flats carry most of the squared error.",
            ),
        ),
        "Tuning sees only the training folds.",
        "Optuna tries settings and keeps the best. The line in the plot is the best score so "
        "far; after about 30 trials it hardly improves.",
    ),
    NbStep(
        "r8_lgbm_te",
        RENT,
        "§13 LightGBM-TE",
        "Step 8 · Location via target encoding",
        "How much is location worth?",
        (
            ("LightGBM-TE: 302.4", "Flat and building data, coordinates, rent level of the area."),
            ("No location: 344.3", "Location is worth about CHF 42 of error."),
            ("DSPRO1 recipe: 314.6", "Even with clean kNN features the old recipe loses."),
        ),
        "LightGBM-TE becomes our base model S0.",
        "Target encoding means: the average rent level of canton, district and municipality "
        "becomes a feature, computed without the flat itself.",
    ),
    NbStep(
        "r9_gpboost",
        RENT,
        "§14 GPBoost",
        "Step 9 · GPBoost, the spatial challenger",
        "Can a spatial model do better? (RQ2)",
        (
            ("CV MAE 309.8", "Close to, but not better than, LightGBM-TE (302.4)."),
            ("Canton 14.7 %", "Share of variance explained by the canton effect."),
            ("Spatial 21.8 %", "Nearby flats share a smooth price surface."),
            ("Residual 51.2 %", "Half of the variance belongs to the single flat."),
        ),
        "GPBoost = boosting plus random effects plus a spatial Gaussian process.",
        "GPBoost splits the variance into canton, district, municipality, a spatial process "
        "and the rest. Sparse municipalities borrow strength from their district.",
    ),
    NbStep(
        "r10_rq2_table",
        RENT,
        "§15 RQ2 decision",
        "Step 10 · RQ2: the paired test",
        "GPBoost or LightGBM-TE?",
        (
            ("−8.7 CHF", "GPBoost is significantly worse overall."),
            ("Sparse: −3.5", "No advantage in municipalities with < 5 flats."),
            ("Moran's I 0.022", "But its errors cluster less in space (0.034)."),
            ("Unseen: 364.6", "For new municipalities GPBoost wins (390.3)."),
        ),
        "RQ2 not supported: LightGBM-TE stays.",
        "Both models are tested on the same 4,267 flats, with bootstrap confidence intervals. "
        "GPBoost is only useful for municipalities the model has never seen.",
    ),
    NbStep(
        "r11_rq2_plot",
        RENT,
        "§15 RQ2 decision",
        "Step 11 · Error by municipality size",
        "Where does each model win?",
        (
            ("Four models, four buckets", "Bars = test MAE, whiskers = 95 % bootstrap interval."),
            ("Naive far behind", "Every learned model beats the rule of thumb by about CHF 100."),
            ("Green ≈ orange", "LightGBM-TE and GPBoost overlap in every bucket."),
        ),
        "Same picture as the mid-term pilot, now on 21,816 Comparis flats.",
        "This is the plot from the mid-term, now with the final data. The spatial model "
        "still buys no accuracy in sparse municipalities.",
        marked=0,
    ),
    NbStep(
        "r12_rq1",
        RENT,
        "§17 RQ1 text ablation",
        "Step 12 · RQ1: does the listing text help?",
        "Adding text features stage by stage",
        (
            ("S1: CHF 257", "Keywords + TF-IDF of the description."),
            ("−30.1 CHF", "10.5 % better than without text, significant."),
            ("Embeddings: −2.6", "Sentence embeddings add nothing on top."),
            ("Rules: +2.0", "Rule-based attributes: small, not significant."),
        ),
        "RQ1 supported: simple text features carry the gain.",
        "We add text in stages and test each stage against the one before. Words like "
        "«Seesicht» or «renoviert» explain what the table does not know. The fused neural "
        "network, S4, is clearly worse.",
    ),
    NbStep(
        "r13_quantiles",
        RENT,
        "§18 Quantile models",
        "Step 13 · From one number to a range",
        "How uncertain is each estimate?",
        (
            ("Seven quantile models", "LightGBM predicts the 5th to 95th percentile of the rent."),
            ("Left: reliable", "Predicted vs observed share below each quantile: on the line."),
            ("Right: uneven tails", "Before calibration the tails differ by price band."),
        ),
        "Quantiles give each flat its own range.",
        "Instead of one global error band, every flat gets its own range. The right plot "
        "shows why we still calibrate: the tails are not the same in every price band.",
        marked=0,
    ),
    NbStep(
        "r14_conformal",
        RENT,
        "§19 Conformal calibration",
        "Step 14 · RQ3: calibrate the 80 % interval",
        "Does the range keep its promise?",
        (
            ("Coverage 79.6 %", "Mondrian CQR holds the promised 80 % on the test set."),
            ("Width CHF 966", "Average width of the 80 % range."),
            ("Constant band: 808", "A single ± band is narrower at the same coverage …"),
        ),
        "… but is it fair to every flat? Next slide.",
        "Conformal calibration uses the calibration set to stretch or shrink the quantile "
        "range until 80 % of rents fall inside. Mondrian means: separately per language "
        "region and price band.",
    ),
    NbStep(
        "r15_rq3",
        RENT,
        "§19 Conformal calibration",
        "Step 15 · RQ3: the two hypotheses",
        "Fair to every group? Narrower?",
        (
            (
                "9 of 12 cells pass",
                "All language × price cells hold 80 % except two small Italian-speaking ones.",
            ),
            ("966 vs 787 CHF", "Wider than a constant band: hypothesis not supported."),
        ),
        "But the constant band covers only 54.8 % of the most expensive flats; ours 79.4 %.",
        "Both hypotheses fail formally. The value is fairness: a constant band is far too "
        "wide for cheap flats and misses half of the expensive ones.",
    ),
    NbStep(
        "r16_textmodel",
        RENT,
        "§19b Text model for the app",
        "Step 16 · The text model in the app",
        "What does the tenant get?",
        (
            ("−30.2 CHF", "The served text model beats S0 on all 4,267 test flats."),
            ("MAE 248", "With a usable description (≥ 50 characters)."),
            ("Width 820", "Narrower intervals (952 before); coverage 79.0 %."),
        ),
        "Text pasted in the app → text model; otherwise S0.",
        "The research winner S1 is rebuilt as a model the app can serve, with its own "
        "calibrated intervals. Coverage drops slightly below 80 %, which we will monitor.",
    ),
    NbStep(
        "r17_r2",
        RENT,
        "§19e R² on the test set",
        "Step 17 · How much do we explain?",
        "R² on the frozen test set",
        (
            ("S0: R² 0.799", "Structure and location explain 80 % of the variance."),
            ("Text: 0.833", "The description adds three points."),
            ("+ Photos: 0.844", "Photos add a little more (research only)."),
        ),
        "The rest sits in the expensive tail.",
        "R² tells how much of the rent differences we explain. The bootstrap intervals show "
        "that differences below about 0.01 are noise at this sample size.",
    ),
    NbStep(
        "r18_shap",
        RENT,
        "§20 Explainability",
        "Step 18 · Why this estimate?",
        "SHAP explains each prediction",
        (
            ("Start: CHF 1,742", "Every estimate starts at the average training rent."),
            ("Area pushes most", "Then district and municipality rent level and rooms."),
            ("One dot = one flat", "Red = high feature value; right = higher rent."),
        ),
        "The app lists the top drivers for each flat.",
        "SHAP splits each estimate into contributions. Area is the strongest driver; the "
        "location encodings follow.",
        marked=1,
    ),
    NbStep(
        "r19_errors",
        RENT,
        "§21 Error analysis",
        "Step 19 · Where does the model fail?",
        "Error by segment",
        (
            ("Italian region: 376", "Largest error where we have the fewest flats (de: 258)."),
            ("Top quartile: 563", "The most expensive quarter has the largest error …"),
            ("Bias −258", "… and is underestimated by CHF 258 on average."),
        ),
        "Known since DSPRO1: the intervals widen there instead of hiding it.",
        "Bias is prediction minus actual. Cheap flats are overestimated, expensive ones "
        "underestimated: the model pulls towards the middle.",
    ),
    NbStep(
        "r20_summary",
        RENT,
        "§25 Summary",
        "Step 20 · The notebook's own verdict",
        "Decision log at the end of the notebook",
        (
            ("RQ2", "LightGBM-TE beats GPBoost by CHF 8.7."),
            ("RQ1 → app", "Text model served: MAE 257, −10.5 % vs S0."),
            ("RQ3", "Coverage 79.6 %; 9 of 12 cells; wider than a constant band."),
        ),
        "Every number on the last slides comes from this run.",
        "The last cell prints the answers to the research questions, so report and slides "
        "can be checked against one executed notebook.",
    ),
]
