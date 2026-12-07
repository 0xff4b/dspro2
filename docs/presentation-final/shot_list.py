"""Which notebook cells become screenshots for the final deck.

Cell and output indices refer to the executed notebooks of 4/5 December 2026. Output indices
count only non-stderr outputs. Marks are numbered 1..n and match the steps on the slide.
"""

from pathlib import Path

from nbshot import Shot

REPO = Path(__file__).resolve().parents[2]
NB = REPO / "notebooks"
CLEAN = NB / "comparis_cleaning.ipynb"
RENT = NB / "dspro2_ml_pipeline_comparis.ipynb"
BUY = NB / "dspro2_buy_model.ipynb"
QOLI = NB / "dspro2_qoli.ipynb"
IMAGES = NB / "dspro2_image_features.ipynb"
QUALITY = NB / "dspro2_data_quality.ipynb"
TAX = NB / "dspro2_tax_enrichment.ipynb"
AERIAL = NB / "dspro2_aerial_features.ipynb"
POOLING = NB / "dspro2_rentumo_pooling.ipynb"
# The neighbour notebook is being rerun on apartments; the executed all-objects run is the
# one the report quotes.
KNN = REPO / "tmp/runs/backup_knn_all_2026-12-04/dspro2_neighbour_price.ipynb"


def rows(n: int) -> str:
    """CSS that hides table body rows after the first `n`."""
    return f".jp-OutputArea-output tbody tr:nth-child(n+{n + 1}) {{ display: none; }}"


def cols(n: int) -> str:
    """CSS that hides table columns after the first `n` (index column included)."""
    sel = f"nth-child(n+{n + 1})"
    return f".jp-OutputArea-output th:{sel}, .jp-OutputArea-output td:{sel} {{ display: none; }}"


def hide(*positions: int) -> str:
    """CSS that hides the table columns at these 1-based positions (index column = 1)."""
    sels = [f".jp-OutputArea-output :is(th, td):nth-child({p})" for p in positions]
    return f"{', '.join(sels)} {{ display: none; }}"


DATA = [
    Shot("d1_raw", CLEAN, (5,), outputs={5: (0, 2)}, marks=("75,420", "Mietpreis pro Monat")),
    Shot(
        "d2_normalise",
        CLEAN,
        (8,),
        outputs={8: (0, 2)},
        max_code_lines=12,
        marks=("rentals with separate auxiliary costs: 60.9%", "92.5%"),
    ),
    Shot(
        "d3_enrich",
        CLEAN,
        (14,),
        outputs={14: (0, 1)},
        max_code_lines=11,
        marks=("80.3", "72.6", "19.7"),
    ),
    Shot("d4_dedup", RENT, (12,), outputs={12: (1,)}, marks=("27,707 objects", "2,344")),
    Shot(
        "d5_rules",
        CLEAN,
        (24,),
        outputs={24: (0, 1, 2)},
        max_code_lines=10,
        marks=("3299", "shared_flat", "637 of 24,152"),
    ),
    Shot(
        "d6_log",
        RENT,
        (19,),
        outputs={19: (0,)},
        max_code_lines=7,
        marks=("31669", "27707", "24152", "23515"),
    ),
    Shot(
        "d7_dspro1",
        CLEAN,
        (28, 29),
        outputs={28: (0,)},
        hide_input=(28, 29),
        marks=("9384.00", "22024.00", "0.99"),
    ),
    Shot(
        "d0_sources",
        RENT,
        (6,),
        outputs={6: (1,)},
        hide_input=(6,),
        width=1150,
        marks=("no licence granted",),
    ),
]

RENT_SHOTS = [
    Shot("r1_audit", RENT, (9,), hide_input=(9,)),
    Shot(
        "r2_anonymise", RENT, (22,), max_code_lines=9, width=1150, marks=("before 100%, after 0%",)
    ),
    Shot(
        "r3_population",
        RENT,
        (31,),
        outputs={31: (0,)},
        code_lines={31: (0, 9)},
        marks=("21,816 apartments", "981 houses/villas excluded"),
    ),
    Shot(
        "r4_split",
        RENT,
        (34,),
        outputs={34: (1, 2)},
        max_code_lines=10,
        marks=("13254", "4295", "4267", "5 grouped and 5 spatial folds"),
    ),
    Shot("r5_naive", RENT, (42,), outputs={42: (0,)}, marks=("test MAE 392",)),
    Shot(
        "r6_dspro1_leak",
        RENT,
        (45, 46),
        outputs={45: (1,)},
        hide_input=(45, 46),
        marks=("285.7", "300.0", "30.2"),
    ),
    Shot(
        "r7_tuning",
        RENT,
        (52,),
        code_lines={52: (0, 13)},
        marks=("60 trials", "best CV RMSE 576.2063"),
    ),
    Shot(
        "r8_lgbm_te",
        RENT,
        (53,),
        code_lines={53: (0, 12)},
        marks=("LightGBM-TE 302.4", "F_TAB only 344.3", "DSPRO1 with clean kNN 314.1"),
    ),
    Shot(
        "r9_gpboost",
        RENT,
        (57,),
        outputs={57: (0, 1)},
        code_lines={57: (0, 10)},
        marks=("CV MAE 309.8", "30.2%", "15.0%", "41.0%"),
    ),
    Shot(
        "r10_rq2_table",
        RENT,
        (62, 64),
        outputs={62: (1,), 64: (0, 1)},
        hide_input=(62, 64),
        width=1100,
        marks=("-8.651", "-1.123", "0.0239", "360.8"),
    ),
    Shot("r11_rq2_plot", RENT, (63,), outputs={63: (1,)}, hide_input=(63,)),
    Shot(
        "r12_rq1",
        RENT,
        (75,),
        outputs={75: (0, 1)},
        hide_input=(75,),
        width=1100,
        css=cols(11),
        marks=("256.908", "30.119", "-1.410", "0.529"),
    ),
    Shot("r13_quantiles", RENT, (79,), hide_input=(79,)),
    Shot(
        "r14_conformal",
        RENT,
        (85,),
        outputs={85: (0,)},
        hide_input=(85,),
        width=1100,
        css=cols(14) + hide(3, 5, 6, 10, 11, 13),
        marks=("0.796", "965.676", "808.023"),
    ),
    Shot(
        "r15_rq3",
        RENT,
        (86, 89),
        outputs={86: (0,), 89: (0,)},
        hide_input=(86, 89),
        width=1100,
        marks=("9 of 12 cells pass", "966 vs 787 CHF"),
    ),
    Shot(
        "r16_textmodel",
        RENT,
        (93, 94),
        outputs={93: (0,), 94: (0,)},
        hide_input=(93, 94),
        width=1100,
        marks=("30.249", "249.353", "820.271"),
    ),
    Shot(
        "r17_r2",
        RENT,
        (101,),
        hide_input=(101,),
        width=1150,
        css=cols(9),
        marks=("0.799", "0.833", "0.844"),
    ),
    Shot(
        "r18_shap",
        RENT,
        (103, 104),
        outputs={103: (0,)},
        hide_input=(103, 104),
        marks=("base value 1,742 CHF",),
    ),
    Shot(
        "r19_errors",
        RENT,
        (109,),
        outputs={109: (1,)},
        hide_input=(109,),
        css=rows(11),
        marks=("366.4", "554.5", "-264.6"),
    ),
    Shot(
        "r20_summary", RENT, (131,), hide_input=(131,), width=1250, marks=("RQ2", "RQ1->app", "RQ3")
    ),
]

BUY_SHOTS = [
    Shot(
        "b1_te", BUY, (16,), max_code_lines=12, width=1100, marks=("310,867", "245,121", "+65,746")
    ),
    Shot(
        "b2_summary",
        BUY,
        (30, 22),
        outputs={30: (0, 1), 22: (0,)},
        hide_input=(30, 22),
        width=1150,
        css=cols(8),
        marks=("245121.443", "228264.637", "0.800"),
    ),
]

QOLI_SHOTS = [
    Shot(
        "q1_units",
        QOLI,
        (8,),
        code_lines={8: (0, 10)},
        width=1100,
        marks=("19,711 objects in 1,602 municipalities", "346,837 hectares"),
    ),
    Shot("q2_indicators", QOLI, (14,), hide_input=(14,)),
    Shot(
        "q3_structure",
        QOLI,
        (19,),
        outputs={19: (2,)},
        hide_input=(19,),
        css=rows(4),
        marks=("0.761", "0.991"),
    ),
    Shot(
        "q4_aggregation",
        QOLI,
        (24, 25),
        outputs={24: (1,)},
        hide_input=(24, 25),
        css=rows(6),
        marks=("58.1",),
    ),
    Shot(
        "q5_sensitivity",
        QOLI,
        (28, 29),
        outputs={28: (0,)},
        hide_input=(28, 29),
        marks=("0.949", "0.719", "0.736"),
    ),
    Shot(
        "q6_validity",
        QOLI,
        (32,),
        hide_input=(32,),
        width=1100,
        css=cols(8),
        marks=("-0.014", "-0.055", "0.368", "-0.736"),
    ),
    Shot("q7_maps", QOLI, (45,), outputs={45: (0,)}, hide_input=(45,)),
    Shot("q8_value", QOLI, (42,), hide_input=(42,), css=rows(6), marks=("+0.28", "Gibloux")),
]

EXTRA_SHOTS = [
    Shot(
        "x1_photos",
        IMAGES,
        (24,),
        outputs={24: (0,)},
        hide_input=(24,),
        width=1200,
        css=cols(8),
        marks=("29.056", "11.346", "15208.092"),
    ),
    Shot("x1b_photo_types", IMAGES, (8,), hide_input=(8,), marks=("kitchen",)),
    Shot(
        "x1c_photo_capture", IMAGES, (19,), outputs={19: (1, 2)}, hide_input=(19,), marks=("0.166",)
    ),
    Shot(
        "x2_quality",
        QUALITY,
        (17,),
        outputs={17: (0,)},
        hide_input=(17,),
        width=1100,
        marks=("2.207", "14.296", "12678.961"),
    ),
    Shot(
        "x3_knn",
        KNN,
        (16, 13),
        outputs={13: (2,)},
        hide_input=(16, 13),
        width=1100,
        marks=("5.256", "6.136", "2552.512"),
    ),
    Shot(
        "x4_tax",
        TAX,
        (17,),
        outputs={17: (0,)},
        hide_input=(17,),
        width=1100,
        marks=("1.587", "1434.411"),
    ),
    Shot(
        "x5_aerial",
        AERIAL,
        (20, 8),
        outputs={8: (1,)},
        hide_input=(20, 8),
        marks=("2.50", "0.25", "-0.47"),
    ),
    Shot(
        "x6_pooling",
        POOLING,
        (17,),
        outputs={17: (0,)},
        hide_input=(17,),
        width=1100,
        marks=("-0.739", "-2.584"),
    ),
]

SHOTS = DATA + RENT_SHOTS + BUY_SHOTS + QOLI_SHOTS + EXTRA_SHOTS
