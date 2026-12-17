"""Talk slides for the question, the data, the rent model and the price ranges.

Numbers come from the executed notebooks of 4/5 December 2026 (see the source line on each
slide); the running example is the app result for Bundesplatz 1, Bern (75 m², CHF 2,150).
"""

from deck import Deck
from deck_kit import (
    BLACK,
    CREAM,
    GREY,
    HSLU_BLUE,
    ICE,
    LAVENDER,
    LIGHT,
    MID_GREY,
    VIOLET,
    WHITE,
    arrow,
    box,
    rect,
    text,
)
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from talk_kit import (
    LEFT,
    PALE,
    REPORT_FIG,
    TOP,
    WIDTH,
    big_number,
    chip,
    figure,
    hbars,
    say,
    statement,
)

PIPE = "dspro2_ml_pipeline_comparis.ipynb"
CLEAN = "comparis_cleaning.ipynb"
LIGHT_BLUE = RGBColor(0xDC, 0xEB, 0xF8)
LIGHT_VIOLET = RGBColor(0xEE, 0xE8, 0xF6)
LIGHT_ORANGE = RGBColor(0xFF, 0xF6, 0xD8)


def hook(deck: Deck) -> None:
    """The question of the talk, with the running example."""
    s = statement(deck, "The question", "Is this a fair rent?")
    rect(s, LEFT, 2.0, WIDTH, 2.6, LIGHT)
    text(s, LEFT + 0.5, 2.25, 5.5, 0.5, "Bundesplatz 1, Bern", size=26, bold=True)
    text(s, LEFT + 0.5, 2.95, 5.5, 0.5, "75 m²", size=26, color=GREY)
    big_number(s, 7.4, 2.05, 4.6, "CHF 2,150", "asking rent per month", size=48)
    for i, label in enumerate(["Too high?", "Normal?", "A bargain?"]):
        text(s, LEFT + i * 3.9, 5.0, 3.6, 0.8, label, size=30, bold=True, color=MID_GREY)
    say(
        s,
        "Imagine you found this flat: 75 square metres in Bern, CHF 2,150 a month. Is that "
        "fair? Most tenants cannot tell, and landlords guess as well. In Switzerland you can "
        "even contest the initial rent within 30 days, but only if you know what is normal. "
        "That is the question RentLens answers: what does a comparable flat cost, how sure "
        "are we, and what is the neighbourhood like? We will come back to this flat at the "
        "end of the model part.",
        "Legal basis: Art. 270 OR (contesting the initial rent). RentLens compares with "
        "current asking rents and gives no legal assessment.",
    )


def data_funnel(deck: Deck) -> None:
    """From raw listings to the flats the model learns from."""
    s = statement(
        deck,
        "Data",
        "From 75,420 listings to 21,816 flats",
        f"{CLEAN} §2–9 and {PIPE} §4–6 (cleaning log)",
    )
    rows = [
        ("All Comparis listings", 75_420, PALE),
        ("Rentals with a monthly rent", 31_669, PALE),
        ("Each flat only once", 27_707, PALE),
        ("Plausible size and rent", 24_152, PALE),
        ("No price outliers", 23_515, PALE),
        ("Apartments (our model)", 22_024, BLACK),
    ]
    hbars(s, rows, y=TOP + 0.05, label_w=4.2, row_h=0.74)
    say(
        s,
        "We scraped one month of Comparis, from the end of October to the end of November: "
        "75,420 listings for rent and for sale. Then we clean step by step. First we keep "
        "rentals with a monthly rent and a location. Comparis collects ads from many portals, "
        "so the same flat appears several times; we keep each flat once. Then we drop "
        "impossible values, like 5 square metres or a rent of CHF 50, and extreme prices per "
        "square metre. At the end we keep apartments only, no houses, no shared rooms and no "
        "serviced flats priced per stay. 21,816 flats are left. Every removed row is written "
        "to a log, so the funnel can be checked.",
        "Duplicates: 2,344 flats were on several portals. Domain rules removed 3,555 rows "
        "(mostly missing area: 3,299). Price-per-m² outliers: 637. Houses and villas "
        "excluded: 981. Shared, cooperative and 214 serviced or short-stay flats are marked, "
        "not mixed with market rents.",
    )


def data_enrich(deck: Deck) -> None:
    """Official open data added to every listing."""
    s = statement(
        deck,
        "Data",
        "We add official data to every flat",
        f"{CLEAN} §6 (enrichment)",
    )
    box(
        s,
        LEFT,
        2.2,
        3.6,
        2.9,
        [
            [("The listing", {"bold": True, "size": 20})],
            "",
            "address",
            "rent",
            "m², rooms",
            "description",
        ],
        style=LAVENDER,
        size=17,
    )
    sources = [
        ("Building register", "year built, number of flats", ICE),
        ("Public transport", "quality class, distance to stop", CREAM),
        ("Municipality", "population, density, taxes", ICE),
    ]
    for i, (head, body, style) in enumerate(sources):
        y = 1.95 + i * 1.18
        arrow(s, 4.55, 3.65, 5.25, y + 0.5)
        box(s, 5.35, y, 3.9, 1.0, [[(head, {"bold": True})], body], style=style, size=16)
    big_number(s, 9.75, 2.6, 2.8, "80 %", "of the flats matched to their building", HSLU_BLUE, 54)
    say(
        s,
        "A listing only knows the address, the rent, the size and a text. So we look up each "
        "address in official Swiss open data. From the federal building register we get the "
        "year the building was built and how many flats it has. From the transport data we "
        "get how well the place is connected. And from the municipality the population and "
        "taxes. For 80 percent of the flats we find the exact building. For the rest the "
        "model has to live with missing values.",
        "80.3 % with a building ID (EGID); 72.6 % via the official address search, the rest "
        "via coordinates; 19.7 % without a building. All calls are cached, so a rerun takes "
        "minutes. Same enrichment idea as in DSPRO1.",
    )


def target(deck: Deck) -> None:
    """The rent distribution, straight from the notebook."""
    s = statement(
        deck,
        "Rent model",
        "Most rents are between CHF 1,000 and 3,000",
        f"{PIPE} §3 (data audit)",
    )
    figure(s, REPORT_FIG / "rent_distribution_20261204.png", y=TOP - 0.2, h=4.2)
    text(
        s,
        LEFT,
        5.95,
        WIDTH,
        0.5,
        [
            [
                ("Median: CHF 1,700", {"bold": True}),
                " per month  ·  ",
                ("CHF 22", {"bold": True}),
                " per m²",
            ]
        ],
        size=24,
    )
    say(
        s,
        "This is the first plot in the rent notebook. Left the monthly rent: most flats cost "
        "between 1,000 and 3,000 francs, the middle flat costs 1,700. A few flats cost much "
        "more; that long tail on the right will be our problem later. Right the rent per "
        "square metre, which separates size from price level. Because of the tail the model "
        "learns the logarithm of the rent; all errors in this talk are back in francs.",
        "Log target with a mean correction when converting back (log-normal factor fitted on "
        "the calibration set).",
    )


def test_set(deck: Deck) -> None:
    """Train / calibration / test split as one bar."""
    s = statement(
        deck,
        "Rent model",
        "We lock away a test set until the very end",
        f"{PIPE} §10 (split and folds)",
    )
    parts = [
        ("Train", 13_388, "the model learns", BLACK, WHITE),
        ("Calibrate", 4_331, "we tune the price ranges", MID_GREY, WHITE),
        ("Test", 4_305, "graded once, at the end", VIOLET, WHITE),
    ]
    total = sum(n for _, n, *_ in parts)
    x = LEFT
    for name, n, job, fill, ink in parts:
        w = WIDTH * n / total
        rect(s, x, 2.3, w - 0.05, 1.3, fill)
        text(
            s,
            x,
            2.3,
            w - 0.05,
            1.3,
            [[(name, {"bold": True, "size": 24})], f"{n:,} flats"],
            size=17,
            color=ink,
            align=PP_ALIGN.CENTER,
            anchor=MSO_ANCHOR.MIDDLE,
        )
        text(s, x, 3.8, w - 0.05, 0.6, job, size=18, color=GREY, align=PP_ALIGN.CENTER)
        x += w
    big_number(
        s,
        LEFT,
        4.75,
        11.0,
        "CHF 29.5",
        "how much too optimistic last semester's "
        "test was: copies of the same flat were in training and test",
        VIOLET,
        36,
    )
    say(
        s,
        "Before training anything we split the flats into three groups. The model learns on "
        "the training set. The calibration set is only used to tune the price ranges. And "
        "the test set stays locked until the very end, like an exam you only write once. "
        "Copies of the same flat are always in the same group. Why does this matter? When we "
        "re-ran last semester's recipe with this honest setup, it was 29.5 francs worse than "
        "we had reported. Copies of flats and a leaky neighbour feature had made it look "
        "better.",
        "Tuning uses grouped 5-fold cross-validation on the training set; spatial folds hold "
        "out whole municipalities. The three sets have the same medians and language shares.",
    )


def error_ladder(deck: Deck) -> None:
    """Test MAE from the rule of thumb to the text model."""
    s = statement(
        deck,
        "Rent model",
        "Each idea makes the error smaller",
        f"{PIPE} §12, §13, §17 (frozen test set, 4,267 flats)",
    )
    text(
        s,
        LEFT,
        TOP - 0.1,
        WIDTH,
        0.4,
        "Average error per flat, CHF per month (lower is better)",
        size=16,
        color=GREY,
    )
    rows = [
        ("Rule of thumb", 392, LIGHT_GREY_BAR),
        ("Last semester (DSPRO1)", 304, LIGHT_GREY_BAR),
        ("LightGBM + location", 287, PALE),
        ("+ listing text", 257, BLACK),
    ]
    hbars(s, rows, y=TOP + 0.55, label_w=4.0, row_h=1.0, size=20)
    say(
        s,
        "Our measure is the average error in francs, the MAE. CHF 257 means: on average our "
        "estimate is 257 francs away from the asking rent. The rule of thumb, price per "
        "square metre of the municipality times the size, is off by 392. Last semester's "
        "model, tested honestly, 304. Our base model is LightGBM, a fast tree model, plus "
        "the rent level of the area: 287. And when the model also reads the description of "
        "the listing, the error drops to 257. That is our best model and the one in the "
        "app.",
        "Base model S0 = LightGBM with coordinates and out-of-fold target encoding of canton, "
        "district and municipality, tuned with Optuna (60 trials). Without location the CV "
        "error is 344.3 instead of 302.4. R² on the test set: 0.799 (S0), 0.833 (text).",
    )


LIGHT_GREY_BAR = RGBColor(0xBF, 0xBF, 0xBF)


def rq2(deck: Deck) -> None:
    """GPBoost vs LightGBM, overall and for unseen municipalities."""
    s = statement(
        deck,
        "Rent model · RQ2",
        "A spatial model (GPBoost) does not beat LightGBM",
        f"{PIPE} §14–15 (paired bootstrap on the test set)",
    )
    text(s, LEFT, TOP - 0.1, 7.5, 0.4, "Average error, CHF per month", size=16, color=GREY)
    text(s, LEFT, TOP + 0.45, 7.5, 0.4, "All test flats", size=18, bold=True)
    hbars(
        s,
        [("LightGBM", 287, BLACK), ("GPBoost", 296, PALE)],
        y=TOP + 0.9,
        label_w=2.0,
        w=7.6,
        row_h=0.7,
        max_value=400,
    )
    text(s, LEFT, TOP + 2.5, 7.5, 0.4, "Municipalities the model never saw", size=18, bold=True)
    hbars(
        s,
        [("LightGBM", 390, BLACK), ("GPBoost", 365, PALE)],
        y=TOP + 2.95,
        label_w=2.0,
        w=7.6,
        row_h=0.7,
        max_value=400,
    )
    chip(s, 9.2, 2.2, 3.2, "RQ2: not supported", LIGHT_VIOLET, VIOLET)
    text(
        s,
        9.2,
        2.95,
        3.25,
        2.5,
        "GPBoost only helps where we have no data at all.",
        size=20,
        color=GREY,
    )
    say(
        s,
        "Research question 2 asked: is a spatial model better? GPBoost combines boosting with "
        "a smooth price map over Switzerland, so nearby flats can share information. We "
        "compared both models on the same test flats. Overall GPBoost is 9 francs worse, and "
        "that difference is significant. It only wins for municipalities the model has never "
        "seen, which is rare in practice. So RQ2 is not supported, and LightGBM stays.",
        "Exact: LightGBM-TE 287.0 vs GPBoost 295.7 (−8.7 CHF, bootstrap CI excludes 0). "
        "Sparse municipalities (< 5 flats): −1.1, no advantage. Unseen municipalities: 360.8 "
        "(GPBoost) vs 374.3. GPBoost variance split: canton 30.2 %, spatial 15.0 %, residual "
        "41.0 %. Its errors cluster slightly less in space (Moran's I 0.024 vs 0.032).",
    )


def rq1_text(deck: Deck) -> None:
    """What the model reads in a listing text."""
    s = statement(
        deck,
        "Rent model · RQ1",
        "Reading the description lowers the error by 12 %",
        f"{PIPE} §7–8 (text preparation) and §17 (text ablation)",
    )
    text(s, LEFT, TOP - 0.1, 7.6, 0.4, "Example description (made up)", size=16, color=GREY)
    hl = {"bold": True, "color": VIOLET}
    rect(s, LEFT, TOP + 0.4, 7.4, 2.4, LIGHT)
    text(
        s,
        LEFT + 0.3,
        TOP + 0.6,
        6.9,
        2.1,
        [
            [
                "«Helle 3.5-Zimmer-Wohnung mit ",
                ("Seesicht", hl),
                " in Zürich, ",
                ("Neubau", hl),
                " nach ",
                ("Minergie", hl),
                "-Standard. Mietzins ",
                ("[PRICE]", {"bold": True, "color": MID_GREY}),
                ".»",
            ]
        ],
        size=20,
    )
    text(
        s,
        LEFT,
        TOP + 3.05,
        7.6,
        0.4,
        "Typical extra CHF per m² when the word appears",
        size=16,
        color=GREY,
    )
    for i, word in enumerate(["lake view +21 %", "new build +15 %", "Minergie +10 %"]):
        chip(s, LEFT + i * 2.5, TOP + 3.5, 2.35, word, LIGHT_BLUE, HSLU_BLUE)
    big_number(s, 9.0, TOP + 0.3, 3.4, "−CHF 35", "per flat and month", HSLU_BLUE, 48)
    chip(s, 9.0, TOP + 2.2, 3.2, "RQ1: supported", LIGHT_BLUE, HSLU_BLUE)
    say(
        s,
        "Research question 1: does the listing text help? The table data does not know that "
        "a flat has a lake view or is a new Minergie building, but the description says so. "
        "The model turns the text into word features: which words appear, and how unusual "
        "they are. One important detail: we replace prices, names and phone numbers in the "
        "text with placeholders, otherwise the model could simply read the rent from the "
        "text. Result: the error drops by 30 francs, 10 percent, and the gain is "
        "significant. So RQ1 is supported.",
        "Text stages on the test set: S0 287.0 → S1 (keywords + TF-IDF) 256.9 (−30.1, "
        "bootstrap CI 22.7–38.1). Sentence embeddings on top: −1.4 (no gain). Rule-based "
        "attributes: +0.5, not significant. A fused neural network was clearly worse "
        "(CV 313.7). Price leak in the demo texts: 100 % before, 0 % after anonymising. The "
        "word premiums are raw medians (not causal): with a lake view the median CHF/m² is "
        "about 21 % higher. Some words even go the other way (balcony −5 %, garage −6 %), "
        "because they are typical of cheaper suburban flats.",
    )
