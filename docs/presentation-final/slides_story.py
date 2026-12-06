"""Story slides around the notebook steps: title, recap, maps, overviews, demo, conclusions."""

from deck import Deck
from deck_kit import (
    APP_SHOTS,
    ASSETS,
    BLACK,
    CREAM,
    GREEN,
    GREY,
    INK,
    LAVENDER,
    MID_GREY,
    MINT,
    NEUTRAL,
    ORANGE,
    RED,
    WHITE,
    arrow,
    badge,
    box,
    fit_picture,
    line,
    notes,
    picture,
    rect,
    text,
)
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN

AGENDA = [
    "Recap: From Mid-Term to Final",
    "Data: 75,420 Listings → 22,024 Flats",
    "Rent Model, Step by Step (RQ2)",
    "Text and Price Intervals (RQ1, RQ3)",
    "Purchase Prices and Quality of Life (RQ4)",
    "What Else Helps? Six Experiments",
    "Demo: RentLens App",
    "Conclusions",
]


def title_slide(deck: Deck) -> None:
    """Title slide in the layout of the mid-term deck."""
    s = deck.add()
    picture(s, ASSETS / "logo_black.png", 0.76, 0.48, h=0.55)
    text(
        s,
        1.241,
        1.51,
        9.8,
        1.12,
        [
            "RENTLENS: FAIR RENT AND QUALITY OF LIFE",
            "IN SWITZERLAND",
            [
                (
                    "Explainable rent prediction with calibrated ranges and a "
                    "quality-of-life index",
                    {"size": 14, "bold": False},
                )
            ],
        ],
        size=24,
        bold=True,
    )
    picture(s, ASSETS / "campus.jpg", 3.279, 3.583, w=10.054, h=3.917)
    rect(s, 1.25, 2.93, 5.5, 1.62, BLACK)
    text(
        s,
        1.5,
        3.1,
        5.1,
        1.35,
        [
            "DSPRO2 Project · Final Presentation",
            "",
            "Team:\t\tElias Martinelli, Timo Schlumpf",
            "Supervisor:\tDr. Elena Nazarenko",
        ],
        size=12,
        color=WHITE,
    )
    picture(s, ASSETS / "stripes.png", 0, 4.87, w=1.65, h=1.65)
    picture(s, ASSETS / "logo_black.png", 0.524, 6.894, h=0.435)
    notes(
        s,
        "Welcome. We are Team 6, Elias and Timo. At the mid-term we showed a pilot on "
        "last semester's data. Today we walk through the final notebooks step by step: "
        "each slide shows a real notebook cell, and the red numbers in the screenshot "
        "match the numbered explanation next to it.",
    )


def agenda(deck: Deck) -> None:
    """Numbered agenda in two columns."""
    s = deck.content("Agenda")
    for i, label in enumerate(AGENDA):
        col, row = divmod(i, 4)
        x0, y0 = (0.858, 5.781)[col], 1.4 + row * 1.12
        text(
            s,
            x0,
            y0,
            0.98,
            1.12,
            str(i + 1),
            size=30,
            bold=True,
            anchor=MSO_ANCHOR.MIDDLE,
            align=PP_ALIGN.CENTER,
        )
        text(s, x0 + 0.984, y0, 4.3, 1.12, label, size=14, anchor=MSO_ANCHOR.MIDDLE)
    picture(s, ASSETS / "stripes.png", 11.684, 4.875, w=1.65, h=1.65)


def recap(deck: Deck) -> None:
    """Mid-term plan next to what was delivered."""
    s = deck.content("From Mid-Term to Final", "What we promised on 22.10. and what we delivered")
    rows = [
        (
            "Comparis data via Apify, freeze 06.11.",
            "75,420 listings, 26.10.–25.11.; frozen train / calibration / test split",
        ),
        ("Text features (RQ1), 20.11.", "Listing text lowers the error by CHF 34.6 (−11.9 %)"),
        (
            "Tune GPBoost, confirmatory run, 06.12.",
            "Tuned and tested once on 4,305 hold-out apartments (RQ2, RQ3)",
        ),
        ("QoLI validation (RQ4)", "Replicated on 19,880 Comparis flats: 2 of 4 checks hold"),
        ("Missing building data (51.5 %)", "Building ID (EGID) for 86.6 % of model objects"),
        (
            "Dash app + deployment, 11.12.",
            "App serves the Comparis model with text variant; public deployment still open",
        ),
    ]
    text(s, 0.86, 1.35, 4.6, 0.35, "Mid-term plan", size=14, bold=True, color=MID_GREY)
    text(s, 6.0, 1.35, 6.4, 0.35, "Final", size=14, bold=True, color=GREEN)
    for i, (plan, done) in enumerate(rows):
        y = 1.8 + i * 0.68
        box(s, 0.86, y, 4.6, 0.56, plan, style=NEUTRAL, size=12, align=PP_ALIGN.LEFT)
        arrow(s, 5.5, y + 0.28, 5.92, y + 0.28)
        done_style = CREAM if "open" in done else MINT
        box(s, 6.0, y, 6.4, 0.56, done, style=done_style, size=12, align=PP_ALIGN.LEFT)
    box(
        s,
        0.86,
        6.0,
        11.54,
        0.5,
        [
            [
                ("New since mid-term:  ", {"bold": True}),
                "purchase-price model · listing photos · neighbour prices · taxes 2026 · aerial "
                "images · data-quality pass",
            ]
        ],
        style=INK,
        size=12,
        rounded=False,
    )
    notes(
        s,
        "Left the plan from the mid-term, right what happened. Everything planned is "
        "done except the public deployment. In addition we tested six ideas that were "
        "not in the plan; they come in section six.",
    )


def research_questions(deck: Deck) -> None:
    """The research questions as a reminder; answers follow at the end."""
    s = deck.content("Research Questions", "Unchanged since the proposal; answers at the end")
    rqs = [
        (
            "RQ1",
            "Listing text",
            "How much does the description improve a model that already "
            "knows the flat and its location?",
        ),
        (
            "RQ2",
            "Spatial model",
            "Does GPBoost (spatial mixed effects) beat LightGBM in sparse "
            "municipalities and leave less spatial pattern in the errors?",
        ),
        (
            "RQ3",
            "Price intervals",
            "Do 80 % intervals hold 80 % in every language region and "
            "price band, and are they narrower than a constant band?",
        ),
        (
            "RQ4",
            "Quality of life",
            "Does the index agree with external data and stay stable under other weights?",
        ),
        (
            "RQ5",
            "Usability",
            "Can tenants and landlords use verdict, band and value score? (optional)",
        ),
    ]
    for i, (tag, head, question) in enumerate(rqs):
        y = 1.45 + i * 0.92
        style = NEUTRAL if tag == "RQ5" else INK
        box(s, 0.86, y, 2.2, 0.74, [[(tag, {"bold": True})], head], style=style, size=12)
        text(s, 3.3, y, 9.1, 0.74, question, size=13.5, anchor=MSO_ANCHOR.MIDDLE)
    notes(
        s,
        "Five questions, the first four are the core. We keep the wording from the "
        "proposal so the answers at the end can be checked against it.",
    )


def notebook_map(deck: Deck) -> None:
    """How the notebooks connect, plus how to read the step slides."""
    s = deck.content(
        "How the Notebooks Fit Together",
        "Every result in this talk comes from one of these executed notebooks",
    )
    core = [
        ("comparis_cleaning", "Data · section 2", LAVENDER),
        ("dspro2_ml_pipeline_comparis", "Rent model · sections 3–4", MINT),
        ("rentml.app (Dash)", "Demo · section 7", INK),
    ]
    for i, (name, sub, style) in enumerate(core):
        x = 0.86 + i * 4.0
        box(
            s,
            x,
            1.5,
            3.5,
            0.95,
            [[(name, {"bold": True, "font": "Consolas", "size": 12})], sub],
            style=style,
            size=11.5,
        )
        if i < 2:
            arrow(s, x + 3.53, 1.975, x + 3.97, 1.975)
    side = [("dspro2_buy_model", "Purchase prices"), ("dspro2_qoli", "Quality of life (RQ4)")]
    for i, (name, sub) in enumerate(side):
        x = 2.86 + i * 4.0
        box(
            s,
            x,
            2.85,
            3.5,
            0.8,
            [[(name, {"bold": True, "font": "Consolas", "size": 12})], sub],
            style=CREAM,
            size=11.5,
        )
    arrow(s, 3.6, 2.47, 3.6, 2.83)
    arrow(s, 9.6, 2.83, 9.6, 2.47)
    text(
        s,
        0.86,
        3.95,
        11.5,
        0.3,
        "Experiments (section 6): one notebook per idea, same folds, same test set",
        size=12,
        bold=True,
        color=GREY,
    )
    extras = [
        "image_features",
        "data_quality",
        "neighbour_price",
        "tax_enrichment",
        "aerial_features",
        "rentumo_pooling",
    ]
    for i, name in enumerate(extras):
        box(s, 0.86 + i * 1.94, 4.35, 1.82, 0.5, name, style=NEUTRAL, size=10.5)
    line(s, 0.86, 5.15, 12.4, 5.15, width=1.5)
    text(s, 0.86, 5.3, 3.0, 0.3, "How to read the next slides", size=13, bold=True)
    badge(s, 0.86, 5.75, 0.34, "1")
    text(
        s,
        1.3,
        5.72,
        4.9,
        0.7,
        "Red number in the screenshot = step 1 in the column next to it",
        size=12,
        color=GREY,
    )
    badge(s, 6.3, 5.75, 0.34, "1", filled=False)
    text(
        s,
        6.75,
        5.72,
        5.6,
        0.7,
        "Outlined number = read the figure in this order; long code is cut at  # ...",
        size=12,
        color=GREY,
    )
    notes(
        s,
        "Two core notebooks: cleaning and the rent model. Purchase prices and the "
        "quality-of-life index branch off; six experiment notebooks reuse the same folds "
        "and test set. On the following slides the red numbers link screenshot and text.",
    )


def extras_overview(deck: Deck) -> None:
    """Bar overview of what each experiment changed in the rent error."""
    s = deck.content(
        "What Else Helps? Overview",
        "Reduction of the rent error in CHF per month (higher = better)",
    )
    rows = [
        ("Photo labels (CLIP) as features", 14.3, "hold-out, vs old data", GREEN),
        ("Listing photos on top of text", 11.3, "hold-out", GREEN),
        ("Neighbour prices (kNN)", 5.3, "cross-validation", GREEN),
        ("Aerial images", 2.5, "CV; 0.25 on top of photos", ORANGE),
        ("Data-quality pass", 2.2, "hold-out, not significant", ORANGE),
        ("Municipal taxes 2026", 1.6, "CV, significant", ORANGE),
        ("Adding DSPRO1 Rentumo data", -0.7, "hold-out, not significant", RED),
    ]
    x0, scale = 5.6, 0.33
    line(s, x0, 1.45, x0, 6.0, color=MID_GREY, width=1)
    for i, (label, gain, kind, color) in enumerate(rows):
        y = 1.55 + i * 0.63
        text(s, 0.86, y, 4.5, 0.45, label, size=13, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.RIGHT)
        width = abs(gain) * scale
        rect(s, x0 if gain > 0 else x0 - width, y + 0.06, width, 0.33, color)
        tx = x0 + width + 0.12 if gain > 0 else x0 + 0.12
        text(
            s,
            tx,
            y,
            4.0,
            0.45,
            [[(f"{gain:+.1f}", {"bold": True}), f"   {kind}"]],
            size=12,
            anchor=MSO_ANCHOR.MIDDLE,
            color=GREY,
        )
    box(
        s,
        0.86,
        6.1,
        11.54,
        0.5,
        [
            [
                ("Lesson:  ", {"bold": True}),
                "new information (photos, neighbours) beats more rows or more cleaning",
            ]
        ],
        style=INK,
        size=12.5,
        rounded=False,
    )
    notes(
        s,
        "Before the details, the overview. Green is a clear gain, orange small, red none. "
        "Hold-out numbers are final; cross-validation numbers are still candidates.",
    )


def demo(deck: Deck) -> None:
    """Section 7: three app slides with the report screenshots."""
    s = deck.content(
        "Demo · Fair-Rent Check",
        "Input form (left) and the result for Bundesplatz 1, Bern, 75 m², CHF 2,150 (right)",
        crumb="DEMO · 1 / 3",
    )
    fit_picture(s, APP_SHOTS / "tenant.png", 0.86, 1.35, 2.9, 5.3, border=True)
    fit_picture(s, APP_SHOTS / "tenant_result.png", 3.95, 1.35, 5.5, 5.3, border=True)
    steps = [
        (
            "Address and flat",
            "Official address search; the flat from the GWR fills area and rooms.",
        ),
        ("Verdict", "«Im erwarteten Bereich»: CHF 2,150 lies inside the 80 % range 1,627–2,828."),
        ("Why", "Top SHAP drivers and the quality-of-life profile of the municipality."),
    ]
    _demo_steps(s, steps)
    notes(
        s,
        "Live demo if possible: uv run --extra app python -m rentml.app, then "
        "/mietcheck. Otherwise this screenshot: left the input, right the result with "
        "the estimate, the range and the drivers. Legal note: no legal assessment, links "
        "to the official tenancy offices.",
    )
    s = deck.content(
        "Demo · Price Band for Landlords",
        "Optional listing details, photos and a what-if curve",
        crumb="DEMO · 2 / 3",
    )
    fit_picture(s, APP_SHOTS / "landlord.png", 0.86, 1.35, 2.9, 5.3, border=True)
    fit_picture(s, APP_SHOTS / "landlord_result.png", 3.95, 1.35, 5.5, 5.3, border=True)
    steps = [
        ("Details", "Floor, lift, balcony … and up to six photos; empty fields stay unknown."),
        ("Price band", "Middle 50 % of comparable offers: CHF 1,937–2,629."),
        ("What-if", "Change only the area: the estimate never decreases with more m²."),
    ]
    _demo_steps(s, steps)
    notes(
        s,
        "The landlord view returns a band instead of a single price. The app picks the "
        "strongest model the inputs allow and names it.",
    )
    s = deck.content(
        "Demo · Rent Map",
        "Median net asking rent per m², at least 20 flats per unit",
        crumb="DEMO · 3 / 3",
    )
    fit_picture(s, APP_SHOTS / "map.png", 0.86, 1.35, 11.54, 5.35, border=True)
    notes(
        s,
        "Canton, district or municipality level. Lakes are drawn as their own layer "
        "because the official boundaries assign them to the shore municipalities.",
    )


def _demo_steps(s, steps: list[tuple[str, str]]) -> None:
    for k, (head, body) in enumerate(steps):
        y = 1.45 + k * 1.45
        badge(s, 9.75, y, 0.32, str(k + 1), filled=False)
        text(
            s,
            10.2,
            y - 0.02,
            2.2,
            1.35,
            [[(head, {"bold": True, "size": 13})], [(body, {"size": 11.5, "color": GREY})]],
        )
