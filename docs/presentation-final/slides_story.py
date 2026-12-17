"""Story slides around the notebook steps: title, recap, maps, overviews, demo, conclusions."""

from deck import Deck
from deck_kit import (
    APP_SHOTS,
    ASSETS,
    BLACK,
    CREAM,
    GREY,
    HSLU_BLUE,
    ICE,
    INK,
    LAVENDER,
    MID_GREY,
    NEUTRAL,
    VIOLET,
    WHITE,
    YELLOW,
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
from pptx.slide import Slide
from talk_kit import COMPARIS_FIG, LEFT, TOP, figure, say, statement

AGENDA = [
    "The Question and the Mid-Term",
    "Data: 75,420 Listings → 21,816 Flats",
    "Rent Model (RQ1, RQ2)",
    "Price Ranges and Explanations (RQ3)",
    "Purchase Prices and Quality of Life (RQ4)",
    "Experiments and Demo",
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
        "SAY:\nWelcome. We are Team 6, Elias and Timo. Our project is RentLens: it tells "
        "you whether a rent in Switzerland is fair, how sure that answer is, and what the "
        "neighbourhood is like. At the mid-term we showed a pilot on last semester's data; "
        "today we show the final results on our own Comparis data. The detailed notebook "
        "steps are in the backup, in case you have questions.",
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
        ("Comparis data", "75,420 listings, frozen test set"),
        ("Text features (RQ1)", "Text lowers the error by 12 %"),
        ("GPBoost (RQ2, RQ3)", "Tested once on 4,267 flats"),
        ("QoLI validation (RQ4)", "2 of 4 checks hold"),
        ("Dash app + deployment", "App runs; public deployment open"),
    ]
    text(s, 0.86, 1.35, 4.6, 0.35, "Mid-term plan", size=16, bold=True, color=MID_GREY)
    text(s, 6.0, 1.35, 6.4, 0.35, "Final", size=16, bold=True, color=HSLU_BLUE)
    for i, (plan, done) in enumerate(rows):
        y = 1.85 + i * 0.8
        box(s, 0.86, y, 4.6, 0.64, plan, style=NEUTRAL, size=16, align=PP_ALIGN.LEFT)
        arrow(s, 5.5, y + 0.32, 5.92, y + 0.32)
        done_style = CREAM if "open" in done else ICE
        box(s, 6.0, y, 6.4, 0.64, done, style=done_style, size=16, align=PP_ALIGN.LEFT)
    box(
        s,
        0.86,
        6.0,
        11.54,
        0.55,
        [[("New:  ", {"bold": True}), "purchase prices · listing photos · four more experiments"]],
        style=INK,
        size=16,
        rounded=False,
    )
    notes(
        s,
        "Left the plan from the mid-term, right what happened. Everything planned is "
        "done except the public deployment. Details: data 26.10.–25.11. with a frozen train / "
        "calibration / test split; text −30.1 CHF (−10.5 %); building ID for 87 % of the "
        "flats. In addition we tested six ideas that were "
        "not in the plan; they come in section six.",
    )


def research_questions(deck: Deck) -> None:
    """The research questions as a reminder; answers follow at the end."""
    s = deck.content("Research Questions", "Unchanged since the proposal; answers at the end")
    rqs = [
        ("RQ1", "Listing text", "Does the listing text make the estimate better?"),
        ("RQ2", "Spatial model", "Is a spatial model (GPBoost) better than LightGBM?"),
        ("RQ3", "Price ranges", "Are the 80 % price ranges reliable for every group?"),
        ("RQ4", "Quality of life", "Is the quality-of-life index valid and stable?"),
        ("RQ5", "Usability", "Can tenants and landlords use the app? (optional)"),
    ]
    for i, (tag, head, question) in enumerate(rqs):
        y = 1.45 + i * 0.92
        style = NEUTRAL if tag == "RQ5" else INK
        box(s, 0.86, y, 2.2, 0.74, [[(tag, {"bold": True})], head], style=style, size=14)
        text(s, 3.3, y, 9.1, 0.74, question, size=18, anchor=MSO_ANCHOR.MIDDLE)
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
        ("dspro2_ml_pipeline_comparis", "Rent model · sections 3–4", ICE),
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
        "Red number = the keyword with the same number",
        size=14,
        color=GREY,
    )
    badge(s, 6.3, 5.75, 0.34, "1", filled=False)
    text(
        s,
        6.75,
        5.72,
        5.6,
        0.7,
        "Outlined number = read the figure in this order",
        size=14,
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
        ("Photo labels (CLIP) as features", 14.3, "hold-out, vs old data", HSLU_BLUE),
        ("Listing photos on top of text", 11.3, "hold-out", HSLU_BLUE),
        ("Neighbour prices (kNN)", 5.3, "cross-validation", HSLU_BLUE),
        ("Aerial images", 2.5, "CV; 0.25 on top of photos", YELLOW),
        ("Data-quality pass", 2.2, "hold-out, not significant", YELLOW),
        ("Municipal taxes 2026", 1.6, "CV, significant", YELLOW),
        ("Adding DSPRO1 Rentumo data", -0.7, "hold-out, not significant", VIOLET),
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
    details = _demo_steps(s, steps)
    notes(
        s,
        details + "Live demo if possible: uv run --extra app python -m rentml.app, then "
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
    details = _demo_steps(s, steps)
    notes(
        s,
        details + "The landlord view returns a band instead of a single price. The app picks the "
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


def _demo_steps(s: Slide, steps: list[tuple[str, str]]) -> str:
    """Numbered keywords next to the app screenshots; returns the details for the notes."""
    for k, (head, _) in enumerate(steps):
        y = 1.6 + k * 1.2
        badge(s, 9.75, y, 0.42, str(k + 1), filled=False)
        text(s, 10.3, y, 2.2, 1.0, head, size=20, bold=True)
    return "".join(f"{k}. {head}: {body} " for k, (head, body) in enumerate(steps, 1)) + "\n\n"


PIPE_NB = "dspro2_ml_pipeline_comparis.ipynb"


def _map_caption(slide: Slide, left: str, right: str) -> None:
    """Bold captions under the two map panels, as on the QoLI map slide."""
    text(slide, LEFT, 6.0, 6.0, 0.45, left, size=17, bold=True)
    text(slide, 6.9, 6.0, 5.6, 0.45, right, size=17, bold=True)


def rent_map(deck: Deck) -> None:
    """Median rent per m² by municipality and district (after the rent distribution)."""
    s = statement(
        deck,
        "Rent model",
        "Location alone nearly triples the price per m²",
        f"{PIPE_NB} §21 (maps)",
    )
    figure(s, COMPARIS_FIG / "rent_ppsqm_map.png", y=TOP - 0.05, h=4.2)
    _map_caption(s, "Zug, Geneva: CHF 36 per m²", "Jura: CHF 13.5 per m²")
    say(
        s,
        "Where is renting expensive? This is the median rent per square metre. Left per "
        "municipality, right per district; grey means fewer than 20 flats, which we do not "
        "show. Dark purple is expensive: Zurich, Zug, the Lake Geneva region. Zug and Geneva "
        "cost about 36 francs per square metre and month, the Jura 13.5. The same flat costs "
        "almost three times as much depending on where it stands. That is why the model "
        "needs the location.",
        "Median CHF 21.1 per m² over all 21,816 apartments. Left: 223 municipalities with at "
        "least 20 flats, right: 127 of 144 districts (data licence: at least 20 objects per "
        "cell). Canton medians: Zug 36.5, Geneva 36.2, Zurich 31.2; Jura 13.5, Neuchâtel "
        "15.6; Ticino 19.4. Location enters the model as target encodings of canton, "
        "district and municipality plus coordinates.",
    )


def error_map(deck: Deck) -> None:
    """Test error of the base model S0 by district and canton (after the hard cases)."""
    s = statement(
        deck,
        "Price ranges",
        "The base model misses most in Ticino and Valais",
        f"{PIPE_NB} §21 (maps, test set)",
    )
    figure(s, COMPARIS_FIG / "error_region_map.png", y=TOP - 0.05, h=4.2)
    _map_caption(s, "Ticino 17.9 %  ·  Valais 20.1 %", "German part 13.5 %")
    say(
        s,
        "Where does the base model miss? This is the average error in percent of the rent on "
        "the test set, left per district, right per canton. Light is good, dark red is bad. "
        "In the German part the model is off by 13.5 percent, in Ticino by almost 18 and in "
        "Valais by 20 percent. In the south we have the fewest flats, and many are holiday "
        "or lake flats whose prices vary a lot. That is why our ranges are calibrated per "
        "language region and are wider there.",
        "Base model S0 = LightGBM with target encodings, test MAE CHF 287 on 4,267 flats. "
        "Language regions: German 13.5 %, French 14.3 %, Italian 17.7 % (MAPE). Cantons: "
        "Valais 20.1 %, Ticino 17.9 %, Glarus 16.1 %, Lucerne 16.0 %; Zug 29.3 % rests on "
        "only 21 test flats. Best: Fribourg 10.2 %, Basel-Land 10.9 %. Grey: fewer than 20 "
        "test flats. The Italian region has about 9 % of the training flats.",
    )
