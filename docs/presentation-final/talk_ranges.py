"""Talk slides for the price ranges, the explanations and the error analysis (RQ3).

The running example is the app result for Bundesplatz 1, Bern (75 m², CHF 2,150).
"""

from deck import Deck
from deck_kit import (
    BLACK,
    GREY,
    HSLU_BLUE,
    VIOLET,
    rect,
    text,
)
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches
from talk_kit import (
    BLUE,
    LEFT,
    PALE,
    TOP,
    WIDTH,
    big_number,
    chip,
    hbars,
    say,
    statement,
)

PIPE = "dspro2_ml_pipeline_comparis.ipynb"
LIGHT_BLUE = RGBColor(0xDC, 0xEB, 0xF8)
LIGHT_VIOLET = RGBColor(0xEE, 0xE8, 0xF6)
LIGHT_ORANGE = RGBColor(0xFF, 0xF6, 0xD8)


def range_example(deck: Deck) -> None:
    """The running example as a price band: estimate, ranges and asking rent."""
    s = statement(
        deck,
        "Price ranges",
        "Back to Bern: CHF 2,150 is a normal rent",
        "RentLens app, Fair-Rent Check, Bundesplatz 1, Bern, 75 m² (model rent_bundle_v2)",
    )
    lo, hi, x0, w = 1_500, 2_950, LEFT + 0.3, WIDTH - 0.6

    def px(chf: float) -> float:
        return x0 + w * (chf - lo) / (hi - lo)

    y = 2.55
    rect(s, px(1_627), y, px(2_828) - px(1_627), 0.9, PALE)
    rect(s, px(1_867), y, px(2_511) - px(1_867), 0.9, BLUE)
    for chf in range(1_600, 2_900, 200):
        text(
            s,
            px(chf) - 0.6,
            y + 1.0,
            1.2,
            0.35,
            f"{chf:,}",
            size=14,
            color=GREY,
            align=PP_ALIGN.CENTER,
        )
    est = s.shapes.add_shape(
        MSO_SHAPE.DIAMOND, Inches(px(2_088) - 0.25), Inches(y + 0.2), Inches(0.5), Inches(0.5)
    )
    est.fill.solid()
    est.fill.fore_color.rgb = BLACK
    est.line.fill.background()
    rect(s, px(2_150) - 0.03, y - 0.35, 0.06, 1.6, VIOLET)
    text(
        s,
        px(2_150) - 1.0,
        y - 0.8,
        2.0,
        0.4,
        "asking CHF 2,150",
        size=16,
        bold=True,
        color=VIOLET,
        align=PP_ALIGN.CENTER,
    )
    legend = [
        (BLACK, "estimate CHF 2,088"),
        (BLUE, "middle 50 %: 1,867–2,511"),
        (PALE, "80 % range: 1,627–2,828"),
    ]
    for i, (color, label) in enumerate(legend):
        rect(s, LEFT + i * 3.9, 4.35, 0.3, 0.3, color)
        text(s, LEFT + 0.42 + i * 3.9, 4.27, 3.4, 0.45, label, size=16)
    chip(s, LEFT, 5.2, 4.6, "Verdict: within the range", LIGHT_BLUE, HSLU_BLUE)
    text(
        s,
        5.8,
        5.15,
        6.6,
        0.6,
        "51 % of similar offers are cheaper",
        size=20,
        bold=True,
        anchor=MSO_ANCHOR.MIDDLE,
    )
    say(
        s,
        "Now back to our flat in Bern. A single number would be dishonest, so the model "
        "gives a range. The diamond is the estimate: about 2,090 francs. The dark band is "
        "the middle half of comparable offers, the light band is the range where 80 percent "
        "of such flats lie. The red line is the asking rent, 2,150. It sits inside the "
        "range, about in the middle of the market: 51 percent of similar offers are cheaper. "
        "So the answer to our opening question: this is a normal rent, not a bargain and not "
        "too high.",
        "The ranges come from quantile models (LightGBM with quantile loss) plus conformal "
        "calibration on the calibration set. This example has no description, so the app "
        "uses the base model S0; with a text the text model is used.",
    )


def rq3(deck: Deck) -> None:
    """Do the 80 % ranges keep their promise?"""
    s = statement(
        deck,
        "Price ranges · RQ3",
        "The 80 % range keeps its promise, but it is wide",
        f"{PIPE} §18–19 (quantile models and conformal calibration, test set)",
    )
    big_number(s, LEFT, 2.0, 3.6, "79.6 %", "of test flats lie inside their 80 % range", BLACK, 54)
    big_number(s, 4.9, 2.0, 3.6, "9 of 12", "groups (region × price level) reach 80 %", BLACK, 54)
    big_number(
        s, 8.95, 2.0, 3.5, "CHF 966", "average width, wider than one fixed band (808)", VIOLET, 54
    )
    chip(s, LEFT, 5.0, 3.2, "RQ3: partly", LIGHT_ORANGE, RGBColor(0x6B, 0x4D, 0x00))
    say(
        s,
        "Research question 3: can we trust these ranges? We promised 80 percent. On the test "
        "set 79.6 percent of the flats are inside their range, so the promise holds. It also "
        "holds in 9 of 12 groups, when we split by language region and price level; the three "
        "misses are small Italian-speaking groups. But our hypothesis was also that the "
        "ranges are narrower than one fixed plus-minus band, and that is not the case: on "
        "average they are 966 francs wide. So RQ3 is partly supported: reliable, but not "
        "sharper.",
        "Method: Mondrian conformalized quantile regression (CQR), calibrated separately per "
        "language region × predicted price band. The constant band reaches the same coverage "
        "with width 808, but it is unfair: too wide for cheap and too narrow for expensive "
        "flats. Text model in the app: width 820, coverage 79.0 %.",
    )


def why(deck: Deck) -> None:
    """Explanation of the running example."""
    s = statement(
        deck,
        "Price ranges",
        "Every estimate comes with its reasons",
        "RentLens app (SHAP of the served model) and " + PIPE + " §20 (explainability)",
    )
    text(
        s, LEFT, TOP - 0.1, WIDTH, 0.4, "Bern example: what moves the estimate", size=16, color=GREY
    )
    mid = 8.2  # the zero line; values sit in their own column on the right
    rows = [
        ("Living area (75 m²)", -6),
        ("Rent level of the municipality", 6),
        ("Population of the municipality", 6),
    ]
    for i, (label, pct) in enumerate(rows):
        y = TOP + 0.6 + i * 1.0
        text(s, LEFT, y, 4.6, 0.7, label, size=20, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
        length = abs(pct) * 0.4
        color = HSLU_BLUE if pct < 0 else VIOLET
        rect(s, mid if pct > 0 else mid - length, y + 0.1, length, 0.5, color)
        tx = 11.0
        text(
            s,
            tx,
            y,
            1.1,
            0.7,
            f"{pct:+d} %".replace("-", "−"),
            size=20,
            bold=True,
            color=color,
            anchor=MSO_ANCHOR.MIDDLE,
            align=PP_ALIGN.RIGHT,
        )
    rect(s, mid - 0.01, TOP + 0.5, 0.02, 3.0, GREY)
    text(
        s,
        LEFT,
        5.6,
        WIDTH,
        0.6,
        "Across all flats: size matters most, then location.",
        size=20,
        bold=True,
    )
    say(
        s,
        "A number without a reason is hard to trust. So the app shows what moved the "
        "estimate, using SHAP. Think of it like this: we start from an average flat, about "
        "1,750 francs, and each feature pushes the estimate up or down. For the Bern flat "
        "the size pulls it down by 6 percent, because 75 square metres is a bit smaller than "
        "the average flat. The rent level and the size of the municipality push it up by 6 "
        "percent each, because Bern is an expensive city. Over all flats, size is the "
        "strongest driver, then the location.",
        "TreeSHAP on 2,000 test flats; base value CHF 1,742 (geometric mean training rent). "
        "Order of mean |SHAP|: area, district rent level, rooms, municipality rent level, "
        "year built. The notebook plot is in the backup.",
    )


def hard_cases(deck: Deck) -> None:
    """Error by price quartile: the expensive tail."""
    s = statement(
        deck,
        "Price ranges",
        "Expensive flats are the hard cases",
        f"{PIPE} §21 (error analysis, test set)",
    )
    text(
        s,
        LEFT,
        TOP - 0.1,
        WIDTH,
        0.4,
        "Average error, CHF per month, by actual rent",
        size=16,
        color=GREY,
    )
    rows = [
        ("Cheapest quarter", 171, PALE),
        ("Second quarter", 172, PALE),
        ("Third quarter", 233, PALE),
        ("Most expensive quarter", 554, VIOLET),
    ]
    hbars(s, rows, y=TOP + 0.5, label_w=3.8, row_h=0.95, size=20, w=8.2)
    big_number(
        s,
        9.6,
        TOP + 0.6,
        2.9,
        "−CHF 265",
        "too low on average for the most expensive quarter",
        VIOLET,
        40,
    )
    say(
        s,
        "Where does the model fail? The cheap and middle flats are fine, about 170 to 233 "
        "francs off. The most expensive quarter is off by 554 francs, and the model "
        "estimates them too low, by 265 francs on average. It pulls everything towards the "
        "middle. These flats have things our data does not see well: luxury fittings, views, "
        "exceptional locations. The model knows it: the ranges are wider there.",
        "By language region: German 254, French 324, Italian 366 (fewest flats). Cheap "
        "flats are slightly overestimated. Same pattern as in DSPRO1.",
    )
