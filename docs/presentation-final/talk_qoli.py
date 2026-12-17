"""Talk slides for purchase prices, the quality-of-life index (RQ4) and the photo experiment.

Municipality values come from `app/data/qoli_municipalities.parquet` (export of
`dspro2_qoli.ipynb` §17, 2,110 municipalities); the Swiss median is the median municipality.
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
    box,
    rect,
    text,
)
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from talk_kit import (
    COMPARIS_FIG,
    LEFT,
    PALE,
    TOP,
    WIDTH,
    big_number,
    chip,
    figure,
    hbars,
    say,
    statement,
)

QOLI = "dspro2_qoli.ipynb"
LIGHT_BLUE = RGBColor(0xDC, 0xEB, 0xF8)
LIGHT_ORANGE = RGBColor(0xFF, 0xF6, 0xD8)
DARK_ORANGE = RGBColor(0x6B, 0x4D, 0x00)
DIMENSIONS = ["Public transport", "Quiet", "Shops and services", "Green space"]


def buy(deck: Deck) -> None:
    """The rent recipe applied to purchase prices."""
    s = statement(
        deck,
        "Purchase prices",
        "The same recipe also works for buying",
        "dspro2_buy_model.ipynb §6 and §11 (frozen test set)",
    )
    text(s, LEFT, TOP - 0.1, WIDTH, 0.4, "Average error per property, CHF", size=16, color=GREY)
    rows = [("Without location", 310_867, PALE), ("With location", 245_121, BLACK)]
    hbars(s, rows, y=TOP + 0.5, label_w=3.4, row_h=1.05, size=22, w=8.4)
    big_number(s, 9.7, TOP + 0.4, 2.8, "−21 %", "error, just by adding the location", HSLU_BLUE, 54)
    text(
        s,
        LEFT,
        4.9,
        WIDTH,
        0.6,
        "Half of the estimates are within 12 % of the asking price.",
        size=20,
        bold=True,
    )
    say(
        s,
        "Comparis also has 29,656 properties for sale. We took the exact same pipeline, "
        "same cleaning, same split, same model, and only changed the target to the asking "
        "price. Again location is the key: the average error drops from about 311,000 to "
        "245,000 francs. That sounds like a lot, but properties cost around a million: half "
        "of our estimates are within 12 percent of the asking price.",
        "MdAPE 12.3 %, R² 0.823; 42 % within ±10 %. With text and portal fields: 228k. "
        "Calibrated 80 % intervals: coverage 80.0 %. Photos would bring it to 218k "
        "(research only, photos are copyrighted).",
    )


def qoli_idea(deck: Deck) -> None:
    """What the quality-of-life index measures."""
    s = statement(
        deck,
        "Quality of life · RQ4",
        "Quality of life: four things we can measure",
        f"{QOLI} §3–10 (official open data, 346,837 inhabited hectares)",
    )
    parts = [
        ("Public transport", "how good the connection is,\ndistance to the stop", LAVENDER),
        ("Quiet", "road and rail noise,\nday and night", ICE),
        ("Shops and services", "shops, schools, doctors,\nrestaurants within reach", CREAM),
        ("Green space", "parks and forest\naround the home", ICE),
    ]
    w = (WIDTH - 3 * 0.25) / 4
    for i, (head, body, style) in enumerate(parts):
        box(
            s,
            LEFT + i * (w + 0.25),
            1.95,
            w,
            1.9,
            [[(head, {"bold": True, "size": 21})], "", *body.split("\n")],
            style=style,
            size=15,
        )
    rect(s, LEFT, 4.25, WIDTH, 0.04, GREY)
    box(
        s,
        3.9,
        4.6,
        5.5,
        1.1,
        [[("Average → score 0 to 100", {"bold": True})], "for every inhabited hectare"],
        style=(BLACK, BLACK, RGBColor(0xFF, 0xFF, 0xFF)),
        size=20,
    )
    say(
        s,
        "The second part of RentLens: what is the neighbourhood like? We built a "
        "quality-of-life index from four things we can measure with official open data. "
        "How well you are connected by public transport. How quiet it is, from the federal "
        "noise maps. How many shops, schools, doctors and restaurants you can reach. And how "
        "much green space is around. Each indicator is scaled to 0 to 100 and we take the "
        "average. We compute it for every inhabited hectare of Switzerland, that is 346,837 "
        "cells of 100 by 100 metres, and then for every municipality.",
        "Normalisation: min-max over inhabited hectares after winsorising at 1 %/99 %. "
        "Equal weights within and across dimensions; the app lets users change the weights. "
        "Core index = these four dimensions; an extended index adds air, sunshine, taxes and "
        "housing (backup). Methodology follows the OECD/JRC handbook on composite indicators.",
    )


def zermatt(deck: Deck) -> None:
    """Example: the best-scoring municipality and why."""
    s = statement(
        deck,
        "Quality of life · example",
        "Best score in Switzerland: Zermatt (70 of 100)",
        f"{QOLI} §10 (core index, population-weighted per municipality)",
    )
    zermatt_dims = [66, 100, 95, 21]
    median_dims = [40, 43, 47, 15]
    y0 = TOP + 0.35
    for i, name in enumerate(DIMENSIONS):
        y = y0 + i * 1.02
        text(s, LEFT, y, 3.2, 0.8, name, size=19, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
        for k, (value, color) in enumerate([(zermatt_dims[i], BLACK), (median_dims[i], PALE)]):
            by = y + 0.08 + k * 0.36
            rect(s, 4.25, by, 4.6 * value / 100, 0.32, color)
            text(
                s,
                4.25 + 4.6 * value / 100 + 0.1,
                by - 0.06,
                0.8,
                0.42,
                str(value),
                size=15,
                bold=k == 0,
            )
    for k, (label, color) in enumerate([("Zermatt", BLACK), ("median municipality", PALE)]):
        rect(s, 4.25 + k * 1.9, 1.62, 0.25, 0.25, color)
        text(s, 4.58 + k * 1.9, 1.55, 2.2, 0.4, label, size=14)
    box(
        s,
        9.85,
        TOP + 0.35,
        2.6,
        1.15,
        [[("Car-free", {"bold": True})], "→ very quiet"],
        style=LIGHT_BOX,
        size=18,
    )
    box(
        s,
        9.85,
        TOP + 1.65,
        2.6,
        1.15,
        [[("Tourism", {"bold": True})], "→ many services"],
        style=LIGHT_BOX,
        size=18,
    )
    box(
        s,
        9.85,
        TOP + 2.95,
        2.6,
        1.15,
        [[("Rock and ice", {"bold": True})], "→ little green"],
        style=LIGHT_BOX,
        size=18,
    )
    say(
        s,
        "Which municipality scores best? Zermatt, with 70 out of 100, while the typical "
        "Swiss municipality has 37. Why? Zermatt is car-free, so it gets the maximum score "
        "for quiet. Because of tourism it has an enormous number of shops, restaurants and "
        "services for its size. And the train station is right there. Green space is low, "
        "because around it there is rock and glacier, not parks. This example also shows a "
        "limit: the index measures the surroundings of your home. It does not know about "
        "jobs, prices or whether you would actually like to live in a tourist resort.",
        "Top 5: Zermatt 70.5, Saas-Fee 69.8, St. Moritz 61.4, Saas-Almagell 60.0, Saas-Grund "
        "59.8 (all car-free or tourist places). Zermatt: transport 66.1, quiet 100.0, "
        "services 94.9, green 20.8. Median municipality: 40.2 / 42.6 / 47.3 / 14.9, QoLI "
        "36.9.",
    )


LIGHT_BOX = (LIGHT, LIGHT, BLACK)


def cities(deck: Deck) -> None:
    """Ranking of the larger towns, with Bern from the running example."""
    s = statement(
        deck,
        "Quality of life · example",
        "Among larger towns, Baden and Luzern lead",
        f"{QOLI} §10 (municipalities with at least 10,000 residents)",
    )
    text(s, LEFT, TOP - 0.1, WIDTH, 0.4, "Quality-of-life score, 0 to 100", size=16, color=GREY)
    rows = [
        ("Baden", 59.3, BLACK),
        ("Luzern", 58.1, BLACK),
        ("Bern", 57.4, VIOLET),
        ("Genève", 57.4, PALE),
        ("Zürich", 57.1, PALE),
        ("Median municipality", 36.9, LIGHT_GREY_BAR),
        ("Val-de-Travers (last)", 36.5, LIGHT_GREY_BAR),
    ]
    hbars(s, rows, y=TOP + 0.4, label_w=3.6, row_h=0.62, size=19, fmt="{:.1f}", w=8.6, max_value=70)
    big_number(
        s, 9.9, TOP + 0.5, 2.6, "Bern 57", "better than 99 % of all municipalities", VIOLET, 44
    )
    say(
        s,
        "Among towns with at least 10,000 residents, Baden is first, thanks to good "
        "connections and a lot of green space, then Luzern. Our example city Bern is close "
        "behind with 57, which is better than 99 percent of all Swiss municipalities. The "
        "big cities are all close together because they all have excellent transport and "
        "services, but they are noisy. At the bottom are rural municipalities like "
        "Val-de-Travers, with fewer connections and services.",
        "Baden: transport 73.6, quiet 33.5, services 88.1, green 41.9. Luzern 76.5 / 36.9 / "
        "94.8 / 24.3. Bern 76.4 / 35.3 / 98.0 / 20.0 (rank 12 of 2,110). Bottom among towns "
        "≥ 10,000: Val-de-Travers 36.5, Estavayer 37.5, Val-de-Ruz 37.9.",
    )


LIGHT_GREY_BAR = RGBColor(0xBF, 0xBF, 0xBF)


def qoli_map(deck: Deck) -> None:
    """The index on the map (report figure)."""
    s = statement(
        deck,
        "Quality of life",
        "High where people and trains are",
        f"{QOLI} §15 (maps)",
    )
    figure(s, COMPARIS_FIG / "qoli_index_map.png", y=TOP - 0.05, h=4.3)
    text(s, LEFT, 6.0, 6.0, 0.45, "Left: every inhabited hectare", size=17, bold=True)
    text(s, 6.9, 6.0, 5.6, 0.45, "Right: per municipality", size=17, bold=True)
    say(
        s,
        "Here is the index on the map. Left, every inhabited hectare: yellow is high, dark "
        "blue is low. You see the cities, Geneva, Lausanne, Bern, Zurich, Basel, Lugano, and "
        "you see the valleys along the railway lines. White areas have nobody living there. "
        "Right, the same per municipality, weighted by where people live. The bright spot "
        "in the south is the Saas valley and Zermatt from the previous slide.",
        "Same colour scale on both maps (0–100, clipped at 20–80). The municipality value is "
        "the population-weighted mean of its hectares (BFS STATPOP 2021).",
    )


def value(deck: Deck) -> None:
    """Value score: quality of life per franc."""
    s = statement(
        deck,
        "Quality of life · example",
        "Most quality of life per franc: La Chaux-de-Fonds",
        f"{QOLI} §14 (value score, 197 municipalities with at least 20 flats)",
    )
    cards = [
        ("La Chaux-de-Fonds", "54", "CHF 13.8", "best value", LIGHT_BLUE, HSLU_BLUE),
        ("Horgen", "47", "CHF 31.7", "low value", LIGHT_ORANGE, DARK_ORANGE),
    ]
    for i, (name, q, price, verdict, fill, ink) in enumerate(cards):
        x = LEFT + i * 5.9
        rect(s, x, 1.95, 5.5, 3.3, fill)
        text(s, x + 0.35, 2.1, 5.0, 0.6, name, size=26, bold=True)
        big_number(s, x + 0.35, 2.75, 1.9, q, "quality of life", BLACK, 40)
        big_number(s, x + 2.3, 2.75, 3.1, price, "rent per m²", BLACK, 40)
        chip(s, x + 0.35, 4.55, 2.6, verdict, fill=RGBColor(0xFF, 0xFF, 0xFF), ink=ink)
    text(
        s,
        LEFT,
        5.6,
        WIDTH,
        0.6,
        "Better places cost more, but not everywhere equally.",
        size=20,
        bold=True,
    )
    say(
        s,
        "If you combine the index with the rents, you can ask: where do I get the most "
        "quality of life per franc? The winner is La Chaux-de-Fonds: a quality score of 54, "
        "almost like a big city, but a rent of only 13.80 per square metre. Horgen on Lake "
        "Zurich has a lower score, 47, but costs more than twice as much per square metre. "
        "Of course the lake and the commute to Zurich are things our index does not "
        "measure. So the value score is a pointer for a closer look, not a verdict.",
        "Value score = mean of the QoLI percentile and the inverted CHF/m² percentile, within "
        "peer groups of language region × size band. Best: La Chaux-de-Fonds 76.8, Nidau 74.2, "
        "Langenthal 73.3, Biel 72.7. Lowest: Gibloux 29.6, Einsiedeln 30.0, Küssnacht 30.6, "
        "Horgen 30.8. Over all flats Spearman(QoLI, CHF/m²) = +0.28.",
    )


def rq4(deck: Deck) -> None:
    """Is the index stable and valid?"""
    s = statement(
        deck,
        "Quality of life · RQ4",
        "The ranking is stable, the validity only partly",
        f"{QOLI} §11–12 (sensitivity and convergent validity)",
    )
    big_number(
        s,
        LEFT,
        2.0,
        3.6,
        "0.95",
        "rank correlation when we change the weights at random",
        BLACK,
        54,
    )
    big_number(s, 4.9, 2.0, 3.6, "2 of 4", "checks against other statistics pass", BLACK, 54)
    big_number(s, 8.95, 2.0, 3.5, "± 0", "extra accuracy for the rent model", VIOLET, 54)
    chip(s, LEFT, 5.0, 3.2, "RQ4: partly", LIGHT_ORANGE, DARK_ORANGE)
    say(
        s,
        "Research question 4: can we trust this index? First, stability: we changed the "
        "weights of the four parts at random thousands of times. The ranking of the "
        "municipalities hardly changes, the rank correlation is 0.95. Second, validity: "
        "there is no true quality-of-life score to compare with, so we checked it against "
        "other statistics. Two of four checks pass: better places have higher rents per "
        "square metre, and our services score agrees with official distances. Third, the "
        "index does not make the rent model better, because the model already knows the "
        "location. So RQ4 is partly supported.",
        "Stability: median Spearman 0.949, worst 5 % 0.719 (municipalities); objects 0.936 / "
        "0.772. Validity (Spearman): vacancy −0.01 ✗, population growth −0.06 ✗, rent/m² "
        "+0.37 ✓, OSM vs federal amenity distance −0.74 ✓. Within municipalities: ρ(QoLI, "
        "rent residual) −0.013; adding the QoLI to the rent model: +0.35 CHF, not "
        "significant.",
    )


def photos(deck: Deck) -> None:
    """The strongest experiment: listing photos."""
    s = statement(
        deck,
        "Experiments",
        "Photos show what the table misses: the condition",
        "dspro2_image_features.ipynb §7 and §9 (hold-out confirmation)",
    )
    big_number(s, LEFT, 2.0, 5.4, "−CHF 11", "error on top of the text model (−4 %)", HSLU_BLUE, 54)
    big_number(s, 6.9, 2.0, 5.4, "476,500", "listing photos, read by an image AI (CLIP)", BLACK, 54)
    rect(s, LEFT, 4.4, WIDTH, 1.2, LIGHT)
    text(
        s,
        LEFT + 0.3,
        4.5,
        WIDTH - 0.6,
        1.0,
        "But: photos are copyrighted, so the app cannot use them.",
        size=22,
        bold=True,
        color=MID_GREY,
        anchor=MSO_ANCHOR.MIDDLE,
    )
    say(
        s,
        "Of all the extra ideas, photos helped most. An image model, CLIP, looks at the "
        "listing photos and recognises for example whether a kitchen looks modern or dated. "
        "That is the condition of the flat, which our table does not contain. On the test "
        "set the error drops by another 11 francs even on top of the text model. Without "
        "text it is 29 francs. But the photos belong to the portals and the landlords, so "
        "we only use them in research, not in the app.",
        "Test set: S0 + photos 318.8 → 289.6 (−29.2, CI 21.5–36.8); text + photos 281.3 → "
        "269.8 (−11.5, CI 6.4–16.5). Purchase prices: −28.9k. The gain also holds on test "
        "flats with no photo shared with any training flat, so it is not a duplicate effect.",
    )
