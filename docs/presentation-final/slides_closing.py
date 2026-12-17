"""Closing slides: answers to the research questions, lessons, thanks, backup."""

from deck import Deck
from deck_kit import (
    ASSETS,
    BLACK,
    CREAM,
    HSLU_BLUE,
    ICE,
    INK,
    LILAC,
    LINE_GREY,
    NEUTRAL,
    VIOLET,
    WHITE,
    box,
    bullets,
    notes,
    picture,
    rect,
    text,
)
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN


def answers(deck: Deck) -> None:
    """Answers to the research questions."""
    s = deck.content("Answers to the Research Questions", "Frozen test set: 4,267 apartments")
    rows = [
        (
            "RQ1 · Text",
            "Supported",
            ICE,
            "Text lowers the error by CHF 35 (−12 %)",
        ),
        (
            "RQ2 · Spatial",
            "Not supported",
            LILAC,
            "GPBoost is not better than LightGBM",
        ),
        (
            "RQ3 · Intervals",
            "Partly",
            CREAM,
            "80 % holds in 9 of 12 groups; not narrower",
        ),
        (
            "RQ4 · QoLI",
            "Partly",
            CREAM,
            "Stable on average; 2 of 4 validity checks",
        ),
        ("RQ5 · Usability", "Open", NEUTRAL, "User study not done yet"),
    ]
    for i, (rq, verdict, style, detail) in enumerate(rows):
        y = 1.4 + i * 0.78
        box(s, 0.86, y, 2.3, 0.64, rq, style=INK, size=13, bold=True)
        box(s, 3.3, y, 2.0, 0.64, verdict, style=style, size=13, bold=True)
        text(s, 5.5, y, 6.9, 0.64, detail, size=17, anchor=MSO_ANCHOR.MIDDLE)
    cards = [
        ("CHF 392", "naive rule of thumb"),
        ("CHF 304", "DSPRO1 recipe"),
        ("CHF 287", "LightGBM-TE (S0)"),
        ("CHF 257", "with listing text"),
    ]
    for i, (value, label) in enumerate(cards):
        style = INK if i == 3 else NEUTRAL
        box(
            s,
            0.86 + i * 2.93,
            5.45,
            2.75,
            1.0,
            [[(value, {"bold": True, "size": 20})], label],
            style=style,
            size=12,
        )
    notes(
        s,
        "Text is the clear winner. The spatial model did not win where we expected it. "
        "The intervals keep 80 % overall and are fairer than a constant band, but not "
        "narrower. The index is partly valid. Bottom row: test MAE from the rule of thumb "
        "to the served text model.",
    )


def lessons(deck: Deck) -> None:
    """Lessons learned, limitations and next steps."""
    s = deck.content("Lessons, Limits and Next Steps")
    text(s, 0.86, 1.35, 5.6, 0.35, "What we learned", size=15, bold=True, color=HSLU_BLUE)
    bullets(
        s,
        0.86,
        1.85,
        5.6,
        4.4,
        [
            "Honest validation first",
            "Simple beats fancy",
            "New information beats more rows",
            "Report what fails, too",
        ],
        size=18,
        marker="✓",
        marker_color=HSLU_BLUE,
        spacing=16,
    )
    text(s, 6.9, 1.35, 5.5, 0.35, "Limits and next steps", size=15, bold=True, color=VIOLET)
    bullets(
        s,
        6.9,
        1.85,
        5.5,
        4.4,
        [
            "Only one month of data",
            "Expensive flats are hard",
            "Photos not usable in the app (copyright)",
            "User study and deployment still open",
        ],
        size=18,
        marker="▬",
        marker_color=VIOLET,
        spacing=16,
    )
    notes(
        s,
        "Left what we would do again, right what is still open. Learned: DSPRO1 was "
        "CHF 29.5 too optimistic; TF-IDF beat embeddings and LightGBM beat GPBoost and the "
        "neural net; photos helped, pooling did not; four RQ2/RQ3 hypotheses were rejected; "
        "the logic lives in the rentml package with about 300 tests. Limits: 1.83 % of "
        "descriptions still hold a number near the rent; one collection Oct-Nov 2026; two "
        "Italian-speaking cells below 80 % coverage; report due 31.12.",
    )


def thanks(deck: Deck) -> None:
    """Closing slide and logo slide."""
    s = deck.add()
    rect(s, 0, 0, 13.333, 7.5, BLACK)
    text(
        s,
        1.842,
        1.427,
        9.646,
        1.2,
        ["THANK YOU FOR YOUR", "ATTENTION."],
        size=26,
        bold=True,
        color=WHITE,
        anchor=MSO_ANCHOR.BOTTOM,
    )
    text(
        s,
        1.842,
        2.874,
        9.646,
        0.6,
        "We are happy to answer your questions. Backup slides with more notebook steps follow.",
        size=13,
        color=WHITE,
    )
    picture(s, ASSETS / "logo_white_t.png", 1.80, 4.55, h=0.33)
    text(
        s,
        1.842,
        5.106,
        9.646,
        1.44,
        [
            [("DSPRO2 Project", {"bold": True})],
            "",
            [("Team:", {"bold": True})],
            "•  Elias Martinelli",
            "•  Timo Schlumpf",
            [("Supervisor:", {"bold": True})],
            "•  Dr. Elena Nazarenko",
        ],
        size=9,
        color=WHITE,
    )


def logo(deck: Deck) -> None:
    """Final black slide with the HSLU logo."""
    s = deck.add()
    rect(s, 0, 0, 13.333, 7.5, BLACK)
    picture(s, ASSETS / "logo_white_t.png", 3.197, 2.95, w=6.94)


def backup_divider(deck: Deck) -> None:
    """Divider before the backup slides."""
    s = deck.add()
    rect(s, 0, 0, 12.672, 7.5, BLACK)
    text(s, 2.0, 2.9, 8.35, 1.0, "BACKUP", size=30, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    text(
        s,
        2.0,
        3.9,
        8.35,
        0.6,
        "More notebook steps for questions",
        size=14,
        color=LINE_GREY,
        align=PP_ALIGN.CENTER,
    )
    deck.footer(s, dark=True)
