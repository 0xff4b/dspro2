"""Closing slides: answers to the research questions, lessons, thanks, backup."""

from deck import Deck
from deck_kit import (
    ASSETS,
    BLACK,
    CREAM,
    GREEN,
    INK,
    LINE_GREY,
    MINT,
    NEUTRAL,
    RED,
    ROSE,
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
    s = deck.content("Answers to the Research Questions", "Frozen test set: 4,305 apartments")
    rows = [
        (
            "RQ1 · Text",
            "Supported",
            MINT,
            "Keywords + TF-IDF: −34.6 CHF (−11.9 %); embeddings add nothing",
        ),
        (
            "RQ2 · Spatial",
            "Not supported",
            ROSE,
            "LightGBM-TE better by CHF 8.1; GPBoost only for unseen municipalities (−25.7)",
        ),
        (
            "RQ3 · Intervals",
            "Partly",
            CREAM,
            "79.9 % coverage, 10 of 12 cells; wider than a "
            "constant band but fair to expensive flats",
        ),
        (
            "RQ4 · QoLI",
            "Partly",
            CREAM,
            "2 of 4 validity checks; median rank ρ 0.949, worst 5 % 0.719",
        ),
        ("RQ5 · Usability", "Open", NEUTRAL, "User study not done yet"),
    ]
    for i, (rq, verdict, style, detail) in enumerate(rows):
        y = 1.4 + i * 0.78
        box(s, 0.86, y, 2.3, 0.64, rq, style=INK, size=13, bold=True)
        box(s, 3.3, y, 2.0, 0.64, verdict, style=style, size=13, bold=True)
        text(s, 5.5, y, 6.9, 0.64, detail, size=13, anchor=MSO_ANCHOR.MIDDLE)
    cards = [
        ("CHF 398", "naive rule of thumb"),
        ("CHF 304", "DSPRO1 recipe"),
        ("CHF 291", "LightGBM-TE (S0)"),
        ("CHF 256", "with listing text"),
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
    text(s, 0.86, 1.35, 5.6, 0.35, "What we learned", size=15, bold=True, color=GREEN)
    bullets(
        s,
        0.86,
        1.85,
        5.6,
        4.4,
        [
            "Honest validation first: DSPRO1 was CHF 29.5 too optimistic",
            "Simple beats fancy: TF-IDF > embeddings, LightGBM > GPBoost > neural net",
            "New information beats more rows: photos yes, pooling no",
            "Report what fails: four RQ2/RQ3 hypotheses were rejected",
            "Notebook = audit trail; logic lives in the rentml package (≈ 300 tests)",
        ],
        size=13,
        marker="✓",
        marker_color=GREEN,
        spacing=9,
    )
    text(s, 6.9, 1.35, 5.5, 0.35, "Limits and next steps", size=15, bold=True, color=RED)
    bullets(
        s,
        6.9,
        1.85,
        5.5,
        4.4,
        [
            "Text leak: 1.83 % of descriptions still hold a number near the rent",
            "One collection (Oct–Nov 2026): test drift on a later scrape",
            "Two Italian-speaking cells below 80 % coverage",
            "Photo model not served (copyright of listing photos)",
            "Public deployment and user study (RQ5); report due 31.12.",
        ],
        size=13,
        marker="▬",
        marker_color=RED,
        spacing=9,
    )
    notes(s, "Left what we would do again, right what is still open before the report.")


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
