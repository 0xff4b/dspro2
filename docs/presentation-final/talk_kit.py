"""Building blocks for the simple talk slides: one message, one visual, the rest is said.

A talk slide has a small section label, a headline that states the result, one visual (a
notebook plot or a native chart) and at most three big numbers. Everything else goes into the
speaker notes, written as the script to say.
"""

from pathlib import Path

from deck import Deck
from deck_kit import (
    BLACK,
    FIG,
    GREY,
    LINE_GREY,
    MID_GREY,
    REPO,
    fit_size,
    notes,
    picture,
    rect,
    text,
)
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.slide import Slide

LEFT, RIGHT = 0.86, 12.47
WIDTH = RIGHT - LEFT
TOP = 1.75  # where the visual starts, below the headline
BOTTOM = 6.45  # where the visual ends, above the source line

# Report figures: same plots as in the notebooks, exported cleanly for the final report.
REPORT_FIG = REPO / "docs/project-report/figures"
COMPARIS_FIG = FIG / "comparis"

BLUE = RGBColor(0x1F, 0x6F, 0xB4)
PALE = RGBColor(0xC9, 0xDD, 0xF0)


def statement(deck: Deck, label: str, headline: str, source: str = "") -> Slide:
    """White slide with a section label and a headline that states the result.

    Args:
        deck: The deck to add the slide to.
        label: Section label above the headline, e.g. "RENT MODEL".
        headline: The message of the slide as a short sentence.
        source: Notebook and section the numbers come from, shown small at the bottom.

    Returns:
        The new slide.
    """
    slide = deck.add()
    text(slide, LEFT, 0.38, WIDTH, 0.3, label.upper(), size=12, bold=True, color=MID_GREY)
    text(slide, LEFT, 0.68, WIDTH, 0.95, headline, size=28, bold=True)
    if source:
        text(slide, LEFT, 6.55, WIDTH, 0.25, f"Source: {source}", size=9, color=MID_GREY)
    deck.footer(slide)
    return slide


def say(slide: Slide, script: str, details: str = "") -> None:
    """Speaker notes: the script to say, then details for questions.

    Args:
        slide: The slide.
        script: What to say, in full sentences.
        details: Extra facts for questions; optional.
    """
    body = f"SAY:\n{script}"
    if details:
        body += f"\n\nIF ASKED:\n{details}"
    notes(slide, body)


def big_number(
    slide: Slide,
    x: float,
    y: float,
    w: float,
    value: str,
    label: str,
    color: RGBColor = BLACK,
    size: float = 40,
) -> None:
    """A large number with a short label below it."""
    text(slide, x, y, w, 0.85, value, size=size, bold=True, color=color, anchor=MSO_ANCHOR.BOTTOM)
    text(slide, x, y + 0.88, w, 0.7, label, size=16, color=GREY)


def hbars(
    slide: Slide,
    rows: list[tuple[str, float, RGBColor]],
    y: float = TOP,
    label_w: float = 3.6,
    row_h: float = 0.72,
    fmt: str = "{:,.0f}",
    max_value: float | None = None,
    x: float = LEFT,
    w: float = WIDTH,
    size: float = 18,
) -> None:
    """Horizontal bars with the label left and the value right of the bar.

    Args:
        slide: The slide.
        rows: (label, value, colour) per bar, top to bottom.
        y: Top of the first bar row.
        label_w: Width of the label column.
        row_h: Height per row (bar plus gap).
        fmt: Format of the value label.
        max_value: Value of a full-width bar; defaults to the largest value.
        x: Left edge of the label column.
        w: Total width of labels, bars and values.
        size: Font size of labels and values.
    """
    top = max_value or max(v for _, v, _ in rows)
    bar_x = x + label_w + 0.2
    bar_w = w - label_w - 1.6
    for i, (label, value, color) in enumerate(rows):
        ry = y + i * row_h
        text(
            slide,
            x,
            ry,
            label_w,
            row_h * 0.8,
            label,
            size=size,
            align=PP_ALIGN.RIGHT,
            anchor=MSO_ANCHOR.MIDDLE,
        )
        length = max(bar_w * value / top, 0.04)
        rect(slide, bar_x, ry + row_h * 0.12, length, row_h * 0.56, color)
        text(
            slide,
            bar_x + length + 0.12,
            ry,
            1.4,
            row_h * 0.8,
            fmt.format(value),
            size=size,
            bold=True,
            anchor=MSO_ANCHOR.MIDDLE,
        )


def chip(
    slide: Slide, x: float, y: float, w: float, label: str, fill: RGBColor, ink: RGBColor
) -> None:
    """A small coloured label, e.g. a verdict."""
    rect(slide, x, y, w, 0.5, fill)
    text(
        slide,
        x,
        y,
        w,
        0.5,
        label,
        size=16,
        bold=True,
        color=ink,
        align=PP_ALIGN.CENTER,
        anchor=MSO_ANCHOR.MIDDLE,
    )


def divider_line(slide: Slide, y: float) -> None:
    """Thin grey line across the content area."""
    rect(slide, LEFT, y, WIDTH, 0.015, LINE_GREY)


def figure(
    slide: Slide,
    path: Path,
    x: float = LEFT,
    y: float = TOP,
    w: float = WIDTH,
    h: float = BOTTOM - TOP,
) -> tuple[float, float]:
    """A report figure, as large as fits and centred in the given area.

    Returns:
        Width and bottom edge of the placed figure.
    """
    pw, ph = fit_size(path, w, h)
    picture(slide, path, x + (w - pw) / 2, y, pw, ph)
    return pw, y + ph
