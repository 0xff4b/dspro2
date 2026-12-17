"""Data model of the story deck: one slide carries one message, its visual and its script."""

from dataclasses import dataclass
from enum import StrEnum


class Kind(StrEnum):
    """Slide layouts of the story deck."""

    TITLE = "title"
    SECTION = "section"
    CONTENT = "content"
    END = "end"


@dataclass(frozen=True)
class Visual:
    """What the visual area of a slide shows.

    Attributes:
        note: What the final visual should show; printed into placeholders and the notes.
        image: Repo-relative path of an existing figure to embed; None draws a placeholder.
        crop: Fractions (left, top, right, bottom) of the image to keep.
        bars: Label/value pairs for a native bar chart, drawn top to bottom.
        split: Label/count pairs for a proportional bar built from shapes.
    """

    note: str
    image: str | None = None
    crop: tuple[float, float, float, float] | None = None
    bars: tuple[tuple[str, float], ...] = ()
    split: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class Stat:
    """A big number with a short label underneath."""

    value: str
    label: str


@dataclass(frozen=True)
class Slide:
    """One slide of the talk with its speaker script.

    Attributes:
        kind: Layout of the slide.
        title: Headline; on content slides a full sentence that states the message.
        kicker: Small label above the title (section and topic) or the section number.
        lines: Short text lines on the slide.
        stats: Big numbers.
        rows: A table; the first row is the header.
        visual: Image, chart or placeholder.
        speaker: Who speaks on this slide.
        seconds: Planned speaking time.
        say: What to say (goes into the speaker notes).
        if_asked: Details for questions (speaker notes only).
        backup: True for slides after the end of the talk.
    """

    kind: Kind
    title: str
    kicker: str = ""
    lines: tuple[str, ...] = ()
    stats: tuple[Stat, ...] = ()
    rows: tuple[tuple[str, ...], ...] = ()
    visual: Visual | None = None
    speaker: str = ""
    seconds: int = 0
    say: str = ""
    if_asked: str = ""
    backup: bool = False
