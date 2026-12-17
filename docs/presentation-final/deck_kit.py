"""Layout kit for the DSPRO2 final deck, in the HSLU style of the mid-term deck.

The primitives are taken over from `docs/presentation-mid-term/build_deck.py`; new is the
notebook step slide: a notebook screenshot with numbered marks on one side and the matching
numbered explanation on the other.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.slide import Slide
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ASSETS = REPO / "docs/presentation-mid-term/assets"
NB_SHOTS = HERE / "assets/nb"
APP_SHOTS = REPO / "docs/project-report/screenshots"
FIG = REPO / "docs/fig"

FONT = "Tahoma"
MONO = "Consolas"

BLACK = RGBColor(0, 0, 0)
WHITE = RGBColor(255, 255, 255)
GREY = RGBColor(0x59, 0x59, 0x59)
MID_GREY = RGBColor(0x80, 0x80, 0x80)
LINE_GREY = RGBColor(0xBF, 0xBF, 0xBF)
LIGHT = RGBColor(0xF2, 0xF2, 0xF2)
HSLU_BLUE = RGBColor(0x00, 0x77, 0xC8)
YELLOW = RGBColor(0xF2, 0xB3, 0x00)
VIOLET = RGBColor(0x6B, 0x3F, 0xA0)
JUPYTER = YELLOW  # notebook marker in the project accent
# Box palette (fill, border, text): blue, violet and yellow only, as in the figures
Style = tuple[RGBColor, RGBColor, RGBColor]
LAVENDER: Style = (
    RGBColor(0xEE, 0xEF, 0xFE),
    RGBColor(0x8C, 0x8F, 0xE8),
    RGBColor(0x2B, 0x2D, 0x7A),
)
ICE: Style = (RGBColor(0xDC, 0xEB, 0xF8), RGBColor(0x00, 0x77, 0xC8), RGBColor(0x15, 0x36, 0x52))
CREAM: Style = (RGBColor(0xFF, 0xF6, 0xD8), RGBColor(0xF2, 0xB3, 0x00), RGBColor(0x6B, 0x4D, 0x00))
LILAC: Style = (RGBColor(0xEE, 0xE8, 0xF6), VIOLET, VIOLET)
NEUTRAL: Style = (LIGHT, LINE_GREY, RGBColor(0x40, 0x40, 0x40))
INK: Style = (BLACK, BLACK, WHITE)
NOTE: Style = (RGBColor(0xFF, 0xF6, 0xD8), YELLOW, RGBColor(0x40, 0x40, 0x40))

# A paragraph is a str or a list of runs; a run is a str or (str, format dict).
Run = str | tuple[str, dict]
Lines = str | list[str | list[Run]]


@dataclass(frozen=True)
class NbStep:
    """One notebook step slide.

    Attributes:
        shot: File stem of the screenshot in `assets/nb`.
        notebook: Notebook file name shown in the tab bar.
        where: Section of the notebook, shown right in the tab bar.
        title: Slide title.
        subtitle: One-line question the slide answers.
        steps: (head, body) pairs; with `marked`, step k explains red badge k.
        takeaway: The one sentence to remember.
        notes: Speaker notes.
        crumb: Position in the talk, e.g. "DATA · 3 / 8".
        marked: How many leading steps refer to numbered marks in the screenshot (red
            badges); None means all. The other steps get outlined badges.
    """

    shot: str
    notebook: str
    where: str
    title: str
    subtitle: str
    steps: tuple[tuple[str, str], ...]
    takeaway: str
    notes: str
    crumb: str = ""
    marked: int | None = None

    def is_marked(self, k: int) -> bool:
        """Whether step k (0-based) has a red badge in the screenshot."""
        return self.marked is None or k < self.marked


def _glue(content: str) -> str:
    # keep numbers glued to their units so they never wrap apart
    glued = re.sub(r"(\d) (\d{3})\b", "\\1\u00a0\\2", content)
    glued = re.sub(r"\bCHF (\d)", "CHF\u00a0\\1", glued)
    return glued.replace(" %", "\u00a0%")


def fill_paragraphs(
    tf,
    lines: Lines,
    size: float,
    bold: bool,
    color: RGBColor,
    align,
    italic: bool = False,
    spacing: float = 0,
) -> None:
    """Write `lines` into a text frame, one paragraph per entry."""
    if isinstance(lines, str):
        lines = [lines]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if spacing:
            p.space_after = Pt(spacing)
        for run in line if isinstance(line, list) else [line]:
            content, fmt = (run, {}) if isinstance(run, str) else run
            r = p.add_run()
            r.text = _glue(content)
            f = r.font
            f.name = fmt.get("font", FONT)
            f.size = Pt(fmt.get("size", size))
            f.bold = fmt.get("bold", bold)
            f.italic = fmt.get("italic", italic)
            f.color.rgb = fmt.get("color", color)


def text(
    slide: Slide,
    x: float,
    y: float,
    w: float,
    h: float,
    lines: Lines,
    size: float = 14,
    bold: bool = False,
    color: RGBColor = BLACK,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.TOP,
    italic: bool = False,
    spacing: float = 0,
):
    """Add a borderless text box without inner margins."""
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, Emu(0))
    fill_paragraphs(tf, lines, size, bold, color, align, italic, spacing)
    return shape


def box(
    slide: Slide,
    x: float,
    y: float,
    w: float,
    h: float,
    lines: Lines,
    style: Style = NEUTRAL,
    size: float = 13,
    bold: bool = False,
    align=PP_ALIGN.CENTER,
    anchor=MSO_ANCHOR.MIDDLE,
    border: float = 1.5,
    rounded: bool = True,
    margin: float = 0.12,
    dashed: bool = False,
):
    """Add a (rounded) box with text in one of the palette styles."""
    fill, line_color, ink = style
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        shape.adjustments[0] = min(0.12, 0.08 / max(h, 0.1) * 1.5)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = line_color
    shape.line.width = Pt(border)
    if dashed:
        shape.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    shape.shadow.inherit = False
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(0.05)
    fill_paragraphs(tf, lines, size, bold, ink, align)
    return shape


def rect(
    slide: Slide,
    x: float,
    y: float,
    w: float,
    h: float,
    color: RGBColor,
    line_color: RGBColor | None = None,
):
    """Add a plain rectangle, optionally with a thin border."""
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    if line_color is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line_color
        shape.line.width = Pt(1)
    shape.shadow.inherit = False
    return shape


def badge(
    slide: Slide, x: float, y: float, d: float, label: str, filled: bool = True, size: float = 12
):
    """Numbered circle; red and filled like the marks inside the screenshots."""
    shape = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    shape.fill.solid()
    shape.fill.fore_color.rgb = VIOLET if filled else WHITE
    shape.line.color.rgb = VIOLET if filled else BLACK
    shape.line.width = Pt(1.5)
    shape.shadow.inherit = False
    tf = shape.text_frame
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, Emu(0))
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    fill_paragraphs(tf, label, size, True, WHITE if filled else BLACK, PP_ALIGN.CENTER)
    return shape


def arrow(
    slide: Slide,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: RGBColor = BLACK,
    width: float = 1.75,
):
    """Straight connector with an arrow head at the end."""
    conn = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    conn.line.color.rgb = color
    conn.line.width = Pt(width)
    ln = conn.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    return conn


def line(
    slide: Slide,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: RGBColor = BLACK,
    width: float = 3.0,
):
    """Straight line without arrow heads."""
    conn = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    conn.line.color.rgb = color
    conn.line.width = Pt(width)
    return conn


def picture(
    slide: Slide, path: Path, x: float, y: float, w: float | None = None, h: float | None = None
):
    """Add a picture; give w or h (or both) in inches."""
    return slide.shapes.add_picture(
        str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None
    )


def fit_size(path: Path, w: float, h: float) -> tuple[float, float]:
    """Largest (width, height) in inches that fits into w x h with the image's aspect."""
    px_w, px_h = Image.open(path).size
    scale = min(w / px_w, h / px_h)
    return px_w * scale, px_h * scale


def fit_picture(
    slide: Slide, path: Path, x: float, y: float, w: float, h: float, border: bool = False
):
    """Place a picture centred inside the box (x, y, w, h), keeping its aspect ratio."""
    pw, ph = fit_size(path, w, h)
    pic = picture(slide, path, x + (w - pw) / 2, y + (h - ph) / 2, pw, ph)
    if border:
        pic.line.color.rgb = LINE_GREY
        pic.line.width = Pt(1)
    return pic


def bullets(
    slide: Slide,
    x: float,
    y: float,
    w: float,
    h: float,
    items: list,
    size: float = 14,
    marker: str = "•",
    marker_color: RGBColor = YELLOW,
    spacing: float = 8,
):
    """Bullet list; each item is a str or a list of runs."""
    lines = [
        [
            (f"{marker}  ", {"color": marker_color, "bold": True}),
            *(item if isinstance(item, list) else [item]),
        ]
        for item in items
    ]
    return text(slide, x, y, w, h, lines, size=size, spacing=spacing)


def notes(slide: Slide, body: str) -> None:
    """Set the speaker notes."""
    slide.notes_slide.notes_text_frame.text = body
