"""Build the story version of the DSPRO2 final talk: plain slides, script in the speaker notes.

One slide carries one message (the title is a full sentence) and one visual. Existing figures
are embedded where they fit; everything else is a grey placeholder that says what to show.
The design is deliberately plain so it can be restyled by hand. The same content is written
to TALK_SCRIPT.md for rehearsing.

Run from the repository root:
    uv run --with python-pptx python docs/presentation-final/build_story_deck.py
"""

import io
import logging
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.slide import Slide as PptxSlide
from pptx.util import Emu, Inches, Pt
from story_markdown import write_markdown
from story_model import Kind, Slide, Stat, Visual
from story_part1 import OPENING, PRICE
from story_part2 import BACKUP, DEMO, PLACE, RANGE, WRAP_UP

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT_PPTX = HERE / "DSPRO2_PresentationFinal_Team6_RentLens_Story.pptx"
OUT_MD = HERE / "TALK_SCRIPT.md"
FOOTER = "RentLens · DSPRO2 final presentation · Team 6"

INK = RGBColor(0x19, 0x19, 0x19)
MUTED = RGBColor(0x66, 0x66, 0x66)
ACCENT = RGBColor(0x25, 0x7D, 0xE0)
BAR = RGBColor(0xB5, 0xB5, 0xB5)
PANEL = RGBColor(0xF2, 0xF2, 0xF2)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BLACK = RGBColor(0x00, 0x00, 0x00)

SLIDE_W, SLIDE_H = Inches(13.333), Inches(7.5)
MARGIN = Inches(0.6)
BODY_Y, BODY_H = Inches(2.1), Inches(4.7)
LEFT_W = Inches(5.3)
RIGHT_X = Inches(6.3)
RIGHT_W = SLIDE_W - RIGHT_X - MARGIN
FULL_W = SLIDE_W - 2 * MARGIN


def talk_slides() -> tuple[Slide, ...]:
    """Return all slides in talk order, backup last.

    Returns:
        The slides of the talk followed by the backup slides.
    """
    return (*OPENING, *PRICE, *RANGE, *PLACE, DEMO, *WRAP_UP, *BACKUP)


def _text(
    s: PptxSlide,
    box: tuple[int, int, int, int],
    paragraphs: list[str],
    size: int,
    *,
    bold: bool = False,
    color: RGBColor = INK,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    space_after: int = 6,
) -> None:
    x, y, w, h = box
    tf = s.shapes.add_textbox(x, y, w, h).text_frame
    tf.word_wrap = True
    for i, line in enumerate(paragraphs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.alignment = align
        p.space_after = Pt(space_after)
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = color


def _background(s: PptxSlide, color: RGBColor) -> None:
    fill = s.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _footer(s: PptxSlide, number: int, backup: bool) -> None:
    label = "Backup" if backup else FOOTER
    _text(s, (MARGIN, Inches(7.0), Inches(9), Inches(0.35)), [label], 9, color=MUTED)
    box = (SLIDE_W - MARGIN - Inches(1), Inches(7.0), Inches(1), Inches(0.35))
    _text(s, box, [str(number)], 9, color=MUTED, align=PP_ALIGN.RIGHT)


def _notes(s: PptxSlide, sl: Slide) -> None:
    parts = [f"SPEAKER: {sl.speaker or '–'} · about {sl.seconds} s"]
    if sl.visual is not None:
        parts.append(f"VISUAL: {sl.visual.note}")
    if sl.say:
        parts.append(f"SAY:\n{sl.say}")
    if sl.if_asked:
        parts.append(f"IF ASKED:\n{sl.if_asked}")
    s.notes_slide.notes_text_frame.text = "\n\n".join(parts)


def _placeholder(s: PptxSlide, box: tuple[int, int, int, int], note: str) -> None:
    shape = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, *box)
    shape.fill.solid()
    shape.fill.fore_color.rgb = PANEL
    shape.line.color.rgb = BAR
    shape.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, line in enumerate(["PLACEHOLDER", note]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.alignment = PP_ALIGN.CENTER
        p.font.size = Pt(12 if i else 11)
        p.font.bold = i == 0
        p.font.color.rgb = MUTED


def _picture(s: PptxSlide, box: tuple[int, int, int, int], visual: Visual) -> None:
    path = REPO / str(visual.image)
    if not path.exists():
        logger.warning("Missing figure %s, drawing a placeholder", path)
        _placeholder(s, box, f"{visual.note} (missing file: {visual.image})")
        return
    with Image.open(path) as im:
        img = im.convert("RGB")
    if visual.crop:
        left, top, right, bottom = visual.crop
        w, h = img.size
        img = img.crop((int(left * w), int(top * h), int(right * w), int(bottom * h)))
    x, y, bw, bh = box
    scale = min(bw / img.width, bh / img.height)
    w, h = int(img.width * scale), int(img.height * scale)
    stream = io.BytesIO()
    img.save(stream, format="PNG")
    stream.seek(0)
    s.shapes.add_picture(stream, x + (bw - w) // 2, y + (bh - h) // 2, Emu(w), Emu(h))


def _bars(
    s: PptxSlide, box: tuple[int, int, int, int], bars: tuple[tuple[str, float], ...]
) -> None:
    data = CategoryChartData()
    ordered = list(reversed(bars))  # horizontal bar charts draw the first category at the bottom
    data.categories = [label for label, _ in ordered]
    data.add_series("Average error (CHF per month)", [value for _, value in ordered])
    chart = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, *box, data).chart
    chart.has_legend = False
    chart.font.size = Pt(14)
    chart.font.color.rgb = INK
    chart.value_axis.visible = False
    chart.value_axis.has_major_gridlines = False
    chart.value_axis.minimum_scale = 0
    chart.category_axis.format.line.fill.background()
    plot = chart.plots[0]
    plot.gap_width = 45
    plot.has_data_labels = True
    labels = plot.data_labels
    labels.number_format = '"CHF "#,##0'
    labels.number_format_is_linked = False
    labels.position = XL_LABEL_POSITION.OUTSIDE_END
    labels.font.size = Pt(16)
    labels.font.bold = True
    series = plot.series[0]
    series.format.fill.solid()
    series.format.fill.fore_color.rgb = BAR
    highlight = series.points[0].format.fill  # the last bar of the list: our model
    highlight.solid()
    highlight.fore_color.rgb = ACCENT


def _split(
    s: PptxSlide, box: tuple[int, int, int, int], parts: tuple[tuple[str, int], ...]
) -> None:
    x, y, w, _ = box
    total = sum(count for _, count in parts)
    colours = [BAR, PANEL, ACCENT]
    gap = Inches(0.04)
    for i, (label, count) in enumerate(parts):
        width = int(w * count / total) - gap
        shape = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y + Inches(1.2), width, Inches(1.3))
        shape.fill.solid()
        shape.fill.fore_color.rgb = colours[i % len(colours)]
        shape.line.fill.background()
        tf = shape.text_frame
        tf.word_wrap = True
        tf.text = label.replace(" ", "\n", 1)
        for p in tf.paragraphs:
            p.alignment = PP_ALIGN.CENTER
            p.font.size = Pt(14)
            p.font.bold = True
            p.font.color.rgb = WHITE if colours[i % len(colours)] == ACCENT else INK
        x += width + gap


def _visual(s: PptxSlide, box: tuple[int, int, int, int], visual: Visual) -> None:
    if visual.image:
        _picture(s, box, visual)
    elif visual.bars:
        _bars(s, box, visual.bars)
    elif visual.split:
        _split(s, box, visual.split)
    else:
        _placeholder(s, box, visual.note)


def _stats(s: PptxSlide, stats: tuple[Stat, ...], box: tuple[int, int, int, int]) -> int:
    """Draw big numbers stacked (narrow box) or side by side (wide box); return height used."""
    x, y, w, _ = box
    side_by_side = w > Inches(8)
    step_w = w // len(stats) if side_by_side else w
    for i, st in enumerate(stats):
        sx = x + i * step_w if side_by_side else x
        sy = y if side_by_side else y + i * Inches(1.05)
        _text(s, (sx, sy, step_w - Inches(0.2), Inches(0.6)), [st.value], 28, bold=True)
        label_h = Inches(0.8) if side_by_side else Inches(0.5)
        label_box = (sx, sy + Inches(0.55), step_w - Inches(0.2), label_h)
        _text(s, label_box, [st.label], 13, color=MUTED)
    return Inches(1.4) if side_by_side else len(stats) * Inches(1.05)


def _table(s: PptxSlide, rows: tuple[tuple[str, ...], ...], box: tuple[int, int, int, int]) -> int:
    x, y, w, _ = box
    row_h = Inches(0.5)
    table = s.shapes.add_table(len(rows), len(rows[0]), x, y, w, row_h * len(rows)).table
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.text = value
            p = cell.text_frame.paragraphs[0]
            p.font.size = Pt(15)
            p.font.bold = r == 0 or c == 0
            p.font.color.rgb = WHITE if r == 0 else INK
            cell.fill.solid()
            cell.fill.fore_color.rgb = INK if r == 0 else (PANEL if r % 2 else WHITE)
    return row_h * len(rows) + Inches(0.3)


def _header(s: PptxSlide, sl: Slide) -> None:
    _text(s, (MARGIN, Inches(0.35), FULL_W, Inches(0.4)), [sl.kicker.upper()], 11, color=ACCENT)
    _text(s, (MARGIN, Inches(0.7), FULL_W, Inches(1.3)), [sl.title], 28, bold=True)


def _content(s: PptxSlide, sl: Slide) -> None:
    _header(s, sl)
    has_text = bool(sl.stats or sl.lines or sl.rows)
    if sl.visual is not None and not has_text:
        _visual(s, (MARGIN, BODY_Y, FULL_W, BODY_H), sl.visual)
        return
    if sl.visual is not None:
        _visual(s, (RIGHT_X, BODY_Y, RIGHT_W, BODY_H), sl.visual)
        y = BODY_Y + _stats(s, sl.stats, (MARGIN, BODY_Y, LEFT_W, BODY_H)) if sl.stats else BODY_Y
        _text(s, (MARGIN, y + Inches(0.1), LEFT_W, Inches(2.5)), list(sl.lines), 17)
        return
    y = BODY_Y
    if sl.rows:
        y += _table(s, sl.rows, (MARGIN, y, FULL_W, BODY_H))
    if sl.stats:
        y += _stats(s, sl.stats, (MARGIN, y, FULL_W, BODY_H))
    _text(s, (MARGIN, y, FULL_W, Inches(1.5)), list(sl.lines), 17)


def _section(s: PptxSlide, sl: Slide) -> None:
    _background(s, BLACK)
    _text(s, (MARGIN, Inches(2.2), FULL_W, Inches(1.2)), [sl.kicker], 60, bold=True, color=WHITE)
    _text(
        s, (MARGIN, Inches(3.4), FULL_W, Inches(1)), [sl.title.upper()], 40, bold=True, color=WHITE
    )
    _text(s, (MARGIN, Inches(4.4), FULL_W, Inches(0.8)), list(sl.lines), 22, color=BAR)


def _title(s: PptxSlide, sl: Slide) -> None:
    _text(s, (MARGIN, Inches(0.6), Inches(6.2), Inches(0.4)), [sl.kicker.upper()], 12, color=ACCENT)
    _text(s, (MARGIN, Inches(1.4), Inches(6.2), Inches(2.4)), [sl.title], 44, bold=True)
    _text(
        s,
        (MARGIN, Inches(4.2), Inches(6.2), Inches(2)),
        list(sl.lines),
        18,
        color=MUTED,
        space_after=14,
    )
    if sl.visual is not None:
        _visual(s, (Inches(7.2), Inches(0.6), Inches(5.5), Inches(6.2)), sl.visual)


def _end(s: PptxSlide, sl: Slide) -> None:
    _background(s, BLACK)
    _text(
        s,
        (MARGIN, Inches(2.6), FULL_W, Inches(1.2)),
        [sl.title.upper()],
        44,
        bold=True,
        color=WHITE,
    )
    _text(s, (MARGIN, Inches(3.8), FULL_W, Inches(0.8)), list(sl.lines), 22, color=BAR)


def build_pptx(slides: tuple[Slide, ...], out: Path) -> None:
    """Render the slides into a PowerPoint file with the script in the speaker notes.

    Args:
        slides: Slides in talk order.
        out: Path of the .pptx file to write.
    """
    prs = Presentation()
    prs.slide_width, prs.slide_height = SLIDE_W, SLIDE_H
    blank = prs.slide_layouts[6]
    for number, sl in enumerate(slides, 1):
        s = prs.slides.add_slide(blank)
        match sl.kind:
            case Kind.TITLE:
                _title(s, sl)
            case Kind.SECTION:
                _section(s, sl)
            case Kind.END:
                _end(s, sl)
            case Kind.CONTENT:
                _content(s, sl)
                _footer(s, number, sl.backup)
        _notes(s, sl)
    prs.save(out)


def main() -> None:
    """Build the story deck and the rehearsal script."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    slides = talk_slides()
    build_pptx(slides, OUT_PPTX)
    write_markdown(slides, OUT_MD)
    logger.info("Wrote %s and %s (%d slides)", OUT_PPTX.name, OUT_MD.name, len(slides))


if __name__ == "__main__":
    main()
