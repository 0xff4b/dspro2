"""Deck class and the notebook step slide layouts of the DSPRO2 final deck."""

from pathlib import Path

from deck_kit import (
    ASSETS,
    BLACK,
    GREY,
    INK,
    JUPYTER,
    LIGHT,
    LINE_GREY,
    MID_GREY,
    MONO,
    NB_SHOTS,
    WHITE,
    NbStep,
    Run,
    badge,
    box,
    fit_size,
    notes,
    picture,
    rect,
    text,
)
from PIL import Image
from pptx import Presentation
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.slide import Slide
from pptx.util import Inches, Pt


class Deck:
    """A 16:9 presentation with the HSLU footer of the mid-term deck."""

    def __init__(self, footer: str, date: str) -> None:
        self.prs = Presentation()
        self.prs.slide_width = Inches(13.333)
        self.prs.slide_height = Inches(7.5)
        self.blank = self.prs.slide_layouts[6]
        self.footer_text = footer
        self.date = date

    def add(self) -> Slide:
        """Add an empty slide."""
        return self.prs.slides.add_slide(self.blank)

    def footer(self, slide: Slide, dark: bool = False) -> None:
        """Logo, footer text, date and slide number."""
        ink = WHITE if dark else BLACK
        if dark:
            picture(slide, ASSETS / "logo_white_t.png", 0.42, 6.98, h=0.30)
        else:
            picture(slide, ASSETS / "logo_black.png", 0.524, 6.894, h=0.435)
        text(
            slide, 2.83, 6.98, 8.66, 0.2, self.footer_text, size=7, color=ink, align=PP_ALIGN.RIGHT
        )
        text(slide, 11.69, 6.98, 0.79, 0.2, self.date, size=7, color=ink, align=PP_ALIGN.RIGHT)
        text(
            slide,
            12.47,
            6.98,
            0.6,
            0.2,
            str(len(self.prs.slides)),
            size=7,
            color=BLACK,
            align=PP_ALIGN.CENTER,
        )

    def content(self, title: str, subtitle: str | None = None, crumb: str = "") -> Slide:
        """White content slide with upper-case title and optional subtitle."""
        slide = self.add()
        text(slide, 0.858, 0.334, 9.3, 0.4, title.upper(), size=18, bold=True)
        if subtitle:
            text(slide, 0.858, 0.76, 11.6, 0.4, subtitle, size=15)
        if crumb:
            text(
                slide,
                9.3,
                0.38,
                3.1,
                0.3,
                crumb,
                size=10,
                bold=True,
                color=MID_GREY,
                align=PP_ALIGN.RIGHT,
            )
        self.footer(slide)
        return slide

    def section(self, number: int, title: str, sub: str = "") -> Slide:
        """Black section divider; `sub` names the notebook(s) of the section."""
        slide = self.add()
        rect(slide, 0, 0, 12.672, 7.5, BLACK)
        text(
            slide,
            2.826,
            1.6,
            6.694,
            1.3,
            str(number),
            size=60,
            bold=True,
            color=WHITE,
            align=PP_ALIGN.CENTER,
            anchor=MSO_ANCHOR.BOTTOM,
        )
        text(
            slide,
            2.0,
            3.05,
            8.35,
            1.2,
            title.upper(),
            size=30,
            bold=True,
            color=WHITE,
            align=PP_ALIGN.CENTER,
        )
        if sub:
            text(slide, 2.0, 4.35, 8.35, 0.8, sub, size=14, color=LINE_GREY, align=PP_ALIGN.CENTER)
        self.footer(slide, dark=True)
        return slide

    def nb_step(self, step: NbStep) -> Slide:
        """Notebook screenshot with numbered marks plus the matching step-by-step text."""
        slide = self.content(step.title, step.subtitle, step.crumb)
        path = NB_SHOTS / f"{step.shot}.png"
        px_w, px_h = Image.open(path).size
        if px_w / px_h >= 2.6:
            _wide_layout(slide, path, step)
        else:
            _side_layout(slide, path, step)
        notes(slide, step.notes)
        return slide

    def save(self, path: Path) -> None:
        """Write the .pptx file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        self.prs.save(path)


def notebook_frame(
    slide: Slide,
    path: Path,
    x: float,
    y: float,
    w: float,
    h: float,
    notebook: str,
    where: str,
    centre: bool = False,
) -> tuple[float, float]:
    """Screenshot under a JupyterLab-like tab bar; returns the frame's (width, bottom)."""
    bar = 0.3
    pw, ph = fit_size(path, w, h - bar)
    x0 = x + (w - pw) / 2 if centre else x
    rect(slide, x0, y, pw, bar, LIGHT, LINE_GREY)
    rect(slide, x0 + 0.1, y + 0.09, 0.12, 0.12, JUPYTER)
    text(
        slide,
        x0 + 0.32,
        y + 0.05,
        pw * 0.6,
        0.22,
        [[(notebook, {"font": MONO})]],
        size=10,
        color=GREY,
        anchor=MSO_ANCHOR.MIDDLE,
    )
    text(
        slide,
        x0 + pw * 0.45,
        y + 0.05,
        pw * 0.55 - 0.12,
        0.22,
        where,
        size=10,
        color=MID_GREY,
        align=PP_ALIGN.RIGHT,
        anchor=MSO_ANCHOR.MIDDLE,
    )
    pic = picture(slide, path, x0, y + bar, pw, ph)
    pic.line.color.rgb = LINE_GREY
    pic.line.width = Pt(1)
    return pw, y + bar + ph


def _step_text(head: str, body: str) -> list[list[Run]]:
    return [[(head, {"bold": True, "size": 13})], [(body, {"size": 11.5, "color": GREY})]]


def _side_layout(slide: Slide, path: Path, step: NbStep) -> None:
    notebook_frame(slide, path, 0.86, 1.35, 8.3, 5.25, step.notebook, step.where)
    x0, w = 9.4, 3.0
    text(slide, x0, 1.35, w, 0.3, "STEP BY STEP", size=11, bold=True, color=MID_GREY)
    n = len(step.steps)
    room = 3.85 if step.takeaway else 5.0
    pitch = min(1.15, room / max(n, 1))
    for k, (head, body) in enumerate(step.steps):
        y = 1.75 + k * pitch
        badge(slide, x0, y, 0.32, str(k + 1), filled=step.is_marked(k))
        text(slide, x0 + 0.45, y - 0.02, w - 0.45, pitch - 0.05, _step_text(head, body))
    if step.takeaway:
        box(
            slide,
            x0,
            5.7,
            w,
            0.9,
            [[("→  ", {"bold": True}), step.takeaway]],
            style=INK,
            size=12,
            align=PP_ALIGN.LEFT,
        )


def _wide_layout(slide: Slide, path: Path, step: NbStep) -> None:
    _, bottom = notebook_frame(
        slide, path, 0.86, 1.35, 11.54, 3.75, step.notebook, step.where, centre=True
    )
    cols = len(step.steps) + (1 if step.takeaway else 0)
    gap = 0.25
    w = (11.54 - gap * (cols - 1)) / cols
    y = bottom + 0.35
    h = min(1.45, 6.8 - y)
    for k, (head, body) in enumerate(step.steps):
        x = 0.86 + k * (w + gap)
        badge(slide, x, y, 0.32, str(k + 1), filled=step.is_marked(k))
        text(slide, x + 0.45, y - 0.02, w - 0.45, h, _step_text(head, body))
    if step.takeaway:
        x = 0.86 + len(step.steps) * (w + gap)
        box(
            slide,
            x,
            y,
            w,
            min(h, 1.2),
            [[("→  ", {"bold": True}), step.takeaway]],
            style=INK,
            size=12,
            align=PP_ALIGN.LEFT,
        )
