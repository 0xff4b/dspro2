"""Render selected Jupyter notebook cells as JupyterLab-style PNG screenshots.

Each `Shot` copies a few cells of an executed notebook into a small notebook, exports it with
the nbconvert `lab` template and photographs it in headless Chrome. Marked text gets a violet
outline and a numbered badge, so a slide can refer to "step 1, 2, 3" inside the screenshot.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
from nbconvert import HTMLExporter
from PIL import Image, ImageOps
from playwright.sync_api import Page, sync_playwright
from traitlets.config import Config

logger = logging.getLogger(__name__)

CHROME = Path("/usr/bin/google-chrome")
HIDE_INPUT_TAG = "shot_hide_input"

# Tighter margins, smaller headings and the mark/badge style used to point at numbers.
CSS = """
body { background: #fff !important; padding: 0 !important; margin: 0 !important; }
.jp-Notebook { padding: 10px 14px 6px 4px !important; }
.jp-Cell { padding: 3px 0 !important; }
.jp-RenderedMarkdown h1 { font-size: 24px !important; margin-top: 0 !important; }
.jp-RenderedMarkdown h2 { font-size: 21px !important; margin: 4px 0 6px !important; }
.jp-RenderedMarkdown h3 { font-size: 18px !important; margin: 4px 0 6px !important; }
.jp-RenderedHTMLCommon table { font-size: 13px !important; }
.jp-RenderedHTMLCommon img { max-width: 100% !important; }
.nb-mark { outline: 2.5px solid #6B3FA0; outline-offset: 1px; border-radius: 3px;
           background: #FFF1B8 !important; }
.nb-badge { display: inline-block; min-width: 19px; height: 19px; margin: 0 3px 0 5px;
            border-radius: 50%; background: #6B3FA0; color: #fff !important;
            font: bold 12px/19px Tahoma, DejaVu Sans, sans-serif; text-align: center;
            vertical-align: middle; }
"""

MARK_JS = """
(marks) => {
  const root = document.querySelector('.jp-Notebook');
  const missing = [];
  const esc = (s) => s.replace(/[.*+?^${}()|[\\]\\\\]/g, '\\\\$&');
  marks.forEach((text, k) => {
    // whole tokens only: "2.50" must not match inside "322.50"
    const re = new RegExp('(?<![\\\\w.])' + esc(text) + '(?![\\\\w]|\\\\.\\\\d)');
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    let node;
    while ((node = walker.nextNode())) {
      if (node.parentElement.closest('.nb-mark, .nb-badge')) continue;
      const hit = re.exec(node.nodeValue);
      if (!hit) continue;
      const i = hit.index;
      const range = document.createRange();
      range.setStart(node, i);
      range.setEnd(node, i + text.length);
      const span = document.createElement('span');
      span.className = 'nb-mark';
      range.surroundContents(span);
      const badge = document.createElement('span');
      badge.className = 'nb-badge';
      badge.textContent = String(k + 1);
      span.after(badge);
      return;
    }
    missing.push(text);
  });
  return missing;
}
"""


@dataclass(frozen=True)
class Shot:
    """One screenshot: which cells of which notebook, and how to trim them.

    Attributes:
        name: Output file stem.
        notebook: Path of the executed notebook.
        cells: Cell indices to include, in order.
        outputs: Per cell index, the output indices to keep, counted after dropping stderr
            streams (log lines). Cells without an entry keep all non-stderr outputs.
        code_lines: Per cell index, the (start, stop) source lines to show.
        max_code_lines: Code longer than this is cut with a "# ..." line.
        hide_input: Cell indices whose code is hidden (output only).
        marks: Texts to outline, numbered 1..n in this order.
        width: Browser width in CSS pixels.
        css: Extra CSS for this shot, e.g. to hide table rows or columns.
    """

    name: str
    notebook: Path
    cells: tuple[int, ...]
    outputs: dict[int, tuple[int, ...]] = field(default_factory=dict)
    code_lines: dict[int, tuple[int, int]] = field(default_factory=dict)
    max_code_lines: int = 14
    hide_input: tuple[int, ...] = ()
    marks: tuple[str, ...] = ()
    width: int = 1000
    css: str = ""


def _trim_source(source: str, span: tuple[int, int] | None, max_lines: int) -> str:
    lines = source.splitlines()
    start, stop = span if span else (0, len(lines))
    shown = lines[start:stop]
    if len(shown) > max_lines:
        stop = start + max_lines
        shown = shown[:max_lines]
    if start > 0:
        shown = [f"# ... ({start} lines above)", *shown]
    if stop < len(lines):
        shown.append(f"# ... ({len(lines) - stop} more lines)")
    return "\n".join(shown)


def _keep_output(output: nbformat.NotebookNode) -> bool:
    return not (output.get("output_type") == "stream" and output.get("name") == "stderr")


def build_notebook(shot: Shot, source: nbformat.NotebookNode) -> nbformat.NotebookNode:
    """Copy the selected cells of `source` into a new notebook, trimmed as `shot` says.

    Args:
        shot: The screenshot specification.
        source: The executed notebook.

    Returns:
        A notebook with only the selected, trimmed cells.
    """
    mini = nbformat.v4.new_notebook(metadata=source.metadata)
    for idx in shot.cells:
        cell = nbformat.from_dict(source.cells[idx])
        if cell.cell_type == "code":
            cell.source = _trim_source(cell.source, shot.code_lines.get(idx), shot.max_code_lines)
            outs = [o for o in cell.get("outputs", []) if _keep_output(o)]
            keep = shot.outputs.get(idx)
            cell.outputs = [outs[i] for i in keep] if keep is not None else outs
            if idx in shot.hide_input:
                cell.metadata["tags"] = [*cell.metadata.get("tags", []), HIDE_INPUT_TAG]
        mini.cells.append(cell)
    return mini


def _exporter() -> HTMLExporter:
    # An explicit Config keeps the broken global Jupyter config out of the export.
    config = Config()
    config.TagRemovePreprocessor.enabled = True
    config.TagRemovePreprocessor.remove_input_tags = {HIDE_INPUT_TAG}
    config.HTMLExporter.preprocessors = ["nbconvert.preprocessors.TagRemovePreprocessor"]
    return HTMLExporter(config=config, template_name="lab")


def _photograph(page: Page, html_file: Path, shot: Shot, out: Path) -> list[str]:
    page.set_viewport_size({"width": shot.width, "height": 900})
    page.goto(html_file.as_uri())
    page.add_style_tag(content=CSS + shot.css)
    page.wait_for_timeout(300)
    missing = page.evaluate(MARK_JS, list(shot.marks))
    page.locator(".jp-Notebook").first.screenshot(path=str(out))
    trim_white(out)
    return missing


def trim_white(path: Path, pad: int = 16) -> None:
    """Crop white margins (e.g. right of narrow tables) so the content can be shown larger.

    Args:
        path: PNG file, overwritten in place.
        pad: Pixels of white kept around the content.
    """
    image = Image.open(path).convert("RGB")
    ink = ImageOps.invert(image).convert("L").point(lambda v: 255 if v > 6 else 0)
    bbox = ink.getbbox()
    if bbox is None:
        return
    left, top, right, bottom = bbox
    image.crop(
        (
            max(left - pad, 0),
            max(top - pad, 0),
            min(right + pad, image.width),
            min(bottom + pad, image.height),
        )
    ).save(path)


def render(shots: list[Shot], out_dir: Path) -> dict[str, list[str]]:
    """Render every shot to `out_dir/<name>.png`.

    Args:
        shots: Screenshot specifications.
        out_dir: Target folder, created if missing.

    Returns:
        Marks that were not found, per shot name (empty if all were placed).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    exporter = _exporter()
    cache: dict[Path, nbformat.NotebookNode] = {}
    problems: dict[str, list[str]] = {}
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=str(CHROME))
        page = browser.new_page(device_scale_factor=2)
        for shot in shots:
            if shot.notebook not in cache:
                cache[shot.notebook] = nbformat.read(shot.notebook, as_version=4)
            html, _ = exporter.from_notebook_node(build_notebook(shot, cache[shot.notebook]))
            html_file = Path(tmp) / f"{shot.name}.html"
            html_file.write_text(html, encoding="utf-8")
            missing = _photograph(page, html_file, shot, out_dir / f"{shot.name}.png")
            if missing:
                problems[shot.name] = missing
            logger.info("%s: %s", shot.name, "ok" if not missing else f"missing {missing}")
        browser.close()
    return problems
