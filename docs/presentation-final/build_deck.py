"""Build the DSPRO2 final deck: simple talk slides, detailed notebook steps in the backup.

Talk slides show one message and one visual; the script to say is in the speaker notes. The
detailed notebook step slides (screenshot plus numbered explanation) follow as backup.

Run (screenshots first, then the deck):
    uv run python docs/presentation-final/screenshots.py
    uv run --with python-pptx python docs/presentation-final/build_deck.py
"""

import logging
import re
from dataclasses import replace
from pathlib import Path

import slides_closing as closing
import slides_story as story
import talk_qoli as qoli
import talk_ranges as ranges
import talk_rent as rent
from deck import Deck
from deck_kit import NbStep
from steps_data_rent import DATA, RENT_STEPS
from steps_more import BACKUP_PHOTO_TYPES, BUY_STEPS, EXTRA_STEPS, QOLI_STEPS
from talk_notes import narrated

logger = logging.getLogger(__name__)

OUT = Path(__file__).resolve().parent / "DSPRO2_PresentationFinal_Team6_RentLens.pptx"
FOOTER = "RentLens: Fair Rent and Quality of Life in Switzerland"
DATE = "17.12.2026"


def numbered(steps: list[NbStep], label: str) -> list[NbStep]:
    """Give each step slide its position, e.g. 'BACKUP · 3 / 40'."""
    return [replace(s, crumb=f"{label} · {i} / {len(steps)}") for i, s in enumerate(steps, 1)]


def _plain(title: str) -> str:
    # drop the per-notebook numbering ("Step 2 · ", "QoLI 3 · "): it repeats in the backup
    return re.sub(r"^(Step|QoLI|Extra) \w+ · ", "", title)


def talk(deck: Deck) -> None:
    """The slides shown in the talk."""
    story.title_slide(deck)
    narrated(deck, story.agenda)

    deck.section(1, story.AGENDA[0])
    rent.hook(deck)
    narrated(deck, story.recap)
    narrated(deck, story.research_questions)

    deck.section(2, story.AGENDA[1], "comparis_cleaning.ipynb")
    rent.data_funnel(deck)
    rent.data_enrich(deck)

    deck.section(3, story.AGENDA[2], "dspro2_ml_pipeline_comparis.ipynb")
    rent.target(deck)
    story.rent_map(deck)
    rent.test_set(deck)
    rent.error_ladder(deck)
    rent.rq2(deck)
    rent.rq1_text(deck)

    deck.section(4, story.AGENDA[3], "dspro2_ml_pipeline_comparis.ipynb")
    ranges.range_example(deck)
    ranges.rq3(deck)
    ranges.why(deck)
    ranges.hard_cases(deck)
    story.error_map(deck)

    deck.section(5, story.AGENDA[4], "dspro2_buy_model.ipynb · dspro2_qoli.ipynb")
    qoli.buy(deck)
    qoli.qoli_idea(deck)
    qoli.zermatt(deck)
    qoli.cities(deck)
    qoli.qoli_map(deck)
    qoli.value(deck)
    qoli.rq4(deck)

    deck.section(6, story.AGENDA[5], "Six experiment notebooks · the RentLens app")
    narrated(deck, story.extras_overview)
    qoli.photos(deck)
    narrated(deck, story.demo)

    deck.section(7, story.AGENDA[6])
    narrated(deck, closing.answers)
    narrated(deck, closing.lessons)
    closing.thanks(deck)


def build() -> Deck:
    """Assemble the talk, then the backup with every detailed notebook step."""
    deck = Deck(FOOTER, DATE)
    talk(deck)
    closing.backup_divider(deck)
    story.notebook_map(deck)
    detailed = DATA + RENT_STEPS + BUY_STEPS + QOLI_STEPS + EXTRA_STEPS + [BACKUP_PHOTO_TYPES]
    backup = [replace(s, title=_plain(s.title)) for s in detailed]
    for step in numbered(backup, "BACKUP"):
        deck.nb_step(step)
    closing.logo(deck)
    return deck


def main() -> None:
    """Build and save the deck."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    deck = build()
    deck.save(OUT)
    logger.info("saved %s (%d slides)", OUT, len(deck.prs.slides))


if __name__ == "__main__":
    main()
