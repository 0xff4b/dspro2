"""Build the DSPRO2 final deck: notebook screenshots with step-by-step explanations.

Run (screenshots first, then the deck):
    uv run python docs/presentation-final/screenshots.py
    uv run --with python-pptx python docs/presentation-final/build_deck.py
"""

import logging
from dataclasses import replace
from pathlib import Path

import slides_closing as closing
import slides_story as story
from deck import Deck
from deck_kit import NbStep
from steps_data_rent import DATA, RENT_STEPS
from steps_more import BACKUP_PHOTO_TYPES, BUY_STEPS, EXTRA_STEPS, QOLI_STEPS

logger = logging.getLogger(__name__)

OUT = Path(__file__).resolve().parent / "DSPRO2_PresentationFinal_Team6_RentLens.pptx"
FOOTER = "RentLens: Fair Rent and Quality of Life in Switzerland"
DATE = "17.12.2026"

BACKUP_SHOTS = {"d0_sources", "r20_summary", "q2_indicators", "q3_structure", "q8_value"}


def numbered(steps: list[NbStep], label: str) -> list[NbStep]:
    """Give each step slide its position, e.g. 'DATA · 3 / 7'."""
    return [replace(s, crumb=f"{label} · {i} / {len(steps)}") for i, s in enumerate(steps, 1)]


def main_steps(steps: list[NbStep]) -> list[NbStep]:
    """Steps shown in the talk (the rest goes to the backup)."""
    return [s for s in steps if s.shot not in BACKUP_SHOTS]


def build() -> Deck:
    """Assemble all slides in talk order."""
    deck = Deck(FOOTER, DATE)
    story.title_slide(deck)
    story.agenda(deck)

    deck.section(1, story.AGENDA[0], "Mid-term plan vs. delivery · research questions")
    story.recap(deck)
    story.research_questions(deck)
    story.notebook_map(deck)

    sections = [
        (2, "comparis_cleaning.ipynb", "DATA", main_steps(DATA)),
        (3, "dspro2_ml_pipeline_comparis.ipynb · phases 1–3", "RENT MODEL", RENT_STEPS[:11]),
        (
            4,
            "dspro2_ml_pipeline_comparis.ipynb · phases 4–5",
            "TEXT + RANGES",
            main_steps(RENT_STEPS[11:]),
        ),
        (
            5,
            "dspro2_buy_model.ipynb · dspro2_qoli.ipynb",
            "BUY + QOLI",
            BUY_STEPS + main_steps(QOLI_STEPS),
        ),
    ]
    for number, sub, label, steps in sections:
        deck.section(number, story.AGENDA[number - 1], sub)
        for step in numbered(steps, label):
            deck.nb_step(step)

    deck.section(6, story.AGENDA[5], "Six experiment notebooks · same folds, same test set")
    story.extras_overview(deck)
    for step in numbered(EXTRA_STEPS, "EXPERIMENTS"):
        deck.nb_step(step)

    deck.section(7, story.AGENDA[6], "rentml.app · Dash · served bundle rent_bundle_v2")
    story.demo(deck)

    deck.section(8, story.AGENDA[7])
    closing.answers(deck)
    closing.lessons(deck)
    closing.thanks(deck)

    closing.backup_divider(deck)
    backup = [s for s in DATA + RENT_STEPS + QOLI_STEPS if s.shot in BACKUP_SHOTS]
    for step in numbered([*backup, BACKUP_PHOTO_TYPES], "BACKUP"):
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
