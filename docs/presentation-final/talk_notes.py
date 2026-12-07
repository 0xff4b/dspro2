"""Speaker scripts for the story slides (agenda, recap, overview, demo, conclusions).

The story slides are drawn by `slides_story` and `slides_closing`; `narrated` draws them and
then replaces their notes with the script to say, in the same format as the talk slides.
"""

from collections.abc import Callable

from deck import Deck
from talk_kit import say

# Per slide function: one (script, details) pair per slide it draws.
SCRIPTS: dict[str, list[tuple[str, str]]] = {
    "agenda": [
        (
            "We start with the question and a short look back at the mid-term. Then the data, "
            "the rent model and how sure it is. Then purchase prices and the quality-of-life "
            "index, a few experiments, a short demo of the app, and our conclusions.",
            "",
        )
    ],
    "recap": [
        (
            "At the mid-term we promised five things. Left the plan, right what we "
            "delivered. We collected our own Comparis data and froze a test set. The text "
            "features worked: 12 percent lower error. GPBoost was tested once on the test "
            "set. The quality-of-life index passed two of four validity checks. The app "
            "runs; only the public deployment is still open. New since the mid-term are "
            "purchase prices, listing photos and four more experiments.",
            "Data 26.10.–25.11.2026. Text −34.6 CHF (−11.9 %). Building ID for 80.3 % of the "
            "rental listings.",
        )
    ],
    "research_questions": [
        (
            "These are our research questions, unchanged since the proposal. One: does the "
            "listing text help? Two: is a spatial model better? Three: are the price ranges "
            "reliable? Four: is the quality-of-life index valid and stable? Question five, "
            "usability, was optional. We answer each one during the talk and summarise at "
            "the end.",
            "",
        )
    ],
    "extras_overview": [
        (
            "Besides the research questions we tried six more ideas, each in its own "
            "notebook with the same folds and the same test set. The bar shows how many "
            "francs each idea saves per flat. Green is a clear gain: photos and the prices of "
            "neighbouring flats. Orange is small: aerial images, better cleaning, taxes. Red "
            "made it worse: adding last semester's data. The lesson: new information beats "
            "more rows or more cleaning.",
            "Hold-out numbers are final; cross-validation numbers (kNN, aerial, taxes) are "
            "candidates that still need a hold-out run.",
        )
    ],
    "demo": [
        (
            "This is the app for tenants. You type the address, the size and the rent. The "
            "app finds the building in the official register and fills in what it knows. "
            "On the right our Bern flat: within the expected range, with the estimate, the "
            "range, the reasons and the quality of life of the municipality. At the bottom "
            "a legal note: we compare with asking rents and give no legal assessment.",
            "Live demo: uv run --extra app python -m rentml.app, then /mietcheck. If the "
            "live demo fails, use these screenshots.",
        ),
        (
            "Landlords get a price band instead of a single number: the middle half of "
            "comparable offers. They can add details like floor, lift or balcony. The "
            "what-if curve shows how the estimate changes with the size: it never goes "
            "down when the flat gets bigger.",
            "The app uses the strongest model the inputs allow (text model if a description "
            "is pasted) and names it. Photos are not used in the app because of copyright.",
        ),
        (
            "And the rent map: the median rent per square metre by canton, district or "
            "municipality. Units with fewer than 20 flats are grey, so no single listing can "
            "be identified.",
            "Lakes are their own layer, because the official boundaries assign them to the "
            "shore municipalities.",
        ),
    ],
    "answers": [
        (
            "To sum up the research questions. One, text: supported, the description lowers "
            "the error by 35 francs. Two, spatial model: not supported, LightGBM stays. "
            "Three, ranges: partly, they keep the 80 percent promise but are not narrower. "
            "Four, quality of life: partly, the ranking is stable but only two of four "
            "validity checks pass. Five, usability: still open. Bottom row: from the rule "
            "of thumb at 398 francs to 256 with our text model.",
            "All numbers on the frozen test set of 4,305 apartments.",
        )
    ],
    "lessons": [
        (
            "What we learned. First: honest validation comes first; last semester we were "
            "29 francs too optimistic. Second: simple often beats fancy; word counts beat "
            "language-model embeddings and LightGBM beat GPBoost and a neural network. "
            "Third: new information beats more data. And fourth: we report what fails, too. "
            "Limits: only one month of data, expensive flats are hard, photos cannot be used "
            "in the app, and the user study and deployment are still open.",
            "The logic lives in the rentml package with about 300 tests. 1.83 % of "
            "descriptions still contain a number near the rent. Two small Italian-speaking "
            "groups are below 80 % coverage. Report due 31.12.2026.",
        )
    ],
}


def narrated(deck: Deck, draw: Callable[[Deck], None]) -> None:
    """Draw story slides and give each one its speaker script.

    Args:
        deck: The deck.
        draw: A slide function such as `slides_story.recap`; its name selects the scripts.
    """
    before = len(deck.prs.slides)
    draw(deck)
    slides = list(deck.prs.slides)[before:]
    for slide, (script, details) in zip(slides, SCRIPTS[draw.__name__], strict=True):
        say(slide, script, details)
