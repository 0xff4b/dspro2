"""Story deck, part 1: the question (why) and the first answer (price).

Numbers: Comparis run of 7 December 2026 (session 20261207-125027) as reported in
docs/project-report; DSPRO1 optimism from docs/results/dspro1_knn_leakage.md.
"""

from story_model import Kind, Slide, Stat, Visual

ELIAS = "Elias"
TIMO = "Timo"

OPENING: tuple[Slide, ...] = (
    Slide(
        Kind.TITLE,
        "RentLens: Is this rent fair?",
        kicker="DSPRO2 · Final presentation · Team 6",
        lines=(
            "Price, range and place for every flat in Switzerland",
            "Elias Martinelli · Timo Schlumpf  |  Supervisor: Dr. Elena Nazarenko",
        ),
        visual=Visual("PHOTO: Swiss apartment buildings or Bern rooftops (stock photo)."),
        speaker=ELIAS,
        seconds=20,
        say=(
            "Good morning. We are Elias and Timo, and this is RentLens. Last semester we built a "
            "model that predicts a rent. This semester we asked a simpler, more human question: "
            "you found a flat, is the rent fair? In the next twenty minutes we show how RentLens "
            "answers that question, and where it still struggles."
        ),
    ),
    Slide(
        Kind.CONTENT,
        "You found a flat in Bern. Is CHF 2,150 a fair rent?",
        kicker="The problem",
        lines=(
            "75 m² · Bundesplatz 1, Bern",
            "CHF 2,150 per month",
            "Too high? Normal? A bargain?",
        ),
        visual=Visual(
            "PHOTO: a living room plus a mock listing card (address, 75 m², CHF 2,150). "
            "Use a stock photo, not a real listing photo (copyright)."
        ),
        speaker=ELIAS,
        seconds=60,
        say=(
            "Imagine you move to Bern for a new job. You find this flat: 75 square metres, "
            "CHF 2,150 a month. The viewing is tomorrow, and twenty other people want it too. "
            "Is that a fair price? Honestly, most of us cannot tell. Maybe it is too high, maybe "
            "it is normal, maybe it is a bargain and you should sign today. And it matters more "
            "than it seems: in Switzerland you can contest your initial rent within 30 days, but "
            "only if you know what is normal. So keep this flat in mind. We come back to it at "
            "every step, and at the end you get the answer."
        ),
        if_asked=(
            "Legal basis: Art. 270 OR (contesting the initial rent). RentLens compares with "
            "current asking rents and gives no legal assessment. The address is the Federal "
            "Palace: we picked an address everybody knows."
        ),
    ),
    Slide(
        Kind.CONTENT,
        "The same flat can cost three times as much, depending on where it stands",
        kicker="Why it is hard",
        stats=(
            Stat("CHF 36 per m²", "Zug and Geneva, per month"),
            Stat("CHF 13.5 per m²", "Jura, per month"),
        ),
        lines=(
            "Tenants: is it fair? Can I contest it?",
            "Landlords: what can I ask?",
            "There is no public reference.",
        ),
        visual=Visual(
            "Map: median rent per m² by district (dark = expensive).",
            image="docs/fig/comparis/rent_ppsqm_map.png",
            crop=(0.45, 0.04, 1.0, 1.0),
        ),
        speaker=ELIAS,
        seconds=60,
        say=(
            "Why is that so hard? This map shows the median rent per square metre by district. "
            "Dark purple is expensive. In Zug and Geneva a square metre costs about 36 francs a "
            "month, in the Jura 13 and a half. So the same flat can cost almost three times as "
            "much, only because of where it stands. On top of that, size, age, floor and "
            "condition all play together. Tenants want to know: is it fair, can I contest it? "
            "Landlords want to know: what can I ask? And there is no public reference where you "
            "can look it up. That is the gap RentLens fills."
        ),
        if_asked=(
            "Canton medians per m² and month: Zug 36.5, Geneva 36.2, Zurich 31.2, Jura 13.5, "
            "Neuchâtel 15.6. Grey districts have fewer than 20 flats and are hidden on purpose "
            "(no single listing can be identified)."
        ),
    ),
    Slide(
        Kind.CONTENT,
        "In DSPRO1 we wrote four next steps. This semester we did them",
        kicker="Where we left off",
        lines=(
            "1  Text from descriptions → the model reads the listing",
            "2  A second platform → Comparis, 20+ portals",
            "3  Prediction intervals → a range for every flat",
            "4  Hosting → a web app (demo)",
            "+  New: the quality of life of the location",
        ),
        visual=Visual(
            "Screenshot of our own DSPRO1 'Next steps' slide (May 2026).",
            image="docs/presentation-final/assets/story/dspro1_next_steps.png",
        ),
        speaker=ELIAS,
        seconds=60,
        say=(
            "Some of you saw our DSPRO1 talk in spring. We predicted rents from about 4,500 flats "
            "of one portal, one number per flat. On our last slide we wrote four next steps. "
            "This is that slide. One: use the text of the listing. Two: a second, bigger data "
            "source. Three: a range instead of a single number. Four: host the app. This "
            "semester we did these four things, and we added one more: the quality of life of "
            "the location. So this talk is the second half of the story we started in spring."
        ),
        if_asked=(
            "DSPRO1: one Rentumo snapshot (13 April 2026), about 4,500 flats in the final "
            "modelling set, best RMSE CHF 423, R² 0.71, Streamlit prototype. Hosting: the Dash "
            "app runs; the public deployment is the open part (update if deployed)."
        ),
    ),
    Slide(
        Kind.CONTENT,
        "RentLens answers three questions about every flat",
        kicker="Our goal",
        rows=(
            ("", "The question", "How we check it"),
            ("1  Price", "What should this flat cost?", "RQ1 listing text · RQ2 spatial model"),
            ("2  Range", "How sure are we?", "RQ3 calibrated 80 % range"),
            ("3  Place", "What is the neighbourhood like?", "RQ4 quality-of-life index"),
        ),
        lines=("All three in one app → demo with our flat in Bern",),
        speaker=ELIAS,
        seconds=45,
        say=(
            "So what is RentLens? It answers three questions about any flat. First, the price: "
            "what should this flat cost? Second, the range: how sure are we about that price? "
            "Third, the place: what is the neighbourhood like? Each question has its own research "
            "question, written in our proposal before we saw the data. These three questions "
            "are also the structure of this talk. At the end we put all three together in the "
            "app, with our flat in Bern. Let us start with the price."
        ),
        if_asked="RQ5, usability with a small user study, was optional and is still open.",
    ),
)

PRICE: tuple[Slide, ...] = (
    Slide(
        Kind.SECTION,
        "Price",
        kicker="1",
        lines=("What should this flat cost?",),
        speaker=ELIAS,
    ),
    Slide(
        Kind.CONTENT,
        "We collected 75,420 listings and kept 21,816 clean flats",
        kicker="1 · Price · Data",
        stats=(
            Stat("75,420", "listings on Comparis, 26 Oct – 25 Nov 2026"),
            Stat("1 in 8", "rental listings was a copy of another"),
            Stat("21,816", "apartments for the model"),
        ),
        lines=("+ official data: building register, public transport, municipality",),
        visual=Visual(
            "Funnel graphic: 75,420 listings → 31,669 rentals → 27,707 unique flats → 21,816 "
            "apartments. Side icons: building register, train, municipality."
        ),
        speaker=ELIAS,
        seconds=60,
        say=(
            "For the price we first need data. Comparis bundles more than twenty Swiss portals, "
            "so we collected one month of it: 75,420 listings for rent and for sale. Raw "
            "listings are messy. The same flat is often advertised on several portals: every "
            "eighth rental listing was a copy. We kept each flat once, removed impossible values "
            "like a flat of 5 square metres, and kept apartments only. 21,816 flats are left, "
            "about five times more than last semester. Then we add what the listing does not "
            "say: from the federal building register the year the building was built, from "
            "transport data how well it is connected, and data about the municipality. For "
            "almost nine in ten flats we find the exact building."
        ),
        if_asked=(
            "Funnel: 75,420 → 31,669 monthly rentals with coordinates → 27,707 unique flats → "
            "24,152 after domain checks (10–500 m², CHF 300–15,000) → 23,515 after 637 price "
            "outliers → 22,797 after 718 non-market rents (shared rooms, cooperatives, serviced "
            "flats) → 21,816 without 981 houses (another product, R² 0.55). Building ID (EGID) "
            "for 87 % of the flats. Listings have no licence: they stay local, we only publish "
            "aggregates."
        ),
    ),
    Slide(
        Kind.CONTENT,
        "First, an honest test: 4,267 flats stay locked away until the very end",
        kicker="1 · Price · Fair test",
        stats=(Stat("CHF 26", "how much too optimistic our DSPRO1 test was"),),
        lines=(
            "Copies of a flat always stay on the same side.",
            "The test set is opened once, like an exam.",
        ),
        visual=Visual(
            "Proportional bar: learn · calibrate · test (locked).",
            split=(("Learn 13,254", 13254), ("Calibrate 4,295", 4295), ("Test 4,267", 4267)),
        ),
        speaker=ELIAS,
        seconds=60,
        say=(
            "Before we train anything, we split the flats into three groups. The model learns on "
            "the first. The second only tunes the ranges, more on that later. And the third, "
            "4,267 flats, is locked away until the very end, like an exam you write only once. "
            "Copies of the same flat always stay in the same group. Why so strict? We learned it "
            "the hard way. When we re-checked our DSPRO1 model with this honest setup, it was "
            "about 26 francs worse than we had reported: copies of the same flat had been in "
            "training and test, so the model had partly seen the answers. Every number from now "
            "on comes from this locked test set."
        ),
        if_asked=(
            "DSPRO1 data, docs/results/dspro1_knn_leakage.md: old protocol (random folds over "
            "listings, leave-one-out kNN) CV 247.9 vs test 274.5; honest protocol (one row per "
            "flat, out-of-fold kNN, grouped folds) CV 277.2 vs test 277.5. Tuning uses grouped "
            "5-fold cross-validation on the learning set only."
        ),
    ),
    Slide(
        Kind.CONTENT,
        "Every step makes the estimate better: from CHF 392 to CHF 257 off per flat",
        kicker="1 · Price · Result",
        stats=(Stat("−34 %", "error compared with the rule of thumb"),),
        lines=("Average error per flat and month, CHF, locked test set. Lower is better.",),
        visual=Visual(
            "Bar chart of the average error (MAE); highlight the last bar.",
            bars=(
                ("Rule of thumb (m² × local price)", 392),
                ("DSPRO1 recipe", 300),
                ("LightGBM + location", 287),
                ("+ listing text", 257),
            ),
        ),
        speaker=ELIAS,
        seconds=75,
        say=(
            "Here is the main result for the price. The bars show the average error: how many "
            "francs our estimate is off from the real asking rent, per flat and month. Lower is "
            "better. The simplest thing you can do is a rule of thumb: the local price per square "
            "metre times the size. That is off by 392 francs. Our DSPRO1 recipe, retrained on "
            "the new data: 300. Our new base model, LightGBM, a fast tree model that also knows "
            "the rent level of the area: 287. And when the model also reads the listing text: "
            "257. That is a third less error than the rule of thumb, and the biggest step beyond "
            "last semester comes from the text. Why does the text help so much? Timo."
        ),
        if_asked=(
            "Test MAE on 4,267 apartments: 391.6 / 300.0 / 287.0 / 256.9 (served text model "
            "256.8). R²: 0.799 without text, 0.833 with text. Median absolute error of the base "
            "model: CHF 179. LightGBM tuned with Optuna on grouped 5-fold CV. Location = average "
            "rent level of canton, district and municipality (computed without the flat itself) "
            "plus coordinates; without location the CV error is 344 instead of 302."
        ),
    ),
    Slide(
        Kind.CONTENT,
        "The description knows what the table does not: lake view, new build, Minergie",
        kicker="1 · Price · RQ1 Listing text",
        stats=(
            Stat("−CHF 30", "error per flat and month (−10.5 %)"),
            Stat("RQ1 ✓", "supported"),
        ),
        lines=("«Bright 3.5-room flat with lake view, new Minergie building. Rent [PRICE].»",),
        visual=Visual(
            "Listing text with highlighted words and their typical extra price per m²: "
            "lake view +21 %, new build +15 %, Minergie +10 %. Prices and names masked."
        ),
        speaker=TIMO,
        seconds=60,
        say=(
            "Thanks, Elias. Our first research question: does the text of the listing help? The "
            "table knows size, rooms and the year built. It does not know that the flat has a "
            "lake view, or that it is a new Minergie building. The description says so: flats "
            "that mention a lake view cost about a fifth more per square metre. So the model "
            "turns the description into word features: which words appear, and how unusual they "
            "are. One detail matters: we first replace prices, names and phone numbers with "
            "placeholders, otherwise the model could simply read the rent from the text. The "
            "result: 30 francs less error per flat, about ten percent, and the gain is "
            "significant. Research question one: supported."
        ),
        if_asked=(
            "Keywords + TF-IDF: −30.1 CHF (95 % CI 22.7–38.1, Holm p 0.0015). Sentence "
            "embeddings on top: −1.4, rule-based attributes +0.5, both not significant. 1.83 % "
            "of descriptions still contain a number close to the rent: open leakage check. Word "
            "premiums are raw medians, not causal (balcony −5 %: typical of cheaper suburban "
            "flats). The example text is made up. The app uses the text model from 50 "
            "characters on."
        ),
    ),
    Slide(
        Kind.CONTENT,
        "New information helps. Fancier models do not",
        kicker="1 · Price · RQ2 and what else we tried",
        rows=(
            ("Helped: new information", "Did not help: more complexity"),
            ("Listing text: −CHF 30", "Spatial model GPBoost (RQ2): CHF 9 worse"),
            ("Listing photos: −CHF 11 more (research)", "Language-model embeddings: no gain"),
            ("", "Neural network: CHF 40 worse than the text model"),
            ("", "Adding last semester's data: no gain"),
        ),
        stats=(Stat("RQ2 ✗", "a spatial model is not better"),),
        speaker=TIMO,
        seconds=75,
        say=(
            "We tried many more ideas, always on the same test. Research question two was a "
            "spatial model, GPBoost. The idea: nearby flats share information, so it should help "
            "where we have few flats. It did not: overall it was 9 francs worse. It only helps in "
            "municipalities the model has never seen. So research question two is not "
            "supported, and we keep LightGBM. Same story for other fancy things: language-model "
            "embeddings added nothing, a neural network was clearly worse, and adding last "
            "semester's data did not help either. What did help was new information: the text, "
            "and listing photos, which show the condition of a flat, another 11 francs. Our "
            "lesson: give the model new information, not a fancier model."
        ),
        if_asked=(
            "GPBoost 295.7 vs LightGBM 287.0 (−8.7, CI 3.0–14.2). Sparse municipalities: no "
            "advantage (CI crosses 0). Unseen municipalities: GPBoost 360.8 vs 374.3. Neural "
            "network 297.4. Rentumo pooling: CV +3.7, test −0.7. Photos (CLIP + DINOv2): −11.3 "
            "on top of text (CI 6.2–16.2, separate split of 4 Dec), also on flats without a "
            "shared photo; portal photos are copyrighted, so research only. Small CV gains: "
            "neighbour prices 5.3, aerial images 2.5, municipal taxes 1.6."
        ),
    ),
)
