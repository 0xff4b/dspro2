"""Story deck, part 2: range, place, demo, wrap-up and backup.

Numbers: Comparis run of 7 December 2026 and QoLI run of 5/6 December 2026 as reported in
docs/project-report; Bern example from docs/project-report/screenshots/tenant_result.png.
"""

from story_model import Kind, Slide, Stat, Visual
from story_part1 import ELIAS, TIMO

BOTH = "Elias and Timo"

# the description used for the report screenshots (docs/project-report/screenshots/tenant.png)
DEMO_TEXT = "Die helle Wohnung verfügt über einen Balkon, einen Lift und eine renovierte Küche."

RANGE: tuple[Slide, ...] = (
    Slide(Kind.SECTION, "Range", kicker="2", lines=("How sure are we?",), speaker=TIMO),
    Slide(
        Kind.CONTENT,
        "Back to Bern: CHF 2,150 lies in the expected range",
        kicker="2 · Range · Our flat",
        stats=(
            Stat("CHF 2,073", "our estimate"),
            Stat("CHF 1,631 – 2,638", "80 % range of comparable flats"),
            Stat("54 %", "of comparable offers are cheaper"),
        ),
        visual=Visual(
            "Range bar from the app: diamond = estimate, red line = asking rent, light band = 80 % "
            "range, dark band = middle 50 %.",
            image="docs/project-report/screenshots/tenant_result.png",
            crop=(0.0, 0.0, 1.0, 0.345),
        ),
        speaker=TIMO,
        seconds=60,
        say=(
            "So, back to our flat in Bern. The model says: CHF 2,073. But a single number would "
            "be dishonest, because we just saw that we are off by about 250 francs on average. "
            "So RentLens gives a range. The diamond is the estimate. The light band is the range "
            "where 80 percent of comparable flats lie: from about 1,630 to 2,640 francs. The red "
            "line is the asking rent, 2,150. It sits inside the range, a bit above the middle: "
            "54 percent of comparable offers are cheaper. So the answer to our opening question: "
            "this is a normal rent. Not a bargain, not a rip-off. But can we trust this range?"
        ),
        if_asked=(
            "This check uses the text model (the description mentions a lift and a balcony). "
            "Dark band = middle 50 % of comparable offers, CHF 1,874–2,376. The range comes from "
            "seven LightGBM quantile models plus conformal calibration on the calibration set, "
            "separately per language region and price level."
        ),
    ),
    Slide(
        Kind.CONTENT,
        "The 80 % range keeps its promise, and it widens where we are unsure",
        kicker="2 · Range · RQ3",
        stats=(
            Stat("79.6 %", "of test flats lie inside their 80 % range"),
            Stat("79 % vs 55 %", "of the most expensive flats inside: our range vs a fixed ± band"),
            Stat("RQ3 ~", "partly: reliable, but not narrower (CHF 966 vs 787 wide)"),
        ),
        visual=Visual(
            "Two range bars: a cheap flat (narrow range) and an expensive flat (wide range); a "
            "fixed ± band that misses the expensive one. Detailed version: "
            "docs/fig/comparis/rq3_reliability.png."
        ),
        speaker=TIMO,
        seconds=75,
        say=(
            "Research question three. We promised: 80 percent of real rents fall inside the "
            "range. On the locked test set it is 79.6 percent, so the promise holds. And it "
            "holds in a fair way: the range is narrow where the model is sure, and wide where it "
            "is not. Compare it with a simple fixed band, plus or minus the same amount for every "
            "flat. That fixed band misses almost half of the most expensive flats. Ours still "
            "catches 79 percent of them. But we also hoped our range would be narrower overall, "
            "and it is not: on average it is 966 francs wide. And in three small Italian-speaking "
            "groups it reaches only about 70 percent. So research question three: partly. "
            "Reliable, but not sharp."
        ),
        if_asked=(
            "Coverage 79.6 % (95 % CI 78.4–80.8). Most expensive quarter: 78.9 % vs 54.7 % for "
            "the fixed band; cheapest quarter: 74.2 % vs 91.7 %. Width 966 vs 787 at the same "
            "coverage; interval score 1,431 vs 1,650. 9 of 12 language × price groups reach "
            "80 %; Italian groups 71.8 / 71.2 / 69.6 % (n 92–124). With a description the text "
            "model narrows the range from 952 to 820 (coverage 79.0 %)."
        ),
    ),
)

PLACE: tuple[Slide, ...] = (
    Slide(
        Kind.SECTION, "Place", kicker="3", lines=("What is the neighbourhood like?",), speaker=TIMO
    ),
    Slide(
        Kind.CONTENT,
        "Four things you can measure, for every inhabited hectare of Switzerland",
        kicker="3 · Place · Quality-of-life index",
        lines=(
            "Public transport: how well connected",
            "Quiet: road and rail noise",
            "Shops and services within reach",
            "Green space around the home",
        ),
        stats=(Stat("0 – 100", "score for 346,837 inhabited hectares"),),
        visual=Visual(
            "Map: index per inhabited hectare (yellow = high, dark blue = low).",
            image="docs/fig/comparis/qoli_index_map.png",
            crop=(0.0, 0.03, 0.47, 1.0),
        ),
        speaker=TIMO,
        seconds=60,
        say=(
            "Price and range tell you whether the rent is fair. But when you choose a flat, you "
            "also choose a neighbourhood. So the third question: what is the place like? We built "
            "a quality-of-life index from four things we can measure with official open data. "
            "How well you are connected by public transport. How quiet it is, from the federal "
            "noise maps. How many shops, schools and doctors are within reach. And how much green "
            "space is around. Each becomes a score from 0 to 100, and we take the average, for "
            "every inhabited hectare of Switzerland. On the map yellow is high and dark blue is "
            "low: you see the cities and the valleys along the railway lines."
        ),
        if_asked=(
            "Method after the OECD/JRC handbook: orient, clip at the 1st/99th percentile, rescale "
            "to 0–100, equal weights; the app lets users change the weights. 346,837 hectares, "
            "2,110 municipalities (population-weighted mean). Sources: ARE (transport classes), "
            "BAFU (noise), OpenStreetMap (amenities), BFS (land use)."
        ),
    ),
    Slide(
        Kind.CONTENT,
        "Bern scores 57 of 100. The most quality per franc: La Chaux-de-Fonds",
        kicker="3 · Place · Examples",
        stats=(
            Stat("Zermatt 70", "top score: car-free and many services"),
            Stat("Bern 57", "better than 99 % of all municipalities"),
            Stat("La Chaux-de-Fonds 54", "at CHF 13.8 per m²: best value"),
        ),
        visual=Visual(
            "PHOTOS: Zermatt and La Chaux-de-Fonds side by side (stock or Wikimedia, check the "
            "licence). Optional: Horgen as the counter-example."
        ),
        speaker=TIMO,
        seconds=60,
        say=(
            "What does the index say? The top municipality is Zermatt, 70 out of 100: it is "
            "car-free, so very quiet, and thanks to tourism it has a lot of shops and services. "
            "The typical Swiss municipality has 37. Bern has 57, better than 99 percent of all "
            "municipalities, and the hectare of our flat even 61. Now combine it with the rents: "
            "where do you get the most quality of life per franc? La Chaux-de-Fonds: a score of "
            "54, almost like a big city, at about 14 francs per square metre. Horgen on Lake "
            "Zurich scores lower and costs more than twice as much. Of course the lake is not in "
            "our index. So this is a pointer for a closer look, not a verdict."
        ),
        if_asked=(
            "Top 5: Zermatt 70.5, Saas-Fee 69.8, St. Moritz 61.4, Saas-Almagell 60.0, Saas-Grund "
            "59.8. Towns with 10,000+ residents: Baden 59.3, Luzern 58.1, Bern 57.4 (rank 12 of "
            "2,110). Median municipality 36.9. Value score = quality percentile + reversed "
            "CHF/m² percentile within peers (language region × size). Horgen: 47 at CHF 31.7."
        ),
    ),
    Slide(
        Kind.CONTENT,
        "The index is stable, but only partly confirmed by other data",
        kicker="3 · Place · RQ4",
        stats=(
            Stat("0.95", "rank stability when we change the weights at random"),
            Stat("2 of 4", "checks against other statistics pass"),
            Stat("RQ4 ~", "partly: a guide to compare places, not the truth"),
        ),
        visual=Visual(
            "Four check marks: rents ✓, official service distances ✓, vacancy ✗, population "
            "growth ✗."
        ),
        speaker=TIMO,
        seconds=50,
        say=(
            "Research question four: can we trust this index? First, is it stable? We changed "
            "the weights of the four parts at random, 500 times. The ranking hardly changes: the "
            "rank correlation is 0.95. Second, is it valid? There is no true quality-of-life "
            "score to compare with, so we compared it with other statistics. Two of four checks "
            "pass: better places have higher rents, and our shop access matches the official "
            "federal distances. Vacancy and population growth do not match. And it does not make "
            "the price model better, because the model already knows the location. So research "
            "question four: partly. A useful guide to compare places, not the truth."
        ),
        if_asked=(
            "Median Spearman 0.949; worst 5 % 0.719, below our 0.80 threshold; without amenities "
            "0.648. Validity (Spearman): rent per m² +0.37 ✓ (770 municipalities), OSM vs federal "
            "service distance −0.74 ✓, vacancy −0.01 ✗, population growth −0.06 ✗. Within "
            "municipalities ρ −0.01; in the rent model +0.35 CHF (nothing)."
        ),
    ),
)

DEMO = Slide(
    Kind.SECTION,
    "Demo",
    kicker="4",
    lines=("All three answers on one screen",),
    visual=Visual("Live demo; fallback screenshots in the backup."),
    speaker=ELIAS,
    seconds=180,
    say=(
        "Thanks, Timo. Let us put it together. "
        "[1] I open the Mietcheck, the check for tenants, and type the address: Bundesplatz 1, "
        "Bern. The app looks the address up in the federal building register; usually it can "
        "fill in the size and rooms of the flat, here the register lists no flats, so I type "
        "them. [2] 75 square metres, 3.5 rooms, the rent of 2,150, and I paste the short "
        "description of the listing. "
        "[3] The result. At the top the verdict: in the expected range. The bar is the range "
        "from before, and 54 percent of comparable offers are cheaper. "
        "[4] Below, the reasons: the rent level of Bern pushes the estimate up, the size pulls "
        "it down. The app also shows what it found in the text: a lift and a balcony. "
        "[5] At the bottom the place: 61 out of 100 for this hectare, excellent transport and "
        "shops, but noisy. "
        "[6] What if the landlord asked 2,900? I change the rent: now it says above the expected "
        "range. "
        "[7] Landlords get a price band instead, and the map shows the rent per square metre in "
        "every region. Price, range and place, in one place."
    ),
    if_asked=(
        "BEFORE THE TALK: start the app with `uv run --extra app python -m rentml.app` and open "
        "http://127.0.0.1:8050/mietcheck. Copy the description to the clipboard: "
        f"«{DEMO_TEXT}» Inputs: Bundesplatz 1, 3011 Bern · 75 m² · 3.5 rooms · CHF 2,150. "
        "Run the Bern check and the CHF 2,900 check once and update the numbers "
        "in this script if they differ from the screenshot (CHF 2,073; 1,631–2,638). If the "
        "live demo fails, switch to the backup screenshots. Legal note in the app: we compare "
        "with asking rents and give no legal assessment."
    ),
)

WRAP_UP: tuple[Slide, ...] = (
    Slide(Kind.SECTION, "Wrap-up", kicker="5", lines=("What we found",), speaker=TIMO),
    Slide(
        Kind.CONTENT,
        "The text helps, the range is honest, the index is a useful guide",
        kicker="5 · Wrap-up · Research questions",
        rows=(
            ("", "Research question", "Answer", "Evidence"),
            ("Price", "RQ1 Listing text", "✓ Supported", "−CHF 30 per flat (−10.5 %)"),
            ("Price", "RQ2 Spatial model", "✗ Not supported", "GPBoost CHF 9 worse"),
            ("Range", "RQ3 80 % range", "~ Partly", "keeps 80 %, not narrower"),
            ("Place", "RQ4 Quality of life", "~ Partly", "stable; 2 of 4 checks"),
            ("App", "RQ5 Usability (optional)", "– Open", "no user study yet"),
        ),
        speaker=TIMO,
        seconds=50,
        say=(
            "Thanks, Elias. To sum up. Price: the listing text helps, research question one is "
            "supported. The spatial model does not, research question two is not supported. "
            "Range: our ranges keep their 80 percent promise but are not narrower, so partly. "
            "Place: the index is stable but only partly confirmed, so partly. And the optional "
            "user study, we did not get to it. Two partly and one no might sound weak. We think "
            "it is honest: we wrote these hypotheses before we saw the data, and we report what "
            "failed, too."
        ),
    ),
    Slide(
        Kind.CONTENT,
        "Limits and next steps",
        kicker="5 · Wrap-up",
        rows=(
            ("Limits", "Next steps"),
            ("Expensive flats: off by CHF 554, mostly too low", "Collect a later month"),
            ("Only one month of data", "Test the model over time"),
            ("Italian-speaking south: few flats", "Put the app online, run a user study"),
            ("Photos help, but research only", "Photos in the app if licensing allows"),
        ),
        speaker=TIMO,
        seconds=50,
        say=(
            "Where are the limits? First, expensive flats. For the most expensive quarter we are "
            "off by 554 francs, mostly too low: the model pulls them towards the middle. Luxury "
            "fittings and views are hard to see in data. Second, we have one month of data, so "
            "we cannot say anything about changes over time. Third, the Italian-speaking south "
            "has the fewest flats and the largest errors. And photos help, but we can only use "
            "them in research. So our next steps: collect a later month and test the model over "
            "time, put the app online with a small user study, and use photos in the app if "
            "licensing allows."
        ),
        if_asked=(
            "Error by actual rent: cheapest quarter CHF 171, most expensive CHF 554 (on average "
            "CHF 265 too low). Error in % of the rent: German part 13.5, French 14.3, Italian "
            "17.7; Valais 20.1, Ticino 17.9."
        ),
    ),
    Slide(
        Kind.CONTENT,
        "Is this rent fair? RentLens answers with a price, a range and a place",
        kicker="TL;DR",
        stats=(
            Stat("CHF 257", "average error per flat, a third less than the rule of thumb"),
            Stat("79.6 %", "of real rents inside our 80 % range"),
            Stat("346,837", "inhabited hectares with a quality-of-life score"),
        ),
        speaker=TIMO,
        seconds=30,
        say=(
            "If you remember three numbers: our estimate is off by 257 francs on average, a "
            "third less than the rule of thumb. Our 80 percent range really holds 80 percent of "
            "the rents. And every inhabited hectare of Switzerland has a quality-of-life score. "
            "So, is CHF 2,150 for our flat in Bern fair? Yes: a normal rent, in a very good "
            "location. Thank you."
        ),
    ),
    Slide(
        Kind.END,
        "Thank you for your attention.",
        lines=("We are happy to answer your questions.",),
        speaker=BOTH,
        say="Questions. Backup slides follow.",
    ),
)

BACKUP: tuple[Slide, ...] = (
    Slide(Kind.SECTION, "Backup", kicker="B", lines=("For questions",), backup=True),
    Slide(
        Kind.CONTENT,
        "The same recipe also estimates purchase prices",
        kicker="Backup · Purchase prices",
        stats=(
            Stat("−21 %", "error just by adding the location (CHF 311k → 245k)"),
            Stat("12 %", "half of the estimates are this close to the asking price"),
            Stat("80.0 %", "of prices inside the 80 % range"),
        ),
        say=(
            "Comparis also lists 29,656 properties for sale. Same pipeline, new target: the "
            "asking price. Location again matters most. Half of the estimates are within 12 "
            "percent of the asking price."
        ),
        if_asked="Test 5,820 properties; with text 231k, with portal fields 228k; R² 0.823.",
        backup=True,
    ),
    Slide(
        Kind.CONTENT,
        "Expensive flats and the south are the hard cases",
        kicker="Backup · Errors",
        stats=(
            Stat("CHF 171 vs 554", "error: cheapest vs most expensive quarter"),
            Stat("Valais 20 %", "Ticino 18 %, German part 13.5 % (error in % of the rent)"),
        ),
        visual=Visual(
            "Map: error in % of the rent by canton (dark red = large).",
            image="docs/fig/comparis/error_region_map.png",
            crop=(0.45, 0.04, 1.0, 1.0),
        ),
        backup=True,
    ),
    Slide(
        Kind.CONTENT,
        "Demo fallback: the tenant form",
        kicker="Backup · Demo 1/4",
        visual=Visual("App screenshot", image="docs/project-report/screenshots/tenant.png"),
        backup=True,
    ),
    Slide(
        Kind.CONTENT,
        "Demo fallback: the result for our flat in Bern",
        kicker="Backup · Demo 2/4",
        visual=Visual("App screenshot", image="docs/project-report/screenshots/tenant_result.png"),
        backup=True,
    ),
    Slide(
        Kind.CONTENT,
        "Demo fallback: the price band for landlords",
        kicker="Backup · Demo 3/4",
        visual=Visual(
            "App screenshot", image="docs/project-report/screenshots/landlord_result.png"
        ),
        backup=True,
    ),
    Slide(
        Kind.CONTENT,
        "Demo fallback: the rent map",
        kicker="Backup · Demo 4/4",
        visual=Visual("App screenshot", image="docs/project-report/screenshots/map.png"),
        backup=True,
    ),
    Slide(
        Kind.CONTENT,
        "More detail: notebook steps",
        kicker="Backup",
        visual=Visual(
            "Copy the backup slides 41–88 (notebook screenshots) from "
            "DSPRO2_PresentationFinal_Team6_RentLens.pptx here."
        ),
        backup=True,
    ),
)
